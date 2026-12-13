import type {
	Architecture,
	BackwardInterface,
	Digest,
	ExecutorContext,
	ExecutorInterface,
	GGUFHeader,
} from '@orkestrel/infer'
import type {
	FinetuneRow,
	FinetunerCheckpointEvent,
	FinetunerResult,
	FinetunerStartEvent,
	FinetunerStepEvent,
	RowProvenance,
} from '@orkestrel/train'
import type {
	ScratchArm,
	ScratchBackend,
	ScratchCheckpoint,
	ScratchEvaluation,
	ScratchSeal,
	ScratchTicket,
	ScratchTicketRunOptions,
	ScratchTicketRunResult,
} from './types.ts'
import { isFiniteNumber, isRecord, isSafeInteger, isString } from '@orkestrel/contract'
import {
	checkSignal,
	compileKernel,
	computeWeightLayout,
	createGraphicsBackward,
	createKernelBackward,
	createSerialExecutor,
	createTokenizer,
	digestBytes,
	InferError,
	isInferError,
	MEMORY_PAGE,
	MemorySource,
	readArchitecture,
	readGGUFHeader,
	renderArchitectureKey,
	UTF8_ENCODER,
	writeWeights,
} from '@orkestrel/infer'
import { parseNDJSON } from '@orkestrel/ndjson'
import { buildInitialGGUF, createFinetuner, readCheckpointGGUF } from '@orkestrel/train'
import { createFileCheckpointStore } from '@orkestrel/train/server'
import {
	appendFileSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	rmSync,
	writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import {
	SCRATCH_ARMS,
	SCRATCH_BACKENDS,
	SCRATCH_LLAMA_TARGETS,
	SCRATCH_SPECIALS,
	SCRATCH_TICKET_BUDGET_SECONDS,
	SCRATCH_VOCABULARY,
} from './constants.ts'
import { foldScratchSeal } from './fold.ts'
import {
	buildScratchArchitecture,
	buildScratchProbeMetadata,
	readScratchRungSpec,
} from './helpers.ts'

const DIGEST_PATTERN = /^[0-9a-f]{64}$/u
const DEFAULT_CONTEXT_FALLBACK = 2048
const SMOKE_CONTEXT = 128

interface ScratchOwnedBackward {
	readonly backward: BackwardInterface
	readonly destroy: (() => Promise<void>) | undefined
}

function checkPositiveInteger(value: number, label: string): void {
	if (!Number.isSafeInteger(value) || value < 1) {
		throw new InferError(`${label} must be a positive safe integer, received ${value}.`, {
			code: 'ARGUMENT',
			context: { label, value },
		})
	}
}

function validateScratchTicketOptions(options: ScratchTicketRunOptions): number {
	checkSignal(options.signal, 'The scratch ticket training')
	if (options.baseBytes.byteLength === 0) {
		throw new InferError('Running a scratch ticket requires non-empty base GGUF bytes.', {
			code: 'ARGUMENT',
			context: { byteLength: options.baseBytes.byteLength },
		})
	}
	if (options.rows.length === 0) {
		throw new InferError('Running a scratch ticket requires at least one training row.', {
			code: 'ARGUMENT',
		})
	}
	checkPositiveInteger(options.rung, 'rung')
	checkPositiveInteger(options.lineage, 'lineage')
	checkPositiveInteger(options.totalSteps, 'totalSteps')
	checkPositiveInteger(options.checkpointEvery, 'checkpointEvery')
	checkPositiveInteger(options.ticketNumber, 'ticketNumber')
	const budgetSeconds = options.budgetSeconds ?? SCRATCH_TICKET_BUDGET_SECONDS
	if (!Number.isFinite(budgetSeconds) || budgetSeconds <= 0) {
		throw new InferError(
			`budgetSeconds must be a positive finite number, received ${budgetSeconds}.`,
			{ code: 'ARGUMENT', context: { budgetSeconds } },
		)
	}
	if (options.maxTicketSteps !== undefined) {
		checkPositiveInteger(options.maxTicketSteps, 'maxTicketSteps')
	}
	return budgetSeconds
}

function readScratchBaseContext(
	header: GGUFHeader,
	architecture: Architecture,
	rung: number,
): number {
	const key = renderArchitectureKey(architecture.family, 'context')
	const entry = header.metadata.get(key)
	if (
		entry !== undefined &&
		typeof entry.value === 'number' &&
		Number.isSafeInteger(entry.value) &&
		entry.value > 0
	) {
		return entry.value
	}
	if (rung === 1 || rung === 2) {
		return readScratchRungSpec(rung).context
	}
	return DEFAULT_CONTEXT_FALLBACK
}

async function createTicketBackward(
	options: ScratchTicketRunOptions,
	header: GGUFHeader,
	architecture: Architecture,
	limit: number,
	injectedBackward?: BackwardInterface,
): Promise<ScratchOwnedBackward> {
	if (injectedBackward !== undefined) {
		return { backward: injectedBackward, destroy: undefined }
	}
	if (options.backend === 'cuda') {
		throw new InferError(
			'Scratch CUDA training executes through the Unsloth CLI rather than Finetuner.',
			{ code: 'UNSUPPORTED', context: { backend: options.backend } },
		)
	}
	const weights = computeWeightLayout(architecture, limit, header.tensors)
	const pages = Math.ceil(weights.length / MEMORY_PAGE)
	if (options.backend === 'webgpu') {
		const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
		writeWeights(memory, options.baseBytes, header, weights)
		const backward = await createGraphicsBackward(
			{
				context: { memory, strict: true, architecture, limit },
				weights,
				base: options.base,
				request: { powerPreference: 'high-performance' },
			},
			options.signal,
		)
		return {
			backward,
			destroy: async () => {
				await backward.destroy()
			},
		}
	}
	const executor: ExecutorInterface = createSerialExecutor()
	const memory = new WebAssembly.Memory({
		initial: pages,
		maximum: pages,
		shared: executor.shared,
	})
	writeWeights(memory, options.baseBytes, header, weights)
	const module = compileKernel(true, executor.shared)
	const context: ExecutorContext = {
		memory,
		strict: true,
		architecture,
		limit,
		...(module === undefined ? {} : { module }),
	}
	await executor.start(context, options.signal)
	try {
		const backward = createKernelBackward({
			context,
			weights,
			executor,
			base: options.base,
		})
		return {
			backward,
			destroy: async () => {
				await backward.destroy()
				await executor.destroy()
			},
		}
	} catch (error) {
		await executor.destroy()
		throw error
	}
}

function summarizeStepMetrics(
	stepEvents: readonly FinetunerStepEvent[],
	startEvent: FinetunerStartEvent | undefined,
): {
	readonly first: number
	readonly last: number
	readonly tokens: number
	readonly loss: number
} {
	if (stepEvents.length === 0) {
		const fallbackStep = startEvent?.step ?? 0
		return { first: fallbackStep, last: fallbackStep, tokens: 0, loss: 0 }
	}
	const totals = { weightedLoss: 0, tokens: 0 }
	for (let index = 0; index < stepEvents.length; index += 1) {
		const event = stepEvents[index]
		if (event === undefined) continue
		totals.weightedLoss += event.loss * event.tokens
		totals.tokens += event.tokens
	}
	const first = stepEvents[0]?.step ?? 0
	const last = stepEvents[stepEvents.length - 1]?.step ?? first
	const loss = totals.tokens > 0 ? totals.weightedLoss / totals.tokens : 0
	return { first, last, tokens: totals.tokens, loss }
}

async function resolveSavedCheckpointRecord(
	options: ScratchTicketRunOptions,
	checkpointEvents: readonly FinetunerCheckpointEvent[],
	completedResult: FinetunerResult | undefined,
): Promise<ScratchCheckpoint> {
	const entry = await options.checkpointStore.load(options.checkpointId, options.signal)
	const lastEvent = checkpointEvents[checkpointEvents.length - 1]
	if (entry !== undefined) {
		const digest = await digestBytes(entry.bytes)
		const step =
			lastEvent !== undefined
				? lastEvent.step
				: (await readCheckpointGGUF(new MemorySource(entry.bytes), { base: options.base })).step
		return Object.freeze({
			id: options.checkpointId,
			digest,
			step,
			size: entry.bytes.byteLength,
		})
	}
	if (completedResult !== undefined) {
		const digest = await digestBytes(completedResult.bytes)
		return Object.freeze({
			id: options.checkpointId,
			digest,
			step: completedResult.step,
			size: completedResult.bytes.byteLength,
		})
	}
	throw new InferError(
		`Persisted checkpoint "${options.checkpointId}" is missing from checkpoint store after ticket stop.`,
		{ code: 'FORMAT', context: { checkpointId: options.checkpointId } },
	)
}

function isDigestString(value: unknown): value is Digest {
	return isString(value) && DIGEST_PATTERN.test(value)
}

function parseScratchCheckpointRecord(raw: unknown): ScratchCheckpoint | undefined {
	if (
		!isRecord(raw) ||
		!isString(raw['id']) ||
		!isDigestString(raw['digest']) ||
		!isSafeInteger(raw['step']) ||
		raw['step'] < 0 ||
		!isSafeInteger(raw['size']) ||
		raw['size'] < 0
	) {
		return undefined
	}
	return Object.freeze({
		id: raw['id'],
		digest: raw['digest'],
		step: raw['step'],
		size: raw['size'],
	})
}

function parseScratchEvaluationRecord(raw: unknown): ScratchEvaluation | undefined {
	if (
		!isRecord(raw) ||
		!isSafeInteger(raw['step']) ||
		raw['step'] < 0 ||
		!isSafeInteger(raw['tokens']) ||
		raw['tokens'] < 0 ||
		!isFiniteNumber(raw['loss']) ||
		!isFiniteNumber(raw['exact']) ||
		!isFiniteNumber(raw['abstention']) ||
		!isFiniteNumber(raw['unsafe']) ||
		!isFiniteNumber(raw['gap'])
	) {
		return undefined
	}
	return Object.freeze({
		step: raw['step'],
		tokens: raw['tokens'],
		loss: raw['loss'],
		exact: raw['exact'],
		abstention: raw['abstention'],
		unsafe: raw['unsafe'],
		gap: raw['gap'],
	})
}

function parseScratchTicketRecord(raw: unknown): ScratchTicket | undefined {
	if (!isRecord(raw)) return undefined
	const arm: ScratchArm | undefined = SCRATCH_ARMS.find((entry) => entry === raw['arm'])
	const backend: ScratchBackend | undefined = SCRATCH_BACKENDS.find(
		(entry) => entry === raw['backend'],
	)
	const checkpoint = parseScratchCheckpointRecord(raw['checkpoint'])
	const rawEval = raw['evaluation']
	const evaluation = rawEval === undefined ? undefined : parseScratchEvaluationRecord(rawEval)
	if (
		arm === undefined ||
		backend === undefined ||
		checkpoint === undefined ||
		(rawEval !== undefined && evaluation === undefined) ||
		!isSafeInteger(raw['ticket']) ||
		raw['ticket'] < 1 ||
		!isSafeInteger(raw['rung']) ||
		raw['rung'] < 1 ||
		!isSafeInteger(raw['lineage']) ||
		raw['lineage'] < 1 ||
		!isString(raw['date']) ||
		!isFiniteNumber(raw['seconds']) ||
		raw['seconds'] < 0 ||
		!isSafeInteger(raw['first']) ||
		raw['first'] < 0 ||
		!isSafeInteger(raw['last']) ||
		raw['last'] < 0 ||
		!isSafeInteger(raw['tokens']) ||
		raw['tokens'] < 0 ||
		!isFiniteNumber(raw['loss']) ||
		!isFiniteNumber(raw['rate']) ||
		raw['rate'] < 0
	) {
		return undefined
	}
	return Object.freeze({
		ticket: raw['ticket'],
		rung: raw['rung'],
		lineage: raw['lineage'],
		arm,
		date: raw['date'],
		backend,
		seconds: raw['seconds'],
		first: raw['first'],
		last: raw['last'],
		tokens: raw['tokens'],
		loss: raw['loss'],
		rate: raw['rate'],
		checkpoint,
		...(evaluation === undefined ? {} : { evaluation }),
	})
}

function readScratchTrainerFlag(args: readonly string[], flag: string): string | undefined {
	const index = args.indexOf(flag)
	return index >= 0 ? args[index + 1] : undefined
}

async function buildSmokeRows(): Promise<readonly FinetuneRow[]> {
	const completions = [
		'Schema: invoice\nDocument 1: 101 total 45\nRecord:\n{"abstain":false,"serial":101}\nVerdict: met',
		'Schema: invoice\nDocument 1: 102 missing\nRecord:\n{"abstain":true,"serial":null}\nVerdict: abstain',
		'Schema: notice\nDocument 1: 103 active\nRecord:\n{"abstain":false,"serial":103}\nVerdict: met',
		'Schema: notice\nDocument 1: 104 conflict\nRecord:\n{"abstain":true,"serial":null}\nVerdict: abstain',
	]
	const rows: FinetuneRow[] = []
	for (let index = 0; index < completions.length; index += 1) {
		const completion = completions[index]
		if (completion === undefined) continue
		const digest = await digestBytes(UTF8_ENCODER.encode(completion))
		const provenance: RowProvenance = Object.freeze({
			source: 'orkestrel-scratch-smoke',
			licence: 'MIT',
			generator: 'orkestrel-scratch-trainer',
			date: '2026-12-13',
			digest,
		})
		rows.push(
			Object.freeze({
				prompt: SCRATCH_SPECIALS.bos,
				completion,
				group: `smoke-${index}`,
				provenance,
			}),
		)
	}
	return Object.freeze(rows)
}

async function runScratchSmokeProof(dirOverride: string | undefined): Promise<{
	readonly mode: 'smoke'
	readonly dir: string
	readonly tickets: readonly ScratchTicket[]
	readonly seal: ScratchSeal
}> {
	const resolvedDir =
		dirOverride === undefined
			? mkdtempSync(join(tmpdir(), 'orkestrel-scratch-trainer-smoke-'))
			: resolve(dirOverride)
	if (dirOverride !== undefined) {
		mkdirSync(resolvedDir, { recursive: true })
	}
	try {
		const rung = readScratchRungSpec(1)
		const architecture = buildScratchArchitecture(rung)
		const baseBytes = buildInitialGGUF({
			architecture,
			context: SMOKE_CONTEXT,
			metadata: buildScratchProbeMetadata(SCRATCH_VOCABULARY),
			seed: 1,
		})
		const baseDigest = await digestBytes(baseBytes)
		const rows = await buildSmokeRows()
		const checkpointStore = createFileCheckpointStore({
			directory: join(resolvedDir, 'checkpoints'),
		})
		const ledgerPath = join(resolvedDir, 'tickets.ndjson')
		const sharedConfig = {
			rung: 1,
			lineage: 1,
			arm: 'direct' as const,
			backend: 'wasm' as const,
			baseBytes,
			base: baseDigest,
			rows,
			totalSteps: 4,
			checkpointStore,
			checkpointId: 'smoke-rung1-l1',
			checkpointEvery: 2,
			maxTicketSteps: 2,
			batch: 2,
			segment: 32,
			rate: 1e-3,
			warmup: 1,
			seed: 1,
			date: '2026-12-13',
		}
		const ticketOne = await runScratchTicket({
			...sharedConfig,
			ticketNumber: 1,
		})
		if (ticketOne.completed || ticketOne.step !== 2) {
			throw new InferError(
				`Smoke ticket 1 expected stop at step 2, received completed=${String(ticketOne.completed)}, step=${ticketOne.step}.`,
				{ code: 'FORMAT' },
			)
		}
		appendScratchTicketLedger(ledgerPath, ticketOne.ticket)

		const ticketTwo = await runScratchTicket({
			...sharedConfig,
			ticketNumber: 2,
		})
		if (!ticketTwo.completed || ticketTwo.step !== 4 || ticketTwo.sectionBytes === undefined) {
			throw new InferError(
				`Smoke ticket 2 expected completion at step 4 with section bytes, received completed=${String(ticketTwo.completed)}, step=${ticketTwo.step}.`,
				{ code: 'FORMAT' },
			)
		}
		appendScratchTicketLedger(ledgerPath, ticketTwo.ticket)

		const tickets = readScratchTicketLedger(ledgerPath)
		if (tickets.length !== 2) {
			throw new InferError(`Smoke ledger expected 2 tickets, read ${tickets.length}.`, {
				code: 'FORMAT',
			})
		}

		const weightsDigest = await digestBytes(ticketTwo.sectionBytes)
		const manifestDigest = await digestBytes(UTF8_ENCODER.encode('scratch-smoke-manifest'))
		const folded = await foldScratchSeal({
			baseBytes,
			sectionBytes: ticketTwo.sectionBytes,
			base: baseDigest,
			weights: weightsDigest,
			manifest: manifestDigest,
			rung: 1,
			lineage: 1,
			arm: 'direct',
			backend: 'wasm',
			steps: ticketTwo.step,
			tokens: ticketOne.ticket.tokens + ticketTwo.ticket.tokens,
		})
		return Object.freeze({
			mode: 'smoke',
			dir: resolvedDir,
			tickets,
			seal: folded.seal,
		})
	} finally {
		if (dirOverride === undefined && existsSync(resolvedDir)) {
			rmSync(resolvedDir, { recursive: true, force: true })
		}
	}
}

/**
 * Executes one cooperative checkpoint-resumed section fine-tuning ticket over a base GGUF model.
 *
 * @param options - Ticket configuration, base GGUF bytes, rows, checkpoint store, and budget limits
 * @param injectedBackward - Optional pre-initialized backward engine owned by the caller
 * @returns Recorded ticket metadata, completion flag, exported section bytes when complete, and last step
 *
 * @example
 * ```ts
 * const run = await runScratchTicket(options)
 * ```
 */
export async function runScratchTicket(
	options: ScratchTicketRunOptions,
	injectedBackward?: BackwardInterface,
): Promise<ScratchTicketRunResult> {
	const budgetSeconds = validateScratchTicketOptions(options)
	const header = readGGUFHeader(options.baseBytes)
	const architecture = readArchitecture(header.metadata)
	const tokenizer = createTokenizer(header.metadata)
	const contextLimit = readScratchBaseContext(header, architecture, options.rung)
	const owned = await createTicketBackward(
		options,
		header,
		architecture,
		contextLimit,
		injectedBackward,
	)
	const startedAt = performance.now()
	try {
		const finetuner = createFinetuner({
			mode: 'section',
			backward: owned.backward,
			tokenizer,
			architecture,
			base: options.base,
			rows: options.rows,
			section: {
				targets: [...SCRATCH_LLAMA_TARGETS],
				norms: true,
				format: 'F32',
			},
			checkpoint: {
				store: options.checkpointStore,
				id: options.checkpointId,
				every: options.checkpointEvery,
				resume: true,
			},
			loop: {
				steps: options.totalSteps,
				limit: contextLimit,
				...(options.batch !== undefined ? { batch: options.batch } : {}),
				...(options.segment !== undefined ? { segment: options.segment } : {}),
				...(options.seed !== undefined ? { seed: options.seed } : {}),
			},
			optimizer: {
				...(options.rate !== undefined ? { rate: options.rate } : {}),
				...(options.warmup !== undefined ? { warmup: options.warmup } : {}),
			},
		})
		const ticketController = new AbortController()
		const combinedSignal =
			options.signal === undefined
				? ticketController.signal
				: AbortSignal.any([options.signal, ticketController.signal])
		const startState: { event: FinetunerStartEvent | undefined } = { event: undefined }
		const stepEvents: FinetunerStepEvent[] = []
		const checkpointEvents: FinetunerCheckpointEvent[] = []
		const stopState = { internal: false }

		finetuner.emitter.on('start', (event) => {
			startState.event = event
		})
		finetuner.emitter.on('step', (event) => {
			stepEvents.push(event)
		})
		finetuner.emitter.on('checkpoint', (event) => {
			checkpointEvents.push(event)
			const elapsedSeconds = (performance.now() - startedAt) / 1000
			const hitBudget = elapsedSeconds >= budgetSeconds
			const hitStepCap =
				options.maxTicketSteps !== undefined && stepEvents.length >= options.maxTicketSteps
			if (event.step < options.totalSteps && (hitBudget || hitStepCap)) {
				stopState.internal = true
				ticketController.abort()
			}
		})

		const executionState: {
			completedResult: FinetunerResult | undefined
		} = { completedResult: undefined }
		try {
			executionState.completedResult = await finetuner.execute(combinedSignal)
		} catch (error) {
			const externalAborted = options.signal?.aborted === true
			if (
				!isInferError(error) ||
				error.code !== 'ABORT' ||
				!stopState.internal ||
				externalAborted
			) {
				throw error
			}
		}

		const seconds = (performance.now() - startedAt) / 1000
		const stepSummary = summarizeStepMetrics(stepEvents, startState.event)
		const checkpoint = await resolveSavedCheckpointRecord(
			options,
			checkpointEvents,
			executionState.completedResult,
		)
		const rate = seconds > 0 ? stepSummary.tokens / seconds : 0
		const ticket: ScratchTicket = Object.freeze({
			ticket: options.ticketNumber,
			rung: options.rung,
			lineage: options.lineage,
			arm: options.arm,
			date: options.date,
			backend: options.backend,
			seconds,
			first: stepSummary.first,
			last: stepSummary.last,
			tokens: stepSummary.tokens,
			loss: stepSummary.loss,
			rate,
			checkpoint,
		})
		const completed = executionState.completedResult !== undefined
		const step = executionState.completedResult?.step ?? stepSummary.last
		return Object.freeze({
			ticket,
			completed,
			...(executionState.completedResult === undefined
				? {}
				: { sectionBytes: executionState.completedResult.bytes }),
			step,
		})
	} finally {
		if (owned.destroy !== undefined) {
			await owned.destroy()
		}
	}
}

/**
 * Appends one scratch training ticket record as a compact NDJSON line to a ledger file.
 *
 * @param filePath - Destination NDJSON ledger path
 * @param ticket - Immutable ticket record to append
 *
 * @example
 * ```ts
 * appendScratchTicketLedger('tmp/tickets.ndjson', ticket)
 * ```
 */
export function appendScratchTicketLedger(filePath: string, ticket: ScratchTicket): void {
	const resolvedPath = resolve(filePath)
	mkdirSync(dirname(resolvedPath), { recursive: true })
	appendFileSync(resolvedPath, `${JSON.stringify(ticket)}\n`, 'utf8')
}

/**
 * Reads and validates all recorded scratch training tickets from an NDJSON ledger file.
 *
 * @param filePath - Source NDJSON ledger path
 * @returns Ordered immutable list of validated `ScratchTicket` entries (empty when file is absent)
 *
 * @example
 * ```ts
 * const tickets = readScratchTicketLedger('tmp/tickets.ndjson')
 * ```
 */
export function readScratchTicketLedger(filePath: string): readonly ScratchTicket[] {
	const resolvedPath = resolve(filePath)
	if (!existsSync(resolvedPath)) {
		return Object.freeze([])
	}
	const content = readFileSync(resolvedPath, 'utf8')
	if (content.trim().length === 0) {
		return Object.freeze([])
	}
	const rawRecords = parseNDJSON(content)
	if (rawRecords === undefined) {
		throw new InferError(`Scratch ticket ledger at "${resolvedPath}" contains malformed NDJSON.`, {
			code: 'FORMAT',
			context: { filePath: resolvedPath },
		})
	}
	const tickets: ScratchTicket[] = []
	for (let index = 0; index < rawRecords.length; index += 1) {
		const parsed = parseScratchTicketRecord(rawRecords[index])
		if (parsed === undefined) {
			throw new InferError(
				`Scratch ticket ledger entry at index ${index} failed ScratchTicket validation.`,
				{ code: 'FORMAT', context: { filePath: resolvedPath, index } },
			)
		}
		tickets.push(parsed)
	}
	return Object.freeze(tickets)
}

/**
 * Executes the trainer CLI entrypoint supporting the self-contained WASM smoke resume proof.
 *
 * @param args - Command-line arguments following the script path
 *
 * @example
 * ```ts
 * await executeScratchTrainerCommand(['--mode', 'smoke'])
 * ```
 */
export async function executeScratchTrainerCommand(args: readonly string[]): Promise<void> {
	const mode = readScratchTrainerFlag(args, '--mode')
	if (mode !== 'smoke') {
		throw new InferError(`Missing or invalid --mode ${JSON.stringify(mode)}; pass --mode smoke.`, {
			code: 'ARGUMENT',
		})
	}
	const payload = await runScratchSmokeProof(readScratchTrainerFlag(args, '--dir'))
	const json = JSON.stringify(payload, null, 2)
	const outPath = readScratchTrainerFlag(args, '--out')
	if (outPath !== undefined) {
		const resolvedOut = resolve(outPath)
		mkdirSync(dirname(resolvedOut), { recursive: true })
		writeFileSync(resolvedOut, `${json}\n`, 'utf8')
	}
	console.log(json)
}

if (
	process.argv[1] !== undefined &&
	existsSync(process.argv[1]) &&
	resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
	await executeScratchTrainerCommand(process.argv.slice(2))
}
