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
	ScratchTicket,
	ScratchTicketRunOptions,
	ScratchTicketRunResult,
} from './types.ts'
import {
	attempt,
	isFiniteNumber,
	isRecord,
	isSafeInteger,
	isString,
	parseJSON,
} from '@orkestrel/contract'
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
	writeWeights,
} from '@orkestrel/infer'
import {
	checkRowProvenance,
	createFinetuner,
	isRowProvenance,
	readCheckpointGGUF,
} from '@orkestrel/train'
import {
	SCRATCH_ARMS,
	SCRATCH_BACKENDS,
	SCRATCH_LLAMA_TARGETS,
	SCRATCH_SPECIALS,
	SCRATCH_TICKET_BUDGET_SECONDS,
} from './constants.ts'
import { readScratchRungSpec } from './helpers.ts'

const DIGEST_PATTERN = /^[0-9a-f]{64}$/u
const DEFAULT_CONTEXT_FALLBACK = 2048
const RUNG1_DIVERGENCE_LIMITS = Object.freeze({
	step: 256,
	windowStart: 247,
	windowLength: 10,
	lossCeiling: 6.5,
	earlyStart: 41,
	earlyEnd: 50,
	earlyLength: 10,
})

function resolveRung1DivergenceError(
	stepEvents: readonly FinetunerStepEvent[],
	rung: number,
	totalSteps: number,
): InferError | undefined {
	const nonFinite = stepEvents.find(
		(entry) => !Number.isFinite(entry.loss) || !Number.isFinite(entry.norm),
	)
	if (nonFinite !== undefined) {
		return new InferError(
			`Scratch ticket training diverged at step ${nonFinite.step} with non-finite metrics (loss=${nonFinite.loss}, norm=${nonFinite.norm}).`,
			{
				code: 'FORMAT',
				context: { step: nonFinite.step, loss: nonFinite.loss, norm: nonFinite.norm },
			},
		)
	}
	if (rung !== 1 || totalSteps < RUNG1_DIVERGENCE_LIMITS.step) {
		return undefined
	}
	const windowEvents = stepEvents.filter(
		(entry) =>
			entry.step >= RUNG1_DIVERGENCE_LIMITS.windowStart &&
			entry.step <= RUNG1_DIVERGENCE_LIMITS.step,
	)
	if (windowEvents.length !== RUNG1_DIVERGENCE_LIMITS.windowLength) {
		return undefined
	}
	const meanLoss = windowEvents.reduce((sum, entry) => sum + entry.loss, 0) / windowEvents.length
	if (meanLoss > RUNG1_DIVERGENCE_LIMITS.lossCeiling) {
		return new InferError(
			`Scratch ticket training diverged at step ${RUNG1_DIVERGENCE_LIMITS.step}: mean loss ${meanLoss} over steps ${RUNG1_DIVERGENCE_LIMITS.windowStart}-${RUNG1_DIVERGENCE_LIMITS.step} exceeds ${RUNG1_DIVERGENCE_LIMITS.lossCeiling}.`,
			{
				code: 'FORMAT',
				context: {
					step: RUNG1_DIVERGENCE_LIMITS.step,
					meanLoss,
					threshold: RUNG1_DIVERGENCE_LIMITS.lossCeiling,
				},
			},
		)
	}
	const earlyEvents = stepEvents.filter(
		(entry) =>
			entry.step >= RUNG1_DIVERGENCE_LIMITS.earlyStart &&
			entry.step <= RUNG1_DIVERGENCE_LIMITS.earlyEnd,
	)
	if (earlyEvents.length === RUNG1_DIVERGENCE_LIMITS.earlyLength) {
		const earlyMeanLoss =
			earlyEvents.reduce((sum, entry) => sum + entry.loss, 0) / earlyEvents.length
		if (meanLoss > earlyMeanLoss) {
			return new InferError(
				`Scratch ticket training diverged at step ${RUNG1_DIVERGENCE_LIMITS.step}: mean loss ${meanLoss} over steps ${RUNG1_DIVERGENCE_LIMITS.windowStart}-${RUNG1_DIVERGENCE_LIMITS.step} exceeds early mean loss ${earlyMeanLoss} over steps ${RUNG1_DIVERGENCE_LIMITS.earlyStart}-${RUNG1_DIVERGENCE_LIMITS.earlyEnd}.`,
				{
					code: 'FORMAT',
					context: {
						step: RUNG1_DIVERGENCE_LIMITS.step,
						meanLoss,
						earlyMeanLoss,
					},
				},
			)
		}
	}
	return undefined
}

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

/**
 * Parses and validates an unknown value into an immutable {@link ScratchTicket} record.
 *
 * @param raw - Unknown parsed JSON or bridge payload
 * @returns Frozen `ScratchTicket` record, or `undefined` when validation fails
 *
 * @example
 * ```ts
 * parseScratchTicketRecord(null) // undefined
 * ```
 */
export function parseScratchTicketRecord(raw: unknown): ScratchTicket | undefined {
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

/**
 * Parses dual-trainer JSONL feed lines into immutable {@link FinetuneRow} records matching corpus digest ordering.
 *
 * @param text - Raw JSONL feed contents with one `{"text":"<|bos|>..."}` object per non-empty line
 * @param provenance - Verified local row provenance attached to each parsed row
 * @returns Frozen `FinetuneRow` array, or `undefined` when provenance, JSON syntax, `<|bos|>` prefix, or completion content is invalid
 *
 * @example
 * ```ts
 * parseScratchFeedRows('{"text":"<|bos|>hello"}', provenance)?.length // 1
 * ```
 */
export function parseScratchFeedRows(
	text: string,
	provenance: RowProvenance,
): readonly FinetuneRow[] | undefined {
	if (!isString(text) || text.trim().length === 0 || !isRowProvenance(provenance)) {
		return undefined
	}
	const ownedProvenance = attempt(() =>
		Object.freeze({
			source: provenance.source,
			licence: provenance.licence,
			generator: provenance.generator,
			date: provenance.date,
			digest: provenance.digest,
		}),
	)
	if (!ownedProvenance.success) {
		return undefined
	}
	const frozenProvenance: RowProvenance = ownedProvenance.value
	if (!attempt(() => checkRowProvenance(frozenProvenance)).success) {
		return undefined
	}
	const lines = text.split(/\r?\n/u)
	const rows: FinetuneRow[] = []
	for (let index = 0; index < lines.length; index += 1) {
		const trimmed = lines[index]?.trim() ?? ''
		if (trimmed.length === 0) continue
		const parsed = parseJSON(trimmed)
		if (!isRecord(parsed) || !isString(parsed['text'])) {
			return undefined
		}
		const rawText = parsed['text']
		if (!rawText.startsWith(SCRATCH_SPECIALS.bos)) {
			return undefined
		}
		const completion = rawText.slice(SCRATCH_SPECIALS.bos.length)
		if (completion.length === 0) {
			return undefined
		}
		rows.push(
			Object.freeze({
				prompt: SCRATCH_SPECIALS.bos,
				completion,
				provenance: frozenProvenance,
			}),
		)
	}
	return rows.length === 0 ? undefined : Object.freeze(rows)
}

/**
 * Executes one cooperative checkpoint-resumed section fine-tuning ticket over a base GGUF model.
 *
 * @param options - Ticket configuration, base GGUF bytes, rows, checkpoint store, and budget limits
 * @param injectedBackward - Optional pre-initialized backward engine owned by the caller
 * @returns Recorded ticket metadata, completion flag, exported section bytes and dataset digest when complete, step count, and step history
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
				...(options.decay !== undefined ? { decay: options.decay } : {}),
				...(options.first !== undefined ? { first: options.first } : {}),
				...(options.second !== undefined ? { second: options.second } : {}),
				...(options.clip !== undefined ? { clip: options.clip } : {}),
				...(options.schedule !== undefined ? { schedule: options.schedule } : {}),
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
			if (resolveRung1DivergenceError(stepEvents, options.rung, options.totalSteps) !== undefined) {
				ticketController.abort()
			}
		})
		finetuner.emitter.on('checkpoint', (event) => {
			checkpointEvents.push(event)
			const elapsedSeconds = (performance.now() - startedAt) / 1000
			const hitBudget = elapsedSeconds >= budgetSeconds
			const hitStepCap =
				options.maxTicketSteps !== undefined && stepEvents.length >= options.maxTicketSteps
			if (
				resolveRung1DivergenceError(stepEvents, options.rung, options.totalSteps) === undefined &&
				event.step < options.totalSteps &&
				(hitBudget || hitStepCap)
			) {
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
			const divergenceError = resolveRung1DivergenceError(
				stepEvents,
				options.rung,
				options.totalSteps,
			)
			if (divergenceError !== undefined) {
				throw divergenceError
			}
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
		const divergenceError = resolveRung1DivergenceError(
			stepEvents,
			options.rung,
			options.totalSteps,
		)
		if (divergenceError !== undefined) {
			throw divergenceError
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
				: {
						sectionBytes: executionState.completedResult.bytes,
						dataset: executionState.completedResult.dataset,
					}),
			step,
			history: Object.freeze([...stepEvents]),
		})
	} finally {
		if (owned.destroy !== undefined) {
			await owned.destroy()
		}
	}
}
