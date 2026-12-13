import type {
	BackwardInterface,
	Digest,
	ExecutorContext,
	ExecutorInterface,
	TokenizerInterface,
	TokenSpan,
} from '@orkestrel/infer'
import type { FinetuneRow, RowProvenance } from '@orkestrel/train'
import type { ScratchAgreement, ScratchGradientParity, ScratchGradientTensor } from './types.ts'
import {
	attempt,
	isArray,
	isFiniteNumber,
	isRecord,
	isSafeInteger,
	isString,
	parseJSON,
} from '@orkestrel/contract'
import {
	compileKernel,
	computeWeightLayout,
	createKernelBackward,
	createSerialExecutor,
	createTokenizer,
	digestBytes,
	InferError,
	MEMORY_PAGE,
	readArchitecture,
	readGGUFHeader,
	tokenizerToMetadata,
	UTF8_ENCODER,
	writeWeights,
} from '@orkestrel/infer'
import { buildInitialGGUF, FINETUNER_RATE } from '@orkestrel/train'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { STUDY_SHARED_WORKSPACE_ROOT } from '../shared/constants.ts'
import {
	SCRATCH_AGREEMENT_LIMIT,
	SCRATCH_AGREEMENT_STEPS,
	SCRATCH_GRADIENT_EPSILON,
	SCRATCH_GRADIENT_PARITY_LIMIT,
	SCRATCH_GRADIENT_SAMPLES,
	SCRATCH_TICKET_PLANS,
	SCRATCH_VOCABULARY,
} from './constants.ts'
import {
	checkScratchGradients,
	compareScratchBackendAgreement,
	compareScratchGradientParity,
	readScratchStepGradient,
	runScratchCanary,
	runScratchLossTrajectory,
} from './gates.ts'
import {
	buildScratchArchitecture,
	buildScratchProbeMetadata,
	buildScratchRandomTokens,
	readScratchRungSpec,
} from './helpers.ts'
import { runScratchBrowserAgreement, runScratchBrowserGradient } from './probe.ts'
import { parseScratchFeedRows } from './ticket.ts'

const DEFAULT_GRADIENT_TOKEN_COUNT = 16
const DEFAULT_CANARY_STEPS = 96
const AGREEMENT_GATE_CANDIDATE_TOKENS = 128
const AGREEMENT_GATE_FALLBACK_TOKENS = 64
const AGREEMENT_GATE_BATCH = 2
const AGREEMENT_PRECHECK_STEPS = 3
const AGREEMENT_PRECHECK_THRESHOLD_SECONDS = 780
const AGREEMENT_LAUNCH_STEPS = 3
const AGREEMENT_LAUNCH_SCAN_LIMIT = 10
const AGREEMENT_DECAY = 0.01
const AGREEMENT_FIRST = 0.9
const AGREEMENT_SECOND = 0.99
const AGREEMENT_CLIP = 1
const AGREEMENT_PROVENANCE_DATE = '2026-12-13'

type ScratchAgreementEngine = 'wasm' | 'webgpu' | 'both'

interface ScratchAgreementWasmState {
	readonly wasmGateLosses: readonly number[]
	readonly wasmLaunchLosses: readonly number[]
	readonly wasmGateGradient: readonly ScratchGradientTensor[]
	readonly wasmLaunchGradient: readonly ScratchGradientTensor[]
	readonly spanTokens: number
	readonly segment: number
	readonly batch: number
	readonly rows: readonly number[]
	readonly gateWasmSeconds: number
	readonly launchWasmSeconds?: number
}

interface ScratchKernelAgreementHandle {
	readonly backward: BackwardInterface
	readonly destroy: () => Promise<void>
}

interface ScratchEncodedAgreementRow {
	readonly promptLength: number
	readonly fullTokens: readonly number[]
}

function readScratchVerifyFlag(args: readonly string[], flag: string): string | undefined {
	const index = args.indexOf(flag)
	return index >= 0 ? args[index + 1] : undefined
}

function parseScratchVerifyRung(raw: string | undefined): 1 | 2 {
	if (raw === undefined || raw === '1') return 1
	if (raw === '2') return 2
	throw new InferError(`Invalid --rung value ${JSON.stringify(raw)}; pass --rung 1 or --rung 2.`, {
		code: 'ARGUMENT',
	})
}

function parseScratchVerifyInteger(
	raw: string | undefined,
	fallback: number,
	flag: string,
	minimum: number,
): number {
	if (raw === undefined) return fallback
	const parsed = Number(raw)
	if (!Number.isSafeInteger(parsed) || parsed < minimum) {
		throw new InferError(
			`Invalid ${flag} value ${JSON.stringify(raw)}; expected integer >= ${minimum}.`,
			{ code: 'ARGUMENT', context: { flag, raw, minimum } },
		)
	}
	return parsed
}

function parseScratchVerifyPositiveNumber(
	raw: string | undefined,
	fallback: number,
	flag: string,
): number {
	if (raw === undefined) return fallback
	const parsed = Number(raw)
	if (!Number.isFinite(parsed) || parsed <= 0) {
		throw new InferError(
			`Invalid ${flag} value ${JSON.stringify(raw)}; expected finite number > 0.`,
			{ code: 'ARGUMENT', context: { flag, raw } },
		)
	}
	return parsed
}

async function runScratchVerifyGradient(args: readonly string[]): Promise<unknown> {
	const rung = parseScratchVerifyRung(readScratchVerifyFlag(args, '--rung'))
	const seed = parseScratchVerifyInteger(readScratchVerifyFlag(args, '--seed'), 1, '--seed', 0)
	const samples = parseScratchVerifyInteger(
		readScratchVerifyFlag(args, '--samples'),
		SCRATCH_GRADIENT_SAMPLES,
		'--samples',
		1,
	)
	const tokenCount = parseScratchVerifyInteger(
		readScratchVerifyFlag(args, '--tokens'),
		DEFAULT_GRADIENT_TOKEN_COUNT,
		'--tokens',
		2,
	)
	const epsilon = parseScratchVerifyPositiveNumber(
		readScratchVerifyFlag(args, '--epsilon'),
		SCRATCH_GRADIENT_EPSILON,
		'--epsilon',
	)
	const spec = readScratchRungSpec(rung)
	const architecture = buildScratchArchitecture(spec)
	const metadata = buildScratchProbeMetadata(SCRATCH_VOCABULARY)
	const baseBytes = buildInitialGGUF({
		architecture,
		context: spec.context,
		metadata,
		seed,
	})
	const base = await digestBytes(baseBytes)
	const tokens = [
		SCRATCH_VOCABULARY - 2,
		...buildScratchRandomTokens(tokenCount - 1, SCRATCH_VOCABULARY, seed + 100),
	]
	return checkScratchGradients({
		baseBytes,
		base,
		tokens,
		epsilon,
		samples,
		seed,
	})
}

async function runScratchVerifyCanary(args: readonly string[]): Promise<unknown> {
	const rung = parseScratchVerifyRung(readScratchVerifyFlag(args, '--rung'))
	const seed = parseScratchVerifyInteger(readScratchVerifyFlag(args, '--seed'), 1, '--seed', 0)
	const steps = parseScratchVerifyInteger(
		readScratchVerifyFlag(args, '--steps'),
		DEFAULT_CANARY_STEPS,
		'--steps',
		1,
	)
	const spec = readScratchRungSpec(rung)
	const tokenizer = createTokenizer(buildScratchProbeMetadata(SCRATCH_VOCABULARY))
	return runScratchCanary({
		rung: spec,
		tokenizer,
		seed,
		steps,
		backend: 'wasm',
	})
}

function parseScratchVerifyEngine(raw: string | undefined): ScratchAgreementEngine {
	if (raw === undefined || raw === 'both') return 'both'
	if (raw === 'wasm' || raw === 'webgpu') return raw
	throw new InferError(
		`Invalid --engine value ${JSON.stringify(raw)}; pass wasm, webgpu, or both.`,
		{ code: 'ARGUMENT', context: { engine: raw } },
	)
}

function readRequiredAgreementFile(filePath: string, label: string): string {
	if (!existsSync(filePath)) {
		throw new InferError(`Missing required agreement input file "${filePath}" (${label}).`, {
			code: 'SOURCE',
			context: { filePath, label },
		})
	}
	return readFileSync(filePath, 'utf8')
}

function readLineageOneManifest(manifestsRaw: string): {
	readonly shardDigest: string
	readonly feedDigest: string
} {
	const parsed = parseJSON(manifestsRaw)
	if (!isArray(parsed)) {
		throw new InferError('manifests.json must contain a JSON array.', { code: 'FORMAT' })
	}
	const entry = parsed.find(
		(candidate) => isRecord(candidate) && candidate['seed'] === 1 && candidate['rung'] === 1,
	)
	if (!isRecord(entry)) {
		throw new InferError('manifests.json does not contain a rung 1 seed 1 manifest entry.', {
			code: 'FORMAT',
		})
	}
	const shards = entry['shards']
	const firstShard = isArray(shards) ? shards[0] : undefined
	const feedDigest = entry['feed']
	if (
		!isString(firstShard) ||
		firstShard.length === 0 ||
		!isString(feedDigest) ||
		feedDigest.length === 0
	) {
		throw new InferError('Lineage 1 manifest entry is missing valid shards[0] or feed digest.', {
			code: 'FORMAT',
		})
	}
	return { shardDigest: firstShard, feedDigest }
}

function isFiniteLossArray(value: unknown): value is readonly number[] {
	return isArray(value) && value.length > 0 && value.every((entry) => isFiniteNumber(entry))
}

function isNonNegativeIntegerArray(value: unknown): value is readonly number[] {
	return (
		isArray(value) && value.length > 0 && value.every((entry) => isSafeInteger(entry) && entry >= 0)
	)
}

function parseScratchGradientTensorEntry(entry: unknown): ScratchGradientTensor | undefined {
	if (!isRecord(entry) || !isString(entry['name']) || entry['name'].length === 0) {
		return undefined
	}
	const values = entry['values']
	if (!isArray(values) || !values.every(isFiniteNumber)) {
		return undefined
	}
	return Object.freeze({
		name: entry['name'],
		values: Object.freeze([...values]),
	})
}

function isDefinedScratchGradientTensor(
	entry: ScratchGradientTensor | undefined,
): entry is ScratchGradientTensor {
	return entry !== undefined
}

function parseScratchGradientTensorList(
	value: unknown,
): readonly ScratchGradientTensor[] | undefined {
	if (!isArray(value) || value.length === 0) {
		return undefined
	}
	const parsed = value.map(parseScratchGradientTensorEntry)
	if (parsed.some((entry) => entry === undefined)) {
		return undefined
	}
	return Object.freeze(parsed.filter(isDefinedScratchGradientTensor))
}

function readPrecomputedWasmAgreement(filePath: string): ScratchAgreementWasmState {
	const raw = readRequiredAgreementFile(filePath, 'wasm-in')
	const parsed = parseJSON(raw)
	if (!isRecord(parsed)) {
		throw new InferError(`Precomputed WASM file "${filePath}" does not match expected schema.`, {
			code: 'FORMAT',
			context: { filePath },
		})
	}
	const wasmGateGradient = parseScratchGradientTensorList(parsed['wasmGateGradient'])
	const wasmLaunchGradient = parseScratchGradientTensorList(parsed['wasmLaunchGradient'])
	if (
		!isFiniteLossArray(parsed['wasmGateLosses']) ||
		!isFiniteLossArray(parsed['wasmLaunchLosses']) ||
		wasmGateGradient === undefined ||
		wasmLaunchGradient === undefined ||
		!isSafeInteger(parsed['spanTokens']) ||
		parsed['spanTokens'] < 1 ||
		!isSafeInteger(parsed['segment']) ||
		parsed['segment'] < 1 ||
		parsed['batch'] !== AGREEMENT_GATE_BATCH ||
		!isNonNegativeIntegerArray(parsed['rows']) ||
		!isFiniteNumber(parsed['gateWasmSeconds']) ||
		parsed['gateWasmSeconds'] < 0
	) {
		throw new InferError(`Precomputed WASM file "${filePath}" does not match expected schema.`, {
			code: 'FORMAT',
			context: { filePath },
		})
	}
	const rawLaunchSeconds = parsed['launchWasmSeconds']
	if (
		rawLaunchSeconds !== undefined &&
		(!isFiniteNumber(rawLaunchSeconds) || rawLaunchSeconds < 0)
	) {
		throw new InferError(`Precomputed WASM file "${filePath}" has invalid launchWasmSeconds.`, {
			code: 'FORMAT',
			context: { filePath },
		})
	}
	return Object.freeze({
		wasmGateLosses: Object.freeze([...parsed['wasmGateLosses']]),
		wasmLaunchLosses: Object.freeze([...parsed['wasmLaunchLosses']]),
		wasmGateGradient,
		wasmLaunchGradient,
		spanTokens: parsed['spanTokens'],
		segment: parsed['segment'],
		batch: parsed['batch'],
		rows: Object.freeze([...parsed['rows']]),
		gateWasmSeconds: parsed['gateWasmSeconds'],
		...(rawLaunchSeconds === undefined ? {} : { launchWasmSeconds: rawLaunchSeconds }),
	})
}

async function createScratchKernelAgreementHandle(
	baseBytes: Uint8Array<ArrayBuffer>,
	limit: number,
	base: Digest,
): Promise<ScratchKernelAgreementHandle> {
	const header = readGGUFHeader(baseBytes)
	const architecture = readArchitecture(header.metadata)
	const weights = computeWeightLayout(architecture, limit, header.tensors)
	const executor: ExecutorInterface = createSerialExecutor()
	const pages = Math.ceil(weights.length / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({
		initial: pages,
		maximum: pages,
		shared: executor.shared,
	})
	writeWeights(memory, baseBytes, header, weights)
	const module = compileKernel(true, executor.shared)
	const context: ExecutorContext = {
		memory,
		strict: true,
		architecture,
		limit,
		...(module === undefined ? {} : { module }),
	}
	try {
		await executor.start(context)
	} catch (error) {
		await executor.destroy()
		throw error
	}
	try {
		const backward = createKernelBackward({ context, weights, executor, base })
		return {
			backward,
			destroy: async () => {
				try {
					await backward.destroy()
				} finally {
					await executor.destroy()
				}
			},
		}
	} catch (error) {
		await executor.destroy()
		throw error
	}
}

async function runWasmAgreementTrajectory(options: {
	readonly baseBytes: Uint8Array<ArrayBuffer>
	readonly limit: number
	readonly base: Digest
	readonly spans: readonly TokenSpan[]
	readonly steps: number
	readonly batch?: number
	readonly segment: number
	readonly rate: number
	readonly decay: number
	readonly first: number
	readonly second: number
	readonly clip: number
}): Promise<{ readonly losses: readonly number[]; readonly seconds: number }> {
	const handle = await createScratchKernelAgreementHandle(
		options.baseBytes,
		options.limit,
		options.base,
	)
	try {
		const startedAt = performance.now()
		const losses = await runScratchLossTrajectory({
			backward: handle.backward,
			spans: options.spans,
			steps: options.steps,
			...(options.batch === undefined ? {} : { batch: options.batch }),
			segment: options.segment,
			rate: options.rate,
			decay: options.decay,
			first: options.first,
			second: options.second,
			clip: options.clip,
			configure: true,
		})
		return { losses, seconds: (performance.now() - startedAt) / 1000 }
	} finally {
		await handle.destroy()
	}
}

async function runWasmStepGradient(options: {
	readonly baseBytes: Uint8Array<ArrayBuffer>
	readonly limit: number
	readonly base: Digest
	readonly spans: readonly TokenSpan[]
	readonly segment: number
}): Promise<readonly ScratchGradientTensor[]> {
	const handle = await createScratchKernelAgreementHandle(
		options.baseBytes,
		options.limit,
		options.base,
	)
	try {
		return await readScratchStepGradient({
			backward: handle.backward,
			spans: options.spans,
			segment: options.segment,
		})
	} finally {
		await handle.destroy()
	}
}

async function runWebGPUStepGradient(options: {
	readonly baseBytes: Uint8Array<ArrayBuffer>
	readonly base: Digest
	readonly spans: readonly TokenSpan[]
	readonly segment: number
}): Promise<readonly ScratchGradientTensor[]> {
	return runScratchBrowserGradient(options.baseBytes, {
		base: options.base,
		spans: options.spans.map((span) => [...span.tokens]),
		segment: options.segment,
	})
}

function encodeAgreementRow(
	row: FinetuneRow,
	tokenizer: TokenizerInterface,
): ScratchEncodedAgreementRow {
	if (!isString(row.prompt)) {
		throw new InferError('Agreement feed row must declare a string prompt.', { code: 'FORMAT' })
	}
	const promptTokens = tokenizer.encode(row.prompt)
	const completionTokens = tokenizer.encode(row.completion)
	if (promptTokens.length !== 1 || completionTokens.length === 0) {
		throw new InferError(
			`Agreement feed row expected 1 prompt token and non-empty completion, received prompt=${promptTokens.length}, completion=${completionTokens.length}.`,
			{ code: 'FORMAT' },
		)
	}
	return {
		promptLength: promptTokens.length,
		fullTokens: [...promptTokens, ...completionTokens],
	}
}

function selectAgreementLaunchRow(
	rows: readonly FinetuneRow[],
	tokenizer: TokenizerInterface,
	targetLength: number,
): ScratchEncodedAgreementRow {
	for (const row of rows) {
		const encoded = encodeAgreementRow(row, tokenizer)
		if (encoded.fullTokens.length === targetLength) {
			return encoded
		}
	}
	throw new InferError(
		`No feed row among the first ${rows.length} entries encoded to exactly ${targetLength} tokens.`,
		{ code: 'FORMAT', context: { checked: rows.length, targetLength } },
	)
}

interface ScratchQualifyingGateRow {
	readonly encoded: ScratchEncodedAgreementRow
	readonly lineIndex: number
}

function decodeQualifyingGateRow(
	line: string,
	lineIndex: number,
	provenance: RowProvenance,
	tokenizer: TokenizerInterface,
	minTokens: number,
): ScratchQualifyingGateRow | undefined {
	const parsedRows = parseScratchFeedRows(line, provenance)
	const firstRow = parsedRows?.[0]
	if (firstRow === undefined) {
		return undefined
	}
	const encoded = attempt(() => encodeAgreementRow(firstRow, tokenizer))
	if (!encoded.success || encoded.value.fullTokens.length < minTokens) {
		return undefined
	}
	return { encoded: encoded.value, lineIndex }
}

function isQualifyingGateRow(
	entry: ScratchQualifyingGateRow | undefined,
): entry is ScratchQualifyingGateRow {
	return entry !== undefined
}

function collectAgreementGateRowChunks(options: {
	readonly nonEmptyLines: readonly string[]
	readonly provenance: RowProvenance
	readonly tokenizer: TokenizerInterface
	readonly requiredCount: number
	readonly minTokens: number
	readonly startIndex: number
	readonly prior: readonly ScratchQualifyingGateRow[]
}): readonly ScratchQualifyingGateRow[] {
	if (
		options.prior.length >= options.requiredCount ||
		options.startIndex >= options.nonEmptyLines.length
	) {
		return options.prior.slice(0, options.requiredCount)
	}
	const chunk = options.nonEmptyLines
		.slice(options.startIndex, options.startIndex + options.requiredCount)
		.map((line, offset) =>
			decodeQualifyingGateRow(
				line,
				options.startIndex + offset,
				options.provenance,
				options.tokenizer,
				options.minTokens,
			),
		)
		.filter(isQualifyingGateRow)
	const combined = [...options.prior, ...chunk]
	if (
		combined.length >= options.requiredCount ||
		options.startIndex + options.requiredCount >= options.nonEmptyLines.length
	) {
		return combined.slice(0, options.requiredCount)
	}
	return collectAgreementGateRowChunks({
		...options,
		startIndex: options.startIndex + options.requiredCount,
		prior: combined,
	})
}

function selectAgreementGateRows(
	nonEmptyLines: readonly string[],
	provenance: RowProvenance,
	tokenizer: TokenizerInterface,
	requiredCount: number,
	minTokens: number,
): {
	readonly selectedRows: readonly ScratchEncodedAgreementRow[]
	readonly gateRowIndices: readonly number[]
} {
	const collected = collectAgreementGateRowChunks({
		nonEmptyLines,
		provenance,
		tokenizer,
		requiredCount,
		minTokens,
		startIndex: 0,
		prior: [],
	})
	if (collected.length < requiredCount) {
		throw new InferError(
			`Found only ${collected.length} qualifying gate rows (>= ${minTokens} tokens) in lineage-1-feed.jsonl; need ${requiredCount}.`,
			{
				code: 'FORMAT',
				context: { found: collected.length, required: requiredCount, minTokens },
			},
		)
	}
	return {
		selectedRows: Object.freeze(collected.map((entry) => entry.encoded)),
		gateRowIndices: Object.freeze(collected.map((entry) => entry.lineIndex)),
	}
}

function buildGateSpans(
	encodedRows: readonly ScratchEncodedAgreementRow[],
	spanTokens: number,
): readonly TokenSpan[] {
	return encodedRows.map((entry) => {
		if (entry.fullTokens.length < spanTokens) {
			throw new InferError(
				`Gate feed row encoded to ${entry.fullTokens.length} tokens, below required ${spanTokens}.`,
				{ code: 'FORMAT', context: { length: entry.fullTokens.length, spanTokens } },
			)
		}
		return {
			tokens: Uint32Array.from(entry.fullTokens.slice(0, spanTokens)),
			prompt: entry.promptLength,
		}
	})
}

function assertAgreementWithinLimit(
	wasmLosses: readonly number[],
	webgpuLosses: readonly number[],
	base: Digest,
	part: 'gate' | 'launchShape',
): ScratchAgreement {
	const agreement = compareScratchBackendAgreement(wasmLosses, webgpuLosses, base, [
		'wasm',
		'webgpu',
	])
	if (agreement.delta > SCRATCH_AGREEMENT_LIMIT) {
		throw new InferError(
			`Engine agreement ${part} delta ${agreement.delta} exceeds SCRATCH_AGREEMENT_LIMIT (${SCRATCH_AGREEMENT_LIMIT}).`,
			{
				code: 'FORMAT',
				context: { part, ...agreement, limit: SCRATCH_AGREEMENT_LIMIT },
			},
		)
	}
	return agreement
}

function assertGradientParityWithinLimit(
	wasmGradient: readonly ScratchGradientTensor[],
	webgpuGradient: readonly ScratchGradientTensor[],
	base: Digest,
	part: 'gate' | 'launchShape',
): ScratchGradientParity {
	const parity = compareScratchGradientParity(wasmGradient, webgpuGradient, base, [
		'wasm',
		'webgpu',
	])
	if (parity.delta > SCRATCH_GRADIENT_PARITY_LIMIT) {
		throw new InferError(
			`Engine step-1 gradient ${part} delta ${parity.delta} (tensor ${parity.tensor}) exceeds SCRATCH_GRADIENT_PARITY_LIMIT (${SCRATCH_GRADIENT_PARITY_LIMIT}).`,
			{
				code: 'FORMAT',
				context: { part, ...parity, limit: SCRATCH_GRADIENT_PARITY_LIMIT },
			},
		)
	}
	return parity
}

async function runWebGPUAgreementPair(options: {
	readonly baseBytes: Uint8Array<ArrayBuffer>
	readonly base: Digest
	readonly gateSpans: readonly TokenSpan[]
	readonly gateBatch: number
	readonly gateSegment: number
	readonly launchSpans: readonly TokenSpan[]
	readonly launchSegment: number
	readonly launchRate: number
	readonly launchDecay: number
	readonly launchFirst: number
	readonly launchSecond: number
	readonly launchClip: number
}): Promise<{
	readonly webgpuGateLosses: readonly number[]
	readonly webgpuLaunchLosses: readonly number[]
	readonly webgpuGateGradient: readonly ScratchGradientTensor[]
	readonly webgpuLaunchGradient: readonly ScratchGradientTensor[]
}> {
	const webgpuGateLosses = await runScratchBrowserAgreement(options.baseBytes, {
		base: options.base,
		spans: options.gateSpans.map((span) => [...span.tokens]),
		steps: SCRATCH_AGREEMENT_STEPS,
		batch: options.gateBatch,
		segment: options.gateSegment,
		rate: FINETUNER_RATE,
		decay: AGREEMENT_DECAY,
		first: AGREEMENT_FIRST,
		second: AGREEMENT_SECOND,
		clip: AGREEMENT_CLIP,
	})
	const webgpuLaunchLosses = await runScratchBrowserAgreement(options.baseBytes, {
		base: options.base,
		spans: options.launchSpans.map((span) => [...span.tokens]),
		steps: AGREEMENT_LAUNCH_STEPS,
		segment: options.launchSegment,
		rate: options.launchRate,
		decay: options.launchDecay,
		first: options.launchFirst,
		second: options.launchSecond,
		clip: options.launchClip,
	})
	const webgpuGateGradient = await runWebGPUStepGradient({
		baseBytes: options.baseBytes,
		base: options.base,
		spans: options.gateSpans.slice(0, options.gateBatch),
		segment: options.gateSegment,
	})
	const webgpuLaunchGradient = await runWebGPUStepGradient({
		baseBytes: options.baseBytes,
		base: options.base,
		spans: options.launchSpans,
		segment: options.launchSegment,
	})
	return {
		webgpuGateLosses,
		webgpuLaunchLosses,
		webgpuGateGradient,
		webgpuLaunchGradient,
	}
}

function buildAgreementResult(options: {
	readonly base: Digest
	readonly tokenizerDigest: Digest
	readonly spanTokens: number
	readonly segment: number
	readonly batch: number
	readonly rows: readonly number[]
	readonly gateWasmSeconds: number
	readonly gateAgreement: ScratchAgreement
	readonly launchTokensLength: number
	readonly launchSegment: number
	readonly launchRate: number
	readonly launchWasmSeconds: number | undefined
	readonly launchAgreement: ScratchAgreement
	readonly gateGradientParity: ScratchGradientParity
	readonly launchGradientParity: ScratchGradientParity
}): Record<string, unknown> {
	return {
		base: options.base,
		tokenizerDigest: options.tokenizerDigest,
		gate: {
			spanTokens: options.spanTokens,
			segment: options.segment,
			steps: SCRATCH_AGREEMENT_STEPS,
			batch: options.batch,
			rows: options.rows,
			rate: FINETUNER_RATE,
			wasmSeconds: options.gateWasmSeconds,
			agreement: options.gateAgreement,
		},
		launchShape: {
			spanTokens: options.launchTokensLength,
			segment: options.launchSegment,
			steps: AGREEMENT_LAUNCH_STEPS,
			rate: options.launchRate,
			...(options.launchWasmSeconds === undefined
				? {}
				: { wasmSeconds: options.launchWasmSeconds }),
			agreement: options.launchAgreement,
		},
		gradient: {
			gate: options.gateGradientParity,
			launchShape: options.launchGradientParity,
		},
	}
}

async function runScratchVerifyAgreement(args: readonly string[]): Promise<unknown> {
	const tier1Dir = resolve(
		readScratchVerifyFlag(args, '--dir') ??
			join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp', 'scratch-tier1'),
	)
	const engine = parseScratchVerifyEngine(readScratchVerifyFlag(args, '--engine'))
	const wasmInFlag = readScratchVerifyFlag(args, '--wasm-in')
	if (wasmInFlag !== undefined && engine !== 'webgpu') {
		throw new InferError('--wasm-in may only be passed alongside --engine webgpu.', {
			code: 'ARGUMENT',
		})
	}
	const precomputedWasm =
		wasmInFlag === undefined ? undefined : readPrecomputedWasmAgreement(resolve(wasmInFlag))

	const tokenizerJson = readRequiredAgreementFile(
		join(tier1Dir, 'tokenizer.json'),
		'tokenizer.json',
	).trimEnd()
	const tokenizerConfigJson = readRequiredAgreementFile(
		join(tier1Dir, 'tokenizer_config.json'),
		'tokenizer_config.json',
	)
	const manifestsRaw = readRequiredAgreementFile(join(tier1Dir, 'manifests.json'), 'manifests.json')
	const feedRaw = readRequiredAgreementFile(
		join(tier1Dir, 'lineage-1-feed.jsonl'),
		'lineage-1-feed.jsonl',
	)

	const spec = readScratchRungSpec(1)
	const plan = SCRATCH_TICKET_PLANS[1]
	if (plan === undefined) {
		throw new InferError('Missing SCRATCH_TICKET_PLANS entry for rung 1.', { code: 'ARGUMENT' })
	}
	const tokenizerMetadata = tokenizerToMetadata(tokenizerJson, tokenizerConfigJson)
	const tokenizer = createTokenizer(tokenizerMetadata)
	const tokenizerDigest = await digestBytes(UTF8_ENCODER.encode(tokenizerJson))
	const baseBytes = buildInitialGGUF({
		architecture: buildScratchArchitecture(spec),
		context: spec.context,
		metadata: tokenizerMetadata,
		seed: 1,
	})
	const base = await digestBytes(baseBytes)

	const manifest = readLineageOneManifest(manifestsRaw)
	const actualFeedDigest = await digestBytes(UTF8_ENCODER.encode(feedRaw))
	if (actualFeedDigest !== manifest.feedDigest) {
		throw new InferError(
			`lineage-1-feed.jsonl digest ${actualFeedDigest} disagrees with manifest digest ${manifest.feedDigest}.`,
			{
				code: 'FORMAT',
				context: { expected: manifest.feedDigest, actual: actualFeedDigest },
			},
		)
	}
	const provenance: RowProvenance = Object.freeze({
		source: 'orkestrel-scratch-tier1',
		licence: 'MIT',
		generator: 'orkestrel-scratch-feed',
		date: AGREEMENT_PROVENANCE_DATE,
		digest: manifest.shardDigest,
	})

	const nonEmptyLines = feedRaw.split(/\r?\n/u).filter((line) => line.trim().length > 0)
	const { selectedRows, gateRowIndices } = selectAgreementGateRows(
		nonEmptyLines,
		provenance,
		tokenizer,
		SCRATCH_AGREEMENT_STEPS * AGREEMENT_GATE_BATCH,
		AGREEMENT_GATE_CANDIDATE_TOKENS,
	)

	const launchRows = parseScratchFeedRows(
		nonEmptyLines.slice(0, AGREEMENT_LAUNCH_SCAN_LIMIT).join('\n'),
		provenance,
	)
	if (launchRows === undefined || launchRows.length === 0) {
		throw new InferError('Failed to parse launch-shape candidate rows from lineage-1-feed.jsonl.', {
			code: 'FORMAT',
		})
	}
	const launchRow = selectAgreementLaunchRow(launchRows, tokenizer, plan.segment)
	const launchSpans: readonly TokenSpan[] = [
		{ tokens: Uint32Array.from(launchRow.fullTokens), prompt: launchRow.promptLength },
	]

	if (engine === 'webgpu') {
		if (
			precomputedWasm !== undefined &&
			(precomputedWasm.rows.length !== gateRowIndices.length ||
				!precomputedWasm.rows.every((rowIndex, idx) => rowIndex === gateRowIndices[idx]))
		) {
			throw new InferError(
				'Precomputed WASM agreement rows do not match selected lineage-1-feed.jsonl gate rows.',
				{ code: 'FORMAT' },
			)
		}
		const spanTokens = precomputedWasm?.spanTokens ?? AGREEMENT_GATE_CANDIDATE_TOKENS
		const segment = precomputedWasm?.segment ?? spanTokens
		const gateSpans = buildGateSpans(selectedRows, spanTokens)
		const { webgpuGateLosses, webgpuLaunchLosses, webgpuGateGradient, webgpuLaunchGradient } =
			await runWebGPUAgreementPair({
				baseBytes,
				base,
				gateSpans,
				gateBatch: AGREEMENT_GATE_BATCH,
				gateSegment: segment,
				launchSpans,
				launchSegment: plan.segment,
				launchRate: plan.rate,
				launchDecay: plan.decay,
				launchFirst: plan.first,
				launchSecond: plan.second,
				launchClip: plan.clip,
			})
		if (precomputedWasm === undefined) {
			return {
				base,
				tokenizerDigest,
				engine: 'webgpu',
				gate: {
					spanTokens,
					segment,
					steps: SCRATCH_AGREEMENT_STEPS,
					batch: AGREEMENT_GATE_BATCH,
					rows: gateRowIndices,
					rate: FINETUNER_RATE,
					losses: webgpuGateLosses,
					gradient: webgpuGateGradient,
				},
				launchShape: {
					spanTokens: launchRow.fullTokens.length,
					segment: plan.segment,
					steps: AGREEMENT_LAUNCH_STEPS,
					rate: plan.rate,
					losses: webgpuLaunchLosses,
					gradient: webgpuLaunchGradient,
				},
			}
		}
		const gateAgreement = assertAgreementWithinLimit(
			precomputedWasm.wasmGateLosses,
			webgpuGateLosses,
			base,
			'gate',
		)
		const launchAgreement = assertAgreementWithinLimit(
			precomputedWasm.wasmLaunchLosses,
			webgpuLaunchLosses,
			base,
			'launchShape',
		)
		const gateGradientParity = assertGradientParityWithinLimit(
			precomputedWasm.wasmGateGradient,
			webgpuGateGradient,
			base,
			'gate',
		)
		const launchGradientParity = assertGradientParityWithinLimit(
			precomputedWasm.wasmLaunchGradient,
			webgpuLaunchGradient,
			base,
			'launchShape',
		)
		return buildAgreementResult({
			base,
			tokenizerDigest,
			spanTokens,
			segment,
			batch: AGREEMENT_GATE_BATCH,
			rows: gateRowIndices,
			gateWasmSeconds: precomputedWasm.gateWasmSeconds,
			gateAgreement,
			launchTokensLength: launchRow.fullTokens.length,
			launchSegment: plan.segment,
			launchRate: plan.rate,
			launchWasmSeconds: precomputedWasm.launchWasmSeconds,
			launchAgreement,
			gateGradientParity,
			launchGradientParity,
		})
	}

	const candidateSpans = buildGateSpans(selectedRows, AGREEMENT_GATE_CANDIDATE_TOKENS)
	const precheck = await runWasmAgreementTrajectory({
		baseBytes,
		limit: spec.context,
		base,
		spans: candidateSpans.slice(0, AGREEMENT_PRECHECK_STEPS * AGREEMENT_GATE_BATCH),
		steps: AGREEMENT_PRECHECK_STEPS,
		batch: AGREEMENT_GATE_BATCH,
		segment: AGREEMENT_GATE_CANDIDATE_TOKENS,
		rate: FINETUNER_RATE,
		decay: AGREEMENT_DECAY,
		first: AGREEMENT_FIRST,
		second: AGREEMENT_SECOND,
		clip: AGREEMENT_CLIP,
	})
	const projectedSeconds = (precheck.seconds / AGREEMENT_PRECHECK_STEPS) * SCRATCH_AGREEMENT_STEPS
	const spanTokens =
		projectedSeconds > AGREEMENT_PRECHECK_THRESHOLD_SECONDS
			? AGREEMENT_GATE_FALLBACK_TOKENS
			: AGREEMENT_GATE_CANDIDATE_TOKENS
	const segment = spanTokens
	const gateSpans =
		spanTokens === AGREEMENT_GATE_CANDIDATE_TOKENS
			? candidateSpans
			: buildGateSpans(selectedRows, spanTokens)

	const wasmGate = await runWasmAgreementTrajectory({
		baseBytes,
		limit: spec.context,
		base,
		spans: gateSpans,
		steps: SCRATCH_AGREEMENT_STEPS,
		batch: AGREEMENT_GATE_BATCH,
		segment,
		rate: FINETUNER_RATE,
		decay: AGREEMENT_DECAY,
		first: AGREEMENT_FIRST,
		second: AGREEMENT_SECOND,
		clip: AGREEMENT_CLIP,
	})
	const wasmLaunch = await runWasmAgreementTrajectory({
		baseBytes,
		limit: spec.context,
		base,
		spans: launchSpans,
		steps: AGREEMENT_LAUNCH_STEPS,
		segment: plan.segment,
		rate: plan.rate,
		decay: plan.decay,
		first: plan.first,
		second: plan.second,
		clip: plan.clip,
	})
	const wasmGateGradient = await runWasmStepGradient({
		baseBytes,
		limit: spec.context,
		base,
		spans: gateSpans.slice(0, AGREEMENT_GATE_BATCH),
		segment,
	})
	const wasmLaunchGradient = await runWasmStepGradient({
		baseBytes,
		limit: spec.context,
		base,
		spans: launchSpans,
		segment: plan.segment,
	})

	if (engine === 'wasm') {
		return {
			base,
			tokenizerDigest,
			spanTokens,
			segment,
			batch: AGREEMENT_GATE_BATCH,
			rows: gateRowIndices,
			gateWasmSeconds: wasmGate.seconds,
			launchWasmSeconds: wasmLaunch.seconds,
			wasmGateLosses: wasmGate.losses,
			wasmLaunchLosses: wasmLaunch.losses,
			wasmGateGradient,
			wasmLaunchGradient,
		}
	}

	const { webgpuGateLosses, webgpuLaunchLosses, webgpuGateGradient, webgpuLaunchGradient } =
		await runWebGPUAgreementPair({
			baseBytes,
			base,
			gateSpans,
			gateBatch: AGREEMENT_GATE_BATCH,
			gateSegment: segment,
			launchSpans,
			launchSegment: plan.segment,
			launchRate: plan.rate,
			launchDecay: plan.decay,
			launchFirst: plan.first,
			launchSecond: plan.second,
			launchClip: plan.clip,
		})
	const gateAgreement = assertAgreementWithinLimit(wasmGate.losses, webgpuGateLosses, base, 'gate')
	const launchAgreement = assertAgreementWithinLimit(
		wasmLaunch.losses,
		webgpuLaunchLosses,
		base,
		'launchShape',
	)
	const gateGradientParity = assertGradientParityWithinLimit(
		wasmGateGradient,
		webgpuGateGradient,
		base,
		'gate',
	)
	const launchGradientParity = assertGradientParityWithinLimit(
		wasmLaunchGradient,
		webgpuLaunchGradient,
		base,
		'launchShape',
	)

	return buildAgreementResult({
		base,
		tokenizerDigest,
		spanTokens,
		segment,
		batch: AGREEMENT_GATE_BATCH,
		rows: gateRowIndices,
		gateWasmSeconds: wasmGate.seconds,
		gateAgreement,
		launchTokensLength: launchRow.fullTokens.length,
		launchSegment: plan.segment,
		launchRate: plan.rate,
		launchWasmSeconds: wasmLaunch.seconds,
		launchAgreement,
		gateGradientParity,
		launchGradientParity,
	})
}

/**
 * Executes the `studies/scratch/verify.ts` Stage 0 CLI entrypoint (`--mode gradient | canary | agreement`).
 *
 * @param args - Command-line arguments following the script path
 */
export async function executeScratchVerifyCommand(args: readonly string[]): Promise<void> {
	const mode = readScratchVerifyFlag(args, '--mode')
	if (mode !== 'gradient' && mode !== 'canary' && mode !== 'agreement') {
		throw new InferError(
			`Missing or invalid --mode ${JSON.stringify(mode)}; pass --mode gradient, --mode canary, or --mode agreement.`,
			{ code: 'ARGUMENT' },
		)
	}
	const payload =
		mode === 'gradient'
			? await runScratchVerifyGradient(args)
			: mode === 'canary'
				? await runScratchVerifyCanary(args)
				: await runScratchVerifyAgreement(args)
	const json = JSON.stringify(payload, null, 2)
	const outPath = readScratchVerifyFlag(args, '--out')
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
	await executeScratchVerifyCommand(process.argv.slice(2))
}
