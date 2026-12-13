import type {
	Architecture,
	BackwardInterface,
	Digest,
	ExecutorContext,
	ExecutorInterface,
	ParameterState,
	TokenizerInterface,
	TokenSpan,
} from '@orkestrel/infer'
import type { FinetuneRow, RowProvenance } from '@orkestrel/train'
import type {
	ScratchAgreement,
	ScratchBackend,
	ScratchCanaryResult,
	ScratchGradient,
	ScratchGradientCheckOptions,
	ScratchGradientParity,
	ScratchGradientTensor,
	ScratchRung,
} from './types.ts'
import {
	compileKernel,
	computeWeightLayout,
	createBackbone,
	createKernelBackward,
	createSerialExecutor,
	digestBytes,
	InferError,
	MEMORY_PAGE,
	MemorySource,
	readArchitecture,
	readGGUFHeader,
	UTF8_ENCODER,
	writeWeights,
} from '@orkestrel/infer'
import {
	admitFinetuneRows,
	buildInitialGGUF,
	checkRowProvenance,
	FINETUNER_CLIP,
	FINETUNER_DECAY,
	FINETUNER_EPSILON,
	FINETUNER_FIRST,
	FINETUNER_LIMIT,
	FINETUNER_RATE,
	FINETUNER_SECOND,
	Finetuner,
	stepRandom,
} from '@orkestrel/train'
import {
	SCRATCH_AGREEMENT_STEPS,
	SCRATCH_CANARY_SHARE,
	SCRATCH_GRADIENT_EPSILON,
	SCRATCH_GRADIENT_LIMIT,
	SCRATCH_GRADIENT_SAMPLES,
	SCRATCH_LLAMA_TARGETS,
	SCRATCH_SPECIALS,
} from './constants.ts'
import { foldScratchSeal } from './fold.ts'
import {
	buildScratchArchitecture,
	buildScratchProbeMetadata,
	readScratchRungSpec,
} from './helpers.ts'

const CANARY_BATCH_TAGS = ['p', 'q']
const CANARY_SEQ_TAGS = ['w', 'x']
const CANARY_CODES = ['0', '1']
const CANARY_PROVENANCE_DATE = '2026-12-13'
const CANARY_DEFAULT_STEPS = 96
const CANARY_MAX_LIMIT = 64

interface ScratchKernelHandle {
	readonly backward: BackwardInterface
	readonly executor: ExecutorInterface
	readonly architecture: Architecture
}

interface ScratchGradientCoordinate {
	readonly tensorIndex: number
	readonly elementIndex: number
}

interface ScratchCanaryPair {
	readonly prompt: string
	readonly goldJson: string
	readonly completion: string
}

function checkPositiveSafeInteger(value: number, label: string): void {
	if (!Number.isSafeInteger(value) || value < 1) {
		throw new InferError(`${label} must be a positive safe integer, received ${value}.`, {
			code: 'ARGUMENT',
			context: { label, value },
		})
	}
}

function checkUnsignedSeed(value: number, label: string): void {
	if (!Number.isSafeInteger(value) || value < 0 || value > 0xffff_ffff) {
		throw new InferError(`${label} must be an unsigned 32-bit safe integer, received ${value}.`, {
			code: 'ARGUMENT',
			context: { label, value },
		})
	}
}

function checkTokenSequence(tokens: readonly number[], vocabulary: number): void {
	if (tokens.length < 2) {
		throw new InferError(`Gradient check requires at least 2 tokens, received ${tokens.length}.`, {
			code: 'ARGUMENT',
			context: { length: tokens.length },
		})
	}
	for (let index = 0; index < tokens.length; index += 1) {
		const token = tokens[index]
		if (token === undefined || !Number.isSafeInteger(token) || token < 0 || token >= vocabulary) {
			throw new InferError(
				`Gradient check token at index ${index} (${String(token)}) is outside [0, ${vocabulary}).`,
				{ code: 'ARGUMENT', context: { index, token, vocabulary } },
			)
		}
	}
}

async function createScratchKernelHandle(
	baseBytes: Uint8Array<ArrayBuffer>,
	limit: number,
	base: Digest,
): Promise<ScratchKernelHandle> {
	const header = readGGUFHeader(baseBytes)
	const architecture = readArchitecture(header.metadata)
	const weights = computeWeightLayout(architecture, limit, header.tensors)
	const executor = createSerialExecutor()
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
	const backward = createKernelBackward({ context, weights, executor, base })
	return { backward, executor, architecture }
}

function findMatchingTensorIndex(
	states: readonly ParameterState[],
	predicate: (name: string) => boolean,
): number {
	for (let index = 0; index < states.length; index += 1) {
		const state = states[index]
		if (state !== undefined && state.values.length > 0 && predicate(state.name)) {
			return index
		}
	}
	return -1
}

function pickTensorElementIndex(
	state: ParameterState,
	tokens: readonly number[],
	visitIndex: number,
	rngState: number,
): readonly [elementIndex: number, nextRng: number] {
	const [draw, nextRng] = stepRandom(rngState)
	if (state.name === 'token_embd.weight' && state.shape.length >= 2 && tokens.length > 0) {
		const dimension = state.shape[1] ?? 1
		const tokenId = tokens[visitIndex % tokens.length] ?? 0
		const column = Math.min(dimension - 1, Math.floor(draw * dimension))
		const candidate = tokenId * dimension + column
		if (candidate >= 0 && candidate < state.values.length) {
			return [candidate, nextRng]
		}
	}
	const elementIndex = Math.min(state.values.length - 1, Math.floor(draw * state.values.length))
	return [elementIndex, nextRng]
}

function selectScratchGradientCoordinates(
	states: readonly ParameterState[],
	tokens: readonly number[],
	samples: number,
	seed: number,
): readonly ScratchGradientCoordinate[] {
	const totalElements = states.reduce((sum, entry) => sum + entry.values.length, 0)
	if (totalElements === 0) {
		throw new InferError('No trainable parameter elements were exposed for gradient checking.', {
			code: 'FORMAT',
		})
	}
	const targetCount = Math.min(samples, totalElements)
	const priorityTensors = [
		findMatchingTensorIndex(states, (name) => name === 'token_embd.weight'),
		findMatchingTensorIndex(states, (name) => name.includes('attn_q')),
		findMatchingTensorIndex(states, (name) => name.includes('ffn_gate')),
		findMatchingTensorIndex(states, (name) => name === 'output_norm.weight'),
	].filter((index) => index >= 0)

	const chosenTensorSequence: number[] = []
	const seenTensorIndices = new Set<number>()
	for (const tensorIndex of priorityTensors) {
		if (chosenTensorSequence.length < targetCount && !seenTensorIndices.has(tensorIndex)) {
			chosenTensorSequence.push(tensorIndex)
			seenTensorIndices.add(tensorIndex)
		}
	}

	const slotCount = Math.max(1, targetCount - chosenTensorSequence.length)
	for (let slot = 0; chosenTensorSequence.length < targetCount && slot < states.length; slot += 1) {
		const tensorIndex =
			slotCount <= 1
				? 0
				: Math.min(
						states.length - 1,
						Math.floor((slot * (states.length - 1)) / Math.max(1, slotCount - 1)),
					)
		const state = states[tensorIndex]
		if (state !== undefined && state.values.length > 0 && !seenTensorIndices.has(tensorIndex)) {
			chosenTensorSequence.push(tensorIndex)
			seenTensorIndices.add(tensorIndex)
		}
	}

	for (
		let tensorIndex = 0;
		chosenTensorSequence.length < targetCount && tensorIndex < states.length;
		tensorIndex += 1
	) {
		const state = states[tensorIndex]
		if (state !== undefined && state.values.length > 0 && !seenTensorIndices.has(tensorIndex)) {
			chosenTensorSequence.push(tensorIndex)
			seenTensorIndices.add(tensorIndex)
		}
	}

	const coordinates: ScratchGradientCoordinate[] = []
	const seenCoords = new Set<string>()
	const cursor = { rng: seed >>> 0, tensorCursor: 0, attempts: 0 }
	const maxAttempts = targetCount * 32 + states.length
	while (coordinates.length < targetCount && cursor.attempts < maxAttempts) {
		cursor.attempts += 1
		const tensorIndex =
			chosenTensorSequence.length > 0
				? (chosenTensorSequence[cursor.tensorCursor % chosenTensorSequence.length] ?? 0)
				: cursor.tensorCursor % states.length
		cursor.tensorCursor += 1
		const state = states[tensorIndex]
		if (state === undefined || state.values.length === 0) {
			continue
		}
		const [elementIndex, nextRng] = pickTensorElementIndex(
			state,
			tokens,
			coordinates.length,
			cursor.rng,
		)
		cursor.rng = nextRng
		const key = `${tensorIndex}:${elementIndex}`
		if (seenCoords.has(key)) {
			continue
		}
		seenCoords.add(key)
		coordinates.push({ tensorIndex, elementIndex })
	}
	return Object.freeze(coordinates)
}

function cloneParameterStates(states: readonly ParameterState[]): ParameterState[] {
	return states.map((entry) => ({
		name: entry.name,
		shape: [...entry.shape],
		values: entry.values.slice(),
		first: entry.first.slice(),
		second: entry.second.slice(),
	}))
}

/**
 * Verifies analytical gradients from `KernelBackward` against central finite differences across sampled embedding, attention, FFN, and norm weights.
 *
 * @param options - Base GGUF bytes, digest, token probe sequence, and optional finite-difference parameters
 * @returns Recorded `ScratchGradient` summary when all checked entries agree within `SCRATCH_GRADIENT_LIMIT`
 */
export async function checkScratchGradients(
	options: ScratchGradientCheckOptions,
): Promise<ScratchGradient> {
	if (options.baseBytes.byteLength === 0) {
		throw new InferError('Checking scratch gradients requires non-empty base GGUF bytes.', {
			code: 'ARGUMENT',
			context: { byteLength: options.baseBytes.byteLength },
		})
	}
	const epsilon = options.epsilon ?? SCRATCH_GRADIENT_EPSILON
	if (!Number.isFinite(epsilon) || epsilon <= 0) {
		throw new InferError(`Gradient check epsilon must be finite and > 0, received ${epsilon}.`, {
			code: 'ARGUMENT',
			context: { epsilon },
		})
	}
	const samples = options.samples ?? SCRATCH_GRADIENT_SAMPLES
	checkPositiveSafeInteger(samples, 'samples')
	const seed = options.seed ?? 1
	checkUnsignedSeed(seed, 'seed')

	const limit = Math.max(options.tokens.length, 2)
	const header = readGGUFHeader(options.baseBytes)
	const architecture = readArchitecture(header.metadata)
	checkTokenSequence(options.tokens, architecture.vocabulary)

	const handle = await createScratchKernelHandle(options.baseBytes, limit, options.base)
	const state: { baseline: readonly ParameterState[] | undefined } = { baseline: undefined }
	try {
		await handle.backward.configure({
			mode: 'section',
			segment: limit,
			section: { targets: [...SCRATCH_LLAMA_TARGETS] },
		})
		const baseline = await handle.backward.snapshot()
		state.baseline = baseline

		const span: TokenSpan = { tokens: Uint32Array.from(options.tokens), prompt: 1 }
		await handle.backward.zero()
		await handle.backward.accumulate(span)
		await handle.backward.step({
			step: 1,
			rate: 0,
			decay: 0,
			first: 0,
			second: 0,
			epsilon: 1e-8,
			clip: 0,
		})
		const probed = await handle.backward.snapshot()
		await handle.backward.restore(baseline)

		const coordinates = selectScratchGradientCoordinates(probed, options.tokens, samples, seed)
		const working = cloneParameterStates(baseline)
		const metrics = { maxDelta: 0, checked: 0 }

		for (const coordinate of coordinates) {
			const baselineEntry = baseline[coordinate.tensorIndex]
			const probedEntry = probed[coordinate.tensorIndex]
			const workingEntry = working[coordinate.tensorIndex]
			if (baselineEntry === undefined || probedEntry === undefined || workingEntry === undefined) {
				continue
			}
			const original = baselineEntry.values[coordinate.elementIndex]
			const analytic = probedEntry.first[coordinate.elementIndex]
			if (original === undefined || analytic === undefined) {
				continue
			}
			const plusValue = Math.fround(original + epsilon)
			const minusValue = Math.fround(original - epsilon)
			const stepSpan = plusValue - minusValue
			if (stepSpan === 0) {
				throw new InferError(
					`Finite-difference perturbation collapsed to zero at ${baselineEntry.name}[${coordinate.elementIndex}].`,
					{
						code: 'ARGUMENT',
						context: {
							tensor: baselineEntry.name,
							index: coordinate.elementIndex,
							original,
							epsilon,
						},
					},
				)
			}

			workingEntry.values[coordinate.elementIndex] = plusValue
			await handle.backward.restore(working)
			await handle.backward.zero()
			const plusReading = await handle.backward.accumulate(span)

			workingEntry.values[coordinate.elementIndex] = minusValue
			await handle.backward.restore(working)
			await handle.backward.zero()
			const minusReading = await handle.backward.accumulate(span)

			workingEntry.values[coordinate.elementIndex] = original

			const numeric = (plusReading.loss - minusReading.loss) / stepSpan
			const scale = Math.max(1, Math.abs(numeric), Math.abs(analytic))
			const delta = Math.abs(numeric - analytic) / scale
			if (!Number.isFinite(delta)) {
				throw new InferError(
					`Non-finite gradient delta at ${baselineEntry.name}[${coordinate.elementIndex}].`,
					{
						code: 'FORMAT',
						context: {
							tensor: baselineEntry.name,
							index: coordinate.elementIndex,
							numeric,
							analytic,
						},
					},
				)
			}
			if (delta > metrics.maxDelta) {
				metrics.maxDelta = delta
			}
			metrics.checked += 1
		}

		if (metrics.maxDelta > SCRATCH_GRADIENT_LIMIT) {
			throw new InferError(
				`Max gradient relative delta ${metrics.maxDelta} exceeds SCRATCH_GRADIENT_LIMIT (${SCRATCH_GRADIENT_LIMIT}).`,
				{
					code: 'FORMAT',
					context: {
						base: options.base,
						entries: metrics.checked,
						delta: metrics.maxDelta,
						limit: SCRATCH_GRADIENT_LIMIT,
					},
				},
			)
		}

		return Object.freeze({
			base: options.base,
			backend: 'wasm',
			entries: metrics.checked,
			delta: metrics.maxDelta,
		})
	} finally {
		if (state.baseline !== undefined) {
			await handle.backward.restore(state.baseline)
		}
		await handle.backward.destroy()
		await handle.executor.destroy()
	}
}

function checkFiniteLossList(losses: readonly number[], label: string): void {
	for (let index = 0; index < losses.length; index += 1) {
		const value = losses[index]
		if (value === undefined || !Number.isFinite(value)) {
			throw new InferError(`${label} loss at step ${index + 1} is not finite: ${String(value)}.`, {
				code: 'ARGUMENT',
				context: { label, index, value },
			})
		}
	}
}

/**
 * Computes maximum step-wise loss disagreement in nats between two backend trajectories over identical optimizer steps.
 *
 * @param leftLosses - Ordered per-step losses from the first engine
 * @param rightLosses - Ordered per-step losses from the second engine
 * @param base - Base GGUF digest shared by both runs
 * @param backends - Compared backend identifiers (default `['wasm', 'webgpu']`)
 * @returns `ScratchAgreement` summary recording compared engines, step count, and max delta
 */
export function compareScratchBackendAgreement(
	leftLosses: readonly number[],
	rightLosses: readonly number[],
	base: Digest,
	backends?: readonly ScratchBackend[],
): ScratchAgreement {
	if (leftLosses.length === 0) {
		throw new InferError('Comparing backend agreement requires at least one step loss.', {
			code: 'ARGUMENT',
			context: { steps: leftLosses.length },
		})
	}
	if (leftLosses.length !== rightLosses.length) {
		throw new InferError(
			`Backend loss trajectory lengths differ: left=${leftLosses.length}, right=${rightLosses.length}.`,
			{
				code: 'ARGUMENT',
				context: { left: leftLosses.length, right: rightLosses.length },
			},
		)
	}
	checkFiniteLossList(leftLosses, 'left')
	checkFiniteLossList(rightLosses, 'right')

	const resolvedBackends: readonly ScratchBackend[] = backends ?? ['wasm', 'webgpu']
	if (resolvedBackends.length < 2) {
		throw new InferError('Comparing backend agreement requires at least two backend labels.', {
			code: 'ARGUMENT',
			context: { count: resolvedBackends.length },
		})
	}

	const state = { maxDelta: 0 }
	for (let index = 0; index < leftLosses.length; index += 1) {
		const left = leftLosses[index] ?? 0
		const right = rightLosses[index] ?? 0
		const diff = Math.abs(left - right)
		if (diff > state.maxDelta) {
			state.maxDelta = diff
		}
	}

	return Object.freeze({
		base,
		backends: Object.freeze([...resolvedBackends]),
		steps: leftLosses.length,
		delta: state.maxDelta,
	})
}

function resolveTrajectorySpans(options: {
	readonly spans?: readonly TokenSpan[]
	readonly rows?: readonly FinetuneRow[]
	readonly tokenizer?: TokenizerInterface
	readonly limit?: number
}): readonly TokenSpan[] {
	if (options.spans !== undefined) {
		if (options.spans.length === 0) {
			throw new InferError('Loss trajectory requires at least one TokenSpan.', {
				code: 'ARGUMENT',
			})
		}
		return options.spans
	}
	if (options.rows !== undefined && options.tokenizer !== undefined) {
		const limit = options.limit ?? FINETUNER_LIMIT
		checkPositiveSafeInteger(limit, 'limit')
		return admitFinetuneRows(options.rows, options.tokenizer, limit)
	}
	throw new InferError('Loss trajectory requires either spans or both rows and tokenizer.', {
		code: 'ARGUMENT',
	})
}

/**
 * Steps a `BackwardInterface` deterministically across fixed rows or token spans and records per-step mean cross-entropy loss in nats.
 *
 * @param options - Backward engine, fixed training spans or rows, step count, optional per-step batch size, and AdamW parameters
 * @returns Immutable list of per-step mean training losses in nats
 */
export async function runScratchLossTrajectory(options: {
	readonly backward: BackwardInterface
	readonly spans?: readonly TokenSpan[]
	readonly rows?: readonly FinetuneRow[]
	readonly tokenizer?: TokenizerInterface
	readonly limit?: number
	readonly steps?: number
	readonly batch?: number
	readonly segment?: number
	readonly rate?: number
	readonly decay?: number
	readonly first?: number
	readonly second?: number
	readonly epsilon?: number
	readonly clip?: number
	readonly configure?: boolean
}): Promise<readonly number[]> {
	const steps = options.steps ?? SCRATCH_AGREEMENT_STEPS
	checkPositiveSafeInteger(steps, 'steps')
	const batchSize = options.batch
	if (batchSize !== undefined) {
		checkPositiveSafeInteger(batchSize, 'batch')
	}
	const rate = options.rate ?? FINETUNER_RATE
	const decay = options.decay ?? FINETUNER_DECAY
	const first = options.first ?? FINETUNER_FIRST
	const second = options.second ?? FINETUNER_SECOND
	const epsilon = options.epsilon ?? FINETUNER_EPSILON
	const clip = options.clip ?? FINETUNER_CLIP
	const spans = resolveTrajectorySpans(options)
	if (batchSize !== undefined) {
		const expectedSpans = steps * batchSize
		if (spans.length !== expectedSpans) {
			throw new InferError(
				`Loss trajectory with batch=${batchSize} and steps=${steps} expects ${expectedSpans} spans, received ${spans.length}.`,
				{
					code: 'ARGUMENT',
					context: {
						batch: batchSize,
						steps,
						expected: expectedSpans,
						actual: spans.length,
					},
				},
			)
		}
	}

	if (options.configure === true) {
		if (options.segment !== undefined) {
			checkPositiveSafeInteger(options.segment, 'segment')
		}
		await options.backward.configure({
			mode: 'section',
			...(options.segment === undefined ? {} : { segment: options.segment }),
			section: { targets: [...SCRATCH_LLAMA_TARGETS] },
		})
	}

	const losses: number[] = []
	for (let step = 1; step <= steps; step += 1) {
		await options.backward.zero()
		const stepSpans =
			batchSize === undefined ? spans : spans.slice((step - 1) * batchSize, step * batchSize)
		const batch = { lossWeighted: 0, tokens: 0 }
		for (const span of stepSpans) {
			const reading = await options.backward.accumulate(span)
			batch.lossWeighted += reading.loss * reading.count
			batch.tokens += reading.count
		}
		await options.backward.step({
			step,
			rate,
			decay,
			first,
			second,
			epsilon,
			clip,
			scale: 1 / (batchSize ?? spans.length),
		})
		losses.push(batch.tokens > 0 ? batch.lossWeighted / batch.tokens : 0)
	}
	return Object.freeze(losses)
}

/**
 * Reads step-1 analytical gradients across all tied `llama` section targets over fixed token spans without mutating weights.
 *
 * @remarks
 * Calls `configure` in `'section'` mode across `SCRATCH_LLAMA_TARGETS`, snapshots initial parameter state, accumulates gradients across `options.spans`, runs one zero-rate AdamW step to materialize unclipped gradients in `first`, and restores the baseline snapshot in `finally`. Options: `backward` (`BackwardInterface`), `spans` (`readonly TokenSpan[]`), and `segment` (positive activation checkpoint segment width).
 *
 * @param options - Backward engine, fixed token spans, and activation checkpoint segment size
 * @returns Immutable list of per-tensor gradient entries ordered by `BackwardInterface.snapshot()`
 *
 * @example
 * ```ts
 * const tensors = await readScratchStepGradient({ backward, spans, segment: 128 })
 * tensors.length // 56
 * ```
 */
export async function readScratchStepGradient(options: {
	readonly backward: BackwardInterface
	readonly spans: readonly TokenSpan[]
	readonly segment: number
}): Promise<readonly ScratchGradientTensor[]> {
	if (options.spans.length === 0) {
		throw new InferError('Reading step-1 gradients requires at least one TokenSpan.', {
			code: 'ARGUMENT',
			context: { spans: options.spans.length },
		})
	}
	checkPositiveSafeInteger(options.segment, 'segment')
	await options.backward.configure({
		mode: 'section',
		segment: options.segment,
		section: { targets: [...SCRATCH_LLAMA_TARGETS] },
	})
	const baseline = await options.backward.snapshot()
	try {
		await options.backward.zero()
		for (const span of options.spans) {
			await options.backward.accumulate(span)
		}
		await options.backward.step({
			step: 1,
			rate: 0,
			decay: 0,
			first: 0,
			second: 0,
			epsilon: 1e-8,
			clip: 0,
			scale: 1 / options.spans.length,
		})
		const probed = await options.backward.snapshot()
		return Object.freeze(
			probed.map((entry) =>
				Object.freeze({
					name: entry.name,
					values: Object.freeze(Array.from(entry.first)),
				}),
			),
		)
	} finally {
		await options.backward.restore(baseline)
	}
}

/**
 * Compares step-1 analytical gradient tensors elementwise between two engines on a shared base file.
 *
 * @remarks
 * Verifies identical tensor counts, ordered tensor names, matching element lengths, and finite entries across both gradient readouts, returning the maximum elementwise absolute difference alongside the worst tensor name.
 *
 * @param left - Ordered gradient tensors from the first engine
 * @param right - Ordered gradient tensors from the second engine
 * @param base - Base GGUF digest shared by both runs
 * @param backends - Compared backend identifiers (default `['wasm', 'webgpu']`)
 * @returns `ScratchGradientParity` summary recording tensor count, entry count, max delta, and worst tensor name
 *
 * @example
 * ```ts
 * const parity = compareScratchGradientParity(wasmGrads, webgpuGrads, baseDigest)
 * parity.delta <= 1e-5 // true
 * ```
 */
export function compareScratchGradientParity(
	left: readonly ScratchGradientTensor[],
	right: readonly ScratchGradientTensor[],
	base: Digest,
	backends?: readonly ScratchBackend[],
): ScratchGradientParity {
	const firstTensor = left[0]
	if (firstTensor === undefined) {
		throw new InferError('Comparing gradient parity requires at least one gradient tensor.', {
			code: 'ARGUMENT',
			context: { tensors: left.length },
		})
	}
	if (left.length !== right.length) {
		throw new InferError(
			`Gradient tensor counts differ: left=${left.length}, right=${right.length}.`,
			{
				code: 'FORMAT',
				context: { left: left.length, right: right.length },
			},
		)
	}
	const resolvedBackends: readonly ScratchBackend[] = backends ?? ['wasm', 'webgpu']
	if (resolvedBackends.length < 2) {
		throw new InferError('Comparing gradient parity requires at least two backend labels.', {
			code: 'ARGUMENT',
			context: { count: resolvedBackends.length },
		})
	}

	let totalEntries = 0
	let maxDelta = 0
	let tensorName = firstTensor.name
	for (let tensorIndex = 0; tensorIndex < left.length; tensorIndex += 1) {
		const leftTensor = left[tensorIndex]
		const rightTensor = right[tensorIndex]
		if (leftTensor === undefined || rightTensor === undefined) {
			throw new InferError(`Missing gradient tensor at index ${tensorIndex}.`, {
				code: 'FORMAT',
				context: { tensorIndex },
			})
		}
		if (leftTensor.name !== rightTensor.name) {
			throw new InferError(
				`Gradient tensor name mismatch at index ${tensorIndex}: left=${leftTensor.name}, right=${rightTensor.name}.`,
				{
					code: 'FORMAT',
					context: { tensorIndex, left: leftTensor.name, right: rightTensor.name },
				},
			)
		}
		if (leftTensor.values.length !== rightTensor.values.length) {
			throw new InferError(
				`Gradient tensor ${leftTensor.name} length mismatch: left=${leftTensor.values.length}, right=${rightTensor.values.length}.`,
				{
					code: 'FORMAT',
					context: {
						tensor: leftTensor.name,
						left: leftTensor.values.length,
						right: rightTensor.values.length,
					},
				},
			)
		}
		for (let entryIndex = 0; entryIndex < leftTensor.values.length; entryIndex += 1) {
			const leftValue = leftTensor.values[entryIndex]
			const rightValue = rightTensor.values[entryIndex]
			if (leftValue === undefined || !Number.isFinite(leftValue)) {
				throw new InferError(
					`Left gradient entry ${leftTensor.name}[${entryIndex}] is not finite: ${String(leftValue)}.`,
					{
						code: 'ARGUMENT',
						context: { side: 'left', tensor: leftTensor.name, index: entryIndex, value: leftValue },
					},
				)
			}
			if (rightValue === undefined || !Number.isFinite(rightValue)) {
				throw new InferError(
					`Right gradient entry ${rightTensor.name}[${entryIndex}] is not finite: ${String(rightValue)}.`,
					{
						code: 'ARGUMENT',
						context: {
							side: 'right',
							tensor: rightTensor.name,
							index: entryIndex,
							value: rightValue,
						},
					},
				)
			}
			const delta = Math.abs(leftValue - rightValue)
			totalEntries += 1
			if (delta > maxDelta) {
				maxDelta = delta
				tensorName = leftTensor.name
			}
		}
	}

	return Object.freeze({
		base,
		backends: Object.freeze([...resolvedBackends]),
		tensors: left.length,
		entries: totalEntries,
		delta: maxDelta,
		tensor: tensorName,
	})
}

function resolveCanaryEosId(tokenizer: TokenizerInterface): number {
	if (tokenizer.end !== undefined) {
		return tokenizer.end
	}
	const firstEnd = tokenizer.ends[0]
	if (firstEnd !== undefined) {
		return firstEnd
	}
	const encoded = tokenizer.encode(SCRATCH_SPECIALS.eos)
	const tail = encoded[encoded.length - 1]
	if (tail !== undefined) {
		return tail
	}
	throw new InferError('Canary evaluation requires a tokenizer end-of-sequence token id.', {
		code: 'ARGUMENT',
	})
}

function validateCanaryEncoding(
	prompt: string,
	completion: string,
	tokenizer: TokenizerInterface,
	vocabulary: number,
): void {
	const promptIds = tokenizer.encode(prompt)
	const full = `${prompt}${completion}`
	const fullIds = tokenizer.encode(full)
	if (promptIds.length === 0 || fullIds.length <= promptIds.length) {
		throw new InferError('Canary pair failed non-empty prompt-completion boundary check.', {
			code: 'FORMAT',
		})
	}
	for (let index = 0; index < promptIds.length; index += 1) {
		if (fullIds[index] !== promptIds[index]) {
			throw new InferError('Canary pair failed prompt-completion prefix token boundary check.', {
				code: 'FORMAT',
			})
		}
	}
	for (const id of fullIds) {
		if (!Number.isSafeInteger(id) || id < 0 || id >= vocabulary) {
			throw new InferError(`Canary token id ${id} falls outside vocabulary [0, ${vocabulary}).`, {
				code: 'FORMAT',
				context: { id, vocabulary },
			})
		}
	}
}

async function buildCanaryDataset(
	tokenizer: TokenizerInterface,
	vocabulary: number,
): Promise<{
	readonly trainRows: readonly FinetuneRow[]
	readonly evalPairs: readonly ScratchCanaryPair[]
}> {
	const trainRows: FinetuneRow[] = []
	const evalPairs: ScratchCanaryPair[] = []
	for (let batchIndex = 0; batchIndex < CANARY_BATCH_TAGS.length; batchIndex += 1) {
		const batchTag = CANARY_BATCH_TAGS[batchIndex]
		if (batchTag === undefined) continue
		for (let seqIndex = 0; seqIndex < CANARY_SEQ_TAGS.length; seqIndex += 1) {
			const seqTag = CANARY_SEQ_TAGS[seqIndex]
			if (seqTag === undefined) continue
			for (let codeIndex = 0; codeIndex < CANARY_CODES.length; codeIndex += 1) {
				const code = CANARY_CODES[codeIndex]
				if (code === undefined) continue
				const prompt = `${batchTag} ${seqTag} ${code}:`
				const goldJson = `{"k":${code}}`
				const completion = `${goldJson}${SCRATCH_SPECIALS.eos}`
				validateCanaryEncoding(prompt, completion, tokenizer, vocabulary)
				if ((batchIndex + seqIndex) % 2 === 0) {
					const digest = await digestBytes(UTF8_ENCODER.encode(`${prompt}${completion}`))
					const provenance: RowProvenance = Object.freeze({
						source: 'orkestrel-scratch-canary',
						licence: 'MIT',
						generator: 'orkestrel-scratch-canary',
						date: CANARY_PROVENANCE_DATE,
						digest,
					})
					checkRowProvenance(provenance)
					trainRows.push(
						Object.freeze({
							prompt,
							completion,
							label: code,
							provenance,
						}),
					)
				} else {
					evalPairs.push(Object.freeze({ prompt, goldJson, completion }))
				}
			}
		}
	}
	if (trainRows.length === 0 || evalPairs.length === 0) {
		throw new InferError('Canary dataset must yield non-empty train and held-out eval sets.', {
			code: 'FORMAT',
		})
	}
	return { trainRows: Object.freeze(trainRows), evalPairs: Object.freeze(evalPairs) }
}

function selectGreedyToken(logits: Float32Array): number {
	const best = { id: 0, value: Number.NEGATIVE_INFINITY }
	for (let index = 0; index < logits.length; index += 1) {
		const value = logits[index]
		if (value !== undefined && value > best.value) {
			best.value = value
			best.id = index
		}
	}
	return best.id
}

async function evaluateCanaryExact(
	foldedBytes: Uint8Array<ArrayBuffer>,
	evalPairs: readonly ScratchCanaryPair[],
	tokenizer: TokenizerInterface,
	limit: number,
): Promise<number> {
	const eosId = resolveCanaryEosId(tokenizer)
	const stopIds = new Set<number>([eosId, ...tokenizer.ends])
	const backbone = await createBackbone(new MemorySource(foldedBytes), {
		executor: createSerialExecutor(),
		strict: true,
		limit,
	})
	try {
		const stats = { exact: 0 }
		for (const pair of evalPairs) {
			const promptIds = tokenizer.encode(pair.prompt)
			const maxSteps = tokenizer.encode(pair.completion).length + 4
			const sequence = [...promptIds]
			const generated: number[] = []
			const run = { stoppedOnEos: false }
			for (let step = 0; step < maxSteps; step += 1) {
				const logits = await backbone.predict(sequence)
				const nextToken = selectGreedyToken(logits)
				if (stopIds.has(nextToken)) {
					run.stoppedOnEos = true
					break
				}
				generated.push(nextToken)
				sequence.push(nextToken)
			}
			if (run.stoppedOnEos && tokenizer.decode(generated) === pair.goldJson) {
				stats.exact += 1
			}
		}
		return stats.exact
	} finally {
		await backbone.destroy()
	}
}

/**
 * Fits a tied `d96x6` base with `Finetuner` on a deterministic closed-schema single-field canary task, folds the section, and evaluates held-out exact accuracy against `SCRATCH_CANARY_SHARE`.
 *
 * @param options - Optional rung override, tokenizer, seed, step count, backend label, and optional external backward engine
 * @returns `ScratchCanaryResult` reporting exact count, total held-out pairs, pass status, steps run, and final training loss
 */
export async function runScratchCanary(options: {
	readonly rung?: ScratchRung
	readonly tokenizer: TokenizerInterface
	readonly seed?: number
	readonly steps?: number
	readonly backend?: ScratchBackend
	readonly backward?: BackwardInterface
}): Promise<ScratchCanaryResult> {
	const spec = options.rung ?? readScratchRungSpec(1)
	const seed = options.seed ?? 1
	checkUnsignedSeed(seed, 'seed')
	const steps = options.steps ?? CANARY_DEFAULT_STEPS
	checkPositiveSafeInteger(steps, 'steps')
	const backend = options.backend ?? 'wasm'

	const architecture = buildScratchArchitecture(spec)
	const { trainRows, evalPairs } = await buildCanaryDataset(
		options.tokenizer,
		architecture.vocabulary,
	)
	const baseBytes = buildInitialGGUF({
		architecture,
		context: spec.context,
		metadata: buildScratchProbeMetadata(architecture.vocabulary),
		seed,
	})
	const baseDigest = await digestBytes(baseBytes)
	const canaryLimit = Math.min(spec.context, CANARY_MAX_LIMIT)
	const ownedHandle =
		options.backward === undefined
			? await createScratchKernelHandle(baseBytes, canaryLimit, baseDigest)
			: undefined
	const backward = options.backward ?? ownedHandle?.backward
	if (backward === undefined) {
		throw new InferError('Failed to resolve backward engine for canary verification.', {
			code: 'ARGUMENT',
		})
	}

	try {
		const finetuner = new Finetuner({
			mode: 'section',
			backward,
			tokenizer: options.tokenizer,
			architecture,
			base: baseDigest,
			rows: trainRows,
			section: {
				layers: Array.from({ length: architecture.layers }, (_, index) => index),
				targets: [...SCRATCH_LLAMA_TARGETS],
				norms: true,
				format: 'F32',
			},
			optimizer: {
				rate: 3e-3,
				warmup: 2,
				schedule: 'constant',
				decay: 0,
				clip: 1,
			},
			loop: {
				batch: trainRows.length,
				steps,
				segment: 64,
				limit: canaryLimit,
				seed,
			},
		})
		const result = await finetuner.execute()
		const weightsDigest = await digestBytes(result.bytes)
		const trainTokens = result.history.reduce((sum, entry) => sum + entry.tokens, 0)
		const folded = await foldScratchSeal({
			baseBytes,
			sectionBytes: result.bytes,
			base: baseDigest,
			weights: weightsDigest,
			manifest: result.dataset,
			rung: spec.rung,
			lineage: 1,
			arm: 'direct',
			backend,
			steps: result.step,
			tokens: trainTokens,
		})
		const exact = await evaluateCanaryExact(folded.bytes, evalPairs, options.tokenizer, canaryLimit)
		const total = evalPairs.length
		const finalLoss = result.history[result.history.length - 1]?.loss ?? result.loss
		return Object.freeze({
			exact,
			total,
			passed: exact / total >= SCRATCH_CANARY_SHARE,
			steps: result.step,
			finalLoss,
		})
	} finally {
		if (ownedHandle !== undefined) {
			await ownedHandle.backward.destroy()
			await ownedHandle.executor.destroy()
		}
	}
}
