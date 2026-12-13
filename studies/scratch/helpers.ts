import type {
	Architecture,
	BackboneInterface,
	ForwardResult,
	GGUFTensor,
	GGUFValue,
	SectionEntry,
	SectionInterface,
} from '@orkestrel/infer'
import type { ScratchBackend, ScratchLatencyProbeResult, ScratchRung } from './types.ts'
import { isRecord } from '@orkestrel/contract'
import {
	buildByteTable,
	computeElements,
	GGUF_ALIGNMENT,
	GGUF_KEYS,
	InferError,
	isInferError,
	listLlamaTensors,
	LLAMA_THETA,
	readArchitecture,
	readGGUFHeader,
	ROUND_ROWS,
	TOKEN_TYPES,
} from '@orkestrel/infer'
import { stepRandom } from '@orkestrel/train'
import {
	SCRATCH_EPSILON,
	SCRATCH_HEAD,
	SCRATCH_LATENCY_TOKENS,
	SCRATCH_OVERHEAD,
	SCRATCH_PAIR_DECODE,
	SCRATCH_PAIR_PROMPTS,
	SCRATCH_PAIR_SAMPLES,
	SCRATCH_RECORD_MARKER,
	SCRATCH_RUNGS,
	SCRATCH_SPECIALS,
	SCRATCH_VOCABULARY,
} from './constants.ts'

/**
 * Builds the `tokenizer_config.json` text used alongside the scratch tokenizer definition.
 *
 * @returns The serialized `tokenizer_config.json` string
 *
 * @example
 * ```ts
 * JSON.parse(buildScratchTokenizerConfig()).bos_token // '<|bos|>'
 * ```
 */
export function buildScratchTokenizerConfig(): string {
	return JSON.stringify({
		tokenizer_class: 'PreTrainedTokenizerFast',
		bos_token: SCRATCH_SPECIALS.bos,
		eos_token: SCRATCH_SPECIALS.eos,
		pad_token: SCRATCH_SPECIALS.eos,
		add_bos_token: false,
	})
}

/**
 * Builds the tied `llama` `Architecture` descriptor for a ladder rung.
 *
 * @param rung - The ladder rung specification
 * @returns The matching `llama` architecture descriptor
 *
 * @example
 * ```ts
 * buildScratchArchitecture(SCRATCH_RUNGS[0]).dimension // 96
 * ```
 */
export function buildScratchArchitecture(rung: ScratchRung): Architecture {
	return {
		family: 'llama',
		dimension: rung.dimension,
		layers: rung.layers,
		queries: rung.queries,
		groups: rung.groups,
		width: rung.width,
		head: SCRATCH_HEAD,
		rotary: SCRATCH_HEAD,
		vocabulary: SCRATCH_VOCABULARY,
		theta: LLAMA_THETA,
		epsilon: SCRATCH_EPSILON,
	}
}

function computeScratchTokenCrossEntropy(
	logits: Float32Array,
	target: number | undefined,
	position: number,
): number {
	if (target === undefined || !Number.isSafeInteger(target) || target < 0) {
		throw new InferError(`Target token ${String(target)} is invalid.`, {
			code: 'ARGUMENT',
			context: { position, target },
		})
	}
	const targetLogit = logits[target]
	if (targetLogit === undefined) {
		throw new InferError(`Target token ${target} is outside logits length ${logits.length}.`, {
			code: 'ARGUMENT',
			context: { position, target, vocabulary: logits.length },
		})
	}
	let maxLogit = Number.NEGATIVE_INFINITY
	for (let index = 0; index < logits.length; index += 1) {
		const value = logits[index]
		if (value !== undefined && value > maxLogit) {
			maxLogit = value
		}
	}
	let sumExp = 0
	for (let index = 0; index < logits.length; index += 1) {
		const value = logits[index]
		if (value !== undefined) {
			sumExp += Math.exp(value - maxLogit)
		}
	}
	return maxLogit + Math.log(sumExp) - targetLogit
}

async function readScratchInitialVerifyRound(
	backbone: BackboneInterface,
	sequence: readonly number[],
	count: number,
): Promise<ForwardResult | undefined> {
	const verify = backbone.verify
	if (verify === undefined) {
		return undefined
	}
	try {
		return await verify.call(backbone, sequence, count)
	} catch (error) {
		if (isInferError(error) && error.code === 'UNSUPPORTED') {
			return undefined
		}
		throw error
	}
}

function accumulateScratchVerifyRoundLoss(
	initialTotal: number,
	round: ForwardResult,
	tokens: readonly number[],
	start: number,
	count: number,
): number {
	let totalLoss = initialTotal
	for (let offset = 0; offset < count; offset += 1) {
		const logits = round.logits[offset]
		if (logits === undefined) {
			throw new InferError(
				`Backbone verify omitted logits at round offset ${offset} of ${count}.`,
				{ code: 'FORMAT', context: { offset, count } },
			)
		}
		const position = start + offset
		totalLoss += computeScratchTokenCrossEntropy(logits, tokens[position + 1], position + 1)
	}
	return totalLoss
}

/**
 * Computes mean next-token cross-entropy loss in nats across `tokens` using `backbone.verify` in `ROUND_ROWS` chunks (falling back to `backbone.predict` when `verify` is absent or unsupported by the loaded forward).
 *
 * @param backbone - Loaded backbone instance
 * @param tokens - Token sequence of length at least 2
 * @returns Mean next-token cross-entropy loss in nats
 *
 * @example
 * ```ts
 * const loss = await computeScratchSequenceLoss(backbone, [1, 2, 3])
 * ```
 */
export async function computeScratchSequenceLoss(
	backbone: BackboneInterface,
	tokens: readonly number[],
): Promise<number> {
	if (tokens.length < 2) {
		throw new InferError(
			`Computing sequence loss requires at least 2 tokens, received ${tokens.length}.`,
			{ code: 'ARGUMENT', context: { length: tokens.length } },
		)
	}
	const steps = tokens.length - 1
	const firstCount = Math.min(ROUND_ROWS, steps)
	const firstRound = await readScratchInitialVerifyRound(
		backbone,
		tokens.slice(0, firstCount),
		firstCount,
	)
	if (firstRound !== undefined && backbone.verify !== undefined) {
		let totalLoss = accumulateScratchVerifyRoundLoss(0, firstRound, tokens, 0, firstCount)
		for (let start = firstCount; start < steps; start += ROUND_ROWS) {
			const count = Math.min(ROUND_ROWS, steps - start)
			const round = await backbone.verify(tokens.slice(0, start + count), count)
			totalLoss = accumulateScratchVerifyRoundLoss(totalLoss, round, tokens, start, count)
		}
		return totalLoss / steps
	}
	let totalLoss = 0
	for (let position = 0; position < steps; position += 1) {
		const logits = await backbone.predict(tokens.slice(0, position + 1))
		totalLoss += computeScratchTokenCrossEntropy(logits, tokens[position + 1], position + 1)
	}
	return totalLoss / steps
}

/**
 * Resolves the specification entry for rung `1` or `2`.
 *
 * @param rung - One-based ladder rung number
 * @returns The matching ladder rung specification
 */
export function readScratchRungSpec(rung: 1 | 2): ScratchRung {
	const spec = SCRATCH_RUNGS[rung - 1]
	if (spec === undefined) {
		throw new InferError(`Unknown scratch rung ${rung}.`, {
			code: 'ARGUMENT',
			context: { rung },
		})
	}
	return spec
}

/**
 * Counts trainable scalar parameters across the tied `llama` tensor set.
 *
 * @param architecture - The tied `llama` architecture descriptor
 * @returns Total scalar parameter count
 */
export function computeScratchParameterCount(architecture: Architecture): number {
	return listLlamaTensors(architecture, true).reduce(
		(total, [, , dimensions]) => total + computeElements(dimensions),
		0,
	)
}

/**
 * Estimates training FLOPs per token (`6 * params + 12 * context * dimension * layers`).
 *
 * @param architecture - The tied `llama` architecture descriptor
 * @param context - Sequence context length in tokens
 * @returns Estimated FLOPs per training token
 */
export function computeScratchTokenFlops(architecture: Architecture, context: number): number {
	if (!Number.isSafeInteger(context) || context <= 0) {
		throw new InferError(`Context length ${context} must be a positive safe integer.`, {
			code: 'ARGUMENT',
			context: { context },
		})
	}
	return (
		6 * computeScratchParameterCount(architecture) +
		12 * context * architecture.dimension * architecture.layers
	)
}

/**
 * Computes projected GPU wall-clock hours for `tokens` at `rate` tokens per second.
 *
 * @param tokens - Total token budget
 * @param rate - Throughput in tokens per second
 * @param overhead - Multiplicative overhead factor (default `SCRATCH_OVERHEAD`)
 * @returns Projected GPU hours
 */
export function computeScratchProjectedHours(
	tokens: number,
	rate: number,
	overhead = SCRATCH_OVERHEAD,
): number {
	if (!Number.isFinite(tokens) || tokens < 0) {
		throw new InferError(`Token count ${tokens} must be a finite non-negative number.`, {
			code: 'ARGUMENT',
			context: { tokens },
		})
	}
	if (!Number.isFinite(rate) || rate <= 0) {
		throw new InferError(`Token rate ${rate} must be a finite positive number.`, {
			code: 'ARGUMENT',
			context: { rate },
		})
	}
	if (!Number.isFinite(overhead) || overhead <= 0) {
		throw new InferError(`Overhead factor ${overhead} must be a finite positive number.`, {
			code: 'ARGUMENT',
			context: { overhead },
		})
	}
	return (tokens / rate / 3600) * overhead
}

/**
 * Computes the exact median of a non-empty array of finite numbers without mutating the input.
 *
 * @param values - Non-empty list of finite numbers
 * @returns Exact median value
 */
export function computeScratchMedian(values: readonly number[]): number {
	if (values.length === 0) {
		throw new InferError('Computing a median requires at least one value.', {
			code: 'ARGUMENT',
			context: { length: values.length },
		})
	}
	for (let index = 0; index < values.length; index += 1) {
		const value = values[index]
		if (value === undefined || !Number.isFinite(value)) {
			throw new InferError(`Median entry at index ${index} is not a finite number.`, {
				code: 'ARGUMENT',
				context: { index, value },
			})
		}
	}
	const sorted = [...values].sort((left, right) => left - right)
	const count = sorted.length
	if (count % 2 === 1) {
		return sorted[(count - 1) / 2] ?? 0
	}
	const lower = sorted[count / 2 - 1] ?? 0
	const upper = sorted[count / 2] ?? 0
	return (lower + upper) / 2
}

/**
 * Generates deterministic non-special token ids in `[0, vocabulary - 2)` using `stepRandom`.
 *
 * @param length - Number of token ids to generate (`>= 1`)
 * @param vocabulary - Vocabulary size (`>= 4`)
 * @param seed - Unsigned 32-bit PRNG seed
 * @returns Deterministic token id array
 */
export function buildScratchRandomTokens(
	length: number,
	vocabulary: number,
	seed: number,
): readonly number[] {
	if (!Number.isSafeInteger(length) || length < 1) {
		throw new InferError(`Token sequence length ${length} must be a positive safe integer.`, {
			code: 'ARGUMENT',
			context: { length },
		})
	}
	if (!Number.isSafeInteger(vocabulary) || vocabulary < 4) {
		throw new InferError(`Vocabulary size ${vocabulary} must be at least 4.`, {
			code: 'ARGUMENT',
			context: { vocabulary },
		})
	}
	if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0xffff_ffff) {
		throw new InferError(`Seed ${seed} must be an unsigned 32-bit integer.`, {
			code: 'ARGUMENT',
			context: { seed },
		})
	}
	const span = vocabulary - 2
	const tokens: number[] = []
	let state = seed
	for (let index = 0; index < length; index += 1) {
		const [value, next] = stepRandom(state)
		state = next
		tokens.push(Math.floor(value * span))
	}
	return Object.freeze(tokens)
}

/**
 * Builds synthetic GGUF tokenizer metadata for fast probe models with `smollm` pre-tokenization.
 *
 * @param vocabulary - Total vocabulary size (default `SCRATCH_VOCABULARY`, must be `>= 258`)
 * @returns GGUF metadata map accepted by `createTokenizer` and `buildInitialGGUF`
 */
export function buildScratchProbeMetadata(
	vocabulary = SCRATCH_VOCABULARY,
): ReadonlyMap<string, GGUFValue> {
	if (!Number.isSafeInteger(vocabulary) || vocabulary < 258) {
		throw new InferError(`Probe vocabulary size ${vocabulary} must be at least 258.`, {
			code: 'ARGUMENT',
			context: { vocabulary },
		})
	}
	const byteTable = buildByteTable()
	const tokens: string[] = []
	const types: number[] = []
	const contentLimit = vocabulary - 2
	for (let index = 0; index < contentLimit; index += 1) {
		const byteToken = index < byteTable.length ? byteTable[index] : undefined
		tokens.push(byteToken ?? `tok_${index}`)
		types.push(TOKEN_TYPES.normal)
	}
	tokens.push(SCRATCH_SPECIALS.bos, SCRATCH_SPECIALS.eos)
	types.push(TOKEN_TYPES.control, TOKEN_TYPES.control)
	return new Map<string, GGUFValue>([
		[GGUF_KEYS.model, { encoding: 'string', value: 'gpt2' }],
		[GGUF_KEYS.pre, { encoding: 'string', value: 'smollm' }],
		[GGUF_KEYS.tokens, { encoding: 'array', element: 'string', value: tokens }],
		[GGUF_KEYS.types, { encoding: 'array', element: 'uint32', value: types }],
		[GGUF_KEYS.merges, { encoding: 'array', element: 'string', value: [] }],
		[GGUF_KEYS.begin, { encoding: 'uint32', value: vocabulary - 2 }],
		[GGUF_KEYS.end, { encoding: 'uint32', value: vocabulary - 1 }],
		[GGUF_KEYS.prepend, { encoding: 'bool', value: false }],
		[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
	])
}

function selectScratchGreedyToken(logits: Float32Array): number {
	const best = { id: 0, value: Number.NEGATIVE_INFINITY }
	for (let index = 0; index < logits.length; index += 1) {
		const logit = logits[index]
		if (logit !== undefined && logit > best.value) {
			best.value = logit
			best.id = index
		}
	}
	return best.id
}

/**
 * Measures steady-state per-token decode latency and serial pair-equivalent latency on a loaded backbone.
 *
 * @param backbone - Loaded forward backbone
 * @param rung - One-based ladder rung number
 * @param backend - Engine identifier recorded in the result
 * @param context - Context window size in tokens
 * @returns Steady-state decode and pair-equivalent latency measurements
 */
export async function measureScratchBackboneLatency(
	backbone: BackboneInterface,
	rung: 1 | 2,
	backend: ScratchBackend,
	context: number,
): Promise<ScratchLatencyProbeResult> {
	await backbone.predict([0, 1, 2])
	const prefillTokens = buildScratchRandomTokens(
		SCRATCH_LATENCY_TOKENS,
		SCRATCH_VOCABULARY,
		2000 + rung,
	)
	const prefillLogits = await backbone.predict(prefillTokens)
	const decodeSequence = [...prefillTokens, selectScratchGreedyToken(prefillLogits)]
	const decodeMs: number[] = []
	for (let step = 0; step < SCRATCH_LATENCY_TOKENS; step += 1) {
		const startedAt = performance.now()
		const logits = await backbone.predict(decodeSequence)
		decodeMs.push(performance.now() - startedAt)
		decodeSequence.push(selectScratchGreedyToken(logits))
	}

	const promptTokens = SCRATCH_PAIR_PROMPTS[rung]
	if (promptTokens === undefined) {
		throw new InferError(`Missing SCRATCH_PAIR_PROMPTS entry for rung ${rung}.`, {
			code: 'ARGUMENT',
			context: { rung },
		})
	}
	const pairMs: number[] = []
	const prefillMsList: number[] = []
	const decodeTotalMsList: number[] = []
	for (let sampleIndex = 0; sampleIndex < SCRATCH_PAIR_SAMPLES; sampleIndex += 1) {
		const prompt = [
			sampleIndex + 10,
			...buildScratchRandomTokens(
				promptTokens - 1,
				SCRATCH_VOCABULARY,
				5000 + rung * 100 + sampleIndex,
			),
		]
		const prefillStart = performance.now()
		const firstLogits = await backbone.predict(prompt)
		const prefillMs = performance.now() - prefillStart
		const pairSequence = [...prompt, selectScratchGreedyToken(firstLogits)]
		const decodeStart = performance.now()
		for (let step = 0; step < SCRATCH_PAIR_DECODE; step += 1) {
			const logits = await backbone.predict(pairSequence)
			pairSequence.push(selectScratchGreedyToken(logits))
		}
		const decodeTotalMs = performance.now() - decodeStart
		prefillMsList.push(prefillMs)
		decodeTotalMsList.push(decodeTotalMs)
		pairMs.push(prefillMs + decodeTotalMs)
	}

	return {
		latency: {
			rung,
			backend,
			context,
			tokens: SCRATCH_LATENCY_TOKENS,
			milliseconds: computeScratchMedian(decodeMs),
		},
		pair: {
			rung,
			backend,
			promptTokens,
			decodeTokens: SCRATCH_PAIR_DECODE,
			samples: SCRATCH_PAIR_SAMPLES,
			medianPairMs: computeScratchMedian(pairMs),
			medianPrefillMs: computeScratchMedian(prefillMsList),
			medianDecodeMs: computeScratchMedian(decodeTotalMsList),
		},
	}
}

/**
 * Splits a rendered scratch example on `SCRATCH_RECORD_MARKER` into prompt and supervised completion strings.
 *
 * @param rendered - Rendered plain-text training example
 * @returns Tuple `[prompt, completion]` where `prompt` ends with `SCRATCH_RECORD_MARKER`
 */
export function splitScratchExamplePromptCompletion(
	rendered: string,
): readonly [prompt: string, completion: string] {
	const markerIndex = rendered.lastIndexOf(SCRATCH_RECORD_MARKER)
	if (markerIndex < 0) {
		throw new InferError('Rendered scratch example does not contain SCRATCH_RECORD_MARKER.', {
			code: 'FORMAT',
		})
	}
	const splitAt = markerIndex + SCRATCH_RECORD_MARKER.length
	const prompt = rendered.slice(0, splitAt)
	const completion = rendered.slice(splitAt)
	if (prompt.length === 0 || completion.length === 0) {
		throw new InferError('Rendered scratch example prompt and completion must both be non-empty.', {
			code: 'FORMAT',
		})
	}
	return Object.freeze([prompt, completion] as const)
}

function equalScratchStructuredValue(left: unknown, right: unknown): boolean {
	if (Object.is(left, right)) return true
	if (Array.isArray(left)) {
		if (!Array.isArray(right) || left.length !== right.length) return false
		return left.every((item, index) => equalScratchStructuredValue(item, right[index]))
	}
	if (!isRecord(left) || !isRecord(right)) return false
	const leftKeys = Object.keys(left).filter((key) => left[key] !== undefined)
	const rightKeys = Object.keys(right).filter((key) => right[key] !== undefined)
	if (leftKeys.length !== rightKeys.length) return false
	return leftKeys.every(
		(key) => Object.hasOwn(right, key) && equalScratchStructuredValue(left[key], right[key]),
	)
}

function indexScratchGGUFTensors(
	tensors: readonly GGUFTensor[],
	role: string,
): ReadonlyMap<string, GGUFTensor> {
	const indexed = new Map<string, GGUFTensor>()
	for (const tensor of tensors) {
		if (indexed.has(tensor.name)) {
			throw new InferError(`${role} GGUF contains duplicate tensor "${tensor.name}".`, {
				code: 'FORMAT',
				context: { role, name: tensor.name },
			})
		}
		indexed.set(tensor.name, tensor)
	}
	return indexed
}

function indexScratchSectionEntries(
	entries: readonly SectionEntry[],
): ReadonlyMap<string, SectionEntry> {
	const indexed = new Map<string, SectionEntry>()
	for (const entry of entries) {
		if (indexed.has(entry.name)) {
			throw new InferError(`Section patch contains duplicate entry "${entry.name}".`, {
				code: 'FORMAT',
				context: { name: entry.name },
			})
		}
		indexed.set(entry.name, entry)
	}
	return indexed
}

function readScratchTensorWords(
	bytes: Uint8Array<ArrayBuffer>,
	dataOffset: number,
	tensor: GGUFTensor,
	elements: number,
	role: string,
): Uint32Array {
	const start = dataOffset + tensor.offset
	const byteLength = elements * 4
	const slice = bytes.slice(start, start + byteLength)
	if (slice.byteLength !== byteLength) {
		throw new InferError(
			`${role} tensor "${tensor.name}" payload truncated: expected ${byteLength} B, read ${slice.byteLength} B.`,
			{
				code: 'FORMAT',
				context: { role, name: tensor.name, expected: byteLength, actual: slice.byteLength },
			},
		)
	}
	return new Uint32Array(slice.buffer)
}

function readScratchSectionWords(entry: SectionEntry, elements: number): Uint32Array {
	if (entry.values.length !== elements) {
		throw new InferError(
			`Section entry "${entry.name}" length ${entry.values.length} mismatches expected ${elements}.`,
			{
				code: 'FORMAT',
				context: { name: entry.name, expected: elements, actual: entry.values.length },
			},
		)
	}
	return new Uint32Array(entry.values.buffer, entry.values.byteOffset, elements)
}

/**
 * Verifies that every tensor in a folded `F32` seal is bitwise identical (`Uint32` patterns) to its
 * section entry or unpatched `F32` base tensor, that all section entries are consumed, and that the
 * decoded architectures deep-equal.
 *
 * @param baseBytes - Original base GGUF bytes
 * @param section - Applied section patch interface
 * @param foldedBytes - Candidate folded `F32` GGUF bytes
 * @returns Total element count verified bitwise across all tensors
 */
export function checkScratchFoldedWeights(
	baseBytes: Uint8Array<ArrayBuffer>,
	section: SectionInterface,
	foldedBytes: Uint8Array<ArrayBuffer>,
): number {
	const baseHeader = readGGUFHeader(baseBytes)
	const foldedHeader = readGGUFHeader(foldedBytes)
	const baseArchitecture = readArchitecture(baseHeader.metadata)
	const foldedArchitecture = readArchitecture(foldedHeader.metadata)
	if (!equalScratchStructuredValue(baseArchitecture, foldedArchitecture)) {
		throw new InferError('Folded GGUF architecture metadata diverges from base architecture.', {
			code: 'FORMAT',
			context: { base: baseArchitecture, folded: foldedArchitecture },
		})
	}
	const baseMap = indexScratchGGUFTensors(baseHeader.tensors, 'Base')
	const foldedMap = indexScratchGGUFTensors(foldedHeader.tensors, 'Folded')
	const sectionMap = indexScratchSectionEntries(section.entries)
	for (const name of sectionMap.keys()) {
		if (!baseMap.has(name)) {
			throw new InferError(`Section patch entry "${name}" has no matching tensor in base GGUF.`, {
				code: 'FORMAT',
				context: { name },
			})
		}
	}
	if (foldedMap.size !== baseMap.size) {
		throw new InferError(
			`Folded GGUF tensor count ${foldedMap.size} mismatches base count ${baseMap.size}.`,
			{ code: 'FORMAT', context: { baseCount: baseMap.size, foldedCount: foldedMap.size } },
		)
	}
	const consumed = new Set<string>()
	const tally = { elements: 0 }
	for (const [name, foldedTensor] of foldedMap) {
		const baseTensor = baseMap.get(name)
		if (baseTensor === undefined) {
			throw new InferError(`Folded GGUF contains unexpected tensor "${name}".`, {
				code: 'FORMAT',
				context: { name },
			})
		}
		if (foldedTensor.format !== 'F32') {
			throw new InferError(
				`Folded tensor "${name}" must have F32 format, received ${foldedTensor.format}.`,
				{ code: 'FORMAT', context: { name, format: foldedTensor.format } },
			)
		}
		const elements = computeElements(foldedTensor.dimensions)
		const baseElements = computeElements(baseTensor.dimensions)
		if (elements !== baseElements) {
			throw new InferError(
				`Folded tensor "${name}" element count ${elements} mismatches base ${baseElements}.`,
				{ code: 'FORMAT', context: { name, elements, baseElements } },
			)
		}
		const sectionEntry = sectionMap.get(name)
		if (sectionEntry !== undefined) {
			consumed.add(name)
		} else if (baseTensor.format !== 'F32') {
			throw new InferError(
				`Unpatched base tensor "${name}" must have F32 format, received ${baseTensor.format}.`,
				{ code: 'FORMAT', context: { name, format: baseTensor.format } },
			)
		}
		const expectedWords =
			sectionEntry === undefined
				? readScratchTensorWords(baseBytes, baseHeader.offset, baseTensor, elements, 'Base')
				: readScratchSectionWords(sectionEntry, elements)
		const foldedWords = readScratchTensorWords(
			foldedBytes,
			foldedHeader.offset,
			foldedTensor,
			elements,
			'Folded',
		)
		for (let index = 0; index < elements; index += 1) {
			if (foldedWords[index] !== expectedWords[index]) {
				throw new InferError(
					`Folded tensor "${name}" word at index ${index} differs bitwise from expected F32 bits.`,
					{
						code: 'FORMAT',
						context: {
							name,
							index,
							expected: expectedWords[index],
							actual: foldedWords[index],
							patched: sectionEntry !== undefined,
						},
					},
				)
			}
		}
		tally.elements += elements
	}
	if (consumed.size !== sectionMap.size) {
		throw new InferError(
			`Folded GGUF consumed ${consumed.size} of ${sectionMap.size} section entries.`,
			{ code: 'FORMAT', context: { consumed: consumed.size, expected: sectionMap.size } },
		)
	}
	return tally.elements
}
