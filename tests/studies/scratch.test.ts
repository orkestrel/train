import type { ForwardFunction } from '@orkestrel/infer'
import type { RevisionLayoutPairResult, RevisionRecord } from '../../studies/revision/types.ts'
import {
	buildGGUF,
	createBackbone,
	createSerialExecutor,
	createTokenizer,
	digestBytes,
	GGUF_ALIGNMENT,
	InferError,
	joinBytes,
	MemorySource,
	readGGUF,
	readGGUFHeader,
	tokenizerToMetadata,
	UTF8_ENCODER,
} from '@orkestrel/infer'
import { collect, requireValue } from '@orkestrel/test'
import {
	admitFinetuneRows,
	buildInitialGGUF,
	buildSectionGGUF,
	buildTokenizerJSON,
	Finetuner,
	mergeGGUF,
	readSectionGGUF,
} from '@orkestrel/train'
import { describe, expect, it } from 'vitest'
import { EXTRACTION_DOMAINS } from '../../studies/extraction/constants.ts'
import { createExtractionReasonBundle } from '../../studies/extraction/factories.ts'
import {
	auditScratchLexicon,
	buildScratchArchitecture,
	buildScratchFeedLines,
	buildScratchProbeMetadata,
	buildScratchRandomTokens,
	buildScratchTier1Plans,
	buildScratchTokenizerConfig,
	checkScratchPromptBoundary,
	checkScratchShardLeakage,
	computeScratchMaxExposures,
	computeScratchMedian,
	computeScratchParameterCount,
	computeScratchProjectedHours,
	computeScratchSequenceLoss,
	computeScratchTokenFlops,
	foldScratchSeal,
	generateScratchTier1Examples,
	measureScratchFoldParity,
	SCRATCH_EXPOSURE_LIMIT,
	SCRATCH_INITIAL_TOLERANCE,
	SCRATCH_LLAMA_TARGETS,
	SCRATCH_OVERHEAD,
	SCRATCH_PARITY_LIMITS,
	SCRATCH_RECORD_MARKER,
	SCRATCH_RUNGS,
	SCRATCH_SEEN_SHARE,
	SCRATCH_SPECIALS,
	SCRATCH_TIER1_DEV_UNSEEN_LAYOUTS,
	SCRATCH_TIER1_SEEDS,
	SCRATCH_TIER1_TRAIN_LAYOUTS,
	SCRATCH_TOKENIZER_PAIRS,
	SCRATCH_VERDICT_MARKER,
	SCRATCH_VOCABULARY,
	sliceScratchWindows,
} from '../../studies/scratch/index.ts'
import { createKernelBackwardHandle, FINETUNE_LOCAL_PROVENANCE } from '../setup.js'

function buildSyntheticScratchCorpus(): readonly string[] {
	const prefixes = [
		'harbor',
		'ledger',
		'beacon',
		'cargo',
		'vessel',
		'signal',
		'permit',
		'tariff',
		'anchor',
		'broker',
		'custom',
		'depot',
		'escrow',
		'freight',
		'gauge',
		'hull',
		'invoice',
		'jetty',
		'keel',
		'manifest',
		'nautical',
		'octave',
		'parcel',
		'quay',
		'rudder',
		'survey',
		'tonnage',
		'unload',
		'voyage',
		'wharf',
	]
	const suffixes = [
		'alpha',
		'bravo',
		'crest',
		'delta',
		'entry',
		'folio',
		'grain',
		'haven',
		'index',
		'joint',
		'knoll',
		'latch',
		'meter',
		'north',
		'order',
		'pivot',
		'quota',
		'relay',
		'scale',
		'trace',
		'union',
		'valve',
		'watch',
		'yield',
		'zonal',
		'amber',
		'birch',
		'cedar',
		'dunes',
		'flint',
	]
	const middles = ['port', 'dock', 'rail', 'yard', 'gate', 'lock', 'bay', 'pier']
	const lines: string[] = []
	for (let p = 0; p < prefixes.length; p += 1) {
		for (let m = 0; m < middles.length; m += 1) {
			for (let s = 0; s < suffixes.length; s += 1) {
				const prefix = prefixes[p] ?? 'harbor'
				const middle = middles[m] ?? 'port'
				const suffix = suffixes[s] ?? 'alpha'
				const code = (p * 37 + m * 19 + s * 13) % 97
				const sentence = `${prefix} ${middle} ${suffix} ${prefix}${middle}${suffix} check ${code} pass`
				lines.push(sentence)
			}
		}
	}
	return lines
}

function buildMockParityForward(
	referenceLogits: Float32Array<ArrayBuffer>,
	foldedLogits: Float32Array<ArrayBuffer>,
): ForwardFunction {
	return async (options) => {
		const logits = options.patch === undefined ? foldedLogits : referenceLogits
		return {
			embed: async () => new Float32Array(0),
			predict: async () => new Float32Array(logits),
			section: async () => undefined,
			destroy: async () => undefined,
		}
	}
}

function bumpRevisionRecordSerials(record: RevisionRecord, delta: number): RevisionRecord {
	return {
		...record,
		serial: record.serial + delta,
		...(record.reference === undefined ? {} : { reference: record.reference + delta }),
	}
}

function clonePairWithDisjointSerials(
	entry: RevisionLayoutPairResult,
	delta: number,
): RevisionLayoutPairResult {
	return {
		...entry,
		gold: {
			...entry.gold,
			first: bumpRevisionRecordSerials(entry.gold.first, delta),
			...(entry.gold.second === undefined
				? {}
				: { second: bumpRevisionRecordSerials(entry.gold.second, delta) }),
		},
	}
}

function computeMaxAbsDelta(left: Float32Array, right: Float32Array): number {
	let maxDelta = 0
	for (let index = 0; index < left.length; index += 1) {
		const diff = Math.abs((left[index] ?? 0) - (right[index] ?? 0))
		if (diff > maxDelta) {
			maxDelta = diff
		}
	}
	return maxDelta
}

async function measureInitLoss(baseBytes: Uint8Array<ArrayBuffer>): Promise<number> {
	const backbone = await createBackbone(new MemorySource(baseBytes), {
		executor: createSerialExecutor(),
		strict: true,
		limit: 64,
	})
	try {
		const probeTokens = backbone.tokenizer.encode(
			`${SCRATCH_SPECIALS.bos}harbor alpha check 42 pass ledger bravo 19`,
		)
		return await computeScratchSequenceLoss(backbone, probeTokens)
	} finally {
		await backbone.destroy()
	}
}

async function executeSectionProbe(baseBytes: Uint8Array<ArrayBuffer>): Promise<{
	readonly baseDigest: string
	readonly result: Awaited<ReturnType<Finetuner['execute']>>
}> {
	const handle = await createKernelBackwardHandle(baseBytes, 64)
	try {
		const finetuner = new Finetuner({
			mode: 'section',
			backward: handle.backward,
			tokenizer: handle.tokenizer,
			architecture: handle.architecture,
			base: handle.base,
			rows: [
				{
					prompt: SCRATCH_SPECIALS.bos,
					completion: 'harbor alpha check 42 pass',
					provenance: FINETUNE_LOCAL_PROVENANCE,
				},
				{
					prompt: SCRATCH_SPECIALS.bos,
					completion: 'ledger bravo check 17 pass',
					provenance: FINETUNE_LOCAL_PROVENANCE,
				},
				{
					prompt: SCRATCH_SPECIALS.bos,
					completion: 'beacon crest check 88 pass',
					provenance: FINETUNE_LOCAL_PROVENANCE,
				},
				{
					prompt: SCRATCH_SPECIALS.bos,
					completion: 'cargo delta check 51 pass',
					provenance: FINETUNE_LOCAL_PROVENANCE,
				},
			],
			section: {
				layers: [0, 1, 2, 3, 4, 5],
				targets: SCRATCH_LLAMA_TARGETS,
				norms: true,
				format: 'F32',
			},
			loop: {
				epochs: 2,
				batch: 2,
				steps: 2,
				limit: 64,
				seed: 1,
			},
		})
		const result = await finetuner.execute()
		return { baseDigest: handle.base, result }
	} finally {
		await handle.destroy()
	}
}

async function measureFoldParity(
	baseBytes: Uint8Array<ArrayBuffer>,
	mergedBytes: Uint8Array<ArrayBuffer>,
	patch: Parameters<typeof createBackbone>[1]['patch'],
): Promise<{ readonly logitDelta: number; readonly lossDelta: number }> {
	const patchedBackbone = await createBackbone(new MemorySource(baseBytes), {
		executor: createSerialExecutor(),
		strict: true,
		limit: 64,
		...(patch === undefined ? {} : { patch }),
	})
	const mergedBackbone = await createBackbone(new MemorySource(mergedBytes), {
		executor: createSerialExecutor(),
		strict: true,
		limit: 64,
	})
	try {
		const parityTokens = patchedBackbone.tokenizer.encode(
			`${SCRATCH_SPECIALS.bos}harbor alpha check 42 pass`,
		)
		const patchedLogits = await patchedBackbone.predict(parityTokens)
		const mergedLogits = await mergedBackbone.predict(parityTokens)
		const logitDelta = computeMaxAbsDelta(patchedLogits, mergedLogits)
		const patchedLoss = await computeScratchSequenceLoss(patchedBackbone, parityTokens)
		const mergedLoss = await computeScratchSequenceLoss(mergedBackbone, parityTokens)
		return { logitDelta, lossDelta: Math.abs(patchedLoss - mergedLoss) }
	} finally {
		await patchedBackbone.destroy()
		await mergedBackbone.destroy()
	}
}

describe('scratch stage 0 wave 1', () => {
	it('builds a smollm tokenizer with exact specials and round-trip fidelity', () => {
		const texts = buildSyntheticScratchCorpus()
		const tokenizerJson = buildTokenizerJSON({
			texts,
			vocabulary: SCRATCH_VOCABULARY,
			specials: [SCRATCH_SPECIALS.bos, SCRATCH_SPECIALS.eos],
		})
		const metadata = tokenizerToMetadata(tokenizerJson, buildScratchTokenizerConfig())
		const tokenizer = createTokenizer(metadata)

		expect(tokenizer.begin).toBe(SCRATCH_VOCABULARY - 2)
		expect(tokenizer.end).toBe(SCRATCH_VOCABULARY - 1)
		expect(tokenizer.specials).toEqual(new Set([SCRATCH_VOCABULARY - 2, SCRATCH_VOCABULARY - 1]))

		const samples = [
			'harbor alpha check 42 pass',
			`${SCRATCH_SPECIALS.bos}ledger bravo portledgerbravo 1984${SCRATCH_SPECIALS.eos}`,
			'café tonnage 100.5 €',
		]
		for (const sample of samples) {
			expect(tokenizer.decode(tokenizer.encode(sample))).toBe(sample)
		}
	})

	it('initializes rung 1 tied llama base near ln(vocabulary) and matches folded section within parity limits', async () => {
		const rung = requireValue(SCRATCH_RUNGS[0], 'SCRATCH_RUNGS[0] must be defined')
		const texts = buildSyntheticScratchCorpus()
		const tokenizerJson = buildTokenizerJSON({
			texts,
			vocabulary: SCRATCH_VOCABULARY,
			specials: [SCRATCH_SPECIALS.bos, SCRATCH_SPECIALS.eos],
		})
		const metadata = tokenizerToMetadata(tokenizerJson, buildScratchTokenizerConfig())
		const architecture = buildScratchArchitecture(rung)
		const baseBytes = buildInitialGGUF({
			architecture,
			context: rung.context,
			metadata,
			seed: 1,
		})

		const baseHeader = await readGGUF(new MemorySource(baseBytes))
		expect(baseHeader.tensors.some((tensor) => tensor.name === 'output.weight')).toBe(false)
		expect(baseHeader.tensors.some((tensor) => tensor.name === 'token_embd.weight')).toBe(true)

		const initLoss = await measureInitLoss(baseBytes)
		const expectedUniformLoss = Math.log(SCRATCH_VOCABULARY)
		expect(Number.isFinite(initLoss)).toBe(true)
		expect(Math.abs(initLoss - expectedUniformLoss) / expectedUniformLoss).toBeLessThanOrEqual(
			SCRATCH_INITIAL_TOLERANCE,
		)

		const { baseDigest, result } = await executeSectionProbe(baseBytes)
		if (result.mode !== 'section') {
			throw new Error('Expected section Finetuner result')
		}
		expect(result.step).toBe(2)
		expect(result.history).toHaveLength(2)
		expect(Number.isFinite(result.loss)).toBe(true)
		const section = requireValue(result.section, 'Finetuner section result')
		expect(section.entries.some((entry) => entry.name === 'token_embd.weight')).toBe(true)
		expect(section.entries.some((entry) => entry.name === 'output.weight')).toBe(false)

		const parsedSection = await readSectionGGUF(new MemorySource(result.bytes), {
			base: baseDigest,
		})
		expect(parsedSection.entries.some((entry) => entry.name === 'output.weight')).toBe(false)
		expect(parsedSection.entries.some((entry) => entry.name === 'token_embd.weight')).toBe(true)

		const mergedBytes = joinBytes(
			await collect(
				mergeGGUF({
					source: new MemorySource(baseBytes),
					section: parsedSection,
					format: 'F32',
				}),
			),
		)
		const mergedHeader = await readGGUF(new MemorySource(mergedBytes))
		expect(mergedHeader.tensors.some((tensor) => tensor.name === 'output.weight')).toBe(false)
		expect(mergedHeader.tensors.some((tensor) => tensor.name === 'token_embd.weight')).toBe(true)

		const { logitDelta, lossDelta } = await measureFoldParity(
			baseBytes,
			mergedBytes,
			result.section,
		)
		expect(logitDelta).toBeLessThanOrEqual(SCRATCH_PARITY_LIMITS.fold.logit)
		expect(lossDelta).toBeLessThanOrEqual(SCRATCH_PARITY_LIMITS.fold.loss)
	})
})

describe('scratch stage 0 wave 2', () => {
	it('computes tied llama parameter counts and token flops across rungs', () => {
		const rung1 = requireValue(SCRATCH_RUNGS[0], 'SCRATCH_RUNGS[0] must be defined')
		const rung2 = requireValue(SCRATCH_RUNGS[1], 'SCRATCH_RUNGS[1] must be defined')
		const arch1 = buildScratchArchitecture(rung1)
		const arch2 = buildScratchArchitecture(rung2)

		const params1 = computeScratchParameterCount(arch1)
		const params2 = computeScratchParameterCount(arch2)
		const expected1 =
			arch1.vocabulary * arch1.dimension +
			arch1.dimension +
			arch1.layers *
				(2 * arch1.dimension +
					arch1.dimension * (arch1.queries * arch1.head) +
					2 * (arch1.dimension * (arch1.groups * arch1.head)) +
					arch1.queries * arch1.head * arch1.dimension +
					3 * arch1.dimension * arch1.width)
		const expected2 =
			arch2.vocabulary * arch2.dimension +
			arch2.dimension +
			arch2.layers *
				(2 * arch2.dimension +
					arch2.dimension * (arch2.queries * arch2.head) +
					2 * (arch2.dimension * (arch2.groups * arch2.head)) +
					arch2.queries * arch2.head * arch2.dimension +
					3 * arch2.dimension * arch2.width)

		expect(params1).toBe(expected1)
		expect(params2).toBe(expected2)
		expect(computeScratchTokenFlops(arch1, rung1.context)).toBe(
			6 * params1 + 12 * rung1.context * arch1.dimension * arch1.layers,
		)
		expect(computeScratchTokenFlops(arch2, rung2.context)).toBe(
			6 * params2 + 12 * rung2.context * arch2.dimension * arch2.layers,
		)
	})

	it('computes projected hours and exact non-mutating medians', () => {
		expect(computeScratchProjectedHours(3_600_000, 1000)).toBeCloseTo(SCRATCH_OVERHEAD, 12)
		expect(computeScratchProjectedHours(7_200_000, 2000, 1.25)).toBeCloseTo(1.25, 12)

		const oddInput = [30, 10, 50, 20, 40]
		const evenInput = [40, 10, 30, 20]
		expect(computeScratchMedian(oddInput)).toBe(30)
		expect(oddInput).toEqual([30, 10, 50, 20, 40])
		expect(computeScratchMedian(evenInput)).toBe(25)
		expect(evenInput).toEqual([40, 10, 30, 20])
	})

	it('builds deterministic random token sequences bounded below specials', () => {
		const first = buildScratchRandomTokens(32, SCRATCH_VOCABULARY, 42)
		const second = buildScratchRandomTokens(32, SCRATCH_VOCABULARY, 42)
		const other = buildScratchRandomTokens(32, SCRATCH_VOCABULARY, 43)

		expect(first).toHaveLength(32)
		expect(first).toEqual(second)
		expect(first).not.toEqual(other)
		expect(
			first.every(
				(token) => Number.isInteger(token) && token >= 0 && token < SCRATCH_VOCABULARY - 2,
			),
		).toBe(true)
	})

	it('builds probe gguf metadata accepted by createTokenizer with exact begin and end ids', () => {
		const metadata = buildScratchProbeMetadata(SCRATCH_VOCABULARY)
		const tokenizer = createTokenizer(metadata)

		expect(tokenizer.begin).toBe(SCRATCH_VOCABULARY - 2)
		expect(tokenizer.end).toBe(SCRATCH_VOCABULARY - 1)
		expect(tokenizer.specials).toEqual(new Set([SCRATCH_VOCABULARY - 2, SCRATCH_VOCABULARY - 1]))
		expect(tokenizer.decode(tokenizer.encode('probe 123'))).toBe('probe 123')
	})
})

async function expectScratchArgumentError(promise: Promise<unknown>): Promise<InferError> {
	try {
		await promise
	} catch (error) {
		if (error instanceof InferError && error.code === 'ARGUMENT') {
			return error
		}
		throw error
	}
	throw new Error('Expected async call to reject with InferError(ARGUMENT).')
}

function expectSyncScratchArgumentError(action: () => unknown): InferError {
	try {
		action()
	} catch (error) {
		if (error instanceof InferError && error.code === 'ARGUMENT') {
			return error
		}
		throw error
	}
	throw new Error('Expected call to throw InferError(ARGUMENT).')
}

function splitSeenAndUnseenResults(
	results: readonly RevisionLayoutPairResult[],
	texts: readonly string[],
): {
	readonly seenTexts: readonly string[]
	readonly seenResults: readonly RevisionLayoutPairResult[]
	readonly unseenTexts: readonly string[]
	readonly unseenResults: readonly RevisionLayoutPairResult[]
} {
	const unseenSet = new Set<string>(SCRATCH_TIER1_DEV_UNSEEN_LAYOUTS)
	const seenTexts: string[] = []
	const seenResults: RevisionLayoutPairResult[] = []
	const unseenTexts: string[] = []
	const unseenResults: RevisionLayoutPairResult[] = []
	for (let index = 0; index < results.length; index += 1) {
		const entry = results[index]
		const text = texts[index]
		if (entry === undefined || text === undefined) continue
		if (entry.pair.layout !== undefined && unseenSet.has(entry.pair.layout)) {
			unseenTexts.push(text)
			unseenResults.push(entry)
		} else {
			seenTexts.push(text)
			seenResults.push(entry)
		}
	}
	return { seenTexts, seenResults, unseenTexts, unseenResults }
}

describe('scratch stage 0 wave 3', () => {
	it('refuses untied base and output-containing section in foldScratchSeal', async () => {
		const rung = requireValue(SCRATCH_RUNGS[0], 'SCRATCH_RUNGS[0] must be defined')
		const architecture = buildScratchArchitecture(rung)
		const baseBytes = buildInitialGGUF({
			architecture,
			context: rung.context,
			metadata: buildScratchProbeMetadata(SCRATCH_VOCABULARY),
			seed: 7,
		})
		const baseDigest = await digestBytes(baseBytes)
		const baseHeader = readGGUFHeader(baseBytes)
		const tokenEmbd = requireValue(
			baseHeader.tensors.find((tensor) => tensor.name === 'token_embd.weight'),
			'token_embd.weight must exist',
		)
		const baseData = baseBytes.slice(baseHeader.offset)
		const alignedOffset = Math.ceil(baseData.byteLength / GGUF_ALIGNMENT) * GGUF_ALIGNMENT
		const outputElementCount = tokenEmbd.dimensions.reduce((total, extent) => total * extent, 1)
		const untiedData = new Uint8Array(alignedOffset + outputElementCount * 4)
		untiedData.set(baseData, 0)
		const untiedBaseBytes = buildGGUF(
			baseHeader.metadata,
			[
				...baseHeader.tensors,
				{
					name: 'output.weight',
					dimensions: tokenEmbd.dimensions,
					format: 'F32',
					offset: alignedOffset,
				},
			],
			untiedData,
		)
		const validSectionBytes = buildSectionGGUF({
			digest: baseDigest,
			family: 'llama',
			base: baseDigest,
			entries: [
				{
					name: 'output_norm.weight',
					target: 'output_norm',
					rows: 1,
					columns: rung.dimension,
					values: new Float32Array(rung.dimension).fill(1),
				},
			],
		})
		const untiedSectionBytes = buildSectionGGUF({
			digest: baseDigest,
			family: 'llama',
			base: baseDigest,
			entries: [
				{
					name: 'output.weight',
					target: 'output',
					rows: SCRATCH_VOCABULARY,
					columns: rung.dimension,
					values: new Float32Array(SCRATCH_VOCABULARY * rung.dimension),
				},
			],
		})

		const baseFault = await expectScratchArgumentError(
			foldScratchSeal({
				baseBytes: untiedBaseBytes,
				sectionBytes: validSectionBytes,
				base: baseDigest,
				weights: baseDigest,
				manifest: baseDigest,
				rung: 1,
				lineage: 1,
				arm: 'direct',
				backend: 'wasm',
				steps: 1,
				tokens: 8,
			}),
		)
		expect(baseFault.code).toBe('ARGUMENT')

		const sectionFault = await expectScratchArgumentError(
			foldScratchSeal({
				baseBytes,
				sectionBytes: untiedSectionBytes,
				base: baseDigest,
				weights: baseDigest,
				manifest: baseDigest,
				rung: 1,
				lineage: 1,
				arm: 'direct',
				backend: 'wasm',
				steps: 1,
				tokens: 8,
			}),
		)
		expect(sectionFault.code).toBe('ARGUMENT')
	})

	it('folds tied section into standalone F32 seal within strict parity limits', async () => {
		const rung = requireValue(SCRATCH_RUNGS[0], 'SCRATCH_RUNGS[0] must be defined')
		const texts = buildSyntheticScratchCorpus()
		const tokenizerJson = buildTokenizerJSON({
			texts,
			vocabulary: SCRATCH_VOCABULARY,
			specials: [SCRATCH_SPECIALS.bos, SCRATCH_SPECIALS.eos],
		})
		const metadata = tokenizerToMetadata(tokenizerJson, buildScratchTokenizerConfig())
		const baseBytes = buildInitialGGUF({
			architecture: buildScratchArchitecture(rung),
			context: rung.context,
			metadata,
			seed: 3,
		})
		const { baseDigest, result } = await executeSectionProbe(baseBytes)
		const weightsDigest = await digestBytes(result.bytes)
		const manifestDigest = await digestBytes(UTF8_ENCODER.encode('scratch-wave3-manifest'))

		const folded = await foldScratchSeal({
			baseBytes,
			sectionBytes: result.bytes,
			base: baseDigest,
			weights: weightsDigest,
			manifest: manifestDigest,
			rung: 1,
			lineage: 1,
			arm: 'direct',
			backend: 'wasm',
			steps: result.step,
			tokens: 8,
		})
		const expectedSealDigest = await digestBytes(folded.bytes)
		const foldedHeader = readGGUFHeader(folded.bytes)

		expect(foldedHeader.tensors.some((tensor) => tensor.name === 'output.weight')).toBe(false)
		expect(foldedHeader.tensors.some((tensor) => tensor.name === 'token_embd.weight')).toBe(true)
		expect(folded.seal).toEqual({
			digest: expectedSealDigest,
			rung: 1,
			lineage: 1,
			arm: 'direct',
			backend: 'wasm',
			base: baseDigest,
			weights: weightsDigest,
			manifest: manifestDigest,
			steps: result.step,
			tokens: 8,
			tied: true,
			size: folded.bytes.byteLength,
		})

		const windows = [
			buildScratchRandomTokens(16, SCRATCH_VOCABULARY, 901),
			buildScratchRandomTokens(20, SCRATCH_VOCABULARY, 902),
		]
		const parity = await measureScratchFoldParity({
			baseBytes,
			sectionBytes: result.bytes,
			foldedBytes: folded.bytes,
			base: baseDigest,
			reference: baseDigest,
			candidate: folded.seal.digest,
			backend: 'wasm',
			windows,
		})

		expect(parity.transform).toBe('fold')
		expect(parity.reference).toBe(baseDigest)
		expect(parity.candidate).toBe(folded.seal.digest)
		expect(parity.backend).toBe('wasm')
		expect(parity.windows).toBe(windows.length)
		expect(parity.strict).toBe(true)
		expect(parity.identical).toBe(true)
		expect(parity.logit).toBeLessThanOrEqual(SCRATCH_PARITY_LIMITS.fold.logit)
		expect(parity.loss).toBeLessThanOrEqual(SCRATCH_PARITY_LIMITS.fold.loss)

		const tiedLogits = new Float32Array(SCRATCH_VOCABULARY)
		tiedLogits[2] = 10
		tiedLogits[5] = 10
		const foldedEqualLogits = new Float32Array(SCRATCH_VOCABULARY)
		foldedEqualLogits[2] = 10
		foldedEqualLogits[5] = 10
		const tiedParity = await measureScratchFoldParity({
			baseBytes,
			sectionBytes: result.bytes,
			foldedBytes: folded.bytes,
			base: baseDigest,
			reference: baseDigest,
			candidate: folded.seal.digest,
			backend: 'wasm',
			windows,
			forward: buildMockParityForward(tiedLogits, foldedEqualLogits),
		})
		expect(tiedParity.identical).toBe(true)
		expect(tiedParity.logit).toBe(0)
		expect(tiedParity.loss).toBe(0)

		const divergentLogits = new Float32Array(SCRATCH_VOCABULARY)
		divergentLogits[2] = 10
		divergentLogits[5] = 10.5
		const divergentParity = await measureScratchFoldParity({
			baseBytes,
			sectionBytes: result.bytes,
			foldedBytes: folded.bytes,
			base: baseDigest,
			reference: baseDigest,
			candidate: folded.seal.digest,
			backend: 'wasm',
			windows,
			forward: buildMockParityForward(tiedLogits, divergentLogits),
		})
		expect(divergentParity.identical).toBe(false)
		expect(divergentParity.logit).toBe(0.5)
	})

	it('plans balanced Tier-1 train and split seen/unseen dev cells with disjoint serial bands', () => {
		const trainPlans = buildScratchTier1Plans('train', SCRATCH_TOKENIZER_PAIRS)
		const expectedTrainCells = SCRATCH_TIER1_TRAIN_LAYOUTS.length * EXTRACTION_DOMAINS.length
		const trainCells = new Set(trainPlans.map((plan) => `${plan.layout}:${plan.domain}`))

		expect(trainPlans).toHaveLength(SCRATCH_TOKENIZER_PAIRS)
		expect(expectedTrainCells).toBe(80)
		expect(trainCells.size).toBe(80)
		expect(trainPlans.every((plan) => plan.tier === 'short' && plan.span === 'adjacent')).toBe(true)
		expect(trainPlans.every((plan) => plan.index >= 200_000 && plan.index < 400_000)).toBe(true)

		const devCount = 240
		const devPlans = buildScratchTier1Plans('dev', devCount)
		const seenLayouts = new Set<string>(SCRATCH_TIER1_TRAIN_LAYOUTS)
		const unseenLayouts = new Set<string>(SCRATCH_TIER1_DEV_UNSEEN_LAYOUTS)
		const devSeenCount = devPlans.filter((plan) => seenLayouts.has(plan.layout)).length
		const devUnseenCount = devPlans.filter((plan) => unseenLayouts.has(plan.layout)).length

		expect(devPlans).toHaveLength(devCount)
		expect(devSeenCount / devCount).toBe(SCRATCH_SEEN_SHARE)
		expect(devUnseenCount / devCount).toBe(1 - SCRATCH_SEEN_SHARE)
		expect(
			new Set(devPlans.filter((plan) => unseenLayouts.has(plan.layout)).map((plan) => plan.layout))
				.size,
		).toBe(SCRATCH_TIER1_DEV_UNSEEN_LAYOUTS.length)
		expect(devPlans.every((plan) => plan.index >= 400_000)).toBe(true)
	})

	it('generates deterministic Tier-1 examples matching the closed-schema wire format', async () => {
		const bundle = createExtractionReasonBundle()
		const first = await generateScratchTier1Examples({
			split: 'train',
			count: 20,
			bundle,
			seed: SCRATCH_TIER1_SEEDS.train,
		})
		const second = await generateScratchTier1Examples({
			split: 'train',
			count: 20,
			bundle,
			seed: SCRATCH_TIER1_SEEDS.train,
		})

		expect(first.texts).toEqual(second.texts)
		const firstDigest = await digestBytes(UTF8_ENCODER.encode(JSON.stringify(first.texts)))
		const secondDigest = await digestBytes(UTF8_ENCODER.encode(JSON.stringify(second.texts)))
		expect(firstDigest).toBe(secondDigest)

		const hasCommit = first.results.some((entry) => entry.gold.verdict !== 'abstain')
		const hasAbstain = first.results.some((entry) => entry.gold.verdict === 'abstain')
		expect(hasCommit).toBe(true)
		expect(hasAbstain).toBe(true)

		for (let index = 0; index < first.texts.length; index += 1) {
			const rendered = requireValue(first.texts[index], 'rendered example must exist')
			const entry = requireValue(first.results[index], 'pair result must exist')
			expect(rendered.includes(SCRATCH_SPECIALS.bos)).toBe(false)
			expect(rendered.includes(SCRATCH_SPECIALS.eos)).toBe(false)
			expect(rendered.startsWith('Schema: ')).toBe(true)
			expect(rendered.includes('\nFields: ')).toBe(true)
			expect(rendered.includes('\nDocument 1: ')).toBe(true)
			expect(rendered.includes('\nDocument 2: ')).toBe(true)

			const recordIndex = rendered.lastIndexOf(SCRATCH_RECORD_MARKER)
			const verdictIndex = rendered.lastIndexOf(SCRATCH_VERDICT_MARKER)
			expect(recordIndex).toBeGreaterThan(0)
			expect(verdictIndex).toBeGreaterThan(recordIndex)

			const jsonText = rendered.slice(recordIndex + SCRATCH_RECORD_MARKER.length, verdictIndex)
			const parsedRecord = JSON.parse(jsonText)
			expect(parsedRecord.abstain).toBe(
				entry.gold.verdict === 'abstain' || entry.gold.relation === 'ambiguous',
			)
			expect(rendered.slice(verdictIndex + SCRATCH_VERDICT_MARKER.length)).toBe(entry.gold.verdict)
		}
	})

	it('preserves prompt token boundaries, lexicon diversity, and contiguous windows on 1024-vocab feeds', async () => {
		const rung = requireValue(SCRATCH_RUNGS[0], 'SCRATCH_RUNGS[0] must be defined')
		const bundle = createExtractionReasonBundle()
		const generated = await generateScratchTier1Examples({
			split: 'train',
			count: 100,
			bundle,
			seed: SCRATCH_TIER1_SEEDS.train,
		})
		const tokenizerJson = buildTokenizerJSON({
			texts: generated.texts,
			vocabulary: SCRATCH_VOCABULARY,
			specials: [SCRATCH_SPECIALS.bos, SCRATCH_SPECIALS.eos],
		})
		const tokenizer = createTokenizer(
			tokenizerToMetadata(tokenizerJson, buildScratchTokenizerConfig()),
		)

		expect(tokenizer.begin).toBe(SCRATCH_VOCABULARY - 2)
		expect(tokenizer.end).toBe(SCRATCH_VOCABULARY - 1)
		expect(
			generated.texts.every((rendered) => checkScratchPromptBoundary(rendered, tokenizer)),
		).toBe(true)

		const lexicon = auditScratchLexicon(generated.texts)
		expect(lexicon.words).toBeGreaterThan(0)
		expect(lexicon.total).toBeGreaterThan(lexicon.words)
		expect(lexicon.ratio).toBeGreaterThan(0)
		expect(lexicon.ratio).toBeLessThan(1)

		const shardDigest = await digestBytes(UTF8_ENCODER.encode(generated.texts.join('\n')))
		const slices = sliceScratchWindows({
			texts: generated.texts.slice(0, 20),
			shard: shardDigest,
			context: rung.context,
			tokenizer,
		})

		expect(slices.length).toBeGreaterThan(0)
		for (const slice of slices) {
			expect(slice.tokens).toBeLessThanOrEqual(rung.context - 1)
			const encoded = tokenizer.encode(slice.text)
			expect(tokenizer.encode(tokenizer.decode(encoded))).toEqual(encoded)
		}

		const feed = buildScratchFeedLines(slices, tokenizer, rung.context)
		expect(feed.lines).toHaveLength(slices.length)
		expect(feed.rows).toHaveLength(slices.length)
		expect(feed.windows).toHaveLength(slices.length)
		expect(feed.tokens).toBeGreaterThan(0)
		expect(feed.lines.every((line) => line.startsWith(`{"text":"${SCRATCH_SPECIALS.bos}`))).toBe(
			true,
		)

		const spans = admitFinetuneRows(feed.rows, tokenizer, rung.context)
		expect(spans).toHaveLength(feed.rows.length)
		expect(spans.every((span) => span.prompt >= 1 && span.tokens.length <= rung.context)).toBe(true)
	})

	it('enforces unseen/seen leakage gates and exposure ceilings', async () => {
		const bundle = createExtractionReasonBundle()
		const trainGenerated = await generateScratchTier1Examples({
			split: 'train',
			count: 16,
			bundle,
			seed: SCRATCH_TIER1_SEEDS.train,
		})
		const devGenerated = await generateScratchTier1Examples({
			split: 'dev',
			count: 24,
			bundle,
			seed: SCRATCH_TIER1_SEEDS.dev,
		})
		const split = splitSeenAndUnseenResults(devGenerated.results, devGenerated.texts)

		const unseenAudit = checkScratchShardLeakage(
			trainGenerated.texts,
			split.unseenTexts,
			'unseen',
			{
				trainDocuments: trainGenerated.documents,
				targetDocuments: split.unseenResults.flatMap((entry) => [
					entry.pair.first.text,
					entry.pair.second.text,
				]),
				trainResults: trainGenerated.results,
				targetResults: split.unseenResults,
			},
		)
		expect(unseenAudit).toEqual({
			slice: 'unseen',
			clean: true,
			exact: 0,
			overlap8: 0,
			overlap13: 0,
		})

		const firstTrainPair = requireValue(trainGenerated.results[0], 'train pair 0 must exist')
		const eightWords = (
			firstTrainPair.pair.first.text.normalize('NFKC').match(/[\p{L}\p{N}]+/gu) ?? []
		)
			.slice(0, 8)
			.join(' ')
		const leakedUnseenFault = expectSyncScratchArgumentError(() =>
			checkScratchShardLeakage(
				trainGenerated.texts,
				[`${eightWords} unique tail suffix.`],
				'unseen',
			),
		)
		expect(leakedUnseenFault.code).toBe('ARGUMENT')

		const seenAudit = checkScratchShardLeakage(trainGenerated.texts, split.seenTexts, 'seen', {
			trainDocuments: trainGenerated.documents,
			targetDocuments: split.seenResults.flatMap((entry) => [
				entry.pair.first.text,
				entry.pair.second.text,
			]),
			trainResults: trainGenerated.results,
			targetResults: split.seenResults,
		})
		expect(seenAudit.slice).toBe('seen')
		expect(seenAudit.clean).toBe(true)
		expect(seenAudit.exact).toBe(0)

		const firstTrainText = requireValue(trainGenerated.texts[0], 'train text 0 must exist')
		const duplicateTextFault = expectSyncScratchArgumentError(() =>
			checkScratchShardLeakage(trainGenerated.texts, [firstTrainText], 'seen'),
		)
		expect(duplicateTextFault.code).toBe('ARGUMENT')

		const firstSeenText = requireValue(split.seenTexts[0], 'seen text 0 must exist')
		const duplicateSerialFault = expectSyncScratchArgumentError(() =>
			checkScratchShardLeakage(trainGenerated.texts, [firstSeenText], 'seen', {
				trainResults: trainGenerated.results,
				targetResults: [firstTrainPair],
			}),
		)
		expect(duplicateSerialFault.code).toBe('ARGUMENT')
		expect(duplicateSerialFault.message).toContain('serial')

		const disjointSerialSubjectCollision = clonePairWithDisjointSerials(firstTrainPair, 9_000_000)
		const duplicateSubjectFault = expectSyncScratchArgumentError(() =>
			checkScratchShardLeakage(trainGenerated.texts, [firstSeenText], 'seen', {
				trainResults: trainGenerated.results,
				targetResults: [disjointSerialSubjectCollision],
			}),
		)
		expect(duplicateSubjectFault.code).toBe('ARGUMENT')
		expect(duplicateSubjectFault.message).toContain('subject key')

		expect(computeScratchMaxExposures(21_000_000, 12_000_000)).toBe(2)
		expect(SCRATCH_EXPOSURE_LIMIT).toBe(4)
		const exposureFault = expectSyncScratchArgumentError(() =>
			computeScratchMaxExposures(60_000_000, 12_000_000),
		)
		expect(exposureFault.code).toBe('ARGUMENT')
	})
})
