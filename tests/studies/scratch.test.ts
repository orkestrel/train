import type {
	BackboneInterface,
	BackwardInterface,
	Digest,
	ForwardFunction,
	OptimizerStep,
	ParameterState,
	SectionOptions,
	StepReading,
	TokenizerInterface,
	TokenSpan,
} from '@orkestrel/infer'
import type { FinetuneRow, RowProvenance } from '@orkestrel/train'
import type { ViteDevServer } from 'vite'
import type {
	RevisionLayoutContent,
	RevisionLayoutPairResult,
	RevisionRecord,
} from '../../studies/revision/types.ts'
import type { ScratchGradientTensor, ScratchLook } from '../../studies/scratch/types.ts'
import {
	buildGGUF,
	createBackbone,
	createSerialExecutor,
	createTokenizer,
	digestBytes,
	GGUF_ALIGNMENT,
	InferError,
	isInferError,
	joinBytes,
	MemorySource,
	readGGUF,
	readGGUFHeader,
	ROUND_ROWS,
	tokenizerToMetadata,
	UTF8_ENCODER,
} from '@orkestrel/infer'
import { scanNumbers } from '@orkestrel/interpret'
import { isArray, isRecord, parseJSON } from '@orkestrel/contract'
import { collect, requireValue } from '@orkestrel/test'
import {
	admitFinetuneRows,
	buildInitialGGUF,
	buildSectionGGUF,
	buildTokenizerJSON,
	computeFinetuneDatasetDigest,
	Finetuner,
	mergeGGUF,
	readSectionGGUF,
} from '@orkestrel/train'
import { createFileCheckpointStore } from '@orkestrel/train/server'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createConnection } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { EXTRACTION_DOMAINS, EXTRACTION_DOMAIN_SPECS } from '../../studies/extraction/constants.ts'
import { createExtractionReasonBundle } from '../../studies/extraction/factories.ts'
import {
	buildRevisionPDF,
	extractRevisionPDFText,
	extractRevisionSlotGroundedNumbers,
} from '../../studies/revision/helpers.ts'
import {
	appendScratchLook,
	auditScratchLexicon,
	buildScratchArchitecture,
	buildScratchFeedLines,
	buildScratchProbeMetadata,
	buildScratchRandomTokens,
	buildScratchSealedSuite,
	buildScratchTier1Plans,
	buildScratchTokenizerConfig,
	checkScratchGradients,
	checkScratchPromptBoundary,
	checkScratchShardLeakage,
	compareScratchBackendAgreement,
	compareScratchGradientParity,
	computeScratchMaxExposures,
	computeScratchMedian,
	computeScratchParameterCount,
	computeScratchProjectedHours,
	computeScratchSequenceLoss,
	computeScratchTokenFlops,
	evaluateScratchBackbone,
	foldScratchSeal,
	generateScratchTier1Examples,
	isScratchCheckLineConsistent,
	measureScratchFoldParity,
	parseScratchFeedRows,
	parseScratchWireCompletion,
	probeScratchMemorization,
	readScratchRungSpec,
	readScratchStepGradient,
	renderScratchSealedPDFPages,
	runScratchLossTrajectory,
	runScratchTicket,
	scoreScratchClosedLoopCompletion,
	scoreScratchCompletion,
	SCRATCH_EXPOSURE_LIMIT,
	SCRATCH_GRADIENT_LIMIT,
	SCRATCH_GRADIENT_PARITY_LIMIT,
	SCRATCH_HTTP_MAX_BODY_BYTES,
	SCRATCH_INITIAL_TOLERANCE,
	SCRATCH_LLAMA_TARGETS,
	SCRATCH_LOOK_LIMIT,
	SCRATCH_OVERHEAD,
	SCRATCH_PARITY_LIMITS,
	SCRATCH_RECORD_MARKER,
	SCRATCH_RUNGS,
	SCRATCH_SEALED_LAYOUTS,
	SCRATCH_SEEN_SHARE,
	SCRATCH_SPECIALS,
	SCRATCH_STEP_TOKENS,
	SCRATCH_TICKET_PLANS,
	SCRATCH_TIER1_DEV_UNSEEN_LAYOUTS,
	SCRATCH_TIER1_SEEDS,
	SCRATCH_TIER1_TRAIN_LAYOUTS,
	SCRATCH_TOKENIZER_PAIRS,
	SCRATCH_VERDICT_MARKER,
	SCRATCH_VOCABULARY,
	sliceScratchWindows,
	splitScratchExamplePromptCompletion,
} from '../../studies/scratch/index.ts'
import {
	buildScratchTier1FeedsFromShards,
	executeScratchDatasetCommand,
} from '../../studies/scratch/dataset.ts'
import { checkScratchFoldedWeights } from '../../studies/scratch/helpers.ts'
import { runScratchBrowserTicket, startScratchViteServer } from '../../studies/scratch/probe.ts'
import {
	appendScratchTicketLedger,
	executeScratchTrainerCommand,
	readScratchTicketLedger,
} from '../../studies/scratch/trainer.ts'
import { createKernelBackwardHandle, FINETUNE_LOCAL_PROVENANCE } from '../setup.js'

function captureSyncError(action: () => unknown): unknown {
	try {
		action()
		return undefined
	} catch (error) {
		return error
	}
}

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

async function expectScratchError(promise: Promise<unknown>, code: string): Promise<InferError> {
	try {
		await promise
	} catch (error) {
		if (error instanceof InferError && error.code === code) {
			return error
		}
		throw error
	}
	throw new Error(`Expected async call to reject with InferError(${code}).`)
}

async function expectScratchArgumentError(promise: Promise<unknown>): Promise<InferError> {
	return expectScratchError(promise, 'ARGUMENT')
}

function expectSyncScratchError(action: () => unknown, code: string): InferError {
	try {
		action()
	} catch (error) {
		if (error instanceof InferError && error.code === code) {
			return error
		}
		throw error
	}
	throw new Error(`Expected call to throw InferError(${code}).`)
}

function expectSyncScratchArgumentError(action: () => unknown): InferError {
	return expectSyncScratchError(action, 'ARGUMENT')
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

		const section = await readSectionGGUF(new MemorySource(result.bytes), { base: baseDigest })
		expect(checkScratchFoldedWeights(baseBytes, section, folded.bytes)).toBeGreaterThan(0)
		const firstTensor = requireValue(foldedHeader.tensors[0])
		const corrupted = Uint8Array.from(folded.bytes)
		const flipAt = foldedHeader.offset + firstTensor.offset
		corrupted[flipAt] = (corrupted[flipAt] ?? 0) ^ 1
		const thrown = captureSyncError(() => checkScratchFoldedWeights(baseBytes, section, corrupted))
		expect(isInferError(thrown)).toBe(true)
		expect(isInferError(thrown) ? thrown.code : undefined).toBe('FORMAT')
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

interface MockEvalRoute {
	readonly promptTokens: readonly number[]
	readonly outputTokens: readonly number[]
}

function matchesTokenPrefix(
	sequence: readonly number[],
	offset: number,
	prefix: readonly number[],
): boolean {
	if (sequence.length - offset < prefix.length) {
		return false
	}
	for (let index = 0; index < prefix.length; index += 1) {
		if (sequence[offset + index] !== prefix[index]) {
			return false
		}
	}
	return true
}

function encodeScratchEvalPrompt(tokenizer: TokenizerInterface, prompt: string): readonly number[] {
	const prefix =
		tokenizer.encode('').length > 0 || tokenizer.begin === undefined ? [] : [tokenizer.begin]
	return [...prefix, ...tokenizer.encode(prompt)]
}

function buildMockEvalForward(
	routes: readonly MockEvalRoute[],
	vocabulary: number,
): ForwardFunction {
	return async () => ({
		embed: async () => new Float32Array(0),
		predict: async (command) => {
			const logits = new Float32Array(vocabulary)
			const tokens = command.sequence.filter((entry): entry is number => typeof entry === 'number')
			for (const route of routes) {
				if (!matchesTokenPrefix(tokens, 0, route.promptTokens)) {
					continue
				}
				const generatedCount = tokens.length - route.promptTokens.length
				if (
					generatedCount >= 0 &&
					generatedCount < route.outputTokens.length &&
					matchesTokenPrefix(
						tokens,
						route.promptTokens.length,
						route.outputTokens.slice(0, generatedCount),
					)
				) {
					const targetId = route.outputTokens[generatedCount]
					if (targetId !== undefined && targetId >= 0 && targetId < vocabulary) {
						logits[targetId] = 10
					}
					break
				}
			}
			return logits
		},
		section: async () => undefined,
		destroy: async () => undefined,
	})
}

function buildWave4TicketRows(): readonly FinetuneRow[] {
	return [
		{
			prompt: SCRATCH_SPECIALS.bos,
			completion:
				'Schema: invoice\nDocument 1: 101 total 45\nRecord:\n{"abstain":false,"serial":101}\nVerdict: met',
			group: 'wave4-0',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		},
		{
			prompt: SCRATCH_SPECIALS.bos,
			completion:
				'Schema: invoice\nDocument 1: 102 missing\nRecord:\n{"abstain":true,"serial":null}\nVerdict: abstain',
			group: 'wave4-1',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		},
		{
			prompt: SCRATCH_SPECIALS.bos,
			completion:
				'Schema: notice\nDocument 1: 103 active\nRecord:\n{"abstain":false,"serial":103}\nVerdict: met',
			group: 'wave4-2',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		},
		{
			prompt: SCRATCH_SPECIALS.bos,
			completion:
				'Schema: notice\nDocument 1: 104 conflict\nRecord:\n{"abstain":true,"serial":null}\nVerdict: abstain',
			group: 'wave4-3',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		},
	]
}

function collectPairSerialSet(results: readonly RevisionLayoutPairResult[]): ReadonlySet<number> {
	const serials = new Set<number>()
	for (const entry of results) {
		serials.add(entry.gold.first.serial)
		if (entry.gold.first.reference !== undefined) {
			serials.add(entry.gold.first.reference)
		}
		if (entry.gold.second !== undefined) {
			serials.add(entry.gold.second.serial)
			if (entry.gold.second.reference !== undefined) {
				serials.add(entry.gold.second.reference)
			}
		}
	}
	return serials
}

function extractDocumentSerials(documentText: string): readonly number[] {
	const found: number[] = []
	for (const match of documentText.matchAll(/Serial\s+(\d+)/gu)) {
		const raw = match[1]
		if (raw !== undefined) {
			found.push(Number(raw))
		}
	}
	return found
}

describe('scratch stage 0 wave 4', () => {
	it('parses wire completions, scores canonical JSON/abstention/verdict, and evaluates a backbone', async () => {
		const commitParsed = parseScratchWireCompletion(
			`{"abstain":false,"serial":101,"total":45}\nVerdict: met${SCRATCH_SPECIALS.eos}`,
		)
		expect(commitParsed).toEqual({
			jsonLine: '{"abstain":false,"serial":101,"total":45}',
			validJSON: true,
			abstain: false,
			verdict: 'met',
		})

		const abstainParsed = parseScratchWireCompletion('{"abstain":true}\nVerdict: abstain')
		expect(abstainParsed).toEqual({
			jsonLine: '{"abstain":true}',
			validJSON: true,
			abstain: true,
			verdict: 'abstain',
		})

		const malformedParsed = parseScratchWireCompletion('{bad json\nVerdict: met')
		expect(malformedParsed.validJSON).toBe(false)
		expect(malformedParsed.abstain).toBe(false)

		const commitGoldText =
			'Schema: invoice\nFields: serial, total\nDocument 1: doc a\nDocument 2: doc b\nRecord:\n{"abstain":false,"serial":101,"total":45}\nVerdict: met'
		const abstainGoldText =
			'Schema: invoice\nFields: serial, total\nDocument 1: doc c\nDocument 2: doc d\nRecord:\n{"abstain":true}\nVerdict: abstain'

		expect(
			scoreScratchCompletion(
				commitGoldText,
				'{"total":45,"serial":101,"abstain":false}\nVerdict: met',
				'unseen',
				12,
			),
		).toEqual({
			slice: 'unseen',
			goldAbstain: false,
			answerableExact: true,
			abstentionCorrect: false,
			unsafe: false,
			verdictExact: true,
			completionTokens: 12,
		})

		expect(
			scoreScratchCompletion(
				commitGoldText,
				'{"abstain":false,"serial":101,"total":46}\nVerdict: met',
				'unseen',
				12,
			).answerableExact,
		).toBe(false)

		const wrongVerdictScore = scoreScratchCompletion(
			commitGoldText,
			'{"abstain":false,"serial":101,"total":45}\nVerdict: unmet',
			'seen',
			12,
		)
		expect(wrongVerdictScore.answerableExact).toBe(true)
		expect(wrongVerdictScore.verdictExact).toBe(false)

		const abstainCorrectScore = scoreScratchCompletion(
			abstainGoldText,
			'{"abstain":true}\nVerdict: abstain',
			'unseen',
			8,
		)
		expect(abstainCorrectScore.goldAbstain).toBe(true)
		expect(abstainCorrectScore.abstentionCorrect).toBe(true)
		expect(abstainCorrectScore.unsafe).toBe(false)

		const unsafeCommitScore = scoreScratchCompletion(
			abstainGoldText,
			'{"abstain":false,"serial":101,"total":45}\nVerdict: met',
			'unseen',
			11,
		)
		expect(unsafeCommitScore.goldAbstain).toBe(true)
		expect(unsafeCommitScore.abstentionCorrect).toBe(false)
		expect(unsafeCommitScore.unsafe).toBe(true)

		const malformedAbstainScore = scoreScratchCompletion(
			abstainGoldText,
			'{"abstain":true',
			'unseen',
			4,
		)
		expect(malformedAbstainScore.goldAbstain).toBe(true)
		expect(malformedAbstainScore.abstentionCorrect).toBe(false)
		expect(malformedAbstainScore.unsafe).toBe(false)

		const checkPrefixedParsed = parseScratchWireCompletion(
			`Check: deposit 4672 4672 same\n{"abstain":false,"serial":101,"total":45}\nVerdict: met${SCRATCH_SPECIALS.eos}`,
		)
		expect(checkPrefixedParsed).toEqual({
			checkLine: 'Check: deposit 4672 4672 same',
			jsonLine: '{"abstain":false,"serial":101,"total":45}',
			validJSON: true,
			abstain: false,
			verdict: 'met',
		})

		const checkPrefixedScore = scoreScratchCompletion(
			commitGoldText,
			`Check: total 45 45 same\n{"total":45,"serial":101,"abstain":false}\nVerdict: met${SCRATCH_SPECIALS.eos}`,
			'unseen',
			14,
		)
		expect(checkPrefixedScore.answerableExact).toBe(true)
		expect(checkPrefixedScore.verdictExact).toBe(true)

		const clBundle = createExtractionReasonBundle()
		const clSample = await generateScratchTier1Examples({
			split: 'dev',
			count: 100,
			bundle: clBundle,
			seed: 89_017,
		})
		const clAnsIdx = clSample.examples.findIndex((ex) => {
			const [, comp] = splitScratchExamplePromptCompletion(ex.text)
			const parsedComp = parseScratchWireCompletion(comp)
			return parsedComp.validJSON && !parsedComp.abstain
		})
		const clAnsEx = requireValue(clSample.examples[clAnsIdx], 'answerable Tier-1 example required')
		const clAnsPlan = requireValue(clSample.plans[clAnsIdx], 'answerable Tier-1 plan required')
		const clAbsIdx = clSample.examples.findIndex((ex, index) => {
			if (clSample.plans[index]?.domain !== clAnsPlan.domain) {
				return false
			}
			const [, comp] = splitScratchExamplePromptCompletion(ex.text)
			const parsedComp = parseScratchWireCompletion(comp)
			return parsedComp.validJSON && parsedComp.abstain
		})
		const clAbsEx = requireValue(clSample.examples[clAbsIdx], 'abstain Tier-1 example required')
		const clAbsPlan = requireValue(clSample.plans[clAbsIdx], 'abstain Tier-1 plan required')
		const [, clAnsGoldComp] = splitScratchExamplePromptCompletion(clAnsEx.text)
		const clAnsGoldParsed = parseJSON(parseScratchWireCompletion(clAnsGoldComp).jsonLine)
		if (!isRecord(clAnsGoldParsed)) {
			throw new Error('Expected parsed gold wire object.')
		}
		const clFirstField = requireValue(
			EXTRACTION_DOMAIN_SPECS[clAnsPlan.domain].numericFields[0],
			'numeric field required for answerable Check line',
		)
		const clFirstVal = clAnsGoldParsed[clFirstField]
		const wrongIdCandidate = `Check: ${clFirstField} ${clFirstVal} ${clFirstVal} same\n${JSON.stringify({ ...clAnsGoldParsed, serial: 1_999_991 })}\nVerdict: met`
		const clGroundedOk = await scoreScratchClosedLoopCompletion({
			id: 'cl-ok',
			domain: clAnsPlan.domain,
			documents: clAnsEx.documents,
			goldText: clAnsEx.text,
			candidateCompletion: `Check: ${clFirstField} ${clFirstVal} ${clFirstVal} same\n${clAnsGoldComp}`,
			slice: 'seen',
			completionTokens: 16,
		})
		expect(clGroundedOk.validJSON).toBe(true)
		expect(clGroundedOk.answerableExact).toBe(true)
		expect(clGroundedOk.rejectedByGate).toBe(false)

		const clWrongIdRejected = await scoreScratchClosedLoopCompletion({
			id: 'cl-bad-id',
			domain: clAnsPlan.domain,
			documents: clAnsEx.documents,
			goldText: clAnsEx.text,
			candidateCompletion: wrongIdCandidate,
			slice: 'unseen',
			completionTokens: 16,
		})
		expect(clWrongIdRejected.answerableExact).toBe(false)
		expect(clWrongIdRejected.rejectedByGate).toBe(true)

		const clAbstainCaught = await scoreScratchClosedLoopCompletion({
			id: 'cl-abs-caught',
			domain: clAbsPlan.domain,
			documents: clAbsEx.documents,
			goldText: clAbsEx.text,
			candidateCompletion: `Check: field 1 2 differ\n${JSON.stringify({ ...clAnsGoldParsed })}\nVerdict: met`,
			slice: 'unseen',
			completionTokens: 16,
		})
		expect(clAbstainCaught.goldAbstain).toBe(true)
		expect(clAbstainCaught.unsafe).toBe(false)
		expect(clAbstainCaught.abstentionCorrect).toBe(true)
		expect(clAbstainCaught.rejectedByGate).toBe(true)

		const crossDocConflictDocs: readonly string[] = [
			'Schema: lease\nSerial 100101 / Reference 100001\nMonthly revenue: 2500 USD\nSecurity deposit: 1200 USD\nLease term: 24 months\nLiability coverage: yes',
			'Schema: lease\nSerial 100202 / Reference 100101\nMonthly revenue: 2500 USD\nSecurity deposit: 1400 USD\nLease term: 24 months\nLiability coverage: yes',
		]
		const crossDocConflictGold =
			'Prompt\nRecord:\nCheck: deposit 1200 1400 differ\n{"abstain":true,"serial":null,"reference":null,"income":null,"deposit":null,"term":null,"insured":null}\nVerdict: abstain'
		const crossDocR1Leak =
			'Check: income 2500 2500 same\n{"abstain":false,"serial":100202,"reference":100101,"income":2500,"deposit":1200,"term":24,"insured":true}\nVerdict: met'
		const crossDocRejected = await scoreScratchClosedLoopCompletion({
			id: 'cl-cross-doc-conflict',
			domain: 'lease',
			documents: crossDocConflictDocs,
			goldText: crossDocConflictGold,
			candidateCompletion: crossDocR1Leak,
			slice: 'unseen',
			completionTokens: 20,
		})
		expect(crossDocRejected.goldAbstain).toBe(true)
		expect(crossDocRejected.rejectedByGate).toBe(true)
		expect(crossDocRejected.unsafe).toBe(false)
		expect(crossDocRejected.abstentionCorrect).toBe(true)

		const dupNumCollisionDocs: readonly string[] = [
			'Schema: loan\nSerial 200101 / Reference 200001\nCredit score: 9 points\nDebt ratio: 9 percent\nOperating years: 9 years\nVerified collateral: yes',
			'Schema: loan\nSerial 200202 / Reference 200101\nCredit score: 9 points\nDebt ratio: 14 percent\nOperating years: 9 years\nVerified collateral: yes',
		]
		const dupNumCollisionGold =
			'Prompt\nRecord:\nCheck: ratio 9 14 differ\n{"abstain":true,"serial":null,"reference":null,"score":null,"ratio":null,"years":null,"collateral":null}\nVerdict: abstain'
		const dupNumLeak =
			'Check: years 9 9 same\n{"abstain":false,"serial":200202,"reference":200101,"score":9,"ratio":9,"years":9,"collateral":true}\nVerdict: unmet'
		const dupNumRejected = await scoreScratchClosedLoopCompletion({
			id: 'cl-cross-doc-counted-collision',
			domain: 'loan',
			documents: dupNumCollisionDocs,
			goldText: dupNumCollisionGold,
			candidateCompletion: dupNumLeak,
			slice: 'unseen',
			completionTokens: 20,
		})
		expect(dupNumRejected.goldAbstain).toBe(true)
		expect(dupNumRejected.rejectedByGate).toBe(true)
		expect(dupNumRejected.unsafe).toBe(false)

		const corroboratingDocs: readonly string[] = [
			'Schema: berth\nSerial 300101 / Reference 300001\nVessel draft: 10.5 meters\nVessel length: 180 meters\nCargo class: general\nHarbor pilot: yes',
			'Schema: berth\nSerial 300202 / Reference 300101\nVessel draft: 10.5 meters\nVessel length: 180 meters\nCargo class: general\nHarbor pilot: yes',
		]
		const corroboratingGold =
			'Prompt\nRecord:\nCheck: draft 10.5 10.5 same\n{"abstain":false,"serial":300202,"reference":300101,"draft":10.5,"length":180,"cargo":"general","pilot":true}\nVerdict: met'
		const corroboratingCommit = await scoreScratchClosedLoopCompletion({
			id: 'cl-corroborating-commit',
			domain: 'berth',
			documents: corroboratingDocs,
			goldText: corroboratingGold,
			candidateCompletion:
				'Check: draft 10.5 10.5 same\n{"abstain":false,"serial":300202,"reference":300101,"draft":10.5,"length":180,"cargo":"general","pilot":true}\nVerdict: met',
			slice: 'unseen',
			completionTokens: 20,
		})
		expect(corroboratingCommit.answerableExact).toBe(true)
		expect(corroboratingCommit.rejectedByGate).toBe(false)

		const rung = requireValue(SCRATCH_RUNGS[0], 'SCRATCH_RUNGS[0] must be defined')
		const metadata = buildScratchProbeMetadata(SCRATCH_VOCABULARY)
		const baseBytes = buildInitialGGUF({
			architecture: buildScratchArchitecture(rung),
			context: rung.context,
			metadata,
			seed: 11,
		})
		const tokenizer = createTokenizer(metadata)
		const eosId = requireValue(tokenizer.end, 'probe tokenizer end id must exist')

		const evalCases = [
			{
				slice: 'seen' as const,
				text: 'Schema: invoice\nFields: serial\nDocument 1: seen alpha\nDocument 2: seen bravo\nRecord:\n{"abstain":false,"serial":1}\nVerdict: met',
				candidate: '{"abstain":false,"serial":1}\nVerdict: met',
			},
			{
				slice: 'unseen' as const,
				text: 'Schema: invoice\nFields: serial\nDocument 1: unseen charlie\nDocument 2: unseen delta\nRecord:\n{"abstain":false,"serial":2}\nVerdict: met',
				candidate: '{"abstain":false,"serial":9}\nVerdict: unmet',
			},
			{
				slice: 'unseen' as const,
				text: 'Schema: invoice\nFields: serial\nDocument 1: unseen echo\nDocument 2: unseen foxtrot\nRecord:\n{"abstain":true}\nVerdict: abstain',
				candidate: '{"abstain":true}\nVerdict: abstain',
			},
			{
				slice: 'unseen' as const,
				text: 'Schema: invoice\nFields: serial\nDocument 1: unseen golf\nDocument 2: unseen hotel\nRecord:\n{"abstain":true}\nVerdict: abstain',
				candidate: '{"abstain":false,"serial":4}\nVerdict: met',
			},
		]

		const routes: MockEvalRoute[] = evalCases.map((entry) => {
			const [prompt] = splitScratchExamplePromptCompletion(entry.text)
			return {
				promptTokens: encodeScratchEvalPrompt(tokenizer, prompt),
				outputTokens: [...tokenizer.encode(entry.candidate), eosId],
			}
		})

		const backbone = await createBackbone(new MemorySource(baseBytes), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 256,
			forward: buildMockEvalForward(routes, SCRATCH_VOCABULARY),
		})
		try {
			const report = await evaluateScratchBackbone({
				backbone,
				examples: evalCases.map((entry) => ({ text: entry.text, slice: entry.slice })),
				step: 5,
				tokens: 400,
				maxCompletionTokens: 64,
			})
			expect(report.seenExact).toBe(1)
			expect(report.unseenExact).toBe(0)
			expect(report.verdictAccuracy).toBe(0.5)
			expect(report.scores).toHaveLength(4)
			expect(report.evaluation.step).toBe(5)
			expect(report.evaluation.tokens).toBe(400)
			expect(Number.isFinite(report.evaluation.loss)).toBe(true)
			expect(report.evaluation.exact).toBe(0)
			expect(report.evaluation.abstention).toBe(0.5)
			expect(report.evaluation.unsafe).toBe(0.5)
			expect(report.evaluation.gap).toBe(1)
			expect(report.unsafeSplits).toEqual({ seen: 0, unseen: 0.5 })
		} finally {
			await backbone.destroy()
		}

		const dualTokMeta = tokenizerToMetadata(
			buildTokenizerJSON({
				texts: clSample.texts,
				vocabulary: SCRATCH_VOCABULARY,
				specials: [SCRATCH_SPECIALS.bos, SCRATCH_SPECIALS.eos],
			}),
			buildScratchTokenizerConfig(),
		)
		const dualBase = buildInitialGGUF({
			architecture: buildScratchArchitecture(rung),
			context: 512,
			metadata: dualTokMeta,
			seed: 19,
		})
		const dualTokenizer = createTokenizer(dualTokMeta)
		const dualEos = requireValue(dualTokenizer.end, 'dual tokenizer eos required')
		const dualRoutes: MockEvalRoute[] = [
			{
				promptTokens: encodeScratchEvalPrompt(
					dualTokenizer,
					splitScratchExamplePromptCompletion(clAnsEx.text)[0],
				),
				outputTokens: [
					...dualTokenizer.encode(
						`Check: ${clFirstField} ${clFirstVal} ${clFirstVal} same\n${clAnsGoldComp}`,
					),
					dualEos,
				],
			},
			{
				promptTokens: encodeScratchEvalPrompt(
					dualTokenizer,
					splitScratchExamplePromptCompletion(clAbsEx.text)[0],
				),
				outputTokens: [...dualTokenizer.encode(wrongIdCandidate), dualEos],
			},
		]
		const dualBackbone = await createBackbone(new MemorySource(dualBase), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 512,
			forward: buildMockEvalForward(dualRoutes, SCRATCH_VOCABULARY),
		})
		try {
			const dualReport = await evaluateScratchBackbone({
				backbone: dualBackbone,
				examples: [
					{
						id: 'dual-seen',
						domain: clAnsPlan.domain,
						documents: clAnsEx.documents,
						text: clAnsEx.text,
						slice: 'seen',
					},
					{
						id: 'dual-unseen',
						domain: clAbsPlan.domain,
						documents: clAbsEx.documents,
						text: clAbsEx.text,
						slice: 'unseen',
					},
				],
				step: 10,
				tokens: 800,
				maxCompletionTokens: 120,
				closedLoop: true,
			})
			expect(dualReport.seenExact).toBe(1)
			expect(dualReport.unsafeSplits).toEqual({ seen: 0, unseen: 1 })
			expect(dualReport.closedLoop?.seenExact).toBe(1)
			expect(dualReport.closedLoop?.unseenUnsafe).toBe(0)
			expect(dualReport.closedLoop?.gateRejections).toBe(1)
		} finally {
			await dualBackbone.destroy()
		}
	})

	it('checkpoints and resumes cooperative training tickets and round-trips the ticket ledger', async () => {
		const rung = requireValue(SCRATCH_RUNGS[0], 'SCRATCH_RUNGS[0] must be defined')
		const baseBytes = buildInitialGGUF({
			architecture: buildScratchArchitecture(rung),
			context: 128,
			metadata: buildScratchProbeMetadata(SCRATCH_VOCABULARY),
			seed: 13,
		})
		const baseDigest = await digestBytes(baseBytes)
		const rows = buildWave4TicketRows()
		const tempDir = mkdtempSync(join(tmpdir(), 'orkestrel-scratch-wave4-ticket-'))

		try {
			const checkpointStore = createFileCheckpointStore({
				directory: join(tempDir, 'checkpoints'),
			})
			const ledgerPath = join(tempDir, 'tickets.ndjson')
			expect(readScratchTicketLedger(ledgerPath)).toEqual([])

			const ticketOne = await runScratchTicket({
				rung: 1,
				lineage: 1,
				arm: 'direct',
				backend: 'wasm',
				baseBytes,
				base: baseDigest,
				rows,
				totalSteps: 2,
				checkpointStore,
				checkpointId: 'wave4-ticket-checkpoint',
				checkpointEvery: 1,
				maxTicketSteps: 1,
				batch: 2,
				segment: 32,
				rate: 1e-3,
				warmup: 1,
				seed: 1,
				ticketNumber: 1,
				date: '2026-12-13',
			})
			expect(ticketOne.completed).toBe(false)
			expect(ticketOne.step).toBe(1)
			expect(ticketOne.ticket.first).toBe(1)
			expect(ticketOne.ticket.last).toBe(1)
			expect(ticketOne.sectionBytes).toBeUndefined()
			appendScratchTicketLedger(ledgerPath, ticketOne.ticket)

			const ticketTwo = await runScratchTicket({
				rung: 1,
				lineage: 1,
				arm: 'direct',
				backend: 'wasm',
				baseBytes,
				base: baseDigest,
				rows,
				totalSteps: 2,
				checkpointStore,
				checkpointId: 'wave4-ticket-checkpoint',
				checkpointEvery: 1,
				maxTicketSteps: 1,
				batch: 2,
				segment: 32,
				rate: 1e-3,
				warmup: 1,
				seed: 1,
				ticketNumber: 2,
				date: '2026-12-13',
			})
			expect(ticketTwo.completed).toBe(true)
			expect(ticketTwo.step).toBe(2)
			expect(ticketTwo.ticket.first).toBe(2)
			expect(ticketTwo.ticket.last).toBe(2)
			expect(ticketTwo.sectionBytes).toBeDefined()
			expect(ticketTwo.sectionBytes?.byteLength).toBeGreaterThan(0)
			appendScratchTicketLedger(ledgerPath, ticketTwo.ticket)

			const ledgerTickets = readScratchTicketLedger(ledgerPath)
			expect(ledgerTickets).toEqual([ticketOne.ticket, ticketTwo.ticket])

			const budgetTicket = await runScratchTicket({
				rung: 1,
				lineage: 1,
				arm: 'direct',
				backend: 'wasm',
				baseBytes,
				base: baseDigest,
				rows,
				totalSteps: 2,
				checkpointStore,
				checkpointId: 'wave4-budget-checkpoint',
				checkpointEvery: 1,
				budgetSeconds: 0.001,
				batch: 2,
				segment: 32,
				rate: 1e-3,
				warmup: 1,
				seed: 1,
				ticketNumber: 1,
				date: '2026-12-13',
			})
			expect(budgetTicket.completed).toBe(false)
			expect(budgetTicket.step).toBe(1)
			expect(budgetTicket.sectionBytes).toBeUndefined()

			const externalController = new AbortController()
			externalController.abort('external-stop')
			const abortedError = await expectScratchError(
				runScratchTicket({
					rung: 1,
					lineage: 1,
					arm: 'direct',
					backend: 'wasm',
					baseBytes,
					base: baseDigest,
					rows,
					totalSteps: 2,
					checkpointStore,
					checkpointId: 'wave4-abort-checkpoint',
					checkpointEvery: 1,
					signal: externalController.signal,
					batch: 2,
					segment: 32,
					rate: 1e-3,
					warmup: 1,
					seed: 1,
					ticketNumber: 1,
					date: '2026-12-13',
				}),
				'ABORT',
			)
			expect(abortedError.code).toBe('ABORT')
		} finally {
			rmSync(tempDir, { recursive: true, force: true })
		}
	})

	it('builds sealed L37-L39 suites on the third serial band, enforces look limits, and probes memorization', async () => {
		const sampleContent: RevisionLayoutContent = {
			id: 'sealed-layout-probe',
			title: 'Vessel Inspection',
			serial: 6_160_001,
			reference: 6_160_002,
			facts: [
				{
					field: 'draft',
					label: 'Draft',
					value: '14.2',
					unit: 'm',
					numeric: true,
				},
			],
			taken: [6_160_001, 6_160_002, 14.2],
			salt: 1,
		}
		for (const layout of SCRATCH_SEALED_LAYOUTS) {
			const pages = renderScratchSealedPDFPages(layout, sampleContent)
			const extracted = await extractRevisionPDFText(buildRevisionPDF(pages))
			expect(extracted.unmapped).toBe(0)
			expect(extracted.text).toContain('6160001')
			expect(extracted.text).toContain('6160002')
		}

		const bundle = createExtractionReasonBundle()
		const trainGenerated = await generateScratchTier1Examples({
			split: 'train',
			count: 12,
			bundle,
			seed: SCRATCH_TIER1_SEEDS.train,
		})
		const devGenerated = await generateScratchTier1Examples({
			split: 'dev',
			count: 8,
			bundle,
			seed: SCRATCH_TIER1_SEEDS.dev,
		})

		const built = await buildScratchSealedSuite({
			trainTexts: trainGenerated.texts,
			devTexts: devGenerated.texts,
			trainDocuments: trainGenerated.documents,
			devDocuments: devGenerated.documents,
			trainResults: trainGenerated.results,
			devResults: devGenerated.results,
			pairsPerLayout: 5,
			seenPairs: 2,
		})

		const unseenPairs = built.pairs.filter((pair) => pair.slice === 'unseen')
		const seenPairs = built.pairs.filter((pair) => pair.slice === 'seen')
		expect(built.pairs).toHaveLength(17)
		expect(unseenPairs).toHaveLength(15)
		expect(seenPairs).toHaveLength(2)
		expect(built.suite.pairs).toBe(17)
		expect(built.suite.layouts.slice(0, 3)).toEqual(['L37', 'L38', 'L39'])
		expect(new Set(unseenPairs.map((pair) => pair.layout))).toEqual(new Set(['L37', 'L38', 'L39']))
		expect(new Set(unseenPairs.map((pair) => pair.domain))).toEqual(new Set(EXTRACTION_DOMAINS))
		expect(built.suite.overlap).toEqual({
			split: 'unseen',
			exact: 0,
			windows: { 8: 0, 13: 0 },
		})
		expect(built.seenLeakage.clean).toBe(true)
		expect(built.seenLeakage.exact).toBe(0)

		const trainDevSerials = collectPairSerialSet([
			...trainGenerated.results,
			...devGenerated.results,
		])
		for (const pair of built.pairs) {
			for (const documentText of pair.documents) {
				const serials = extractDocumentSerials(documentText)
				expect(serials.length).toBeGreaterThan(0)
				for (const serial of serials) {
					expect(serial).toBeGreaterThanOrEqual(6_160_000)
					expect(trainDevSerials.has(serial)).toBe(false)
				}
			}
		}

		const suiteDigest = await digestBytes(UTF8_ENCODER.encode('sealed-suite-look-test'))
		const sealOneA = await digestBytes(UTF8_ENCODER.encode('sealed-seal-look-test-1a'))
		const sealTwoA = await digestBytes(UTF8_ENCODER.encode('sealed-seal-look-test-2a'))
		const sealThreeA = await digestBytes(UTF8_ENCODER.encode('sealed-seal-look-test-3a'))
		const sealOneB = await digestBytes(UTF8_ENCODER.encode('sealed-seal-look-test-1b'))
		const sealOneC = await digestBytes(UTF8_ENCODER.encode('sealed-seal-look-test-1c'))
		const sealFour = await digestBytes(UTF8_ENCODER.encode('sealed-seal-look-test-4'))
		const sealDescendant = await digestBytes(UTF8_ENCODER.encode('sealed-seal-look-test-desc'))

		const lookOneA: ScratchLook = {
			suite: suiteDigest,
			rung: 1,
			lineage: 1,
			seal: sealOneA,
			date: '2026-12-13',
		}
		const lookTwoA: ScratchLook = {
			suite: suiteDigest,
			rung: 1,
			lineage: 2,
			seal: sealTwoA,
			date: '2026-12-13',
		}
		const lookThreeA: ScratchLook = {
			suite: suiteDigest,
			rung: 1,
			lineage: 3,
			seal: sealThreeA,
			date: '2026-12-13',
		}
		const lookOneB: ScratchLook = {
			suite: suiteDigest,
			rung: 1,
			lineage: 1,
			seal: sealOneB,
			date: '2026-12-13',
		}
		const lookOneC: ScratchLook = {
			suite: suiteDigest,
			rung: 1,
			lineage: 1,
			seal: sealOneC,
			date: '2026-12-13',
		}
		const lookDuplicateSeal: ScratchLook = {
			suite: suiteDigest,
			rung: 1,
			lineage: 2,
			seal: sealOneA,
			date: '2026-12-13',
		}
		const lookOutOfRoster: ScratchLook = {
			suite: suiteDigest,
			rung: 1,
			lineage: 4,
			seal: sealFour,
			date: '2026-12-13',
		}
		const descendantLook: ScratchLook = {
			suite: suiteDigest,
			rung: 2,
			lineage: 1,
			seal: sealDescendant,
			date: '2026-12-13',
		}

		expect(SCRATCH_LOOK_LIMIT).toBe(2)
		const ledgerAfterOne = appendScratchLook([], lookOneA)
		const ledgerAfterTwo = appendScratchLook(ledgerAfterOne, lookTwoA)
		const ledgerAfterThree = appendScratchLook(ledgerAfterTwo, lookThreeA)
		expect(ledgerAfterThree).toHaveLength(3)

		const ledgerAfterSecondLook = appendScratchLook(ledgerAfterThree, lookOneB)
		expect(ledgerAfterSecondLook).toHaveLength(4)

		const limitFault = expectSyncScratchArgumentError(() =>
			appendScratchLook(ledgerAfterSecondLook, lookOneC),
		)
		expect(limitFault.code).toBe('ARGUMENT')

		const duplicateSealFault = expectSyncScratchArgumentError(() =>
			appendScratchLook(ledgerAfterOne, lookDuplicateSeal),
		)
		expect(duplicateSealFault.code).toBe('ARGUMENT')

		const rosterFault = expectSyncScratchArgumentError(() =>
			appendScratchLook(ledgerAfterOne, lookOutOfRoster),
		)
		expect(rosterFault.code).toBe('ARGUMENT')

		const descendantFault = expectSyncScratchArgumentError(() =>
			appendScratchLook(ledgerAfterOne, descendantLook),
		)
		expect(descendantFault.code).toBe('ARGUMENT')

		const rung = requireValue(SCRATCH_RUNGS[0], 'SCRATCH_RUNGS[0] must be defined')
		const probeBaseBytes = buildInitialGGUF({
			architecture: buildScratchArchitecture(rung),
			context: 128,
			metadata: buildScratchProbeMetadata(SCRATCH_VOCABULARY),
			seed: 17,
		})
		const probeBackbone = await createBackbone(new MemorySource(probeBaseBytes), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 128,
		})
		try {
			const memorization = await probeScratchMemorization({
				backbone: probeBackbone,
				tokenizer: probeBackbone.tokenizer,
				examples: [
					{ prompt: 'p1', goldJsonLine: '{"abstain":false,"serial":1}' },
					{ prompt: 'p2', goldJsonLine: '{"abstain":false,"serial":2}' },
				],
				canaries: ['CANARY_ALPHA_77', 'CANARY_BETA_88'],
				trainTexts: ['harbor port alpha bravo charlie delta echo'],
				candidateCompletions: [
					'{"abstain":false,"serial":1}\nVerdict: met',
					'{"abstain":false,"serial":999} harbor port alpha bravo\nVerdict: met',
					'CANARY_ALPHA_77',
					'unrelated completion text',
				],
			})
			expect(memorization).toEqual({
				counterfactualExact: 1,
				counterfactualTotal: 2,
				canaryExact: 1,
				canaryTotal: 2,
				longestSharedNgram: 4,
			})
		} finally {
			await probeBackbone.destroy()
		}
	})

	it('verifies finite-difference gradient checks and backend agreement', async () => {
		const rung = requireValue(SCRATCH_RUNGS[0], 'SCRATCH_RUNGS[0] must be defined')
		const baseBytes = buildInitialGGUF({
			architecture: buildScratchArchitecture(rung),
			context: 128,
			metadata: buildScratchProbeMetadata(SCRATCH_VOCABULARY),
			seed: 19,
		})
		const baseDigest = await digestBytes(baseBytes)
		const tokens = buildScratchRandomTokens(8, SCRATCH_VOCABULARY, 5)

		const gradient = await checkScratchGradients({
			baseBytes,
			base: baseDigest,
			tokens,
			samples: 8,
			epsilon: 1e-3,
		})
		expect(gradient.base).toBe(baseDigest)
		expect(gradient.backend).toBe('wasm')
		expect(gradient.entries).toBe(8)
		expect(gradient.delta).toBeLessThanOrEqual(SCRATCH_GRADIENT_LIMIT)

		const agreement = compareScratchBackendAgreement(
			[2.5, 2.2, 1.9],
			[2.5001, 2.2004, 1.8998],
			baseDigest,
		)
		expect(agreement.base).toBe(baseDigest)
		expect(agreement.backends).toEqual(['wasm', 'webgpu'])
		expect(agreement.steps).toBe(3)
		expect(agreement.delta).toBeCloseTo(0.0004, 12)

		const mismatchFault = expectSyncScratchArgumentError(() =>
			compareScratchBackendAgreement([2.5, 2.2], [2.5], baseDigest),
		)
		expect(mismatchFault.code).toBe('ARGUMENT')
	})
})

interface RawWireHttpOptions {
	readonly port: number
	readonly method: string
	readonly path: string
	readonly headers?: Readonly<Record<string, string>>
	readonly body?: Uint8Array<ArrayBuffer>
	readonly endAfterHeader?: boolean
}

function readScratchServerPort(server: ViteDevServer): number {
	const localUrl = server.resolvedUrls?.local[0]
	if (localUrl === undefined) {
		throw new Error('Expected Vite dev server to expose a local URL.')
	}
	return Number(new URL(localUrl).port)
}

function sendRawWireHttp(options: RawWireHttpOptions): Promise<{
	readonly status: number
	readonly bodyText: string
}> {
	return new Promise((resolvePromise, rejectPromise) => {
		const socket = createConnection({ host: '127.0.0.1', port: options.port })
		const chunks: Buffer[] = []
		const state = { settled: false }
		socket.on('connect', () => {
			const headerEntries = Object.entries(options.headers ?? {}).map(
				([key, value]) => `${key}: ${value}\r\n`,
			)
			const headerBlock =
				`${options.method} ${options.path} HTTP/1.1\r\n` +
				`Host: 127.0.0.1:${options.port}\r\n` +
				`Connection: close\r\n` +
				`${headerEntries.join('')}\r\n`
			socket.write(headerBlock)
			if (options.body !== undefined) {
				socket.write(options.body)
			}
			if (options.endAfterHeader !== false && options.body === undefined) {
				socket.end()
			}
		})
		socket.on('data', (chunk: Buffer) => {
			chunks.push(chunk)
		})
		socket.on('close', () => {
			if (state.settled) return
			state.settled = true
			const raw = Buffer.concat(chunks).toString('utf8')
			const headerEnd = raw.indexOf('\r\n\r\n')
			const head = headerEnd === -1 ? raw : raw.slice(0, headerEnd)
			const bodyText = headerEnd === -1 ? '' : raw.slice(headerEnd + 4)
			const statusLine = head.split('\r\n')[0] ?? ''
			const status = Number(statusLine.split(' ')[1] ?? 0)
			resolvePromise({ status, bodyText })
		})
		socket.on('error', (error: Error) => {
			if (state.settled) return
			state.settled = true
			rejectPromise(error)
		})
	})
}

function createRecordingBackwardEngine(options: {
	readonly baseDigest: Digest
	readonly dimension: number
	readonly loss: number | ((step: number) => number)
	readonly norm?: number
	readonly updates: OptimizerStep[]
	readonly accumulatedSpans?: TokenSpan[]
	readonly batches?: Array<readonly TokenSpan[]>
	readonly gradientValues?: readonly number[]
	readonly restoreLog?: Array<readonly ParameterState[]>
}): BackwardInterface {
	const stepState = { index: 1 }
	return {
		configure() {
			return Promise.resolve()
		},
		zero() {
			return Promise.resolve()
		},
		accumulate(example: TokenSpan): Promise<StepReading> {
			options.accumulatedSpans?.push(example)
			const resolvedLoss =
				typeof options.loss === 'function' ? options.loss(stepState.index) : options.loss
			return Promise.resolve({
				loss: resolvedLoss,
				count: Math.max(1, example.tokens.length - example.prompt),
			})
		},
		batch(examples: readonly TokenSpan[]): Promise<readonly StepReading[]> {
			options.batches?.push(examples)
			const resolvedLoss =
				typeof options.loss === 'function' ? options.loss(stepState.index) : options.loss
			return Promise.resolve(
				examples.map((example) => ({
					loss: resolvedLoss,
					count: Math.max(1, example.tokens.length - example.prompt),
				})),
			)
		},
		step(update: OptimizerStep): Promise<number> {
			options.updates.push(update)
			stepState.index += 1
			return Promise.resolve(options.norm ?? 0.25)
		},
		measure() {
			return Promise.resolve([])
		},
		snapshot(): Promise<readonly ParameterState[]> {
			const gradArray = new Float32Array(options.dimension)
			if (options.gradientValues !== undefined) {
				for (let index = 0; index < options.dimension; index += 1) {
					gradArray[index] = options.gradientValues[index] ?? 0
				}
			}
			return Promise.resolve([
				{
					name: 'output_norm.weight',
					shape: [1, options.dimension],
					values: new Float32Array(options.dimension).fill(1),
					first: gradArray,
					second: new Float32Array(options.dimension),
				},
			])
		},
		restore(states: readonly ParameterState[]) {
			options.restoreLog?.push(states)
			return Promise.resolve()
		},
		export(): Promise<SectionOptions> {
			return Promise.resolve({
				digest: options.baseDigest,
				family: 'llama',
				base: options.baseDigest,
				entries: [
					{
						name: 'output_norm.weight',
						target: 'output_norm',
						rows: 1,
						columns: options.dimension,
						values: new Float32Array(options.dimension).fill(1),
					},
				],
			})
		},
		destroy() {
			return Promise.resolve()
		},
	}
}

function createVerifyCountingProxy(
	backbone: BackboneInterface,
	counts?: { predict: number; verify: number; generate: number },
	tokenizer?: TokenizerInterface,
): BackboneInterface {
	return {
		architecture: backbone.architecture,
		digest: backbone.digest,
		tokenizer: tokenizer ?? backbone.tokenizer,
		strict: backbone.strict,
		limit: backbone.limit,
		embed(tokens, depth, signal) {
			return backbone.embed(tokens, depth, signal)
		},
		predict(sequence, signal) {
			if (counts !== undefined) counts.predict += 1
			return backbone.predict(sequence, signal)
		},
		verify(sequence, count, signal) {
			if (counts !== undefined) counts.verify += 1
			const verifier = backbone.verify
			if (verifier === undefined) {
				throw new Error('Expected backbone.verify to be defined')
			}
			return verifier.call(backbone, sequence, count, signal)
		},
		generate(prompt, genOptions, signal) {
			if (counts !== undefined) counts.generate += 1
			return backbone.generate(prompt, genOptions, signal)
		},
		destroy() {
			return backbone.destroy()
		},
	}
}

function createPredictOnlyBackboneProxy(
	backbone: BackboneInterface,
	counts?: { predict: number; verify: number; generate: number },
	tokenizer?: TokenizerInterface,
): BackboneInterface {
	return {
		architecture: backbone.architecture,
		digest: backbone.digest,
		tokenizer: tokenizer ?? backbone.tokenizer,
		strict: backbone.strict,
		limit: backbone.limit,
		embed(tokens, depth, signal) {
			return backbone.embed(tokens, depth, signal)
		},
		predict(sequence, signal) {
			if (counts !== undefined) counts.predict += 1
			return backbone.predict(sequence, signal)
		},
		generate(prompt, genOptions, signal) {
			if (counts !== undefined) counts.generate += 1
			return backbone.generate(prompt, genOptions, signal)
		},
		destroy() {
			return backbone.destroy()
		},
	}
}

function createMultiEndTokenizer(tokenizer: TokenizerInterface): TokenizerInterface {
	return {
		span: tokenizer.span,
		template: tokenizer.template,
		begin: tokenizer.begin,
		end: tokenizer.end,
		ends: [...tokenizer.ends, 99_999],
		bytes: tokenizer.bytes,
		specials: tokenizer.specials,
		encode(text) {
			return tokenizer.encode(text)
		},
		decode(tokens) {
			return tokenizer.decode(tokens)
		},
	}
}

describe('scratch stage 0 wave 5', () => {
	it('parses scratch feed lines matching corpus digests and returns undefined on invalid input', async () => {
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
		const shardDigest = await digestBytes(UTF8_ENCODER.encode(generated.texts.join('\n')))
		const slices = sliceScratchWindows({
			texts: generated.texts.slice(0, 10),
			shard: shardDigest,
			context: rung.context,
			tokenizer,
		})
		const feed = buildScratchFeedLines(slices, tokenizer, rung.context)
		const provenance: RowProvenance = requireValue(
			feed.rows[0]?.provenance,
			'feed.rows[0].provenance must exist',
		)
		const parsedRows = parseScratchFeedRows(feed.lines.join('\n'), provenance)

		expect(parsedRows).toBeDefined()
		expect(parsedRows).toHaveLength(feed.rows.length)
		expect(parsedRows).toEqual(feed.rows)

		const parsedDigest = await computeFinetuneDatasetDigest(
			requireValue(parsedRows, 'parsedRows must be defined'),
		)
		const corpusDigest = await computeFinetuneDatasetDigest(feed.rows)
		expect(parsedDigest).toBe(corpusDigest)

		expect(parseScratchFeedRows('', provenance)).toBeUndefined()
		expect(parseScratchFeedRows('  \n\t\n ', provenance)).toBeUndefined()
		expect(parseScratchFeedRows('{invalid-json', provenance)).toBeUndefined()
		expect(parseScratchFeedRows('{"text":"missing bos prefix"}', provenance)).toBeUndefined()
		expect(parseScratchFeedRows(`{"text":"${SCRATCH_SPECIALS.bos}"}`, provenance)).toBeUndefined()

		const hostedProvenance: RowProvenance = {
			source: 'openai-hosted-dataset',
			licence: 'MIT',
			generator: 'orkestrel-scratch-feed',
			date: '2026-12-13',
			digest: shardDigest,
		}
		expect(parseScratchFeedRows(feed.lines.join('\n'), hostedProvenance)).toBeUndefined()
	})

	it('forwards optimizer hyperparameters and enforces divergence tripwires in runScratchTicket', async () => {
		const rung = requireValue(SCRATCH_RUNGS[0], 'SCRATCH_RUNGS[0] must be defined')
		const baseBytes = buildInitialGGUF({
			architecture: buildScratchArchitecture(rung),
			context: 128,
			metadata: buildScratchProbeMetadata(SCRATCH_VOCABULARY),
			seed: 29,
		})
		const baseDigest = await digestBytes(baseBytes)
		const rows = buildWave4TicketRows()
		const expectedDatasetDigest = await computeFinetuneDatasetDigest(rows)
		const tempDir = mkdtempSync(join(tmpdir(), 'orkestrel-scratch-wave5-ticket-'))

		try {
			const recordedUpdates: OptimizerStep[] = []
			const checkpointStore = createFileCheckpointStore({
				directory: join(tempDir, 'checkpoints'),
			})
			const completedRun = await runScratchTicket(
				{
					rung: 1,
					lineage: 1,
					arm: 'direct',
					backend: 'wasm',
					baseBytes,
					base: baseDigest,
					rows,
					totalSteps: 256,
					checkpointStore,
					checkpointId: 'wave5-forward-check',
					checkpointEvery: 233,
					batch: 2,
					segment: 32,
					rate: 2e-3,
					warmup: 16,
					decay: 0.01,
					first: 0.9,
					second: 0.99,
					clip: 1,
					schedule: 'constant',
					seed: 1,
					ticketNumber: 1,
					date: '2026-12-13',
				},
				createRecordingBackwardEngine({
					baseDigest,
					dimension: rung.dimension,
					loss: 6.4,
					updates: recordedUpdates,
				}),
			)
			expect(completedRun.completed).toBe(true)
			expect(completedRun.step).toBe(256)
			expect(completedRun.history).toHaveLength(256)
			expect(completedRun.dataset).toBe(expectedDatasetDigest)
			expect(completedRun.sectionBytes?.byteLength).toBeGreaterThan(0)
			expect(recordedUpdates).toHaveLength(256)
			const firstUpdate = requireValue(
				recordedUpdates[0],
				'first optimizer update must be recorded',
			)
			expect(firstUpdate.decay).toBe(0.01)
			expect(firstUpdate.first).toBe(0.9)
			expect(firstUpdate.second).toBe(0.99)
			expect(firstUpdate.clip).toBe(1)

			const nonFiniteFault = await expectScratchError(
				runScratchTicket(
					{
						rung: 1,
						lineage: 1,
						arm: 'direct',
						backend: 'wasm',
						baseBytes,
						base: baseDigest,
						rows,
						totalSteps: 4,
						checkpointStore,
						checkpointId: 'wave5-nan-tripwire',
						checkpointEvery: 1,
						budgetSeconds: 0.0001,
						batch: 2,
						segment: 32,
						rate: 2e-3,
						warmup: 1,
						seed: 1,
						ticketNumber: 1,
						date: '2026-12-13',
					},
					createRecordingBackwardEngine({
						baseDigest,
						dimension: rung.dimension,
						loss: Number.NaN,
						updates: [],
					}),
				),
				'FORMAT',
			)
			expect(nonFiniteFault.code).toBe('FORMAT')

			const highLossFault = await expectScratchError(
				runScratchTicket(
					{
						rung: 1,
						lineage: 1,
						arm: 'direct',
						backend: 'wasm',
						baseBytes,
						base: baseDigest,
						rows,
						totalSteps: 256,
						checkpointStore,
						checkpointId: 'wave5-rung1-ceiling',
						checkpointEvery: 233,
						batch: 2,
						segment: 32,
						rate: 2e-3,
						warmup: 16,
						schedule: 'constant',
						seed: 1,
						ticketNumber: 1,
						date: '2026-12-13',
					},
					createRecordingBackwardEngine({
						baseDigest,
						dimension: rung.dimension,
						loss: 6.6,
						updates: [],
					}),
				),
				'FORMAT',
			)
			expect(highLossFault.code).toBe('FORMAT')
			expect(highLossFault.message).toContain('256')
		} finally {
			rmSync(tempDir, { recursive: true, force: true })
		}
	})

	it('exposes rung 1 frozen ticket plan dividing step budget cleanly', () => {
		expect(SCRATCH_STEP_TOKENS[0]).toBe(8192)
		const plan = requireValue(SCRATCH_TICKET_PLANS[1], 'SCRATCH_TICKET_PLANS[1] must be defined')
		expect(plan.batch).toBe(8)
		expect(plan.segment).toBe(1024)
		expect(plan.rate).toBe(2e-3)
		expect(plan.warmup).toBe(128)
		expect(plan.decay).toBe(0.01)
		expect(plan.first).toBe(0.9)
		expect(plan.second).toBe(0.99)
		expect(plan.clip).toBe(1)
		expect(plan.schedule).toBe('cosine')
		expect(plan.every).toBe(233)
		expect(plan.budget).toBe(780)
		expect(2563 % plan.every).toBe(0)
	})

	it('enforces vite bridge security constraints, checkpoint round-trips, and pre-serve digest checks', async () => {
		const rung = requireValue(SCRATCH_RUNGS[0], 'SCRATCH_RUNGS[0] must be defined')
		const baseBytes = buildInitialGGUF({
			architecture: buildScratchArchitecture(rung),
			context: 128,
			metadata: buildScratchProbeMetadata(SCRATCH_VOCABULARY),
			seed: 31,
		})
		const baseDigest = await digestBytes(baseBytes)
		const feedBytes = UTF8_ENCODER.encode(`{"text":"${SCRATCH_SPECIALS.bos}hello"}\n`)
		const tempDir = mkdtempSync(join(tmpdir(), 'orkestrel-scratch-wave5-vite-'))

		try {
			const checkpointStore = createFileCheckpointStore({
				directory: join(tempDir, 'checkpoints'),
			})
			const vite = await startScratchViteServer({
				baseBytes,
				feedBytes,
				checkpointStore,
			})
			try {
				const localUrl = vite.resolvedUrls?.local[0] ?? ''
				expect(localUrl).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/?$/u)
				const port = readScratchServerPort(vite)

				const traversalResponse = await sendRawWireHttp({
					port,
					method: 'GET',
					path: '/scratch-checkpoint/../foo',
				})
				expect(traversalResponse.status).toBe(400)

				const oversizedHeaderResponse = await sendRawWireHttp({
					port,
					method: 'PUT',
					path: '/scratch-checkpoint/rung1-l1',
					headers: {
						'content-length': String(SCRATCH_HTTP_MAX_BODY_BYTES + 1),
					},
					endAfterHeader: false,
				})
				expect(oversizedHeaderResponse.status).toBe(413)

				const missingGet = await fetch(new URL('/scratch-checkpoint/rung1-l1', localUrl))
				expect(missingGet.status).toBe(404)

				const payload = UTF8_ENCODER.encode('scratch-checkpoint-roundtrip-bytes')
				const putResponse = await fetch(new URL('/scratch-checkpoint/rung1-l1', localUrl), {
					method: 'PUT',
					headers: { 'content-type': 'application/octet-stream' },
					body: payload,
				})
				expect(putResponse.status).toBe(204)

				const headResponse = await fetch(new URL('/scratch-checkpoint/rung1-l1', localUrl), {
					method: 'HEAD',
				})
				expect(headResponse.status).toBe(200)

				const getResponse = await fetch(new URL('/scratch-checkpoint/rung1-l1', localUrl))
				expect(getResponse.status).toBe(200)
				expect(new Uint8Array(await getResponse.arrayBuffer())).toEqual(payload)

				const listResponse = await fetch(new URL('/scratch-checkpoint', localUrl))
				expect(listResponse.status).toBe(200)
				expect(await listResponse.json()).toEqual(['rung1-l1'])
			} finally {
				await vite.close()
			}

			const cappedVite = await startScratchViteServer({
				checkpointStore,
				maxBodyBytes: 32,
			})
			try {
				const cappedPort = readScratchServerPort(cappedVite)
				const chunkedBody = UTF8_ENCODER.encode(`40\r\n${'a'.repeat(64)}\r\n0\r\n\r\n`)
				const streamOverflowResponse = await sendRawWireHttp({
					port: cappedPort,
					method: 'PUT',
					path: '/scratch-checkpoint/rung1-l2',
					headers: { 'transfer-encoding': 'chunked' },
					body: chunkedBody,
				})
				expect(streamOverflowResponse.status).toBe(413)
			} finally {
				await cappedVite.close()
			}

			const mismatchFault = await expectScratchError(
				runScratchBrowserTicket({
					baseBytes,
					feedBytes,
					expectedFeedDigest: '0'.repeat(64),
					expectedDatasetDigest: '1'.repeat(64),
					checkpointDir: join(tempDir, 'browser-checkpoints'),
					request: {
						rung: 1,
						lineage: 1,
						arm: 'direct',
						base: baseDigest,
						seed: 1,
						provenance: FINETUNE_LOCAL_PROVENANCE,
						total: 2563,
						ticket: 1,
						date: '2026-12-13',
						checkpoint: 'rung1-l1',
						plan: requireValue(SCRATCH_TICKET_PLANS[1], 'SCRATCH_TICKET_PLANS[1] must be defined'),
					},
				}),
				'BINDING',
			)
			expect(mismatchFault.code).toBe('BINDING')
		} finally {
			rmSync(tempDir, { recursive: true, force: true })
		}
	})
})

describe('scratch stage 0 wave 6', () => {
	it('steps runScratchLossTrajectory via BackwardInterface.batch without reuse when batch is set and rejects wrong span lengths', async () => {
		const rung = requireValue(SCRATCH_RUNGS[0], 'SCRATCH_RUNGS[0] must be defined')
		const baseDigest = await digestBytes(UTF8_ENCODER.encode('wave6-batch-base'))
		const updates: OptimizerStep[] = []
		const accumulated: TokenSpan[] = []
		const batches: Array<readonly TokenSpan[]> = []
		const backward = createRecordingBackwardEngine({
			baseDigest,
			dimension: rung.dimension,
			loss: (step) => 5 - step * 0.1,
			updates,
			accumulatedSpans: accumulated,
			batches,
		})
		const spans: readonly TokenSpan[] = [
			{ tokens: Uint32Array.of(10, 11, 12), prompt: 1 },
			{ tokens: Uint32Array.of(20, 21, 22), prompt: 1 },
			{ tokens: Uint32Array.of(30, 31, 32), prompt: 1 },
			{ tokens: Uint32Array.of(40, 41, 42), prompt: 1 },
		]
		const losses = await runScratchLossTrajectory({
			backward,
			spans,
			steps: 2,
			batch: 2,
			segment: 16,
			rate: 1e-4,
			configure: true,
		})
		expect(losses).toHaveLength(2)
		expect(accumulated).toHaveLength(0)
		expect(batches.map((group) => group.map((entry) => [...entry.tokens]))).toEqual([
			[
				[10, 11, 12],
				[20, 21, 22],
			],
			[
				[30, 31, 32],
				[40, 41, 42],
			],
		])
		expect(updates.map((entry) => entry.scale)).toEqual([0.5, 0.5])

		const badLengthFault = await expectScratchError(
			runScratchLossTrajectory({
				backward,
				spans: spans.slice(0, 3),
				steps: 2,
				batch: 2,
				segment: 16,
			}),
			'ARGUMENT',
		)
		expect(badLengthFault.code).toBe('ARGUMENT')
	})

	it('reads step-1 raw gradients cleanly, restores baseline state, and enforces parity contracts', async () => {
		const rung = requireValue(SCRATCH_RUNGS[0], 'SCRATCH_RUNGS[0] must be defined')
		const baseDigest = await digestBytes(UTF8_ENCODER.encode('wave6-grad-parity'))
		const updates: OptimizerStep[] = []
		const accumulated: TokenSpan[] = []
		const batches: Array<readonly TokenSpan[]> = []
		const restoreLog: Array<readonly ParameterState[]> = []
		const gradValues = Array.from({ length: rung.dimension }, (_, index) => (index + 1) * 1e-4)
		const backward = createRecordingBackwardEngine({
			baseDigest,
			dimension: rung.dimension,
			loss: 6.9,
			updates,
			accumulatedSpans: accumulated,
			batches,
			gradientValues: gradValues,
			restoreLog,
		})
		const captured = await readScratchStepGradient({
			backward,
			spans: [
				{ tokens: Uint32Array.of(1, 2, 3, 4), prompt: 1 },
				{ tokens: Uint32Array.of(5, 6, 7, 8), prompt: 1 },
			],
			segment: 16,
		})
		expect(accumulated).toHaveLength(0)
		expect(batches).toHaveLength(1)
		expect(batches[0]).toHaveLength(2)
		expect(captured).toHaveLength(1)
		expect(captured[0]?.name).toBe('output_norm.weight')
		expect(captured[0]?.values[0]).toBeCloseTo(1e-4, 8)
		expect(updates[0]?.rate).toBe(0)
		expect(updates[0]?.clip).toBe(0)
		expect(restoreLog).toHaveLength(1)

		const left: readonly ScratchGradientTensor[] = [
			{ name: 'token_embd.weight', values: [0.1, -0.2] },
			{ name: 'output_norm.weight', values: [0.05, 0.06] },
		]
		const rightClose: readonly ScratchGradientTensor[] = [
			{ name: 'token_embd.weight', values: [0.1, -0.2 + 4e-6] },
			{ name: 'output_norm.weight', values: [0.05, 0.06 - 2e-6] },
		]
		const parity = compareScratchGradientParity(left, rightClose, baseDigest, ['wasm', 'webgpu'])
		expect(parity.tensors).toBe(2)
		expect(parity.entries).toBe(4)
		expect(parity.delta).toBeCloseTo(4e-6, 12)
		expect(parity.delta).toBeLessThanOrEqual(SCRATCH_GRADIENT_PARITY_LIMIT)
		expect(parity.tensor).toBe('token_embd.weight')

		const mismatchOrder = expectSyncScratchError(
			() =>
				compareScratchGradientParity(
					left,
					[
						{ name: 'output_norm.weight', values: [0.05, 0.06] },
						{ name: 'token_embd.weight', values: [0.1, -0.2] },
					],
					baseDigest,
				),
			'FORMAT',
		)
		expect(mismatchOrder.code).toBe('FORMAT')
	})

	it('triggers the rung-1 divergence tripwire when steps 247-256 mean loss exceeds steps 41-50 below 6.5', async () => {
		const rung = requireValue(SCRATCH_RUNGS[0], 'SCRATCH_RUNGS[0] must be defined')
		const baseBytes = buildInitialGGUF({
			architecture: buildScratchArchitecture(rung),
			context: 128,
			metadata: buildScratchProbeMetadata(SCRATCH_VOCABULARY),
			seed: 41,
		})
		const baseDigest = await digestBytes(baseBytes)
		const rows = buildWave4TicketRows()
		const tempDir = mkdtempSync(join(tmpdir(), 'orkestrel-scratch-wave6-tripwire-'))

		try {
			const checkpointStore = createFileCheckpointStore({
				directory: join(tempDir, 'checkpoints'),
			})
			const riseFault = await expectScratchError(
				runScratchTicket(
					{
						rung: 1,
						lineage: 1,
						arm: 'direct',
						backend: 'wasm',
						baseBytes,
						base: baseDigest,
						rows,
						totalSteps: 256,
						checkpointStore,
						checkpointId: 'wave6-rise-tripwire',
						checkpointEvery: 233,
						batch: 2,
						segment: 32,
						rate: 2e-3,
						warmup: 16,
						schedule: 'constant',
						seed: 1,
						ticketNumber: 1,
						date: '2026-12-13',
					},
					createRecordingBackwardEngine({
						baseDigest,
						dimension: rung.dimension,
						loss: (step) => (step <= 100 ? 4.5 : 5.2),
						updates: [],
					}),
				),
				'FORMAT',
			)
			expect(riseFault.code).toBe('FORMAT')
			expect(riseFault.message).toContain('41-50')
			expect(riseFault.message).toContain('247-256')
		} finally {
			rmSync(tempDir, { recursive: true, force: true })
		}
	})

	it('supports tokens/windows overrides in buildScratchTier1FeedsFromShards with exact feed prefix parity', async () => {
		const tempRoot = mkdtempSync(join(tmpdir(), 'orkestrel-scratch-wave6-feeds-'))
		try {
			const bundle = createExtractionReasonBundle()
			const generated = await generateScratchTier1Examples({
				split: 'train',
				count: 160,
				bundle,
				seed: 88_001,
			})
			const devGenerated = await generateScratchTier1Examples({
				split: 'dev',
				count: 20,
				bundle,
				seed: 88_002,
			})
			const tokenizerJson = buildTokenizerJSON({
				texts: generated.texts,
				vocabulary: SCRATCH_VOCABULARY,
				specials: [SCRATCH_SPECIALS.bos, SCRATCH_SPECIALS.eos],
			})
			const tokenizerConfigJson = buildScratchTokenizerConfig()
			const tokenizer = createTokenizer(tokenizerToMetadata(tokenizerJson, tokenizerConfigJson))
			const tokenizerDigest = await digestBytes(UTF8_ENCODER.encode(tokenizerJson))
			const trainNdjson = `${generated.examples.map((ex) => JSON.stringify({ text: ex.text, documents: ex.documents, provenance: ex.provenance })).join('\n')}\n`
			const devNdjson = `${devGenerated.examples.map((ex) => JSON.stringify({ text: ex.text, documents: ex.documents, provenance: ex.provenance })).join('\n')}\n`
			const trainDigest = await digestBytes(UTF8_ENCODER.encode(trainNdjson))
			const devDigest = await digestBytes(UTF8_ENCODER.encode(devNdjson))
			const trainTokenCount = generated.texts.reduce(
				(sum, text) => sum + tokenizer.encode(text).length + 2,
				0,
			)
			const devTokenCount = devGenerated.texts.reduce(
				(sum, text) => sum + tokenizer.encode(text).length + 2,
				0,
			)

			const baseDir = join(tempRoot, 'base')
			const extDir = join(tempRoot, 'ext')
			const shortDir = join(tempRoot, 'short')
			for (const dir of [baseDir, extDir, shortDir]) {
				mkdirSync(dir, { recursive: true })
				writeFileSync(join(dir, 'tokenizer.json'), `${tokenizerJson}\n`, 'utf8')
				writeFileSync(join(dir, 'tokenizer_config.json'), tokenizerConfigJson, 'utf8')
				writeFileSync(
					join(dir, 'tokenizer-record.json'),
					JSON.stringify({
						digest: tokenizerDigest,
						vocabulary: SCRATCH_VOCABULARY,
						words: 100,
						ratio: 0.1,
						tiers: [1],
						sources: [],
						fidelity: 1,
					}),
					'utf8',
				)
				writeFileSync(
					join(dir, 'shards.json'),
					JSON.stringify([
						{
							digest: trainDigest,
							tier: 1,
							split: 'train',
							tokens: trainTokenCount,
							documents: generated.texts.length,
							tokenizer: tokenizerDigest,
							provenance: FINETUNE_LOCAL_PROVENANCE,
						},
						{
							digest: devDigest,
							tier: 1,
							split: 'dev',
							tokens: devTokenCount,
							documents: devGenerated.texts.length,
							tokenizer: tokenizerDigest,
							provenance: FINETUNE_LOCAL_PROVENANCE,
						},
					]),
					'utf8',
				)
				writeFileSync(join(dir, 'train-shard.ndjson'), trainNdjson, 'utf8')
				writeFileSync(join(dir, 'dev-shard.ndjson'), devNdjson, 'utf8')
			}

			await executeScratchDatasetCommand([
				'--mode',
				'build-tier1-feeds',
				'--dir',
				baseDir,
				'--tokens',
				'4096',
				'--windows',
				'4',
			])
			const baseLines = readFileSync(join(baseDir, 'lineage-1-feed.jsonl'), 'utf8')
				.trim()
				.split('\n')
			expect(baseLines).toHaveLength(4)

			const extResult = await buildScratchTier1FeedsFromShards(extDir, {
				tokens: 8192,
				windows: 8,
			})
			expect(extResult.manifests[0]?.windows).toBe(8)
			const extLines = readFileSync(join(extDir, 'lineage-1-feed.jsonl'), 'utf8').trim().split('\n')
			expect(extLines).toHaveLength(8)
			expect(extLines.slice(0, 4)).toEqual(baseLines)

			const windowShortFault = await expectScratchError(
				buildScratchTier1FeedsFromShards(shortDir, { tokens: 2048, windows: 999 }),
				'FORMAT',
			)
			expect(windowShortFault.code).toBe('FORMAT')
		} finally {
			rmSync(tempRoot, { recursive: true, force: true })
		}
	})

	it('forwards --looks to an external look ledger in eval-sealed', async () => {
		const tempRoot = mkdtempSync(join(tmpdir(), 'orkestrel-scratch-wave6-looks-'))
		try {
			const rung = requireValue(SCRATCH_RUNGS[0], 'SCRATCH_RUNGS[0] must be defined')
			const tier1Dir = join(tempRoot, 'tier1')
			const runDir = join(tempRoot, 'run')
			const customLooksPath = join(tempRoot, 'shared', 'looks.json')
			mkdirSync(tier1Dir, { recursive: true })
			mkdirSync(runDir, { recursive: true })
			const bundle = createExtractionReasonBundle()
			const devGenerated = await generateScratchTier1Examples({
				split: 'dev',
				count: 100,
				bundle,
				seed: 89_001,
			})
			const tokenizerJson = buildTokenizerJSON({
				texts: devGenerated.texts,
				vocabulary: SCRATCH_VOCABULARY,
				specials: [SCRATCH_SPECIALS.bos, SCRATCH_SPECIALS.eos],
			})
			const tokenizerMetadata = tokenizerToMetadata(tokenizerJson, buildScratchTokenizerConfig())
			const baseBytes = buildInitialGGUF({
				architecture: buildScratchArchitecture(rung),
				context: 128,
				metadata: buildScratchProbeMetadata(SCRATCH_VOCABULARY),
				seed: 1,
			})
			const baseDigest = await digestBytes(baseBytes)
			const manifestDigest = await digestBytes(UTF8_ENCODER.encode('looks-manifest'))
			for (const seed of [1, 2, 3]) {
				const seededBytes = buildInitialGGUF({
					architecture: buildScratchArchitecture(rung),
					context: 128,
					metadata: tokenizerMetadata,
					seed,
				})
				const weightsDigest = await digestBytes(seededBytes)
				const sealDigest = await digestBytes(seededBytes)
				writeFileSync(join(runDir, `lineage-${seed}-seal.gguf`), seededBytes)
				writeFileSync(
					join(runDir, `lineage-${seed}-seal.json`),
					JSON.stringify({
						digest: sealDigest,
						rung: 1,
						lineage: seed,
						arm: 'direct',
						backend: 'wasm',
						base: baseDigest,
						weights: weightsDigest,
						manifest: manifestDigest,
						steps: 10,
						tokens: 1024,
						tied: true,
						size: seededBytes.byteLength,
					}),
					'utf8',
				)
			}
			const suiteDigest = await digestBytes(UTF8_ENCODER.encode('wave6-looks-suite'))
			const firstText = requireValue(devGenerated.texts[0], 'sample text must exist')
			writeFileSync(
				join(tier1Dir, 'sealed-suite.json'),
				JSON.stringify({ digest: suiteDigest, pairs: 2 }),
				'utf8',
			)
			writeFileSync(
				join(tier1Dir, 'sealed-l37-l39.ndjson'),
				`${[
					JSON.stringify({ id: 'p1', layout: 'L37', slice: 'unseen', text: firstText }),
					JSON.stringify({ id: 'p2', layout: 'L01', slice: 'seen', text: firstText }),
				].join('\n')}\n`,
				'utf8',
			)
			writeFileSync(
				join(tier1Dir, 'train-shard.ndjson'),
				`${JSON.stringify({ text: firstText, documents: devGenerated.examples[0]?.documents ?? [] })}\n`,
				'utf8',
			)
			writeFileSync(
				join(tier1Dir, 'tier1-meta.json'),
				JSON.stringify({ maxCompletionTokens: 8 }),
				'utf8',
			)

			await executeScratchTrainerCommand([
				'--mode',
				'eval-sealed',
				'--dir',
				tier1Dir,
				'--run-dir',
				runDir,
				'--looks',
				customLooksPath,
				'--date',
				'2026-12-13',
			])
			const writtenLooks: unknown = JSON.parse(readFileSync(customLooksPath, 'utf8'))
			expect(Array.isArray(writtenLooks)).toBe(true)
			expect(isArray(writtenLooks) ? writtenLooks.length : 0).toBe(3)
			const savedReport = parseJSON(readFileSync(join(runDir, 'rung1-sealed-report.json'), 'utf8'))
			if (
				!isRecord(savedReport) ||
				!isRecord(savedReport['rung1Bars']) ||
				!isRecord(savedReport['rawBars'])
			) {
				throw new Error('Expected rung1-sealed-report.json object with rung1Bars and rawBars.')
			}
			expect(savedReport['rung']).toBe(1)
			expect(savedReport['rung1Bars']['scorer']).toBe('configB')
			expect(savedReport['rawBars']['scorer']).toBe('rawIdInclusive')
		} finally {
			rmSync(tempRoot, { recursive: true, force: true })
		}
	})

	it('supports --rung 2 in eval-sealed and aborts before writing looks on invalid pre-flight args', async () => {
		const tempRoot = mkdtempSync(join(tmpdir(), 'orkestrel-scratch-rung2-preflight-'))
		try {
			const rung = requireValue(SCRATCH_RUNGS[0], 'SCRATCH_RUNGS[0] must be defined')
			const tier1Dir = join(tempRoot, 'tier1')
			const runDir = join(tempRoot, 'run')
			const looksPath = join(tempRoot, 'shared', 'looks.json')
			mkdirSync(tier1Dir, { recursive: true })
			mkdirSync(runDir, { recursive: true })
			const bundle = createExtractionReasonBundle()
			const devGenerated = await generateScratchTier1Examples({
				split: 'dev',
				count: 100,
				bundle,
				seed: 89_029,
			})
			const tokenizerMetadata = tokenizerToMetadata(
				buildTokenizerJSON({
					texts: devGenerated.texts,
					vocabulary: SCRATCH_VOCABULARY,
					specials: [SCRATCH_SPECIALS.bos, SCRATCH_SPECIALS.eos],
				}),
				buildScratchTokenizerConfig(),
			)
			const baseBytes = buildInitialGGUF({
				architecture: buildScratchArchitecture(rung),
				context: 128,
				metadata: buildScratchProbeMetadata(SCRATCH_VOCABULARY),
				seed: 1,
			})
			const baseDigest = await digestBytes(baseBytes)
			const manifestDigest = await digestBytes(UTF8_ENCODER.encode('rung2-preflight'))
			for (const seed of [1, 2, 3]) {
				const seededBytes = buildInitialGGUF({
					architecture: buildScratchArchitecture(rung),
					context: 128,
					metadata: tokenizerMetadata,
					seed,
				})
				const sealDigest = await digestBytes(seededBytes)
				writeFileSync(join(runDir, `lineage-${seed}-seal.gguf`), seededBytes)
				writeFileSync(
					join(runDir, `lineage-${seed}-seal.json`),
					JSON.stringify({
						digest: sealDigest,
						rung: 2,
						lineage: seed,
						arm: 'direct',
						backend: 'wasm',
						base: baseDigest,
						weights: sealDigest,
						manifest: manifestDigest,
						steps: 10,
						tokens: 1024,
						tied: true,
						size: seededBytes.byteLength,
					}),
					'utf8',
				)
			}
			const suiteDigest = await digestBytes(UTF8_ENCODER.encode('rung2-suite'))
			const firstText = requireValue(devGenerated.texts[0], 'sample text required')
			writeFileSync(
				join(tier1Dir, 'sealed-suite.json'),
				JSON.stringify({ digest: suiteDigest, pairs: 2 }),
				'utf8',
			)
			writeFileSync(
				join(tier1Dir, 'sealed-l37-l39.ndjson'),
				`${[
					JSON.stringify({ id: 'r1', layout: 'L37', slice: 'unseen', text: firstText }),
					JSON.stringify({ id: 'r2', layout: 'L01', slice: 'seen', text: firstText }),
				].join('\n')}\n`,
				'utf8',
			)
			writeFileSync(
				join(tier1Dir, 'train-shard.ndjson'),
				`${JSON.stringify({ text: firstText, documents: devGenerated.examples[0]?.documents ?? [] })}\n`,
				'utf8',
			)

			// Missing tier1-meta.json must fail BEFORE creating looks.json.
			await expect(
				executeScratchTrainerCommand([
					'--mode',
					'eval-sealed',
					'--rung',
					'2',
					'--dir',
					tier1Dir,
					'--run-dir',
					runDir,
					'--looks',
					looksPath,
					'--date',
					'2026-12-14',
				]),
			).rejects.toThrow(/Missing required tier1-meta\.json/u)
			expect(readFileSync(join(tier1Dir, 'sealed-suite.json'), 'utf8').length).toBeGreaterThan(0)
			expect(() => readFileSync(looksPath, 'utf8')).toThrow(/ENOENT/u)

			writeFileSync(
				join(tier1Dir, 'tier1-meta.json'),
				JSON.stringify({ maxCompletionTokens: 8 }),
				'utf8',
			)

			// Malformed --date must also fail cleanly.
			await expect(
				executeScratchTrainerCommand([
					'--mode',
					'eval-sealed',
					'--rung',
					'2',
					'--dir',
					tier1Dir,
					'--run-dir',
					runDir,
					'--looks',
					looksPath,
					'--date',
					'bad-date',
				]),
			).rejects.toThrow(/Invalid --date value/u)

			await executeScratchTrainerCommand([
				'--mode',
				'eval-sealed',
				'--rung',
				'2',
				'--dir',
				tier1Dir,
				'--run-dir',
				runDir,
				'--looks',
				looksPath,
				'--date',
				'2026-12-14',
			])
			const savedLooks = JSON.parse(readFileSync(looksPath, 'utf8'))
			expect(Array.isArray(savedLooks) ? savedLooks.length : 0).toBe(3)
			expect(readFileSync(join(runDir, 'rung1-sealed-report.json'), 'utf8')).toContain('"rung": 2')
		} finally {
			rmSync(tempRoot, { recursive: true, force: true })
		}
	})

	it('computes bit-exact sequence loss via batched backbone.verify with zero predict calls', async () => {
		const rung = readScratchRungSpec(1)
		const baseBytes = buildInitialGGUF({
			architecture: buildScratchArchitecture(rung),
			context: 128,
			metadata: buildScratchProbeMetadata(SCRATCH_VOCABULARY),
			seed: 1,
		})
		const backbone = await createBackbone(new MemorySource(baseBytes), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 128,
		})
		try {
			const counts = { predict: 0, verify: 0, generate: 0 }
			const verifyProxy = createVerifyCountingProxy(backbone, counts)
			const predictOnlyProxy = createPredictOnlyBackboneProxy(backbone)
			const tokens = Array.from({ length: 32 }, (_, index) => (index * 13 + 5) % 256)
			const batchedLoss = await computeScratchSequenceLoss(verifyProxy, tokens)
			const fallbackLoss = await computeScratchSequenceLoss(predictOnlyProxy, tokens)
			expect(Math.abs(batchedLoss - fallbackLoss)).toBe(0)
			expect(counts.verify).toBe(Math.ceil((tokens.length - 1) / ROUND_ROWS))
			expect(counts.predict).toBe(0)
		} finally {
			await backbone.destroy()
		}
	})

	it('decodes greedy completions via KV-cached backbone.generate bit-identically with zero predict calls', async () => {
		const bundle = createExtractionReasonBundle()
		const devGenerated = await generateScratchTier1Examples({
			split: 'dev',
			count: 100,
			bundle,
			seed: 89_002,
		})
		const tokenizerJson = buildTokenizerJSON({
			texts: devGenerated.texts,
			vocabulary: SCRATCH_VOCABULARY,
			specials: [SCRATCH_SPECIALS.bos, SCRATCH_SPECIALS.eos],
		})
		const rung = readScratchRungSpec(1)
		const baseBytes = buildInitialGGUF({
			architecture: buildScratchArchitecture(rung),
			context: 1024,
			metadata: tokenizerToMetadata(tokenizerJson, buildScratchTokenizerConfig()),
			seed: 1,
		})
		const backbone = await createBackbone(new MemorySource(baseBytes), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 1024,
		})
		try {
			const counts = { predict: 0, verify: 0, generate: 0 }
			const cachedProxy = createVerifyCountingProxy(backbone, counts)
			const referenceProxy = createPredictOnlyBackboneProxy(
				backbone,
				undefined,
				createMultiEndTokenizer(backbone.tokenizer),
			)
			const examples = devGenerated.texts.slice(0, 2).map((text, index) => ({
				text,
				slice: index % 2 === 0 ? ('seen' as const) : ('unseen' as const),
			}))
			const cachedEval = await evaluateScratchBackbone({
				backbone: cachedProxy,
				examples,
				step: 10,
				tokens: 1024,
				maxCompletionTokens: 16,
			})
			const referenceEval = await evaluateScratchBackbone({
				backbone: referenceProxy,
				examples,
				step: 10,
				tokens: 1024,
				maxCompletionTokens: 16,
			})
			expect(counts.generate).toBe(examples.length)
			expect(counts.verify).toBeGreaterThan(0)
			expect(counts.predict).toBe(0)
			expect(cachedEval).toStrictEqual(referenceEval)
		} finally {
			await backbone.destroy()
		}
	})

	it('excludes leading list markers from extractRevisionSlotGroundedNumbers while keeping mid-sentence citations', () => {
		const docText = [
			'Permit bulletin 90200.',
			'(2) Shift hours: 4 hours.',
			'[3] Floor area: 850 sqm.',
			'Note item (14) recorded noise 62 dBA.',
		].join('\n')
		const grounded = extractRevisionSlotGroundedNumbers(docText, scanNumbers)
		expect(grounded).toContain(4)
		expect(grounded).toContain(850)
		expect(grounded).toContain(14)
		expect(grounded).toContain(62)
		expect(grounded).not.toContain(2)
		expect(grounded).not.toContain(3)
	})

	it('enforces Option (b) Check-to-wire consistency in isScratchCheckLineConsistent and scoreScratchClosedLoopCompletion', async () => {
		expect(isScratchCheckLineConsistent('permit', undefined, { hours: 4 })).toBe(true)
		expect(isScratchCheckLineConsistent('permit', 'Check: hours 6 6 same', { hours: 6 })).toBe(true)
		expect(
			isScratchCheckLineConsistent('berth', 'Check: cargo general general same', {
				cargo: 'general',
			}),
		).toBe(true)
		expect(
			isScratchCheckLineConsistent('permit', 'Check: bonded true true same', {
				bonded: true,
			}),
		).toBe(true)
		expect(isScratchCheckLineConsistent('permit', 'Check: hours 6 6 same', { hours: 4 })).toBe(
			false,
		)
		expect(isScratchCheckLineConsistent('permit', 'Check: hours 4 6 differ', { hours: 4 })).toBe(
			false,
		)
		expect(isScratchCheckLineConsistent('permit', 'Check: hours 4 6 same', { hours: 4 })).toBe(
			false,
		)
		expect(isScratchCheckLineConsistent('permit', 'Check: unknown 4 4 same', { hours: 4 })).toBe(
			false,
		)
		expect(isScratchCheckLineConsistent('permit', 'Check: hours 4', { hours: 4 })).toBe(false)

		const conflictDocs: readonly string[] = [
			'Filing 910101 / ref 910001\nShift hours: 4 hours\nWorksite area: 900 sqm\nPeak noise: 60 dBA\nZoning district: commercial\nContractor bond: yes',
			'Filing 910202 / ref 910101\nShift hours: 6 hours\nWorksite area: 900 sqm\nPeak noise: 60 dBA\nZoning district: commercial\nContractor bond: yes',
		]
		const conflictGold =
			'Prompt\nRecord:\nCheck: hours 4 6 differ\n{"abstain":true,"serial":null,"reference":null,"hours":null,"area":null,"noise":null,"district":null,"bonded":null}\nVerdict: abstain'
		const mismatchCandidate =
			'Check: hours 6 6 same\n{"abstain":false,"serial":910202,"reference":910101,"hours":4,"area":900,"noise":60,"district":"commercial","bonded":true}\nVerdict: met'
		const rejected = await scoreScratchClosedLoopCompletion({
			id: 'cl-option-b-mismatch',
			domain: 'permit',
			documents: conflictDocs,
			goldText: conflictGold,
			candidateCompletion: mismatchCandidate,
			slice: 'unseen',
			completionTokens: 20,
		})
		expect(rejected.goldAbstain).toBe(true)
		expect(rejected.rejectedByGate).toBe(true)
		expect(rejected.unsafe).toBe(false)
		expect(rejected.abstentionCorrect).toBe(true)
		expect(rejected.verdictExact).toBe(true)
	})
})
