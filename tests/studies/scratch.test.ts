import {
	createBackbone,
	createSerialExecutor,
	createTokenizer,
	joinBytes,
	MemorySource,
	readGGUF,
	tokenizerToMetadata,
} from '@orkestrel/infer'
import { collect, requireValue } from '@orkestrel/test'
import {
	buildInitialGGUF,
	buildTokenizerJSON,
	Finetuner,
	mergeGGUF,
	readSectionGGUF,
} from '@orkestrel/train'
import { describe, expect, it } from 'vitest'
import {
	buildScratchArchitecture,
	buildScratchProbeMetadata,
	buildScratchRandomTokens,
	buildScratchTokenizerConfig,
	computeScratchMedian,
	computeScratchParameterCount,
	computeScratchProjectedHours,
	computeScratchSequenceLoss,
	computeScratchTokenFlops,
	SCRATCH_INITIAL_TOLERANCE,
	SCRATCH_LLAMA_TARGETS,
	SCRATCH_OVERHEAD,
	SCRATCH_PARITY_LIMITS,
	SCRATCH_RUNGS,
	SCRATCH_SPECIALS,
	SCRATCH_VOCABULARY,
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
	it('builds a 4096-token smollm tokenizer with exact specials and round-trip fidelity', () => {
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

	it('initializes rung 1 tied llama base near ln(4096) and matches folded section within parity limits', async () => {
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
