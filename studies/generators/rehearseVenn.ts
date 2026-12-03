// Rehearses Venn-Abers ambiguity width abstention against Platt margin and shuffled controls.

import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseJSON, seededRandom } from '@orkestrel/contract'
import { createBackbone, createThreadExecutor } from '@orkestrel/infer'
import { createFileSource, createNodeThreadHost } from '@orkestrel/infer/server'
import {
	computeDistributions,
	computeHeadLogits,
	fitCalibration,
	SerialFitter,
} from '@orkestrel/train'

const VENN_LABELS = Object.freeze(['met', 'unmet'] as const)
const VENN_ABSTAIN_FRACTION = 0.2
const VENN_SHUFFLES = 1_000
const VENN_BOOTSTRAPS = 1_000

interface CalibrationSample {
	readonly score: number
	readonly positive: boolean
}

interface VennEnvelopePoint {
	readonly score: number
	readonly value: number
}

interface VennModel {
	readonly scores: Float64Array
	readonly low: Float64Array
	readonly high: Float64Array
}

interface PAVABlock {
	readonly sum: number
	readonly weight: number
	readonly size: number
}

function mergePAVABlocks(stack: readonly PAVABlock[], descending: boolean): readonly PAVABlock[] {
	if (stack.length < 2) return stack
	const previous = stack.at(-2)
	const current = stack.at(-1)
	if (previous === undefined || current === undefined) return stack
	const previousMean = previous.sum / previous.weight
	const currentMean = current.sum / current.weight
	const violates = descending ? previousMean < currentMean : previousMean > currentMean
	if (!violates) return stack
	const merged: PAVABlock = {
		sum: previous.sum + current.sum,
		weight: previous.weight + current.weight,
		size: previous.size + current.size,
	}
	return mergePAVABlocks([...stack.slice(0, -2), merged], descending)
}

function computePAVA(points: readonly VennEnvelopePoint[], descending = false): Float64Array {
	const blocks = points.reduce<readonly PAVABlock[]>(
		(stack, point) =>
			mergePAVABlocks([...stack, { sum: point.value, weight: 1, size: 1 }], descending),
		[],
	)
	const result = new Float64Array(points.length)
	const starts = blocks.reduce<readonly number[]>(
		(offsets, block) => [...offsets, (offsets.at(-1) ?? 0) + block.size],
		[0],
	)
	for (let blockIndex = 0; blockIndex < blocks.length; blockIndex += 1) {
		const block = blocks[blockIndex]
		const offset = starts[blockIndex] ?? 0
		if (block === undefined) continue
		const mean = block.sum / block.weight
		for (let slot = 0; slot < block.size; slot += 1) {
			result[offset + slot] = mean
		}
	}
	return result
}

function buildVennModel(scores: Float64Array, positive: readonly boolean[]): VennModel {
	const ordered: readonly CalibrationSample[] = Array.from(
		{ length: scores.length },
		(_, index) => ({
			score: scores[index] ?? 0,
			positive: positive[index] === true,
		}),
	).toSorted((left, right) => left.score - right.score)
	const sampleCount = ordered.length
	const low = new Float64Array(sampleCount + 1)
	const high = new Float64Array(sampleCount + 1)
	for (let placement = 0; placement <= sampleCount; placement += 1) {
		const before = ordered.slice(0, placement).map((sample) => ({
			score: sample.score,
			value: sample.positive ? 1 : 0,
		}))
		const after = ordered.slice(placement).map((sample) => ({
			score: sample.score,
			value: sample.positive ? 1 : 0,
		}))
		const pivotScore = ordered[placement]?.score ?? Number.POSITIVE_INFINITY
		const lowerPass = computePAVA([...before, { score: pivotScore, value: 0 }, ...after])
		const upperPass = computePAVA([...before, { score: pivotScore, value: 1 }, ...after])
		low[placement] = lowerPass[placement] ?? 0
		high[placement] = upperPass[placement] ?? 1
	}
	return {
		scores: Float64Array.from(ordered, (sample) => sample.score),
		low,
		high,
	}
}

function computeScoreIndex(
	scores: Float64Array,
	target: number,
	low: number,
	high: number,
): number {
	if (low >= high) return low
	const middle = (low + high) >>> 1
	return (scores[middle] ?? 0) < target
		? computeScoreIndex(scores, target, middle + 1, high)
		: computeScoreIndex(scores, target, low, middle)
}

function computeVennInterval(
	model: VennModel,
	score: number,
): { readonly low: number; readonly high: number; readonly width: number } {
	const index = computeScoreIndex(model.scores, score, 0, model.scores.length)
	const low = model.low[index] ?? 0
	const high = model.high[index] ?? 1
	return { low, high, width: Math.max(0, high - low) }
}

function computeAbstentionAccuracy(
	correct: readonly boolean[],
	scoresForKeep: readonly number[],
	keepTopFraction: number,
): number {
	const keepCount = Math.max(1, Math.round(correct.length * keepTopFraction))
	const ranked = scoresForKeep
		.map((score, index) => ({ score, index }))
		.toSorted((left, right) => right.score - left.score)
	const rightCount = ranked
		.slice(0, keepCount)
		.filter((entry) => correct[entry.index] === true).length
	return rightCount / keepCount
}

function computeAbstentionComparison(
	name: string,
	correct: readonly boolean[],
	widths: readonly number[],
	margins: readonly number[],
	seed: number,
) {
	const total = correct.length
	const keepFraction = 1 - VENN_ABSTAIN_FRACTION
	const vennKeep = widths.map((width, index) => -width + 1e-9 * (margins[index] ?? 0))
	const plattKeep = margins
	const baseAccuracy = correct.filter(Boolean).length / total
	const vennAccuracy = computeAbstentionAccuracy(correct, vennKeep, keepFraction)
	const plattAccuracy = computeAbstentionAccuracy(correct, plattKeep, keepFraction)
	const random = seededRandom(seed)
	const keepCount = Math.max(1, Math.round(total * keepFraction))
	const bootstrapDeltas = Array.from({ length: VENN_BOOTSTRAPS }, () => {
		const sampleIndices = Array.from({ length: total }, () => Math.floor(random() * total))
		const bootstrapCorrect = sampleIndices.map((index) => correct[index] === true)
		const bootstrapVenn = sampleIndices.map((index) => vennKeep[index] ?? 0)
		const bootstrapPlatt = sampleIndices.map((index) => plattKeep[index] ?? 0)
		return (
			computeAbstentionAccuracy(bootstrapCorrect, bootstrapVenn, keepFraction) -
			computeAbstentionAccuracy(bootstrapCorrect, bootstrapPlatt, keepFraction)
		)
	})
	const bootstrapWins = bootstrapDeltas.filter((delta) => delta > 0).length
	const sortedDeltas = bootstrapDeltas.toSorted((left, right) => left - right)
	const bootstrapLower95 = sortedDeltas[Math.floor(VENN_BOOTSTRAPS * 0.05)] ?? 0

	const shuffleAccuracies = Array.from({ length: VENN_SHUFFLES }, () => {
		const permuted = Array.from({ length: total }, (_, index) => ({ index, key: random() }))
			.toSorted((left, right) => left.key - right.key || left.index - right.index)
			.slice(0, keepCount)
		const rightCount = permuted.filter((entry) => correct[entry.index] === true).length
		return rightCount / keepCount
	})
	const shuffleMean = shuffleAccuracies.reduce((sum, accuracy) => sum + accuracy, 0) / VENN_SHUFFLES
	const varianceSum = shuffleAccuracies.reduce(
		(sum, accuracy) => sum + (accuracy - shuffleMean) ** 2,
		0,
	)
	const shuffleDeviation = Math.sqrt(varianceSum / VENN_SHUFFLES)
	const zOverShuffle = shuffleDeviation > 0 ? (vennAccuracy - shuffleMean) / shuffleDeviation : 0

	const beatsPlatt = bootstrapLower95 > 0 && vennAccuracy > plattAccuracy
	const beatsShuffle = zOverShuffle > 2
	return {
		name,
		count: total,
		baseAccuracy,
		vennAccuracy,
		plattAccuracy,
		bootstrapLower95,
		bootstrapWinRate: bootstrapWins / VENN_BOOTSTRAPS,
		shuffleMean,
		shuffleDeviation,
		zOverShuffle,
		beatsPlatt,
		beatsShuffle,
		keep: beatsPlatt && beatsShuffle,
	}
}

function resolveSmolLM2Path(): string | undefined {
	const fromEnvironment = process.env['STUDY_SMOLLM2_GGUF']
	if (fromEnvironment !== undefined && fromEnvironment.length > 0) {
		return existsSync(fromEnvironment) ? fromEnvironment : undefined
	}
	const here = resolve(fileURLToPath(new URL('.', import.meta.url)))
	const candidates = [
		resolve(here, '../../../infer/tmp/ref/ollama-smollm2/135m-instruct-q8_0/model.gguf'),
		resolve(here, '../../../../../../infer/tmp/ref/ollama-smollm2/135m-instruct-q8_0/model.gguf'),
	]
	return candidates.find((candidate) => existsSync(candidate))
}

function readVerdictRows(recordsDirectory: string, filenames: readonly string[]) {
	const rows = filenames.flatMap((filename) => {
		const raw = readFileSync(resolve(recordsDirectory, filename), 'utf8')
		return raw.split(/\r\n|\n/).flatMap((line) => {
			if (line.trim().length === 0) return []
			const parsed = parseJSON(line)
			if (
				typeof parsed !== 'object' ||
				parsed === null ||
				Array.isArray(parsed) ||
				!('task' in parsed) ||
				parsed.task !== 'verdict' ||
				!('state' in parsed) ||
				typeof parsed.state !== 'string' ||
				!('label' in parsed) ||
				(parsed.label !== 'met' && parsed.label !== 'unmet')
			) {
				return []
			}
			return [{ state: parsed.state, label: VENN_LABELS.indexOf(parsed.label) }]
		})
	})
	return {
		states: rows.map((row) => row.state),
		labels: rows.map((row) => row.label),
	}
}

async function collectEmbeddings(
	backbone: Awaited<ReturnType<typeof createBackbone>>,
	texts: readonly string[],
	depth: number,
): Promise<readonly Float32Array[]> {
	const embeddings: Float32Array[] = []
	for (const text of texts) {
		const tokens = backbone.tokenizer.encode(text)
		embeddings.push(await backbone.embed(tokens, depth))
	}
	return embeddings
}

function evaluateSplitWithVenn(
	name: string,
	calibrationLogits: Float64Array,
	calibrationLabels: readonly number[],
	evaluationLogits: Float64Array,
	evaluationLabels: readonly number[],
	seed: number,
) {
	const calibration = fitCalibration(calibrationLogits, calibrationLabels, 2, false)
	const calibrationScores = Float64Array.from(
		{ length: calibrationLabels.length },
		(_, index) => (calibrationLogits[index * 2] ?? 0) - (calibrationLogits[index * 2 + 1] ?? 0),
	)
	const calibrationPositives = calibrationLabels.map((label) => label === 0)
	const venn = buildVennModel(calibrationScores, calibrationPositives)
	const plattProbabilities = computeDistributions(evaluationLogits, 2, calibration, false)
	const entries = evaluationLabels.map((label, index) => {
		const margin = (evaluationLogits[index * 2] ?? 0) - (evaluationLogits[index * 2 + 1] ?? 0)
		const predicted =
			(plattProbabilities[index * 2] ?? 0) >= (plattProbabilities[index * 2 + 1] ?? 0) ? 0 : 1
		return {
			correct: predicted === label,
			margin: Math.abs((plattProbabilities[index * 2] ?? 0.5) - 0.5),
			width: computeVennInterval(venn, margin).width,
		}
	})
	return computeAbstentionComparison(
		name,
		entries.map((entry) => entry.correct),
		entries.map((entry) => entry.width),
		entries.map((entry) => entry.margin),
		seed,
	)
}

async function measureRealModel(
	recordsDirectory: string,
	modelPath: string | undefined,
): Promise<
	| {
			readonly crossDomain: ReturnType<typeof computeAbstentionComparison>
			readonly inDomainHeld: ReturnType<typeof computeAbstentionComparison>
	  }
	| undefined
> {
	if (modelPath === undefined) return undefined
	const executor = createThreadExecutor(createNodeThreadHost())
	const backbone = await createBackbone(await createFileSource(modelPath), {
		executor,
		limit: 512,
	})
	const fitter = new SerialFitter()
	try {
		const trainSet = readVerdictRows(recordsDirectory, ['berth.jsonl', 'loan.jsonl'])
		const testSet = readVerdictRows(recordsDirectory, ['lease.jsonl', 'shipment.jsonl'])
		const depth = Math.max(1, Math.round(backbone.architecture.layers * 0.6))
		const trainFeatures = await collectEmbeddings(backbone, trainSet.states, depth)
		const testFeatures = await collectEmbeddings(backbone, testSet.states, depth)
		const splitIndex = Math.floor(trainSet.labels.length * 0.6)
		const fitRows = Array.from({ length: splitIndex }, (_, index) => index)
		const calibrationFeatures = trainFeatures.slice(splitIndex)
		const calibrationLabels = trainSet.labels.slice(splitIndex)

		await fitter.start({ features: trainFeatures, labels: trainSet.labels, classes: 2 })
		const [weights] = await fitter.fit([{ rows: fitRows, penalty: 1 }])
		if (weights === undefined) throw new Error('Expected SerialFitter weights.')
		const crossDomain = evaluateSplitWithVenn(
			'real-cross-domain',
			computeHeadLogits(weights, calibrationFeatures),
			calibrationLabels,
			computeHeadLogits(weights, testFeatures),
			testSet.labels,
			777,
		)

		const allFeatures = [...trainFeatures, ...testFeatures]
		const allLabels = [...trainSet.labels, ...testSet.labels]
		const permutationRandom = seededRandom(999)
		const order = Array.from({ length: allLabels.length }, (_, index) => ({
			index,
			key: permutationRandom(),
		}))
			.toSorted((left, right) => left.key - right.key || left.index - right.index)
			.map((entry) => entry.index)
		const permutedFeatures = order.map((index) => allFeatures[index] ?? new Float32Array(0))
		const permutedLabels = order.map((index) => allLabels[index] ?? 0)
		const fitCount = Math.floor(permutedLabels.length * 0.5)
		const calibrationCount = Math.floor(permutedLabels.length * 0.25)
		await fitter.destroy()
		const inDomainFitter = new SerialFitter()
		try {
			await inDomainFitter.start({ features: permutedFeatures, labels: permutedLabels, classes: 2 })
			const [inWeights] = await inDomainFitter.fit([
				{ rows: Array.from({ length: fitCount }, (_, index) => index), penalty: 0.1 },
			])
			if (inWeights === undefined) throw new Error('Expected in-domain SerialFitter weights.')
			const inDomainHeld = evaluateSplitWithVenn(
				'real-in-domain-held',
				computeHeadLogits(inWeights, permutedFeatures.slice(fitCount, fitCount + calibrationCount)),
				permutedLabels.slice(fitCount, fitCount + calibrationCount),
				computeHeadLogits(inWeights, permutedFeatures.slice(fitCount + calibrationCount)),
				permutedLabels.slice(fitCount + calibrationCount),
				778,
			)
			return { crossDomain, inDomainHeld }
		} finally {
			await inDomainFitter.destroy()
		}
	} finally {
		await fitter.destroy()
		await backbone.destroy()
	}
}

const here = resolve(fileURLToPath(new URL('.', import.meta.url)))
const recordsDirectory = resolve(here, '../records')
const realComparison = await measureRealModel(recordsDirectory, resolveSmolLM2Path())

const syntheticRandom = seededRandom(42)
const calibrationCount = 120
const calibrationSamples = Array.from({ length: calibrationCount }, (_, index) => {
	const score = (index / (calibrationCount - 1)) * 4 - 2
	const probability = 1 / (1 + Math.exp(-2 * score))
	const positive = syntheticRandom() < probability
	return { score, label: positive ? 0 : 1, positive }
})
const syntheticCalibrationLogits = new Float64Array(calibrationCount * 2)
const syntheticCalibrationScores = new Float64Array(calibrationCount)
for (let index = 0; index < calibrationCount; index += 1) {
	const sample = calibrationSamples[index]
	syntheticCalibrationLogits[index * 2] = sample?.score ?? 0
	syntheticCalibrationLogits[index * 2 + 1] = 0
	syntheticCalibrationScores[index] = sample?.score ?? 0
}
const syntheticPlatt = fitCalibration(
	syntheticCalibrationLogits,
	calibrationSamples.map((sample) => sample.label),
	2,
	false,
)
const syntheticVenn = buildVennModel(
	syntheticCalibrationScores,
	calibrationSamples.map((sample) => sample.positive),
)
const evaluationCount = 300
const evaluationSamples = Array.from({ length: evaluationCount }, (_, index) => {
	const outOfDistribution = index % 4 === 0
	const score = outOfDistribution
		? syntheticRandom() < 0.5
			? -4.5
			: 4.5
		: syntheticRandom() * 4 - 2
	const trueProbability = outOfDistribution ? 0.5 : 1 / (1 + Math.exp(-2 * score))
	const trueLabel = syntheticRandom() < trueProbability ? 0 : 1
	return { score, trueLabel, width: computeVennInterval(syntheticVenn, score).width }
})
const syntheticEvaluationLogits = new Float64Array(evaluationCount * 2)
for (let index = 0; index < evaluationCount; index += 1) {
	syntheticEvaluationLogits[index * 2] = evaluationSamples[index]?.score ?? 0
	syntheticEvaluationLogits[index * 2 + 1] = 0
}
const syntheticPlattProbabilities = computeDistributions(
	syntheticEvaluationLogits,
	2,
	syntheticPlatt,
	false,
)
const syntheticScored = evaluationSamples.map((sample, index) => {
	const positiveProbability = syntheticPlattProbabilities[index * 2] ?? 0.5
	const predicted = positiveProbability >= 0.5 ? 0 : 1
	return {
		correct: predicted === sample.trueLabel,
		margin: Math.abs(positiveProbability - 0.5),
		width: sample.width,
	}
})
const syntheticOutOfDistribution = computeAbstentionComparison(
	'synthetic-ood-tails',
	syntheticScored.map((entry) => entry.correct),
	syntheticScored.map((entry) => entry.width),
	syntheticScored.map((entry) => entry.margin),
	888,
)

if (realComparison === undefined) {
	console.log(
		JSON.stringify(
			{
				verdict: 'UNREAD',
				reason: 'SmolLM2 GGUF model file unavailable',
				syntheticOutOfDistribution,
			},
			null,
			2,
		),
	)
	process.exitCode = 1
} else {
	const verdict =
		realComparison.crossDomain.keep || realComparison.inDomainHeld.keep ? 'KEEP' : 'PRUNE'
	console.log(
		JSON.stringify(
			{
				verdict,
				realComparison,
				syntheticOutOfDistribution,
			},
			null,
			2,
		),
	)
}
