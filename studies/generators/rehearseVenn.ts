// Gate-first D108 probe for Step 7a item 20 (Venn-Abers ambiguity width vs Platt margin & shuffle).
// Trains real logistic heads on SmolLM2-135M features over studies/records/ (`berth`+`loan` -> `lease`+`shipment`),
// fits binary Platt calibration and two-pass PAVA Venn-Abers [p0, p1], and tests whether abstaining on the
// widest 20% Venn-Abers intervals beats bottom-20% smallest Platt margins and 1,000 shuffled controls.
// Run from train's root (or s7a worktree):
//   node --experimental-strip-types studies/generators/rehearseVenn.ts

import { parseJSON, seededRandom } from '@orkestrel/contract'
import { createBackbone, createThreadExecutor } from '@orkestrel/infer'
import { createFileSource, createNodeThreadHost } from '@orkestrel/infer/server'
import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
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

function solvePAVA(points: readonly VennEnvelopePoint[], descending = false): Float64Array {
	const count = points.length
	const weights: number[] = []
	const sums: number[] = []
	const sizes: number[] = []
	for (let i = 0; i < count; i += 1) {
		const point = points[i]
		if (point === undefined) continue
		sums.push(point.value)
		weights.push(1)
		sizes.push(1)
		while (sums.length >= 2) {
			const n = sums.length
			const meanPrev = (sums[n - 2] ?? 0) / (weights[n - 2] ?? 1)
			const meanCurr = (sums[n - 1] ?? 0) / (weights[n - 1] ?? 1)
			const violates = descending ? meanPrev < meanCurr : meanPrev > meanCurr
			if (!violates) break
			const s2 = sums.pop() ?? 0
			const w2 = weights.pop() ?? 0
			const sz2 = sizes.pop() ?? 0
			sums[sums.length - 1] = (sums[sums.length - 1] ?? 0) + s2
			weights[weights.length - 1] = (weights[weights.length - 1] ?? 0) + w2
			sizes[sizes.length - 1] = (sizes[sizes.length - 1] ?? 0) + sz2
		}
	}
	const out = new Float64Array(count)
	let offset = 0
	for (let block = 0; block < sums.length; block += 1) {
		const size = sizes[block] ?? 0
		const mean = (sums[block] ?? 0) / (weights[block] ?? 1)
		for (let k = 0; k < size; k += 1) {
			out[offset + k] = mean
		}
		offset += size
	}
	return out
}

function fitVennAbers(scores: Float64Array, positive: readonly boolean[]): VennModel {
	const ordered: CalibrationSample[] = Array.from({ length: scores.length }, (_, i) => ({
		score: scores[i] ?? 0,
		positive: positive[i] === true,
	})).toSorted((a, b) => a.score - b.score)
	const n = ordered.length
	const low = new Float64Array(n + 1)
	const high = new Float64Array(n + 1)
	// Exact two-pass Venn-Abers: for each candidate placement k in 0..n (score inserted before ordered[k])
	for (let k = 0; k <= n; k += 1) {
		const withZero: VennEnvelopePoint[] = []
		const withOne: VennEnvelopePoint[] = []
		for (let i = 0; i < n; i += 1) {
			const sample = ordered[i]
			if (sample === undefined) continue
			if (i === k) {
				withZero.push({ score: sample.score, value: 0 })
				withOne.push({ score: sample.score, value: 1 })
			}
			const y = sample.positive ? 1 : 0
			withZero.push({ score: sample.score, value: y })
			withOne.push({ score: sample.score, value: y })
		}
		if (k === n) {
			withZero.push({ score: Number.POSITIVE_INFINITY, value: 0 })
			withOne.push({ score: Number.POSITIVE_INFINITY, value: 1 })
		}
		const pava0 = solvePAVA(withZero)
		const pava1 = solvePAVA(withOne)
		low[k] = pava0[k] ?? 0
		high[k] = pava1[k] ?? 1
	}
	return {
		scores: Float64Array.from(ordered, (sample) => sample.score),
		low,
		high,
	}
}

function findScoreIndex(scores: Float64Array, target: number, lo: number, hi: number): number {
	if (lo >= hi) return lo
	const mid = (lo + hi) >>> 1
	return (scores[mid] ?? 0) < target
		? findScoreIndex(scores, target, mid + 1, hi)
		: findScoreIndex(scores, target, lo, mid)
}

function queryVennInterval(
	model: VennModel,
	score: number,
): { readonly low: number; readonly high: number; readonly width: number } {
	const index = findScoreIndex(model.scores, score, 0, model.scores.length)
	const low = model.low[index] ?? 0
	const high = model.high[index] ?? 1
	return { low, high, width: Math.max(0, high - low) }
}

function evaluateAbstention(
	correct: readonly boolean[],
	scoresForKeep: readonly number[],
	keepTopFraction: number,
): number {
	const count = correct.length
	const keepCount = Math.max(1, Math.round(count * keepTopFraction))
	const ranked = scoresForKeep
		.map((score, index) => ({ score, index }))
		.toSorted((a, b) => b.score - a.score)
	let right = 0
	for (let i = 0; i < keepCount; i += 1) {
		const item = ranked[i]
		if (item !== undefined && correct[item.index] === true) right += 1
	}
	return right / keepCount
}

function compareAbstention(
	name: string,
	correct: readonly boolean[],
	widths: readonly number[],
	margins: readonly number[],
	seed: number,
) {
	const n = correct.length
	const keepFraction = 1 - VENN_ABSTAIN_FRACTION
	// Venn-Abers keeps narrowest intervals -> keep score = -width (ties broken symmetrically with margin)
	const vennKeep = widths.map((w, i) => -w + 1e-9 * (margins[i] ?? 0))
	const plattKeep = margins
	const baseAccuracy = correct.filter(Boolean).length / n
	const vennAccuracy = evaluateAbstention(correct, vennKeep, keepFraction)
	const plattAccuracy = evaluateAbstention(correct, plattKeep, keepFraction)
	const rng = seededRandom(seed)
	const keepCount = Math.max(1, Math.round(n * keepFraction))
	let bootWins = 0
	const bootDeltas: number[] = []
	for (let b = 0; b < VENN_BOOTSTRAPS; b += 1) {
		const bCorrect: boolean[] = []
		const bVenn: number[] = []
		const bPlatt: number[] = []
		for (let i = 0; i < n; i += 1) {
			const idx = Math.floor(rng() * n)
			bCorrect.push(correct[idx] === true)
			bVenn.push(vennKeep[idx] ?? 0)
			bPlatt.push(plattKeep[idx] ?? 0)
		}
		const dv = evaluateAbstention(bCorrect, bVenn, keepFraction)
		const dp = evaluateAbstention(bCorrect, bPlatt, keepFraction)
		const delta = dv - dp
		bootDeltas.push(delta)
		if (delta > 0) bootWins += 1
	}
	bootDeltas.sort((a, b) => a - b)
	const bootstrapLower95 = bootDeltas[Math.floor(VENN_BOOTSTRAPS * 0.05)] ?? 0

	// 1,000 shuffled width controls
	const indices = Array.from({ length: n }, (_, i) => i)
	const shuffleAccs: number[] = []
	let shuffleSum = 0
	for (let s = 0; s < VENN_SHUFFLES; s += 1) {
		for (let i = n - 1; i > 0; i -= 1) {
			const j = Math.floor(rng() * (i + 1))
			const tmp = indices[i] ?? 0
			indices[i] = indices[j] ?? 0
			indices[j] = tmp
		}
		let right = 0
		for (let k = 0; k < keepCount; k += 1) {
			if (correct[indices[k] ?? 0] === true) right += 1
		}
		const acc = right / keepCount
		shuffleAccs.push(acc)
		shuffleSum += acc
	}
	const shuffleMean = shuffleSum / VENN_SHUFFLES
	const varSum = shuffleAccs.reduce((accSum, acc) => accSum + (acc - shuffleMean) ** 2, 0)
	const shuffleStd = Math.sqrt(varSum / VENN_SHUFFLES)
	const zOverShuffle = shuffleStd > 0 ? (vennAccuracy - shuffleMean) / shuffleStd : 0

	const beatsPlatt = bootstrapLower95 > 0 && vennAccuracy > plattAccuracy
	const beatsShuffle = zOverShuffle > 2
	return {
		name,
		count: n,
		baseAccuracy,
		vennAccuracy,
		plattAccuracy,
		bootstrapLower95,
		bootWinRate: bootWins / VENN_BOOTSTRAPS,
		shuffleMean,
		shuffleStd,
		zOverShuffle,
		beatsPlatt,
		beatsShuffle,
		keep: beatsPlatt && beatsShuffle,
	}
}

function resolveSmolLM2Path(): string | undefined {
	const fromEnv = process.env['STUDY_SMOLLM2_GGUF']
	if (fromEnv !== undefined && fromEnv.length > 0 && existsSync(fromEnv)) return fromEnv
	const here = resolve(fileURLToPath(new URL('.', import.meta.url)))
	const candidates = [
		resolve(here, '../../../infer/tmp/ref/ollama-smollm2/135m-instruct-q8_0/model.gguf'),
		resolve(here, '../../../../../../infer/tmp/ref/ollama-smollm2/135m-instruct-q8_0/model.gguf'),
	]
	for (const candidate of candidates) {
		if (existsSync(candidate)) return candidate
	}
	return undefined
}

function readVerdictRows(recordsDir: string, filenames: readonly string[]) {
	const states: string[] = []
	const labels: number[] = []
	for (const filename of filenames) {
		const raw = readFileSync(resolve(recordsDir, filename), 'utf8')
		for (const line of raw.split('\n')) {
			if (line.trim().length === 0) continue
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
				continue
			}
			states.push(parsed.state)
			labels.push(VENN_LABELS.indexOf(parsed.label))
		}
	}
	return { states, labels }
}

async function encodeTexts(
	backbone: Awaited<ReturnType<typeof createBackbone>>,
	texts: readonly string[],
	depth: number,
): Promise<readonly Float32Array[]> {
	const out: Float32Array[] = []
	for (const text of texts) {
		const tokens = backbone.tokenizer.encode(text)
		out.push(await backbone.embed(tokens, depth))
	}
	return out
}

async function evaluateRealModel(
	recordsDir: string,
	modelPath: string | undefined,
): Promise<
	| {
			readonly crossDomain: ReturnType<typeof compareAbstention>
			readonly inDomainHeld: ReturnType<typeof compareAbstention>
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
		const trainData = readVerdictRows(recordsDir, ['berth.jsonl', 'loan.jsonl'])
		const testData = readVerdictRows(recordsDir, ['lease.jsonl', 'shipment.jsonl'])
		const depth = Math.max(1, Math.round(backbone.architecture.layers * 0.6))
		const trainFeatures = await encodeTexts(backbone, trainData.states, depth)
		const testFeatures = await encodeTexts(backbone, testData.states, depth)
		const splitIdx = Math.floor(trainData.labels.length * 0.6)
		const fitRows = Array.from({ length: splitIdx }, (_, index) => index)
		const calFeatures = trainFeatures.slice(splitIdx)
		const calLabels = trainData.labels.slice(splitIdx)

		await fitter.start({ features: trainFeatures, labels: trainData.labels, classes: 2 })
		const [weights] = await fitter.fit([{ rows: fitRows, penalty: 1 }])
		if (weights === undefined) throw new Error('Expected SerialFitter weights.')
		const calLogits = computeHeadLogits(weights, calFeatures)
		const calibration = fitCalibration(calLogits, calLabels, 2, false)
		const calScores = new Float64Array(calLabels.length)
		const calPositives: boolean[] = []
		for (let i = 0; i < calLabels.length; i += 1) {
			calScores[i] = (calLogits[i * 2] ?? 0) - (calLogits[i * 2 + 1] ?? 0)
			calPositives.push(calLabels[i] === 0)
		}
		const venn = fitVennAbers(calScores, calPositives)

		const testLogits = computeHeadLogits(weights, testFeatures)
		const plattProbs = computeDistributions(testLogits, 2, calibration, false)
		const correct: boolean[] = []
		const widths: number[] = []
		const margins: number[] = []
		for (let i = 0; i < testData.labels.length; i += 1) {
			const margin = (testLogits[i * 2] ?? 0) - (testLogits[i * 2 + 1] ?? 0)
			const pred = (plattProbs[i * 2] ?? 0) >= (plattProbs[i * 2 + 1] ?? 0) ? 0 : 1
			correct.push(pred === testData.labels[i])
			margins.push(Math.abs((plattProbs[i * 2] ?? 0.5) - 0.5))
			widths.push(queryVennInterval(venn, margin).width)
		}
		const crossDomain = compareAbstention('real-cross-domain', correct, widths, margins, 777)

		// Also measure pooled in-domain held split across all 160 verdict rows (fit 80 / cal 40 / eval 40)
		const allFeatures = [...trainFeatures, ...testFeatures]
		const allLabels = [...trainData.labels, ...testData.labels]
		const rngPerm = seededRandom(999)
		const order = Array.from({ length: allLabels.length }, (_, i) => i)
		for (let i = order.length - 1; i > 0; i -= 1) {
			const j = Math.floor(rngPerm() * (i + 1))
			const tmp = order[i] ?? 0
			order[i] = order[j] ?? 0
			order[j] = tmp
		}
		const permFeatures = order.map((idx) => allFeatures[idx] ?? new Float32Array(0))
		const permLabels = order.map((idx) => allLabels[idx] ?? 0)
		const nFit = Math.floor(permLabels.length * 0.5)
		const nCal = Math.floor(permLabels.length * 0.25)
		await fitter.destroy()
		const inFitter = new SerialFitter()
		try {
			await inFitter.start({ features: permFeatures, labels: permLabels, classes: 2 })
			const [inWeights] = await inFitter.fit([
				{ rows: Array.from({ length: nFit }, (_, i) => i), penalty: 0.1 },
			])
			if (inWeights === undefined) throw new Error('Expected in-domain SerialFitter weights.')
			const inCalLogits = computeHeadLogits(inWeights, permFeatures.slice(nFit, nFit + nCal))
			const inCalLabels = permLabels.slice(nFit, nFit + nCal)
			const inCal = fitCalibration(inCalLogits, inCalLabels, 2, false)
			const inCalScores = new Float64Array(inCalLabels.length)
			const inCalPos: boolean[] = []
			for (let i = 0; i < inCalLabels.length; i += 1) {
				inCalScores[i] = (inCalLogits[i * 2] ?? 0) - (inCalLogits[i * 2 + 1] ?? 0)
				inCalPos.push(inCalLabels[i] === 0)
			}
			const inVenn = fitVennAbers(inCalScores, inCalPos)
			const evalFeatures = permFeatures.slice(nFit + nCal)
			const evalLabels = permLabels.slice(nFit + nCal)
			const inEvalLogits = computeHeadLogits(inWeights, evalFeatures)
			const inPlatt = computeDistributions(inEvalLogits, 2, inCal, false)
			const inCorrect: boolean[] = []
			const inWidths: number[] = []
			const inMargins: number[] = []
			for (let i = 0; i < evalLabels.length; i += 1) {
				const margin = (inEvalLogits[i * 2] ?? 0) - (inEvalLogits[i * 2 + 1] ?? 0)
				const pred = (inPlatt[i * 2] ?? 0) >= (inPlatt[i * 2 + 1] ?? 0) ? 0 : 1
				inCorrect.push(pred === evalLabels[i])
				inMargins.push(Math.abs((inPlatt[i * 2] ?? 0.5) - 0.5))
				inWidths.push(queryVennInterval(inVenn, margin).width)
			}
			const inDomainHeld = compareAbstention(
				'real-in-domain-held',
				inCorrect,
				inWidths,
				inMargins,
				778,
			)
			return { crossDomain, inDomainHeld }
		} finally {
			await inFitter.destroy()
		}
	} finally {
		await fitter.destroy()
		await backbone.destroy()
	}
}

const here = resolve(fileURLToPath(new URL('.', import.meta.url)))
const recordsDir = resolve(here, '../records')
const realComparison = await evaluateRealModel(recordsDir, resolveSmolLM2Path())

// Sparse-tail / distribution-shift synthetic control: Platt is overconfident in sparse extreme regions
// where Venn-Abers naturally assigns wide [p0, p1] epistemic intervals.
const rngSyn = seededRandom(42)
const calCount = 120
const calLogitsSyn = new Float64Array(calCount * 2)
const calScoresSyn = new Float64Array(calCount)
const calLabelsSyn: number[] = []
const calPosSyn: boolean[] = []
for (let i = 0; i < calCount; i += 1) {
	const score = (i / (calCount - 1)) * 4 - 2
	const prob = 1 / (1 + Math.exp(-2 * score))
	const pos = rngSyn() < prob
	calLogitsSyn[i * 2] = score
	calLogitsSyn[i * 2 + 1] = 0
	calScoresSyn[i] = score
	calLabelsSyn.push(pos ? 0 : 1)
	calPosSyn.push(pos)
}
const plattSyn = fitCalibration(calLogitsSyn, calLabelsSyn, 2, false)
const vennSyn = fitVennAbers(calScoresSyn, calPosSyn)
const evalCount = 300
const evalLogitsSyn = new Float64Array(evalCount * 2)
const evalTrueSyn: number[] = []
const widthsSyn: number[] = []
for (let i = 0; i < evalCount; i += 1) {
	// Mix dense ID (|s| <= 2) with noisy OOD high-magnitude tails (|s| > 3.5)
	const ood = i % 4 === 0
	const score = ood ? (rngSyn() < 0.5 ? -4.5 : 4.5) : rngSyn() * 4 - 2
	const trueProb = ood ? 0.5 : 1 / (1 + Math.exp(-2 * score))
	const trueLabel = rngSyn() < trueProb ? 0 : 1
	evalLogitsSyn[i * 2] = score
	evalLogitsSyn[i * 2 + 1] = 0
	evalTrueSyn.push(trueLabel)
	widthsSyn.push(queryVennInterval(vennSyn, score).width)
}
const plattEvalSyn = computeDistributions(evalLogitsSyn, 2, plattSyn, false)
const correctSyn: boolean[] = []
const marginsSyn: number[] = []
for (let i = 0; i < evalCount; i += 1) {
	const p0 = plattEvalSyn[i * 2] ?? 0.5
	const pred = p0 >= 0.5 ? 0 : 1
	correctSyn.push(pred === evalTrueSyn[i])
	marginsSyn.push(Math.abs(p0 - 0.5))
}
const syntheticOOD = compareAbstention(
	'synthetic-ood-tails',
	correctSyn,
	widthsSyn,
	marginsSyn,
	888,
)

const verdict =
	realComparison?.crossDomain.keep === true || realComparison?.inDomainHeld.keep === true
		? 'KEEP'
		: 'PRUNE'
console.log(
	JSON.stringify(
		{
			verdict,
			realComparison: realComparison ?? 'model missing',
			syntheticOOD,
		},
		null,
		2,
	),
)
