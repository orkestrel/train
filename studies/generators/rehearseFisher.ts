// Rehearses running-mean stepAdamW empirical-Fisher accumulation across opposite, aligned, and uniform-noise controls.

import { seededRandom } from '@orkestrel/contract'
import { stepAdamW } from '@orkestrel/infer'

const FISHER_BLOCKS = 8
const FISHER_ELEMENTS = 64
const FISHER_EXAMPLES = 12

interface BlockReading {
	readonly layer: number
	readonly norm: number
	readonly fisher: number
	readonly coherence: number
}

function computeFisherBlocks(
	examples: ReadonlyArray<readonly Float32Array[]>,
): readonly BlockReading[] {
	const weights = Array.from({ length: FISHER_BLOCKS }, () => new Float32Array(FISHER_ELEMENTS))
	const firstMoments = Array.from(
		{ length: FISHER_BLOCKS },
		() => new Float32Array(FISHER_ELEMENTS),
	)
	const secondMoments = Array.from(
		{ length: FISHER_BLOCKS },
		() => new Float32Array(FISHER_ELEMENTS),
	)
	for (const [exampleIndex, row] of examples.entries()) {
		const step = exampleIndex + 1
		const beta = 1 - 1 / step
		for (let block = 0; block < FISHER_BLOCKS; block += 1) {
			const gradient = row[block]
			const weight = weights[block]
			const first = firstMoments[block]
			const second = secondMoments[block]
			if (
				gradient === undefined ||
				weight === undefined ||
				first === undefined ||
				second === undefined
			) {
				continue
			}
			stepAdamW(
				weight,
				gradient,
				first,
				second,
				{
					step,
					rate: 0,
					decay: 0,
					first: beta,
					second: beta,
					epsilon: 1e-8,
					clip: 0,
				},
				1,
				1,
				step,
			)
		}
	}
	return firstMoments.map((first, layer) => {
		const second = secondMoments[layer]
		let squaredMeanSum = 0
		let momentSum = 0
		for (let index = 0; index < FISHER_ELEMENTS; index += 1) {
			const meanValue = first[index] ?? 0
			squaredMeanSum += meanValue * meanValue
			momentSum += second?.[index] ?? 0
		}
		const norm = Math.sqrt(squaredMeanSum)
		const coherence = momentSum > 0 ? Math.min(1, squaredMeanSum / momentSum) : 0
		return { layer, norm, fisher: momentSum, coherence }
	})
}

function buildSyntheticExamples(
	mode: 'opposite' | 'aligned' | 'noise',
	seed: number,
): ReadonlyArray<readonly Float32Array[]> {
	const random = seededRandom(seed)
	return Array.from({ length: FISHER_EXAMPLES }, (_example, exampleIndex) =>
		Array.from({ length: FISHER_BLOCKS }, (_slot, block) => {
			const gradient = new Float32Array(FISHER_ELEMENTS)
			if (block === 3 && mode === 'opposite') {
				const sign = exampleIndex % 2 === 0 ? 1 : -1
				for (let element = 0; element < FISHER_ELEMENTS; element += 1) {
					gradient[element] = sign * (0.5 + 0.05 * ((element % 5) - 2))
				}
			} else if (block === 3 && mode === 'aligned') {
				for (let element = 0; element < FISHER_ELEMENTS; element += 1) {
					gradient[element] = 0.5 + 0.05 * ((element % 5) - 2)
				}
			} else {
				const amplitude = mode === 'noise' ? 0.08 : 0.04
				for (let element = 0; element < FISHER_ELEMENTS; element += 1) {
					gradient[element] = amplitude * (random() * 2 - 1) + (mode === 'noise' ? 0 : 0.02)
				}
			}
			return gradient
		}),
	)
}

function computeCaseSummary(mode: 'opposite' | 'aligned' | 'noise', seed: number) {
	const readings = computeFisherBlocks(buildSyntheticExamples(mode, seed))
	const byFisher = readings.toSorted((left, right) => right.fisher - left.fisher)
	const byNorm = readings.toSorted((left, right) => right.norm - left.norm)
	const defectFisherRank = byFisher.findIndex((entry) => entry.layer === 3) + 1
	const defectNormRank = byNorm.findIndex((entry) => entry.layer === 3) + 1
	const defect = readings[3]
	const nextBest = byFisher[1]
	const medianFisher = byFisher[Math.floor(FISHER_BLOCKS / 2)]?.fisher ?? 1
	return {
		mode,
		defectFisherRank,
		defectNormRank,
		defectCoherence: defect?.coherence ?? 0,
		defectFisherRatioOverSecond:
			defect !== undefined && nextBest !== undefined && nextBest.fisher > 0
				? defect.fisher / nextBest.fisher
				: 0,
		topOverMedianFisher:
			(byFisher[0]?.fisher ?? 0) > 0 && medianFisher > 0
				? (byFisher[0]?.fisher ?? 0) / medianFisher
				: 0,
	}
}

const opposite = computeCaseSummary('opposite', 31)
const aligned = computeCaseSummary('aligned', 32)
const noise = computeCaseSummary('noise', 33)

const passed =
	opposite.defectFisherRank === 1 &&
	opposite.defectNormRank === FISHER_BLOCKS &&
	opposite.defectCoherence <= 0.1 &&
	opposite.defectFisherRatioOverSecond >= 5 &&
	aligned.defectFisherRank === 1 &&
	aligned.defectNormRank === 1 &&
	aligned.defectCoherence >= 0.9 &&
	noise.topOverMedianFisher < 2

console.log(JSON.stringify({ verdict: passed ? 'GO' : 'NO-GO', opposite, aligned, noise }, null, 2))
if (!passed) process.exitCode = 1
