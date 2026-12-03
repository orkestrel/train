// Gate-first D108 probe for Step 7a item 19 (Uncancelled Empirical-Fisher traceSections).
// Verifies running-mean stepAdamW Fisher accumulation across opposite-polarity, same-polarity,
// and shuffled-label controls using real stepAdamW moments with zero stored per-example vectors.
// Run from train's root (or s7a worktree):
//   node --experimental-strip-types studies/generators/rehearseFisher.ts

import { seededRandom } from '@orkestrel/contract'
import { stepAdamW } from '@orkestrel/infer'

const FISHER_BLOCKS = 8
const FISHER_ELEMENTS = 64
const FISHER_EPOCHS_EXAMPLES = 12

interface BlockReading {
	readonly layer: number
	readonly norm: number
	readonly fisher: number
	readonly coherence: number
}

function measureFisherBlocks(
	examples: ReadonlyArray<readonly Float32Array[]>,
): readonly BlockReading[] {
	const count = examples.length
	const values = Array.from({ length: FISHER_BLOCKS }, () => new Float32Array(FISHER_ELEMENTS))
	const first = Array.from({ length: FISHER_BLOCKS }, () => new Float32Array(FISHER_ELEMENTS))
	const second = Array.from({ length: FISHER_BLOCKS }, () => new Float32Array(FISHER_ELEMENTS))
	for (let step = 1; step <= count; step += 1) {
		const beta = 1 - 1 / step
		const row = examples[step - 1]
		if (row === undefined) continue
		for (let block = 0; block < FISHER_BLOCKS; block += 1) {
			const grad = row[block]
			const val = values[block]
			const f = first[block]
			const s = second[block]
			if (grad === undefined || val === undefined || f === undefined || s === undefined) continue
			stepAdamW(
				val,
				grad,
				f,
				s,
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
	return first.map((f, layer) => {
		const s = second[layer]
		let sumMeanSq = 0
		let sumSecond = 0
		for (let idx = 0; idx < FISHER_ELEMENTS; idx += 1) {
			const m = f[idx] ?? 0
			sumMeanSq += m * m
			sumSecond += s?.[idx] ?? 0
		}
		const norm = Math.sqrt(sumMeanSq)
		const coherence = sumSecond > 0 ? Math.min(1, sumMeanSq / sumSecond) : 0
		return { layer, norm, fisher: sumSecond, coherence }
	})
}

function buildSyntheticExamples(
	mode: 'opposite' | 'aligned' | 'shuffled',
	seed: number,
): ReadonlyArray<readonly Float32Array[]> {
	const rng = seededRandom(seed)
	const rows: Float32Array[][] = []
	for (let i = 0; i < FISHER_EPOCHS_EXAMPLES; i += 1) {
		const row: Float32Array[] = []
		for (let block = 0; block < FISHER_BLOCKS; block += 1) {
			const grad = new Float32Array(FISHER_ELEMENTS)
			if (block === 3 && mode === 'opposite') {
				const sign = i % 2 === 0 ? 1 : -1
				for (let j = 0; j < FISHER_ELEMENTS; j += 1) {
					grad[j] = sign * (0.5 + 0.05 * ((j % 5) - 2))
				}
			} else if (block === 3 && mode === 'aligned') {
				for (let j = 0; j < FISHER_ELEMENTS; j += 1) {
					grad[j] = 0.5 + 0.05 * ((j % 5) - 2)
				}
			} else {
				const amplitude = mode === 'shuffled' ? 0.08 : 0.04
				for (let j = 0; j < FISHER_ELEMENTS; j += 1) {
					grad[j] = amplitude * (rng() * 2 - 1) + (mode === 'shuffled' ? 0 : 0.02)
				}
			}
			row.push(grad)
		}
		rows.push(row)
	}
	return rows
}

function analyzeCase(mode: 'opposite' | 'aligned' | 'shuffled', seed: number) {
	const readings = measureFisherBlocks(buildSyntheticExamples(mode, seed))
	const byFisher = readings.toSorted((a, b) => b.fisher - a.fisher)
	const byNorm = readings.toSorted((a, b) => b.norm - a.norm)
	const fisherRankOf3 = byFisher.findIndex((item) => item.layer === 3) + 1
	const normRankOf3 = byNorm.findIndex((item) => item.layer === 3) + 1
	const defect = readings[3]
	const nextBest = byFisher[1]
	const medianFisher = byFisher[Math.floor(FISHER_BLOCKS / 2)]?.fisher ?? 1
	return {
		mode,
		fisherRankOf3,
		normRankOf3,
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

const opposite = analyzeCase('opposite', 31)
const aligned = analyzeCase('aligned', 32)
const shuffled = analyzeCase('shuffled', 33)

const passed =
	opposite.fisherRankOf3 === 1 &&
	opposite.normRankOf3 === FISHER_BLOCKS &&
	opposite.defectCoherence <= 0.1 &&
	opposite.defectFisherRatioOverSecond >= 5 &&
	aligned.fisherRankOf3 === 1 &&
	aligned.normRankOf3 === 1 &&
	aligned.defectCoherence >= 0.9 &&
	shuffled.topOverMedianFisher < 2

console.log(
	JSON.stringify({ verdict: passed ? 'GO' : 'NO-GO', opposite, aligned, shuffled }, null, 2),
)
if (!passed) process.exitCode = 1
