// Gate-first D108 probe for Step 7a item 20 (Anytime betting e-process early rejection).
// Verifies Ville's anytime Type-I validity (<= alpha = 0.05 at any stopping time) vs a naive
// Wilson-peeking control, plus mean reject speed <= 40 rows at a 0.15 negative flip rate.
// Run from train's root (or s7a worktree):
//   node --experimental-strip-types studies/generators/rehearseWager.ts

import { seededRandom } from '@orkestrel/contract'

const WAGER_RATE = 0.01875
const WAGER_ALPHA = 0.05
const WAGER_TRIALS = 10_000
const WAGER_ROWS = 160
const WAGER_HIGH_RATE = 0.15
const WAGER_MEAN_CAP = 40

interface WagerState {
	readonly rows: number
	readonly negative: number
	readonly evidence: number
	readonly rejected: boolean
}

function advanceWager(
	state: WagerState,
	flipped: boolean,
	rate: number,
	alpha: number,
): WagerState {
	if (state.rejected) return state
	const pHat = (state.negative + 0.5) / (state.rows + 1)
	const raw = pHat <= rate ? 0 : (pHat - rate) / (rate * (1 - rate))
	const lambda = Math.min(raw, 0.95 / rate)
	const factor = 1 + lambda * ((flipped ? 1 : 0) - rate)
	const nextEvidence = state.evidence + Math.log(Math.max(1e-12, factor))
	const rows = state.rows + 1
	const negative = state.negative + (flipped ? 1 : 0)
	return {
		rows,
		negative,
		evidence: nextEvidence,
		rejected: nextEvidence >= Math.log(1 / alpha),
	}
}

function wilsonLowerBound(negative: number, rows: number): number {
	const z = 1.6448536269514722
	const z2 = z * z
	const p = negative / rows
	const denom = 1 + z2 / rows
	const center = p + z2 / (2 * rows)
	const margin = z * Math.sqrt((p * (1 - p)) / rows + z2 / (4 * rows * rows))
	return (center - margin) / denom
}

function simulateTrials(
	trueRate: number,
	trials: number,
	horizon: number,
	rate: number,
	alpha: number,
	seed: number,
): {
	readonly villeRejectRate: number
	readonly wilsonPeekRejectRate: number
	readonly meanRowsToReject: number
} {
	const rng = seededRandom(seed)
	let villeRejects = 0
	let wilsonRejects = 0
	let rejectRowSum = 0
	for (let trial = 0; trial < trials; trial += 1) {
		let wager: WagerState = { rows: 0, negative: 0, evidence: 0, rejected: false }
		let wilsonRejected = false
		let stopRow = horizon
		for (let row = 0; row < horizon; row += 1) {
			const flipped = rng() < trueRate
			wager = advanceWager(wager, flipped, rate, alpha)
			if (wager.rejected && stopRow === horizon) stopRow = wager.rows
			if (!wilsonRejected && wilsonLowerBound(wager.negative, wager.rows) > rate) {
				wilsonRejected = true
			}
		}
		if (wager.rejected) {
			villeRejects += 1
			rejectRowSum += stopRow
		}
		if (wilsonRejected) wilsonRejects += 1
	}
	return {
		villeRejectRate: villeRejects / trials,
		wilsonPeekRejectRate: wilsonRejects / trials,
		meanRowsToReject: villeRejects > 0 ? rejectRowSum / villeRejects : horizon,
	}
}

const nullSafe = simulateTrials(WAGER_RATE, WAGER_TRIALS, WAGER_ROWS, WAGER_RATE, WAGER_ALPHA, 101)
const altHigh = simulateTrials(
	WAGER_HIGH_RATE,
	WAGER_TRIALS,
	WAGER_ROWS,
	WAGER_RATE,
	WAGER_ALPHA,
	202,
)
const passed =
	nullSafe.villeRejectRate <= WAGER_ALPHA &&
	nullSafe.wilsonPeekRejectRate > WAGER_ALPHA &&
	altHigh.villeRejectRate > 0.9 &&
	altHigh.meanRowsToReject <= WAGER_MEAN_CAP

console.log(
	JSON.stringify(
		{
			verdict: passed ? 'GO' : 'NO-GO',
			rate: WAGER_RATE,
			alpha: WAGER_ALPHA,
			trials: WAGER_TRIALS,
			horizon: WAGER_ROWS,
			nullSafe,
			altHigh,
		},
		null,
		2,
	),
)
if (!passed) process.exitCode = 1
