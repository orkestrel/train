// Rehearses advanceFlipWager Type-I validity and rejection speed against a naive Wilson-peeking control.

import type { FlipWager } from '@orkestrel/train'
import { seededRandom } from '@orkestrel/contract'
import {
	advanceFlipWager,
	FLIP_WAGER_ALPHA,
	FLIP_WAGER_RATE,
	FLIP_WAGER_START,
} from '@orkestrel/train'

const WAGER_TRIALS = 10_000
const WAGER_ROWS = 160
const WAGER_HIGH_RATE = 0.15
const WAGER_MEAN_CAP = 40

function computeWilsonLowerBound(negative: number, rows: number): number {
	const critical = 1.6448536269514722
	const criticalSquared = critical * critical
	const observedRate = negative / rows
	const denominator = 1 + criticalSquared / rows
	const center = observedRate + criticalSquared / (2 * rows)
	const margin =
		critical *
		Math.sqrt((observedRate * (1 - observedRate)) / rows + criticalSquared / (4 * rows * rows))
	return (center - margin) / denominator
}

function computeTrialSummary(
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
	const random = seededRandom(seed)
	const outcomes = Array.from({ length: trials }, () => {
		const flips = Array.from({ length: horizon }, () => random() < trueRate)
		return flips.reduce<{
			readonly wager: FlipWager
			readonly stopRow: number
			readonly wilsonRejected: boolean
		}>(
			(state, flipped) => {
				const nextWager = advanceFlipWager(state.wager, flipped, { rate, alpha })
				const stopRow =
					nextWager.rejected && state.stopRow === horizon ? nextWager.rows : state.stopRow
				const wilsonRejected =
					state.wilsonRejected || computeWilsonLowerBound(nextWager.negative, nextWager.rows) > rate
				return { wager: nextWager, stopRow, wilsonRejected }
			},
			{ wager: FLIP_WAGER_START, stopRow: horizon, wilsonRejected: false },
		)
	})
	const villeRejected = outcomes.filter((outcome) => outcome.wager.rejected)
	const wilsonRejected = outcomes.filter((outcome) => outcome.wilsonRejected)
	const rejectRowSum = villeRejected.reduce((sum, outcome) => sum + outcome.stopRow, 0)
	return {
		villeRejectRate: villeRejected.length / trials,
		wilsonPeekRejectRate: wilsonRejected.length / trials,
		meanRowsToReject: villeRejected.length > 0 ? rejectRowSum / villeRejected.length : horizon,
	}
}

const nullSafe = computeTrialSummary(
	FLIP_WAGER_RATE,
	WAGER_TRIALS,
	WAGER_ROWS,
	FLIP_WAGER_RATE,
	FLIP_WAGER_ALPHA,
	101,
)
const highRateAlternative = computeTrialSummary(
	WAGER_HIGH_RATE,
	WAGER_TRIALS,
	WAGER_ROWS,
	FLIP_WAGER_RATE,
	FLIP_WAGER_ALPHA,
	202,
)
const passed =
	nullSafe.villeRejectRate <= FLIP_WAGER_ALPHA &&
	nullSafe.wilsonPeekRejectRate > FLIP_WAGER_ALPHA &&
	highRateAlternative.villeRejectRate > 0.9 &&
	highRateAlternative.meanRowsToReject <= WAGER_MEAN_CAP

console.log(
	JSON.stringify(
		{
			verdict: passed ? 'GO' : 'NO-GO',
			rate: FLIP_WAGER_RATE,
			alpha: FLIP_WAGER_ALPHA,
			trials: WAGER_TRIALS,
			horizon: WAGER_ROWS,
			nullSafe,
			highRateAlternative,
		},
		null,
		2,
	),
)
if (!passed) process.exitCode = 1
