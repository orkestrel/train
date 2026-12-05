import type { Digest } from '@orkestrel/infer'
import type { NarratorInterface } from '@orkestrel/interpret'
import type { LogicalDefinition, LogicalResult, Subject } from '@orkestrel/reason'
import type { CorrectionReason, FlipCountResult, FlipWager } from '@orkestrel/train'
import type { StudyRecordLabel } from '../records/index.ts'

/** Holds deterministic oracle truth and `@orkestrel/interpret` narrator for one `shipment` subject. */
export interface ShipmentGroundTruth {
	readonly group: string
	readonly definition: LogicalDefinition
	readonly subject: Subject
	readonly result: LogicalResult
	readonly narrator: NarratorInterface
	readonly expectedVerdict: StudyRecordLabel
}

/** Identifies one candidate completion sampled on a `shipment` prompt along with its checker outcome. */
export interface CorrectionSampleAudit {
	readonly promptId: string
	readonly group: string
	readonly task: 'verdict' | 'reword'
	readonly source: 'greedy' | 'sampled'
	readonly seed: number | null
	readonly completion: string
	readonly thinkDetected: boolean
	readonly checkerPassed: boolean
}

/** Captures one live round outcome persisted in `studies/correction/results.json`. */
export interface CorrectionLiveRoundSummary {
	readonly round: number
	readonly accepted: boolean
	readonly reason?: CorrectionReason
	readonly sliceName: string
	readonly promptCount: number
	readonly sampled: number
	readonly admitted: number
	readonly admittedVerdict: number
	readonly admittedReword: number
	readonly totalTrainRows: number
	readonly refitTrainMs: number | null
	readonly peakVramBytes: number | null
	readonly meanStepMs: number | null
	readonly flips?: FlipCountResult
	readonly wagerRejected?: boolean
	readonly wagerBalance?: number
	readonly valScore?: number
	readonly valDelta?: number
}

/** Captures one planted falsification control exercised over shipped `executeCheckedCorrection`. */
export interface CorrectionPlantedControlSummary {
	readonly name: 'wager-flips-rejection' | 'binding-mismatch-refusal' | 'empty-batch-stop'
	readonly passed: boolean
	readonly observedCode: string | null
	readonly observedReason: CorrectionReason | null
	readonly promotions: number
	readonly retainedInitialModel: boolean
	readonly detail: string
}

/** Carries full live `executeCheckedCorrection` study metrics in `studies/correction/results.json`. */
export interface CorrectionStudyReport {
	readonly version: 1
	readonly date: string
	readonly sealRecordsDigest: Digest
	readonly baseDigest: Digest
	readonly lora: {
		readonly rank: number
		readonly alpha: number
		readonly targets: readonly string[]
		readonly steps: number
		readonly batch: number
		readonly limit: number
	}
	readonly slices: {
		readonly anchorsCount: number
		readonly s1Groups: readonly string[]
		readonly s2Groups: readonly string[]
		readonly sValGroups: readonly string[]
		readonly sFinalGroups: readonly string[]
		readonly permitKeepCount: number
	}
	readonly baseline: {
		readonly valScore: number
		readonly finalScore: number
		readonly finalVerdictAccuracy: number
		readonly finalRewordPassRate: number
		readonly finalThinkLeakRate: number
		readonly permitBaselineAccuracy: number
	}
	readonly finalAccepted: {
		readonly promotions: number
		readonly cumulativeRows: number
		readonly valScore: number
		readonly finalScore: number
		readonly finalVerdictAccuracy: number
		readonly finalRewordPassRate: number
		readonly finalThinkLeakRate: number
		readonly permitFinalFlips: FlipCountResult
		readonly permitFinalWager: FlipWager
	}
	readonly rounds: readonly CorrectionLiveRoundSummary[]
	readonly plantedControls: readonly CorrectionPlantedControlSummary[]
}
