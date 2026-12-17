import type { Digest } from '@orkestrel/infer'
import type {
	BootstrapResult,
	FinetuneRow,
	PreferenceBiasResult,
	PreferenceRow,
	PreferenceState,
	RewriteReference,
} from '@orkestrel/train'
import type { RewritePermitReading } from '../rewrite/index.ts'
import type { StudyCalibrationStats, StudyLoRASpec } from '../shared/index.ts'

/** Names one arm evaluated in the live Wave 3B subjective preference study. */
export type PreferenceArmName =
	| 'base'
	| 'f-star'
	| 'orpo'
	| 'simpo'
	| 'orpo-shuffled'
	| 'simpo-shuffled'
	| 'exact-stack'

/** Carries one constructed local preference pair together with its rule reference and clean text checks. */
export interface PreferenceStudyPairEntry {
	/** Holds the split (`'train'` for berth/loan/lease or `'test'` for shipment). */
	readonly split: 'train' | 'test'
	/** Holds the subject group identifier (`berth-001` through `shipment-040`). */
	readonly group: string
	/** Holds the shared reword prompt context. */
	readonly prompt: string
	/** Holds the preferred candidate (`plain/account:line`). */
	readonly chosenText: string
	/** Holds the dispreferred candidate (`plain/prose:reasons:sentence`). */
	readonly rejectedText: string
	/** Holds the deterministic rewrite rule reference for this pair. */
	readonly reference: RewriteReference
	/** Holds the blind slotted `PreferenceRow` with local provenance. */
	readonly row: PreferenceRow
	/** Holds the supervised/preference `FinetuneRow` (`completion` vs `rejected`). */
	readonly finetuneRow: FinetuneRow
	/** Holds exact word lengths `[chosenWords, rejectedWords]`. */
	readonly lengths: readonly [number, number]
	/** Holds whether both candidates passed `verifyRewriteComposite` and `scanRewriteRules`. */
	readonly rulesPassed: boolean
}

/** Summarizes deterministic pair dataset verification, overlap hygiene, repeat checks, and length balance. */
export interface PreferenceDatasetSummary {
	/** Holds training pair count (`berth+loan+lease`). */
	readonly trainPairs: number
	/** Holds held-out unseen test pair count (`shipment`). */
	readonly testPairs: number
	/** Holds sealed keep-set verdict prompt count (`permit`). */
	readonly keepPrompts: number
	/** Holds count of candidate texts passing both composite verifier and all 8 `scanRewriteRules` checks. */
	readonly cleanPassed: number
	/** Holds total checked candidate texts (`(trainPairs + testPairs) * 2`). */
	readonly cleanTotal: number
	/** True when `scanSealedOverlap` finds zero 13-word overlaps against held-out/keep texts. */
	readonly overlapClean: boolean
	/** Holds count of self-consistent swapped repeat checks out of `repeatConsistencyTotal`. */
	readonly repeatConsistencyCount: number
	/** Holds count of swapped repeat consistency checks evaluated (`>= 30`). */
	readonly repeatConsistencyTotal: number
	/** Holds self-consistency rate (`repeatConsistencyCount / repeatConsistencyTotal`). */
	readonly repeatConsistencyRate: number
	/** Holds count of pairs where chosen text is strictly longer in words. */
	readonly chosenLonger: number
	/** Holds count of pairs where rejected text is strictly longer in words. */
	readonly rejectedLonger: number
	/** Holds count of pairs with identical word count. */
	readonly ties: number
	/** Holds length-only baseline accuracy across all constructed pairs. */
	readonly lengthBaseline: number
}

/** Carries constructed preference training/test datasets, shuffled controls, and summary counts. */
export interface PreferenceStudyDataset {
	/** Holds all 160 pair entries (`120` train + `40` test). */
	readonly entries: readonly PreferenceStudyPairEntry[]
	/** Holds the `120` training pair entries (`berth+loan+lease`). */
	readonly trainEntries: readonly PreferenceStudyPairEntry[]
	/** Holds the `40` held-out test pair entries (`shipment`). */
	readonly testEntries: readonly PreferenceStudyPairEntry[]
	/** Holds the `120` blind `PreferenceRow`s passed to `buildPreferenceRows`. */
	readonly trainPreferenceRows: readonly PreferenceRow[]
	/** Holds `120` label-shuffled `PreferenceRow`s for the head control arm. */
	readonly shuffledPreferenceRows: readonly PreferenceRow[]
	/** Holds the `120` true `FinetuneRow`s (`completion` preferred over `rejected`). */
	readonly trainFinetuneRows: readonly FinetuneRow[]
	/** Holds `120` pair-swapped control `FinetuneRow`s (50% swapped label noise). */
	readonly shuffledFinetuneRows: readonly FinetuneRow[]
	/** Holds dataset summary statistics. */
	readonly summary: PreferenceDatasetSummary
}

/** Carries evaluation metrics for one calibrated `Trainer` preference judge head. */
export interface PreferenceHeadArmReading {
	/** Names either `'judge'` or `'judge-shuffled'`. */
	readonly arm: 'judge' | 'judge-shuffled'
	/** Holds order-balanced `TrainerRow` count supplied to `Trainer`. */
	readonly trainRows: number
	/** Holds the selected CV L2 regularization penalty when present. */
	readonly penalty: number | null
	/** Holds WebGPU head training wall-clock duration in milliseconds. */
	readonly trainMs: number
	/** Holds `computePreferenceBias` metrics over both-orders held-out `shipment` evaluations. */
	readonly bias: PreferenceBiasResult
	/** Holds proper scoring (`brier`) and calibration (`ece`) stats on order-averaged probabilities. */
	readonly calibration: StudyCalibrationStats
}

/** Summarizes the blind both-orders `judge` head lane against shuffled and length baselines. */
export interface PreferenceHeadEvaluation {
	/** Holds the true preference judge head reading. */
	readonly judge: PreferenceHeadArmReading
	/** Holds the shuffled-choice control head reading. */
	readonly shuffled: PreferenceHeadArmReading
	/** Holds paired cluster bootstrap of `judge` agreement minus `shuffled` agreement. */
	readonly vsShuffled: BootstrapResult
	/** Holds paired cluster bootstrap of `judge` agreement minus fixed-length baseline agreement. */
	readonly vsLengthBaseline: BootstrapResult
	/** True when swap flip rate, slot-1 lean, calibration, and both bootstraps clear their bars. */
	readonly passedBars: boolean
}

/** Carries all 240 sealed objective task scores plus base-prompt exact-match retention for an arm. */
export interface PreferenceSealedSummary {
	/** Holds passed `permit` verdict count. */
	readonly permitPassed: number
	/** Holds total `permit` verdict count (`160`). */
	readonly permitTotal: number
	/** Holds `permit` verdict accuracy (`permitPassed / permitTotal`). */
	readonly permitAccuracy: number
	/** Holds passed `shipment` verdict count. */
	readonly shipmentVerdictPassed: number
	/** Holds total `shipment` verdict count (`40`). */
	readonly shipmentVerdictTotal: number
	/** Holds `shipment` verdict accuracy. */
	readonly shipmentVerdictAccuracy: number
	/** Holds passed `shipment` composite reword count. */
	readonly shipmentRewordPassed: number
	/** Holds total `shipment` reword count (`40`). */
	readonly shipmentRewordTotal: number
	/** Holds `shipment` reword composite pass rate. */
	readonly shipmentRewordPassRate: number
	/** Holds exact next-token matches across the 16 non-task base prompts. */
	readonly basePromptMatches: number
	/** Holds base prompt count (`16`). */
	readonly basePromptTotal: number
	/** Holds total negative regressions across all 240 sealed objective outcomes against reference. */
	readonly totalNegativeFlips: number
}

/** Carries calibration, pairwise NLL agreement, sealed objective metrics, and bootstrap comparisons for one arm. */
export interface PreferenceArmReading {
	/** Names the evaluated arm. */
	readonly arm: PreferenceArmName
	/** Holds fine-tuning row count (`0` for frozen baselines and stacked merge). */
	readonly rowCount: number
	/** True when `scanSealedOverlap` reported zero overlaps for this arm's rows. */
	readonly overlapClean: boolean
	/** Holds WebGPU fine-tuning wall-clock milliseconds (`null` for baselines/stack). */
	readonly trainMs: number | null
	/** Holds mean step milliseconds (`null` when unavailable). */
	readonly meanStepMs: number | null
	/** Holds measured peak VRAM delta in bytes (`null` when unavailable). */
	readonly peakVramBytes: number | null
	/** Holds initial step chosen cross-entropy loss (`null` for baselines/stack). */
	readonly firstLoss: number | null
	/** Holds final step chosen cross-entropy loss (`null` for baselines/stack). */
	readonly lastLoss: number | null
	/** Holds initial step preference objective loss (`null` when unavailable). */
	readonly firstPreferenceLoss: number | null
	/** Holds final step preference objective loss (`null` when unavailable). */
	readonly lastPreferenceLoss: number | null
	/** Holds mean per-step batch win rate (`null` when unavailable). */
	readonly meanStepWinRate: number | null
	/** Holds calibrated active scale (`1`, `0.75`, `0.5`, `0.25`, or `1` fallback when uncalibrated). */
	readonly activeScale: number
	/** Holds scale-1 `permit` flip/wager reading against `base`. */
	readonly rawPermit: RewritePermitReading
	/** Holds calibrated-scale `permit` flip/wager reading against `base`. */
	readonly calibratedPermit: RewritePermitReading
	/** Holds count of held-out `shipment` pairs where `chosenNll < rejectedNll`. */
	readonly pairWins: number
	/** Holds held-out `shipment` pair count (`40`). */
	readonly pairTotal: number
	/** Holds held-out pairwise NLL agreement (`pairWins / pairTotal`). */
	readonly pairAgreement: number
	/** Holds mean `rejectedNll - chosenNll` margin across held-out `shipment` pairs. */
	readonly meanMargin: number
	/** Holds mean chosen completion NLL across held-out `shipment` pairs. */
	readonly meanChosenNll: number
	/** Holds mean rejected completion NLL across held-out `shipment` pairs. */
	readonly meanRejectedNll: number
	/** Holds full 240-outcome sealed objective summary when evaluated (`null` for shuffled controls). */
	readonly sealed: PreferenceSealedSummary | null
	/** Holds paired bootstrap of held-out pair wins against frozen `base`. */
	readonly vsBase: BootstrapResult
	/** Holds paired bootstrap of held-out pair wins against matching shuffled control (`null` for controls/baselines). */
	readonly vsShuffled: BootstrapResult | null
	/** True when this arm clears sealed safety, base retention, and both bootstraps. */
	readonly eligible: boolean
}

/** Records the additive `F* + prefer` composition check, `#11` gate trigger, and final `kept` promotion. */
export interface PreferenceStackDecision {
	/** Names the winning standalone preference arm tested with `F*`, or `null` if none qualified. */
	readonly baseArm: 'orpo' | 'simpo' | null
	/** Holds active calibrated scale of the winning standalone preference arm. */
	readonly baseScale: number | null
	/** Holds `F*` scale applied in the additive stack (`1`). */
	readonly fStarScale: number
	/** Holds SHA-256 digest of the combined `F* + prefer` adapter bytes when built. */
	readonly stackAdapterSha256: Digest | null
	/** Holds total negative flips of exact additive stack against `F*` across 240 sealed outcomes. */
	readonly stackNegativeFlipsAgainstFStar: number | null
	/** Holds total negative flips of exact additive stack against `base` across 240 sealed outcomes. */
	readonly stackNegativeFlipsAgainstBase: number | null
	/** True iff standalone preference arm has `0` flips and exact stack has `>= 1` flip against `F*`. */
	readonly item11Triggered: boolean
	/** Records the candidate's final `PreferenceState`. */
	readonly state: PreferenceState
	/** True when a standalone preference GGUF was promoted to `tmp/studies/preference/p-star.gguf`. */
	readonly promoted: boolean
	/** Names the promoted standalone preference arm when `promoted` is true. */
	readonly promotedArm: 'orpo' | 'simpo' | null
	/** Holds SHA-256 digest of the promoted standalone preference GGUF bytes. */
	readonly promotedSha256: Digest | null
	/** Summarizes the decision and empirical checks. */
	readonly reason: string
}

/** Carries the complete sealed Wave 3B local preference study report written to `studies/preference/results.json`. */
export interface PreferenceStudyReport {
	/** Holds report format version. */
	readonly version: 1
	/** Holds ISO study date string. */
	readonly date: string
	/** Holds deterministic PRNG seed driving the study. */
	readonly seed: number
	/** Holds deterministic study generator tag. */
	readonly generator: string
	/** Holds sealed `studies/records/` SHA-256 manifest digest. */
	readonly recordsDigest: Digest
	/** Holds pinned `Qwen3.5-0.8B` base GGUF SHA-256 digest. */
	readonly baseDigest: Digest
	/** Holds SHA-256 digest of `tmp/studies/rewrite/f-star.gguf` stacked in the composition check. */
	readonly fStarDigest: Digest
	/** Holds LoRA rank, alpha, targets, optimizer, and loop configuration shared across preference arms. */
	readonly lora: StudyLoRASpec
	/** Holds dataset construction, rule pass, overlap, repeat consistency, and length-balance metrics. */
	readonly dataset: PreferenceDatasetSummary
	/** Holds the subjective `judge` head vs shuffled/length-baseline evaluation. */
	readonly head: PreferenceHeadEvaluation
	/** Holds all evaluated preference arms and baselines. */
	readonly arms: readonly PreferenceArmReading[]
	/** Holds the additive stack test, `#11` trigger determination, and final promotion decision. */
	readonly stack: PreferenceStackDecision
}

/** Carries raw baseline label arrays across all `240` sealed objective outcomes. */
export interface PreferenceSealedBaseline {
	/** Holds predicted verdicts across the `160` `permit` rows. */
	readonly permit: readonly string[]
	/** Holds predicted verdicts across the `40` `shipment` verdict rows. */
	readonly shipmentVerdict: readonly string[]
	/** Holds binary composite pass indicators (`0`/`1`) across the `40` `shipment` reword rows. */
	readonly shipmentRewordScores: readonly number[]
}

/** Bundles sealed `240`-outcome evaluation summary, permit reading, and raw prediction baseline. */
export interface PreferenceSealedEvalOutcome {
	/** Holds summarized `240`-outcome accuracy and negative-flip counts. */
	readonly summary: PreferenceSealedSummary
	/** Holds `permit` keep-set flip/wager reading. */
	readonly permitReading: RewritePermitReading
	/** Holds raw prediction vectors for reference comparisons. */
	readonly rawBaseline: PreferenceSealedBaseline
}

/** Carries fitted WebGPU preference adapter bytes and optimization telemetry before sealing. */
export interface PreferenceFitBundle {
	/** Holds preference LoRA arm identifier. */
	readonly arm: 'orpo' | 'simpo' | 'orpo-shuffled' | 'simpo-shuffled'
	/** Holds registered WebGPU adapter handle. */
	readonly handle: string
	/** Holds serialized GGUF adapter bytes. */
	readonly bytes: Uint8Array<ArrayBuffer>
	/** Holds training row count passed to `Finetuner`. */
	readonly rowCount: number
	/** Holds whether `scanSealedOverlap` passed. */
	readonly overlapClean: boolean
	/** Holds wall-clock fine-tuning duration in ms. */
	readonly trainMs: number
	/** Holds mean optimizer step latency in ms when metered. */
	readonly meanStepMs: number | null
	/** Holds peak WebGPU VRAM allocation delta in bytes when metered. */
	readonly peakVramBytes: number | null
	/** Holds initial step chosen cross-entropy loss (`null` when unavailable). */
	readonly firstLoss: number | null
	/** Holds final step chosen cross-entropy loss (`null` when unavailable). */
	readonly lastLoss: number | null
	/** Holds initial step preference objective loss when metered. */
	readonly firstPreferenceLoss: number | null
	/** Holds final step preference objective loss when metered. */
	readonly lastPreferenceLoss: number | null
	/** Holds mean per-step batch win rate when metered. */
	readonly meanStepWinRate: number | null
}

/** Carries runtime preference gate inputs aligned to `tests/fixtures/matrices/preference.md` `'today'` transitions. */
export interface PreferenceTransitionInput {
	/** Holds current state before evaluating the transition. */
	readonly phase: PreferenceState
	/** Holds rewrite-rule validation verdict on candidate pairs. */
	readonly rules?: 'pass' | 'fail'
	/** Holds pair provenance origin status. */
	readonly provenance?: 'local' | 'hosted'
	/** Holds sealed overlap hygiene status. */
	readonly overlap?: 'clean' | 'flagged'
	/** Holds swapped-order repeat consistency status. */
	readonly repeat?: 'steady' | 'unsteady'
	/** Holds judge bias and control bar status. */
	readonly head?: 'met' | 'unmet'
	/** Holds permit keep-set wager verdict. */
	readonly wager?: 'safe' | 'unsafe'
	/** Holds standalone 240-outcome sealed negative-flip count category. */
	readonly alone?: 'zero' | 'some'
	/** Holds exact-stack 240-outcome sealed negative-flip count category. */
	readonly stack?: 'zero' | 'some'
	/** Holds orthogonalized merge availability/outcome category (`'absent'` when Track B is omitted). */
	readonly orthogonal?: 'absent' | 'zero' | 'some'
	/** Holds held-out agreement status against base and shuffled controls. */
	readonly control?: 'beaten' | 'unbeaten'
}
