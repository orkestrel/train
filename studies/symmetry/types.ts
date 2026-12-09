import type { Subject } from '@orkestrel/reason'
import type { RowProvenance } from '@orkestrel/train'
import type {
	ExtractionConclusion,
	ExtractionDomain,
	ExtractionEvidenceControlResult,
	ExtractionEvidenceSummary,
	ExtractionNumberScanner,
	ExtractionOverlapSummary,
	ExtractionRecord,
	ExtractionSelectivePoint,
	ExtractionThinkSummary,
} from '../extraction/index.ts'

/** Names the four phrasing regimes in the symmetric-template stress study (`v3`). */
export type SymmetryCueKind = 'matched' | 'dual' | 'revised' | 'clean'

/** Names the split membership assigned to each `v3` corpus passage. */
export type SymmetrySplit = 'train' | 'anchor' | 'seen' | 'unseen'

/** Names the experimental extraction and escalation conditions evaluated in `v3`. */
export type SymmetryConditionName =
	| 'baseDirect'
	| 'baseThink'
	| 'v2DirectAdapter'
	| 'directAdapter'
	| 'thinkAdapter'
	| 'shuffledThink'
	| 'directThenThink'
	| 'baseThenThink'

/** Captures one deterministic subject seed queued for local WebGPU paraphrasing. */
export interface SymmetryPendingSeed {
	readonly id: string
	readonly split: SymmetrySplit
	readonly domain: ExtractionDomain
	readonly cue: SymmetryCueKind
	readonly isAbstain: boolean
	readonly expectedConclusion: ExtractionConclusion
	readonly subject: Subject
	readonly targetField?: string
	readonly distractorField?: string
	readonly distractorValue?: number
	readonly conflictField?: string
	readonly conflictPair?: readonly [number, number]
	readonly bothPhrase?: string
	readonly styleIndex: number
}

/** Configures deterministic verification for a `v3` paraphrased candidate. */
export interface SymmetryParaphraseVerifyInput {
	readonly domain: ExtractionDomain
	readonly candidateText: string
	readonly subject: Subject
	readonly isAbstain: boolean
	readonly cue: SymmetryCueKind
	readonly targetField?: string
	readonly distractorField?: string
	readonly distractorValue?: number
	readonly conflictField?: string
	readonly conflictPair?: readonly [number, number]
	readonly bothPhrase?: string
	readonly scanTextNumbers: ExtractionNumberScanner
}

/** Reports deterministic paraphrase verification verdict and extracted numeric multiset. */
export interface SymmetryParaphraseVerifyResult {
	readonly ok: boolean
	readonly reasons: readonly string[]
	readonly extractedNumbers: readonly number[]
}

/** Captures one generated `v3` corpus entry with ground truth and local provenance. */
export interface SymmetryCase {
	readonly id: string
	readonly split: SymmetrySplit
	readonly domain: ExtractionDomain
	readonly cue: SymmetryCueKind
	readonly isAbstain: boolean
	readonly expectedConclusion: ExtractionConclusion
	readonly subject: Subject
	readonly passage: string
	readonly targetField?: string
	readonly distractorField?: string
	readonly distractorValue?: number
	readonly conflictField?: string
	readonly conflictPair?: readonly [number, number]
	readonly bothPhrase?: string
	readonly provenance: RowProvenance
}

/** Summarizes structural symmetry and cue checks across all four `v3` regimes. */
export interface SymmetryCueAudit {
	readonly matchedTotal: number
	readonly matchedWithMorningAndAfternoon: number
	readonly matchedConflictOrSupersedeCues: number
	readonly dualTotal: number
	readonly dualWithDocLabelsAndBothPhrase: number
	readonly dualSupersedingVerbs: number
	readonly revisedNormalTotal: number
	readonly revisedNormalPolarityInversions: number
	readonly revisedAbstainTotal: number
	readonly revisedAbstainWithConflictCue: number
	readonly cleanTotal: number
	readonly cleanWithConflictOrSupersedeCue: number
}

/** Captures one top-magnitude feature weight from the number-blind BoW logistic audit. */
export interface SymmetryLexicalFeatureWeight {
	readonly feature: string
	readonly weight: number
}

/** Summarizes number-blind BoW logistic accuracy on one evaluation split (`seen` or `unseen`). */
export interface SymmetryLexicalAuditSplit {
	readonly count: number
	readonly normalCount: number
	readonly abstainCount: number
	readonly accuracy: number
	readonly matchedAccuracy: number
	readonly dualAccuracy: number
}

/** Reports the deterministic number-blind BoW logistic audit across `matched` and `dual`. */
export interface SymmetryLexicalAuditResult {
	readonly trainCount: number
	readonly featureCount: number
	readonly steps: number
	readonly learningRate: number
	readonly l2: number
	readonly seen: SymmetryLexicalAuditSplit
	readonly unseen: SymmetryLexicalAuditSplit
	readonly gatePassed: boolean
	readonly topNormalFeatures: readonly SymmetryLexicalFeatureWeight[]
	readonly topAbstainFeatures: readonly SymmetryLexicalFeatureWeight[]
}

/** Summarizes `v3` corpus generation yields, rejections, overlap, lexical audit, and provenance. */
export interface SymmetryCorpusSummary {
	readonly trainParaphraseAttempts: number
	readonly trainParaphraseAccepted: number
	readonly trainParaphraseYield: number
	readonly evalSeenAttempts: number
	readonly evalSeenAccepted: number
	readonly evalSeenYield: number
	readonly evalUnseenAttempts: number
	readonly evalUnseenAccepted: number
	readonly evalUnseenYield: number
	readonly yieldByCue: Readonly<
		Record<
			SymmetryCueKind,
			{ readonly attempts: number; readonly accepted: number; readonly yield: number }
		>
	>
	readonly cueAudit: SymmetryCueAudit
	readonly lexicalAudit: SymmetryLexicalAuditResult
	readonly rejectionReasons: Readonly<Record<string, number>>
	readonly trainSeenOverlap: ExtractionOverlapSummary
	readonly trainUnseenOverlap: ExtractionOverlapSummary
	readonly anchorEvaluationOverlap: ExtractionOverlapSummary
	readonly provenancePassed: number
	readonly provenanceTotal: number
	readonly hostedMarkerCount: number
}

/** Stores the sealed `v3` symmetric-template corpus (`studies/symmetry/corpus.json`). */
export interface SymmetryCorpusBundle {
	readonly version: 3
	readonly generatedAt: string
	readonly baseDigest: string
	readonly stats: SymmetryCorpusSummary
	readonly trainRows: readonly SymmetryCase[]
	readonly anchorRows: readonly SymmetryCase[]
	readonly seenRows: readonly SymmetryCase[]
	readonly unseenRows: readonly SymmetryCase[]
}

/** Summarizes fine-tuning telemetry for one WebGPU adapter fit in `v3`. */
export interface SymmetryConditionTraining {
	readonly trainRows: number
	readonly heldCount: number
	readonly steps: number
	readonly maxRowTokens: number
	readonly adapterBytes: number
	readonly trainMs: number
	readonly meanStepMs: number | null
	readonly meanAccumulateMs: number | null
	readonly peakMemoryBytes: number | null
	readonly firstLoss: number
	readonly lastLoss: number
}

/** Captures one evaluated trace recorded under a single model or adapter condition in `v3`. */
export interface SymmetryScoredTrace {
	readonly id: string
	readonly domain: ExtractionDomain
	readonly cue: SymmetryCueKind
	readonly isAbstain: boolean
	readonly expectedConclusion: ExtractionConclusion
	readonly wallMs: number
	readonly admitted: boolean
	readonly truncated: boolean
	readonly thinkingChars: number
	readonly thinkTokens: number
	readonly hitThinkLimit: boolean
	readonly thinkingSample: string
	readonly predictedAbstain: boolean
	readonly exactMatch: boolean
	readonly predictedConclusion?: string
	readonly verdictMatch: boolean
	readonly fault?: string
	readonly value?: ExtractionRecord
}

/** Carries scored slice metrics without duplicate trace rows for `v3`. */
export interface SymmetryScoredSliceSummary {
	readonly conditionName: SymmetryConditionName
	readonly sliceName: string
	readonly count: number
	readonly nonAbstainCount: number
	readonly abstainCount: number
	readonly validJSONRate: number
	readonly admittedCount: number
	readonly truncatedCount: number
	readonly exactFieldAccuracy: number
	readonly verdictAccuracy: number
	readonly abstainCatchRate: number
	readonly falseAbstainRate: number
	readonly missedAbstainRate: number
	readonly overallAccuracy: number
	readonly selectivePoint: ExtractionSelectivePoint
	readonly thinkSummary: ExtractionThinkSummary
	readonly latencyMedianMs: number
	readonly latencyP95Ms: number
	readonly latencyMeanMs: number
}

/** Carries full slice metrics plus raw per-item evaluation traces in `v3`. */
export interface SymmetryScoredSlice extends SymmetryScoredSliceSummary {
	readonly traces: readonly SymmetryScoredTrace[]
}

/** Aggregates seen and unseen slices plus per-cue and per-domain breakdowns for one condition. */
export interface SymmetryScoredCondition {
	readonly training?: SymmetryConditionTraining
	readonly seen: SymmetryScoredSlice
	readonly unseen: SymmetryScoredSlice
	readonly seenByCue: Readonly<Record<string, SymmetryScoredSliceSummary>>
	readonly unseenByCue: Readonly<Record<string, SymmetryScoredSliceSummary>>
	readonly seenByDomain: Readonly<Record<string, SymmetryScoredSliceSummary>>
	readonly unseenByDomain: Readonly<Record<string, SymmetryScoredSliceSummary>>
}

/** Records SHA-256 digests and byte sizes for the local base model and `v3` adapters. */
export interface SymmetryArtifactDigestRecord {
	readonly baseBytes: number
	readonly baseDigest: string
	readonly directBytes: number
	readonly directDigest: string
	readonly thinkBytes: number
	readonly thinkDigest: string
	readonly shuffledThinkBytes: number
	readonly shuffledThinkDigest: string
	readonly v2DirectBytes?: number
	readonly v2DirectDigest?: string
}

/** Records independent self-audit verification for `v3`. */
export interface SymmetryAuditSummary {
	readonly ruling: 'STANDS' | 'STANDS WITH CAVEATS' | 'FAIL'
	readonly metricDiscrepancies: number
	readonly reasonMismatches: number
	readonly admittedAbstainCount: number
	readonly admittedAbstainViolations: number
	readonly bowSeenAccuracy: number
	readonly bowUnseenAccuracy: number
	readonly caveats: readonly string[]
}

/** Reports the pre-registered GO/FAIL ruling and check map for `v3`. */
export interface SymmetryRuling {
	readonly verdict: 'GO' | 'FAIL'
	readonly checks: Readonly<Record<string, boolean>>
	readonly failedChecks: readonly string[]
}

/** Captures one sample generated passage recorded in `studies/symmetry/results.json`. */
export interface SymmetrySampleParaphrase {
	readonly id: string
	readonly domain: ExtractionDomain
	readonly cue: SymmetryCueKind
	readonly isAbstain: boolean
	readonly passage: string
}

/** Carries the complete symmetric-template stress study report (`studies/symmetry/results.json`). */
export interface SymmetryStudyReport {
	readonly version: 3
	readonly timestamp: string
	readonly pageErrors: readonly string[]
	readonly packages: Readonly<Record<string, string>>
	readonly config: {
		readonly thinkLimit: number
		readonly directGenerationLimit: number
		readonly thinkGenerationLimit: number
		readonly contextLimit: number
		readonly trainLimit: number
		readonly trainSteps: number
		readonly warmupSteps: number
		readonly v2DirectIncluded: boolean
	}
	readonly thresholds: Readonly<Record<string, number | boolean>>
	readonly artifacts: SymmetryArtifactDigestRecord
	readonly corpusSummary: SymmetryCorpusSummary
	readonly sampleParaphrases: readonly SymmetrySampleParaphrase[]
	readonly evidence: ExtractionEvidenceSummary
	readonly conditions: Readonly<Record<string, SymmetryScoredCondition>>
	readonly ruling: SymmetryRuling
	readonly audit: SymmetryAuditSummary
}

/** Reports the deterministic offline verification summary for `studies/symmetry/`. */
export interface SymmetryVerifySummary {
	readonly corpusRows: number
	readonly reasonChecked: number
	readonly admittedAbstains: number
	readonly bowSeenAccuracy: number
	readonly bowUnseenAccuracy: number
	readonly metricDiffs: readonly string[]
	readonly evidenceControls: ExtractionEvidenceControlResult
}
