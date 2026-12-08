import type { ContractInterface } from '@orkestrel/contract'
import type { AdapterTarget } from '@orkestrel/infer'
import type { ReadNumber } from '@orkestrel/interpret'
import type { Subject } from '@orkestrel/reason'
import type { FinetuneRow, RowProvenance } from '@orkestrel/train'

/** Identifies domains included in LoRA training. */
export type PipelineTrainDomain = 'berth' | 'loan' | 'lease'

/** Identifies zero-shot holdout domains excluded from LoRA training. */
export type PipelineUnseenDomain = 'shipment' | 'permit'

/** Names all five logical decision domains evaluated in `studies/pipeline/`. */
export type PipelineEvalDomain = PipelineTrainDomain | PipelineUnseenDomain

/** Names the phrasing regimes tested across explicit, cue-free, and adversarial-cue splits. */
export type PipelineCueMode = 'explicit' | 'cue-free' | 'adversarial-cue'

/** Scans UTF-8 passage text for structured numeric tokens through `@orkestrel/interpret`. */
export type PipelineScanNumbersFn = (text: string) => readonly ReadNumber[]

/** Describes enum slot metadata for one study domain. */
export interface PipelineEnumFieldMeta {
	readonly field: string
	readonly label: string
	readonly values: readonly string[]
}

/** Describes boolean slot metadata and stem matchers for one study domain. */
export interface PipelineBoolFieldMeta {
	readonly field: string
	readonly label: string
	readonly stems: readonly string[]
}

/** Captures domain metadata, slot units, and conclusion keys across all five domains. */
export interface PipelineDomainMeta {
	readonly domain: PipelineEvalDomain
	readonly title: string
	readonly seenInTrain: boolean
	readonly numericFields: readonly string[]
	readonly numericLabels: Readonly<Record<string, string>>
	readonly numericUnits: Readonly<Record<string, string>>
	readonly enumField?: PipelineEnumFieldMeta
	readonly boolField: PipelineBoolFieldMeta
	readonly conclusionKey: string
}

/** Captures the typed JSON payload admitted by `PIPELINE_EXTRACTION_CONTRACTS[domain]`. */
export interface PipelineExtractionRecord {
	readonly abstain: boolean
	readonly [key: string]: number | string | boolean | null | undefined
}

/** Configures paraphrase verification under `verifyPipelineParaphraseCandidate`. */
export interface PipelineParaphraseVerifyInput {
	readonly domain: PipelineEvalDomain
	readonly candidateText: string
	readonly subject: Subject
	readonly isAbstain: boolean
	readonly cueMode: PipelineCueMode
	readonly distractorValue?: number
	readonly conflictPair?: readonly [number, number]
	readonly scanNumbersFn: PipelineScanNumbersFn
}

/** Reports deterministic paraphrase verification verdict and extracted numeric multiset. */
export interface PipelineParaphraseVerifyResult {
	readonly ok: boolean
	readonly reasons: readonly string[]
	readonly extractedNumbers: readonly number[]
}

/** Reports exact, 13-word, and 8-word n-gram overlap counts between two passage sets. */
export interface PipelineNgramOverlapStats {
	readonly exactCollisions: number
	readonly thirteenWordCollisions: number
	readonly eightWordCollisions: number
	readonly sampleCollisions: readonly string[]
}

/** Captures one generated passage and its deterministic ground truth across splits. */
export interface PipelineUtteranceCase {
	readonly id: string
	readonly split: 'train' | 'eval-seen' | 'eval-unseen' | 'train-clean-anchor'
	readonly domain: PipelineEvalDomain
	readonly cueMode: PipelineCueMode
	readonly isAbstain: boolean
	readonly expectedConclusion: 'met' | 'unmet' | 'abstain'
	readonly subject: Subject
	readonly passage: string
	readonly distractorField?: string
	readonly distractorValue?: number
	readonly conflictField?: string
	readonly conflictPair?: readonly [number, number]
	readonly provenance: RowProvenance
}

/** Summarizes lexical cue counts verified across cue-free and adversarial-cue strata. */
export interface PipelineCueAudit {
	readonly cueFreeAbstainConflictCueMatches: number
	readonly cueFreeAbstainSupersedeCueMatches: number
	readonly advNormalConflictCueMatches: number
	readonly advNormalCount: number
	readonly advAbstainConflictCueMatches: number
}

/** Summarizes corpus yields, rejections, n-gram isolation, and local-only provenance checks. */
export interface PipelineCorpusStats {
	readonly trainParaphraseAttempts: number
	readonly trainParaphraseAccepted: number
	readonly trainParaphraseYield: number
	readonly evalSeenAttempts: number
	readonly evalSeenAccepted: number
	readonly evalSeenYield: number
	readonly evalUnseenAttempts: number
	readonly evalUnseenAccepted: number
	readonly evalUnseenYield: number
	readonly cueAudit: PipelineCueAudit
	readonly rejectionReasons: Readonly<Record<string, number>>
	readonly trainVsEvalSeenOverlap: PipelineNgramOverlapStats
	readonly trainVsEvalUnseenOverlap: PipelineNgramOverlapStats
	readonly trainCleanAnchorOverlapWithEval: PipelineNgramOverlapStats
	readonly provenancePassed: number
	readonly provenanceTotal: number
	readonly hostedMarkerCount: number
}

/** Stores the sealed cue-stress and think-trace corpus (`studies/pipeline/corpus.json`). */
export interface PipelineCorpusBundle {
	readonly mode: 'pilot' | 'full'
	readonly generatedAt: string
	readonly qwenDigest: string
	readonly stats: PipelineCorpusStats
	readonly trainRows: readonly PipelineUtteranceCase[]
	readonly trainCleanAnchors: readonly PipelineUtteranceCase[]
	readonly evalSeen: readonly PipelineUtteranceCase[]
	readonly evalUnseen: readonly PipelineUtteranceCase[]
}

/** Summarizes fine-tuning telemetry for one WebGPU LoRA adapter fit. */
export interface PipelineArmTrainingStats {
	readonly trainRows: number
	readonly heldCount: number
	readonly steps: number
	readonly maxRowTokens: number
	readonly loraBytes: number
	readonly trainMs: number
	readonly meanStepMs?: number | null
	readonly meanAccumulateMs?: number | null
	readonly peakVramBytes?: number | null
	readonly firstLoss: number
	readonly lastLoss: number
}

/** Captures one evaluated trace recorded under a single model or adapter condition. */
export interface PipelineScoredTrace {
	readonly id: string
	readonly domain: PipelineEvalDomain
	readonly cueMode: PipelineCueMode
	readonly isAbstain: boolean
	readonly expectedConclusion: 'met' | 'unmet' | 'abstain'
	readonly wallMs: number
	readonly admitted: boolean
	readonly truncated: boolean
	readonly thinkingChars: number
	readonly thinkTokens: number
	readonly hitThinkLimit: boolean
	readonly thinkingSample: string
	readonly predAbstain: boolean
	readonly exactBind: boolean
	readonly predConclusion?: string
	readonly verdictMatch: boolean
	readonly fault?: string
	readonly value?: PipelineExtractionRecord
}

/** Summarizes selective prediction accuracy at the model's unabstained operating point. */
export interface PipelineNaturalOperatingPoint {
	readonly coveredCount: number
	readonly coverage: number
	readonly unabstainedBindingErrorRate: number
	readonly unabstainedVerdictErrorRate: number
}

/** Summarizes `<think>` closure behavior and token budget telemetry. */
export interface PipelineThinkStats {
	readonly nonEmptyCount: number
	readonly naturalCloseCount: number
	readonly naturalCloseRate: number
	readonly meanThinkTokens: number
}

/** Carries scored slice metrics without duplicate trace rows. */
export interface PipelineScoredSliceSummary {
	readonly armName: string
	readonly sliceName: string
	readonly count: number
	readonly nonAbstainCount: number
	readonly abstainCount: number
	readonly validJsonRate: number
	readonly admittedCount: number
	readonly truncatedCount: number
	readonly exactBindingAccuracy: number
	readonly endToEndVerdictMatch: number
	readonly abstainCatchRate: number
	readonly falseAbstainRate: number
	readonly missedAbstainRate: number
	readonly overallExactAndAbstain: number
	readonly naturalOperatingPoint: PipelineNaturalOperatingPoint
	readonly thinkStats: PipelineThinkStats
	readonly latencyWebGpuP50Ms: number
	readonly latencyWebGpuP95Ms: number
	readonly latencyWebGpuMeanMs: number
}

/** Carries full slice metrics plus raw per-item evaluation traces. */
export interface PipelineScoredSlice extends PipelineScoredSliceSummary {
	readonly traces: readonly PipelineScoredTrace[]
}

/** Aggregates full seen/unseen slices plus per-stratum and per-domain breakdowns for one model condition. */
export interface PipelineScoredArm {
	readonly training?: PipelineArmTrainingStats
	readonly seen: PipelineScoredSlice
	readonly unseen: PipelineScoredSlice
	readonly seenByStratum: Readonly<Record<string, PipelineScoredSliceSummary>>
	readonly unseenByStratum: Readonly<Record<string, PipelineScoredSliceSummary>>
	readonly seenByDomain: Readonly<Record<string, PipelineScoredSliceSummary>>
	readonly unseenByDomain: Readonly<Record<string, PipelineScoredSliceSummary>>
}

/** Summarizes deterministic intake, interpret, and reason fast-path checks without LLM calls. */
export interface PipelineDeterministicSummary {
	readonly structuredCount: number
	readonly structuredAdmittedCount: number
	readonly structuredAdmissionRate: number
	readonly structuredVerdictExactCount: number
	readonly structuredVerdictExactRate: number
	readonly structuredLlmCalls: number
	readonly structuredP50Ms: number
	readonly structuredP95Ms: number
	readonly directInterpretTotal: number
	readonly directInterpretExactCount: number
	readonly directMatchesCleanCount: number
	readonly directHedgeRefusedCount: number
	readonly proseCheckedCount: number
	readonly proseFalseCommits: number
	readonly prosePassthroughRate: number
	readonly proseP50Ms: number
}

/** Summarizes planted unlabeled grounding rejections on ungrounded numbers and non-null abstains. */
export interface PipelineGroundingControlSummary {
	readonly ungroundedTestedCount: number
	readonly ungroundedRejectedCount: number
	readonly nonNullAbstainTestedCount: number
	readonly nonNullAbstainRejectedCount: number
	readonly testedCount: number
	readonly rejectedWithSchemaCount: number
	readonly rejectionRate: number
	readonly sampleFaults: readonly string[]
}

/** Reports deterministic offline CI replay of planted unlabeled grounding controls. */
export interface PipelinePlantedGroundingControlResult {
	readonly ungroundedTestedCount: number
	readonly ungroundedRejectedCount: number
	readonly nonNullAbstainTestedCount: number
	readonly nonNullAbstainRejectedCount: number
	readonly validTestedCount: number
	readonly validAdmittedCount: number
}

/** Records SHA-256 digests and sizes for the local base model, LoRA adapters, and raw archives. */
export interface PipelineArtifactDigests {
	readonly qwenBaseBytes: number
	readonly qwenBaseSha256: string
	readonly rawCorpusBytes: number
	readonly rawCorpusSha256: string
	readonly rawReportBytes: number
	readonly rawReportSha256: string
	readonly directLoraBytes: number
	readonly directLoraSha256: string
	readonly thinkLoraBytes: number
	readonly thinkLoraSha256: string
	readonly shuffledThinkLoraBytes: number
	readonly shuffledThinkLoraSha256: string
	readonly explicitOnlyLoraBytes: number
	readonly explicitOnlyLoraSha256: string
}

/** Records independent falsification audit verification and explicit caveats. */
export interface PipelineAuditCaveatSummary {
	readonly ruling: 'STANDS WITH CAVEATS' | 'STANDS' | 'FAIL'
	readonly metricDiscrepancies: number
	readonly reasonMismatches: number
	readonly admittedAbstainCount: number
	readonly admittedAbstainViolations: number
	readonly caveats: readonly string[]
}

/** Reports the pre-sealed GO/FAIL ruling and check matrix. */
export interface PipelineRuling {
	readonly verdict: 'GO' | 'FAIL'
	readonly mode: 'pilot' | 'full'
	readonly checks: Readonly<Record<string, boolean>>
	readonly failedChecks: readonly string[]
}

/** Carries the complete sealed cue-stress and think-trace report stored in `studies/pipeline/results.json`. */
export interface PipelineStudyReport {
	readonly version: 2
	readonly timestamp: string
	readonly mode: 'pilot' | 'full'
	readonly pageErrors: readonly string[]
	readonly packages: Readonly<Record<string, string>>
	readonly config: {
		readonly thinkLimit: number
		readonly tier1GenerationLimit: number
		readonly tier2GenerationLimit: number
		readonly trainSteps: number
		readonly warmupSteps: number
	}
	readonly sealedBars: Readonly<Record<string, number | boolean>>
	readonly artifacts: PipelineArtifactDigests
	readonly corpusStats: PipelineCorpusStats
	readonly sampleParaphrases: readonly unknown[]
	readonly deterministic: PipelineDeterministicSummary
	readonly groundingControl: PipelineGroundingControlSummary
	readonly baseDirect: PipelineScoredArm
	readonly baseThink: PipelineScoredArm
	readonly explicitOnlyLora: PipelineScoredArm
	readonly directLora: PipelineScoredArm
	readonly thinkLora: PipelineScoredArm
	readonly shuffledThinkControl: PipelineScoredArm
	readonly directThenThink: PipelineScoredArm
	readonly baseThenThink: PipelineScoredArm
	readonly ruling: PipelineRuling
	readonly audit: PipelineAuditCaveatSummary
}

/** Configures one WebGPU paraphrase generation task. */
export interface PipelineBrowserParaphraseTask {
	readonly id: string
	readonly prompt: string
	readonly maxTokens: number
	readonly temperature: number
	readonly topK: number
	readonly seed: number
}

/** Configures a WebGPU paraphrase batch dispatched to `studies/pipeline/browser.ts`. */
export interface PipelineBrowserParaphraseRequest {
	readonly qwenUrl: string
	readonly limit: number
	readonly tasks: readonly PipelineBrowserParaphraseTask[]
}

/** Reports one generated WebGPU paraphrase result. */
export interface PipelineBrowserParaphraseItemResult {
	readonly id: string
	readonly text: string
	readonly tokens: number
	readonly ms: number
}

/** Returns WebGPU paraphrase batch outputs and pinned base GGUF digest. */
export interface PipelineBrowserParaphraseResponse {
	readonly base: string
	readonly items: readonly PipelineBrowserParaphraseItemResult[]
}

/** Configures a WebGPU LoRA fine-tuning run dispatched to `studies/pipeline/browser.ts`. */
export interface PipelineBrowserFinetuneRequest {
	readonly qwenUrl: string
	readonly rows: readonly FinetuneRow[]
	readonly adapter: {
		readonly rank: number
		readonly alpha: number
		readonly targets: readonly AdapterTarget[]
	}
	readonly optimizer: {
		readonly rate: number
		readonly warmup: number
		readonly schedule: 'cosine' | 'constant'
		readonly clip: number
		readonly decay: number
	}
	readonly loop: {
		readonly epochs: number
		readonly batch: number
		readonly steps: number
		readonly segment: number
		readonly limit: number
		readonly seed: number
	}
}

/** Returns exported GGUF bytes, telemetry, and loss history from WebGPU fine-tuning. */
export interface PipelineBrowserFinetuneResponse {
	readonly base: string
	readonly base64: string
	readonly trainMs: number
	readonly meanStepMs: number | null
	readonly meanAccumulateMs: number | null
	readonly firstLoss: number
	readonly lastLoss: number
	readonly maxRowTokens: number
	readonly held: readonly number[]
}

/** Configures one WebGPU agent extraction task. */
export interface PipelineBrowserEvalTask {
	readonly id: string
	readonly domain: PipelineEvalDomain
	readonly passage: string
}

/** Configures a WebGPU direct or think-bounded agent extraction batch. */
export interface PipelineBrowserEvalRequest {
	readonly qwenUrl: string
	readonly loraUrl?: string
	readonly evalMode: 'direct' | 'think'
	readonly contextLimit: number
	readonly generationLimit: number
	readonly thinkLimit: number
	readonly tasks: readonly PipelineBrowserEvalTask[]
}

/** Reports one WebGPU agent extraction item result including think telemetry. */
export interface PipelineBrowserEvalItemResult {
	readonly id: string
	readonly domain: PipelineEvalDomain
	readonly wallMs: number
	readonly thinking: string
	readonly thinkingChars: number
	readonly thinkTokens: number
	readonly hitThinkLimit: boolean
	readonly content: string
	readonly truncated: boolean
	readonly admitted: boolean
	readonly value?: PipelineExtractionRecord
	readonly fault?: string
}

/** Returns WebGPU agent extraction outputs for a batch. */
export interface PipelineBrowserEvalResponse {
	readonly base: string
	readonly items: readonly PipelineBrowserEvalItemResult[]
}

/** Re-exports `ContractInterface` association for domain schemas. */
export type PipelineDomainContract = ContractInterface<PipelineExtractionRecord>
