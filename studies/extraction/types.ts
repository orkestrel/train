import type { ProviderInterface } from '@orkestrel/agent'
import type { ContractInterface } from '@orkestrel/contract'
import type {
	AdapterTarget,
	Architecture,
	BackboneInterface,
	TokenizerInterface,
	WeightLayout,
} from '@orkestrel/infer'
import type { ReadNumber } from '@orkestrel/interpret'
import type { Subject } from '@orkestrel/reason'
import type { FinetuneRow, RowProvenance } from '@orkestrel/train'

/** Identifies domains included in adapter fine-tuning. */
export type ExtractionTrainDomain = 'berth' | 'loan' | 'lease'

/** Identifies zero-shot holdout domains excluded from adapter fine-tuning. */
export type ExtractionHoldoutDomain = 'shipment' | 'permit'

/** Names all five structured decision domains in the extraction study. */
export type ExtractionDomain = ExtractionTrainDomain | ExtractionHoldoutDomain

/** Names the phrasing regimes tested across explicit, implicit, and decoy passages. */
export type ExtractionCueKind = 'explicit' | 'implicit' | 'decoy'

/** Names the split membership assigned to each corpus passage. */
export type ExtractionSplit = 'train' | 'anchor' | 'seen' | 'unseen'

/** Names the deterministic verdict outcomes evaluated by `@orkestrel/reason`. */
export type ExtractionConclusion = 'met' | 'unmet' | 'abstain'

/** Names the eight experimental extraction and escalation conditions. */
export type ExtractionConditionName =
	| 'baseDirect'
	| 'baseThink'
	| 'explicitAdapter'
	| 'directAdapter'
	| 'thinkAdapter'
	| 'shuffledThink'
	| 'directThenThink'
	| 'baseThenThink'

/** Identifies the planted grounding test kind executed against `createAgent`. */
export type ExtractionPlantedFaultKind = 'ungrounded' | 'nonNullAbstain' | 'valid'

/** Scans UTF-8 passage text for structured numeric tokens through `@orkestrel/interpret`. */
export type ExtractionNumberScanner = (text: string) => readonly ReadNumber[]

/** Describes enum slot metadata for one extraction domain. */
export interface ExtractionEnumFieldSpec {
	readonly field: string
	readonly label: string
	readonly values: readonly string[]
}

/** Describes boolean slot metadata and stem matchers for one extraction domain. */
export interface ExtractionBooleanFieldSpec {
	readonly field: string
	readonly label: string
	readonly stems: readonly string[]
}

/** Captures domain metadata, slot units, and conclusion keys across all five domains. */
export interface ExtractionDomainSpec {
	readonly domain: ExtractionDomain
	readonly title: string
	readonly seenInTrain: boolean
	readonly numericFields: readonly string[]
	readonly numericLabels: Readonly<Record<string, string>>
	readonly numericUnits: Readonly<Record<string, string>>
	readonly enumField?: ExtractionEnumFieldSpec
	readonly booleanField: ExtractionBooleanFieldSpec
	readonly conclusionKey: string
}

/** Captures the typed JSON record admitted by `EXTRACTION_CONTRACTS[domain]`. */
export interface ExtractionRecord {
	readonly abstain: boolean
	readonly [key: string]: number | string | boolean | null | undefined
}

/** Re-exports `ContractInterface` association for domain extraction schemas. */
export type ExtractionDomainContract = ContractInterface<ExtractionRecord>

/** Configures paraphrase verification under `verifyExtractionParaphraseCandidate`. */
export interface ExtractionParaphraseVerifyInput {
	readonly domain: ExtractionDomain
	readonly candidateText: string
	readonly subject: Subject
	readonly isAbstain: boolean
	readonly cue: ExtractionCueKind
	readonly distractorValue?: number
	readonly conflictPair?: readonly [number, number]
	readonly scanTextNumbers: ExtractionNumberScanner
}

/** Reports deterministic paraphrase verification verdict and extracted numeric multiset. */
export interface ExtractionParaphraseVerifyResult {
	readonly ok: boolean
	readonly reasons: readonly string[]
	readonly extractedNumbers: readonly number[]
}

/** Reports exact, thirteen-word, and eight-word overlap counts between two passage sets. */
export interface ExtractionOverlapSummary {
	readonly exactCollisions: number
	readonly thirteenWordCollisions: number
	readonly eightWordCollisions: number
	readonly sampleCollisions: readonly string[]
}

/** Captures one generated passage and its deterministic ground truth across splits. */
export interface ExtractionCase {
	readonly id: string
	readonly split: ExtractionSplit
	readonly domain: ExtractionDomain
	readonly cue: ExtractionCueKind
	readonly isAbstain: boolean
	readonly expectedConclusion: ExtractionConclusion
	readonly subject: Subject
	readonly passage: string
	readonly distractorField?: string
	readonly distractorValue?: number
	readonly conflictField?: string
	readonly conflictPair?: readonly [number, number]
	readonly provenance: RowProvenance
}

/** Summarizes lexical cue counts verified across implicit and decoy strata. */
export interface ExtractionCueAudit {
	readonly implicitAbstainConflictCues: number
	readonly implicitAbstainSupersedeCues: number
	readonly decoyNormalConflictCues: number
	readonly decoyNormalTotal: number
	readonly decoyAbstainConflictCues: number
}

/** Summarizes corpus yields, rejections, n-gram isolation, and local provenance checks. */
export interface ExtractionCorpusSummary {
	readonly trainParaphraseAttempts: number
	readonly trainParaphraseAccepted: number
	readonly trainParaphraseYield: number
	readonly evalSeenAttempts: number
	readonly evalSeenAccepted: number
	readonly evalSeenYield: number
	readonly evalUnseenAttempts: number
	readonly evalUnseenAccepted: number
	readonly evalUnseenYield: number
	readonly cueAudit: ExtractionCueAudit
	readonly rejectionReasons: Readonly<Record<string, number>>
	readonly trainSeenOverlap: ExtractionOverlapSummary
	readonly trainUnseenOverlap: ExtractionOverlapSummary
	readonly anchorEvaluationOverlap: ExtractionOverlapSummary
	readonly provenancePassed: number
	readonly provenanceTotal: number
	readonly hostedMarkerCount: number
}

/** Stores the sealed cue-stress and think-trace corpus (`studies/extraction/corpus.json`). */
export interface ExtractionCorpusBundle {
	readonly mode: 'pilot' | 'full'
	readonly generatedAt: string
	readonly baseDigest: string
	readonly stats: ExtractionCorpusSummary
	readonly trainRows: readonly ExtractionCase[]
	readonly anchorRows: readonly ExtractionCase[]
	readonly seenRows: readonly ExtractionCase[]
	readonly unseenRows: readonly ExtractionCase[]
}

/** Summarizes fine-tuning telemetry for one WebGPU adapter fit. */
export interface ExtractionConditionTraining {
	readonly trainRows: number
	readonly heldCount: number
	readonly steps: number
	readonly maxRowTokens: number
	readonly adapterBytes: number
	readonly trainMs: number
	readonly meanStepMs?: number | null
	readonly meanAccumulateMs?: number | null
	readonly peakMemoryBytes?: number | null
	readonly firstLoss: number
	readonly lastLoss: number
}

/** Captures one evaluated trace recorded under a single model or adapter condition. */
export interface ExtractionScoredTrace {
	readonly id: string
	readonly domain: ExtractionDomain
	readonly cue: ExtractionCueKind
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

/** Summarizes selective accuracy at the model's unabstained operating point. */
export interface ExtractionSelectivePoint {
	readonly coveredCount: number
	readonly coverage: number
	readonly unabstainedFieldErrorRate: number
	readonly unabstainedVerdictErrorRate: number
}

/** Summarizes `<think>` closure behavior and token budget telemetry. */
export interface ExtractionThinkSummary {
	readonly nonEmptyCount: number
	readonly naturalCloseCount: number
	readonly naturalCloseRate: number
	readonly meanThinkTokens: number
}

/** Carries scored slice metrics without duplicate trace rows. */
export interface ExtractionScoredSliceSummary {
	readonly conditionName: ExtractionConditionName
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

/** Carries full slice metrics plus raw per-item evaluation traces. */
export interface ExtractionScoredSlice extends ExtractionScoredSliceSummary {
	readonly traces: readonly ExtractionScoredTrace[]
}

/** Aggregates full seen/unseen slices plus per-cue and per-domain breakdowns for one condition. */
export interface ExtractionScoredCondition {
	readonly training?: ExtractionConditionTraining
	readonly seen: ExtractionScoredSlice
	readonly unseen: ExtractionScoredSlice
	readonly seenByCue: Readonly<Record<string, ExtractionScoredSliceSummary>>
	readonly unseenByCue: Readonly<Record<string, ExtractionScoredSliceSummary>>
	readonly seenByDomain: Readonly<Record<string, ExtractionScoredSliceSummary>>
	readonly unseenByDomain: Readonly<Record<string, ExtractionScoredSliceSummary>>
}

/** Summarizes symbolic intake, interpret, and reason fast-path checks without LLM calls. */
export interface ExtractionSymbolicSummary {
	readonly structuredCount: number
	readonly structuredAdmittedCount: number
	readonly structuredAdmissionRate: number
	readonly structuredVerdictExactCount: number
	readonly structuredVerdictExactRate: number
	readonly structuredLLMCalls: number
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

/** Summarizes planted source-evidence rejections on ungrounded numbers and non-null abstains. */
export interface ExtractionEvidenceSummary {
	readonly ungroundedTestedCount: number
	readonly ungroundedRejectedCount: number
	readonly nonNullAbstainTestedCount: number
	readonly nonNullAbstainRejectedCount: number
	readonly testedCount: number
	readonly rejectedWithSchemaCount: number
	readonly rejectionRate: number
	readonly sampleFaults: readonly string[]
}

/** Reports deterministic offline CI replay of planted source-evidence controls. */
export interface ExtractionEvidenceControlResult {
	readonly ungroundedTestedCount: number
	readonly ungroundedRejectedCount: number
	readonly nonNullAbstainTestedCount: number
	readonly nonNullAbstainRejectedCount: number
	readonly validTestedCount: number
	readonly validAdmittedCount: number
}

/** Records SHA-256 digests and byte sizes for the local base model, adapters, and raw archives. */
export interface ExtractionArtifactDigestRecord {
	readonly baseBytes: number
	readonly baseDigest: string
	readonly rawCorpusBytes: number
	readonly rawCorpusDigest: string
	readonly rawReportBytes: number
	readonly rawReportDigest: string
	readonly directBytes: number
	readonly directDigest: string
	readonly thinkBytes: number
	readonly thinkDigest: string
	readonly shuffledThinkBytes: number
	readonly shuffledThinkDigest: string
	readonly explicitBytes: number
	readonly explicitDigest: string
}

/** Records independent falsification audit verification and explicit caveats. */
export interface ExtractionAuditSummary {
	readonly ruling: 'STANDS WITH CAVEATS' | 'STANDS' | 'FAIL'
	readonly metricDiscrepancies: number
	readonly reasonMismatches: number
	readonly admittedAbstainCount: number
	readonly admittedAbstainViolations: number
	readonly caveats: readonly string[]
}

/** Reports the pre-registered GO/FAIL ruling and check map. */
export interface ExtractionRuling {
	readonly verdict: 'GO' | 'FAIL'
	readonly mode: 'pilot' | 'full'
	readonly checks: Readonly<Record<string, boolean>>
	readonly failedChecks: readonly string[]
}

/** Captures one sample generated passage recorded in the study report. */
export interface ExtractionSampleParaphrase {
	readonly id: string
	readonly domain: ExtractionDomain
	readonly cue: ExtractionCueKind
	readonly isAbstain: boolean
	readonly passage: string
}

/** Carries the complete cue-stress and think-trace extraction report (`studies/extraction/results.json`). */
export interface ExtractionStudyReport {
	readonly version: 2
	readonly timestamp: string
	readonly mode: 'pilot' | 'full'
	readonly pageErrors: readonly string[]
	readonly packages: Readonly<Record<string, string>>
	readonly config: {
		readonly thinkLimit: number
		readonly directGenerationLimit: number
		readonly thinkGenerationLimit: number
		readonly trainSteps: number
		readonly warmupSteps: number
	}
	readonly thresholds: Readonly<Record<string, number | boolean>>
	readonly artifacts: ExtractionArtifactDigestRecord
	readonly corpusSummary: ExtractionCorpusSummary
	readonly sampleParaphrases: readonly ExtractionSampleParaphrase[]
	readonly symbolic: ExtractionSymbolicSummary
	readonly evidence: ExtractionEvidenceSummary
	readonly conditions: Readonly<Record<ExtractionConditionName, ExtractionScoredCondition>>
	readonly ruling: ExtractionRuling
	readonly audit: ExtractionAuditSummary
}

/** Holds cached WebGPU base weights, tokenizer, architecture, and active backbone in browser state. */
export interface ExtractionModelCache {
	readonly url: string
	readonly bytes: Uint8Array<ArrayBuffer>
	readonly digest: string
	readonly architecture: Architecture
	readonly tokenizer: TokenizerInterface
	readonly weights: WeightLayout
	readonly memory: WebAssembly.Memory
	readonly limit: number
	backbone: BackboneInterface | undefined
}

/** Captures mutable per-turn think-span telemetry emitted by `createExtractionBoundedThinkProvider`. */
export interface ExtractionThinkTelemetry {
	thinking: string
	thinkTokens: number
	hitThinkLimit: boolean
	truncated: boolean
}

/** Configures one WebGPU paraphrase generation task. */
export interface ExtractionParaphraseTask {
	readonly id: string
	readonly prompt: string
	readonly maxTokens: number
	readonly temperature: number
	readonly topK: number
	readonly seed: number
}

/** Configures a WebGPU paraphrase batch dispatched to `studies/extraction/browser.ts`. */
export interface ExtractionParaphraseRequest {
	readonly modelURL: string
	readonly limit: number
	readonly tasks: readonly ExtractionParaphraseTask[]
}

/** Reports one generated WebGPU paraphrase item. */
export interface ExtractionParaphraseItem {
	readonly id: string
	readonly text: string
	readonly tokens: number
	readonly ms: number
}

/** Returns WebGPU paraphrase batch items and pinned base model digest. */
export interface ExtractionParaphraseResponse {
	readonly base: string
	readonly items: readonly ExtractionParaphraseItem[]
}

/** Configures a WebGPU adapter fine-tuning run dispatched to `studies/extraction/browser.ts`. */
export interface ExtractionFineTuneRequest {
	readonly modelURL: string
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

/** Returns exported adapter bytes, telemetry, and loss history from WebGPU fine-tuning. */
export interface ExtractionFineTuneResponse {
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
export interface ExtractionInferenceTask {
	readonly id: string
	readonly domain: ExtractionDomain
	readonly passage: string
}

/** Configures a WebGPU direct or think-bounded agent extraction batch. */
export interface ExtractionInferenceRequest {
	readonly modelURL: string
	readonly adapterURL?: string
	readonly mode: 'direct' | 'think'
	readonly contextLimit: number
	readonly generationLimit: number
	readonly thinkLimit: number
	readonly tasks: readonly ExtractionInferenceTask[]
}

/** Reports one WebGPU agent extraction item including think telemetry. */
export interface ExtractionInferenceItem {
	readonly id: string
	readonly domain: ExtractionDomain
	readonly wallMs: number
	readonly thinking: string
	readonly thinkingChars: number
	readonly thinkTokens: number
	readonly hitThinkLimit: boolean
	readonly content: string
	readonly truncated: boolean
	readonly admitted: boolean
	readonly value?: ExtractionRecord
	readonly fault?: string
}

/** Returns WebGPU agent extraction outputs for a batch. */
export interface ExtractionInferenceResponse {
	readonly base: string
	readonly items: readonly ExtractionInferenceItem[]
}

/** Exposes the browser WebGPU study bridge on `globalThis`. */
export interface ExtractionBrowserBridge {
	readonly paraphraseBatch: (
		request: ExtractionParaphraseRequest,
	) => Promise<ExtractionParaphraseResponse>
	readonly fineTune: (request: ExtractionFineTuneRequest) => Promise<ExtractionFineTuneResponse>
	readonly evaluateBatch: (
		request: ExtractionInferenceRequest,
	) => Promise<ExtractionInferenceResponse>
	readonly clear: () => Promise<void>
}

/** Reports the deterministic offline verification summary for `studies/extraction/`. */
export interface ExtractionVerifySummary {
	readonly corpusRows: number
	readonly reasonChecked: number
	readonly admittedAbstains: number
	readonly metricDiffs: readonly string[]
	readonly evidenceControls: ExtractionEvidenceControlResult
}

/** Bundles the `@orkestrel/agent` check context with optional provider reference. */
export type ExtractionCheckProviderFactory = (id: string, reply: string) => ProviderInterface

/** Names the primitive value kind expected for an open-schema extraction field. */
export type ExtractionSchemaFieldKind = 'number' | 'enum' | 'boolean'

/** Describes one typed field parsed from an open-schema prompt header. */
export interface ExtractionOpenSchemaField {
	readonly name: string
	readonly kind: ExtractionSchemaFieldKind
	readonly enumValues?: readonly string[]
}

/** Names why the deterministic extraction typed product gate refused a candidate commit. */
export type ExtractionTypedGateRefusalReason =
	| 'invalid_json'
	| 'schema_shape'
	| 'ungrounded_number'
	| 'doc_conflict'
	| 'doc_mismatch'
	| 'check_contradiction'
	| 'legacy_gate'

/** Summarizes structural validation of an optional leading `Check:` reasoning line. */
export interface ExtractionCheckLineAnalysis {
	readonly present: boolean
	readonly validSyntax: boolean
	readonly isNone: boolean
	readonly key?: string
	readonly left?: string
	readonly right?: string
	readonly verdict?: 'same' | 'differ'
	readonly foreignKey: boolean
	readonly unequalSame: boolean
	readonly equalDiffer: boolean
	readonly valueMismatch: boolean
	readonly polarityMismatch: boolean
	readonly hasSafetyContradiction: boolean
	readonly hasAnyContradiction: boolean
}

/** Summarizes deterministic document-binding conflicts or commit mismatches. */
export interface ExtractionDocumentIntegrity {
	readonly hasConflict: boolean
	readonly hasMismatch: boolean
}

/** Reports deterministic open-schema typed product gate diagnostics without requiring gold labels. */
export interface ExtractionTypedGateOutcome {
	readonly validSchemaOutput: boolean
	readonly modelAbstained: boolean
	readonly refusedByGate: boolean
	readonly refusalReasons: readonly ExtractionTypedGateRefusalReason[]
	readonly checkAnalysis: ExtractionCheckLineAnalysis
	readonly integrity: ExtractionDocumentIntegrity
	readonly parsed?: Readonly<Record<string, unknown>>
}

/** Configures Stage-1 escalation and deterministic conflict corroboration for `createExtractionTypedGate`. */
export interface ExtractionTypedGateOptions {
	/** Zero-based stage index at/above which uncorroborated abstention returns terminal `'conflict'` (default: `0`). */
	readonly terminalAbstainStage?: number
	/** Optional explicit closed extraction domain when gating closed-schema prompts without a header marker. */
	readonly domain?: ExtractionDomain
	/** Optional external documents list for closed-schema multi-document conflict scans. */
	readonly documents?: readonly string[]
	/** Optional deterministic contradiction check for earlier stages returning `abstain: true`. */
	readonly confirmConflict?: (
		sourceText: string,
		candidate: Readonly<Record<string, unknown>>,
	) => boolean
}
