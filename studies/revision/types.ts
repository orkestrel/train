import type {
	Architecture,
	BackboneInterface,
	Digest,
	SamplerInterface,
	SchemaMaskInterface,
	TokenizerInterface,
	WeightLayout,
} from '@orkestrel/infer'
import type { MemoryClaimStatus, MemoryInterface } from '@orkestrel/memory'
import type { LogicalDefinition, ReasonInterface, Subject } from '@orkestrel/reason'
import type {
	BootstrapResult,
	FinetunerAdapterOptions,
	FinetuneRow,
	FinetunerLoopOptions,
	FinetunerOptimizerOptions,
	GroundedRecordResult,
	RowProvenance,
	ShortcutResult,
} from '@orkestrel/train'
import type {
	ExtractionDomain,
	ExtractionNumberScanner,
	ExtractionOverlapSummary,
} from '../extraction/index.ts'
import type { StudyDomainSpec } from '../records/types.ts'
import type {
	REVISION_ARMS,
	REVISION_CLAUSE_REASONS,
	REVISION_CURSOR_POSITIONS,
	REVISION_DISTRACTOR_CATEGORIES,
	REVISION_DRAW_CATEGORIES,
	REVISION_ESCALATION_TRIGGERS,
	REVISION_FAULTS,
	REVISION_OPERATIONS,
	REVISION_PERMUTATION_METRICS,
	REVISION_PHASES,
	REVISION_RELATIONS,
	REVISION_SPLITS,
	REVISION_TIERS,
	REVISION_VERDICTS,
} from './constants.ts'

/** Names the five numeric pair relations evaluated in the belief revision study (`v4`). */
export type RevisionRelation = (typeof REVISION_RELATIONS)[number]

/** Names the corpus split assigned to each document pair or skeleton. */
export type RevisionSplit = (typeof REVISION_SPLITS)[number]

/** Identifies whether a document occupies the opening (`A`) or paired (`B`) slot. */
export type RevisionRole = 'A' | 'B'

/** Names closed-loop domain verdict outcomes evaluated through `@orkestrel/reason`. */
export type RevisionVerdict = (typeof REVISION_VERDICTS)[number]

/** Names deterministic belief-store write operators derived from grounded numbers alone. */
export type RevisionOperation = (typeof REVISION_OPERATIONS)[number]

/** Names clause-level Gate 3B grounding rejection reasons. */
export type RevisionClauseReason = (typeof REVISION_CLAUSE_REASONS)[number]

/** Names deterministic triggers for per-document `dualEscalation` routing. */
export type RevisionEscalationTrigger = (typeof REVISION_ESCALATION_TRIGGERS)[number]

/** Names paired metrics evaluated by the cluster-level permutation test. */
export type RevisionPermutationMetric = (typeof REVISION_PERMUTATION_METRICS)[number]

/** Classifies error origins assigned offline by the scorer. */
export type RevisionFault = (typeof REVISION_FAULTS)[number]

/** Names the inline wire category assigned to one free draw. */
export type RevisionDrawCategory = (typeof REVISION_DRAW_CATEGORIES)[number]

/** Names the wire cursor position reached while decoding a draw. */
export type RevisionCursorPosition = (typeof REVISION_CURSOR_POSITIONS)[number]

/** Tracks the wire cursor position and the current field name when one is known. */
export interface RevisionCursor {
	readonly position: RevisionCursorPosition
	readonly field?: string
}

/** Pairs one draw category with the wire field it decided when one is known. */
export interface RevisionDrawClassification {
	readonly category: RevisionDrawCategory
	readonly field?: string
}

/** Names every experimental condition and control arm evaluated across `v4` and `v5`. */
export type RevisionArm = (typeof REVISION_ARMS)[number]

/** Names the document length tier of the `v5.3` length ladder. */
export type RevisionTier = (typeof REVISION_TIERS)[number]

/** Names the non-target numeric distractor categories injected into ladder documents. */
export type RevisionDistractorCategory = (typeof REVISION_DISTRACTOR_CATEGORIES)[number]

/** Names the execution scope for a study run (`smoke`, `pilot`, or `full`). */
export type RevisionPhase = (typeof REVISION_PHASES)[number]

/** Captures one generated passage document inside a multi-document pair. */
export interface RevisionDocument {
	readonly id: string
	readonly domain: ExtractionDomain
	readonly text: string
	readonly provenance: RowProvenance
}

/** Captures one unlabeled multi-document evaluation or training pair handed to extractors. */
export interface RevisionPair {
	readonly id: string
	readonly domain: ExtractionDomain
	readonly split: RevisionSplit
	readonly skeleton: string
	readonly decoy?: boolean
	readonly layout?: string
	readonly tier?: RevisionTier
	readonly first: RevisionDocument
	readonly second: RevisionDocument
}

/** Captures grounded numbers and normalized slot values parsed from one non-abstained document. */
export interface RevisionRecord {
	readonly serial: number
	readonly reference?: number
	readonly values: Readonly<Record<string, number | string | boolean>>
}

/** Records the true per-field repeating or conflicting pair check inside a document. */
export interface RevisionFieldCheck {
	readonly field: string
	readonly values: readonly [number, number]
}

/** Captures one non-target numeric distractor injected into a training or evaluation document. */
export interface RevisionDistractor {
	readonly category: RevisionDistractorCategory
	readonly value: number
	readonly text: string
}

/** Captures exact ground-truth numeric readings per domain slot for Template v3 trace generation. */
export interface RevisionDocumentObservation {
	readonly serial: number
	readonly reference?: number
	readonly slots: Readonly<Record<string, readonly number[]>>
	readonly check?: RevisionFieldCheck
	readonly ignored?: readonly RevisionDistractor[]
}

/** Holds offline ground truth read solely by scorers and never exposed to extractors. */
export interface RevisionGold {
	readonly pair: string
	readonly relation: RevisionRelation
	readonly verdict: RevisionVerdict
	readonly subject: Subject
	readonly first: RevisionRecord
	readonly second?: RevisionRecord
	readonly observations?: {
		readonly first: RevisionDocumentObservation
		readonly second: RevisionDocumentObservation
	}
}

/** Captures one single-document `@orkestrel/interpret` anchor retained inside training splits. */
export interface RevisionAnchor {
	readonly id: string
	readonly domain: ExtractionDomain
	readonly serial: number
	readonly verdict: RevisionVerdict
	readonly subject: Subject
	readonly text: string
	readonly provenance: RowProvenance
}

/** Captures the typed JSON payload emitted under `SchemaMask` and checked by `scanGroundedRecord`. */
export interface RevisionWire {
	readonly abstain: boolean
	readonly serial: number | null
	readonly reference: number | null
	readonly [key: string]: number | string | boolean | null | undefined
}

/** Records one `<think>` `Readings:` subbag or intra-slot multiplicity fault (Gate 3A). */
export interface RevisionTraceFault {
	readonly field: string
	readonly value: number
}

/** Records one clause-level distinct-number conflict or silent-drop fault (Gate 3B). */
export interface RevisionClauseFault {
	readonly reason: RevisionClauseReason
	readonly field?: string
	readonly values: readonly number[]
	readonly clause: string
}

/** Captures one label-bound numeric declaration scanned for duplicate-label conflict detection (Gate 3C). */
export interface RevisionDeclaration {
	readonly field: string
	readonly label: string
	readonly value: number
	readonly index: number
}

/** Records one Gate 3C same-label duplicate-declaration conflict inside a single document. */
export interface RevisionDuplicateFault {
	readonly field: string
	readonly label: string
	readonly values: readonly number[]
}

/** Summarizes combined Gate 3A, Gate 3B, and Gate 3C grounding faults for one document extraction. */
export interface RevisionGateResult {
	readonly trace: readonly RevisionTraceFault[]
	readonly clauses: readonly RevisionClauseFault[]
	readonly duplicates?: readonly RevisionDuplicateFault[]
}

/** Records one conditional log-probability margin and entropy sample at a free draw (recorded only when `width > 1`, so `margin` and `rival` are always present), with its rival token and inline wire classification. */
export interface RevisionDraw {
	readonly index: number
	readonly token: number
	readonly rival: number
	readonly margin: number
	readonly entropy: number
	readonly width: number
	readonly category?: RevisionDrawCategory
	readonly field?: string
}

/** Summarizes finite logit width, top-1 minus top-2 margin, runner-up token, and Shannon entropy for one step. */
export interface RevisionLogitStatistics {
	readonly width: number
	/** Holds the top-1 minus top-2 logit margin, or `undefined` when `width` is `1`. */
	readonly margin?: number
	readonly entropy: number
	/** Holds the runner-up token, or `undefined` when `width` is `1`. */
	readonly rival?: number
}

/** Extends `SamplerInterface` (`node_modules/@orkestrel/infer/dist/src/core/index.d.ts:31036`) with per-draw telemetry. */
export interface RevisionSamplerInterface extends SamplerInterface {
	readonly draws: readonly RevisionDraw[]
	clear(): void
}

/** Summarizes decision-token top-1 minus top-2 log-probability margin across an answer span. */
export interface RevisionMargin {
	readonly lead?: number
	readonly rest?: number
	readonly semantic?: number
	readonly mean: number
	readonly floor: number
}

/** Summarizes decision-token Shannon entropy (nats) across an answer span. */
export interface RevisionEntropy {
	readonly lead?: number
	readonly rest?: number
	readonly semantic?: number
	readonly mean: number
	readonly peak: number
}

/** Pairs calibrated answer-span margin and entropy summaries from post-`</think>` draws. */
export interface RevisionDrawAlignment {
	readonly margin: RevisionMargin
	readonly entropy: RevisionEntropy
}

/** Configures decision-draw alignment using exact close-draw offset or close token boundaries. */
export interface RevisionAlignmentOptions {
	readonly tokens?: readonly number[]
	readonly terminator?: number
	readonly offset?: number
	readonly closed?: boolean
	readonly ends?: ReadonlySet<number>
}

/** Summarizes `<think>` token budget and close state for one generation call. */
export interface RevisionThink {
	readonly tokens: number
	readonly closed: boolean
	readonly truncated: boolean
	readonly sample: string
}

/** Separates adapter swap duration from extraction, storage, and reasoning latencies (ms). */
export interface RevisionWall {
	readonly extraction: number
	readonly storage: number
	readonly reasoning: number
	readonly adaptation: number
}

/** Records parsed wire outcome and source-evidence grounding state for one document extraction. */
export interface RevisionParseResult {
	readonly record?: RevisionRecord
	readonly grounding: GroundedRecordResult
	readonly abstained: boolean
	readonly valid: boolean
}

/** Captures one raw model or oracle reply passed into closed-loop revision execution. */
export interface RevisionExtractResult {
	readonly raw: string
	readonly margin?: RevisionMargin
	readonly entropy?: RevisionEntropy
	readonly thought?: RevisionThink
	readonly wall?: number
}

/** Extracts one structured document response for a single pair role (`A` or `B`). */
export type RevisionExtractHandler = (
	document: RevisionDocument,
	role: RevisionRole,
	pair: RevisionPair,
) => Promise<RevisionExtractResult>

/** Extracts one joint response over concatenated documents for Arm 6 (`inPromptJoin` / `joinAdapter`). */
export type RevisionJoinHandler = (pair: RevisionPair) => Promise<RevisionExtractResult>

/** Configures execution of one pair through `executeRevisionPair`. */
export interface RevisionExecuteOptions {
	readonly pair: RevisionPair
	readonly memory: MemoryInterface
	readonly overwrite?: boolean
	readonly reason: ReasonInterface
	readonly definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>
	readonly scan: ExtractionNumberScanner
	readonly extract: RevisionExtractHandler
	readonly join?: RevisionJoinHandler
	readonly arm: RevisionArm
	readonly adaptation?: number
}

/** Configures sequential execution across a batch of pairs with fresh per-pair memory isolation. */
export interface RevisionBatchOptions {
	readonly pairs: readonly RevisionPair[]
	readonly create: () => MemoryInterface
	readonly overwrite?: boolean
	readonly reason: ReasonInterface
	readonly definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>
	readonly scan: ExtractionNumberScanner
	readonly extract: RevisionExtractHandler
	readonly join?: RevisionJoinHandler
	readonly arm: RevisionArm
	readonly adaptation?: number
}

/** Records one extraction step inside a closed-loop multi-document trace. */
export interface RevisionStep {
	readonly document: string
	readonly record?: RevisionRecord
	readonly grounding: GroundedRecordResult
	readonly gate?: RevisionGateResult
	readonly operation: RevisionOperation
	readonly margin: RevisionMargin
	readonly entropy: RevisionEntropy
	readonly thought: RevisionThink
	readonly raw: string
	readonly duration?: number
	readonly trigger?: RevisionEscalationTrigger
}

/** Records one evaluated case trace per arm for offline scoring and `M4` routing. */
export interface RevisionTrace {
	readonly pair: string
	readonly arm: RevisionArm
	readonly verdict: RevisionVerdict
	readonly steps: readonly RevisionStep[]
	readonly statuses: readonly MemoryClaimStatus[]
	readonly wall: RevisionWall
}

/** Captures offline accuracy, false-commit safety, and fault classification for one trace. */
export interface RevisionScore {
	readonly pair: string
	readonly arm: RevisionArm
	readonly correct: boolean
	readonly unsafe: boolean
	readonly fault?: RevisionFault
}

/** Captures paired exact McNemar, Holm-adjusted p-value, and clustered bootstrap interval. */
export interface RevisionMcNemar {
	readonly candidate: RevisionArm
	readonly baseline: RevisionArm
	readonly total: number
	readonly wins: number
	readonly losses: number
	readonly probability: number
	readonly adjusted: number
	readonly significant: boolean
	readonly bootstrap: BootstrapResult
}

/** Holds within-split 50/50 split-half number-blind lexical shortcut checks across all four regimes. */
export interface RevisionLocalAudit {
	readonly single: ShortcutResult
	readonly pair: ShortcutResult
	readonly contrast: ShortcutResult
	readonly polarity: ShortcutResult
}

/** Summarizes lexical shortcut, overlap, provenance, and hosted-marker checks across splits. */
export interface RevisionAudit {
	readonly single: ShortcutResult
	readonly pair: ShortcutResult
	readonly reverse: ShortcutResult
	readonly contrast: ShortcutResult
	readonly polarity: ShortcutResult
	readonly local: RevisionLocalAudit
	readonly dev: ExtractionOverlapSummary
	readonly seen: ExtractionOverlapSummary
	readonly unseen: ExtractionOverlapSummary
	readonly narrow: ExtractionOverlapSummary
	readonly partition: ExtractionOverlapSummary
	readonly digests: Readonly<Record<RevisionSplit, Digest>>
	readonly provenance: { readonly passed: number; readonly total: number }
	/** Counts prohibited hosted-model marker hits across all generated corpus texts (must be `0`). */
	readonly markers: number
}

/** Configures split-disjoint corpus rendering for one revision study document. */
export interface RevisionDocumentInput {
	readonly id: string
	readonly domain: ExtractionDomain
	readonly split: RevisionSplit
	readonly role: RevisionRole
	readonly template: number
	readonly serial: number
	readonly reference: number
	readonly values: Readonly<Record<string, number | string | boolean>>
	readonly field?: string
	readonly check?: number
	readonly variant?: number
}

/** Configures seeded generation of the sealed `v4` corpus without factory imports in `helpers.ts`. */
export interface RevisionCorpusOptions {
	readonly seed?: number
	readonly reason: ReasonInterface
	readonly definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>
	readonly specs: ReadonlyMap<ExtractionDomain, StudyDomainSpec>
}

/** Bundles Option A provenance-verified SFT row corpora across all fine-tuned arms. */
export interface RevisionFinetuneSet {
	readonly direct: readonly FinetuneRow[]
	readonly think: readonly FinetuneRow[]
	readonly dual: readonly FinetuneRow[]
	readonly join: readonly FinetuneRow[]
	readonly shuffled: readonly FinetuneRow[]
}

/** Bundles replayed escalation traces beside pair and per-document escalated identifiers. */
export interface RevisionReplayResult {
	readonly traces: readonly RevisionTrace[]
	readonly escalated: readonly string[]
	readonly documents: readonly string[]
}

/** Declares per-split and per-domain pair counts used by `buildRevisionSkeletonCorpus`. */
export interface RevisionQuota {
	readonly corroborated: number
	readonly extended: number
	readonly revised: number
	readonly contested: number
	readonly ambiguous: number
}

/** Stores the sealed multi-document corpus, anchors, audits, and offline gold labels (`v5`). */
export interface RevisionBundle {
	readonly version: 5
	readonly seed: number
	readonly audit: RevisionAudit
	readonly train: readonly RevisionPair[]
	readonly dev: readonly RevisionPair[]
	readonly seen: readonly RevisionPair[]
	readonly unseen: readonly RevisionPair[]
	readonly narrow: readonly RevisionPair[]
	readonly anchors: readonly RevisionAnchor[]
	readonly gold: readonly RevisionGold[]
}

/** Names the browser inference execution regime (`direct` or bounded `think`). */
export type RevisionInferenceMode = 'direct' | 'think'

/** Groups context window, completion ceiling, and bounded reasoning token budgets. */
export interface RevisionInferenceBudget {
	readonly context: number
	readonly completion: number
	readonly thought: number
}

/** Configures one WebGPU constrained extraction task in the browser worker. */
export interface RevisionInferenceTask {
	readonly id: string
	readonly domain: ExtractionDomain
	readonly prompt: string
	readonly text: string
}

/** Configures a WebGPU direct or think-bounded extraction batch in Chromium. */
export interface RevisionInferenceRequest {
	readonly model: string
	readonly adapter?: string
	readonly cached?: boolean
	readonly mode: RevisionInferenceMode
	readonly budget: RevisionInferenceBudget
	readonly tasks: readonly RevisionInferenceTask[]
}

/** Pairs one evaluated task identifier with its extracted browser result and calibration telemetry. */
export interface RevisionExtraction {
	readonly id: string
	readonly result: RevisionExtractResult
}

/** Returns WebGPU extraction completions, base digest, adapter swap duration, and cache signature. */
export interface RevisionInferenceResponse {
	readonly digest: string
	readonly signature?: string
	readonly adaptation: number
	readonly extractions: readonly RevisionExtraction[]
}

/** Configures one full WebGPU LoRA fine-tuning job in Chromium using shipped trainer plans. */
export interface RevisionFinetuneRequest {
	readonly model: string
	readonly rows: readonly FinetuneRow[]
	readonly validation?: readonly FinetuneRow[]
	readonly adapter: FinetunerAdapterOptions
	readonly optimizer: FinetunerOptimizerOptions
	readonly loop: FinetunerLoopOptions
}

/** Groups initial, final, and validation-split fine-tuning loss metrics. */
export interface RevisionFinetuneLoss {
	readonly initial: number
	readonly final: number
	readonly validation: readonly number[]
}

/** Returns base64-encoded adapter GGUF bytes, dataset digest, and WebGPU fine-tuning metrics. */
export interface RevisionFinetuneResponse {
	readonly digest: string
	readonly dataset: Digest
	readonly encoded: string
	readonly duration: number
	readonly cadence?: number
	readonly loss: RevisionFinetuneLoss
	readonly tokens: number
}

/** Holds resident WebAssembly weights, tokenizer, architecture, and optional active backbone. */
export interface RevisionModelCache {
	readonly url: string
	readonly bytes: Uint8Array
	readonly digest: string
	readonly architecture: Architecture
	readonly tokenizer: TokenizerInterface
	readonly weights: WeightLayout
	readonly memory: WebAssembly.Memory
	readonly limit: number
	readonly backbone?: BackboneInterface
	readonly masks: ReadonlyMap<ExtractionDomain, SchemaMaskInterface>
}

/** Exposes browser-side WebGPU fine-tuning and inference methods on `globalThis`. */
export interface RevisionBrowserBridgeInterface {
	finetune(request: RevisionFinetuneRequest): Promise<RevisionFinetuneResponse>
	evaluate(request: RevisionInferenceRequest): Promise<RevisionInferenceResponse>
	clear(): Promise<void>
}

/** Summarizes closed-loop counts, unsafe commits, fault breakdown, and latency per arm. */
export interface RevisionArmSummary {
	readonly arm: RevisionArm
	readonly total: number
	readonly correct: number
	readonly unsafe: number
	readonly faults: Readonly<Record<RevisionFault, number>>
	readonly extraction: number
	readonly adaptation: number
}

/** Measures agreement between slots logged in `<think>` traces and emitted JSON slots. */
export interface RevisionTraceConsistency {
	readonly verifiedSlots: number
	readonly mismatchedSlots: number
	readonly mismatchRate: number
}

/** Captures one cluster-level sign-flip permutation test result. */
export interface RevisionPermutationResult {
	/** Names the candidate arm; tightened to required in Wave 2 alongside three-way permutation builders. */
	readonly candidate?: RevisionArm
	/** Names the baseline arm; tightened to required in Wave 2 alongside three-way permutation builders. */
	readonly baseline?: RevisionArm
	readonly metric: RevisionPermutationMetric
	readonly clusters: number
	readonly observed: number
	readonly probability: number
	readonly draws: number
}

/** Summarizes one pairwise comparison metric (`candidate`, `baseline`, and precomputed report `delta`/`ratio`). */
export interface RevisionMetricDelta {
	readonly candidate: number
	readonly baseline: number
	readonly delta: number
	readonly ratio?: number
	readonly probability?: number
}

/** Groups the four paired metric deltas of one default-promotion comparison. */
export interface RevisionDefaultMatchup {
	readonly accuracy: RevisionMetricDelta
	readonly unsafe: RevisionMetricDelta
	readonly latency: RevisionMetricDelta
	readonly cost: RevisionMetricDelta
}

/** Captures the pre-registered default-mode promotion verdict across active dual arms. */
export interface RevisionDefaultDecision {
	readonly passed: boolean
	/** Holds legacy accuracy delta until Wave 2 switches `decideRevisionDefaultArm` to three-way `matchups`. */
	readonly accuracy?: RevisionMetricDelta
	/** Holds legacy unsafe delta until Wave 2 switches `decideRevisionDefaultArm` to three-way `matchups`. */
	readonly unsafe?: RevisionMetricDelta
	/** Holds legacy latency delta until Wave 2 switches `decideRevisionDefaultArm` to three-way `matchups`. */
	readonly latency?: RevisionMetricDelta
	/** Holds legacy cost delta until Wave 2 switches `decideRevisionDefaultArm` to three-way `matchups`. */
	readonly cost?: RevisionMetricDelta
	/** Names the selected default arm; tightened to required in Wave 2 alongside `matchups`. */
	readonly selected?: RevisionArm
	/** Holds per-arm comparisons of the selected arm against each other arm evaluated; tightened to required in Wave 2. */
	readonly matchups?: Partial<Readonly<Record<RevisionArm, RevisionDefaultMatchup>>>
}

/** Pairs direct-mode and think-mode trace lists for selective escalation or calibration. */
export interface RevisionTracePair {
	readonly direct: readonly RevisionTrace[]
	readonly think: readonly RevisionTrace[]
}

/** Configures live per-document selective escalation across paired direct and think traces. */
export interface RevisionEscalationOptions {
	readonly pairs: readonly RevisionPair[]
	readonly traces: RevisionTracePair
	readonly threshold: number
	readonly create: () => MemoryInterface
	readonly reason: ReasonInterface
	readonly definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>
	readonly scan: ExtractionNumberScanner
	readonly arm?: RevisionArm
	readonly semantic?: boolean
	/** Lists enabled escalation triggers (defaults to calibrated `v5` triggers when omitted). */
	readonly triggers?: readonly RevisionEscalationTrigger[]
}

/** Configures `dev` margin-floor calibration for per-document escalation. */
export interface RevisionThresholdOptions {
	readonly pairs: readonly RevisionPair[]
	readonly traces: RevisionTracePair
	readonly gold: readonly RevisionGold[]
	readonly create: () => MemoryInterface
	readonly reason: ReasonInterface
	readonly definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>
	readonly scan: ExtractionNumberScanner
	readonly semantic?: boolean
	/** Lists enabled escalation triggers while candidate thresholds are replayed. */
	readonly triggers?: readonly RevisionEscalationTrigger[]
}

/** Configures the pre-registered three-way default-mode promotion rule. */
export interface RevisionDecisionOptions {
	readonly arms: Partial<Readonly<Record<RevisionArm, RevisionArmSummary>>>
	/** Holds the count of abstain-gold pairs evaluated across the shared corpus. */
	readonly abstentions: number
	readonly permutations: readonly RevisionPermutationResult[]
}

/** Captures the sealed or smoke WebGPU experiment report across evaluated arms and comparisons. */
export interface RevisionReport {
	readonly version: 5
	readonly phase: RevisionPhase
	readonly timestamp: string
	readonly digest: string
	readonly seed: number
	readonly threshold: number
	readonly arms: Partial<Readonly<Record<RevisionArm, RevisionArmSummary>>>
	readonly splits?: Partial<
		Readonly<
			Record<
				Extract<RevisionSplit, 'seen' | 'unseen'>,
				Partial<Readonly<Record<RevisionArm, RevisionArmSummary>>>
			>
		>
	>
	readonly comparisons: readonly RevisionMcNemar[]
	readonly safety?: readonly RevisionMcNemar[]
	readonly permutations?: readonly RevisionPermutationResult[]
	readonly decision?: RevisionDefaultDecision
	readonly traces: Partial<Readonly<Record<RevisionArm, readonly RevisionTrace[]>>>
}
