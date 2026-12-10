import type { FieldPath, JSONValue } from '@orkestrel/contract'
import type {
	Architecture,
	BackboneInterface,
	SamplerInterface,
	TokenizerInterface,
	WeightLayout,
} from '@orkestrel/infer'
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
	REVISION_FAULTS,
	REVISION_OPERATIONS,
	REVISION_PHASES,
	REVISION_RELATIONS,
	REVISION_SPLITS,
	REVISION_STATUSES,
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

/** Names stored claim lifecycle statuses aligned with `@orkestrel/memory@0.0.3`. */
export type RevisionStatus = (typeof REVISION_STATUSES)[number]

/** Classifies error origins assigned offline by the scorer for `D-MECH-20`. */
export type RevisionFault = (typeof REVISION_FAULTS)[number]

/** Names every experimental condition and control arm evaluated in `v4`. */
export type RevisionArm = (typeof REVISION_ARMS)[number]

/** Names the execution scope for a `v4` study run (`smoke`, `pilot`, or `full`). */
export type RevisionPhase = (typeof REVISION_PHASES)[number]

/** Configures construction of `RevisionStore` and `createRevisionStore`. */
export interface RevisionStoreOptions {
	readonly overwrite?: boolean
}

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
	readonly first: RevisionDocument
	readonly second: RevisionDocument
}

/** Captures grounded numbers and normalized slot values parsed from one non-abstained document. */
export interface RevisionRecord {
	readonly serial: number
	readonly reference?: number
	readonly values: Readonly<Record<string, number | string | boolean>>
}

/** Holds offline ground truth read solely by scorers and never exposed to extractors. */
export interface RevisionGold {
	readonly pair: string
	readonly relation: RevisionRelation
	readonly verdict: RevisionVerdict
	readonly subject: Subject
	readonly first: RevisionRecord
	readonly second?: RevisionRecord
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

/** Supplies a propositional claim insertion or corroboration input to `RevisionStoreInterface`. */
export interface RevisionClaimInput {
	readonly subject: string
	readonly field: FieldPath
	readonly value: JSONValue
	readonly confidence?: number
	readonly episode?: string
}

/** Supplies an explicit supersession claim carrying the mandatory grounding episode identifier. */
export interface RevisionSupersedeInput {
	readonly subject: string
	readonly field: FieldPath
	readonly value: JSONValue
	readonly episode: string
	readonly confidence?: number
}

/** Represents one stored belief claim matching the `RevisionStoreInterface` contract. */
export interface RevisionClaim {
	readonly id: string
	readonly subject: string
	readonly field: FieldPath
	readonly value: JSONValue
	readonly confidence: number
	readonly status: RevisionStatus
	readonly predecessor?: string
	readonly time: number
}

/** Stores one immutable internal claim index record paired with its slot and episodes. */
export interface RevisionClaimEntry {
	readonly id: string
	readonly status: RevisionStatus
	readonly claim: RevisionClaim
	readonly episodes: readonly string[]
}

/** Configures filtered claim queries against `RevisionClaimManagerInterface`. */
export interface RevisionClaimQuery {
	readonly subject?: string
	readonly field?: FieldPath
	readonly status?: RevisionStatus
	readonly limit?: number
	readonly offset?: number
	readonly signal?: AbortSignal
}

/** Supplies an append-only episodic event aligned with `@orkestrel/memory@0.0.3` (`id?`). */
export interface RevisionEpisodeInput {
	readonly id?: string
	readonly session: string
	readonly category: string
	readonly payload: JSONValue
}

/** Represents one persisted episode record linked to extracted claim sources. */
export interface RevisionEpisode {
	readonly id: string
	readonly session: string
	readonly category: string
	readonly payload: JSONValue
	readonly time: number
}

/** Configures bounded multi-subject recall over held and contested claims. */
export interface RevisionRecallQuery {
	readonly subjects: readonly string[]
	readonly limit?: number
	readonly signal?: AbortSignal
}

/** Holds frozen held and contested claims returned by `RevisionStoreInterface.recall`. */
export interface RevisionRecall {
	readonly subjects: readonly string[]
	/** Holds active `'held'` claims included in normalized subject projection. */
	readonly claims: readonly RevisionClaim[]
	/** Holds conflicting `'contested'` claims excluded from active subject projection. */
	readonly contested: readonly RevisionClaim[]
	/** Marks whether recalled subjects contain unresolved contested or omitted fields. */
	readonly partial: boolean
	/** Marks whether claim enumeration stopped early at `limit`. */
	readonly truncated: boolean
}

/** Exposes propositional claim writes, supersession, filtered listing, and grounding lookup. */
export interface RevisionClaimManagerInterface {
	add(input: RevisionClaimInput): Promise<RevisionClaim>
	supersede(input: RevisionSupersedeInput): Promise<RevisionClaim>
	list(query?: RevisionClaimQuery): Promise<readonly RevisionClaim[]>
	ground(id: string): Promise<readonly RevisionEpisode[]>
}

/** Exposes append-only episodic event storage. */
export interface RevisionEpisodeManagerInterface {
	add(input: RevisionEpisodeInput): Promise<RevisionEpisode>
}

/** Abstracts belief storage across the local reference store and `@orkestrel/memory@0.0.3`. */
export interface RevisionStoreInterface {
	/** When true, applies destructive `latest-wins` overwrite semantics (Arm 5); otherwise marks conflicts `'contested'`. */
	readonly overwrite: boolean
	readonly claims: RevisionClaimManagerInterface
	readonly episodes: RevisionEpisodeManagerInterface
	recall(query: RevisionRecallQuery): Promise<RevisionRecall>
	destroy(): Promise<void>
}

/** Records one conditional log-probability margin and entropy sample at a free draw. */
export interface RevisionDraw {
	readonly index: number
	readonly token: number
	readonly margin: number
	readonly entropy: number
	readonly width: number
}

/** Summarizes finite logit width, top-1 minus top-2 margin, and Shannon entropy for one step. */
export interface RevisionLogitStatistics {
	readonly width: number
	readonly margin: number
	readonly entropy: number
}

/** Extends `SamplerInterface` (`node_modules/@orkestrel/infer/dist/src/core/index.d.ts:31036`) with per-draw telemetry. */
export interface RevisionSamplerInterface extends SamplerInterface {
	readonly draws: readonly RevisionDraw[]
	clear(): void
}

/** Summarizes decision-token top-1 minus top-2 log-probability margin across an answer span. */
export interface RevisionMargin {
	readonly abstain?: number
	readonly slot?: number
	readonly mean: number
	readonly floor: number
}

/** Summarizes decision-token Shannon entropy (nats) across an answer span. */
export interface RevisionEntropy {
	readonly abstain?: number
	readonly slot?: number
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
	readonly store: RevisionStoreInterface
	readonly reason: ReasonInterface
	readonly definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>
	readonly scan: ExtractionNumberScanner
	readonly extract: RevisionExtractHandler
	readonly join?: RevisionJoinHandler
	readonly arm: RevisionArm
	readonly adaptation?: number
}

/** Configures sequential execution across a batch of pairs with fresh per-pair store isolation. */
export interface RevisionBatchOptions {
	readonly pairs: readonly RevisionPair[]
	readonly create: () => RevisionStoreInterface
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
	readonly operation: RevisionOperation
	readonly margin: RevisionMargin
	readonly entropy: RevisionEntropy
	readonly thought: RevisionThink
	readonly raw: string
}

/** Records one evaluated case trace per arm for offline scoring and `M4` routing. */
export interface RevisionTrace {
	readonly pair: string
	readonly arm: RevisionArm
	readonly verdict: RevisionVerdict
	readonly steps: readonly RevisionStep[]
	readonly statuses: readonly RevisionStatus[]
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

/** Bundles replayed Arm 3 / Arm 4c escalation traces and escalated pair ids. */
export interface RevisionReplayResult {
	readonly traces: readonly RevisionTrace[]
	readonly escalated: readonly string[]
}

/** Declares per-split and per-domain pair counts used by `buildRevisionSkeletonCorpus`. */
export interface RevisionQuota {
	readonly corroborated: number
	readonly extended: number
	readonly revised: number
	readonly contested: number
	readonly ambiguous: number
}

/** Stores the sealed multi-document corpus, anchors, audits, and offline gold labels (`v4`). */
export interface RevisionBundle {
	readonly version: 4
	readonly seed: number
	readonly audit: RevisionAudit
	readonly train: readonly RevisionPair[]
	readonly dev: readonly RevisionPair[]
	readonly seen: readonly RevisionPair[]
	readonly unseen: readonly RevisionPair[]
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
	readonly mode: RevisionInferenceMode
	readonly budget: RevisionInferenceBudget
	readonly tasks: readonly RevisionInferenceTask[]
}

/** Pairs one evaluated task identifier with its extracted browser result and calibration telemetry. */
export interface RevisionExtraction {
	readonly id: string
	readonly result: RevisionExtractResult
}

/** Returns WebGPU extraction completions, base digest, and adapter swap duration. */
export interface RevisionInferenceResponse {
	readonly digest: string
	readonly adaptation: number
	readonly extractions: readonly RevisionExtraction[]
}

/** Configures one full WebGPU LoRA fine-tuning job in Chromium using shipped trainer plans. */
export interface RevisionFinetuneRequest {
	readonly model: string
	readonly rows: readonly FinetuneRow[]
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

/** Returns base64-encoded adapter GGUF bytes and WebGPU fine-tuning metrics. */
export interface RevisionFinetuneResponse {
	readonly digest: string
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

/** Captures the sealed or smoke WebGPU experiment report across evaluated arms and comparisons. */
export interface RevisionReport {
	readonly version: 4
	readonly phase: RevisionPhase
	readonly timestamp: string
	readonly digest: string
	readonly seed: number
	readonly threshold: number
	readonly arms: Partial<Readonly<Record<RevisionArm, RevisionArmSummary>>>
	readonly comparisons: readonly RevisionMcNemar[]
	readonly traces: Partial<Readonly<Record<RevisionArm, readonly RevisionTrace[]>>>
}
