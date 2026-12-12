import type { RandomFunction } from '@orkestrel/contract'
import type { Server } from 'node:http'
import type { Page } from 'playwright'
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
	REVISION_ABSTENTION_ROUTES,
	REVISION_ARMS,
	REVISION_CLAUSE_REASONS,
	REVISION_CONFLICT_SPANS,
	REVISION_CURSOR_POSITIONS,
	REVISION_DISTRACTOR_CATEGORIES,
	REVISION_DRAW_CATEGORIES,
	REVISION_ESCALATION_TRIGGERS,
	REVISION_DEV_LAYOUTS,
	REVISION_FAULTS,
	REVISION_HOLDOUT_LAYOUTS,
	REVISION_NEEDLE_POSITIONS,
	REVISION_OPERATIONS,
	REVISION_PERMUTATION_METRICS,
	REVISION_PHASES,
	REVISION_RELATIONS,
	REVISION_SPLITS,
	REVISION_TIERS,
	REVISION_TRAIN_LAYOUTS,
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

/** Names where the target reading sits inside a length-ladder document. */
export type RevisionNeedlePosition = (typeof REVISION_NEEDLE_POSITIONS)[number]

/** Names whether a conflicting pair of readings sits adjacent or across a length-ladder document. */
export type RevisionConflictSpan = (typeof REVISION_CONFLICT_SPANS)[number]

/** Names the escalation policy applied when an abstained step has no conflict witness (`always` or secondary `margin`). */
export type RevisionAbstentionRoute = (typeof REVISION_ABSTENTION_ROUTES)[number]

/** Names how permutation clusters are keyed (`skeleton` templates or PDF `layout` families). */
export type RevisionClusterMode = 'skeleton' | 'layout'

/** Names one PDF layout of the `v5.3` training split. */
export type RevisionTrainLayout = (typeof REVISION_TRAIN_LAYOUTS)[number]

/** Names one PDF layout of the `v5.3` development split (`M5` layouts). */
export type RevisionDevLayout = (typeof REVISION_DEV_LAYOUTS)[number]

/** Names one PDF layout of the `v5.3` holdout split. */
export type RevisionHoldoutLayout = (typeof REVISION_HOLDOUT_LAYOUTS)[number]

/** Names any PDF layout across the training, development, and holdout splits. */
export type RevisionLayout = RevisionTrainLayout | RevisionDevLayout | RevisionHoldoutLayout

/** Names the layout-corpus split that owns a distractor template family. */
export type RevisionLayoutSplit = 'train' | 'dev' | 'holdout'

/** Names one built-in PDF font resource (`F1` Helvetica, `F2` Helvetica-Bold). */
export type RevisionPDFFont = 'F1' | 'F2'

/** Fixes the PDF 1.4 page geometry, type sizes, and text constants shared by every layout. */
export interface RevisionPDFMetrics {
	readonly margins: {
		readonly left: number
		readonly right: number
		readonly top: number
		readonly bottom: number
	}
	readonly page: {
		readonly width: number
		readonly height: number
	}
	readonly font: {
		readonly body: number
		readonly title: number
		readonly glyph: number
	}
	readonly spacer: string
	readonly issued: string
}

/** Places one run of equally leaded text lines on a PDF page. */
export interface RevisionPDFBlock {
	readonly x: number
	readonly y: number
	readonly size: number
	readonly font: RevisionPDFFont
	readonly leading: number
	readonly lines: readonly string[]
}

/** Lists the text blocks drawn on one PDF page. */
export interface RevisionPDFPage {
	readonly blocks: readonly RevisionPDFBlock[]
}

/** Captures one labeled reading that a PDF layout renders. */
export interface RevisionLayoutFact {
	readonly field: string
	readonly label: string
	readonly value: string
	readonly unit: string
	readonly numeric: boolean
}

/** Pairs one built PDF layout row tuple `[font, size, lines, gap]`. */
export type RevisionPDFRow = readonly [
	font: RevisionPDFFont,
	size: number,
	lines: readonly string[],
	gap: number,
]

/** Names the lexical filler pool split (`holdout` or `ladder`). */
export type RevisionFillerPoolName = 'holdout' | 'ladder'

/** Names one lexical shortcut probe projection (`single`, `pair`, or `polarity`). */
export type RevisionShortcutMode = 'single' | 'pair' | 'polarity'

/** Names whether a layout or ladder plan evaluates abstention or commit behavior. */
export type RevisionPlanKind = 'abstain' | 'commit'

/** Names logical conclusion polarity targeted by balanced subject generation. */
export type RevisionPolarity = 'met' | 'unmet'

/** Names single-call concatenated joint evaluation arms (`inPromptJoin` or `joinAdapter`). */
export type RevisionJoinArm = 'inPromptJoin' | 'joinAdapter'

/** Names adapter calibration family (`split` adapters vs `dual` adapter). */
export type RevisionCalibrationMode = 'split' | 'dual'

/** Holds raw admission overlap counts for one corpus split. */
export interface RevisionOverlapEntry {
	readonly exact: number
	readonly windows: Readonly<Record<string, number>>
}

/** Pairs one synthetic distractor sentence with every ignored number entry it injects. */
export interface RevisionDistractorResult {
	readonly sentence: RevisionDistractor
	readonly ignored: readonly RevisionDistractor[]
}

/** Pairs one evaluated arm with its base weights digest and closed-loop traces. */
export interface RevisionArmRun {
	readonly arm: RevisionArm
	readonly digest?: string
	readonly traces: readonly RevisionTrace[]
}

/** Holds scored arm summaries, traces, and per-pair scores ready for statistical reporting. */
export interface RevisionTabulatedArms {
	readonly arms: Partial<Record<RevisionArm, RevisionArmSummary>>
	readonly traces: Partial<Record<RevisionArm, readonly RevisionTrace[]>>
	readonly scores: ReadonlyMap<RevisionArm, readonly RevisionScore[]>
}

/** Configures cache signature computation for direct or think inference batches. */
export interface RevisionCacheSignatureOptions {
	readonly mode: RevisionInferenceMode
	readonly tasks: ReadonlyArray<Pick<RevisionInferenceTask, 'id' | 'prompt'>>
	readonly adapterPath?: string
	readonly adapterDigest: string
	readonly context?: number
}

/** Configures construction of one study execution context. */
export interface RevisionStudyContextOptions {
	readonly phase: RevisionPhase
	readonly tag?: string
	readonly chunk?: number
	readonly adapterOverride?: string
	readonly fileOrigin: string
	readonly page: Page | undefined
}

/** Configures cache resolution and incremental browser execution for step-by-step arms. */
export interface RevisionStepCacheOptions {
	readonly pairs: readonly RevisionPair[]
	readonly mode: RevisionInferenceMode
	readonly adapterPath?: string
	readonly cachePath: string
	readonly expectedSignature?: string
	readonly fileOrigin: string
	readonly page: Page | undefined
	readonly chunk?: number
}

/** Reports cached or incremented step inference response beside pair completion progress. */
export interface RevisionStepCacheResult {
	readonly response: RevisionInferenceResponse
	readonly completedPairs: number
	readonly complete: boolean
}

/** Configures execution of one closed-loop step arm over WebGPU caches. */
export interface RevisionStepArmOptions {
	readonly arm: RevisionArm
	readonly pairs: readonly RevisionPair[]
	readonly mode: RevisionInferenceMode
	readonly adapterPath?: string
	readonly adapterDir?: string
	readonly adapterOverride?: string
	readonly expectedSignature?: string
	readonly overwrite?: boolean
	readonly cachePath: string
	readonly fileOrigin: string
	readonly page: Page | undefined
	readonly chunk?: number
}

/** Summarizes step-arm digest, closed-loop traces, and completion progress. */
export interface RevisionStepArmResult {
	readonly digest: string
	readonly traces: readonly RevisionTrace[]
	readonly completed: number
	readonly total: number
}

/** Configures execution of one single-call joint arm (`inPromptJoin` or `joinAdapter`). */
export interface RevisionJoinArmOptions {
	readonly arm: RevisionJoinArm
	readonly pairs: readonly RevisionPair[]
	readonly adapterFile?: string
	readonly adapterDir?: string
	readonly cachePath: string
	readonly fileOrigin: string
	readonly page: Page | undefined
}

/** Summarizes joint-arm digest and closed-loop traces. */
export interface RevisionJoinArmResult {
	readonly digest: string
	readonly traces: readonly RevisionTrace[]
}

/** Configures metadata verification of one cached `.gguf` adapter checkpoint. */
export interface RevisionAdapterCheckOptions {
	readonly name: string
	readonly rows: RevisionFinetuneRequest['rows']
	readonly outDir: string
	readonly seed: number
	readonly steps: number
}

/** Reports whether a cached adapter matches current training data and hyperparameters. */
export interface RevisionAdapterCheckResult {
	readonly cached: boolean
	readonly dataset: string
}

/** Configures Chromium WebGPU LoRA fine-tuning when a cached adapter is absent. */
export interface RevisionAdapterTrainOptions extends RevisionAdapterCheckOptions {
	readonly validation?: RevisionFinetuneRequest['validation']
	readonly fileOrigin: string
	readonly page: Page
}

/** Configures the local HTTP range server serving base weights and adapters. */
export interface RevisionFileServerOptions {
	readonly modelPath: string
	readonly adapterDir: string
	readonly adapterOverride?: string
}

/** Holds the active HTTP file server handle and loopback base origin URL. */
export interface RevisionFileServerHandle {
	readonly server: Server
	readonly origin: string
}

/** Pairs one fine-tuning row bundle beside its seed offset and optional held-out validation rows. */
export interface RevisionTrainSpec {
	readonly rows: RevisionFinetuneRequest['rows']
	readonly seedOffset: number
	readonly validation: RevisionFinetuneRequest['validation']
}

/** Configures building an intermediate stage report or finalizing final report artifacts. */
export interface RevisionStageReportInput {
	readonly digest: string
	readonly threshold: number
	readonly evaluated: readonly RevisionArmRun[]
}

/** Pairs direct, think, and shuffled-seed components for one document row. */
export interface RevisionDocumentRowsResult {
	readonly direct: FinetuneRow
	readonly think: FinetuneRow
	readonly prompt: string
	readonly trace: string
	readonly answer: string
}

/** Holds one seed record used to build shuffled-think control rows. */
export interface RevisionShuffledThinkSeed {
	readonly domain: ExtractionDomain
	readonly group: string
	readonly prompt: string
	readonly trace: string
	readonly answer: string
	readonly provenance: RowProvenance
}

/** Configures one single-call joint browser bridge request and checkpoint path. */
export interface RevisionJoinRequestOptions {
	readonly tasks: readonly RevisionInferenceTask[]
	readonly context: number
	readonly adapterFile?: string
	readonly signature: string
	readonly cachePath: string
	readonly fileOrigin: string
	readonly page: Page | undefined
}

/** Holds loopback HTTP range and adapter serving routes. */
export interface RevisionFileServerRoutes {
	readonly range: (request: Request) => Promise<Response>
	readonly headers: Readonly<Record<string, string>>
	readonly adapterDir: string
	readonly adapterOverride?: string
}

/** Holds subset route fields required to serve byte-range requests for the base GGUF model. */
export type RevisionModelRoute = Pick<RevisionFileServerRoutes, 'range' | 'headers'>

/** Holds split-disjoint lexical pools used to synthesize filler sentences. */
export interface RevisionFillerPool {
	readonly adj1: readonly string[]
	readonly noun1: readonly string[]
	readonly verb: readonly string[]
	readonly adj2: readonly string[]
	readonly noun2: readonly string[]
	readonly adj3: readonly string[]
	readonly noun3: readonly string[]
	readonly adj4: readonly string[]
	readonly noun4: readonly string[]
}

/** Summarizes linearized PDF text and glyph extraction quality for one document. */
export interface RevisionPDFExtractResult {
	readonly text: string
	readonly pages: number
	readonly unmapped: number
	readonly empty: number
}

/** Captures optional `<think>` body and trimmed answer suffix split from a completion. */
export interface RevisionThinkSplit {
	readonly think?: string
	readonly answer: string
}

/** Captures the content a PDF layout renders for one document. */
export interface RevisionLayoutContent {
	readonly id: string
	readonly title: string
	readonly serial: number
	readonly reference: number
	readonly facts: readonly RevisionLayoutFact[]
	readonly taken: readonly number[]
	readonly salt: number
	readonly filler?: readonly string[]
	readonly distractors?: readonly RevisionDistractor[]
	readonly position?: RevisionNeedlePosition
	readonly span?: RevisionConflictSpan
}

/** Configures building and verifying one PDF layout document or length-ladder document. */
export interface RevisionLayoutDocumentInput {
	readonly id: string
	readonly layout?: RevisionLayout
	readonly split: RevisionLayoutSplit
	readonly mode?: 'layout' | 'ladder'
	readonly domain: ExtractionDomain
	readonly serial: number
	readonly reference: number
	readonly values: Readonly<Record<string, number | string | boolean>>
	readonly field: string
	readonly tally: 'single' | 'agree' | 'conflict'
	readonly conflict?: number
	readonly lure?: number
	readonly category: RevisionDistractorCategory
	readonly adjacent: boolean
	readonly qualifier: string
	readonly tier: RevisionTier
	readonly filler: readonly string[]
	readonly position?: RevisionNeedlePosition
	readonly span?: RevisionConflictSpan
	readonly salt: number
	readonly random: RandomFunction
}

/** Pairs one verified generated document with its exact observation. */
export interface RevisionLayoutDocumentResult {
	readonly document: RevisionDocument
	readonly observation: RevisionDocumentObservation
}

/** Defines one planned minimal-pair entry inside the `v5.3` layout corpus. */
export interface RevisionLayoutPlan {
	readonly split: RevisionLayoutSplit
	readonly layout: RevisionLayout
	readonly domain: ExtractionDomain
	readonly kind: RevisionPlanKind
	readonly cell: number
	readonly tier: RevisionTier
	readonly index: number
	readonly spin: number
	readonly polarity: RevisionPolarity
	readonly position?: RevisionNeedlePosition
	readonly span?: RevisionConflictSpan
}

/** Couples one built layout pair with its split tag and offline gold label. */
export interface RevisionLayoutPairResult {
	readonly split: RevisionLayoutSplit
	readonly pair: RevisionPair
	readonly gold: RevisionGold
}

/** Defines one planned entry inside the `v5.3` length-ladder suite. */
export interface RevisionLadderPlan {
	readonly tier: RevisionTier
	readonly position: RevisionNeedlePosition
	readonly span: RevisionConflictSpan
	readonly domain: ExtractionDomain
	readonly kind: RevisionPlanKind
	readonly cell: number
	readonly index: number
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
	readonly layout?: RevisionLayout
	readonly tier?: RevisionTier
	readonly position?: RevisionNeedlePosition
	readonly span?: RevisionConflictSpan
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

/** Captures exact ground-truth numeric readings per domain slot for Template v4 trace generation. */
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
	readonly field?: string
	readonly label: string
	readonly value: number
	readonly index: number
}

/** Records one Gate 3C same-label duplicate-declaration conflict inside a single document. */
export interface RevisionDuplicateFault {
	readonly field?: string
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

/** Pairs calibrated answer-span margin, entropy summaries, and sliced answer draws from post-`</think>` tokens. */
export interface RevisionDrawAlignment {
	readonly margin: RevisionMargin
	readonly entropy: RevisionEntropy
	readonly draws: readonly RevisionDraw[]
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
	readonly draws?: readonly RevisionDraw[]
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
	readonly draws?: readonly RevisionDraw[]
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

/** Holds within-split 50/50 split-half number-blind lexical shortcut checks across all four skeleton regimes. */
export interface RevisionLocalAudit {
	readonly single: ShortcutResult
	readonly pair: ShortcutResult
	readonly contrast: ShortcutResult
	readonly polarity: ShortcutResult
}

/** Holds within-split 50/50 split-half number-blind lexical shortcut checks across layout corpus regimes. */
export interface RevisionLayoutLocalAudit {
	readonly single: ShortcutResult
	readonly pair: ShortcutResult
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

/** Configures seeded generation of the `v5.3` PDF layout corpus; `existing` optionally lists serialized non-narrow check texts to stay disjoint from. */
export interface RevisionLayoutCorpusOptions {
	readonly seed?: number
	readonly reason: ReasonInterface
	readonly definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>
	readonly specs: ReadonlyMap<ExtractionDomain, StudyDomainSpec>
	readonly existing?: readonly string[]
}

/** Summarizes lexical shortcut, overlap, provenance, and hosted-marker checks across the `v5.3` layout splits. */
export interface RevisionLayoutAudit {
	readonly single: ShortcutResult
	readonly pair: ShortcutResult
	readonly local: RevisionLayoutLocalAudit
	readonly dev: ExtractionOverlapSummary
	readonly holdout: ExtractionOverlapSummary
	readonly digests: Readonly<Record<RevisionLayoutSplit, Digest>>
	readonly provenance: { readonly passed: number; readonly total: number }
	/** Counts prohibited hosted-model marker hits across all generated corpus texts (must be `0`). */
	readonly markers: number
}

/** Stores the `v5.3` PDF layout corpus with train, dev, and holdout pairs, anchors, and offline gold labels. */
export interface RevisionLayoutBundle {
	readonly version: 53
	readonly seed: number
	readonly audit: RevisionLayoutAudit
	readonly train: readonly RevisionPair[]
	readonly dev: readonly RevisionPair[]
	readonly holdout: readonly RevisionPair[]
	readonly anchors: readonly RevisionAnchor[]
	readonly gold: readonly RevisionGold[]
}

/** Configures seeded generation of the `v5.3` length-ladder documents across tiers. */
export interface RevisionLadderOptions {
	readonly seed?: number
	readonly specs: ReadonlyMap<ExtractionDomain, StudyDomainSpec>
	readonly tiers?: readonly RevisionTier[]
}

/** Captures one generated length-ladder document with its tier, needle position, conflict span, and gold label. */
export interface RevisionLadderDocument {
	readonly id: string
	readonly pair: string
	readonly role: RevisionRole
	readonly domain: ExtractionDomain
	readonly tier: RevisionTier
	readonly position: RevisionNeedlePosition
	readonly span: RevisionConflictSpan
	readonly text: string
	readonly verdict: RevisionVerdict
	readonly record?: RevisionRecord
	readonly provenance: RowProvenance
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

/** Holds a resident WebGPU backbone and its schema masks for cached browser batches. */
export interface RevisionBackboneCache {
	readonly url: string
	readonly limit: number
	readonly backbone: BackboneInterface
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
	readonly verified: number
	readonly mismatched: number
	readonly rate: number
}

/** Captures one cluster-level sign-flip permutation test result. */
export interface RevisionPermutationResult {
	readonly candidate: RevisionArm
	readonly baseline: RevisionArm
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
	/** Names the selected default arm. */
	readonly selected: RevisionArm
	/** Holds per-arm comparisons of the selected arm against each other arm evaluated. */
	readonly matchups: Partial<Readonly<Record<RevisionArm, RevisionDefaultMatchup>>>
}

/** Configures evaluation, threshold calibration, and reporting over one study context. */
export interface RevisionStudyContext {
	readonly phase: RevisionPhase
	readonly bundle: RevisionBundle
	readonly pairs: readonly RevisionPair[]
	readonly goldByPair: ReadonlyMap<string, RevisionGold>
	readonly runDir: string
	readonly adapterDir: string
	readonly adapterFile: string
	readonly reason: ReasonInterface
	readonly definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>
	readonly fileOrigin: string
	readonly page: Page | undefined
	readonly adapterOverride?: string
	readonly chunk?: number
}

/** Configures one `RevisionReport` build for a phase over a corpus bundle, scores, and traces. */
export interface RevisionReportOptions {
	readonly phase: RevisionPhase
	readonly digest: Digest
	readonly bundle: RevisionBundle
	readonly pairs: readonly RevisionPair[]
	readonly threshold: number
	readonly arms: Partial<Readonly<Record<RevisionArm, RevisionArmSummary>>>
	readonly scores: ReadonlyMap<RevisionArm, readonly RevisionScore[]>
	readonly traces: Partial<Readonly<Record<RevisionArm, readonly RevisionTrace[]>>>
	readonly output: string
	readonly cluster?: RevisionClusterMode
}

/** Pairs direct-mode and think-mode trace lists for selective escalation or calibration. */
export interface RevisionTracePair {
	readonly direct: readonly RevisionTrace[]
	readonly think: readonly RevisionTrace[]
}

/** Configures step-level routing evaluation for `shouldEscalateRevisionStep`. */
export interface RevisionStepEscalationOptions {
	readonly semantic?: boolean
	/** Lists enabled escalation triggers (defaults to `'grounding'`, `'clause'`, `'margin'`). */
	readonly triggers?: readonly RevisionEscalationTrigger[]
	/** Controls how missing-witness abstentions escalate (`always` or secondary `margin`). */
	readonly abstention?: RevisionAbstentionRoute
	readonly documentText?: string
	readonly domain?: ExtractionDomain
}

/** Configures offline deterministic trace escalation replay (`directThenThink` / `dualEscalation`). */
export interface RevisionReplayOptions {
	readonly traces: RevisionTracePair
	readonly threshold: number
	readonly arm?: RevisionArm
	readonly semantic?: boolean
	/** Lists enabled escalation triggers (defaults to `'grounding'`, `'clause'`, `'margin'`). */
	readonly triggers?: readonly RevisionEscalationTrigger[]
	/** Controls how missing-witness abstentions escalate (`always` or secondary `margin`). */
	readonly abstention?: RevisionAbstentionRoute
	/** Supplies evaluation pairs required whenever `'abstention'` is enabled. */
	readonly pairs?: readonly RevisionPair[]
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
	/** Controls how missing-witness abstentions escalate (`always` or secondary `margin`). */
	readonly abstention?: RevisionAbstentionRoute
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
	/** Controls how missing-witness abstentions escalate during calibration (`always` or secondary `margin`). */
	readonly abstention?: RevisionAbstentionRoute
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
