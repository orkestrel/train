import type {
	BackboneInterface,
	Digest,
	ForwardFunction,
	TokenizerInterface,
} from '@orkestrel/infer'
import type {
	CheckpointStoreInterface,
	CorpusOverlap,
	FinetuneRow,
	FinetunerSchedule,
	FinetunerStepEvent,
	ProvenanceRow,
	RowProvenance,
} from '@orkestrel/train'
import type { ExtractionDomain } from '../extraction/types.ts'
import type {
	RevisionLayoutCorpusOptions,
	RevisionLayoutPairResult,
	RevisionLayoutPlan,
} from '../revision/types.ts'
import type {
	SCRATCH_ARMS,
	SCRATCH_BACKENDS,
	SCRATCH_SEALED_LAYOUTS,
	SCRATCH_SLICES,
	SCRATCH_SPLITS,
	SCRATCH_TRANSFORMS,
} from './constants.ts'

/** Names one file transform a parity record measures: the section fold, one grow step, or the Hugging Face export-and-import bridge. */
export type ScratchTransform = (typeof SCRATCH_TRANSFORMS)[number]

/** Names the engine a measurement or run used: `infer` on WASM or WebGPU, or the Unsloth CLI on CUDA. */
export type ScratchBackend = (typeof SCRATCH_BACKENDS)[number]

/** Names one training arm: the direct lineage, the paired think lineage, or the from-scratch control. */
export type ScratchArm = (typeof SCRATCH_ARMS)[number]

/** Names the split a shard belongs to. */
export type ScratchSplit = (typeof SCRATCH_SPLITS)[number]

/** Names the leakage-check regime of an evaluation slice. */
export type ScratchSlice = (typeof SCRATCH_SLICES)[number]

/** Names one sealed unseen layout reserved for rung 1 (`L37`–`L39`). */
export type ScratchSealedLayout = (typeof SCRATCH_SEALED_LAYOUTS)[number]

/** Carries one rung's graduation bar as shares: the least answerable-exact, the least correct-abstention when the rung sets one, the most unsafe, and the most seen-unseen gap. */
export interface ScratchBar {
	readonly exact: number
	readonly abstention?: number
	readonly unsafe: number
	readonly gap: number
}

/** Describes one ladder rung: its 1-based number, data tier, geometry, context, from-scratch token budget, sealed layouts, and graduation bar. */
export interface ScratchRung {
	readonly rung: number
	readonly tier: number
	readonly dimension: number
	readonly layers: number
	readonly queries: number
	readonly groups: number
	readonly width: number
	readonly context: number
	readonly tokens: number
	readonly layouts: readonly string[]
	readonly bar: ScratchBar
}

/** Carries the largest admitted absolute logit delta and mean loss delta in nats for one transform. */
export interface ScratchParityLimit {
	readonly logit: number
	readonly loss: number
}

/** Records the one tokenizer artifact: its `tokenizer.json` digest, vocabulary size, lexicon audit (distinct words, and the type/token ratio of distinct over total words), source tiers and digests, and decode-encode fidelity share. */
export interface ScratchTokenizer {
	readonly digest: Digest
	readonly vocabulary: number
	readonly words: number
	readonly ratio: number
	readonly tiers: readonly number[]
	readonly sources: readonly Digest[]
	readonly fidelity: number
}

/** Records one context-independent document shard, an NDJSON file with one document text per line: its digest, tier, split, token tally under the named tokenizer, document tally, and row provenance. */
export interface ScratchShard {
	readonly digest: Digest
	readonly tier: number
	readonly split: ScratchSplit
	readonly tokens: number
	readonly documents: number
	readonly tokenizer: Digest
	readonly provenance: RowProvenance
}

/** Locates one training window: a run of `length` tokens at `offset` in a shard, cut on piece boundaries so decoding then encoding returns the same ids. */
export interface ScratchWindow {
	readonly shard: Digest
	readonly offset: number
	readonly length: number
}

/** Records one run's dataset manifest: ordered tier shards, replayed ancestor shards and their token share, the window and token tallies, the digest of the rendered row file both trainers read, and the `Finetuner` dataset digest over the same rows. */
export interface ScratchManifest {
	readonly digest: Digest
	readonly rung: number
	readonly arm: ScratchArm
	readonly seed: number
	readonly context: number
	readonly shards: readonly Digest[]
	readonly replay: readonly Digest[]
	readonly share: number
	readonly windows: number
	readonly tokens: number
	readonly feed: Digest
	readonly dataset: Digest
}

/** Records one rung base file: a seeded random file when `parent` is undefined, or the file grown from the parent seal, with its mean loss in nats on the parity probe windows. */
export interface ScratchBase {
	readonly digest: Digest
	readonly rung: number
	readonly lineage: number
	readonly arm: ScratchArm
	readonly seed: number
	readonly parent?: Digest
	readonly tokenizer: Digest
	readonly loss: number
	readonly size: number
}

/** Records one immutable `F32` rung seal: the engine that trained it, its base, the trained weight file (the section file folded by `mergeGGUF` on `webgpu`, the `model.safetensors` file imported by `importBase` on `cuda`), dataset manifest, trained steps and tokens, and whether the embedding stayed tied. */
export interface ScratchSeal {
	readonly digest: Digest
	readonly rung: number
	readonly lineage: number
	readonly arm: ScratchArm
	readonly backend: ScratchBackend
	readonly base: Digest
	readonly weights: Digest
	readonly manifest: Digest
	readonly steps: number
	readonly tokens: number
	readonly tied: boolean
	readonly size: number
}

/** Records one parity measurement of a candidate file against its reference over fixed probe windows: largest logit delta, mean loss delta, largest added-residual value on a grow step, first-step gradient norm on added writer entries, greedy-decode identity, and strict load. */
export interface ScratchParity {
	readonly transform: ScratchTransform
	readonly reference: Digest
	readonly candidate: Digest
	readonly backend: ScratchBackend
	readonly windows: number
	readonly logit: number
	readonly loss: number
	readonly residual?: number
	readonly gradient?: number
	readonly identical: boolean
	readonly strict: boolean
}

/** Records one training-rate probe: rows and tokens per step, warm-up and timed steps, median tokens per second, effective TFLOP per second, peak device memory in bytes, and the WebGPU device limits in bytes when the engine reports them. */
export interface ScratchTiming {
	readonly rung: number
	readonly backend: ScratchBackend
	readonly context: number
	readonly batch: number
	readonly tokens: number
	readonly warmup: number
	readonly steps: number
	readonly rate: number
	readonly flops: number
	readonly memory: number
	readonly limits?: { readonly buffer: number; readonly binding: number }
}

/** Identifies the checkpoint a ticket ended on: a `Finetuner` checkpoint on `webgpu`, or a trainer checkpoint directory on `cuda` with the digest of its `model.safetensors` file. */
export interface ScratchCheckpoint {
	readonly id: string
	readonly digest: Digest
	readonly step: number
	readonly size: number
}

/** Records one dev evaluation: the step and trained tokens it read, dev loss in nats, and the answerable-exact, correct-abstention, unsafe, and seen-unseen gap shares. */
export interface ScratchEvaluation {
	readonly step: number
	readonly tokens: number
	readonly loss: number
	readonly exact: number
	readonly abstention: number
	readonly unsafe: number
	readonly gap: number
}

/** Records one lane ticket of a training run: its ordinal, start date, engine, wall seconds, first and last optimizer step, trained tokens, mean loss, tokens per second, checkpoint, and dev evaluation when one ran. */
export interface ScratchTicket {
	readonly ticket: number
	readonly rung: number
	readonly lineage: number
	readonly arm: ScratchArm
	readonly date: string
	readonly backend: ScratchBackend
	readonly seconds: number
	readonly first: number
	readonly last: number
	readonly tokens: number
	readonly loss: number
	readonly rate: number
	readonly checkpoint: ScratchCheckpoint
	readonly evaluation?: ScratchEvaluation
}

/** Records one sealed evaluation suite: the digest over its ordered pair digests, its rung, layouts, pair tally, seal date, and overlap against training texts. */
export interface ScratchSuite {
	readonly digest: Digest
	readonly rung: number
	readonly layouts: readonly string[]
	readonly pairs: number
	readonly date: string
	readonly overlap: CorpusOverlap
}

/** Records one sealed read: which seal of which rung and lineage read which suite, and when. */
export interface ScratchLook {
	readonly suite: Digest
	readonly rung: number
	readonly lineage: number
	readonly seal: Digest
	readonly date: string
}

/** Records one decode probe: the rung, engine, context, decoded token tally, and median milliseconds per token. */
export interface ScratchLatency {
	readonly rung: number
	readonly backend: ScratchBackend
	readonly context: number
	readonly tokens: number
	readonly milliseconds: number
}

/** Records one analytic-versus-numeric gradient check on a base file: the engine, the checked entry tally, and the largest relative delta. */
export interface ScratchGradient {
	readonly base: Digest
	readonly backend: ScratchBackend
	readonly entries: number
	readonly delta: number
}

/** Records one cross-engine loss agreement on a base file: the compared engines, the optimizer steps compared, and the largest loss delta in nats. */
export interface ScratchAgreement {
	readonly base: Digest
	readonly backends: readonly ScratchBackend[]
	readonly steps: number
	readonly delta: number
}

/** Configures one WebGPU training-rate probe execution in Chromium. */
export interface ScratchTimingProbeRequest {
	readonly rung: 1 | 2
	readonly batch: number
	readonly warmup: number
	readonly steps: number
	readonly strict: boolean
	readonly segment?: number
}

/** Returns measured WebGPU training timing metrics and capability flags for one configuration. */
export interface ScratchTimingProbeResult {
	readonly timing: ScratchTiming
	readonly segment: number
	readonly shaderF16: boolean
	readonly medianStepMs: number
	readonly totalSeconds: number
	readonly stepCount: number
}

/** Carries serial pair-equivalent prefill and decode latency summary on one engine. */
export interface ScratchPairLatency {
	readonly rung: 1 | 2
	readonly backend: ScratchBackend
	readonly promptTokens: number
	readonly decodeTokens: number
	readonly samples: number
	readonly medianPairMs: number
	readonly medianPrefillMs: number
	readonly medianDecodeMs: number
}

/** Configures one decode latency and pair-latency probe on one rung. */
export interface ScratchLatencyProbeRequest {
	readonly rung: 1 | 2
}

/** Returns steady-state per-token decode latency and pair-equivalent latency for one engine. */
export interface ScratchLatencyProbeResult {
	readonly latency: ScratchLatency
	readonly pair: ScratchPairLatency
}

/** Holds the frozen loop and optimizer values every lineage of one rung trains under. */
export interface ScratchTicketPlan {
	readonly batch: number
	readonly segment: number
	readonly rate: number
	readonly warmup: number
	readonly decay: number
	readonly first: number
	readonly second: number
	readonly clip: number
	readonly schedule: FinetunerSchedule
	readonly every: number
	readonly budget: number
}

/** Configures one browser ticket; bytes travel over HTTP, never through this record. */
export interface ScratchTicketBridgeRequest {
	readonly rung: 1 | 2
	readonly lineage: number
	readonly arm: ScratchArm
	readonly base: Digest
	readonly seed: number
	readonly provenance: RowProvenance
	readonly total: number
	readonly ticket: number
	readonly date: string
	readonly checkpoint: string
	readonly plan: ScratchTicketPlan
}

/** Returns one browser ticket's record, digests, and step history. */
export interface ScratchTicketBridgeResult {
	readonly ticket: ScratchTicket
	readonly completed: boolean
	readonly step: number
	readonly dataset?: Digest
	readonly section?: Digest
	readonly history: readonly FinetunerStepEvent[]
}

/** Configures one WebGPU loss trajectory for the engine agreement. */
export interface ScratchAgreementBridgeRequest {
	readonly base: Digest
	readonly spans: ReadonlyArray<readonly number[]>
	readonly steps: number
	readonly batch?: number
	readonly segment: number
	readonly rate: number
	readonly decay: number
	readonly first: number
	readonly second: number
	readonly clip: number
}

/** Carries one tensor's step-1 analytical gradient entries for cross-engine parity checks. */
export interface ScratchGradientTensor {
	readonly name: string
	readonly values: readonly number[]
}

/** Configures one WebGPU step-1 analytical gradient readout over fixed token spans. */
export interface ScratchGradientBridgeRequest {
	readonly base: Digest
	readonly spans: ReadonlyArray<readonly number[]>
	readonly segment: number
}

/** Records one cross-engine step-1 analytical gradient parity comparison across all trainable tensors. */
export interface ScratchGradientParity {
	readonly base: Digest
	readonly backends: readonly ScratchBackend[]
	readonly tensors: number
	readonly entries: number
	readonly delta: number
	readonly tensor: string
}

/** Exposes browser-side WebGPU probes and ticket training on `globalThis`. */
export interface ScratchBrowserBridgeInterface {
	timing(request: ScratchTimingProbeRequest): Promise<ScratchTimingProbeResult>
	latency(request: ScratchLatencyProbeRequest): Promise<ScratchLatencyProbeResult>
	ticket(request: ScratchTicketBridgeRequest): Promise<ScratchTicketBridgeResult>
	agreement(request: ScratchAgreementBridgeRequest): Promise<readonly number[]>
	gradient(request: ScratchGradientBridgeRequest): Promise<readonly ScratchGradientTensor[]>
}

/** Records the `unsloth train --dry-run` config validation check for `P2a` step 1. */
export interface ScratchP2aSchemaResult {
	readonly command: readonly string[]
	readonly exitCode: number
	readonly passed: boolean
	readonly rejectedKeys: readonly string[]
	readonly stdout: string
	readonly stderr: string
}

/** Configures folding a trained tied section patch into a standalone `F32` rung seal. */
export interface ScratchFoldInput {
	readonly baseBytes: Uint8Array<ArrayBuffer>
	readonly sectionBytes: Uint8Array<ArrayBuffer>
	readonly base: Digest
	readonly weights: Digest
	readonly manifest: Digest
	readonly rung: number
	readonly lineage: number
	readonly arm: ScratchArm
	readonly backend: ScratchBackend
	readonly steps: number
	readonly tokens: number
}

/** Returns folded `F32` GGUF seal bytes alongside the immutable `ScratchSeal` record. */
export interface ScratchFoldResult {
	readonly bytes: Uint8Array<ArrayBuffer>
	readonly seal: ScratchSeal
}

/** Configures strict `F32` parity measurement between base + section patch and its folded seal. */
export interface ScratchFoldParityInput {
	readonly baseBytes: Uint8Array<ArrayBuffer>
	readonly sectionBytes: Uint8Array<ArrayBuffer>
	readonly foldedBytes: Uint8Array<ArrayBuffer>
	readonly base: Digest
	readonly reference: Digest
	readonly candidate: Digest
	readonly backend: ScratchBackend
	readonly windows: ReadonlyArray<readonly number[]>
	readonly forward?: ForwardFunction
}

/** Carries distinct word count, total word count, and type/token ratio from a lexicon audit. */
export interface ScratchLexiconAudit {
	readonly words: number
	readonly total: number
	readonly ratio: number
}

/** Configures deterministic Tier-1 layout example generation from `buildRevisionLayoutPair`. */
export interface ScratchTier1GenerationOptions {
	readonly split: ScratchSplit
	readonly count: number
	readonly bundle: Pick<RevisionLayoutCorpusOptions, 'reason' | 'definitions'>
	readonly seed?: number
	readonly offset?: number
}

/** Holds one generated Tier-1 document pair, its rendered training text, and provenance rows. */
export interface ScratchTier1Example {
	readonly text: string
	readonly documents: readonly string[]
	readonly provenance: RowProvenance
}

/** Returns generated Tier-1 training texts and per-document provenance records. */
export interface ScratchTier1GenerationResult {
	readonly split: ScratchSplit
	readonly texts: readonly string[]
	readonly documents: readonly string[]
	readonly examples: readonly ScratchTier1Example[]
	readonly rows: readonly ProvenanceRow[]
	readonly plans: readonly RevisionLayoutPlan[]
	readonly results: readonly RevisionLayoutPairResult[]
}

/** Configures piece-boundary contiguous-stream slicing of document texts for a tokenizer. */
export interface ScratchWindowSliceOptions {
	readonly texts: readonly string[]
	readonly shard: Digest
	readonly context: number
	readonly tokenizer: TokenizerInterface
	readonly strict?: boolean
}

/** Holds one piece-aligned training window slice, its decoded text, and exact token count. */
export interface ScratchWindowSlice {
	readonly window: ScratchWindow
	readonly text: string
	readonly tokens: number
}

/** Returns dual-trainer JSONL feed lines, Finetuner rows, and window metadata. */
export interface ScratchFeedBuildResult {
	readonly lines: readonly string[]
	readonly rows: readonly FinetuneRow[]
	readonly windows: readonly ScratchWindow[]
	readonly tokens: number
}

/** Returns verified admission summary for one slice regime (`unseen` gates `[8, 13]`; `seen` gates `exact === 0` + serials/subjects). */
export interface ScratchLeakageResult {
	readonly slice: ScratchSlice
	readonly clean: boolean
	readonly exact: number
	readonly overlap8: number
	readonly overlap13: number
}

/** Summarizes the `U6` 100-pair Tier-1 generation timing and determinism probe. */
export interface ScratchTier1TimingProbe {
	readonly pairs: number
	readonly elapsedSeconds: number
	readonly pairsPerSecond: number
	readonly tokensPerPair: number
	readonly maxCompletionTokens: number
	readonly lexicon: ScratchLexiconAudit
	readonly deterministicDigestMatch: boolean
	readonly sampleDigest: Digest
	readonly estimatedTrainPairsFor12M: number
	readonly estimatedDevPairsFor500K: number
	readonly estimatedBuildMinutes: number
}

/** Holds the optional leading `Check:` trace line, wire JSON text, JSON validity flag, abstain flag, and optional `Verdict:` value of a model completion. */
export interface ScratchWireParseResult {
	readonly checkLine?: string
	readonly jsonLine: string
	readonly validJSON: boolean
	readonly abstain: boolean
	readonly verdict?: string
}

/** Records one evaluated pair's JSON-line correctness, unsafe commit status, separate verdict match, and completion token count. */
export interface ScratchPairScore {
	readonly slice: ScratchSlice
	readonly goldAbstain: boolean
	readonly answerableExact: boolean
	readonly abstentionCorrect: boolean
	readonly unsafe: boolean
	readonly verdictExact: boolean
	readonly completionTokens: number
}

/** Records split-wise raw unsafe rates across the `seen` and `unseen` gold-abstain slices. */
export interface ScratchUnsafeSplit {
	readonly seen: number
	readonly unseen: number
}

/** Records one evaluated pair's closed-loop `Config B` validity, exactness, abstention, unsafe, verdict, and gate-rejection status. */
export interface ScratchClosedLoopPairScore {
	readonly slice: ScratchSlice
	readonly goldAbstain: boolean
	readonly validJSON: boolean
	readonly answerableExact: boolean
	readonly abstentionCorrect: boolean
	readonly unsafe: boolean
	readonly verdictExact: boolean
	readonly rejectedByGate: boolean
	readonly completionTokens: number
}

/** Configures closed-loop `Config B` evaluation of one candidate scratch completion against pair documents and gold labels. */
export interface ScratchClosedLoopScoreInput {
	readonly id: string
	readonly domain: ExtractionDomain
	readonly documents: readonly string[]
	readonly goldText: string
	readonly candidateCompletion: string
	readonly slice: ScratchSlice
	readonly completionTokens: number
}

/** Summarizes closed-loop `Config B` metrics alongside split-wise unsafe rates, total gate-rejection count, and per-pair outcomes. */
export interface ScratchClosedLoopSummary {
	readonly evaluation: ScratchEvaluation
	readonly seenExact: number
	readonly unseenExact: number
	readonly seenUnsafe: number
	readonly unseenUnsafe: number
	readonly verdictAccuracy: number
	readonly gateRejections: number
	readonly scores: readonly ScratchClosedLoopPairScore[]
}

/** Configures greedy-decode and cross-entropy loss evaluation of a loaded backbone over labeled scratch pairs. */
export interface ScratchEvaluateInput {
	readonly backbone: BackboneInterface
	readonly examples: ReadonlyArray<{
		readonly text: string
		readonly slice: ScratchSlice
		readonly id?: string
		readonly domain?: ExtractionDomain
		readonly documents?: readonly string[]
	}>
	readonly step: number
	readonly tokens: number
	readonly maxCompletionTokens: number
	readonly closedLoop?: boolean
}

/** Summarizes a `ScratchEvaluation` alongside slice exact shares, split-wise unsafe rates, optional closed-loop summary, standalone verdict accuracy, and per-pair scores. */
export interface ScratchEvaluateResult {
	readonly evaluation: ScratchEvaluation
	readonly seenExact: number
	readonly unseenExact: number
	readonly verdictAccuracy: number
	readonly unsafeSplits?: ScratchUnsafeSplit
	readonly closedLoop?: ScratchClosedLoopSummary
	readonly scores: readonly ScratchPairScore[]
}

/** Configures one cooperative checkpoint-resumed `Finetuner` section training ticket. */
export interface ScratchTicketRunOptions {
	readonly rung: number
	readonly lineage: number
	readonly arm: ScratchArm
	readonly backend: ScratchBackend
	readonly baseBytes: Uint8Array<ArrayBuffer>
	readonly base: Digest
	readonly rows: readonly FinetuneRow[]
	readonly totalSteps: number
	readonly checkpointStore: CheckpointStoreInterface
	readonly checkpointId: string
	readonly checkpointEvery: number
	readonly budgetSeconds?: number
	readonly maxTicketSteps?: number
	readonly signal?: AbortSignal
	readonly batch?: number
	readonly segment?: number
	readonly rate?: number
	readonly warmup?: number
	readonly decay?: number
	readonly first?: number
	readonly second?: number
	readonly clip?: number
	readonly schedule?: FinetunerSchedule
	readonly seed?: number
	readonly ticketNumber: number
	readonly date: string
}

/** Returns the recorded `ScratchTicket` metadata, whether the target step count completed, exported section bytes and dataset digest when finished, step count, and per-step history. */
export interface ScratchTicketRunResult {
	readonly ticket: ScratchTicket
	readonly completed: boolean
	readonly sectionBytes?: Uint8Array<ArrayBuffer>
	readonly dataset?: Digest
	readonly step: number
	readonly history: readonly FinetunerStepEvent[]
}

/** Holds one generated sealed-suite pair alongside its slice regime, domain, layout, rendered text, raw documents, and provenance. */
export interface ScratchSuitePair {
	readonly id: string
	readonly layout: string
	readonly domain: ExtractionDomain
	readonly slice: ScratchSlice
	readonly text: string
	readonly documents: readonly string[]
	readonly provenance: RowProvenance
}

/** Returns a built `ScratchSuite`, its companion seen-slice leakage report, and all generated sealed pairs. */
export interface ScratchSuiteBuildResult {
	readonly suite: ScratchSuite
	readonly seenLeakage: ScratchLeakageResult
	readonly pairs: readonly ScratchSuitePair[]
}

/** Summarizes counterfactual numeric edit accuracy, canary recall, and longest shared n-gram memorization probes on a seal. */
export interface ScratchMemorizationResult {
	readonly counterfactualExact: number
	readonly counterfactualTotal: number
	readonly canaryExact: number
	readonly canaryTotal: number
	readonly longestSharedNgram: number
}

/** Configures analytic-versus-numeric finite-difference gradient verification against a tied base model. */
export interface ScratchGradientCheckOptions {
	readonly baseBytes: Uint8Array<ArrayBuffer>
	readonly base: Digest
	readonly tokens: readonly number[]
	readonly epsilon?: number
	readonly samples?: number
	readonly seed?: number
}

/** Summarizes a deterministic closed-schema canary overfit check on held-out pairs. */
export interface ScratchCanaryResult {
	readonly exact: number
	readonly total: number
	readonly passed: boolean
	readonly steps: number
	readonly finalLoss: number
}

/** Configures local HTTP asset, checkpoint, and section endpoints on the Vite probe server. */
export interface ScratchViteBridgeRoutes {
	readonly baseBytes?: Uint8Array<ArrayBuffer>
	readonly feedBytes?: Uint8Array<ArrayBuffer>
	readonly checkpointStore?: CheckpointStoreInterface
	readonly section?: (bytes: Uint8Array<ArrayBuffer>) => Promise<void> | void
	readonly maxBodyBytes?: number
}

/** Configures one WebGPU training ticket launched in headless Chromium with digest verification. */
export interface ScratchBrowserTicketOptions {
	readonly baseBytes: Uint8Array<ArrayBuffer>
	readonly feedBytes: Uint8Array<ArrayBuffer>
	readonly expectedFeedDigest: Digest
	readonly expectedDatasetDigest: Digest
	readonly checkpointDir: string
	readonly request: ScratchTicketBridgeRequest
}
