import type { Digest } from '@orkestrel/infer'
import type { CorpusOverlap, RowProvenance } from '@orkestrel/train'
import type {
	SCRATCH_ARMS,
	SCRATCH_BACKENDS,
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

/** Exposes browser-side WebGPU timing and latency probes on `globalThis`. */
export interface ScratchBrowserBridgeInterface {
	timing(request: ScratchTimingProbeRequest): Promise<ScratchTimingProbeResult>
	latency(request: ScratchLatencyProbeRequest): Promise<ScratchLatencyProbeResult>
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
