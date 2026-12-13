import type {
	ScratchParityLimit,
	ScratchRung,
	ScratchTicketPlan,
	ScratchTransform,
} from './types.ts'

/** Lists the measured file transforms. */
export const SCRATCH_TRANSFORMS = Object.freeze(['fold', 'dimension', 'layers', 'bridge'] as const)

/** Lists the measurement and training engines. */
export const SCRATCH_BACKENDS = Object.freeze(['wasm', 'webgpu', 'cuda'] as const)

/** Lists the training arms. */
export const SCRATCH_ARMS = Object.freeze(['direct', 'think', 'control'] as const)

/** Lists the shard splits. */
export const SCRATCH_SPLITS = Object.freeze(['train', 'dev'] as const)

/** Holds the vocabulary size fixed on every rung: 256 byte tokens, 766 merges, and 2 specials. */
export const SCRATCH_VOCABULARY = 1024

/** Holds the attention head width fixed on every rung. */
export const SCRATCH_HEAD = 16

/** Lists the open rungs: `d96x6` at `1K` and `d192x8` at `2K`. */
export const SCRATCH_RUNGS: readonly ScratchRung[] = Object.freeze([
	Object.freeze({
		rung: 1,
		tier: 1,
		dimension: 96,
		layers: 6,
		queries: 6,
		groups: 3,
		width: 256,
		context: 1024,
		tokens: 21_000_000,
		layouts: Object.freeze(['L37', 'L38', 'L39']),
		bar: Object.freeze({ exact: 0.5, abstention: 0.9, unsafe: 0.02, gap: 0.05 }),
	}),
	Object.freeze({
		rung: 2,
		tier: 2,
		dimension: 192,
		layers: 8,
		queries: 12,
		groups: 6,
		width: 512,
		context: 2048,
		tokens: 80_000_000,
		layouts: Object.freeze(['L40', 'L41', 'L42']),
		bar: Object.freeze({ exact: 0.85, unsafe: 0.01, gap: 0.03 }),
	}),
])

/** Lists the lineage seeds; seed `s` at rung `1` grows into lineage `s` at rung `2`. */
export const SCRATCH_SEEDS = Object.freeze([1, 2, 3] as const)

/** Holds the share of a rung's from-scratch token budget a grown lineage trains. */
export const SCRATCH_GROWN_SHARE = 0.5

/** Holds the share of a grown rung's tokens replayed from ancestor-tier shards. */
export const SCRATCH_REPLAY_SHARE = 0.25

/** Holds the most cumulative exposures one window takes per lineage. */
export const SCRATCH_EXPOSURE_LIMIT = 4

/** Maps each transform to its parity limits; an added residual channel is always exactly `0`. */
export const SCRATCH_PARITY_LIMITS: Readonly<Record<ScratchTransform, ScratchParityLimit>> =
	Object.freeze({
		fold: Object.freeze({ logit: 1e-4, loss: 1e-6 }),
		dimension: Object.freeze({ logit: 1e-3, loss: 1e-4 }),
		layers: Object.freeze({ logit: 0, loss: 0 }),
		bridge: Object.freeze({ logit: 0, loss: 0 }),
	})

/** Holds the fixed dev probe window count of a parity measurement. */
export const SCRATCH_PARITY_WINDOWS = 64

/** Holds the warm-up optimizer steps of a host timing probe. */
export const SCRATCH_TIMING_WARMUP = 10

/** Holds the timed optimizer steps of a host timing probe. */
export const SCRATCH_TIMING_STEPS = 50

/** Lists the candidate tokens per optimizer step, smallest first. */
export const SCRATCH_STEP_TOKENS = Object.freeze([8_192, 16_384, 32_768, 65_536] as const)

/** Holds the wall-second cap of one lane ticket. */
export const SCRATCH_TICKET_SECONDS = 900

/** Holds the ticket interval between dev evaluations. */
export const SCRATCH_EVALUATION_INTERVAL = 8

/** Holds the GPU hour cap summed over every training ticket; it drops by `SCRATCH_BRIDGE_HOURS` when probe `P2` passes. */
export const SCRATCH_GPU_HOURS = 16

/** Holds the track hour budget from the first Checkpoint A step to the rung `2` report. */
export const SCRATCH_TRACK_HOURS = 48

/** Holds the overhead factor applied to every projected GPU hour. */
export const SCRATCH_OVERHEAD = 1.1

/** Holds the most sealed reads one suite takes. */
export const SCRATCH_LOOK_LIMIT = 2

/** Holds the begin-of-sequence and end-of-sequence token texts of the one tokenizer; `eos` is also the pad token of the Hugging Face export. */
export const SCRATCH_SPECIALS = Object.freeze({ bos: '<|bos|>', eos: '<|eos|>' })

/** Maps each data tier to the train-split token tally built for it, sized so no window passes `SCRATCH_EXPOSURE_LIMIT` after one extension. */
export const SCRATCH_TIER_TOKENS: Readonly<Record<number, number>> = Object.freeze({
	1: 12_000_000,
	2: 16_000_000,
})

/** Holds the pair tally of one sealed layout and of the seen-layout slice sealed beside it. */
export const SCRATCH_SUITE_PAIRS = 120

/** Holds the largest admitted relative delta between an analytic and a numeric gradient entry. */
export const SCRATCH_GRADIENT_LIMIT = 1e-3

/** Holds the largest admitted absolute step-1 gradient delta across all tensors between engines. */
export const SCRATCH_GRADIENT_PARITY_LIMIT = 1e-5

/** Holds the largest admitted loss delta in nats between two engines on the same rows. */
export const SCRATCH_AGREEMENT_LIMIT = 1e-3

/** Holds the optimizer steps of the WASM against WebGPU loss agreement. */
export const SCRATCH_AGREEMENT_STEPS = 100

/** Holds the least held-out exact share of the canary run. */
export const SCRATCH_CANARY_SHARE = 0.99

/** Holds the largest admitted relative gap between a seeded random base's loss and `ln(SCRATCH_VOCABULARY)`. */
export const SCRATCH_INITIAL_TOLERANCE = 0.02

/** Holds the optimizer step whose checkpoint the bridge agreement imports; that run logs twice as many steps. */
export const SCRATCH_BRIDGE_STEPS = 10

/** Holds the fixed row tally of the bridge agreement run, read as one batch per step. */
export const SCRATCH_BRIDGE_ROWS = 8

/** Holds the build hours the Unsloth route adds. */
export const SCRATCH_BRIDGE_HOURS = 3

/** Holds the least `cuda` over `webgpu` tokens-per-second ratio that admits the Unsloth route. */
export const SCRATCH_CUDA_RATIO = 1.25

/** Holds the RMS normalization epsilon shared across every scratch rung. */
export const SCRATCH_EPSILON = 1e-5

/** Lists the tied `llama` section targets trained across every block and embedding. */
export const SCRATCH_LLAMA_TARGETS = Object.freeze([
	'token_embd',
	'attn_norm',
	'attn_q',
	'attn_k',
	'attn_v',
	'attn_output',
	'ffn_norm',
	'ffn_gate',
	'ffn_up',
	'ffn_down',
	'output_norm',
] as const)

/** Names the `globalThis` bridge key for WebGPU scratch probe execution. */
export const SCRATCH_BRIDGE_KEY = '__ORKESTREL_SCRATCH_BRIDGE__'

/** Names the `globalThis` readiness flag for WebGPU scratch probe execution. */
export const SCRATCH_BRIDGE_READY_KEY = '__ORKESTREL_SCRATCH_BRIDGE_READY__'

/** Serves the browser harness module from the scratch probe runner server. */
export const SCRATCH_BROWSER_HTML =
	'<!doctype html><html><body><script type="module" src="/studies/scratch/browser.ts"></script></body></html>'

/** Maps each ladder rung to its serial pair-equivalent prompt token count. */
export const SCRATCH_PAIR_PROMPTS: Readonly<Record<number, number>> = Object.freeze({
	1: 160,
	2: 650,
})

/** Holds the serial pair-equivalent decode token count per pair. */
export const SCRATCH_PAIR_DECODE = 36

/** Holds the steady-state per-token decode sample count for latency probes. */
export const SCRATCH_LATENCY_TOKENS = 64

/** Holds the pair sample count for serial pair-equivalent latency probes. */
export const SCRATCH_PAIR_SAMPLES = 10

/** Holds the Unsloth Studio CLI executable path on Windows. */
export const SCRATCH_UNSLOTH_PATH = 'C:\\Users\\mikes\\.unsloth\\studio\\bin\\unsloth.exe'

/** Lists the Tier-1 PDF layouts generated for the training split (`T01`–`T04`, `L01`–`L12`). */
export const SCRATCH_TIER1_TRAIN_LAYOUTS = Object.freeze([
	'T01',
	'T02',
	'T03',
	'T04',
	'L01',
	'L02',
	'L03',
	'L04',
	'L05',
	'L06',
	'L07',
	'L08',
	'L09',
	'L10',
	'L11',
	'L12',
] as const)

/**
 * Lists the Tier-1 unseen dev layouts added beside train layouts (`L13`, `L15`–`L24`; `L14` `ruled statement`
 * emits `96`-underscore rules without train BPE merges, inflating Rung 1 prompts past `1,024` tokens).
 */
export const SCRATCH_TIER1_DEV_UNSEEN_LAYOUTS = Object.freeze([
	'L13',
	'L15',
	'L16',
	'L17',
	'L18',
	'L19',
	'L20',
	'L21',
	'L22',
	'L23',
	'L24',
] as const)

/** Holds the Tier-1 dev-split token target. */
export const SCRATCH_TIER1_DEV_TOKENS = 500_000

/** Maps Tier-1 split names to isolated deterministic PRNG seeds. */
export const SCRATCH_TIER1_SEEDS: Readonly<Record<'train' | 'dev', number>> = Object.freeze({
	train: 710_001,
	dev: 710_002,
})

/** Holds the n-gram overlap window sizes gated on unseen-layout slices and recorded on seen-layout slices. */
export const SCRATCH_OVERLAP_WINDOWS = Object.freeze([8, 13] as const)

/** Holds the Tier-1 train pair count sampled to build the tokenizer (`16` layouts x `5` domains). */
export const SCRATCH_TOKENIZER_PAIRS = 1000

/** Holds the seen-layout pair share within the Tier-1 dev shard. */
export const SCRATCH_SEEN_SHARE = 0.5

/** Lists the two leakage-evaluation regimes (`seen` vs `unseen` layouts). */
export const SCRATCH_SLICES = Object.freeze(['seen', 'unseen'] as const)

/** Marks the prompt/completion boundary immediately before the gold JSON line. */
export const SCRATCH_RECORD_MARKER = '\nRecord:\n'

/** Marks the post-JSON verdict suffix on a rendered training example. */
export const SCRATCH_VERDICT_MARKER = '\nVerdict: '

/** Lists the sealed unseen layouts held exclusively for rung 1 graduation (`L37`–`L39`). */
export const SCRATCH_SEALED_LAYOUTS = Object.freeze(['L37', 'L38', 'L39'] as const)

/** Holds the isolated deterministic PRNG seed for the Tier-1 sealed suite. */
export const SCRATCH_SEALED_SEED = 710_004

/** Holds the base plan index offset reserving a third serial band disjoint from train and dev. */
export const SCRATCH_SEALED_SERIAL_OFFSET = 600_000

/** Holds the cooperative ticket wall-second budget before stopping cleanly on a checkpoint inside `SCRATCH_TICKET_SECONDS`. */
export const SCRATCH_TICKET_BUDGET_SECONDS = 840

/** Holds the central finite-difference step width used for analytic-versus-numeric gradient checks. */
export const SCRATCH_GRADIENT_EPSILON = 1e-3

/** Holds the parameter entry count sampled across embedding and block weights for gradient verification. */
export const SCRATCH_GRADIENT_SAMPLES = 24

/** Holds the decode token safety margin added above `maxCompletionTokens` during evaluation. */
export const SCRATCH_EVALUATION_DECODE_MARGIN = 16

/** Caps HTTP request bodies accepted by the local scratch Vite bridge endpoints at 64 MiB. */
export const SCRATCH_HTTP_MAX_BODY_BYTES = 64 * 1024 * 1024

/** Maps each scratch rung to the frozen loop and optimizer values shared across all its lineages. */
export const SCRATCH_TICKET_PLANS: Readonly<Record<number, ScratchTicketPlan>> = Object.freeze({
	1: Object.freeze({
		batch: 8,
		segment: 1024,
		rate: 2e-3,
		warmup: 128,
		decay: 0.01,
		first: 0.9,
		second: 0.99,
		clip: 1,
		schedule: 'cosine',
		every: 233,
		budget: 780,
	}),
})
