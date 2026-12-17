import type { JudgeInterface, JudgeQuestion } from '@orkestrel/agent'
import type {
	AdapterTarget,
	Calibration,
	Digest,
	HeadRecord,
	SectionFormat,
} from '@orkestrel/infer'
import type {
	FinetuneRow,
	FinetunerCheckpointOptions,
	FinetunerOptions,
	TrainerLabel,
	TrainerRow,
	TrainerSelection,
} from '@orkestrel/train'

/** Names one of the two study base models evaluated in `studies/`. */
export type StudyModelKey = 'smollm2' | 'qwen35'

/** Configures HTTP checkpoint saving and explicit resume behavior for study fine-tuning. */
export type StudyCheckpointOptions = Omit<FinetunerCheckpointOptions, 'store' | 'resume'> & {
	/** Holds whether training resumes from an existing checkpoint matching `id`. */
	readonly resume: boolean
}

/** Configures the target HTTP origin for {@link StudyHTTPCheckpointStore}. */
export interface StudyHTTPCheckpointStoreOptions {
	/** Holds the origin prefix for `/scratch-checkpoint` requests (`undefined` for same-origin). */
	readonly origin?: string
}

/** Configures persistent checkpoint hosting on `openStudyWebGpuSession`. */
export interface StudyWebGpuSessionOptions {
	/** Holds checkpoint persistence settings mounted under `/scratch-checkpoint`. */
	readonly checkpoint?: {
		/** Holds the directory on disk where `FileCheckpointStore` saves GGUF training checkpoints. */
		readonly directory: string
	}
}

/** Describes the outcome of reading a bounded HTTP request body from an incoming Node stream. */
export type StudyHTTPBodyResult =
	| {
			/** Indicates the full request body was read within the configured byte limit. */
			readonly ok: true
			/** Holds the copied contiguous `ArrayBuffer`-backed payload bytes. */
			readonly bytes: Uint8Array<ArrayBuffer>
	  }
	| {
			/** Indicates the request headers or body violated framing or byte limits. */
			readonly ok: false
			/** Holds the HTTP refusal status code (`400` malformed, `413` oversized). */
			readonly status: 400 | 413
			/** Holds the human-readable refusal reason returned to the caller. */
			readonly message: string
			/** Indicates the refusal completed without premature client socket destruction. */
			readonly aborted: false
	  }
	| {
			/** Indicates the client disconnected or aborted mid-transfer before completion. */
			readonly ok: false
			/** Indicates the transfer aborted prematurely and must not mutate store state. */
			readonly aborted: true
	  }

/** Describes the persisted GGUF training checkpoint state on disk. */
export type StudyResumeCheckpointState = 'absent' | 'partial' | 'final'

/** Describes the presence and cryptographic integrity state of an exported artifact or metadata file. */
export type StudyResumeArtifactState = 'absent' | 'valid' | 'corrupt' | 'mismatched'

/** Describes the persisted NDJSON evaluation progress log state on disk. */
export type StudyResumeProgressState =
	| 'absent'
	| 'partial'
	| 'complete'
	| 'truncatedTail'
	| 'corruptInterior'

/** Captures the observed resume inputs used by {@link resolveStudyResumePlan}. */
export interface StudyResumeState {
	/** Holds whether existing checkpoint, adapter, metadata, and progress state are resumed. */
	readonly resume: boolean
	/** Holds the observed step-checkpoint state on disk. */
	readonly checkpoint: StudyResumeCheckpointState
	/** Holds the observed exported adapter file integrity against expected metadata. */
	readonly adapter: StudyResumeArtifactState
	/** Holds the observed training metadata integrity against feed/config/step expectations. */
	readonly metadata: StudyResumeArtifactState
	/** Holds the observed evaluation progress log state under the verified adapter and evaluation digest. */
	readonly progress: StudyResumeProgressState
}

/** Identifies the next stage selected for a resumable study run. */
export type StudyResumeStage =
	| 'trainFresh'
	| 'trainResume'
	| 'exportOnly'
	| 'evalResume'
	| 'evalDone'
	| 'refuse'

/** Identifies how cached evaluation rows initialize the next pass. */
export type StudyResumeProgressMode = 'clear' | 'loadPartial' | 'loadComplete' | 'refuse'

/** Identifies the operational action accompanying a resolved study resume plan. */
export type StudyResumeAction = 'execute' | 'heal' | 'refuse'

/** Carries the deterministic next stage, progress initialization, and action returned by {@link resolveStudyResumePlan}. */
export interface StudyResumePlan {
	/** Holds the selected execution stage. */
	readonly stage: StudyResumeStage
	/** Holds how cached evaluation progress rows initialize the next pass. */
	readonly progress: StudyResumeProgressMode
	/** Holds whether execution proceeds normally, heals a truncated tail, or refuses. */
	readonly action: StudyResumeAction
	/** Holds the concise human-readable rationale explaining the chosen transition. */
	readonly reason: string
}

/** Configures shared LoRA adapter architecture and optimization hyperparameters across studies. */
export interface StudyLoRASpec {
	readonly rank: number
	readonly alpha: number
	readonly targets: readonly AdapterTarget[]
	readonly optimizer: StudyWebGpuFinetuneRequest['optimizer']
	readonly loop: StudyWebGpuFinetuneRequest['loop']
}

/** Configures a WebGPU adapter or section fine-tuning request dispatched to Chromium. */
export interface StudyWebGpuFinetuneRequest {
	/** Selects the base GGUF model key. */
	readonly modelKey: StudyModelKey
	/** Selects adapter or section retraining mode. */
	readonly mode: 'adapter' | 'section'
	/** Holds admitted fine-tuning rows with verified provenance. */
	readonly rows: readonly FinetuneRow[]
	/** Configures LoRA rank, alpha, and projection targets when `mode === 'adapter'`. */
	readonly adapter?: {
		readonly rank: number
		readonly alpha: number
		readonly targets: readonly AdapterTarget[]
	}
	/** Configures LISA or static block retraining when `mode === 'section'`. */
	readonly section?: {
		readonly blocks?: number
		readonly interval?: number
		readonly layers?: readonly number[]
		readonly targets: readonly AdapterTarget[]
		readonly norms: boolean
		readonly format: SectionFormat
	}
	/** Configures AdamW optimization hyperparameters. */
	readonly optimizer: {
		readonly rate: number
		readonly warmup: number
		readonly schedule: 'cosine' | 'constant'
		readonly clip: number
		readonly decay: number
	}
	/** Configures batching, step budget, sequence limit, and held-fold slicing. */
	readonly loop: {
		readonly epochs: number
		readonly batch: number
		readonly steps: number
		readonly segment: number
		readonly limit: number
		readonly seed: number
		readonly folds?: number
		readonly fold?: number
	}
	/** Configures optional reference-free preference loss (`orpo` or `simpo`). */
	readonly preference?: FinetunerOptions['preference']
	/** Configures optional HTTP checkpoint saving and resume for long runs. */
	readonly checkpoint?: StudyCheckpointOptions
}

/** Carries the exported artifact handle, base digest, serialized GGUF bytes, and loss summary from WebGPU training. */
export interface StudyWebGpuFinetuneResult {
	/** Holds the pinned base GGUF SHA-256 digest returned by the fitter. */
	readonly base: Digest
	/** Holds the in-browser artifact identifier registered for subsequent inference. */
	readonly handle: string
	/** Holds the exported GGUF v3 adapter or section patch bytes. */
	readonly bytes: Uint8Array<ArrayBuffer>
	/** Holds the wall-clock duration of `Finetuner.execute` in milliseconds. */
	readonly trainMs: number
	/** Holds the peak WebGPU VRAM allocation delta measured during training when available. */
	readonly peakVramBytes: number | null
	/** Holds mean step wall-clock duration in milliseconds from `Finetuner` lifecycle telemetry. */
	readonly meanStepMs: number | null
	/** Holds mean backward accumulate duration in milliseconds from `Finetuner` telemetry. */
	readonly meanAccumulateMs: number | null
	/** Holds the initial step training loss when steps ran from scratch (`undefined` on resume or `0` steps). */
	readonly firstLoss?: number
	/** Holds the final step training loss when optimization steps ran (`undefined` when `0` steps ran). */
	readonly lastLoss?: number
	/** Holds the optimizer step index reached at the end of execution when reported. */
	readonly step?: number
	/** Holds whether execution resumed from a persisted checkpoint when reported. */
	readonly resumed?: boolean
	/** Holds the initial step preference objective loss when preference optimization ran. */
	readonly firstPreferenceLoss?: number
	/** Holds the final step preference objective loss when preference optimization ran. */
	readonly lastPreferenceLoss?: number
	/** Holds mean step batch win rate (`chosenNll < rejectedNll`) when preference optimization ran. */
	readonly meanStepWinRate?: number
	/** Holds the held fold row indexes excluded from optimization. */
	readonly held: readonly number[]
}

/** Carries one state/question pair scored through `createInferJudge({ backbone, readout: true })`. */
export interface StudyWebGpuJudgeItem {
	/** Holds the caller-assigned row identifier. */
	readonly id: string
	/** Holds the state text supplied to `JudgeInterface.ask`. */
	readonly state: string
	/** Holds the `@orkestrel/agent` decision question answered over constrained log-likelihood. */
	readonly question: JudgeQuestion
}

/** Configures a batch of WebGPU `InferJudge(readout: true)` evaluations. */
export interface StudyWebGpuJudgeRequest {
	/** Selects the base GGUF model key. */
	readonly modelKey: StudyModelKey
	/** Holds an optional registered adapter handle bound before scoring. */
	readonly handle?: string
	/** Holds an optional scale multiplier applied to the registered adapter. */
	readonly scale?: number
	/** Holds the maximum sequence length allocated on the WebGPU forward engine. */
	readonly limit: number
	/** Holds whether strict deterministic arithmetic is enabled (`false` uses fast WebGPU kernels). */
	readonly strict?: boolean
	/** Holds the state/question pairs to score sequentially. */
	readonly items: readonly StudyWebGpuJudgeItem[]
}

/** Carries one item's calibrated `InferJudge` choice distribution and latency. */
export interface StudyWebGpuJudgeEntry {
	/** Holds the item identifier matching `StudyWebGpuJudgeItem.id`. */
	readonly id: string
	/** Holds the candidate key holding the highest probability. */
	readonly winner: string
	/** Holds the exact per-key normalized probability map emitted by `InferJudge`. */
	readonly probabilities: Readonly<Record<string, number>>
	/** Holds the wall-clock duration of this item's `ask` call in milliseconds. */
	readonly ms: number
}

/** Carries all per-item readout results and aggregate timing from a WebGPU `InferJudge` batch. */
export interface StudyWebGpuJudgeOutcome {
	/** Holds the base GGUF digest reported by the loaded backbone. */
	readonly base: Digest
	/** Holds aggregate wall-clock milliseconds for the batch. */
	readonly totalMs: number
	/** Holds per-item distributions in request order. */
	readonly items: readonly StudyWebGpuJudgeEntry[]
}

/** Carries one prompt and optional sampling configuration for WebGPU text generation. */
export interface StudyWebGpuGenerateItem {
	/** Holds the caller-assigned row identifier. */
	readonly id: string
	/** Holds the prompt text encoded by the model's tokenizer. */
	readonly prompt: string
	/** Holds the maximum token budget generated for this prompt. */
	readonly maxTokens: number
	/** Holds the sampling temperature (`0` selects greedy `advance`). */
	readonly temperature?: number
	/** Holds optional `topK` cut when `temperature > 0`. */
	readonly topK?: number
	/** Holds optional deterministic seed when `temperature > 0`. */
	readonly seed?: number
	/** Holds an optional early-stop pattern tested on decoded output text. */
	readonly stopPattern?: string
}

/** Configures a batch of WebGPU generation calls. */
export interface StudyWebGpuGenerateRequest {
	/** Selects the base GGUF model key. */
	readonly modelKey: StudyModelKey
	/** Holds an optional registered adapter or section handle. */
	readonly handle?: string
	/** Holds an optional adapter scale override. */
	readonly scale?: number
	/** Holds the maximum sequence length allocated on the WebGPU forward engine. */
	readonly limit: number
	/** Holds whether strict deterministic arithmetic is enabled. */
	readonly strict?: boolean
	/** Holds prompts to generate sequentially. */
	readonly items: readonly StudyWebGpuGenerateItem[]
}

/** Carries one generated completion string and timing reading. */
export interface StudyWebGpuGenerateEntry {
	/** Holds the request item identifier. */
	readonly id: string
	/** Holds the decoded generated completion text. */
	readonly text: string
	/** Holds the count of emitted tokens. */
	readonly tokens: number
	/** Holds the wall-clock duration of generation in milliseconds. */
	readonly ms: number
}

/** Carries aggregate and per-prompt WebGPU generation outcomes. */
export interface StudyWebGpuGenerateOutcome {
	/** Holds the base GGUF digest reported by the loaded backbone. */
	readonly base: Digest
	/** Holds aggregate wall-clock duration in milliseconds. */
	readonly totalMs: number
	/** Holds generated completions in request order. */
	readonly items: readonly StudyWebGpuGenerateEntry[]
}

/** Configures batch embedding extraction on WebGPU, optionally under a registered adapter. */
export interface StudyWebGpuEmbedRequest {
	/** Selects the base GGUF model key. */
	readonly modelKey: StudyModelKey
	/** Holds the transformer layer depth passed to `backbone.embed`. */
	readonly depth: number
	/** Holds the maximum sequence length allocated on the WebGPU forward engine. */
	readonly limit: number
	/** Holds an optional registered adapter handle applied before embedding. */
	readonly handle?: string
	/** Holds the state texts embedded in input order. */
	readonly states: readonly string[]
}

/** Carries WebGPU pooled state embeddings and aggregate latency. */
export interface StudyWebGpuEmbedOutcome {
	/** Holds the base GGUF digest reported by the loaded backbone. */
	readonly base: Digest
	/** Holds aggregate embedding duration in milliseconds. */
	readonly totalMs: number
	/** Holds one normalized pooled embedding vector per input state. */
	readonly features: readonly Float32Array[]
}

/** Configures frozen-feature `Trainer` head fitting on the active WebGPU backbone. */
export interface StudyWebGpuTrainHeadRequest {
	/** Selects the base GGUF model key. */
	readonly modelKey: StudyModelKey
	/** Holds the transformer layer depth passed to `backbone.embed`. */
	readonly depth: number
	/** Holds the maximum sequence length allocated on the WebGPU forward engine. */
	readonly limit: number
	/** Holds the head classification question. */
	readonly question: JudgeQuestion
	/** Holds the optional binary target label for noul heads. */
	readonly target?: string
	/** Holds the stratified fold count (`>= 3`). */
	readonly folds?: number
	/** Holds the repeat count (`>= 1`). */
	readonly repeats?: number
	/** Holds the deterministic CV split seed. */
	readonly seed?: number
	/** Holds candidate L2 regularization strengths evaluated inside CV. */
	readonly penalties?: readonly number[]
	/** Holds an optional registered adapter handle applied before embedding. */
	readonly handle?: string
	/** Holds an optional adapter scale override. */
	readonly scale?: number
	/** Holds the labeled training rows. */
	readonly rows: readonly TrainerRow[]
}

/** Carries serialized head GGUF bytes and CV metadata returned by `Trainer.execute`. */
export interface StudyWebGpuTrainHeadResult {
	/** Holds the base GGUF digest reported by the loaded backbone. */
	readonly base: Digest
	/** Holds the serialized `HeadGGUF` bytes consumable by `createHead`. */
	readonly bytes: Uint8Array<ArrayBuffer>
	/** Holds the embedded `orkestrel.*` head metadata record. */
	readonly record: HeadRecord
	/** Holds per-label CV AUC and operating table summaries. */
	readonly labels: readonly TrainerLabel[]
	/** Holds CV penalty selection readings when multiple penalties were scanned. */
	readonly selection: readonly TrainerSelection[]
	/** Holds held calibration split indexes excluded from fitting. */
	readonly held: readonly number[]
	/** Holds total training wall-clock duration in milliseconds. */
	readonly trainMs: number
}

/** Configures target-domain `calibrateHead` over an existing serialized decision head on WebGPU. */
export interface StudyWebGpuCalibrateHeadRequest {
	/** Selects the base GGUF model key. */
	readonly modelKey: StudyModelKey
	/** Holds the maximum sequence length allocated on the WebGPU forward engine. */
	readonly limit: number
	/** Holds serialized `HeadGGUF` bytes loaded for frozen-weight calibration. */
	readonly headBytes: Uint8Array<ArrayBuffer>
	/** Holds the head classification question matching the source head. */
	readonly question: JudgeQuestion
	/** Holds the optional binary target label for noul heads. */
	readonly target?: string
	/** Holds an optional registered adapter handle applied before embedding. */
	readonly handle?: string
	/** Holds an optional adapter scale override. */
	readonly scale?: number
	/** Holds the target-domain labelled rows used to refit temperature and bias. */
	readonly rows: readonly TrainerRow[]
}

/** Carries recalibrated head bytes, frozen record metadata, and before/after calibration states. */
export interface StudyWebGpuCalibrateHeadResult {
	/** Holds the base GGUF digest reported by the loaded backbone. */
	readonly base: Digest
	/** Holds the recalibrated `HeadGGUF` bytes consumable by `createHead`. */
	readonly bytes: Uint8Array<ArrayBuffer>
	/** Holds the updated embedded `orkestrel.*` head metadata record. */
	readonly record: HeadRecord
	/** Holds the source head calibration prior to target recalibration. */
	readonly before: Calibration
	/** Holds the fitted target-domain temperature and per-label biases. */
	readonly calibration: Calibration
	/** Holds per-label ROC AUC and operating tables on `rows`. */
	readonly labels: readonly TrainerLabel[]
	/** Holds total recalibration wall-clock duration in milliseconds. */
	readonly calibrateMs: number
}

/** Configures batch scoring of a serialized GGUF `Head` over WebGPU `InferJudge`. */
export interface StudyWebGpuEvalHeadRequest {
	/** Selects the base GGUF model key. */
	readonly modelKey: StudyModelKey
	/** Holds the maximum sequence length allocated on the WebGPU forward engine. */
	readonly limit: number
	/** Holds serialized `HeadGGUF` bytes loaded through `createHead`. */
	readonly headBytes: Uint8Array<ArrayBuffer>
	/** Holds an optional registered adapter handle bound before scoring. */
	readonly handle?: string
	/** Holds an optional adapter scale override. */
	readonly scale?: number
	/** Holds whether strict deterministic arithmetic is enabled. */
	readonly strict?: boolean
	/** Holds items scored through `createInferJudge({ backbone, heads: [head] })`. */
	readonly items: readonly StudyWebGpuJudgeItem[]
}

/** Carries one prompt and chosen/rejected completion pair scored by token cross-entropy NLL. */
export interface StudyWebGpuScorePairItem {
	/** Holds the caller-assigned pair identifier. */
	readonly id: string
	/** Holds the shared prompt prefix text. */
	readonly prompt: string
	/** Holds the preferred completion text. */
	readonly chosen: string
	/** Holds the dispreferred completion text. */
	readonly rejected: string
}

/** Configures a batch of WebGPU pairwise completion NLL scoring calls. */
export interface StudyWebGpuScorePairsRequest {
	/** Selects the base GGUF model key. */
	readonly modelKey: StudyModelKey
	/** Holds an optional registered adapter or section handle. */
	readonly handle?: string
	/** Holds an optional adapter scale override. */
	readonly scale?: number
	/** Holds the maximum sequence length allocated on the WebGPU forward engine. */
	readonly limit: number
	/** Holds whether strict deterministic arithmetic is enabled. */
	readonly strict?: boolean
	/** Holds the chosen/rejected completion pairs to score sequentially. */
	readonly items: readonly StudyWebGpuScorePairItem[]
}

/** Carries mean token cross-entropy NLL and win indicator for one chosen/rejected pair. */
export interface StudyWebGpuScorePairEntry {
	/** Holds the request pair identifier. */
	readonly id: string
	/** Holds mean per-token cross-entropy NLL of the chosen completion. */
	readonly chosenNll: number
	/** Holds mean per-token cross-entropy NLL of the rejected completion. */
	readonly rejectedNll: number
	/** Holds chosen completion token count. */
	readonly chosenTokens: number
	/** Holds rejected completion token count. */
	readonly rejectedTokens: number
	/** Holds `rejectedNll - chosenNll` (positive when chosen has lower NLL). */
	readonly margin: number
	/** True when `chosenNll < rejectedNll`. */
	readonly won: boolean
	/** Holds the wall-clock duration for scoring this pair in milliseconds. */
	readonly ms: number
}

/** Carries aggregate and per-pair WebGPU pairwise NLL scoring outcomes. */
export interface StudyWebGpuScorePairsOutcome {
	/** Holds the base GGUF digest reported by the loaded backbone. */
	readonly base: Digest
	/** Holds aggregate wall-clock duration in milliseconds. */
	readonly totalMs: number
	/** Holds per-pair NLL scoring entries in request order. */
	readonly items: readonly StudyWebGpuScorePairEntry[]
}

/** Exposes a persistent headless Chromium WebGPU study session for training, inference, and readout. */
export interface StudyWebGpuSession {
	/** Runs one `Finetuner` adapter or section fit and registers the artifact in-page. */
	readonly finetune: (request: StudyWebGpuFinetuneRequest) => Promise<StudyWebGpuFinetuneResult>
	/** Registers externally built adapter GGUF bytes in-page and returns its handle. */
	readonly registerAdapter: (bytes: Uint8Array<ArrayBuffer>) => Promise<string>
	/** Fits and calibrates a decision head over WebGPU backbone embeddings. */
	readonly trainHead: (request: StudyWebGpuTrainHeadRequest) => Promise<StudyWebGpuTrainHeadResult>
	/** Recalibrates temperature and biases of an existing decision head over target-domain WebGPU embeddings. */
	readonly calibrateHead: (
		request: StudyWebGpuCalibrateHeadRequest,
	) => Promise<StudyWebGpuCalibrateHeadResult>
	/** Evaluates a fitted decision head on WebGPU through `createHead` and `InferJudge`. */
	readonly evalHead: (request: StudyWebGpuEvalHeadRequest) => Promise<StudyWebGpuJudgeOutcome>
	/** Scores decision questions through `createInferJudge({ backbone, readout: true })`. */
	readonly judgeReadout: (request: StudyWebGpuJudgeRequest) => Promise<StudyWebGpuJudgeOutcome>
	/** Generates completions greedily or through seeded sampling on WebGPU. */
	readonly generate: (request: StudyWebGpuGenerateRequest) => Promise<StudyWebGpuGenerateOutcome>
	/** Scores chosen/rejected completion pairs by mean token cross-entropy NLL on WebGPU. */
	readonly scorePairs: (
		request: StudyWebGpuScorePairsRequest,
	) => Promise<StudyWebGpuScorePairsOutcome>
	/** Extracts pooled embeddings on WebGPU, optionally through a registered adapter. */
	readonly embed: (request: StudyWebGpuEmbedRequest) => Promise<StudyWebGpuEmbedOutcome>
	/** Releases loaded WebGPU models and in-page artifact handles. */
	readonly clear: () => Promise<void>
	/** Shuts down Chromium, the local Vite server, and the GGUF file server. */
	readonly destroy: () => Promise<void>
}

/** Selects CPU-only or GPU-enabled execution for an isolated Ollama daemon. */
export type StudySystemOneDevice = 'cpu' | 'gpu'

/** Configures an isolated Ollama `/v1/systemone` daemon instance. */
export interface StudySystemOneOptions {
	readonly model?: string
	readonly device?: StudySystemOneDevice
	readonly timeout?: number
	readonly env?: NodeJS.ProcessEnv
}

/** Exposes an isolated `ollama.exe` daemon serving a local model over `/v1/systemone`. */
export interface StudySystemOneDaemon {
	/** Holds the dedicated loopback origin (`http://127.0.0.1:<port>`, never `11434`). */
	readonly origin: string
	/** Holds the temporary `OLLAMA_MODELS` directory storing the manifest and hard-linked blobs. */
	readonly modelsDir: string
	/** Holds the served Ollama model tag. */
	readonly model: string
	/** Holds the execution device mode (`'cpu'` or `'gpu'`). */
	readonly device: StudySystemOneDevice
	/** Holds the bound `@orkestrel/agent` System One judge targeting `model`. */
	readonly judge: JudgeInterface
	/** Terminates the isolated Ollama process tree and deletes its temporary directory. */
	readonly destroy: () => Promise<void>
}

/** Carries proper scoring and confidence calibration metrics for a probabilistic prediction set. */
export interface StudyCalibrationStats {
	/** Holds the mean multi-class or binary Brier score (lower is better). */
	readonly brier: number
	/** Holds the binned Expected Calibration Error (lower is better). */
	readonly ece: number
}
