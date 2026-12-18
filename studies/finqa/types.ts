import type { JudgeQuestion } from '@orkestrel/agent'
import type { Digest } from '@orkestrel/infer'
import type { LogicalDefinition, ReasonResult, SymbolicDefinition } from '@orkestrel/reason'
import type {
	BootstrapResult,
	FinetuneRow,
	ProvenanceEntry,
	RowProvenance,
	SealedOverlapResult,
} from '@orkestrel/train'
import type { StudyCalibrationStats } from '../shared/index.ts'

/** Identifies one of the four FinQA study arms (`base`, `clean`, `raw`, or `shuffled`). */
export type FinQAArmName = 'base' | 'clean' | 'raw' | 'shuffled'

/** Holds one `@orkestrel/reason`-verified Stage 3 FinQA program mapping. */
export interface MappedFinQAReason {
	readonly kind: 'symbolic' | 'logical'
	readonly definition: SymbolicDefinition | LogicalDefinition
	readonly subject: Readonly<Record<string, number>>
	readonly glossaryLabels: Readonly<Record<string, string>>
	readonly result: ReasonResult
	readonly value: number | string
	readonly formula: string
	readonly primaryOperands: readonly number[]
}

/** Caches one live WebGPU FinQA arm evaluation alongside metadata binding it to a seal and loop budget. */
export interface CachedFinQAArm {
	readonly seal: Digest
	readonly baseDigest: Digest
	readonly steps: number
	readonly batch: number
	readonly metrics: FinQAArmMetrics
}

/** Carries one raw FinQA reasoning step from `qa.steps`. */
export interface FinQARawStep {
	/** Holds the step operator name with optional program suffix (for example `'divide1-1'`). */
	readonly op: string
	/** Holds the first operand string. */
	readonly arg1: string
	/** Holds the second operand string (or `'none'`). */
	readonly arg2: string
	/** Holds the recorded intermediate step result string. */
	readonly res: string
}

/** Carries the `qa` block of one raw FinQA record. */
export interface FinQARawQA {
	/** Holds the expert-written financial question. */
	readonly question: string
	/** Holds the expert-written surface answer string. */
	readonly answer: string
	/** Holds the program execution answer (`number` or `'yes'`/`'no'`). */
	readonly exe_ans: number | string
	/** Holds the optional structured reasoning steps. */
	readonly steps?: readonly FinQARawStep[]
	/** Holds the linearized DSL program string. */
	readonly program: string
	/** Holds the gold supporting sentences/table rows keyed by locator. */
	readonly gold_inds?: Readonly<Record<string, string>>
}

/** Carries one raw FinQA example as published in `train.json` or `dev.json`. */
export interface FinQARawRecord {
	/** Holds the unique FinQA record identifier. */
	readonly id: string
	/** Holds the filing path `<TICKER>/<YEAR>/page_<N>.pdf`. */
	readonly filename: string
	/** Holds preceding narrative sentences. */
	readonly pre_text: readonly string[]
	/** Holds following narrative sentences. */
	readonly post_text: readonly string[]
	/** Holds the structured 2D financial table rows. */
	readonly table: ReadonlyArray<readonly string[]>
	/** Holds the question, answers, steps, program, and gold evidence indicators. */
	readonly qa: FinQARawQA
}

/** Names one of the five FinQA outside-data pipeline stages. */
export type FinQADropStage = 'absorb' | 'distill' | 'map' | 'improve' | 'clean'

/** Names why a raw FinQA record or group was excluded during cleaning. */
export type FinQADropReason =
	| 'invalid-contract'
	| 'empty-steps'
	| 'unsupported-op'
	| 'table-lookup-miss'
	| 'invalid-operand'
	| 'non-numeric-answer'
	| 'reason-failure'
	| 'reason-value-mismatch'
	| 'improve-verify-fail'
	| 'hosted-marker'
	| 'exceeds-token-limit'
	| 'exact-duplicate'
	| 'near-duplicate'
	| 'group-duplicate'
	| 'sealed-overlap-13w'

/** Records a structured drop-with-reason entry in the FinQA refusal ledger. */
export interface FinQARefusalEntry {
	/** Holds the zero-based source index or `-1` when group-dropped later. */
	readonly index: number
	/** Holds the record identifier or filing group identifier. */
	readonly id: string
	/** Names the pipeline stage that refused the row. */
	readonly stage: FinQADropStage
	/** Names the canonical refusal reason. */
	readonly reason: FinQADropReason
	/** Holds a concise human-readable witness note. */
	readonly detail: string
}

/** Names one of four objective perturbation archetypes used for `discrepant` verification pairs. */
export type FinQACorruptionKind = 'sign' | 'swap' | 'scale100' | 'wrongCell'

/** Carries one Stage 3+4 verified FinQA record before split/dedup/seal. */
export interface FinQAVerifiedRecord {
	/** Holds the FinQA record identifier. */
	readonly id: string
	/** Holds the filing group `<TICKER>/<YEAR>`. */
	readonly group: string
	/** Holds the uppercase company ticker symbol `<TICKER>`. */
	readonly ticker: string
	/** Holds the compact gold evidence block. */
	readonly evidence: string
	/** Holds the financial question. */
	readonly question: string
	/** Holds `@orkestrel/reason`'s verified numeric or boolean value. */
	readonly reasonValue: number | string
	/** Holds the normalized executable step formula string. */
	readonly normalizedFormula: string
	/** Holds the canonical `@orkestrel/interpret` single-line statement verified by `Narrator.verify`. */
	readonly verifiedStatement: string
	/** Holds an alternative filing number for objective wrong-cell perturbation. */
	readonly tableDistractor?: number
}

/** Carries one clean or raw `finqa-verify` row with ground-truth label and metadata. */
export interface FinQAVerifyRow {
	/** Holds the unique example identifier (`<id>-verify`). */
	readonly id: string
	/** Holds the filing group identifier `<TICKER>/<YEAR>`. */
	readonly group: string
	/** Holds the company ticker `<TICKER>`. */
	readonly ticker: string
	/** Holds the prompt state text passed to `InferJudge`. */
	readonly state: string
	/** Holds the expected class key (`'consistent'` or `'discrepant'`). */
	readonly label: 'consistent' | 'discrepant'
	/** Names `'none'` for consistent rows or the objective corruption kind for discrepant rows. */
	readonly corruption: FinQACorruptionKind | 'none'
	/** Holds the normalized `finqa-calc` formula target when paired with a verified record. */
	readonly calcPrompt: string
	/** Holds the normalized calculation target string (`opChain -> value`). */
	readonly calcExpected: string
	/** Holds the ground-truth numeric or boolean answer. */
	readonly expectedValue: number | string
}

/** Carries one pinned raw source file metadata record in `seal.json`. */
export interface FinQASourcePin {
	/** Holds the filename (`train.json` or `dev.json`). */
	readonly name: string
	/** Holds the authoritative upstream HTTPS URL. */
	readonly url: string
	/** Holds the verified dataset licence identifier. */
	readonly licence: string
	/** Holds the exact UTF-8 byte length on disk. */
	readonly bytes: number
	/** Holds the raw record array count. */
	readonly rows: number
	/** Holds the lowercase 64-char SHA-256 hex digest of the raw JSON file. */
	readonly sha256: Digest
}

/** Carries the stage survival counts and sealed file metadata committed before FinQA training. */
export interface FinQASealManifest {
	/** Holds the FinQA seal manifest version (`1`). */
	readonly version: 1
	/** Holds the deterministic pipeline seed. */
	readonly seed: number
	/** Holds the seal date (`YYYY-MM-DD`). */
	readonly date: string
	/** Holds the verified dataset licence (`'CC-BY-4.0'`). */
	readonly licence: string
	/** Holds the local generator provenance tag. */
	readonly generator: string
	/** Holds the exact verification `JudgeQuestion` shared with `infer #25(c)`. */
	readonly question: JudgeQuestion
	/** Holds the pinned raw upstream FinQA source manifests. */
	readonly sources: readonly FinQASourcePin[]
	/** Holds stage-by-stage row accounting and refusal breakdown. */
	readonly stages: {
		readonly rawTotal: number
		readonly distilled: number
		readonly mappedReasonConfirmed: number
		readonly improvedReadbackPassed: number
		readonly trainCompanies: number
		readonly calCompanies: number
		readonly sealedCompanies: number
		readonly deduplicatedTrainRemoved: {
			readonly exact: number
			readonly near: number
			readonly grouped: number
		}
		readonly overlap13wRemoved: number
		readonly cleanTrainRows: number
		readonly rawTrainRows: number
		readonly calVerifyRows: number
		readonly sealedVerifyRows: number
		readonly refusalsByReason: Readonly<Record<string, number>>
	}
	/** Holds the company ticker lists verifying strict 3-way mutual exclusion. */
	readonly tickers: {
		readonly train: readonly string[]
		readonly cal: readonly string[]
		readonly sealed: readonly string[]
	}
	/** Holds token length histogram percentiles on the clean verify prompt set. */
	readonly tokenBudget: {
		readonly limit: number
		readonly withinLimit: number
		readonly totalScanned: number
		readonly maxTokensSeen: number
	}
	/** Holds SHA-256 digests of the gitignored JSONL + sidecar files under `tmp/studies/finqa/`. */
	readonly artifacts: Readonly<
		Record<string, { readonly bytes: number; readonly lines: number; readonly sha256: Digest }>
	>
	/** Holds the combined canonical SHA-256 digest binding all sealed outputs together. */
	readonly digest: Digest
}

/** Carries all complete in-memory Stage 1–5 FinQA artifacts and refusal ledgers. */
export interface FinQAPipelineBundle {
	/** Holds the admitted clean training rows with sidecar provenance verified. */
	readonly cleanTrainFinetune: readonly FinetuneRow[]
	/** Holds the raw baseline training rows with sidecar provenance verified. */
	readonly rawTrainFinetune: readonly FinetuneRow[]
	/** Holds the deterministic shuffled-label control training rows. */
	readonly shuffledTrainFinetune: readonly FinetuneRow[]
	/** Holds the sidecar provenance NDJSON entries for clean train rows. */
	readonly cleanProvenance: readonly ProvenanceEntry[]
	/** Holds the sidecar provenance NDJSON entries for raw train rows. */
	readonly rawProvenance: readonly ProvenanceEntry[]
	/** Holds the sealed evaluation verification rows from unseen companies. */
	readonly sealedVerifyRows: readonly FinQAVerifyRow[]
	/** Holds the sidecar provenance entries for the sealed evaluation rows. */
	readonly sealedProvenance: readonly ProvenanceEntry[]
	/** Holds 40 disjoint train-company verify rows used strictly for train-side readout calibration. */
	readonly calibrationRows: ReadonlyArray<Pick<FinQAVerifyRow, 'id' | 'group' | 'state' | 'label'>>
	/** Holds the 13-word sealed overlap verification report (`clean === true`). */
	readonly overlapReport: SealedOverlapResult
	/** Holds every dropped record refusal witness across Stages 2–5. */
	readonly refusals: readonly FinQARefusalEntry[]
	/** Holds one canonical provenance object matching `FINQA_LICENCE`. */
	readonly defaultProvenance: RowProvenance
	/** Holds the manifest written to `studies/finqa/seal.json`. */
	readonly manifest: FinQASealManifest
}

/** Carries evaluation metrics on the 200 sealed unseen-company FinQA rows for one arm. */
export interface FinQAArmMetrics {
	/** Names the evaluated arm (`'base'`, `'raw'`, `'clean'`, or `'shuffled'`). */
	readonly arm: 'base' | 'raw' | 'clean' | 'shuffled'
	/** Holds optional training wall-clock time in milliseconds (`null` for `base`). */
	readonly trainMs: number | null
	/** Holds optional mean optimizer step duration in milliseconds (`null` for `base`). */
	readonly meanStepMs: number | null
	/** Holds optional mean backward accumulate duration in milliseconds (`null` for `base`). */
	readonly meanAccumulateMs: number | null
	/** Holds optional peak WebGPU VRAM delta reported during training (`null` for `base`). */
	readonly peakVramBytes: number | null
	/** Holds final step loss (`null` for `base`). */
	readonly lastLoss: number | null
	/** Holds calibrated verification accuracy (`finqa-verify`). */
	readonly verifyAccuracy: number
	/** Holds raw uncalibrated argmax verification accuracy (`p >= 0.5`). */
	readonly uncalibratedVerifyAccuracy: number
	/** Holds verification ROC AUC (`p(consistent)`). */
	readonly verifyAuc: number
	/** Holds Brier score and ECE over verification probabilities. */
	readonly verifyCalibration: StudyCalibrationStats
	/** Holds false-consistent error count per perturbation kind. */
	readonly falseConsistentByKind: Readonly<Record<FinQACorruptionKind, number>>
	/** Holds generative calculation parseable validity rate (`finqa-calc`). */
	readonly calcParseableRate: number
	/** Holds generative calculation `@orkestrel/reason`-checked numeric agreement rate. */
	readonly calcExactRate: number
	/** Holds the share of raw generative `finqa-calc` outputs emitting `<think>`. */
	readonly thinkLeakRate: number
	/** Holds mean inference latency per verify row in milliseconds. */
	readonly meanEvalMs: number
	/** Holds per-row binary `0/1` verification correctness flags in sealed row order. */
	readonly verifyCorrectFlags: readonly number[]
	/** Holds per-row `consistent` predicted probabilities in sealed row order. */
	readonly verifyConsistentProbs: readonly number[]
}

/** Carries the complete FinQA outside-data pipeline evaluation report in `studies/finqa/results.json`. */
export interface FinQAEvalReport {
	/** Holds the report schema version (`1`). */
	readonly version: 1
	/** Binds to `studies/finqa/seal.json` manifest digest. */
	readonly seal: Digest
	/** Holds the evaluation run date (`YYYY-MM-DD`). */
	readonly date: string
	/** Holds the base model SHA-256 digest (`Qwen3.5-0.8B Q8_0`). */
	readonly baseDigest: Digest
	/** Holds the LoRA hyperparameter specification used for all trained arms. */
	readonly lora: {
		readonly rank: number
		readonly alpha: number
		readonly targets: readonly string[]
		readonly steps: number
		readonly batch: number
		readonly limit: number
	}
	/** Holds the four sealed arm readings (`base`, `raw`, `clean`, `shuffled`). */
	readonly arms: {
		readonly base: FinQAArmMetrics
		readonly raw: FinQAArmMetrics
		readonly clean: FinQAArmMetrics
		readonly shuffled: FinQAArmMetrics
	}
	/** Holds cluster-aware paired bootstrap intervals clustered by filing group. */
	readonly comparisons: {
		readonly cleanVsBase: BootstrapResult
		readonly cleanVsRaw: BootstrapResult
		readonly cleanVsShuffled: BootstrapResult
	}
}

/** Names where an operand number in a FinQA program prediction originated. */
export type FinQAOperandOrigin = 'source' | 'question' | 'note' | 'constant' | 'none'

/** Represents one token match emitted by a deterministic numeric scanner. */
export interface FinQANumberMatch {
	readonly raw: string
	readonly value?: number
	readonly unreadable?: string
}

/** Scans numeric tokens and magnitudes out of raw text. */
export type FinQANumberScanner = (text: string) => readonly FinQANumberMatch[]

/** Carries source body, question text, external side-note text, and first cue number split out of a FinQA prompt. */
export interface FinQASegmentedPrompt {
	readonly sourceText: string
	readonly questionText: string
	readonly notesText: string
	readonly cueValue: number | null
	readonly boundary: 'segmented' | 'unknown'
}

/** Summarizes deterministic SourceOnly operand grounding checks against the source document body. */
export interface FinQASourceGroundingResult {
	readonly bodyGrounded: boolean
	readonly fullPromptGrounded: boolean
	readonly yearScaleCollision: boolean
	readonly operandOrigins: readonly FinQAOperandOrigin[]
	readonly cueOnlyOperand: boolean
}

/** Represents a program-first L2 FinQA JSON candidate record. */
export interface FinQAProgramRecord {
	readonly abstain: boolean
	readonly op?: string | null
	readonly operands?: readonly number[] | null
	readonly answer?: number | null
	readonly reason?: string | null
}

/** Configures optional source-body segmentation, numeric scanner injection, and Stage-1 escalation rules for SourceOnly checks. */
export interface FinQASourceOnlyOptions {
	readonly explicitSourceText?: string
	readonly scanTextNumbers?: FinQANumberScanner
	/** Zero-based stage index at/above which uncorroborated abstention returns terminal `'conflict'` (default: `0`). */
	readonly terminalAbstainStage?: number
	/** Deterministic contradiction check allowing earlier stages to emit `'conflict'` when proven against `sourceText`. */
	readonly confirmConflict?: (
		sourceText: string,
		candidate: Readonly<Record<string, unknown>>,
	) => boolean
}

/** Reports deterministic SourceOnly operand-grounding and `@orkestrel/reason` execution results. */
export interface FinQASourceOnlyResult {
	readonly valid: boolean
	readonly abstained: boolean
	readonly executed?: number
	readonly grounding?: FinQASourceGroundingResult
	readonly faults: readonly string[]
}
