import type { LedgerCategory } from '@orkestrel/agent'
import type { Calibration, Digest } from '@orkestrel/infer'
import type {
	BootstrapResult,
	ProvenanceEntry,
	RowProvenance,
	TrainerLabel,
} from '@orkestrel/train'
import type { StudyCalibrationStats } from '../shared/index.ts'

/** Names one operational domain split in the non-hosted register benchmark (`infer #25(b)`). */
export type DecisionRegisterDomain =
	| 'logistics'
	| 'facilities'
	| 'inventory'
	| 'procurement'
	| 'treasury'
	| 'payroll'
	| 'customs'
	| 'warranty'

/** Names one hard-negative archetype tested against `correction` classification (`infer #25(b)`). */
export type DecisionHardNegativeArchetype =
	| 'none'
	| 'confirmation'
	| 'receipt'
	| 'authorization'
	| 'instruction'

/** Holds operational phrasebook fields describing one register domain. */
export interface DecisionDomainContext {
	readonly domain: DecisionRegisterDomain
	readonly unit: string
	readonly artifact: string
	readonly partner: string
	readonly codePrefix: string
}

/** Carries one deterministic row of the non-hosted operational register (`register-train` or `register-sealed`). */
export interface DecisionRegisterRow {
	/** Holds the unique deterministic row identifier. */
	readonly id: string
	/** Holds whether this row belongs to the training pool or the unseen sealed domains. */
	readonly split: 'train' | 'sealed'
	/** Names the operational domain (`logistics`–`procurement` for train; `treasury`–`warranty` for sealed). */
	readonly domain: DecisionRegisterDomain
	/** Holds the group identifier used for group-preserving fold splits and cluster bootstraps. */
	readonly group: string
	/** Names the true `@orkestrel/agent` `LEDGER_CATEGORIES` label for this message. */
	readonly category: LedgerCategory
	/** Holds whether `category === 'correction'`. */
	readonly isCorrection: boolean
	/** Marks whether this non-correction row intentionally includes correction-like keywords as a hard negative. */
	readonly hardNegative: boolean
	/** Names the hard-negative archetype (`'none'` when not a tagged hard negative). */
	readonly archetype: DecisionHardNegativeArchetype
	/** Holds the operational message text supplied as judge state. */
	readonly state: string
	/** Holds verified local deterministic provenance (never hosted). */
	readonly provenance: RowProvenance
}

/** Carries the manifest pinned in `studies/decisions/seal.json` before evaluating `infer #25(b)`. */
export interface DecisionRegisterSealManifest {
	/** Holds seal manifest schema version (`1`). */
	readonly version: 1
	/** Holds the deterministic generation seed. */
	readonly seed: number
	/** Holds the seal date (`YYYY-MM-DD`). */
	readonly date: string
	/** Holds the SPDX licence identifier. */
	readonly licence: string
	/** Holds the deterministic generator tag. */
	readonly generator: string
	/** Lists mutually exclusive train vs sealed domain sets. */
	readonly domains: {
		readonly train: readonly DecisionRegisterDomain[]
		readonly sealed: readonly DecisionRegisterDomain[]
	}
	/** Holds exact row counts across splits, categories, and tagged hard negatives. */
	readonly counts: {
		readonly trainRows: number
		readonly sealedRows: number
		readonly sealedCorrections: number
		readonly sealedHardNegatives: number
		readonly trainByCategory: Readonly<Record<LedgerCategory, number>>
		readonly sealedByCategory: Readonly<Record<LedgerCategory, number>>
		readonly hardNegativesByArchetype: Readonly<Record<DecisionHardNegativeArchetype, number>>
	}
	/** Holds SHA-256 digests and sizes of the gitignored JSONL + sidecar provenance files. */
	readonly artifacts: Readonly<
		Record<string, { readonly bytes: number; readonly lines: number; readonly sha256: Digest }>
	>
	/** Holds the combined canonical SHA-256 digest binding the sealed register dataset. */
	readonly digest: Digest
}

/** Carries the complete deterministic in-memory bundle for `register-train` and `register-sealed`. */
export interface DecisionRegisterBundle {
	readonly trainRows: readonly DecisionRegisterRow[]
	readonly sealedRows: readonly DecisionRegisterRow[]
	readonly trainProvenance: readonly ProvenanceEntry[]
	readonly sealedProvenance: readonly ProvenanceEntry[]
	readonly manifest: DecisionRegisterSealManifest
}

/** Captures cross-validated depth scan metrics for `Trainer` on train rows only. */
export interface DecisionDepthCvReading {
	readonly depth: number
	readonly cvAuc: number
	readonly cvAccuracy: number
	readonly penalty: number
	readonly trainMs: number
}

/** Captures sealed accuracy, calibration, WebGPU latency, and 15-worker CPU latency for Eval `(a)`. */
export interface DecisionEvalAArmMetrics {
	readonly model: 'smollm2:135m-instruct-q8_0' | 'qwen3.5:0.8b'
	readonly modelDigest: Digest
	readonly selectedDepth: number
	readonly cvScan: readonly DecisionDepthCvReading[]
	readonly trainMs: number
	readonly accuracy: number
	readonly auc: number
	/** Scores binary `met`/`unmet` head probability calibration on the sealed `studies/records` verdict split. */
	readonly calibration: StudyCalibrationStats
	readonly headLabels: readonly TrainerLabel[]
	readonly webgpuLatencyP50Ms: number
	readonly cpu15LatencyP50Ms: number
	readonly cpu15LatencyMeanMs: number
	readonly correctFlags: readonly number[]
	readonly metProbs: readonly number[]
}

/** Carries full evaluation `(a)` results comparing `Qwen3.5` head vs `SmolLM2` head on sealed `shipment+permit`. */
export interface DecisionEvalAReport {
	readonly sealRecordsDigest: Digest
	readonly sealedRowCount: number
	readonly smollm2: DecisionEvalAArmMetrics
	readonly qwen35: DecisionEvalAArmMetrics
	readonly qwenVsSmollm2: BootstrapResult
}

/** Names one of the seven arms evaluated in `infer #25(b)`. */
export type DecisionEvalBArmName =
	| 'keyword-floor'
	| 'tev1:0.8b'
	| 'smollm2-head'
	| 'qwen35-head'
	| 'qwen35-lora-readout'
	| 'qwen35-lora-head'
	| 'shuffled-control'

/** Carries full `@orkestrel/infer` `713e0af` binary correction-detection, calibration, and latency metrics for Eval `(b)`. */
export interface DecisionEvalBArmMetrics {
	readonly arm: DecisionEvalBArmName
	readonly selectedDepth: number | null
	readonly trainMs: number | null
	readonly accuracy: number
	readonly recall: number
	readonly precision: number
	readonly f1: number
	readonly falsePositiveRate: number
	readonly hardNegativeFpr: number
	readonly hardNegativeTotal: number
	readonly hardNegativeFalsePositives: number
	readonly auc: number
	/** Scores binary `correction` (`true`/`false`) probability calibration on the sealed `register-sealed` split. */
	readonly calibration: StudyCalibrationStats
	readonly latencyP50Ms: number
	readonly meanLatencyMs: number
	readonly correctFlags: readonly number[]
	readonly predictedCorrectionFlags: readonly number[]
	readonly correctionProbs: readonly number[]
}

/** Carries full evaluation `(b)` results across all seven register arms. */
export interface DecisionEvalBReport {
	readonly registerSealDigest: Digest
	readonly sealedRowCount: number
	readonly correctionCount: number
	readonly hardNegativeCount: number
	readonly arms: Readonly<Record<DecisionEvalBArmName, DecisionEvalBArmMetrics>>
	readonly comparisons: {
		readonly smollm2HeadVsTev1: BootstrapResult
		readonly qwen35HeadVsTev1: BootstrapResult
		readonly qwen35LoraHeadVsTev1: BootstrapResult
		readonly qwen35LoraReadoutVsTev1: BootstrapResult
		readonly qwen35HeadVsKeyword: BootstrapResult
		readonly qwen35LoraHeadVsKeyword: BootstrapResult
		readonly qwen35LoraHeadVsShuffled: BootstrapResult
	}
}

/** Carries per-arm verification, calibration, and latency metrics on the 200 sealed FinQA rows for Eval `(c)`. */
export interface DecisionEvalCArmMetrics {
	readonly arm: 'tev1:0.8b' | 'qwen35-base' | 'qwen35-raw' | 'qwen35-clean' | 'qwen35-shuffled'
	readonly verifyAccuracy: number
	readonly verifyAuc: number
	readonly calibration: StudyCalibrationStats
	readonly latencyP50Ms: number | null
	readonly meanLatencyMs: number
	readonly verifyCorrectFlags: readonly number[]
	readonly verifyConsistentProbs: readonly number[]
}

/** Carries full evaluation `(c)` results comparing `#6` Clean LoRA, `tev1:0.8b`, Raw, Base, and Shuffled on sealed FinQA. */
export interface DecisionEvalCReport {
	readonly finqaSealDigest: Digest
	readonly sealedRowCount: number
	readonly arms: {
		readonly tev1: DecisionEvalCArmMetrics
		readonly base: DecisionEvalCArmMetrics
		readonly raw: DecisionEvalCArmMetrics
		readonly clean: DecisionEvalCArmMetrics
		readonly shuffled: DecisionEvalCArmMetrics
	}
	readonly comparisons: {
		readonly cleanVsTev1: BootstrapResult
		readonly tev1VsBase: BootstrapResult
		readonly cleanVsBase: BootstrapResult
		readonly cleanVsRaw: BootstrapResult
		readonly cleanVsShuffled: BootstrapResult
	}
}

/** Captures baseline, calibrated, and shuffled-control metrics for one target-domain `calibrateHead` split. */
export interface DecisionRecalibrationSplitMetrics {
	readonly domain: 'permit' | 'audit'
	readonly calibrationRows: number
	readonly evalRows: number
	readonly beforeCalibration: Calibration
	readonly afterCalibration: Calibration
	readonly beforeAccuracy: number
	readonly afterAccuracy: number
	readonly beforeEce: number
	readonly afterEce: number
	readonly beforeBrier: number
	readonly afterBrier: number
	readonly aucBefore: number
	readonly aucAfter: number
	readonly shuffledAccuracy: number
	readonly shuffledEce: number
	readonly weightsPreserved: boolean
	readonly calibrateMs: number
}

/** Captures target-domain `calibrateHead` metrics for one base model across `permit` and `audit`. */
export interface DecisionRecalibrationModelReport {
	readonly model: 'smollm2:135m-instruct-q8_0' | 'qwen3.5:0.8b'
	readonly depth: number
	readonly permit: DecisionRecalibrationSplitMetrics
	readonly audit: DecisionRecalibrationSplitMetrics
}

/** Captures live WebGPU target-domain head recalibration verification across `SmolLM2` and `Qwen3.5`. */
export interface DecisionRecalibrationReport {
	readonly date: string
	readonly sealRecordsDigest: Digest
	readonly sealHoldoutDigest: Digest
	readonly smollm2: DecisionRecalibrationModelReport
	readonly qwen35: DecisionRecalibrationModelReport
}

/** Carries the top-level tracked report saved to `studies/decisions/results.json`. */
export interface DecisionsEvalSuiteReport {
	readonly version: 1
	readonly date: string
	readonly evalA: DecisionEvalAReport | null
	readonly evalB: DecisionEvalBReport | null
	readonly evalC: DecisionEvalCReport | null
	readonly recalibration?: DecisionRecalibrationReport
}
