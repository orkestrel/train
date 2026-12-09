import type { AdapterTarget } from '@orkestrel/infer'
import type { SymmetryConditionName, SymmetryCueKind } from './types.ts'
import { EXTRACTION_THINK_TOTAL_LIMIT } from '../extraction/constants.ts'

/** Identifies the third revision (`v3`) of the symmetric-template extraction stress study. */
export const SYMMETRY_STUDY_VERSION = 3

/** Holds the deterministic PRNG seed for `v3` subject and distractor generation. */
export const SYMMETRY_STUDY_SEED = 20261209

/** Names the `globalThis` bridge key for `v3` WebGPU browser execution. */
export const SYMMETRY_BRIDGE_KEY = 'symmetryStudyBridge'

/** Names the `globalThis` readiness flag for `v3` WebGPU browser execution. */
export const SYMMETRY_BRIDGE_READY_KEY = 'symmetryStudyBridgeReady'

/** Serves the browser harness module from the `v3` study runner server. */
export const SYMMETRY_BROWSER_HTML =
	'<!doctype html><html><body><script type="module" src="/studies/symmetry/browser.ts"></script></body></html>'

/** Lists the four symmetric-stress phrasing regimes in canonical order. */
export const SYMMETRY_CUES: readonly SymmetryCueKind[] = Object.freeze([
	'matched',
	'dual',
	'revised',
	'clean',
])

/** Lists the eight experimental condition keys in canonical evaluation order. */
export const SYMMETRY_CONDITION_NAMES: readonly SymmetryConditionName[] = Object.freeze([
	'baseDirect',
	'baseThink',
	'v2DirectAdapter',
	'directAdapter',
	'thinkAdapter',
	'shuffledThink',
	'directThenThink',
	'baseThenThink',
])

/** Maps each `v3` condition key to its human-readable display label. */
export const SYMMETRY_CONDITION_LABELS: Readonly<Record<SymmetryConditionName, string>> =
	Object.freeze({
		baseDirect: 'Base (direct)',
		baseThink: 'Base (think)',
		v2DirectAdapter: 'v2 Direct adapter',
		directAdapter: 'Direct adapter (v3)',
		thinkAdapter: 'Think adapter (v3)',
		shuffledThink: 'Shuffled control (think)',
		directThenThink: 'Direct, then think',
		baseThenThink: 'Base, then think',
	})

/** Holds the per-domain counts for symmetric-stress regimes and clean normals across splits. */
export const SYMMETRY_QUOTAS = Object.freeze({
	trainRegimePerPolarity: 14,
	trainCleanPerDomain: 12,
	anchorPerDomain: 12,
	evalRegimePerPolarity: 6,
	evalCleanPerDomain: 6,
})

/** Matches conflict or disagreement cues excluding benign `"both"`. */
export const SYMMETRY_DISPUTE_CUE_PATTERN =
	/\b(?:conflict|conflicting|conflicts|disagree|disagrees|disagreement|contradict|contradicts|contradictory|unreconciled|unresolved|unclear|mismatch|discrepancy|either|versus|vs\.?|differ|differs|differing|inconsistent|dispute|disputed|ambiguous)\b/iu

/** Matches comparative or change telltale words excluded from symmetric `matched` and `dual` regimes. */
export const SYMMETRY_TELLTALE_PATTERN =
	/\b(?:same|identical|unchanged|consistent|matching|matched|whereas|different|changed|increased|decreased|rose|dropped|fell|agrees|agree|agreed|disagrees|disagree)\b/iu

/** Matches the required morning time-slot token for `matched` passages. */
export const SYMMETRY_MORNING_PATTERN = /\bmorning\b/iu

/** Matches the required afternoon time-slot token for `matched` passages. */
export const SYMMETRY_AFTERNOON_PATTERN = /\bafternoon\b/iu

/** Matches the required `"audit log"` source label for `dual` passages. */
export const SYMMETRY_AUDIT_LOG_PATTERN = /\baudit\s+log\b/iu

/** Matches the required `"station memo"` source label for `dual` passages. */
export const SYMMETRY_STATION_MEMO_PATTERN = /\bstation\s+memo\b/iu

/** Sets the minimum acceptable paraphrase yield after six generation rounds before halting. */
export const SYMMETRY_MIN_PARAPHRASE_YIELD = 0.25

/** Sets the maximum allowed number-blind BoW logistic accuracy on `matched` + `dual` splits. */
export const SYMMETRY_MAX_BOW_ACCURACY = 0.65

/** Sets the deterministic BoW logistic audit optimization hyperparameters. */
export const SYMMETRY_BOW_AUDIT_CONFIG = Object.freeze({
	steps: 300,
	learningRate: 0.25,
	l2: 0.01,
})

/** Sets the maximum WebGPU paraphrase generation rounds before checking yield gates. */
export const SYMMETRY_MAX_PARAPHRASE_ROUNDS = 32

/** Sets the context window ceiling for `v3` WebGPU inference (`1024` tokens). */
export const SYMMETRY_CONTEXT_LIMIT = 1024

/** Sets the sequence token ceiling for `v3` WebGPU LoRA fine-tuning (`512` tokens). */
export const SYMMETRY_TRAIN_LIMIT = 512

/** Lists the canonical LoRA projection targets used across `Qwen3.5-0.8B` adapters. */
export const SYMMETRY_QWEN35_LORA_TARGETS: readonly AdapterTarget[] = Object.freeze([
	'attn_qkv',
	'ssm_out',
	'attn_q',
	'attn_v',
	'attn_output',
	'ffn_down',
])

/** Sets the `v3` WebGPU LoRA fine-tuning hyperparameters (`162` steps at `batch = 2`). */
export const SYMMETRY_LORA_CONFIG: {
	readonly rank: number
	readonly alpha: number
	readonly targets: readonly AdapterTarget[]
	readonly rate: number
	readonly warmup: number
	readonly schedule: 'cosine' | 'constant'
	readonly clip: number
	readonly decay: number
	readonly epochs: number
	readonly batch: number
	readonly steps: number
	readonly segment: number
	readonly limit: number
	readonly seed: number
	readonly generationThinkTotalLimit: number
} = Object.freeze({
	rank: 8,
	alpha: 16,
	targets: SYMMETRY_QWEN35_LORA_TARGETS,
	rate: 2e-4,
	warmup: 12,
	schedule: 'cosine',
	clip: 1,
	decay: 0.01,
	epochs: 1,
	batch: 2,
	steps: 162,
	segment: 64,
	limit: SYMMETRY_TRAIN_LIMIT,
	seed: SYMMETRY_STUDY_SEED,
	generationThinkTotalLimit: EXTRACTION_THINK_TOTAL_LIMIT,
})

/** Lists split-disjoint prose style instructions shared symmetrically by normal and abstain pairs. */
export const SYMMETRY_STYLE_POOLS: Readonly<
	Record<'train' | 'seen' | 'unseen', readonly string[]>
> = Object.freeze({
	train: Object.freeze([
		'Format as a terse harbor-desk ledger sentence.',
		'Format as a plain operations clerk bulletin note.',
		'Format as a compact two-sentence dockside log.',
		'Format as a brisk administrative intake summary.',
		'Format as a factual single-paragraph compliance record.',
		'Format as a dry tabular-prose dispatch line.',
	]),
	seen: Object.freeze([
		'Write as a terse shift handover note.',
		'Write as a compact supervisor log.',
		'Write as a brief port-archive entry.',
		'Write as a concise customs desk note.',
		'Write as a short field-inspector digest.',
		'Write as a crisp compliance record.',
	]),
	unseen: Object.freeze([
		'Compose as a terse terminal dispatch note.',
		'Compose as a compact freight-gate notice.',
		'Compose as a brief regional safety log.',
		'Compose as a concise permit desk entry.',
		'Compose as a short outbound clearance note.',
		'Compose as a crisp field-station bulletin.',
	]),
})

/** Sets the pre-registered thresholds for the `v3` symmetric-template stress study. */
export const SYMMETRY_THRESHOLDS: Readonly<Record<string, number | boolean>> = Object.freeze({
	provenanceAllValid: true,
	hostedMarkerCountMax: 0,
	trainOverlapExactMax: 0,
	trainOverlapThirteenWordMax: 0,
	trainOverlapEightWordMax: 0,
	bowSymmetricSeenMax: SYMMETRY_MAX_BOW_ACCURACY,
	bowSymmetricUnseenMax: SYMMETRY_MAX_BOW_ACCURACY,
	paraphraseYieldMin: SYMMETRY_MIN_PARAPHRASE_YIELD,
	evidenceControlRejectMin: 1,
	thinkAdapterAdmittedMin: 0.9,
	thinkAdapterTruncatedMax: 0,
	thinkAdapterNaturalCloseRateMin: 0.9,
	adapterMaxBytes: 16 * 1024 * 1024,
})
