import type { JudgeQuestion } from '@orkestrel/agent'
import type { FinetunerPreferenceOptions } from '@orkestrel/train'
import type { StudyLoRASpec } from '../shared/index.ts'
import type { PreferenceArmName } from './types.ts'
import { REWRITE_SEQUENCE_LIMIT } from '../rewrite/index.ts'
import { STUDY_QWEN35_LORA_TARGETS } from '../shared/index.ts'

/** Holds the deterministic seed driving Wave 3B pair blinding, head fitting, and controls. */
export const PREFERENCE_STUDY_SEED = 20_261_207

/** Holds the Wave 3B study date stamped on `results.json`. */
export const PREFERENCE_STUDY_DATE = '2026-12-06'

/** Holds the deterministic generator identifier stamped on `results.json`. */
export const PREFERENCE_STUDY_GENERATOR = 'orkestrel-train-preference-v1'

/** Holds the number of swapped repeat self-consistency checks required by the preference matrix. */
export const PREFERENCE_REPEAT_COUNT = 30

/** Holds the minimum fraction of swapped repeat pairs required for `'steady'` consistency (`>= 24/30`). */
export const PREFERENCE_REPEAT_MIN_RATE = 0.8

/** Holds the transformer layer depth used when embedding preference pairs for `Trainer`. */
export const PREFERENCE_HEAD_DEPTH = 12

/** Holds the stratified fold count (`>= 3`) passed to `Trainer` for group-preserving CV. */
export const PREFERENCE_HEAD_FOLDS = 5

/** Holds the stratified repeat count passed to `Trainer`. */
export const PREFERENCE_HEAD_REPEATS = 1

/** Holds candidate L2 regularization penalties scanned by `Trainer` cross-validation. */
export const PREFERENCE_HEAD_PENALTIES: readonly number[] = Object.freeze([0.01, 0.1, 1, 10])

/** Defines the binary blind-slot preference classification question evaluated by the `judge` head. */
export const PREFERENCE_HEAD_QUESTION: JudgeQuestion = Object.freeze({
	form: 'choice',
	instructions: 'Which summary is preferred?',
	criteria: Object.freeze({
		first: 'The first summary is preferred.',
		second: 'The second summary is preferred.',
	}),
})

/** Configures shared LoRA rank-8 optimization parameters across ORPO, SimPO, and shuffled preference arms. */
export const PREFERENCE_LORA_SPEC: StudyLoRASpec = Object.freeze({
	rank: 8,
	alpha: 16,
	targets: STUDY_QWEN35_LORA_TARGETS,
	optimizer: Object.freeze({
		rate: 0.000015,
		warmup: 4,
		schedule: 'cosine',
		clip: 1,
		decay: 0.01,
	}),
	loop: Object.freeze({
		epochs: 1,
		batch: 1,
		steps: 30,
		segment: 64,
		limit: REWRITE_SEQUENCE_LIMIT,
		seed: PREFERENCE_STUDY_SEED,
	}),
})

/** Holds the ORPO hyperparameter configuration tested on WebGPU. */
export const PREFERENCE_ORPO_OPTIONS: FinetunerPreferenceOptions = Object.freeze({
	loss: 'orpo',
	weight: 0.1,
})

/** Holds the SimPO hyperparameter configuration tested on WebGPU. */
export const PREFERENCE_SIMPO_OPTIONS: FinetunerPreferenceOptions = Object.freeze({
	loss: 'simpo',
	beta: 2,
	margin: 0.5,
})

/** Caps the order-swap flip rate tolerated by `computePreferenceBias` for a `'met'` judge head. */
export const PREFERENCE_MAX_FLIP_RATE = 0.1

/** Caps the absolute slot-1 position lean tolerated by `computePreferenceBias` for a `'met'` judge head. */
export const PREFERENCE_MAX_POSITION_LEAN = 0.05

/** Lists canonical opening verdict cues for positive `'met'` outcomes checked by `scanRewriteRules`. */
export const PREFERENCE_RULE_CUES_MET: readonly string[] = Object.freeze([
	'holds',
	'passes',
	'is met',
])

/** Lists canonical opening verdict cues for negative `'unmet'` outcomes checked by `scanRewriteRules`. */
export const PREFERENCE_RULE_CUES_UNMET: readonly string[] = Object.freeze([
	'does not hold',
	'does not pass',
	'fails',
	'is not met',
])

/** Lists all arm identifiers emitted in `PreferenceStudyReport.arms`. */
export const PREFERENCE_ARM_NAMES: readonly PreferenceArmName[] = Object.freeze([
	'base',
	'f-star',
	'orpo',
	'simpo',
	'orpo-shuffled',
	'simpo-shuffled',
	'exact-stack',
])
