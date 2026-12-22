import type { CardAbstain, CardBucket, CardCell } from './types.ts'

/** Names the transparency card schema version of `eval-hardening-ruling.md` §3. */
export const CARD_SCHEMA = 'orkestrel.transparency-card/v1'

/** Marks a sealed cell whose value the card withholds. */
export const CARD_SUPPRESSED = 'suppressed'

/** Fixes the count under which a non-zero sealed cell is withheld. */
export const CARD_CELL_FLOOR = 5

/** Fills the digest slot of a draft while its claims are checked, before the digest exists. */
export const CARD_BLANK_DIGEST = '0'.repeat(64)

/** Lists the evaluation modes a card can report. */
export const CARD_MODES = Object.freeze([
	'dev',
	'canary_holdout',
	'sealed_look_1',
	'sealed_look_2',
] as const)

/** Lists the artifact categories a card can describe. */
export const CARD_CATEGORIES = Object.freeze(['model', 'adapter'] as const)

/** Lists the weight formats an artifact can ship in. */
export const CARD_FORMATS = Object.freeze(['F32', 'F16', 'BF16', 'Q8_0', 'Q4_K_M'] as const)

/** Lists the tied-head formats an artifact can ship. */
export const CARD_HEADS = Object.freeze(['Q6_K', 'Q8_0', 'F32', 'BF16', 'untied'] as const)

/** Lists the admitted tokenizer vocabulary sizes. */
export const CARD_VOCABULARIES = Object.freeze([16_384, 32_768] as const)

/** Lists the roles a suite can hold. */
export const CARD_ROLES = Object.freeze([
	'primary_promotion',
	'smoke_regression_only',
	'anchor',
	'sealed',
] as const)

/** Lists the 12 primary failure buckets of `browser-1b-v3-eval-spec.md` §2.6.6, in order. */
export const CARD_BUCKETS = Object.freeze([
	'invalid_output',
	'positional_operands',
	'ungrounded_constant',
	'wrong_cell',
	'wrong_period',
	'unit_or_scale',
	'wrong_operator',
	'reversed_operands',
	'wrong_intent',
	'missed_abstain',
	'false_abstain',
	'other',
] as const)

/** Withholds every primary failure bucket at the same time. */
export const CARD_SUPPRESSED_BUCKETS: Readonly<Record<CardBucket, CardCell>> = Object.freeze({
	invalid_output: CARD_SUPPRESSED,
	positional_operands: CARD_SUPPRESSED,
	ungrounded_constant: CARD_SUPPRESSED,
	wrong_cell: CARD_SUPPRESSED,
	wrong_period: CARD_SUPPRESSED,
	unit_or_scale: CARD_SUPPRESSED,
	wrong_operator: CARD_SUPPRESSED,
	reversed_operands: CARD_SUPPRESSED,
	wrong_intent: CARD_SUPPRESSED,
	missed_abstain: CARD_SUPPRESSED,
	false_abstain: CARD_SUPPRESSED,
	other: CARD_SUPPRESSED,
})

/** Withholds every abstention count, and every ratio computed from them. */
export const CARD_SUPPRESSED_ABSTAIN: CardAbstain = Object.freeze({
	precision: CARD_SUPPRESSED,
	recall: CARD_SUPPRESSED,
	f1: CARD_SUPPRESSED,
	falseAbstain: CARD_SUPPRESSED,
	missedAbstain: CARD_SUPPRESSED,
})

/** Lists the failure tags that can overlap each other and any bucket. */
export const CARD_TAGS = Object.freeze([
	'signFlip',
	'cueAbsorption',
	'scopeViolation',
	'hallucinatedApi',
	'nodeBoundaryLeak',
] as const)

/** Lists the forgetting domains, each measured in bits per byte. */
export const CARD_DOMAINS = Object.freeze(['prose', 'code', 'reasoning', 'tables', 'web'] as const)

/** Lists the perturbations a card reports. */
export const CARD_PERTURBATIONS = Object.freeze([
	'columns',
	'rows',
	'delimiter',
	'rephrase',
	'distractor',
	'whitespace',
	'casing',
] as const)

/** Lists the runtime context lengths a card can report. */
export const CARD_CONTEXTS = Object.freeze([2_048, 4_096, 8_192] as const)

/** Lists the sealed look counter readings. */
export const CARD_LOOKS = Object.freeze(['0/2', '1/2', '2/2'] as const)

/** Fixes the minimum calibration rows. */
export const CARD_CALIBRATION_ROWS = 1_000

/** Fixes the minimum risk-coverage points. */
export const CARD_CURVE_POINTS = 5

/** Fixes the minimum windows per forgetting domain. */
export const CARD_DOMAIN_WINDOWS = 200

/** Fixes the minimum paired quantization rows for promotion. */
export const CARD_QUANTIZATION_ROWS = 1_000

/** Fixes the minimum paired quantization rows for a `Q4_K_M` artifact. */
export const CARD_Q4_ROWS = 600

/** Bounds the length of a free-text card or ledger label. */
export const CARD_LABEL_LIMIT = 160

/** Holds the standard normal quantile of a two-sided 95% interval. */
export const CARD_WILSON_QUANTILE = 1.959963984540054

/** Bounds the difference between a stated metric and its recomputation. */
export const CARD_METRIC_TOLERANCE = 0.000001

/** Bounds the difference between a stated MiB sum and its parts, each rounded to two decimals. */
export const CARD_MEMORY_TOLERANCE = 0.02

/** Fixes the selection reads one suite admits per rung. */
export const DEV_READ_LIMIT = 20

/** Fixes the first selection read that carries a penalty. */
export const DEV_READ_PENALTY_START = 9
