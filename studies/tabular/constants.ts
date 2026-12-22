import type { CardBucket } from '../eval/types.ts'
import type { TabularForm, TabularRational, TabularRefusalCode, TabularScale } from './types.ts'

/** Names the program schema version of `browser-1b-v3-eval-spec.md` §2.6.2. */
export const TABULAR_SCHEMA = 'orkestrel.tabular-program/v1'

/** Lists the scales a value can state. */
export const TABULAR_SCALES = Object.freeze([
	'ones',
	'thousands',
	'millions',
	'billions',
	'percent',
	'percentage_points',
	'basis_points',
] as const)

/** Maps each scale to the exact factor that converts it to base units. */
export const TABULAR_SCALE_FACTORS: Readonly<Record<TabularScale, TabularRational>> = Object.freeze(
	{
		ones: Object.freeze({ num: 1n, den: 1n }),
		thousands: Object.freeze({ num: 1_000n, den: 1n }),
		millions: Object.freeze({ num: 1_000_000n, den: 1n }),
		billions: Object.freeze({ num: 1_000_000_000n, den: 1n }),
		percent: Object.freeze({ num: 1n, den: 100n }),
		percentage_points: Object.freeze({ num: 1n, den: 100n }),
		basis_points: Object.freeze({ num: 1n, den: 10_000n }),
	},
)

/**
 * Lists the derived value forms.
 *
 * @remarks
 * `amount` carries a unit. The other forms are dimensionless, and `difference` is the difference of
 * two unmarked ratios, so it can display as percentage points and never as percent.
 */
export const TABULAR_FORMS = Object.freeze([
	'amount',
	'ratio',
	'percent',
	'percentage_points',
	'basis_points',
	'difference',
] as const)

/** Maps each derived form to the answer scales it admits. */
export const TABULAR_FORM_SCALES: Readonly<Record<TabularForm, readonly TabularScale[]>> =
	Object.freeze({
		amount: Object.freeze<TabularScale[]>(['ones', 'thousands', 'millions', 'billions']),
		ratio: Object.freeze<TabularScale[]>(['ones', 'percent', 'basis_points']),
		percent: Object.freeze<TabularScale[]>(['percent']),
		percentage_points: Object.freeze<TabularScale[]>(['percentage_points']),
		basis_points: Object.freeze<TabularScale[]>(['basis_points']),
		difference: Object.freeze<TabularScale[]>(['ones', 'percentage_points', 'basis_points']),
	})

/** Lists the relations of a change. */
export const TABULAR_RELATIONS = Object.freeze([
	'temporal',
	'reverse_temporal',
	'comparison',
] as const)

/** Lists the signed readings of a change. */
export const TABULAR_INTENTS = Object.freeze(['change', 'decrease', 'magnitude'] as const)

/** Lists the relations of a quotient. */
export const TABULAR_DIVISIONS = Object.freeze(['part_of_whole', 'ratio', 'per_unit'] as const)

/** Lists the operators whose operands have no order. */
export const TABULAR_COMMUTATIVES = Object.freeze(['add', 'multiply', 'average'] as const)

/** Lists the operators that refuse positional operands. */
export const TABULAR_ASYMMETRIC_OPS: readonly string[] = Object.freeze([
	'minus',
	'divide',
	'percent_change',
])

/** Lists the member names that carry positional operands. */
export const TABULAR_POSITIONAL_KEYS: readonly string[] = Object.freeze(['args', 'operands'])

/** Lists the reasons a program can abstain. */
export const TABULAR_REASONS = Object.freeze([
	'missing_cell',
	'ambiguous_period',
	'unit_mismatch',
	'conflicting_rows',
	'undefined_base',
] as const)

/** Lists the closed constants, each tied to its purpose. */
export const TABULAR_INTRINSICS = Object.freeze([
	{ value: 1, purpose: 'unity' },
	{ value: 2, purpose: 'halving' },
	{ value: 4, purpose: 'quarters_per_year' },
	{ value: 12, purpose: 'months_per_year' },
	{ value: 100, purpose: 'percent_scale' },
	{ value: 365, purpose: 'days_per_year' },
	{ value: 1000, purpose: 'per_thousand' },
	{ value: 10000, purpose: 'basis_point_scale' },
] as const)

/** Matches a step id. */
export const TABULAR_ID_PATTERN = /^s[1-9][0-9]?$/

/** Fixes the most steps a program can hold. */
export const TABULAR_STEP_LIMIT = 12

/** Bounds the UTF-16 length of a program text. */
export const TABULAR_TEXT_LIMIT = 32_768

/** Bounds the decimal digits of a displayed answer. */
export const TABULAR_DIGIT_LIMIT = 30

/** Bounds the difference in days between two compared durations. */
export const TABULAR_DURATION_TOLERANCE = 7

/** Fixes the first whole number read as a calendar year. */
export const TABULAR_YEAR_FLOOR = 1_900n

/** Fixes the last whole number read as a calendar year. */
export const TABULAR_YEAR_CEILING = 2_100n

/** Holds the milliseconds of one UTC day. */
export const TABULAR_DAY_MS = 86_400_000

/** Lists the rounding rules. */
export const TABULAR_ROUNDINGS = Object.freeze(['half_away_from_zero', 'half_even'] as const)

/** Lists every refusal code. */
export const TABULAR_REFUSALS = Object.freeze([
	'invalid_program',
	'positional_operands',
	'missing_cell',
	'missing_passage',
	'ambiguous_source',
	'quote_mismatch',
	'period_mismatch',
	'unit_mismatch',
	'scale_mismatch',
	'constant_not_in_question',
	'constant_not_in_passage',
	'year_constant',
	'percent_kind_mismatch',
	'role_period_missing',
	'period_duration_mismatch',
	'role_period_inverted',
	'comparison_mislabeled',
	'relation_mismatch',
	'total_mismatch',
	'part_exceeds_whole',
	'undefined_operation',
	'negative_base',
] as const)

/** Maps each refusal code to its primary failure bucket. */
export const TABULAR_REFUSAL_BUCKETS: Readonly<Record<TabularRefusalCode, CardBucket>> =
	Object.freeze({
		invalid_program: 'invalid_output',
		positional_operands: 'positional_operands',
		missing_cell: 'wrong_cell',
		missing_passage: 'wrong_cell',
		ambiguous_source: 'wrong_cell',
		quote_mismatch: 'wrong_cell',
		period_mismatch: 'wrong_period',
		unit_mismatch: 'unit_or_scale',
		scale_mismatch: 'unit_or_scale',
		constant_not_in_question: 'ungrounded_constant',
		constant_not_in_passage: 'ungrounded_constant',
		year_constant: 'ungrounded_constant',
		percent_kind_mismatch: 'unit_or_scale',
		role_period_missing: 'wrong_period',
		period_duration_mismatch: 'wrong_period',
		role_period_inverted: 'reversed_operands',
		comparison_mislabeled: 'wrong_operator',
		relation_mismatch: 'wrong_operator',
		total_mismatch: 'wrong_cell',
		part_exceeds_whole: 'reversed_operands',
		undefined_operation: 'other',
		negative_base: 'other',
	})

/** Names the canonical unit of every dimensionless value. */
export const TABULAR_PURE_UNIT = 'ratio'

/** Lists the lowercase unit texts that name no dimension. */
export const TABULAR_PURE_NAMES: readonly string[] = Object.freeze([
	'',
	'1',
	'%',
	'ratio',
	'pure',
	'none',
	'percent',
	'percentage',
	'percentage point',
	'percentage_point',
	'pp',
	'basis point',
	'basis_point',
	'bps',
])

/** Maps a currency symbol to the codes it can stand for, most common first. */
export const TABULAR_CURRENCIES: Readonly<Record<string, readonly string[]>> = Object.freeze({
	$: Object.freeze(['USD', 'CAD', 'AUD', 'NZD', 'HKD', 'SGD', 'MXN']),
	'€': Object.freeze(['EUR']),
	'£': Object.freeze(['GBP']),
	'¥': Object.freeze(['JPY', 'CNY']),
})

/** Maps a normalized number suffix to its scale. A suffix outside this map is refused. */
export const TABULAR_SUFFIXES: ReadonlyMap<string, TabularScale> = new Map<string, TabularScale>([
	['thousand', 'thousands'],
	['million', 'millions'],
	['billion', 'billions'],
	['%', 'percent'],
	['percent', 'percent'],
	['per cent', 'percent'],
	['% point', 'percentage_points'],
	['percentage point', 'percentage_points'],
	['pp', 'percentage_points'],
	['basis point', 'basis_points'],
	['bp', 'basis_points'],
])

/** Maps each admitted number word to its value. */
export const TABULAR_WORDS: ReadonlyMap<string, bigint> = new Map<string, bigint>([
	['zero', 0n],
	['one', 1n],
	['two', 2n],
	['three', 3n],
	['four', 4n],
	['five', 5n],
	['six', 6n],
	['seven', 7n],
	['eight', 8n],
	['nine', 9n],
	['ten', 10n],
	['eleven', 11n],
	['twelve', 12n],
	['thirteen', 13n],
	['fourteen', 14n],
	['fifteen', 15n],
	['sixteen', 16n],
	['seventeen', 17n],
	['eighteen', 18n],
	['nineteen', 19n],
	['twenty', 20n],
	['thirty', 30n],
	['forty', 40n],
	['fifty', 50n],
	['sixty', 60n],
	['seventy', 70n],
	['eighty', 80n],
	['ninety', 90n],
	['hundred', 100n],
	['thousand', 1_000n],
	['million', 1_000_000n],
	['billion', 1_000_000_000n],
])

/** Matches an unsigned decimal with optional exponent, as JSON and plain figures write it. */
export const TABULAR_DECIMAL_PATTERN = /^([+-]?)(\d*)(?:\.(\d+))?(?:[eE]([+-]?\d{1,3}))?$/u

/** Matches a digit figure whose separators group thousands. */
export const TABULAR_FIGURE_PATTERN = /^(?:[1-9]\d{0,2}(?:,\d{3})+|\d+)?(?:\.\d+)?$/u

/** Holds the source of a run of digits with separators. */
export const TABULAR_LUMP_SOURCE = String.raw`\.?\d(?:[\d,.]*\d)?`

/** Matches the first run of digits with separators. */
export const TABULAR_LUMP_PATTERN = new RegExp(TABULAR_LUMP_SOURCE, 'u')

/** Holds the source of a currency symbol before a number. */
export const TABULAR_SYMBOL_SOURCE = String.raw`[$€£¥]\s?`

/** Holds the source of a percent, point, or basis-point suffix in words. */
export const TABULAR_SHARE_SOURCE = String.raw`(?:percentage\s+points?|percent|per\s+cent|basis\s+points?|pps?|bps)\b`

/** Holds the source of any suffix that changes the size of a number. */
export const TABULAR_SUFFIX_SOURCE = String.raw`(?:\s?%(?:[\s-]?points?\b)?|[\s-](?:thousands?\b|millions?\b|billions?\b|trillions?\b|hundreds?\b|${TABULAR_SHARE_SOURCE}))`

/** Matches every suffix in the text of one number. */
export const TABULAR_SUFFIX_PATTERN = new RegExp(TABULAR_SUFFIX_SOURCE, 'giu')

/** Holds the source of one number word. */
export const TABULAR_WORD_SOURCE = String.raw`(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|trillion)\b`

/** Holds the source of a guard that refuses a number that starts inside a larger literal. */
export const TABULAR_START_SOURCE = String.raw`(?<![\p{L}\p{N}_$€£¥\-−–—]|\d[.,/]|[$€£¥]\s|(?:[$€£¥]\s?|[-−])\(\s?|\b(?:negative|minus)\s)`

/** Holds the source of a guard that refuses a number that ends inside a larger literal. */
export const TABULAR_END_SOURCE = String.raw`(?![\p{L}\p{N}_]|[.,]\d|[-−–/]\d|-\p{Lu}(?!\p{L})|${TABULAR_SUFFIX_SOURCE}|[\s-]?(?:bn|mn|mm|mln|bln|tn|k|m|b)\b|[\s-](?:and\s+a\s+)?(?:half|halves|thirds?|fourths?|fifths?|sixths?|sevenths?|eighths?|ninths?|tenths?|hundredths?|dozens?)\b|\s\d+/\d|\s+points?\b)`

/** Holds the source of the same guard for a number in words. */
export const TABULAR_WORD_END_SOURCE = String.raw`(?![\p{L}\p{N}_]|-\p{L}|[\s-](?:and\s)?${TABULAR_WORD_SOURCE}|[\s-]${TABULAR_SHARE_SOURCE}|[\s-](?:and\s+a\s+)?(?:half|halves|thirds?|quarters?|fourths?|fifths?|sixths?|sevenths?|eighths?|ninths?|tenths?|hundredths?|dozens?|hundreds|thousands|millions|billions|trillions)\b|\s+points?\b)`

/** Matches every number in a text at its full extent, in digits or in words. */
export const TABULAR_NUMBER_PATTERN = new RegExp(
	`${TABULAR_START_SOURCE}(?:(?:(?:${TABULAR_SYMBOL_SOURCE})?\\(\\s?(?:${TABULAR_SYMBOL_SOURCE})?${TABULAR_LUMP_SOURCE}(?:${TABULAR_SUFFIX_SOURCE})?\\s?\\)(?:${TABULAR_SUFFIX_SOURCE})?|[-−+]?(?:${TABULAR_SYMBOL_SOURCE})?[-−+]?${TABULAR_LUMP_SOURCE}(?:${TABULAR_SUFFIX_SOURCE})?)${TABULAR_END_SOURCE}|${TABULAR_WORD_SOURCE}(?:[\\s-](?:and\\s)?${TABULAR_WORD_SOURCE})*(?:[\\s-]${TABULAR_SHARE_SOURCE})?${TABULAR_WORD_END_SOURCE})`,
	'giu',
)

/** Holds the source of a number word from one to nine. */
export const TABULAR_ONES_SOURCE = '(?:one|two|three|four|five|six|seven|eight|nine)'

/** Holds the source of a number phrase from one to ninety-nine. */
export const TABULAR_TENS_SOURCE = `(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?: ${TABULAR_ONES_SOURCE})?|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|${TABULAR_ONES_SOURCE})`

/** Holds the source of a number phrase from one to nine hundred ninety-nine. */
export const TABULAR_GROUP_SOURCE = `(?:${TABULAR_ONES_SOURCE} hundred(?: (?:and )?${TABULAR_TENS_SOURCE})?|${TABULAR_TENS_SOURCE})`

/** Matches the closed grammar of a number phrase with single spaces. */
export const TABULAR_PHRASE_PATTERN = new RegExp(
	`^(?:zero|(?=.)(?:${TABULAR_GROUP_SOURCE} billion(?: |$))?(?:${TABULAR_GROUP_SOURCE} million(?: |$))?(?:${TABULAR_GROUP_SOURCE} thousand(?: |$))?(?:(?:and )?${TABULAR_GROUP_SOURCE})?)$`,
	'u',
)

/** Matches the word that follows a number, which can name its unit. */
export const TABULAR_TAIL_PATTERN = /^[\s-]+(\p{L}+)/u

/** Matches question wording that asks for a part of a whole. */
export const TABULAR_PART_PATTERN =
	/(?:%|\bper\s?cent(?:age)?|(?<!\bper\s)\bshare|\bportion|\bproportion)\s+of\b/iu

/** Matches a JSON string, with the colon that makes it a member name. */
export const TABULAR_KEY_PATTERN = /"(?:[^"\\]|\\.)*"(\s*:)?/gu

/** Lists the operators of the positional control format. */
export const TABULAR_POSITIONAL_OPS = Object.freeze([
	'add',
	'sum',
	'subtract',
	'minus',
	'multiply',
	'divide',
	'average',
	'min',
	'max',
] as const)

/** Matches a zero-based step reference of the positional control format. */
export const TABULAR_REFERENCE_PATTERN = /^#(\d{1,2})$/u

/** Matches a constant operand of the positional control format. */
export const TABULAR_CONSTANT_PATTERN = /^const_(m?)(\d{1,9})$/u
