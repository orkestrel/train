/** Lists supported supervised task families inside the curated prompt-rephrase lake. */
export const REPHRASE_TASK_KINDS = Object.freeze([
	'extraction-open',
	'extraction-closed',
	'finqa',
] as const)

/** Lists supported record origins inside the prompt-rephrase curation workflow. */
export const REPHRASE_RECORD_ORIGINS = Object.freeze(['human', 'symbolic', 'model'] as const)

/** Lists every deterministic verification failure code raised when qualifying a paraphrased prompt. */
export const REPHRASE_FAULT_CODES = Object.freeze([
	'self_poisoning_parent',
	'completion_mutated',
	'header_mutated',
	'table_mutated',
	'cue_line_mutated',
	'cue_boundary_changed',
	'extraction_candidate_invalid',
	'word_number_multiset_mismatch',
	'conflict_pair_mismatch',
	'binding_integrity_mismatch',
	'typed_gate_refused',
	'reason_conclusion_mismatch',
	'finqa_question_missing',
	'finqa_question_numbers_mismatch',
	'finqa_prose_mutated',
	'finqa_direction_polarity_changed',
	'finqa_year_order_changed',
	'finqa_magnitude_framing_changed',
	'finqa_unit_scale_changed',
	'finqa_table_row_target_changed',
	'finqa_source_only_failed',
	'hosted_marker',
	'near_duplicate',
	'dev_overlap',
	'fanout_exceeded',
	'length_out_of_bounds',
] as const)

/** Caps accepted paraphrase children per immutable human or symbolic parent seed. */
export const REPHRASE_MAX_CHILDREN_PER_PARENT = 2

/** Caps model-rephrased row share inside any mixed adapter training feed (`<= 30%`). */
export const REPHRASE_MAX_MODEL_FEED_SHARE = 0.3

/** Floors untouched canonical parent replay share inside any mixed adapter feed (`>= 20%`). */
export const REPHRASE_MIN_REPLAY_SHARE = 0.2

/** Rejects near-identical prompt paraphrases meeting or exceeding this n-gram Jaccard score. */
export const REPHRASE_MAX_NGRAM_JACCARD = 0.7

/** Selects the word shingle width used to measure near-duplicate rephrase similarity. */
export const REPHRASE_SIMILARITY_NGRAM_SIZE = 4

/** Sets the minimum admitted candidate-to-parent prompt character length ratio. */
export const REPHRASE_MIN_LENGTH_RATIO = 0.55

/** Sets the maximum admitted candidate-to-parent prompt character length ratio. */
export const REPHRASE_MAX_LENGTH_RATIO = 1.6

/** Sets the minimum admission yield required for a curated pilot stratum to stand. */
export const REPHRASE_MIN_PILOT_YIELD = 0.4

/** Matches upward comparative direction keywords in FinQA questions. */
export const REPHRASE_FINQA_UP_DIRECTION_PATTERN =
	/\b(?:increase|increases|increased|increasing|growth|grew|grow|grows|growing|higher|rise|rises|rose|risen|rising|gain|gains|gained|more|greater|above|exceed|exceeds|exceeded)\b/iu

/** Matches downward comparative direction keywords in FinQA questions. */
export const REPHRASE_FINQA_DOWN_DIRECTION_PATTERN =
	/\b(?:decrease|decreases|decreased|decreasing|decline|declines|declined|declining|lower|drop|drops|dropped|fall|falls|fell|fallen|falling|less|fewer|below|reduction|reductions|reduce|reduces|reduced|shrank|shrink)\b/iu

/** Matches exact ratio-scale framing keywords in FinQA questions (distinct from percentage scale). */
export const REPHRASE_FINQA_EXACT_RATIO_PATTERN =
	/\b(?:ratio|divided|divide|per|times|multiple)\b/iu

/** Matches percentage and share framing keywords in FinQA questions (distinct from ratio scale). */
export const REPHRASE_FINQA_PERCENT_PATTERN =
	/\b(?:percentage|percent|proportion|portion|portions|share|fraction)\b|%/iu

/** Matches unsigned magnitude framing keywords in FinQA questions. */
export const REPHRASE_FINQA_MAGNITUDE_PATTERN = /\b(?:magnitude|absolute)\b/iu

/** Matches millions scale tokens in FinQA questions. */
export const REPHRASE_FINQA_MILLIONS_PATTERN = /\b(?:million|millions|mm|mn|mln)\b/iu

/** Matches thousands scale tokens in FinQA questions. */
export const REPHRASE_FINQA_THOUSANDS_PATTERN = /\b(?:thousand|thousands)\b|(?<=\d)k\b/iu

/** Matches billions scale tokens in FinQA questions. */
export const REPHRASE_FINQA_BILLIONS_PATTERN = /\b(?:billion|billions|bn|bln)\b/iu

/** Matches 4-digit calendar year tokens, including `FY2017` forms, in left-to-right question order. */
export const REPHRASE_FINQA_YEAR_PATTERN = /(?<!\d\.?)(?:19|20)\d{2}\b(?!\.\d)/gu

/** Lists order-sensitive FinQA operators where swapping left-to-right year order alters semantics. */
export const REPHRASE_FINQA_ORDER_SENSITIVE_OPS = Object.freeze([
	'minus',
	'subtract',
	'divide',
	'exp',
] as const)

/** Strips footnote brackets, parenthetical annotations, and currency signs from FinQA table row labels. */
export const REPHRASE_FINQA_ROW_ANNOTATION_PATTERN = /\[[a-z0-9]+\]|\(\s*[a-z0-9]+\s*\)|\$/giu

/** Replaces non-identifier punctuation inside normalized FinQA table row labels and questions. */
export const REPHRASE_FINQA_ROW_PUNCTUATION_PATTERN = /[^a-zA-Z0-9\s/-]/gu

/** Excludes generic FinQA row headers too broad to serve as table-row target identifiers. */
export const REPHRASE_FINQA_GENERIC_ROW_LABEL_PATTERN = /^(?:total|year|in millions|dollars)$/u

/** Sets the minimum normalized character length for a FinQA table row label to be tracked. */
export const REPHRASE_FINQA_MIN_ROW_LABEL_LENGTH = 4
