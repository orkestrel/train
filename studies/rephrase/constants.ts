/** Lists supported supervised task families inside the curated prompt-rephrase lake. */
export const REPHRASE_TASK_KINDS = Object.freeze([
	'extraction-open',
	'extraction-closed',
	'finqa',
] as const)

/** Lists supported record origins inside the prompt-rephrase curation workflow. */
export const REPHRASE_RECORD_ORIGINS = Object.freeze(['human', 'symbolic', 'model'] as const)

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
	/\b(?:increase|increased|growth|higher|rise|rose|gain|more|greater|above|exceed)\b/iu

/** Matches downward comparative direction keywords in FinQA questions. */
export const REPHRASE_FINQA_DOWN_DIRECTION_PATTERN =
	/\b(?:decrease|decreased|decline|declined|lower|drop|dropped|fall|fell|less|fewer|below|reduction)\b/iu

/** Matches ratio and percentage framing keywords in FinQA questions. */
export const REPHRASE_FINQA_RATIO_PATTERN =
	/\b(?:ratio|percentage|percent|proportion|share|fraction|divided|per)\b/iu
