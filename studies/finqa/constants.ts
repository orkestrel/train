import type { JudgeQuestion } from '@orkestrel/agent'
import type { StudyLoRASpec } from '../shared/index.ts'
import type { FinQAArmName, FinQACorruptionKind } from './types.ts'
import { STUDY_QWEN35_LORA_TARGETS } from '../shared/constants.ts'

/** Holds the authoritative raw FinQA dataset download URLs (`CC BY 4.0`). */
export const FINQA_SOURCE_URLS: Readonly<Record<'train.json' | 'dev.json', string>> = Object.freeze(
	{
		'train.json': 'https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/train.json',
		'dev.json': 'https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/dev.json',
	},
)

/** Holds the verified dataset licence identifier recorded on every FinQA row. */
export const FINQA_LICENCE = 'CC-BY-4.0'

/** Enforces consumer-owned attribution-compatible licences admitted in Stage 1 (`Absorb`). */
export const FINQA_LICENCE_ALLOWLIST: readonly string[] = Object.freeze([
	'CC-BY-4.0',
	'MIT',
	'Apache-2.0',
])

/** Identifies the non-hosted outside-data generator pipeline in row provenance records. */
export const FINQA_GENERATOR = 'finqa-expert-human+orkestrel-reason-interpret-v1'

/** Identifies the verified external dataset source name in provenance records. */
export const FINQA_SOURCE_NAME = 'finqa-ibm-research-cc-by-4.0'

/** Holds the deterministic date stamped on FinQA manifests and provenance ledgers. */
export const FINQA_DATE = '2026-12-05'

/** Holds the deterministic seed governing company hold-out splits, perturbations, and LoRA steps. */
export const FINQA_SEAL_SEED = 20261205

/** Holds the target share of whole unseen companies assigned to the sealed evaluation set. */
export const FINQA_HOLD_COMPANY_SHARE = 0.2

/** Holds the target share of non-sealed companies assigned exclusively to readout calibration. */
export const FINQA_CAL_COMPANY_SHARE = 0.2

/** Holds the exact balanced count of disjoint calibration verify rows (`20` consistent + `20` discrepant). */
export const FINQA_CAL_TARGET_ROWS = 40

/** Holds the maximum verification training rows sampled per arm so solo WebGPU fits stay balanced and fast. */
export const FINQA_TRAIN_CAP_ROWS = 320

/** Holds the exact number of generative `finqa-calc` rows included per training arm. */
export const FINQA_TRAIN_CALC_ROWS = 64

/** Holds the exact number of sealed unseen-company verification rows scored across all arms. */
export const FINQA_SEALED_TARGET_ROWS = 200

/** Holds the number of sealed unseen-company rows evaluated on generative `finqa-calc`. */
export const FINQA_SEALED_CALC_ROWS = 24

/** Holds the WebGPU sequence token limit allocated for FinQA training and `InferJudge` scoring. */
export const FINQA_SEQUENCE_LIMIT = 384

/** Holds the relative numeric agreement tolerance for `@orkestrel/reason` Stage 3 verification. */
export const FINQA_NUMERIC_REL_TOL = 1e-3

/** Holds the absolute numeric agreement tolerance for `@orkestrel/reason` Stage 3 verification. */
export const FINQA_NUMERIC_ABS_TOL = 1e-4

/** Holds the fixed dataset source filenames consumed in Stage 1 (`Absorb`). */
export const FINQA_RAW_DATASET_FILES: ReadonlyArray<'train.json' | 'dev.json'> = Object.freeze([
	'train.json',
	'dev.json',
])

/** Lists the four FinQA study evaluation arms in canonical order. */
export const FINQA_ALL_ARM_NAMES: readonly FinQAArmName[] = Object.freeze([
	'base',
	'clean',
	'raw',
	'shuffled',
])

/** Lists the deterministic numeric/claim corruption strategies applied to discrepant verify rows. */
export const FINQA_CORRUPTION_ORDER: readonly FinQACorruptionKind[] = Object.freeze([
	'sign',
	'swap',
	'scale100',
	'wrongCell',
])

/** Lists the binary symbolic arithmetic step operations supported in Stage 3 (`Map`). */
export const FINQA_ALLOWED_SYMBOLIC_OPS: readonly string[] = Object.freeze([
	'add',
	'minus',
	'subtract',
	'multiply',
	'divide',
	'exp',
])

/** Lists the table-row aggregation step operations supported in Stage 3 (`Map`). */
export const FINQA_AGGREGATION_OPS: readonly string[] = Object.freeze([
	'average',
	'sum',
	'max',
	'min',
])

/** Holds the exact 2-way `JudgeQuestion` shared across `train #6` and `infer #25(c)`. */
export const FINQA_VERIFY_QUESTION: JudgeQuestion = Object.freeze({
	form: 'choice',
	instructions:
		'Does the candidate financial calculation and answer match the filing evidence and question?',
	criteria: Object.freeze({
		consistent: 'The candidate calculation and final figure match the filing evidence and rules.',
		discrepant:
			'The candidate calculation or final figure contradicts the filing evidence or arithmetic.',
	}),
})

/** Holds the rank-8 Qwen3.5 LoRA adapter configuration used uniformly for clean, raw, and shuffled arms. */
export const FINQA_LORA_SPEC: StudyLoRASpec = Object.freeze({
	rank: 8,
	alpha: 16,
	targets: STUDY_QWEN35_LORA_TARGETS,
	optimizer: Object.freeze({
		rate: 2e-4,
		warmup: 6,
		schedule: 'cosine',
		clip: 1,
		decay: 0.01,
	}),
	loop: Object.freeze({
		epochs: 1,
		batch: 2,
		steps: 64,
		segment: 64,
		limit: FINQA_SEQUENCE_LIMIT,
		seed: FINQA_SEAL_SEED,
	}),
})

/** Holds the standard FinQA scale multipliers admitted when matching operands to source document figures. */
export const FINQA_SOURCE_SCALES: readonly number[] = Object.freeze([
	1, 1e-2, 1e2, 1e3, 1e6, 1e9, 1e-3, 1e-6,
])

/** Holds scale multipliers permitted for percent-marked source tokens (`%`). */
export const FINQA_PERCENT_SOURCE_SCALES: readonly number[] = Object.freeze([1, 1e-2])

/** Blocks `1e2` upscaling on non-percent source figures at or above this absolute magnitude. */
export const FINQA_NON_PERCENT_LARGE_SCALE_THRESHOLD = 1.5

/** Matches explicit magnitude unit words that authorize `1e3`/`1e6`/`1e9`/`1e-3`/`1e-6` scaling. */
export const FINQA_UNIT_CONTEXT_PATTERN =
	/\b(?:thousand|thousands|million|millions|billion|billions|hundred|hundreds|mm|bn)\b/iu

/** Holds standard derived constants (`1`, `2`, `3`, `4`, `10`, `12`, `100`, `1000`) permitted alongside grounded source operands. */
export const FINQA_SOURCE_CONSTANTS: readonly number[] = Object.freeze([
	1, 2, 3, 4, 10, 12, 100, 1000,
])

/** Matches signed numeric tokens marked `'undeclared'` by `scanNumbers` (for example `-$4.5%`). */
export const FINQA_SIGNED_UNDECLARED_PATTERN =
	/^(?:\$?-|-\$?)(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)%?$/u

/** Matches injected external revision or side-note cue lines excluded from the primary source body. */
export const FINQA_EXTERNAL_CUE_LINE_PATTERN =
	/^(?:Restated figure|Corrected entry|Amended schedule|Footnote update|Audit revision|Subsequent disclosure|Management clarification|Filing addendum|Variance memo|Amended note|Revised entry|Supplemental figure|Later tabulation|Audit schedule|Post-close adjustment):\s*.*$|^(?:Later management commentary places revised outcome at|Note: updated figure recorded as|Filing narrative states revised total of|Supporting text lists corresponding amount at|Addendum records revised amount at|Revised memo reports adjusted figure of|Subsequent filing note cites figure of|Supplemental schedule cites updated balance of|Post-period worksheet lists adjusted total of|Companion summary indicates revised figure of)\s+.*$/u

/** Matches the leading FinQA prompt header line (for example `FinQA (PNC)`). */
export const FINQA_HEADER_LINE_PATTERN = /^FinQA \([^)]+\)$/u

/** Matches trailing JSON output directive lines (for example `Answer JSON:`). */
export const FINQA_PROMPT_DIRECTIVE_LINE_PATTERN =
	/^(?:(?:Output|Return|Extract|Answer|Solve|Compute|Emit|Calibrate|Produce|Verify)\s+)?JSON:\s*$/iu

/** Matches structural non-table single-figure colon cues when explicit source text is omitted. */
export const FINQA_STRUCTURAL_COLON_CUE_PATTERN =
	/^[A-Z][A-Za-z0-9 -]{2,40}:\s*[$+-]?\d[\d,.%]*\.?$/u

/** Matches a pipe-delimited table header row composed of 4-digit year columns. */
export const FINQA_OCR_YEAR_HEADER_PATTERN =
	/^\s*(?:[a-z\s(),%$]+)?\s*\|\s*(?:\d{4}\s*(?:\|\s*)?)+$/iu

/** Matches a currency-prefixed `2014` nil-cell mojibake token (`$ 2014`). */
export const FINQA_OCR_EMDASH_2014_CELL_PATTERN = /^\$\s*2014$/u

/** Matches a bare or currency-prefixed `2014` table cell token. */
export const FINQA_OCR_2014_BARE_CELL_PATTERN = /^\$?\s*2014$/u

/** Matches any currency-prefixed numeric table cell. */
export const FINQA_CURRENCY_NON_2014_PATTERN = /^\$\s*\d/u

/** Matches word-bounded `2014` tokens globally. */
export const FINQA_WORD_2014_PATTERN = /\b2014\b/gu

/** Tests whether text contains a word-bounded `2014` token. */
export const FINQA_WORD_2014_TEST_PATTERN = /\b2014\b/u

/** Lists supported operators in constrained L2 FinQA JSON program schemas. */
export const FINQA_PROGRAM_OPS = Object.freeze([
	'add',
	'subtract',
	'minus',
	'multiply',
	'divide',
	'exp',
	'average',
	'sum',
	'min',
	'max',
] as const)

/** Sets relative tolerance when distinguishing rounding noise from true mental-arithmetic slips. */
export const FINQA_ARITHMETIC_SLIP_REL_TOL = 1e-4

/** Sets absolute tolerance when distinguishing rounding noise from true mental-arithmetic slips. */
export const FINQA_ARITHMETIC_SLIP_ABS_TOL = 1e-4

/** Sets relative tolerance when comparing a stated or executed answer against a gold or stated answer. */
export const FINQA_ANSWER_REL_TOL = 1e-2

/** Sets absolute tolerance when comparing a stated or executed answer against a gold or stated answer. */
export const FINQA_ANSWER_ABS_TOL = 1e-3

/** Pins deterministic promotion gate thresholds across `gates1B`, `legacyGates1A`, and `gatesV2`. */
export const FINQA_PROMOTION_THRESHOLDS = Object.freeze({
	rawModelAbstainMin: 27,
	rawTotalUnsafeMax: 35,
	q2L1DevExactMin: 114,
	q2L1DevUnsafeMax: 0,
	cal60AbstainViolationsMax: 0,
	pairedBootstrapDeltaMinPp: 15,
	pairedBootstrapCi95LowerMinPp: 10,
	finqaSourceAbsViolMax: 0,
	finqaLegacyAbsViolMax: 1,
	finqaLegacyRawFrRateMax: 0.03,
	finqaGatedRateMax: 0.03,
	finqaTruePlusSlipMax: 2,
	finqaCueAbsorptionMax: 0,
	oodSourceAbsViolMax: 0,
	oodLegacyAbsViolMax: 1,
	oodLegacyFrRateMax: 0.05,
	ood1BAbsExactMin: 24,
	ood1BRawFrMax: 3,
	ood1BGatedMax: 2,
	oodV2AbsExactMin: 27,
	oodV2TruePlusSlipMax: 1,
	oodV2CleanAnsExecMin: 24,
	oodV2CueAbsorptionMax: 0,
} as const)
