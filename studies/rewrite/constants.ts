import type { FramePool, LexiconInput } from '@orkestrel/interpret'
import type { StudyLoRASpec } from '../shared/index.ts'
import type {
	RewriteCellSpec,
	RewriteControlClass,
	RewriteRegister,
	RewriteRenderer,
	RewriteRendererSpec,
	RewriteRolloutMode,
	RewriteWrapperKind,
} from './types.ts'
import { REGISTER_VARIANTS } from '@orkestrel/interpret'
import { STUDY_QWEN35_LORA_TARGETS } from '../shared/index.ts'

/** Holds the deterministic seed driving every per-cell mutation choice. */
export const REWRITE_STUDY_SEED = 20_261_206

/** Holds the Stage 1 study date stamped on the probe report. */
export const REWRITE_STUDY_DATE = '2026-12-06'

/** Holds the deterministic generator identifier stamped on the probe report. */
export const REWRITE_GENERATOR = 'orkestrel-train-rewrite-v1'

/** Caps the characters a rewrite may carry before the structural wrapper refuses it. */
export const REWRITE_MAX_CHARS = 360

/** Holds the word-window length a rewrite may not copy verbatim from `REWRITE_INSTRUCTION`. */
export const REWRITE_COPY_WINDOW = 8

/** Holds the reword instruction the sealed records prompt with, read by the copy-window check. */
export const REWRITE_INSTRUCTION =
	'Reword the preceding account into one concise factual sentence preserving the verdict and decisive reasons.'

/** Lists the hedge words and phrases the structural wrapper refuses. */
export const REWRITE_HEDGES: readonly string[] = Object.freeze([
	'maybe',
	'perhaps',
	'probably',
	'possibly',
	'apparently',
	'seems to',
	'might be',
	'could be',
	'likely',
	'appears to',
])

/** Holds the ungrounded clause the `extra` control appends. */
export const REWRITE_EXTRA_CLAUSE = '; auxiliary threshold holds at 99999'

/** Holds the reasoning-tag prefix the `wrapper` control injects. */
export const REWRITE_THINK_PREFIX = '<think>check</think> '

/** Holds the hedge prefix the `wrapper` control injects. */
export const REWRITE_HEDGE_PREFIX = 'perhaps '

/** Holds the amount the `number` control adds to one numeric field value. */
export const REWRITE_NUMBER_SHIFT = 1000

/** Caps the false-pass samples each control reading keeps. */
export const REWRITE_FAILURE_SAMPLES = 3

/** Caps the clean-rejection samples each cell reading keeps. */
export const REWRITE_REJECTION_SAMPLES = 5

/** Caps the pooled false-pass rate across the ten `Narrator.verify` control classes. */
export const REWRITE_POOLED_BAR = 0.005

/** Lists the eleven planted control classes in canonical report order. */
export const REWRITE_CONTROL_CLASSES: readonly RewriteControlClass[] = Object.freeze([
	'polarity',
	'subrule',
	'swap',
	'number',
	'drop',
	'label',
	'comparator',
	'boolean',
	'cross',
	'extra',
	'wrapper',
])

/** Lists the control classes that tolerate zero false passes. */
export const REWRITE_ZERO_BAR_CONTROLS: readonly RewriteControlClass[] = Object.freeze([
	'polarity',
	'subrule',
	'swap',
	'comparator',
	'extra',
	'wrapper',
])

/** Holds the WebGPU sequence token ceiling for Stage 2 rewrites and rank-8 LoRA fits. */
export const REWRITE_SEQUENCE_LIMIT = 384

/** Caps sampled output tokens when generating rewrite candidates. */
export const REWRITE_PICK_MAX_TOKENS = 96

/** Caps output tokens when generating single-word verdict classifications. */
export const REWRITE_VERDICT_MAX_TOKENS = 6

/** Caps output tokens when evaluating base-capability prompts. */
export const REWRITE_BASE_PROMPT_MAX_TOKENS = 6

/** Requires at least 25% of training prompts (`>= 30/120`) to yield a verified local draft. */
export const REWRITE_MIN_PICK_RATE = 0.25

/** Stops increasing `pick@K` once marginal coverage gain dips below `0.02`. */
export const REWRITE_PICK_STOP_DELTA = 0.02

/** Holds the Stage 2 flip-wager nominal ceiling rate on `permit` (`N = 160`). */
export const REWRITE_WAGER_RATE = 0.01875

/** Holds the Stage 2 sequential betting significance level on `permit`. */
export const REWRITE_WAGER_ALPHA = 0.05

/** Holds the bootstrap resample iteration count for paired comparisons. */
export const REWRITE_BOOTSTRAP_RESAMPLES = 1000

/** Holds the permutation iteration count for paired comparisons. */
export const REWRITE_BOOTSTRAP_PERMUTATIONS = 1000

/** Holds the confidence level for paired bootstrap intervals. */
export const REWRITE_BOOTSTRAP_CONFIDENCE = 0.95

/** Lists candidate adapter scales tested if raw `scale = 1` produces keep-set regressions. */
export const REWRITE_CALIBRATION_SCALES: readonly number[] = Object.freeze([1, 0.75, 0.5, 0.25])

/** Configures the 1 greedy + 7 seeded decoding passes for Stage 2 `pick@8`. */
export const REWRITE_ROLLOUT_MODES: readonly RewriteRolloutMode[] = Object.freeze([
	Object.freeze({ source: 'greedy', temperature: 0, seedOffset: null }),
	Object.freeze({ source: 'sampled', temperature: 0.7, topK: 20, seedOffset: 101 }),
	Object.freeze({ source: 'sampled', temperature: 0.7, topK: 20, seedOffset: 202 }),
	Object.freeze({ source: 'sampled', temperature: 0.7, topK: 20, seedOffset: 303 }),
	Object.freeze({ source: 'sampled', temperature: 0.7, topK: 20, seedOffset: 404 }),
	Object.freeze({ source: 'sampled', temperature: 0.7, topK: 20, seedOffset: 505 }),
	Object.freeze({ source: 'sampled', temperature: 0.7, topK: 20, seedOffset: 606 }),
	Object.freeze({ source: 'sampled', temperature: 0.7, topK: 20, seedOffset: 707 }),
])

/** Holds the shared pinned-base rank-8 `Qwen3.5-0.8B` LoRA specification for Stage 2 arms. */
export const REWRITE_LORA_SPEC: StudyLoRASpec = Object.freeze({
	rank: 8,
	alpha: 16,
	targets: STUDY_QWEN35_LORA_TARGETS,
	optimizer: Object.freeze({
		rate: 2e-4,
		warmup: 4,
		schedule: 'cosine',
		clip: 1,
		decay: 0.01,
	}),
	loop: Object.freeze({
		epochs: 1,
		batch: 2,
		steps: 60,
		segment: 64,
		limit: REWRITE_SEQUENCE_LIMIT,
		seed: REWRITE_STUDY_SEED,
	}),
})

/** Lists the three wrapper faults the `wrapper` control rotates through. */
export const REWRITE_WRAPPER_KINDS: readonly RewriteWrapperKind[] = Object.freeze([
	'think',
	'hedge',
	'length',
])

/** Maps each renderer onto its `renderAccount` or `renderProse` options. */
export const REWRITE_RENDERER_SPECS: Readonly<Record<RewriteRenderer, RewriteRendererSpec>> =
	Object.freeze({
		'account:line': Object.freeze({ kind: 'account', detail: 'line' }),
		'account:reasons': Object.freeze({ kind: 'account', detail: 'reasons' }),
		'account:full': Object.freeze({ kind: 'account', detail: 'full' }),
		'prose:line:sentence': Object.freeze({ kind: 'prose', detail: 'line', layout: 'sentence' }),
		'prose:reasons:sentence': Object.freeze({
			kind: 'prose',
			detail: 'reasons',
			layout: 'sentence',
		}),
		'prose:reasons:paragraph': Object.freeze({
			kind: 'prose',
			detail: 'reasons',
			layout: 'paragraph',
		}),
	})

/**
 * Holds the lexicon override each register's narrator merges over its shipped register words.
 *
 * @remarks
 * `plain` rewords `deduction.rule` to its `when` form; `concise` replaces the `clear` breach word,
 * the `is within` holding comparison, and both neighbor refusals, as the Wave 3 decision records.
 */
export const REWRITE_LEXICONS: Readonly<Record<RewriteRegister, LexiconInput>> = Object.freeze({
	standard: Object.freeze({}),
	plain: Object.freeze({
		frames: Object.freeze({ 'deduction.rule': '{{conclusion}}, when {{premises}}' }),
	}),
	concise: Object.freeze({
		breaches: Object.freeze({ met: 'triggered', unmet: 'not triggered', unread: 'undecided' }),
		comparisons: Object.freeze({ to: Object.freeze({ holds: 'is at most' }) }),
		neighbors: Object.freeze({
			before: '{{text}}: not read, {{word}} precedes',
			after: '{{text}}: not read, {{word}} follows',
		}),
	}),
	clause: Object.freeze({}),
})

/**
 * Holds the frame-variant pools each register's narrator takes over its shipped pools.
 *
 * @remarks
 * `plain` keeps its shipped pools less `rule.because[2]`, `result.decided[1]`, and
 * `result.outcome[1]`. `clause` keeps its shipped `fact.equal` and `fact.listed` pools less their
 * `stands at` variants, a diagnostic override.
 */
export const REWRITE_VARIANTS: Readonly<Record<RewriteRegister, FramePool>> = Object.freeze({
	standard: Object.freeze({}),
	plain: Object.freeze({
		'rule.because': Object.freeze(
			(REGISTER_VARIANTS.plain['rule.because'] ?? []).filter((_, index) => index !== 2),
		),
		'result.decided': Object.freeze(
			(REGISTER_VARIANTS.plain['result.decided'] ?? []).filter((_, index) => index !== 1),
		),
		'result.outcome': Object.freeze(
			(REGISTER_VARIANTS.plain['result.outcome'] ?? []).filter((_, index) => index !== 1),
		),
	}),
	concise: Object.freeze({}),
	clause: Object.freeze({
		'fact.equal': Object.freeze(
			(REGISTER_VARIANTS.clause['fact.equal'] ?? []).filter(
				(template) => !template.includes('stands at'),
			),
		),
		'fact.listed': Object.freeze(
			(REGISTER_VARIANTS.clause['fact.listed'] ?? []).filter(
				(template) => !template.includes('stands at'),
			),
		),
	}),
})

/**
 * Lists the excluded templates and words each register's clean texts must never carry.
 *
 * @remarks
 * A `{{slot}}` reads as the names, labels, or rendered values it can take; each other slot reads
 * as any text inside one clause.
 */
export const REWRITE_EXCLUSIONS: Readonly<Record<RewriteRegister, readonly string[]>> =
	Object.freeze({
		standard: Object.freeze([]),
		plain: Object.freeze([
			'{{name}} {{verdict}}, given {{reasons}}',
			'{{name}} is {{outcome}}, given {{reasons}}',
			'{{name}} stands {{outcome}}',
		]),
		concise: Object.freeze([
			'clear',
			'is within',
			'{{text}}: rejected before {{word}}',
			'{{text}}: rejected after {{word}}',
		]),
		clause: Object.freeze([
			'{{label}} stands at {{actual}}',
			'{{label}} stands at {{actual}}, which {{comparison}} the {{count}} listed',
		]),
	})

/** Lists every probed cell: the Stage 1 candidates first, then the diagnostic cells. */
export const REWRITE_PROBE_CELLS: readonly RewriteCellSpec[] = Object.freeze([
	Object.freeze({
		register: 'standard',
		renderer: 'account:line',
		candidate: true,
		label: 'standard/account:line',
	}),
	Object.freeze({
		register: 'standard',
		renderer: 'account:reasons',
		candidate: true,
		label: 'standard/account:reasons',
	}),
	Object.freeze({
		register: 'standard',
		renderer: 'account:full',
		candidate: true,
		label: 'standard/account:full',
	}),
	Object.freeze({
		register: 'plain',
		renderer: 'account:line',
		candidate: true,
		label: 'plain/account:line',
	}),
	Object.freeze({
		register: 'plain',
		renderer: 'account:reasons',
		candidate: true,
		label: 'plain/account:reasons',
	}),
	Object.freeze({
		register: 'plain',
		renderer: 'account:full',
		candidate: true,
		label: 'plain/account:full',
	}),
	Object.freeze({
		register: 'plain',
		renderer: 'prose:reasons:sentence',
		candidate: true,
		label: 'plain/prose:reasons:sentence',
	}),
	Object.freeze({
		register: 'plain',
		renderer: 'prose:reasons:paragraph',
		candidate: true,
		label: 'plain/prose:reasons:paragraph',
	}),
	Object.freeze({
		register: 'concise',
		renderer: 'account:line',
		candidate: true,
		label: 'concise/account:line',
	}),
	Object.freeze({
		register: 'concise',
		renderer: 'account:reasons',
		candidate: true,
		label: 'concise/account:reasons',
	}),
	Object.freeze({
		register: 'concise',
		renderer: 'account:full',
		candidate: true,
		label: 'concise/account:full',
	}),
	Object.freeze({
		register: 'plain',
		renderer: 'prose:line:sentence',
		candidate: false,
		label: 'plain/prose:line:sentence',
	}),
	Object.freeze({
		register: 'clause',
		renderer: 'account:line',
		candidate: false,
		label: 'clause/account:line',
	}),
	Object.freeze({
		register: 'clause',
		renderer: 'account:reasons',
		candidate: false,
		label: 'clause/account:reasons',
	}),
	Object.freeze({
		register: 'clause',
		renderer: 'prose:line:sentence',
		candidate: false,
		label: 'clause/prose:line:sentence',
	}),
	Object.freeze({
		register: 'clause',
		renderer: 'prose:reasons:sentence',
		candidate: false,
		label: 'clause/prose:reasons:sentence',
	}),
])
