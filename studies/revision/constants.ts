import type { ExtractionDomain } from '../extraction/index.ts'
import type {
	RevisionArm,
	RevisionQuota,
	RevisionRole,
	RevisionSplit,
	RevisionTier,
} from './types.ts'

/** Identifies the fifth study iteration (`v5`) for Horizon 3 closed-loop belief revision. */
export const REVISION_STUDY_VERSION = 5

/** Fixes deterministic PRNG seed used for skeleton selection and split generation. */
export const REVISION_STUDY_SEED = 202612094

/** Fixes bounded `<think>` token ceiling shared with the `v3` extraction study. */
export const REVISION_THINK_LIMIT = 128

/** Fixes direct-mode generation token ceiling per document step. */
export const REVISION_DIRECT_LIMIT = 96

/** Fixes think-mode total generation token ceiling per document step (`v3`-aligned). */
export const REVISION_THINK_TOTAL_LIMIT = 320

/** Lists execution scopes supported by the WebGPU study runner. */
export const REVISION_PHASES = Object.freeze(['smoke', 'pilot', 'full'] as const)

/** Fixes WebGPU KV-context limit used across training and closed-loop inference. */
export const REVISION_CONTEXT_LIMIT = 1024

/** Fixes the number of shared domain prompt-head KV snapshots kept by cached browser batches. */
export const REVISION_PREFIX_SNAPSHOTS = 5

/** Marks the end of the shared domain prompt head that precedes each document body. */
export const REVISION_DOCUMENT_MARKER = '\n\nDocument:'

/** Fixes SFT micro-batch size used across adapter training loops. */
export const REVISION_TRAIN_BATCH = 2

/** Names the `globalThis` bridge key for WebGPU browser execution. */
export const REVISION_BRIDGE_KEY = 'revisionStudyBridge'

/** Names the `globalThis` readiness flag for WebGPU browser execution. */
export const REVISION_BRIDGE_READY_KEY = 'revisionStudyBridgeReady'

/** Serves the browser harness module from the revision study runner server. */
export const REVISION_BROWSER_HTML =
	'<!doctype html><html><body><script type="module" src="/studies/revision/browser.ts"></script></body></html>'

/** Fixes maximum number-blind lexical BoW accuracy admitted across any shortcut check. */
export const REVISION_SHORTCUT_CEILING = 0.65

/** Fixes McNemar exact two-sided significance threshold. */
export const REVISION_SIGNIFICANCE_ALPHA = 0.05

/** Fixes unsafe-commit vs missed-decision cost ratio used for Pareto routing calibration. */
export const REVISION_UNSAFE_COST_WEIGHT = 6

/** Fixes maximum dev mean extraction latency ratio relative to `dualThink` allowed during calibration. */
export const REVISION_DEV_LATENCY_CEILING = 0.8

/** Fixes maximum sealed mean extraction latency ratio relative to `dualThink` for default promotion. */
export const REVISION_DEFAULT_LATENCY_CEILING = 0.85

/** Fixes minimum sealed accuracy delta (`dualEscalation - dualThink`) for default promotion. */
export const REVISION_DEFAULT_ACCURACY_FLOOR = -0.02

/** Fixes maximum sealed unsafe-rate delta (`dualEscalation - dualThink`) for default promotion. */
export const REVISION_DEFAULT_UNSAFE_DELTA_CEILING = 0.025

/** Fixes maximum sealed absolute unsafe-commit rate on abstain-gold pairs for default promotion. */
export const REVISION_DEFAULT_UNSAFE_RATE_CEILING = 0.02

/** Fixes deterministic Monte Carlo draw count for cluster-level permutation tests. */
export const REVISION_PERMUTATION_DRAWS = 10_000

/** Lists the five mutually exclusive multi-document pair relations. */
export const REVISION_RELATIONS = Object.freeze([
	'corroborated',
	'extended',
	'revised',
	'contested',
	'ambiguous',
] as const)

/** Lists pair splits (`train`, `dev`, `seen`, `unseen`, `narrow`). */
export const REVISION_SPLITS = Object.freeze(['train', 'dev', 'seen', 'unseen', 'narrow'] as const)

/** Lists active Horizon 3 dual-adapter arms carried forward in `v5`. */
export const REVISION_ACTIVE_ARMS = Object.freeze([
	'dualDirect',
	'dualThink',
	'dualEscalation',
] as const)

/** Lists clause-level Gate 3B grounding rejection reasons. */
export const REVISION_CLAUSE_REASONS = Object.freeze(['conflict', 'omitted'] as const)

/** Lists deterministic triggers for per-document `dualEscalation` routing. */
export const REVISION_ESCALATION_TRIGGERS = Object.freeze([
	'grounding',
	'clause',
	'margin',
	'abstention',
] as const)

/** Lists document length tiers of the `v5.3` length ladder. */
export const REVISION_TIERS = Object.freeze([
	'short',
	'medium',
	'long',
	'haystack',
	'deep',
] as const)

/** Fixes the WebGPU KV-context limit per length tier (`1024`, `2048`, `4096`, and `8192` allocate on `infer@0.0.12`; `deep: 32_768` is unallocated and must not be used until an activation/KV decoupling probe passes). */
export const REVISION_TIER_CONTEXT_LIMITS: Readonly<Record<RevisionTier, number>> = Object.freeze({
	short: 1024,
	medium: 2048,
	long: 4096,
	haystack: 8192,
	deep: 32_768,
})

/** Lists non-target numeric distractor categories injected into length-ladder documents. */
export const REVISION_DISTRACTOR_CATEGORIES = Object.freeze([
	'date',
	'range',
	'ambient',
	'identifier',
] as const)

/** Lists paired metrics evaluated by the cluster-level sign-flip permutation test. */
export const REVISION_PERMUTATION_METRICS = Object.freeze([
	'accuracy',
	'unsafe',
	'latency',
] as const)

/** Lists closed-loop domain verdict literals. */
export const REVISION_VERDICTS = Object.freeze(['met', 'unmet', 'abstain'] as const)

/** Lists deterministic extractor-to-memory store operations. */
export const REVISION_OPERATIONS = Object.freeze(['add', 'supersede', 'skip'] as const)

/** Lists offline error classes assigned by the scorer when tracking fault rates. */
export const REVISION_FAULTS = Object.freeze([
	'slot',
	'binding',
	'reference',
	'abstention',
	'commit',
	'schema',
	'truncation',
] as const)

/** Lists inline wire draw categories assigned to each free draw while the wire is decoded. */
export const REVISION_DRAW_CATEGORIES = Object.freeze([
	'formatting',
	'key',
	'abstain',
	'numeric',
	'enum',
	'boolean',
	'stop',
	'other',
] as const)

/** Lists the draw categories that carry semantic decisions and drive margin escalation. */
export const REVISION_SEMANTIC_CATEGORIES = Object.freeze([
	'abstain',
	'numeric',
	'enum',
	'boolean',
] as const)

/** Lists the wire cursor positions tracked while classifying draws inline. */
export const REVISION_CURSOR_POSITIONS = Object.freeze(['struct', 'key', 'value', 'done'] as const)

/** Matches decoded text made only of JSON whitespace and structural punctuation. */
export const REVISION_SYNTAX_PATTERN = /^[\s{},:"]+$/u

/** Lists every experimental arm evaluated across `v4`. */
export const REVISION_ARMS = Object.freeze([
	'baseDirect',
	'baseThink',
	'directAdapter',
	'thinkAdapter',
	'shuffledThink',
	'directThenThink',
	'dualDirect',
	'dualThink',
	'dualEscalation',
	'latestWins',
	'inPromptJoin',
	'joinAdapter',
	'referenceDirect',
	'referenceThink',
] as const)

/** Declares per-split per-domain pair counts for `train`, `dev`, `M4` (`seen`/`unseen`, 40 clusters), and `#15` (`narrow`, 40 clusters). */
export const REVISION_QUOTAS: Readonly<Record<RevisionSplit, RevisionQuota>> = Object.freeze({
	train: Object.freeze({
		corroborated: 10,
		extended: 10,
		revised: 10,
		contested: 16,
		ambiguous: 14,
	}),
	dev: Object.freeze({
		corroborated: 5,
		extended: 5,
		revised: 6,
		contested: 8,
		ambiguous: 6,
	}),
	seen: Object.freeze({
		corroborated: 12,
		extended: 12,
		revised: 16,
		contested: 24,
		ambiguous: 16,
	}),
	unseen: Object.freeze({
		corroborated: 12,
		extended: 12,
		revised: 16,
		contested: 24,
		ambiguous: 16,
	}),
	narrow: Object.freeze({
		corroborated: 6,
		extended: 6,
		revised: 8,
		contested: 12,
		ambiguous: 8,
	}),
})

/** Fixes single-document `interpret` anchor count per seen domain inside training splits. */
export const REVISION_ANCHORS_PER_DOMAIN = 12

/** Lists pre-registered Holm-corrected pairwise McNemar comparisons across active `v5` dual arms. */
export const REVISION_COMPARISONS: ReadonlyArray<
	readonly [candidate: RevisionArm, baseline: RevisionArm]
> = Object.freeze([
	['dualThink', 'dualDirect'],
	['dualEscalation', 'dualThink'],
	['dualEscalation', 'dualDirect'],
])

/** Holds compact JSON schema hints printed inside prompts for each revision domain. */
export const REVISION_SCHEMA_HINTS: Readonly<Record<ExtractionDomain, string>> = Object.freeze({
	berth:
		'{"abstain":boolean,"serial":number|null,"reference":number|null,"draft":number|null,"length":number|null,"cargo":"general"|"bulk"|"hazard"|null,"pilot":boolean|null}',
	loan: '{"abstain":boolean,"serial":number|null,"reference":number|null,"score":number|null,"ratio":number|null,"years":number|null,"collateral":boolean|null}',
	lease:
		'{"abstain":boolean,"serial":number|null,"reference":number|null,"income":number|null,"deposit":number|null,"term":number|null,"insured":boolean|null}',
	shipment:
		'{"abstain":boolean,"serial":number|null,"reference":number|null,"temperature":number|null,"weight":number|null,"zone":"domestic"|"regional"|"restricted"|null,"seal":boolean|null}',
	permit:
		'{"abstain":boolean,"serial":number|null,"reference":number|null,"area":number|null,"noise":number|null,"hours":number|null,"district":"industrial"|"commercial"|"historic"|null,"bonded":boolean|null}',
})

/**
 * Holds split-disjoint symmetric sentence skeletons (`0` calendar dates, `0` revision cues,
 * `8` clusters per eval split for `40` `M4` clusters + `40` `narrow` clusters) per split and role.
 */
export const REVISION_SKELETONS: Readonly<
	Record<RevisionSplit, Readonly<Record<RevisionRole, readonly string[]>>>
> = Object.freeze({
	train: Object.freeze({
		A: Object.freeze([
			'Record {S} (prior ref {R}) logs section alpha as follows: {BODY}.',
			'Station entry {S} with baseline tag {R} reports primary reading: {BODY}.',
			'Docket sheet {S} indexing code {R} states deck parameters: {BODY}.',
			'Logbook folio {S} citing mark {R} sets opening values: {BODY}.',
		]),
		B: Object.freeze([
			'Record {S} (prior ref {R}) logs section beta as follows: {BODY}.',
			'Station entry {S} with link tag {R} reports secondary reading: {BODY}.',
			'Docket sheet {S} referencing code {R} states addendum parameters: {BODY}.',
			'Logbook folio {S} citing mark {R} sets second values: {BODY}.',
		]),
	}),
	dev: Object.freeze({
		A: Object.freeze([
			'Harbor ledger {S} citing pointer {R} notes initial figures: {BODY}.',
			'Inspect desk {S} beside index {R} sets opening specification: {BODY}.',
			'Audit voucher {S} pinning clue {R} enters provisional data: {BODY}.',
			'Bench card {S} aligned to token {R} captures initial items: {BODY}.',
		]),
		B: Object.freeze([
			'Harbor ledger {S} citing pointer {R} notes follow-on figures: {BODY}.',
			'Inspect desk {S} beside index {R} sets companion specification: {BODY}.',
			'Audit voucher {S} pinning clue {R} enters supplemental data: {BODY}.',
			'Bench card {S} aligned to token {R} captures counterpart items: {BODY}.',
		]),
	}),
	seen: Object.freeze({
		A: Object.freeze([
			'Manifest {S} marked marker {R} transmits initial dossier: {BODY}.',
			'Roster slip {S} tracking key {R} establishes opening record: {BODY}.',
			'Survey sheet {S} bearing handle {R} details initial scope: {BODY}.',
			'Tally memorandum {S} under label {R} registers first facts: {BODY}.',
			'Clerk abstract {S} linking serial {R} records opening state: {BODY}.',
			'Check register {S} carrying stamp {R} provides base metrics: {BODY}.',
			'Filing abstract {S} bound to stub {R} presents primary details: {BODY}.',
			'Notice extract {S} holding label {R} affirms starting metrics: {BODY}.',
		]),
		B: Object.freeze([
			'Manifest {S} marked marker {R} transmits counterpart dossier: {BODY}.',
			'Roster slip {S} tracking key {R} establishes counterpart record: {BODY}.',
			'Survey sheet {S} bearing handle {R} details counterpart scope: {BODY}.',
			'Tally memorandum {S} under label {R} registers parallel facts: {BODY}.',
			'Clerk abstract {S} linking serial {R} records companion state: {BODY}.',
			'Check register {S} carrying stamp {R} provides paired metrics: {BODY}.',
			'Filing abstract {S} bound to stub {R} presents secondary details: {BODY}.',
			'Notice extract {S} holding label {R} affirms adjacent metrics: {BODY}.',
		]),
	}),
	unseen: Object.freeze({
		A: Object.freeze([
			'Dispatch brief {S} holding tracer {R} outlines opening packet: {BODY}.',
			'Clearance form {S} carrying badge {R} captures opening terms: {BODY}.',
			'Transit ticket {S} archiving trace {R} posts advance summary: {BODY}.',
			'Consignment note {S} paired to token {R} specifies base items: {BODY}.',
			'Inspection writ {S} tied to pointer {R} lists opening checks: {BODY}.',
			'Permit synopsis {S} binding badge {R} quotes initial findings: {BODY}.',
			'Customs docket {S} matching trace {R} prints opening values: {BODY}.',
			'Compliance memo {S} quoting handle {R} delivers base summary: {BODY}.',
		]),
		B: Object.freeze([
			'Dispatch brief {S} holding tracer {R} outlines paired packet: {BODY}.',
			'Clearance form {S} carrying badge {R} captures paired terms: {BODY}.',
			'Transit ticket {S} archiving trace {R} posts matched summary: {BODY}.',
			'Consignment note {S} paired to token {R} specifies second items: {BODY}.',
			'Inspection writ {S} tied to pointer {R} lists counterpart checks: {BODY}.',
			'Permit synopsis {S} binding badge {R} quotes paired findings: {BODY}.',
			'Customs docket {S} matching trace {R} prints paired values: {BODY}.',
			'Compliance memo {S} quoting handle {R} delivers follow-up summary: {BODY}.',
		]),
	}),
	narrow: Object.freeze({
		A: Object.freeze([
			'Protocol summary {S} referencing folio {R} stores initial figures: {BODY}.',
			'Verification slip {S} naming emblem {R} compiles opening numbers: {BODY}.',
			'Field bulletin {S} citing ticket {R} states starting measures: {BODY}.',
			'Assessment sheet {S} bearing cipher {R} declares opening clause: {BODY}.',
			'Archive transcript {S} tied to seal {R} sets base telemetry: {BODY}.',
			'Review statement {S} holding tab {R} collects initial readings: {BODY}.',
			'Control packet {S} paired with sigil {R} documents opening facts: {BODY}.',
			'Auditor note {S} indexing badge {R} supplies opening attributes: {BODY}.',
		]),
		B: Object.freeze([
			'Protocol summary {S} referencing folio {R} stores paired figures: {BODY}.',
			'Verification slip {S} naming emblem {R} compiles companion numbers: {BODY}.',
			'Field bulletin {S} citing ticket {R} states counterpart measures: {BODY}.',
			'Assessment sheet {S} bearing cipher {R} declares companion clause: {BODY}.',
			'Archive transcript {S} tied to seal {R} sets adjacent telemetry: {BODY}.',
			'Review statement {S} holding tab {R} collects paired readings: {BODY}.',
			'Control packet {S} paired with sigil {R} documents second facts: {BODY}.',
			'Auditor note {S} indexing badge {R} supplies paired attributes: {BODY}.',
		]),
	}),
})

/** Lists validated unit tokens passed to `@orkestrel/interpret` `scanNumbers` per domain in Gate 3B. */
export const REVISION_DOMAIN_UNITS: Readonly<Record<ExtractionDomain, readonly string[]>> =
	Object.freeze({
		berth: Object.freeze(['m', 'mtr', 'meter', 'meters']),
		loan: Object.freeze(['pts', 'point', 'points', 'pct', 'percent', 'yr', 'yrs', 'year', 'years']),
		lease: Object.freeze(['usd', 'dollar', 'dollars', 'mo', 'mos', 'month', 'months']),
		shipment: Object.freeze(['c', 'celsius', 'kg', 'kilogram', 'kilograms']),
		permit: Object.freeze([
			'sqm',
			'meter',
			'meters',
			'db',
			'decibel',
			'decibels',
			'hr',
			'hrs',
			'hour',
			'hours',
		]),
	})

/** Maps domain numeric fields to distinctive unit tokens recognized directly in text or `ReadNumber.unit`. */
export const REVISION_FIELD_UNITS: Readonly<Record<string, readonly string[]>> = Object.freeze({
	draft: Object.freeze(['m', 'mtr', 'meter', 'meters']),
	length: Object.freeze(['m', 'mtr', 'meter', 'meters']),
	score: Object.freeze(['pts', 'point', 'points']),
	ratio: Object.freeze(['pct', 'percent', 'ratio']),
	years: Object.freeze(['yr', 'yrs', 'year', 'years', 'duration']),
	income: Object.freeze(['usd', 'dollar', 'dollars', 'currency']),
	deposit: Object.freeze(['usd', 'dollar', 'dollars', 'currency']),
	term: Object.freeze(['mo', 'mos', 'month', 'months', 'duration']),
	temperature: Object.freeze(['celsius', 'temperature']),
	weight: Object.freeze(['kg', 'kilogram', 'kilograms', 'mass']),
	area: Object.freeze(['sqm', 'square', 'meter', 'meters']),
	noise: Object.freeze(['db', 'decibel', 'decibels']),
	hours: Object.freeze(['hr', 'hrs', 'hour', 'hours', 'duration']),
})

/** Matches comparison, audit, and linking connectors that let an unclaimed number share the next number's field unit in Gate 3B; range connectors such as `to` are excluded. */
export const REVISION_SHARED_UNIT_CONNECTOR_PATTERN =
	/^(?:\s*(?:and|or|vs\.?|versus|check|audit|tally|recount|gauge|figure|reading|count|second|paired|mirrored|duplicate|verified|mirror|of|is|at|gives|notes|shows|reads|lists|records|stands|totals|runs|:|-)\b)+\s*$/u

/** Matches a clean range connector (`to`, `through`, `thru`, or a dash) that separates two range endpoints in Gate 3B. */
export const REVISION_RANGE_CONNECTOR_PATTERN = /^\s*(?:(?:to|through|thru)\s+|[-–—]\s*)$/iu

/** Matches the text before a first endpoint that opens a `between X and Y` range in Gate 3B and Gate 3C. */
export const REVISION_BETWEEN_OPENER_PATTERN = /\bbetween\s+$/iu

/** Matches the connector joining the first endpoint to the second inside a `between X and Y` range. */
export const REVISION_BETWEEN_CONNECTOR_PATTERN = /^\s*and\s+$/iu

/** Maps domain numeric fields to lexical keywords used for clause-scoped silent-drop detection in Gate 3B. */
export const REVISION_FIELD_TOKENS: Readonly<Record<string, readonly string[]>> = Object.freeze({
	draft: Object.freeze(['draft', 'depth', 'waterline', 'keel', 'immersion', 'plimsoll']),
	length: Object.freeze(['length', 'span', 'beam', 'loa', 'overall']),
	score: Object.freeze(['score', 'rating', 'credit', 'fico', 'tier']),
	ratio: Object.freeze([
		'ratio',
		'dti',
		'debt',
		'leverage',
		'obligation',
		'burden',
		'repayment',
		'proportion',
	]),
	years: Object.freeze(['years', 'year', 'yrs', 'tenure', 'history', 'operating', 'trading']),
	income: Object.freeze(['income', 'revenue', 'salary', 'pay', 'earnings', 'inflow']),
	deposit: Object.freeze(['deposit', 'escrow', 'retainer', 'reserve', 'bond']),
	term: Object.freeze(['term', 'schedule', 'window', 'period', 'occupancy', 'tenancy']),
	temperature: Object.freeze([
		'temperature',
		'thermal',
		'probe',
		'temp',
		'chilled',
		'cold',
		'celsius',
	]),
	weight: Object.freeze(['weight', 'mass', 'crate', 'tonnage', 'payload', 'kilograms']),
	area: Object.freeze(['area', 'footprint', 'worksite', 'floor', 'parcel', 'acreage']),
	noise: Object.freeze(['noise', 'acoustic', 'ceiling', 'sound', 'decibel', 'decibels', 'volume']),
	hours: Object.freeze(['hours', 'hour', 'hrs', 'shift', 'workday', 'operating']),
})
