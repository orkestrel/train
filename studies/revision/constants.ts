import type { ExtractionDomain } from '../extraction/index.ts'
import type { RevisionArm, RevisionQuota, RevisionRole, RevisionSplit } from './types.ts'

/** Identifies the fourth study iteration (`v4`) for closed-loop belief revision. */
export const REVISION_STUDY_VERSION = 4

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

/** Lists the five mutually exclusive multi-document pair relations. */
export const REVISION_RELATIONS = Object.freeze([
	'corroborated',
	'extended',
	'revised',
	'contested',
	'ambiguous',
] as const)

/** Lists pair splits (`train`, `dev`, `seen`, `unseen`). */
export const REVISION_SPLITS = Object.freeze(['train', 'dev', 'seen', 'unseen'] as const)

/** Lists closed-loop domain verdict literals. */
export const REVISION_VERDICTS = Object.freeze(['met', 'unmet', 'abstain'] as const)

/** Lists deterministic extractor-to-memory store operations. */
export const REVISION_OPERATIONS = Object.freeze(['add', 'supersede', 'skip'] as const)

/** Lists stored claim lifecycle statuses aligned with `@orkestrel/memory@0.0.3`. */
export const REVISION_STATUSES = Object.freeze([
	'held',
	'superseded',
	'retracted',
	'contested',
] as const)

/** Lists offline error classes for `D-MECH-20` threshold tracking (`>= 1%`). */
export const REVISION_FAULTS = Object.freeze([
	'slot',
	'binding',
	'reference',
	'abstention',
	'commit',
	'schema',
	'truncation',
] as const)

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

/** Declares per-domain pair counts matching the reconciled 420-pair sealed evaluation design. */
export const REVISION_QUOTAS: Readonly<Record<RevisionSplit, RevisionQuota>> = Object.freeze({
	train: Object.freeze({
		corroborated: 10,
		extended: 10,
		revised: 10,
		contested: 16,
		ambiguous: 14,
	}),
	dev: Object.freeze({
		corroborated: 4,
		extended: 4,
		revised: 4,
		contested: 6,
		ambiguous: 6,
	}),
	seen: Object.freeze({
		corroborated: 12,
		extended: 12,
		revised: 18,
		contested: 24,
		ambiguous: 18,
	}),
	unseen: Object.freeze({
		corroborated: 12,
		extended: 12,
		revised: 18,
		contested: 24,
		ambiguous: 18,
	}),
})

/** Fixes single-document `interpret` anchor count per seen domain inside training splits. */
export const REVISION_ANCHORS_PER_DOMAIN = 12

/** Lists pre-registered Holm-corrected pairwise McNemar comparisons (`v4.1` 6-comparison family). */
export const REVISION_COMPARISONS: ReadonlyArray<
	readonly [candidate: RevisionArm, baseline: RevisionArm]
> = Object.freeze([
	['thinkAdapter', 'directAdapter'],
	['dualDirect', 'directAdapter'],
	['dualThink', 'thinkAdapter'],
	['thinkAdapter', 'latestWins'],
	['thinkAdapter', 'shuffledThink'],
	['dualEscalation', 'dualThink'],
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
 * identical numeral slots `{S}`, `{R}`, and clause bodies `{BODY}`) per split and role.
 */
export const REVISION_SKELETONS: Readonly<
	Record<RevisionSplit, Readonly<Record<RevisionRole, readonly string[]>>>
> = Object.freeze({
	train: Object.freeze({
		A: Object.freeze([
			'Record {S} (prior ref {R}) logs section alpha as follows: {BODY}.',
			'Station entry {S} with baseline tag {R} reports primary reading: {BODY}.',
			'Docket sheet {S} indexing code {R} states deck parameters: {BODY}.',
		]),
		B: Object.freeze([
			'Record {S} (prior ref {R}) logs section beta as follows: {BODY}.',
			'Station entry {S} with link tag {R} reports secondary reading: {BODY}.',
			'Docket sheet {S} referencing code {R} states addendum parameters: {BODY}.',
		]),
	}),
	dev: Object.freeze({
		A: Object.freeze([
			'Harbor ledger {S} citing pointer {R} notes initial figures: {BODY}.',
			'Inspect desk {S} beside index {R} sets opening specification: {BODY}.',
			'Audit voucher {S} pinning clue {R} enters provisional data: {BODY}.',
		]),
		B: Object.freeze([
			'Harbor ledger {S} citing pointer {R} notes follow-on figures: {BODY}.',
			'Inspect desk {S} beside index {R} sets companion specification: {BODY}.',
			'Audit voucher {S} pinning clue {R} enters supplemental data: {BODY}.',
		]),
	}),
	seen: Object.freeze({
		A: Object.freeze([
			'Manifest {S} marked marker {R} transmits initial dossier: {BODY}.',
			'Roster slip {S} tracking key {R} establishes opening record: {BODY}.',
			'Survey sheet {S} bearing handle {R} details initial scope: {BODY}.',
		]),
		B: Object.freeze([
			'Manifest {S} marked marker {R} transmits counterpart dossier: {BODY}.',
			'Roster slip {S} tracking key {R} establishes counterpart record: {BODY}.',
			'Survey sheet {S} bearing handle {R} details counterpart scope: {BODY}.',
		]),
	}),
	unseen: Object.freeze({
		A: Object.freeze([
			'Dispatch brief {S} holding tracer {R} outlines opening packet: {BODY}.',
			'Clearance form {S} carrying badge {R} captures opening terms: {BODY}.',
			'Transit ticket {S} archiving trace {R} posts advance summary: {BODY}.',
		]),
		B: Object.freeze([
			'Dispatch brief {S} holding tracer {R} outlines paired packet: {BODY}.',
			'Clearance form {S} carrying badge {R} captures paired terms: {BODY}.',
			'Transit ticket {S} archiving trace {R} posts matched summary: {BODY}.',
		]),
	}),
})
