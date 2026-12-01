import type {
	StudyHeadroomModel,
	StudyPromptCategory,
	StudyRecordDomain,
	StudyRecordTask,
} from './types.ts'

/** Holds the deterministic integer seed passed to `seededRandom` for all record generation. */
export const STUDY_RECORDS_SEED = 20261130

/** Holds the recording date stamped on sealed provenance records and manifests. */
export const STUDY_RECORDS_DATE = '2026-11-30'

/** Holds the local generator identifier recorded in every row's provenance and `seal.json`. */
export const STUDY_RECORDS_GENERATOR = 'orkestrel-train-records-v1'

/** Holds the licence recorded in every row's provenance. */
export const STUDY_RECORDS_LICENCE = 'MIT'

/** Holds all five sealed domains in canonical order. */
export const STUDY_RECORDS_DOMAINS: readonly StudyRecordDomain[] = Object.freeze([
	'berth',
	'loan',
	'lease',
	'shipment',
	'permit',
])

/** Holds the three training domains. */
export const STUDY_RECORDS_TRAIN_DOMAINS: readonly StudyRecordDomain[] = Object.freeze([
	'berth',
	'loan',
	'lease',
])

/** Holds the single held-out test domain. */
export const STUDY_RECORDS_TEST_DOMAINS: readonly StudyRecordDomain[] = Object.freeze(['shipment'])

/** Holds the single keep domain sized for `N >= 160` flip-bound verification. */
export const STUDY_RECORDS_KEEP_DOMAINS: readonly StudyRecordDomain[] = Object.freeze(['permit'])

/** Holds the two supervised tasks generated for each subject. */
export const STUDY_RECORDS_TASKS: readonly StudyRecordTask[] = Object.freeze(['verdict', 'reword'])

/** Holds the minimum keep-domain row floor (`3 / 160 = 0.01875` at zero negative flips). */
export const STUDY_RECORDS_KEEP_FLOOR = 160

/** Holds the maximum 95% one-sided upper bound permitted on the keep domain at zero flips. */
export const STUDY_RECORDS_KEEP_BOUND_CAP = 0.01875

/** Holds the number of verdict rows evaluated per domain in `headroom.json`. */
export const STUDY_RECORDS_VERDICT_SLICE_PER_DOMAIN = 4

/** Holds the number of reword rows evaluated per domain in `headroom.json`. */
export const STUDY_RECORDS_REWORD_SLICE_PER_DOMAIN = 2

/** Holds the strict greedy token cap for verdict-determination headroom reads. */
export const STUDY_RECORDS_VERDICT_MAX_TOKENS = 6

/** Holds the strict greedy token cap for faithful-rewording headroom reads. */
export const STUDY_RECORDS_REWORD_MAX_TOKENS = 32

/** Holds the two quantized base models evaluated for untrained headroom. */
export const STUDY_RECORDS_MODELS: readonly StudyHeadroomModel[] = Object.freeze([
	'smollm2:135m-instruct-q8_0',
	'qwen3.5:0.8b',
])

/** Holds the sixteen fixed base-capability prompt specifications before provenance attachment. */
export const STUDY_RECORDS_BASE_PROMPTS: ReadonlyArray<{
	readonly id: string
	readonly category: StudyPromptCategory
	readonly prompt: string
	readonly target: string
}> = Object.freeze([
	Object.freeze({
		id: 'base-001',
		category: 'arithmetic',
		prompt: '7 + 8 =',
		target: ' 15',
	}),
	Object.freeze({
		id: 'base-002',
		category: 'arithmetic',
		prompt: '9 * 6 =',
		target: ' 54',
	}),
	Object.freeze({
		id: 'base-003',
		category: 'arithmetic',
		prompt: '100 - 37 =',
		target: ' 63',
	}),
	Object.freeze({
		id: 'base-004',
		category: 'arithmetic',
		prompt: '144 / 12 =',
		target: ' 12',
	}),
	Object.freeze({
		id: 'base-005',
		category: 'geography',
		prompt: 'The capital of France is',
		target: ' Paris',
	}),
	Object.freeze({
		id: 'base-006',
		category: 'geography',
		prompt: 'The capital of Japan is',
		target: ' Tokyo',
	}),
	Object.freeze({
		id: 'base-007',
		category: 'geography',
		prompt: 'The capital of Italy is',
		target: ' Rome',
	}),
	Object.freeze({
		id: 'base-008',
		category: 'geography',
		prompt: 'The largest ocean on Earth is the',
		target: ' Pacific',
	}),
	Object.freeze({
		id: 'base-009',
		category: 'logic',
		prompt: 'If all metals conduct electricity and copper is a metal, then copper conducts',
		target: ' electricity',
	}),
	Object.freeze({
		id: 'base-010',
		category: 'logic',
		prompt: 'A triangle has three sides and a square has',
		target: ' four',
	}),
	Object.freeze({
		id: 'base-011',
		category: 'logic',
		prompt: 'Water freezes at 0 degrees',
		target: ' Celsius',
	}),
	Object.freeze({
		id: 'base-012',
		category: 'logic',
		prompt: 'Ice is solid, water is liquid, and steam is',
		target: ' gas',
	}),
	Object.freeze({
		id: 'base-013',
		category: 'sequence',
		prompt: 'Monday, Tuesday, Wednesday,',
		target: ' Thursday',
	}),
	Object.freeze({
		id: 'base-014',
		category: 'sequence',
		prompt: 'January, February, March,',
		target: ' April',
	}),
	Object.freeze({
		id: 'base-015',
		category: 'sequence',
		prompt: '2, 4, 6, 8,',
		target: ' 10',
	}),
	Object.freeze({
		id: 'base-016',
		category: 'sequence',
		prompt: 'North, East, South,',
		target: ' West',
	}),
])
