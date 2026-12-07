import type { StudyRecordTask } from '../records/types.ts'
import type { StudyHoldoutDomain } from './types.ts'

/** Holds the fresh Track B deterministic integer seed (`0` overlap with `studies/records` seed `20261130`). */
export const STUDY_HOLDOUT_SEED = 20261208

/** Holds the recording date stamped on Track B holdout provenance and manifests. */
export const STUDY_HOLDOUT_DATE = '2026-12-07'

/** Holds the local generator identifier recorded in every holdout row and `seal.json`. */
export const STUDY_HOLDOUT_GENERATOR = 'orkestrel-train-holdout-v1'

/** Holds the licence recorded in every holdout row's provenance. */
export const STUDY_HOLDOUT_LICENCE = 'MIT'

/** Holds both Track B holdout domains in canonical order. */
export const STUDY_HOLDOUT_DOMAINS: readonly StudyHoldoutDomain[] = Object.freeze([
	'audit',
	'freight',
])

/** Holds the unseen held-out test holdout domain (`80` rows across `40` subjects). */
export const STUDY_HOLDOUT_TEST_DOMAINS: readonly StudyHoldoutDomain[] = Object.freeze(['freight'])

/** Holds the regression keep holdout domain (`640` rows across `320` subjects). */
export const STUDY_HOLDOUT_KEEP_DOMAINS: readonly StudyHoldoutDomain[] = Object.freeze(['audit'])

/** Holds the two supervised tasks generated for each holdout subject. */
export const STUDY_HOLDOUT_TASKS: readonly StudyRecordTask[] = Object.freeze(['verdict', 'reword'])

/** Holds the Track B keep-domain verdict count (`320` subjects for `3 / 320 = 0.009375` bound). */
export const STUDY_HOLDOUT_KEEP_VERDICTS = 320

/** Holds the Track B keep-row total (`320` subjects x `2` tasks = `640` keep rows). */
export const STUDY_HOLDOUT_KEEP_TOTAL = 640

/** Holds the maximum 95% one-sided upper bound permitted on the holdout keep set at zero flips (`3 / 320`). */
export const STUDY_HOLDOUT_KEEP_BOUND_CAP = 0.009375

/** Holds the Track B unseen test-row total (`40` subjects x `2` tasks = `80` unseen rows). */
export const STUDY_HOLDOUT_UNSEEN_TOTAL = 80
