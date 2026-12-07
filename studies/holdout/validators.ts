import type { StudyHoldoutSealManifest } from './types.ts'
import { isArray, isFiniteNumber, isRecord, isString } from '@orkestrel/contract'
import { isStudySealFile } from '../records/validators.ts'
import { STUDY_HOLDOUT_DOMAINS } from './constants.ts'

/**
 * Checks whether a parsed JSON value matches `StudyHoldoutSealManifest`.
 *
 * @param value - Unknown parsed JSON value
 * @returns True if `value` matches `StudyHoldoutSealManifest`; false otherwise
 */
export function isStudyHoldoutSealManifest(value: unknown): value is StudyHoldoutSealManifest {
	if (!isRecord(value)) return false
	if (value['version'] !== 1) return false
	if (!isFiniteNumber(value['seed'])) return false
	if (!isString(value['date']) || !isString(value['generator'])) return false
	if (!isString(value['digest']) || !/^[0-9a-f]{64}$/.test(value['digest'])) return false
	const domains = value['domains']
	const counts = value['counts']
	const files = value['files']
	if (!isRecord(domains) || !isRecord(counts) || !isRecord(files)) return false
	if (!isArray(domains['test']) || !isArray(domains['keep']) || !isArray(value['tasks'])) {
		return false
	}
	if (
		!isFiniteNumber(counts['total']) ||
		!isFiniteNumber(counts['verdicts']) ||
		!isFiniteNumber(counts['keep']) ||
		!isFiniteNumber(counts['unseen'])
	) {
		return false
	}
	if (!isRecord(counts['domains'])) return false
	for (const domain of STUDY_HOLDOUT_DOMAINS) {
		if (!isRecord(counts['domains'][domain])) return false
	}
	const entries = Object.values(files)
	return entries.length > 0 && entries.every(isStudySealFile)
}
