import type {
	StudyHeadroomReport,
	StudyModelHeadroom,
	StudySealFile,
	StudySealManifest,
} from './types.ts'
import { isArray, isBoolean, isFiniteNumber, isRecord, isString } from '@orkestrel/contract'
import { STUDY_RECORDS_DOMAINS, STUDY_RECORDS_MODELS } from './constants.ts'

/**
 * Checks whether a value is a `StudySealFile` digest record.
 *
 * @param value - Unknown value to inspect
 * @returns True when `value` carries finite `bytes`, `lines`, and 64-hex `sha256`
 */
export function isStudySealFile(value: unknown): value is StudySealFile {
	if (!isRecord(value)) return false
	return (
		isFiniteNumber(value['bytes']) &&
		isFiniteNumber(value['lines']) &&
		isString(value['sha256']) &&
		/^[0-9a-f]{64}$/.test(value['sha256'])
	)
}

/**
 * Checks whether a value is a valid `StudySealManifest` loaded from `seal.json`.
 *
 * @param value - Unknown parsed JSON value
 * @returns True when `value` matches `StudySealManifest`
 */
export function isStudySealManifest(value: unknown): value is StudySealManifest {
	if (!isRecord(value)) return false
	if (value['version'] !== 1) return false
	if (!isFiniteNumber(value['seed'])) return false
	if (!isString(value['date']) || !isString(value['generator'])) return false
	if (!isString(value['digest']) || !/^[0-9a-f]{64}$/.test(value['digest'])) return false
	const domains = value['domains']
	const counts = value['counts']
	const files = value['files']
	if (!isRecord(domains) || !isRecord(counts) || !isRecord(files)) return false
	if (
		!isArray(domains['train']) ||
		!isArray(domains['test']) ||
		!isArray(domains['keep']) ||
		!isArray(value['tasks'])
	) {
		return false
	}
	if (!isFiniteNumber(counts['totalRows']) || !isFiniteNumber(counts['prompts'])) return false
	if (!isRecord(counts['domains'])) return false
	for (const domain of STUDY_RECORDS_DOMAINS) {
		if (!isRecord(counts['domains'][domain])) return false
	}
	const fileEntries = Object.values(files)
	return fileEntries.length > 0 && fileEntries.every(isStudySealFile)
}

/**
 * Checks whether a value is a `StudyModelHeadroom` block inside `headroom.json`.
 *
 * @param value - Unknown parsed JSON value
 * @returns True when `value` matches `StudyModelHeadroom`
 */
export function isStudyModelHeadroom(value: unknown): value is StudyModelHeadroom {
	if (!isRecord(value)) return false
	if (!isString(value['model']) || value['quantization'] !== 'q8_0') return false
	if (!isString(value['backboneDigest']) || !/^[0-9a-f]{64}$/.test(value['backboneDigest'])) {
		return false
	}
	const verdict = value['verdict']
	const reword = value['reword']
	const prompts = value['prompts']
	if (!isRecord(verdict) || !isRecord(reword) || !isRecord(prompts)) return false
	return (
		isFiniteNumber(verdict['sampleCount']) &&
		isFiniteNumber(verdict['accuracy']) &&
		isArray(verdict['samples']) &&
		isFiniteNumber(reword['sampleCount']) &&
		isFiniteNumber(reword['meanTokenOverlap']) &&
		isArray(reword['samples']) &&
		isFiniteNumber(prompts['sampleCount']) &&
		isFiniteNumber(prompts['meanTokenLogprob']) &&
		isArray(prompts['samples'])
	)
}

/**
 * Checks whether a value is a valid `StudyHeadroomReport` loaded from `headroom.json`.
 *
 * @param value - Unknown parsed JSON value
 * @returns True when `value` matches `StudyHeadroomReport`
 */
export function isStudyHeadroomReport(value: unknown): value is StudyHeadroomReport {
	if (!isRecord(value)) return false
	if (value['version'] !== 1) return false
	if (!isString(value['seal']) || !/^[0-9a-f]{64}$/.test(value['seal'])) return false
	if (!isString(value['date']) || !isBoolean(value['strict']) || !value['strict']) return false
	if (!isRecord(value['slice']) || !isRecord(value['models'])) return false
	for (const model of STUDY_RECORDS_MODELS) {
		if (!isStudyModelHeadroom(value['models'][model])) return false
	}
	return true
}
