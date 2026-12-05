import type { CorrectionPlantedControlSummary, CorrectionStudyReport } from './types.ts'
import { isArray, isBoolean, isFiniteNumber, isRecord, isString } from '@orkestrel/contract'

/** Validates one `CorrectionPlantedControlSummary` entry. */
export function isCorrectionPlantedControlSummary(
	value: unknown,
): value is CorrectionPlantedControlSummary {
	if (!isRecord(value)) return false
	return (
		isString(value['name']) &&
		isBoolean(value['passed']) &&
		isFiniteNumber(value['promotions']) &&
		isBoolean(value['retainedInitialModel']) &&
		isString(value['detail'])
	)
}

/** Validates a parsed `CorrectionStudyReport` stored in `studies/correction/results.json`. */
export function isCorrectionStudyReport(value: unknown): value is CorrectionStudyReport {
	if (!isRecord(value) || value['version'] !== 1) return false
	return (
		isString(value['date']) &&
		isString(value['sealRecordsDigest']) &&
		isString(value['baseDigest']) &&
		isRecord(value['lora']) &&
		isRecord(value['slices']) &&
		isRecord(value['baseline']) &&
		isRecord(value['finalAccepted']) &&
		isArray(value['rounds']) &&
		isArray(value['plantedControls']) &&
		value['plantedControls'].every((item) => isCorrectionPlantedControlSummary(item))
	)
}
