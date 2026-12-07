import type {
	CorrectionHoldoutDomainSummary,
	CorrectionHoldoutSummary,
	CorrectionPlantedControlSummary,
	CorrectionRecipe,
	CorrectionStudyReport,
} from './types.ts'
import { isArray, isBoolean, isFiniteNumber, isRecord, isString } from '@orkestrel/contract'

/** Validates one `CorrectionRecipe` entry. */
export function isCorrectionRecipe(value: unknown): value is CorrectionRecipe {
	return (
		isRecord(value) &&
		isFiniteNumber(value['rate']) &&
		value['rate'] > 0 &&
		isFiniteNumber(value['scale']) &&
		value['scale'] > 0
	)
}

/** Validates one `CorrectionHoldoutDomainSummary` entry. */
export function isCorrectionHoldoutDomainSummary(
	value: unknown,
): value is CorrectionHoldoutDomainSummary {
	return (
		isRecord(value) &&
		isFiniteNumber(value['count']) &&
		isFiniteNumber(value['baselineAccuracy']) &&
		isFiniteNumber(value['finalAccuracy']) &&
		isRecord(value['flips'])
	)
}

/** Validates a `CorrectionHoldoutSummary` entry. */
export function isCorrectionHoldoutSummary(value: unknown): value is CorrectionHoldoutSummary {
	return (
		isRecord(value) &&
		isString(value['sealHoldoutDigest']) &&
		isCorrectionHoldoutDomainSummary(value['audit']) &&
		isCorrectionHoldoutDomainSummary(value['freight']) &&
		isFiniteNumber(value['totalNegativeFlips'])
	)
}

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
	const strategyRaw = value['strategy']
	const strategyOk =
		strategyRaw === undefined ||
		(isRecord(strategyRaw) &&
			isBoolean(strategyRaw['balance']) &&
			isFiniteNumber(strategyRaw['ratio']) &&
			isArray(strategyRaw['recipes']) &&
			strategyRaw['recipes'].every((recipe) => isCorrectionRecipe(recipe)))
	const holdoutRaw = value['holdout']
	const holdoutOk = holdoutRaw === undefined || isCorrectionHoldoutSummary(holdoutRaw)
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
		value['plantedControls'].every((item) => isCorrectionPlantedControlSummary(item)) &&
		strategyOk &&
		holdoutOk
	)
}
