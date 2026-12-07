import type {
	PreferenceArmName,
	PreferenceArmReading,
	PreferenceDatasetSummary,
	PreferenceHeadArmReading,
	PreferenceHeadEvaluation,
	PreferenceSealedSummary,
	PreferenceStackDecision,
	PreferenceStudyReport,
} from './types.ts'
import { isArray, isBoolean, isFiniteNumber, isRecord, isString } from '@orkestrel/contract'
import { isPreferenceState } from '@orkestrel/train'
import { isRewritePermitReading } from '../rewrite/index.ts'
import { isStudyBootstrapResult, isStudyCalibrationStats, isStudySha256 } from '../shared/index.ts'
import { PREFERENCE_ARM_NAMES } from './constants.ts'

/**
 * Reports whether a value names one of the Wave 3B preference study arms.
 *
 * @param value - Value to validate
 * @returns True if `value` is listed in `PREFERENCE_ARM_NAMES`
 *
 * @example
 * ```ts
 * isPreferenceArmName('orpo') // true
 * ```
 */
export function isPreferenceArmName(value: unknown): value is PreferenceArmName {
	return PREFERENCE_ARM_NAMES.some((name) => name === value)
}

/**
 * Reports whether a value is a valid `PreferenceDatasetSummary` record.
 *
 * @param value - Value to validate
 * @returns True when every dataset summary count and metric is valid
 *
 * @example
 * ```ts
 * isPreferenceDatasetSummary({}) // false
 * ```
 */
export function isPreferenceDatasetSummary(value: unknown): value is PreferenceDatasetSummary {
	if (!isRecord(value)) return false
	return (
		isFiniteNumber(value['trainPairs']) &&
		isFiniteNumber(value['testPairs']) &&
		isFiniteNumber(value['keepPrompts']) &&
		isFiniteNumber(value['cleanPassed']) &&
		isFiniteNumber(value['cleanTotal']) &&
		isBoolean(value['overlapClean']) &&
		isFiniteNumber(value['repeatConsistencyCount']) &&
		isFiniteNumber(value['repeatConsistencyTotal']) &&
		isFiniteNumber(value['repeatConsistencyRate']) &&
		isFiniteNumber(value['chosenLonger']) &&
		isFiniteNumber(value['rejectedLonger']) &&
		isFiniteNumber(value['ties']) &&
		isFiniteNumber(value['lengthBaseline'])
	)
}

/**
 * Reports whether a value is a valid `PreferenceHeadArmReading` record.
 *
 * @param value - Value to validate
 * @returns True when `arm`, `bias`, and `calibration` fields are well-formed
 *
 * @example
 * ```ts
 * isPreferenceHeadArmReading({}) // false
 * ```
 */
export function isPreferenceHeadArmReading(value: unknown): value is PreferenceHeadArmReading {
	if (!isRecord(value)) return false
	const armOk = value['arm'] === 'judge' || value['arm'] === 'judge-shuffled'
	const penaltyOk = value['penalty'] === null || isFiniteNumber(value['penalty'])
	const bias = value['bias']
	const biasOk =
		isRecord(bias) &&
		isFiniteNumber(bias['pairs']) &&
		isFiniteNumber(bias['agreement']) &&
		isFiniteNumber(bias['flips']) &&
		isFiniteNumber(bias['rate']) &&
		isFiniteNumber(bias['lean']) &&
		isFiniteNumber(bias['longer']) &&
		isFiniteNumber(bias['baseline'])
	return (
		armOk &&
		isFiniteNumber(value['trainRows']) &&
		penaltyOk &&
		isFiniteNumber(value['trainMs']) &&
		biasOk &&
		isStudyCalibrationStats(value['calibration'])
	)
}

/**
 * Reports whether a value is a valid `PreferenceHeadEvaluation` record.
 *
 * @param value - Value to validate
 * @returns True when judge, shuffled control, and bootstrap comparisons match their schema
 *
 * @example
 * ```ts
 * isPreferenceHeadEvaluation({}) // false
 * ```
 */
export function isPreferenceHeadEvaluation(value: unknown): value is PreferenceHeadEvaluation {
	if (!isRecord(value)) return false
	return (
		isPreferenceHeadArmReading(value['judge']) &&
		isPreferenceHeadArmReading(value['shuffled']) &&
		isStudyBootstrapResult(value['vsShuffled']) &&
		isStudyBootstrapResult(value['vsLengthBaseline']) &&
		isBoolean(value['passedBars'])
	)
}

/**
 * Reports whether a value is a valid `PreferenceSealedSummary` record.
 *
 * @param value - Value to validate
 * @returns True when all 240-outcome sealed metrics and flip counts are finite numbers
 *
 * @example
 * ```ts
 * isPreferenceSealedSummary({}) // false
 * ```
 */
export function isPreferenceSealedSummary(value: unknown): value is PreferenceSealedSummary {
	if (!isRecord(value)) return false
	return (
		isFiniteNumber(value['permitPassed']) &&
		isFiniteNumber(value['permitTotal']) &&
		isFiniteNumber(value['permitAccuracy']) &&
		isFiniteNumber(value['shipmentVerdictPassed']) &&
		isFiniteNumber(value['shipmentVerdictTotal']) &&
		isFiniteNumber(value['shipmentVerdictAccuracy']) &&
		isFiniteNumber(value['shipmentRewordPassed']) &&
		isFiniteNumber(value['shipmentRewordTotal']) &&
		isFiniteNumber(value['shipmentRewordPassRate']) &&
		isFiniteNumber(value['basePromptMatches']) &&
		isFiniteNumber(value['basePromptTotal']) &&
		isFiniteNumber(value['totalNegativeFlips'])
	)
}

/**
 * Reports whether a value is a valid `PreferenceArmReading` record.
 *
 * @param value - Value to validate
 * @returns True when arm identity, calibration, pairwise NLL metrics, and bootstraps are valid
 *
 * @example
 * ```ts
 * isPreferenceArmReading({}) // false
 * ```
 */
export function isPreferenceArmReading(value: unknown): value is PreferenceArmReading {
	if (!isRecord(value)) return false
	const sealedOk = value['sealed'] === null || isPreferenceSealedSummary(value['sealed'])
	const shuffledOk = value['vsShuffled'] === null || isStudyBootstrapResult(value['vsShuffled'])
	return (
		isPreferenceArmName(value['arm']) &&
		isFiniteNumber(value['rowCount']) &&
		isBoolean(value['overlapClean']) &&
		isFiniteNumber(value['activeScale']) &&
		isRewritePermitReading(value['rawPermit']) &&
		isRewritePermitReading(value['calibratedPermit']) &&
		isFiniteNumber(value['pairWins']) &&
		isFiniteNumber(value['pairTotal']) &&
		isFiniteNumber(value['pairAgreement']) &&
		isFiniteNumber(value['meanMargin']) &&
		isFiniteNumber(value['meanChosenNll']) &&
		isFiniteNumber(value['meanRejectedNll']) &&
		sealedOk &&
		isStudyBootstrapResult(value['vsBase']) &&
		shuffledOk &&
		isBoolean(value['eligible'])
	)
}

/**
 * Reports whether a value is a valid `PreferenceStackDecision` record.
 *
 * @param value - Value to validate
 * @returns True when stack composition and promotion fields satisfy their types
 *
 * @example
 * ```ts
 * isPreferenceStackDecision({}) // false
 * ```
 */
export function isPreferenceStackDecision(value: unknown): value is PreferenceStackDecision {
	if (!isRecord(value)) return false
	const baseArmOk =
		value['baseArm'] === null || value['baseArm'] === 'orpo' || value['baseArm'] === 'simpo'
	const promotedArmOk =
		value['promotedArm'] === null ||
		value['promotedArm'] === 'orpo' ||
		value['promotedArm'] === 'simpo'
	const baseScaleOk = value['baseScale'] === null || isFiniteNumber(value['baseScale'])
	const stackShaOk =
		value['stackAdapterSha256'] === null || isStudySha256(value['stackAdapterSha256'])
	const promotedShaOk = value['promotedSha256'] === null || isStudySha256(value['promotedSha256'])
	return (
		baseArmOk &&
		baseScaleOk &&
		isFiniteNumber(value['fStarScale']) &&
		stackShaOk &&
		isBoolean(value['item11Triggered']) &&
		isPreferenceState(value['state']) &&
		isBoolean(value['promoted']) &&
		promotedArmOk &&
		promotedShaOk &&
		isString(value['reason'])
	)
}

/**
 * Reports whether a value conforms to `PreferenceStudyReport`.
 *
 * @param value - Parsed JSON object from `studies/preference/results.json`
 * @returns True when every section of the preference study report passes validation
 *
 * @example
 * ```ts
 * isPreferenceStudyReport({}) // false
 * ```
 */
export function isPreferenceStudyReport(value: unknown): value is PreferenceStudyReport {
	if (!isRecord(value)) return false
	return (
		value['version'] === 1 &&
		isString(value['date']) &&
		isFiniteNumber(value['seed']) &&
		isString(value['generator']) &&
		isStudySha256(value['recordsDigest']) &&
		isStudySha256(value['baseDigest']) &&
		isStudySha256(value['fStarDigest']) &&
		isRecord(value['lora']) &&
		isPreferenceDatasetSummary(value['dataset']) &&
		isPreferenceHeadEvaluation(value['head']) &&
		isArray(value['arms']) &&
		value['arms'].every((item) => isPreferenceArmReading(item)) &&
		isPreferenceStackDecision(value['stack'])
	)
}
