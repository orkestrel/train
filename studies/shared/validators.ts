import type { Calibration, HeadRecord } from '@orkestrel/infer'
import type { BootstrapResult, TrainerLabel, TrainerSelection } from '@orkestrel/train'
import type { StudyCalibrationStats } from './types.ts'
import { isArray, isFiniteNumber, isNumber, isRecord, isString } from '@orkestrel/contract'

/** Validates a lowercase 64-character SHA-256 hex digest string. */
export function isStudySha256(value: unknown): value is string {
	return isString(value) && /^[0-9a-f]{64}$/u.test(value)
}

/** Validates a serialized `@orkestrel/infer` `HeadRecord` structure. */
export function isStudyHeadRecordValue(value: unknown): value is HeadRecord {
	return (
		isRecord(value) &&
		isString(value['base']) &&
		isNumber(value['depth']) &&
		isArray(value['labels']) &&
		isRecord(value['metrics'])
	)
}

/** Validates a serialized array of `@orkestrel/train` `TrainerLabel` objects. */
export function isStudyTrainerLabelArray(value: unknown): value is readonly TrainerLabel[] {
	return (
		isArray(value) &&
		value.every(
			(item) =>
				isRecord(item) &&
				isString(item['label']) &&
				isNumber(item['rows']) &&
				isNumber(item['auc']) &&
				isArray(item['table']),
		)
	)
}

/** Validates a serialized array of `@orkestrel/train` `TrainerSelection` objects. */
export function isStudyTrainerSelectionArray(value: unknown): value is readonly TrainerSelection[] {
	return (
		isArray(value) &&
		value.every((item) => isRecord(item) && isNumber(item['penalty']) && isNumber(item['auc']))
	)
}

/** Validates a serialized `@orkestrel/infer` `Calibration` record. */
export function isStudyCalibrationValue(value: unknown): value is Calibration {
	return (
		isRecord(value) &&
		isFiniteNumber(value['temperature']) &&
		value['temperature'] > 0 &&
		isArray(value['bias']) &&
		value['bias'].every(isFiniteNumber)
	)
}

/** Validates a serialized `StudyCalibrationStats` structure. */
export function isStudyCalibrationStats(value: unknown): value is StudyCalibrationStats {
	return isRecord(value) && isFiniteNumber(value['brier']) && isFiniteNumber(value['ece'])
}

/** Validates a serialized `@orkestrel/train` `BootstrapResult` structure. */
export function isStudyBootstrapResult(value: unknown): value is BootstrapResult {
	if (!isRecord(value)) return false
	const interval = value['interval']
	const control = value['control']
	return (
		isFiniteNumber(value['delta']) &&
		isFiniteNumber(value['baseline']) &&
		isFiniteNumber(value['candidate']) &&
		isFiniteNumber(value['error']) &&
		isFiniteNumber(value['probability']) &&
		isFiniteNumber(value['observations']) &&
		isFiniteNumber(value['clusters']) &&
		isRecord(interval) &&
		isFiniteNumber(interval['lower']) &&
		isFiniteNumber(interval['upper']) &&
		isFiniteNumber(interval['level']) &&
		isRecord(control) &&
		isFiniteNumber(control['delta']) &&
		isFiniteNumber(control['probability']) &&
		isFiniteNumber(control['seed'])
	)
}
