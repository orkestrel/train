import type { Calibration, HeadRecord } from '@orkestrel/infer'
import type { BootstrapResult, TrainerLabel, TrainerSelection } from '@orkestrel/train'
import type {
	StudyCalibrationStats,
	StudyCheckpointOptions,
	StudyWebGpuGenerateEntry,
} from './types.ts'
import {
	holds,
	isArray,
	isBoolean,
	isFiniteNumber,
	isNonEmptyString,
	isNonNegativeInteger,
	isNonNegativeNumber,
	isNumber,
	isRecord,
	isSafeInteger,
	isString,
} from '@orkestrel/contract'
import { SHA256_PATTERN } from '@orkestrel/infer'
import { isCheckpointId } from '@orkestrel/train'

/** Validates a lowercase 64-character SHA-256 hex digest string. */
export function isStudySha256(value: unknown): value is string {
	return holds(() => isString(value) && SHA256_PATTERN.test(value))
}

/** Validates a persisted study checkpoint configuration record. */
export function isStudyCheckpointOptions(value: unknown): value is StudyCheckpointOptions {
	return holds(
		() =>
			isRecord(value) &&
			isCheckpointId(value['id']) &&
			isSafeInteger(value['every']) &&
			value['every'] >= 1 &&
			isBoolean(value['resume']),
	)
}

/** Validates a persisted evaluation generation progress row. */
export function isStudyWebGpuGenerateEntry(value: unknown): value is StudyWebGpuGenerateEntry {
	return holds(
		() =>
			isRecord(value) &&
			isNonEmptyString(value['id']) &&
			isString(value['text']) &&
			isNonNegativeInteger(value['tokens']) &&
			isNonNegativeNumber(value['ms']),
	)
}

/** Validates a serialized `@orkestrel/infer` `HeadRecord` structure. */
export function isStudyHeadRecordValue(value: unknown): value is HeadRecord {
	return holds(
		() =>
			isRecord(value) &&
			isString(value['base']) &&
			isNumber(value['depth']) &&
			isArray(value['labels']) &&
			isRecord(value['metrics']),
	)
}

/** Validates a serialized array of `@orkestrel/train` `TrainerLabel` objects. */
export function isStudyTrainerLabelArray(value: unknown): value is readonly TrainerLabel[] {
	return holds(
		() =>
			isArray(value) &&
			value.every(
				(item) =>
					isRecord(item) &&
					isString(item['label']) &&
					isNumber(item['rows']) &&
					isNumber(item['auc']) &&
					isArray(item['table']),
			),
	)
}

/** Validates a serialized array of `@orkestrel/train` `TrainerSelection` objects. */
export function isStudyTrainerSelectionArray(value: unknown): value is readonly TrainerSelection[] {
	return holds(
		() =>
			isArray(value) &&
			value.every((item) => isRecord(item) && isNumber(item['penalty']) && isNumber(item['auc'])),
	)
}

/** Validates a serialized `@orkestrel/infer` `Calibration` record. */
export function isStudyCalibrationValue(value: unknown): value is Calibration {
	return holds(
		() =>
			isRecord(value) &&
			isFiniteNumber(value['temperature']) &&
			value['temperature'] > 0 &&
			isArray(value['bias']) &&
			value['bias'].every(isFiniteNumber),
	)
}

/** Validates a serialized `StudyCalibrationStats` structure. */
export function isStudyCalibrationStats(value: unknown): value is StudyCalibrationStats {
	return holds(
		() => isRecord(value) && isFiniteNumber(value['brier']) && isFiniteNumber(value['ece']),
	)
}

/** Validates a serialized `@orkestrel/train` `BootstrapResult` structure. */
export function isStudyBootstrapResult(value: unknown): value is BootstrapResult {
	return holds(() => {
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
	})
}
