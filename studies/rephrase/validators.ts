import type {
	RephraseFaultCode,
	RephraseMutantAuditReport,
	RephraseRecordOrigin,
	RephraseTaskKind,
	RephraseVerificationResult,
} from './types.ts'
import { isArray, isBoolean, isFiniteNumber, isRecord, isString } from '@orkestrel/contract'
import { REPHRASE_FAULT_CODES, REPHRASE_RECORD_ORIGINS, REPHRASE_TASK_KINDS } from './constants.ts'

/** Checks whether `value` names a supported prompt-rephrase task family. */
export function isRephraseTaskKind(value: unknown): value is RephraseTaskKind {
	return isString(value) && REPHRASE_TASK_KINDS.some((kind) => kind === value)
}

/** Checks whether `value` names a supported provenance origin in `studies/rephrase/`. */
export function isRephraseRecordOrigin(value: unknown): value is RephraseRecordOrigin {
	return isString(value) && REPHRASE_RECORD_ORIGINS.some((origin) => origin === value)
}

/** Checks whether `value` names a known deterministic prompt-rephrase verification fault. */
export function isRephraseFaultCode(value: unknown): value is RephraseFaultCode {
	return isString(value) && REPHRASE_FAULT_CODES.some((code) => code === value)
}

/** Checks whether `value` conforms to `RephraseVerificationResult`. */
export function isRephraseVerificationResult(value: unknown): value is RephraseVerificationResult {
	return (
		isRecord(value) &&
		isBoolean(value['ok']) &&
		isArray(value['faults']) &&
		value['faults'].every(isRephraseFaultCode) &&
		isArray(value['details']) &&
		value['details'].every(isString) &&
		isFiniteNumber(value['similarity'])
	)
}

/** Checks whether `value` conforms to `RephraseMutantAuditReport`. */
export function isRephraseMutantAuditReport(value: unknown): value is RephraseMutantAuditReport {
	return (
		isRecord(value) &&
		isFiniteNumber(value['tested']) &&
		isFiniteNumber(value['rejected']) &&
		isBoolean(value['passed']) &&
		isArray(value['escapedIds']) &&
		value['escapedIds'].every(isString)
	)
}
