import type { FunnelStudyCaseOutcome, FunnelStudyReport } from './types.ts'
import { isArray, isBoolean, isFiniteNumber, isRecord, isString } from '@orkestrel/contract'

/**
 * Checks whether a funnel stage `model` string is non-empty and free of `>` and `#`.
 *
 * @param model - Candidate stage model string to inspect
 * @returns True if `model` is a non-empty string omitting `>` and `#`; false otherwise
 * @example
 * ```ts
 * isFunnelStageModelSafe('scratch-16m-v3-q8_0') // true
 * ```
 */
export function isFunnelStageModelSafe(model: unknown): model is string {
	return isString(model) && model.length > 0 && !model.includes('>') && !model.includes('#')
}

/**
 * Checks whether a value matches the per-case `FunnelStudyCaseOutcome` contract.
 *
 * @param value - Candidate value to inspect
 * @returns True if `value` conforms to `FunnelStudyCaseOutcome`; false otherwise
 * @example
 * ```ts
 * isFunnelStudyCaseOutcome({
 *   id: 'c1', content: '{}', stages: [0], escalated: false, refined: false,
 *   skipped: false, confirmed: false, exhausted: false, faults: 0, events: [],
 * }) // true
 * ```
 */
export function isFunnelStudyCaseOutcome(value: unknown): value is FunnelStudyCaseOutcome {
	return (
		isRecord(value) &&
		isString(value['id']) &&
		isString(value['content']) &&
		isArray(value['stages']) &&
		value['stages'].every(isFiniteNumber) &&
		(value['accepted'] === undefined || isFiniteNumber(value['accepted'])) &&
		isBoolean(value['escalated']) &&
		isBoolean(value['refined']) &&
		isBoolean(value['skipped']) &&
		isBoolean(value['confirmed']) &&
		isBoolean(value['exhausted']) &&
		isFiniteNumber(value['faults']) &&
		isArray(value['events'])
	)
}

/**
 * Checks whether a value matches the aggregate `FunnelStudyReport` contract.
 *
 * @param value - Candidate value to inspect
 * @returns True if `value` conforms to `FunnelStudyReport`; false otherwise
 * @example
 * ```ts
 * isFunnelStudyReport({
 *   total: 0, accepted: 0, escalated: 0, refined: 0, skipped: 0,
 *   confirmed: 0, exhausted: 0, faults: 0, share: 0, stage1: 0, cases: [],
 * }) // true
 * ```
 */
export function isFunnelStudyReport(value: unknown): value is FunnelStudyReport {
	return (
		isRecord(value) &&
		isFiniteNumber(value['total']) &&
		isFiniteNumber(value['accepted']) &&
		isFiniteNumber(value['escalated']) &&
		isFiniteNumber(value['refined']) &&
		isFiniteNumber(value['skipped']) &&
		isFiniteNumber(value['confirmed']) &&
		isFiniteNumber(value['exhausted']) &&
		isFiniteNumber(value['faults']) &&
		isFiniteNumber(value['share']) &&
		isFiniteNumber(value['stage1']) &&
		isArray(value['cases']) &&
		value['cases'].every(isFunnelStudyCaseOutcome)
	)
}
