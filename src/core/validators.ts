import type { TrainerRow } from './types.js'
import { holds, isRecord, isString, matchesExactKeys } from '@orkestrel/contract'
import { ROW_KEYS } from './constants.js'

/**
 * Checks whether a value is a training row: a plain record of exactly a string `state` and a
 * string `label`.
 *
 * @remarks
 * A row is owned data, so a record carrying any other member is refused. Never throws, whatever the
 * value's accessors do.
 *
 * @param value - The value to inspect
 * @returns True if the value is a training row; false otherwise
 *
 * @example
 * ```ts
 * isTrainerRow({ state: 'user: hi', label: 'chatter' }) // true
 * isTrainerRow({ state: 'user: hi', label: 'chatter', id: 7 }) // false
 * ```
 */
export function isTrainerRow(value: unknown): value is TrainerRow {
	return holds(
		() =>
			isRecord(value) &&
			matchesExactKeys(value, ROW_KEYS) &&
			isString(value['state']) &&
			isString(value['label']),
	)
}
