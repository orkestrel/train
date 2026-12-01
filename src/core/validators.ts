import type { TrainerRow } from './types.js'
import { holds, isRecord, isString } from '@orkestrel/contract'
import { ROW_KEYS } from './constants.js'

/**
 * Checks whether a value is a training row: a plain record of a string `state`, a string `label`,
 * and an optional non-empty string `group`.
 *
 * @remarks
 * A row is owned data, so a record carrying any other member, an empty `group`, or a non-string
 * `group` is refused. Never throws, whatever the value's accessors do.
 *
 * @param value - The value to inspect
 * @returns True if the value is a training row; false otherwise
 *
 * @example
 * ```ts
 * isTrainerRow({ state: 'user: hi', label: 'chatter' }) // true
 * isTrainerRow({ state: 'user: hi', label: 'chatter', group: 'conv-1' }) // true
 * isTrainerRow({ state: 'user: hi', label: 'chatter', group: '' }) // false
 * ```
 */
export function isTrainerRow(value: unknown): value is TrainerRow {
	return holds(() => {
		if (!isRecord(value)) return false
		const keys = Object.keys(value)
		if (!ROW_KEYS.every((key) => Object.hasOwn(value, key))) return false
		if (!keys.every((key) => ROW_KEYS.includes(key) || key === 'group')) return false
		if (!isString(value['state']) || !isString(value['label'])) return false
		if (Object.hasOwn(value, 'group')) {
			return isString(value['group']) && value['group'].length > 0
		}
		return true
	})
}
