import type { Checkpoint, CheckpointMode, CheckpointTarget, TrainerRow } from './types.js'
import {
	holds,
	isArray,
	isBoundedJSONRecord,
	isFiniteNumber,
	isFloat32Array,
	isRecord,
	isSafeInteger,
	isString,
} from '@orkestrel/contract'
import { SHA256_PATTERN } from '@orkestrel/learn'
import { CHECKPOINT_ID_PATTERN, ROW_KEYS } from './constants.js'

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

/**
 * Checks whether a value is a valid checkpoint store identifier matching `CHECKPOINT_ID_PATTERN`.
 *
 * @remarks
 * Never throws, whatever the value's accessors or prototype do.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid checkpoint identifier; false otherwise
 *
 * @example
 * ```ts
 * isCheckpointId('run-1.step_10') // true
 * isCheckpointId('../escape') // false
 * ```
 */
export function isCheckpointId(value: unknown): value is string {
	return holds(() => isString(value) && CHECKPOINT_ID_PATTERN.test(value))
}

/**
 * Checks whether a value is an admitted checkpoint training mode (`'adapter'` or `'section'`).
 *
 * @param value - The value to inspect
 * @returns True if the value is an admitted mode; false otherwise
 *
 * @example
 * ```ts
 * isCheckpointMode('adapter') // true
 * isCheckpointMode('other') // false
 * ```
 */
export function isCheckpointMode(value: unknown): value is CheckpointMode {
	return value === 'adapter' || value === 'section'
}

/**
 * Checks whether a value is a valid checkpoint target with positive dimensions and finite
 * single-precision parameter and Adam moment arrays of matching length.
 *
 * @remarks
 * Never throws, whatever the value's accessors do.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid checkpoint target; false otherwise
 *
 * @example
 * ```ts
 * isCheckpointTarget({
 * 	name: 'blk.0.attn_q.lora_a',
 * 	rows: 1,
 * 	columns: 2,
 * 	parameters: Float32Array.of(0.1, 0.2),
 * 	first: Float32Array.of(0, 0),
 * 	second: Float32Array.of(0, 0),
 * }) // true
 * ```
 */
export function isCheckpointTarget(value: unknown): value is CheckpointTarget {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = ['name', 'rows', 'columns', 'parameters', 'first', 'second']
		const keys = Object.keys(value)
		if (!allowed.every((key) => Object.hasOwn(value, key))) return false
		if (!keys.every((key) => allowed.includes(key))) return false
		const { name, rows, columns, parameters, first, second } = value
		if (!isString(name) || name.length === 0 || name.includes('\0')) return false
		if (!isSafeInteger(rows) || rows < 1 || !isSafeInteger(columns) || columns < 1) return false
		const total = rows * columns
		if (!Number.isSafeInteger(total)) return false
		if (!isFloat32Array(parameters) || !isFloat32Array(first) || !isFloat32Array(second)) {
			return false
		}
		if (parameters.length !== total || first.length !== total || second.length !== total) {
			return false
		}
		return (
			parameters.every(Number.isFinite) &&
			first.every(Number.isFinite) &&
			second.every(Number.isFinite)
		)
	})
}

/**
 * Checks whether a value is a valid resumable training checkpoint record.
 *
 * @remarks
 * Refuses undeclared members, missing required members, malformed digests, negative or fractional
 * counters, out-of-range generator states, non-finite seeds or tensors, duplicate target names, or
 * an explicit `undefined` `fold`. Never throws.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid checkpoint; false otherwise
 *
 * @example
 * ```ts
 * isCheckpoint({
 * 	mode: 'adapter',
 * 	base: '0'.repeat(64),
 * 	dataset: '1'.repeat(64),
 * 	step: 1,
 * 	epoch: 0,
 * 	cursor: 2,
 * 	seed: 7,
 * 	rng: 7,
 * 	config: { rate: 0.01 },
 * 	targets: [target],
 * }) // true
 * ```
 */
export function isCheckpoint(value: unknown): value is Checkpoint {
	return holds(() => {
		if (!isRecord(value)) return false
		const required: readonly string[] = [
			'mode',
			'base',
			'dataset',
			'step',
			'epoch',
			'cursor',
			'seed',
			'rng',
			'config',
			'targets',
		]
		const keys = Object.keys(value)
		if (!required.every((key) => Object.hasOwn(value, key))) return false
		if (!keys.every((key) => key === 'fold' || required.includes(key))) {
			return false
		}
		const { mode, base, dataset, step, epoch, cursor, seed, rng, config, targets } = value
		if (!isCheckpointMode(mode)) return false
		if (!isString(base) || !SHA256_PATTERN.test(base)) return false
		if (!isString(dataset) || !SHA256_PATTERN.test(dataset)) return false
		if (!isSafeInteger(step) || step < 0) return false
		if (!isSafeInteger(epoch) || epoch < 0) return false
		if (!isSafeInteger(cursor) || cursor < 0) return false
		if (!isFiniteNumber(seed)) return false
		if (!isSafeInteger(rng) || rng < 0 || rng > 0xffff_ffff) return false
		if (Object.hasOwn(value, 'fold')) {
			const fold = value['fold']
			if (!isSafeInteger(fold) || fold < 0) return false
		}
		if (!isBoundedJSONRecord(config)) return false
		if (!isArray(targets) || targets.length === 0 || !targets.every(isCheckpointTarget))
			return false
		return new Set(targets.map((target) => target.name)).size === targets.length
	})
}
