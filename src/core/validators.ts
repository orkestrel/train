import type {
	BootstrapOptions,
	ByteSinkInterface,
	Checkpoint,
	CheckpointMode,
	CheckpointTarget,
	CorrectionCandidate,
	CorrectionPrompt,
	CorpusSplit,
	FinetuneRow,
	FinetunerSchedule,
	FlipWager,
	FlipWagerOptions,
	GroundedRecordInput,
	GroundedRecordReason,
	MergeGGUFFormat,
	MinHashOptions,
	PEFTBundle,
	PEFTConfig,
	PrecisionFormat,
	PreferenceChoice,
	PreferenceComparison,
	PreferenceLoss,
	PreferenceRow,
	PreferenceState,
	ProvenanceEntry,
	RewriteRule,
	RewriteVerification,
	RowProvenance,
	ShortcutOptions,
	ShortcutRow,
	ThinkCompletionInput,
	TrainerRow,
} from './types.js'
import {
	holds,
	isArray,
	isBoolean,
	isBoundedJSONRecord,
	isFiniteNumber,
	isFloat32Array,
	isFunction,
	isObject,
	isRecord,
	isSafeInteger,
	isString,
	isUint8Array,
} from '@orkestrel/contract'
import { isSeed, SHA256_PATTERN } from '@orkestrel/infer'
import {
	CHECKPOINT_ID_PATTERN,
	GROUNDED_RECORD_REASONS,
	PREFERENCE_CHOICES,
	PREFERENCE_LOSSES,
	PREFERENCE_STATES,
	REWRITE_RULES,
	ROW_KEYS,
} from './constants.js'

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
 * isCheckpointId('../parent') // false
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
 * Each array must hold `(experts ?? 1) * rows * columns` values. An own `experts` member must be a
 * positive safe integer, so an explicit `undefined`, a zero, a negative, a fraction, a `NaN`, or a
 * non-number is refused. Never throws, whatever the value's accessors do.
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
 * isCheckpointTarget({
 * 	name: 'blk.0.ffn_gate_exps.lora_a',
 * 	rows: 1,
 * 	columns: 2,
 * 	experts: 2,
 * 	parameters: Float32Array.of(0.1, 0.2, 0.3, 0.4),
 * 	first: new Float32Array(4),
 * 	second: new Float32Array(4),
 * }) // true
 * ```
 */
export function isCheckpointTarget(value: unknown): value is CheckpointTarget {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = ['name', 'rows', 'columns', 'parameters', 'first', 'second']
		const keys = Object.keys(value)
		if (!allowed.every((key) => Object.hasOwn(value, key))) return false
		if (!keys.every((key) => key === 'experts' || allowed.includes(key))) return false
		const { name, rows, columns, parameters, first, second } = value
		if (!isString(name) || name.length === 0 || name.includes('\0')) return false
		if (!isSafeInteger(rows) || rows < 1 || !isSafeInteger(columns) || columns < 1) return false
		const experts: unknown = Object.hasOwn(value, 'experts') ? value['experts'] : 1
		if (!isSafeInteger(experts) || experts < 1) return false
		const total = experts * rows * columns
		if (!isSafeInteger(total)) return false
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

/**
 * Checks whether a value is an admitted `adapter_config.json` wire record for standard LoRA
 * adapters (`peft_type: 'LORA'`, `bias: 'none'`, neither `use_rslora` nor `use_dora` enabled).
 *
 * @remarks
 * Never throws, whatever the value's accessors or prototype do.
 *
 * @param value - The value to inspect
 * @returns True if the value is a supported PEFT LoRA configuration; false otherwise
 *
 * @example
 * ```ts
 * isPEFTConfig({ peft_type: 'LORA', r: 4, lora_alpha: 8, target_modules: ['q_proj'], bias: 'none' }) // true
 * isPEFTConfig({ peft_type: 'LORA', r: 4, lora_alpha: 8, target_modules: ['q_proj'], bias: 'all' }) // false
 * ```
 */
export function isPEFTConfig(value: unknown): value is PEFTConfig {
	return holds(() => {
		if (!isRecord(value)) return false
		if (value['peft_type'] !== 'LORA') return false
		const rank = value['r']
		if (!isSafeInteger(rank) || rank < 1) return false
		const alpha = value['lora_alpha']
		if (!isFiniteNumber(alpha) || alpha <= 0) return false
		const modules = value['target_modules']
		if (
			!isArray(modules) ||
			modules.length === 0 ||
			!modules.every((entry) => isString(entry) && entry.length > 0)
		) {
			return false
		}
		if (value['bias'] !== 'none') return false
		if (Object.hasOwn(value, 'use_rslora') && value['use_rslora'] !== false) return false
		if (Object.hasOwn(value, 'use_dora') && value['use_dora'] !== false) return false
		if (Object.hasOwn(value, 'task_type') && !isString(value['task_type'])) return false
		if (
			Object.hasOwn(value, 'base_model_name_or_path') &&
			!isString(value['base_model_name_or_path'])
		) {
			return false
		}
		return true
	})
}

/**
 * Checks whether a value is a `PEFTBundle` carrying a valid `config` and `Uint8Array` `weights`.
 *
 * @remarks
 * Never throws, whatever the value's accessors or prototype do.
 *
 * @param value - The value to inspect
 * @returns True if the value is a PEFT bundle; false otherwise
 *
 * @example
 * ```ts
 * isPEFTBundle({ config, weights: new Uint8Array(8) }) // true
 * ```
 */
export function isPEFTBundle(value: unknown): value is PEFTBundle {
	return holds(() => {
		if (!isRecord(value)) return false
		return isPEFTConfig(value['config']) && isUint8Array(value['weights'])
	})
}

/**
 * Checks whether a value is an admitted output tensor format for `mergeGGUF` (`'F32'`, `'BF16'`,
 * `'Q8_0'`, or `'Q4_K'`).
 *
 * @param value - The value to inspect
 * @returns True if the value is an admitted merge GGUF format; false otherwise
 *
 * @example
 * ```ts
 * isMergeGGUFFormat('Q8_0') // true
 * isMergeGGUFFormat('F16') // false
 * ```
 */
export function isMergeGGUFFormat(value: unknown): value is MergeGGUFFormat {
	return value === 'F32' || value === 'BF16' || value === 'Q8_0' || value === 'Q4_K'
}

/**
 * Checks whether a value is an admitted precision format for full-vs-compressed decision shift
 * comparisons (`'BF16'`, `'Q8_0'`, or `'Q4_K_M'`).
 *
 * @param value - The value to inspect
 * @returns True if the value is an admitted precision format; false otherwise
 *
 * @example
 * ```ts
 * isPrecisionFormat('Q4_K_M') // true
 * isPrecisionFormat('F32') // false
 * ```
 */
export function isPrecisionFormat(value: unknown): value is PrecisionFormat {
	return value === 'BF16' || value === 'Q8_0' || value === 'Q4_K_M'
}

/**
 * Checks whether a value implements `ByteSinkInterface` (`write`, `close`, and optional `abort`).
 *
 * @remarks
 * Accepts both plain objects and class instances. Never throws.
 *
 * @param value - The value to inspect
 * @returns True if the value implements `ByteSinkInterface`; false otherwise
 *
 * @example
 * ```ts
 * isByteSink({ write() {}, close() {} }) // true
 * ```
 */
export function isByteSink(value: unknown): value is ByteSinkInterface {
	return holds(() => {
		if (!isObject(value)) return false
		if (!isFunction(Reflect.get(value, 'write')) || !isFunction(Reflect.get(value, 'close'))) {
			return false
		}
		const abort: unknown = Reflect.get(value, 'abort')
		return abort === undefined || isFunction(abort)
	})
}

/**
 * Checks whether a value is an admitted `Finetuner` learning-rate decay schedule (`'cosine'` or
 * `'constant'`).
 *
 * @param value - The value to inspect
 * @returns True if the value is an admitted schedule; false otherwise
 *
 * @example
 * ```ts
 * isFinetunerSchedule('cosine') // true
 * isFinetunerSchedule('linear') // false
 * ```
 */
export function isFinetunerSchedule(value: unknown): value is FinetunerSchedule {
	return value === 'cosine' || value === 'constant'
}

/**
 * Checks whether a value is a structurally valid `FinetuneRow` carrying either a string `prompt`
 * or a non-empty `messages` array, a string `completion`, optional non-empty `group` and `label`,
 * and a record `provenance`.
 *
 * @remarks
 * Never throws, whatever the value's accessors do. Provenance field content and hosted-model
 * markers are verified separately by `checkRowProvenance`.
 *
 * @param value - The value to inspect
 * @returns True if the value is structurally a `FinetuneRow`; false otherwise
 *
 * @example
 * ```ts
 * isFinetuneRow({ prompt: 'user: hi\nassistant: ', completion: 'hello', provenance }) // true
 * ```
 */
export function isFinetuneRow(value: unknown): value is FinetuneRow {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = [
			'prompt',
			'messages',
			'completion',
			'rejected',
			'group',
			'label',
			'provenance',
		]
		const keys = Object.keys(value)
		if (!keys.every((key) => allowed.includes(key))) return false
		if (!isString(value['completion'])) return false
		if (Object.hasOwn(value, 'rejected') && value['rejected'] !== undefined) {
			if (!isString(value['rejected'])) return false
		}
		const hasPrompt = Object.hasOwn(value, 'prompt') && value['prompt'] !== undefined
		const hasMessages = Object.hasOwn(value, 'messages') && value['messages'] !== undefined
		if (hasPrompt === hasMessages) return false
		if (hasPrompt && !isString(value['prompt'])) return false
		if (
			hasMessages &&
			(!isArray(value['messages']) ||
				value['messages'].length === 0 ||
				!value['messages'].every(isRecord))
		) {
			return false
		}
		if (Object.hasOwn(value, 'group') && value['group'] !== undefined) {
			if (!isString(value['group']) || value['group'].length === 0) return false
		}
		if (Object.hasOwn(value, 'label') && value['label'] !== undefined) {
			if (!isString(value['label']) || value['label'].length === 0) return false
		}
		return isRecord(value['provenance'])
	})
}

/**
 * Checks whether a value is a valid `FlipWagerOptions` record: an optional `rate` and `alpha` each
 * finite inside `(0, 1)` and an optional safe-integer `batch` of at least `1`.
 *
 * @remarks
 * The options are owned data, so a record carrying any other member is refused. Never throws,
 * whatever the value's accessors do.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid wager options record; false otherwise
 *
 * @example
 * ```ts
 * isFlipWagerOptions({ rate: 0.01875, batch: 8 }) // true
 * isFlipWagerOptions({ alpha: 1 }) // false
 * ```
 */
export function isFlipWagerOptions(value: unknown): value is FlipWagerOptions {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = ['rate', 'alpha', 'batch']
		if (!Object.keys(value).every((key) => allowed.includes(key))) return false
		const { rate, alpha, batch } = value
		if (rate !== undefined && (!isFiniteNumber(rate) || rate <= 0 || rate >= 1)) return false
		if (alpha !== undefined && (!isFiniteNumber(alpha) || alpha <= 0 || alpha >= 1)) return false
		return batch === undefined || (isSafeInteger(batch) && batch >= 1)
	})
}

/**
 * Checks whether a value is a valid `FlipWager` state: safe-integer `rows` of at least `0`,
 * safe-integer `negative` from `0` to `rows`, a finite `evidence`, and a boolean `rejected`.
 *
 * @remarks
 * The wager is owned data, so a record missing a member or carrying any other member is refused.
 * Never throws, whatever the value's accessors do.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid wager state; false otherwise
 *
 * @example
 * ```ts
 * isFlipWager({ rows: 4, negative: 1, evidence: 0.3, rejected: false }) // true
 * isFlipWager({ rows: 1, negative: 2, evidence: 0, rejected: false }) // false
 * ```
 */
export function isFlipWager(value: unknown): value is FlipWager {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = ['rows', 'negative', 'evidence', 'rejected']
		const keys = Object.keys(value)
		if (!allowed.every((key) => Object.hasOwn(value, key))) return false
		if (!keys.every((key) => allowed.includes(key))) return false
		const { rows, negative, evidence, rejected } = value
		if (!isSafeInteger(rows) || rows < 0) return false
		if (!isSafeInteger(negative) || negative < 0 || negative > rows) return false
		return isFiniteNumber(evidence) && isBoolean(rejected)
	})
}

/**
 * Checks whether a value is a structurally valid `RowProvenance` record carrying non-empty
 * `source`, `licence`, `generator`, `date`, and `digest` strings and no undeclared members.
 *
 * @remarks
 * Never throws, whatever the value's accessors do. Hosted-model markers and visual confusables are
 * checked separately by `checkRowProvenance`.
 *
 * @param value - The value to inspect
 * @returns True if the value is structurally a `RowProvenance`; false otherwise
 *
 * @example
 * ```ts
 * isRowProvenance({
 * 	source: 'local-finqa',
 * 	licence: 'CC-BY-4.0',
 * 	generator: 'orkestrel-local',
 * 	date: '2026-12-03',
 * 	digest: '0'.repeat(64),
 * }) // true
 * ```
 */
export function isRowProvenance(value: unknown): value is RowProvenance {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = ['source', 'licence', 'generator', 'date', 'digest']
		const keys = Object.keys(value)
		if (!allowed.every((key) => Object.hasOwn(value, key))) return false
		if (!keys.every((key) => allowed.includes(key))) return false
		return allowed.every((key) => {
			const entry = value[key]
			return isString(entry) && entry.trim().length > 0
		})
	})
}

/**
 * Checks whether a value is a valid `ProvenanceEntry` pairing a non-negative integer `index` with
 * a structurally valid `RowProvenance` record.
 *
 * @remarks
 * Never throws, whatever the value's accessors do.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid provenance ledger entry; false otherwise
 *
 * @example
 * ```ts
 * isProvenanceEntry({
 * 	index: 0,
 * 	provenance: {
 * 		source: 'local-finqa',
 * 		licence: 'CC-BY-4.0',
 * 		generator: 'orkestrel-local',
 * 		date: '2026-12-03',
 * 		digest: '0'.repeat(64),
 * 	},
 * }) // true
 * ```
 */
export function isProvenanceEntry(value: unknown): value is ProvenanceEntry {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = ['index', 'provenance']
		const keys = Object.keys(value)
		if (!allowed.every((key) => Object.hasOwn(value, key))) return false
		if (!keys.every((key) => allowed.includes(key))) return false
		const { index, provenance } = value
		return isSafeInteger(index) && index >= 0 && isRowProvenance(provenance)
	})
}

/**
 * Checks whether a value is a valid `MinHashOptions` record: optional positive safe-integer
 * `shingle` and `permutations`, and an optional unsigned 32-bit integer `seed`.
 *
 * @remarks
 * The options are owned data, so a record carrying any undeclared member is refused. Never throws.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid MinHash options record; false otherwise
 *
 * @example
 * ```ts
 * isMinHashOptions({ shingle: 5, permutations: 64, seed: 0 }) // true
 * isMinHashOptions({ shingle: 0 }) // false
 * ```
 */
export function isMinHashOptions(value: unknown): value is MinHashOptions {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = ['shingle', 'permutations', 'seed']
		if (!Object.keys(value).every((key) => allowed.includes(key))) return false
		const { shingle, permutations, seed } = value
		if (shingle !== undefined && (!isSafeInteger(shingle) || shingle < 1)) return false
		if (permutations !== undefined && (!isSafeInteger(permutations) || permutations < 1)) {
			return false
		}
		return seed === undefined || isSeed(seed)
	})
}

/**
 * Checks whether a value is a valid `BootstrapOptions` record: optional `groups`, positive
 * safe-integer `resamples` and `permutations`, `confidence` strictly inside `(0, 1)`, and unsigned
 * 32-bit integer `seed`.
 *
 * @remarks
 * The options are owned data, so a record carrying any undeclared member is refused. Never throws.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid bootstrap options record; false otherwise
 *
 * @example
 * ```ts
 * isBootstrapOptions({ resamples: 500, confidence: 0.95, seed: 7 }) // true
 * isBootstrapOptions({ confidence: 1 }) // false
 * ```
 */
export function isBootstrapOptions(value: unknown): value is BootstrapOptions {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = ['groups', 'resamples', 'confidence', 'seed', 'permutations']
		if (!Object.keys(value).every((key) => allowed.includes(key))) return false
		const { groups, resamples, confidence, seed, permutations } = value
		if (groups !== undefined) {
			if (
				!isArray(groups) ||
				!groups.every((entry) => entry === undefined || (isString(entry) && entry.length > 0))
			) {
				return false
			}
		}
		if (resamples !== undefined && (!isSafeInteger(resamples) || resamples < 1)) return false
		if (
			confidence !== undefined &&
			(!isFiniteNumber(confidence) || confidence <= 0 || confidence >= 1)
		) {
			return false
		}
		if (seed !== undefined && !isSeed(seed)) return false
		return permutations === undefined || (isSafeInteger(permutations) && permutations >= 1)
	})
}

/**
 * Checks whether a value is a structurally valid `CorrectionPrompt` carrying either a string
 * `prompt` or a non-empty `messages` array, plus optional non-empty `group` and `label` strings.
 *
 * @remarks
 * Never throws, whatever the value's accessors do.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid correction prompt; false otherwise
 *
 * @example
 * ```ts
 * isCorrectionPrompt({ prompt: 'user: Add 2 and 3.\nassistant: ', group: 'case-1' }) // true
 * isCorrectionPrompt({ prompt: 'a', messages: [{ role: 'user', content: 'a' }] }) // false
 * ```
 */
export function isCorrectionPrompt(value: unknown): value is CorrectionPrompt {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = ['prompt', 'messages', 'group', 'label']
		if (!Object.keys(value).every((key) => allowed.includes(key))) return false
		const prompt: unknown = Object.hasOwn(value, 'prompt') ? value['prompt'] : undefined
		const messages: unknown = Object.hasOwn(value, 'messages') ? value['messages'] : undefined
		const group: unknown = Object.hasOwn(value, 'group') ? value['group'] : undefined
		const label: unknown = Object.hasOwn(value, 'label') ? value['label'] : undefined
		const hasPrompt = prompt !== undefined
		const hasMessages = messages !== undefined
		if (hasPrompt === hasMessages) return false
		if (hasPrompt && !isString(prompt)) return false
		if (hasMessages && (!isArray(messages) || messages.length === 0 || !messages.every(isRecord))) {
			return false
		}
		if (group !== undefined && (!isString(group) || group.length === 0)) return false
		if (label !== undefined && (!isString(label) || label.length === 0)) return false
		return true
	})
}

/**
 * Checks whether a value is a structurally valid `CorrectionCandidate` carrying a non-negative
 * safe-integer `index`, a string `completion`, and an optional valid `provenance` record.
 *
 * @remarks
 * Never throws, whatever the value's accessors do.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid correction candidate; false otherwise
 *
 * @example
 * ```ts
 * isCorrectionCandidate({ index: 0, completion: '5' }) // true
 * isCorrectionCandidate({ index: -1, completion: '5' }) // false
 * ```
 */
export function isCorrectionCandidate(value: unknown): value is CorrectionCandidate {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = ['index', 'completion', 'provenance']
		const keys = Object.keys(value)
		if (!Object.hasOwn(value, 'index') || !Object.hasOwn(value, 'completion')) return false
		if (!keys.every((key) => allowed.includes(key))) return false
		const { index, completion, provenance } = value
		if (!isSafeInteger(index) || index < 0 || !isString(completion)) return false
		return provenance === undefined || isRowProvenance(provenance)
	})
}

/**
 * Checks whether a value names a canonical deterministic rewrite rule.
 *
 * @param value - The value to inspect
 * @returns True if `value` belongs to `REWRITE_RULES`; false otherwise
 *
 * @example
 * ```ts
 * isRewriteRule('hedge') // true
 * isRewriteRule('unknown') // false
 * ```
 */
export function isRewriteRule(value: unknown): value is RewriteRule {
	return holds(() => REWRITE_RULES.some((rule) => rule === value))
}

/**
 * Checks whether a value is a well-formed `RewriteVerification` read-back outcome.
 *
 * @param value - The value to inspect
 * @returns True if `value` carries boolean `passed` and non-negative integer `unexpected`; false otherwise
 *
 * @example
 * ```ts
 * isRewriteVerification({ passed: true, unexpected: 0 }) // true
 * isRewriteVerification({ passed: true, unexpected: -1 }) // false
 * ```
 */
export function isRewriteVerification(value: unknown): value is RewriteVerification {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = ['passed', 'unexpected']
		if (!Object.keys(value).every((key) => allowed.includes(key))) return false
		return (
			isBoolean(value['passed']) && isSafeInteger(value['unexpected']) && value['unexpected'] >= 0
		)
	})
}

/**
 * Checks whether a value names one of the two preference candidate slots (`'first'` or `'second'`).
 *
 * @param value - The value to inspect
 * @returns True if `value` is `'first'` or `'second'`; false otherwise
 *
 * @example
 * ```ts
 * isPreferenceChoice('first') // true
 * isPreferenceChoice('third') // false
 * ```
 */
export function isPreferenceChoice(value: unknown): value is PreferenceChoice {
	return holds(() => PREFERENCE_CHOICES.some((choice) => choice === value))
}

/**
 * Checks whether a value is a well-formed `PreferenceRow` carrying non-empty context/candidates/group,
 * valid `choice`, and valid `provenance`.
 *
 * @param value - The value to inspect
 * @returns True if `value` is a valid preference comparison row; false otherwise
 *
 * @example
 * ```ts
 * isPreferenceRow({ context: 'A', first: 'B', second: 'C', choice: 'first', group: 'g1', provenance })
 * ```
 */
export function isPreferenceRow(value: unknown): value is PreferenceRow {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = [
			'context',
			'first',
			'second',
			'choice',
			'group',
			'provenance',
		]
		if (!Object.keys(value).every((key) => allowed.includes(key))) return false
		return (
			isString(value['context']) &&
			value['context'].trim().length > 0 &&
			isString(value['first']) &&
			value['first'].trim().length > 0 &&
			isString(value['second']) &&
			value['second'].trim().length > 0 &&
			value['first'] !== value['second'] &&
			isPreferenceChoice(value['choice']) &&
			isString(value['group']) &&
			value['group'].trim().length > 0 &&
			isRowProvenance(value['provenance'])
		)
	})
}

/**
 * Checks whether a value is a valid `PreferenceComparison` carrying bounded forward/reverse
 * probabilities, reference choice, and non-negative integer word lengths.
 *
 * @param value - The value to inspect
 * @returns True if `value` matches `PreferenceComparison`; false otherwise
 *
 * @example
 * ```ts
 * isPreferenceComparison({ forward: 0.7, reverse: 0.4, choice: 'first', lengths: [12, 19] }) // true
 * ```
 */
export function isPreferenceComparison(value: unknown): value is PreferenceComparison {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = ['forward', 'reverse', 'choice', 'lengths']
		if (!Object.keys(value).every((key) => allowed.includes(key))) return false
		const { forward, reverse, choice, lengths } = value
		if (
			!isFiniteNumber(forward) ||
			forward < 0 ||
			forward > 1 ||
			!isFiniteNumber(reverse) ||
			reverse < 0 ||
			reverse > 1 ||
			!isPreferenceChoice(choice) ||
			!isArray(lengths) ||
			lengths.length !== 2
		) {
			return false
		}
		const [firstLen, secondLen] = lengths
		return isSafeInteger(firstLen) && firstLen >= 0 && isSafeInteger(secondLen) && secondLen >= 0
	})
}

/**
 * Checks whether a value names a supported reference-free preference optimization loss (`'orpo'` or `'simpo'`).
 *
 * @param value - The value to inspect
 * @returns True if `value` is `'orpo'` or `'simpo'`; false otherwise
 *
 * @example
 * ```ts
 * isPreferenceLoss('orpo') // true
 * isPreferenceLoss('dpo') // false
 * ```
 */
export function isPreferenceLoss(value: unknown): value is PreferenceLoss {
	return holds(() => PREFERENCE_LOSSES.some((loss) => loss === value))
}

/**
 * Checks whether a value names a valid preference adapter lifecycle state.
 *
 * @param value - The value to inspect
 * @returns True if `value` belongs to `PREFERENCE_STATES`; false otherwise
 *
 * @example
 * ```ts
 * isPreferenceState('stacked') // true
 * isPreferenceState('unknown') // false
 * ```
 */
export function isPreferenceState(value: unknown): value is PreferenceState {
	return holds(() => PREFERENCE_STATES.some((state) => state === value))
}

/**
 * Checks whether a value is a valid lexical shortcut example row for `computeShortcutAudit`.
 *
 * @param value - The value to inspect
 * @returns True if `value` matches `ShortcutRow`; false otherwise
 *
 * @example
 * ```ts
 * isShortcutRow({ text: 'Morning log holds 11.2 m.', positive: false, group: 'matched' }) // true
 * ```
 */
export function isShortcutRow(value: unknown): value is ShortcutRow {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = ['text', 'positive', 'group']
		if (!Object.keys(value).every((key) => allowed.includes(key))) return false
		if (
			!Object.hasOwn(value, 'text') ||
			!isString(value['text']) ||
			!Object.hasOwn(value, 'positive') ||
			!isBoolean(value['positive'])
		) {
			return false
		}
		if (Object.hasOwn(value, 'group')) {
			return isString(value['group']) && value['group'].trim().length > 0
		}
		return true
	})
}

/**
 * Checks whether a value is a valid `ShortcutOptions` configuration record.
 *
 * @param value - The value to inspect
 * @returns True if `value` matches `ShortcutOptions`; false otherwise
 *
 * @example
 * ```ts
 * isShortcutOptions({ steps: 300, ceiling: 0.65 }) // true
 * ```
 */
export function isShortcutOptions(value: unknown): value is ShortcutOptions {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = ['steps', 'rate', 'penalty', 'ceiling', 'top']
		if (!Object.keys(value).every((key) => allowed.includes(key))) return false
		if (Object.hasOwn(value, 'steps') && (!isSafeInteger(value['steps']) || value['steps'] < 1)) {
			return false
		}
		if (Object.hasOwn(value, 'rate') && (!isFiniteNumber(value['rate']) || value['rate'] <= 0)) {
			return false
		}
		if (
			Object.hasOwn(value, 'penalty') &&
			(!isFiniteNumber(value['penalty']) || value['penalty'] < 0)
		) {
			return false
		}
		if (
			Object.hasOwn(value, 'ceiling') &&
			(!isFiniteNumber(value['ceiling']) || value['ceiling'] < 0 || value['ceiling'] > 1)
		) {
			return false
		}
		if (Object.hasOwn(value, 'top') && (!isSafeInteger(value['top']) || value['top'] < 0)) {
			return false
		}
		return true
	})
}

/**
 * Checks whether a value is a valid bounded think-trace completion input (`ThinkCompletionInput`).
 *
 * @param value - The value to inspect
 * @returns True if `value` matches `ThinkCompletionInput`; false otherwise
 *
 * @example
 * ```ts
 * isThinkCompletionInput({ trace: ['conflict: none'], answer: '{"abstain":false}' }) // true
 * ```
 */
export function isThinkCompletionInput(value: unknown): value is ThinkCompletionInput {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = ['trace', 'answer', 'open', 'separator']
		if (!Object.keys(value).every((key) => allowed.includes(key))) return false
		if (!Object.hasOwn(value, 'trace') || !Object.hasOwn(value, 'answer')) return false
		const { trace, answer } = value
		const validTrace =
			(isString(trace) && trace.trim().length > 0) ||
			(isArray(trace) &&
				trace.length > 0 &&
				trace.every((line) => isString(line) && line.trim().length > 0))
		if (!validTrace || !isString(answer) || answer.trim().length === 0) return false
		if (Object.hasOwn(value, 'open') && !isBoolean(value['open'])) return false
		if (
			Object.hasOwn(value, 'separator') &&
			(!isString(value['separator']) || value['separator'].length === 0)
		) {
			return false
		}
		return true
	})
}

/**
 * Checks whether a value names a valid deterministic grounding fault reason.
 *
 * @param value - The value to inspect
 * @returns True if `value` belongs to `GROUNDED_RECORD_REASONS`; false otherwise
 *
 * @example
 * ```ts
 * isGroundedRecordReason('ungrounded') // true
 * isGroundedRecordReason('other') // false
 * ```
 */
export function isGroundedRecordReason(value: unknown): value is GroundedRecordReason {
	return holds(() => GROUNDED_RECORD_REASONS.some((reason) => reason === value))
}

/**
 * Checks whether a value is a valid `GroundedRecordInput` record for `scanGroundedRecord`.
 *
 * @param value - The value to inspect
 * @returns True if `value` matches `GroundedRecordInput`; false otherwise
 *
 * @example
 * ```ts
 * isGroundedRecordInput({ candidate: { abstain: false, draft: 11.2 }, source: [11.2], fields: ['draft'] }) // true
 * ```
 */
export function isGroundedRecordInput(value: unknown): value is GroundedRecordInput {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = [
			'candidate',
			'source',
			'fields',
			'flag',
			'tolerance',
			'counted',
		]
		if (!Object.keys(value).every((key) => allowed.includes(key))) return false
		if (
			!Object.hasOwn(value, 'candidate') ||
			!Object.hasOwn(value, 'source') ||
			!Object.hasOwn(value, 'fields')
		) {
			return false
		}
		const { candidate, source, fields } = value
		if (!isRecord(candidate)) return false
		if (!isArray(source) || !source.every(isFiniteNumber)) return false
		if (!isArray(fields) || !fields.every((field) => isString(field) && field.trim().length > 0)) {
			return false
		}
		if (
			Object.hasOwn(value, 'flag') &&
			(!isString(value['flag']) || value['flag'].trim().length === 0)
		) {
			return false
		}
		if (
			Object.hasOwn(value, 'tolerance') &&
			(!isFiniteNumber(value['tolerance']) || value['tolerance'] < 0)
		) {
			return false
		}
		if (Object.hasOwn(value, 'counted') && !isBoolean(value['counted'])) {
			return false
		}
		return true
	})
}

/**
 * Checks whether a value is a valid held-out `CorpusSplit` descriptor.
 *
 * @param value - The value to inspect
 * @returns True if `value` matches `CorpusSplit`; false otherwise
 *
 * @example
 * ```ts
 * isCorpusSplit({ name: 'seen', texts: ['Vessel passage.'] }) // true
 * ```
 */
export function isCorpusSplit(value: unknown): value is CorpusSplit {
	return holds(() => {
		if (!isRecord(value)) return false
		const allowed: readonly string[] = ['name', 'texts', 'examples']
		if (!Object.keys(value).every((key) => allowed.includes(key))) return false
		if (
			!Object.hasOwn(value, 'name') ||
			!isString(value['name']) ||
			value['name'].trim().length === 0
		) {
			return false
		}
		if (
			!Object.hasOwn(value, 'texts') ||
			!isArray(value['texts']) ||
			!value['texts'].every(isString)
		) {
			return false
		}
		if (
			Object.hasOwn(value, 'examples') &&
			(!isArray(value['examples']) || !value['examples'].every(isShortcutRow))
		) {
			return false
		}
		return true
	})
}
