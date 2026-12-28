import type {
	AdapterTarget,
	ArchitectureFamily,
	GGUFFormat,
	SectionTarget,
	ThreadProgram,
} from '@orkestrel/infer'
import type {
	FinetunerSchedule,
	FlipWager,
	MergeGGUFFormat,
	PEFTTargetSpec,
	PrecisionFormat,
	PreferenceChoice,
	PreferenceLoss,
	PreferenceState,
	RewriteRule,
	SectionTargetSpec,
} from './types.js'

/**
 * Holds the stratified fold count a trainer runs when its options name none.
 *
 * @remarks
 * One fold of the first repeat is the held calibration split, so with 5 folds a label of 17 rows
 * holds 3 or 4 rows out for calibration and fits on the rest. A label needs at least as many rows as
 * folds.
 *
 * @example
 * ```ts
 * TRAINER_FOLDS // 5
 * ```
 */
export const TRAINER_FOLDS = 5

/**
 * Holds the fewest stratified folds a trainer runs.
 *
 * @remarks
 * The held fold leaves the others for the cross-validation that chooses the L2 strength, which needs
 * at least two.
 *
 * @example
 * ```ts
 * TRAINER_FOLD_FLOOR // 3
 * ```
 */
export const TRAINER_FOLD_FLOOR = 3

/**
 * Holds the fold assignment count a trainer runs when its options name none.
 *
 * @example
 * ```ts
 * TRAINER_REPEATS // 1
 * ```
 */
export const TRAINER_REPEATS = 1

/**
 * Holds the seed of the first fold assignment when a trainer's options name none.
 *
 * @example
 * ```ts
 * TRAINER_SEED // 0
 * ```
 */
export const TRAINER_SEED = 0

/**
 * Holds the L2 grid a trainer chooses from when its options name none.
 *
 * @remarks
 * Round one's grid. The rare-class and layer probes fixed 0.1 from it; a caller who wants that
 * passes `[0.1]` and skips the choice.
 *
 * @example
 * ```ts
 * TRAINER_PENALTIES.includes(0.1) // true
 * ```
 */
export const TRAINER_PENALTIES: readonly number[] = Object.freeze([1e-4, 1e-3, 1e-2, 1e-1, 1])

/**
 * Holds the number of full-batch Adam steps one head fit runs.
 *
 * @example
 * ```ts
 * FIT_STEPS // 300
 * ```
 */
export const FIT_STEPS = 300

/**
 * Holds the Adam learning rate of a head fit.
 *
 * @example
 * ```ts
 * FIT_RATE // 0.01
 * ```
 */
export const FIT_RATE = 0.01

/**
 * Holds Adam's first moment decay and the gain of each incoming gradient.
 *
 * @remarks
 * The gain is written as its own literal, 0.1, as the probes wrote it, because `1 - 0.9` rounds to
 * another double.
 *
 * @example
 * ```ts
 * ADAM_FIRST.decay // 0.9
 * ```
 */
export const ADAM_FIRST = Object.freeze({ decay: 0.9, gain: 0.1 })

/**
 * Holds Adam's second moment decay and the gain of each incoming squared gradient.
 *
 * @example
 * ```ts
 * ADAM_SECOND.decay // 0.999
 * ```
 */
export const ADAM_SECOND = Object.freeze({ decay: 0.999, gain: 0.001 })

/**
 * Holds the term Adam adds to each step's denominator.
 *
 * @example
 * ```ts
 * ADAM_EPSILON // 1e-8
 * ```
 */
export const ADAM_EPSILON = 1e-8

/**
 * Maps each control slot of a thread fitter's shared protocol to its index in the control buffer.
 *
 * @remarks
 * `generation` counts the batches the calling thread has posted, `count` holds the posted batch's job
 * count, `next` hands out job indexes through `Atomics.add`, `idle` counts the workers that have
 * claimed past the last job, `halt` is 1 after an abort or a fault stops the workers, `fault` holds one
 * more than the index of the first job that threw, or 0, and `ready` counts the workers that started.
 *
 * @example
 * ```ts
 * FIT_SLOTS.next // 2
 * ```
 */
export const FIT_SLOTS = Object.freeze({
	generation: 0,
	count: 1,
	next: 2,
	idle: 3,
	halt: 4,
	fault: 5,
	ready: 6,
})

/**
 * Holds the longest time, in milliseconds, a thread fitter blocks in its host's `wait` before it
 * reads the signal.
 *
 * @remarks
 * The fitter blocks the calling thread in slices of this length and yields a turn between them, so a
 * timer or another task can abort the signal. A fit job runs for seconds on a full-size problem, so
 * the fitter bounds no job by time: it stops the workers when the signal aborts between two slices.
 *
 * @example
 * ```ts
 * FIT_SLICE // 25
 * ```
 */
export const FIT_SLICE = 25

/**
 * Holds the fewest jobs a thread fitter's shared regions hold at once.
 *
 * @remarks
 * A fitter's regions hold this many jobs or its host's size, whichever is more, and a longer job list
 * runs in batches of that many. A trainer's largest batch under the defaults is 25 jobs: 5 repeats of
 * 5 folds.
 *
 * @example
 * ```ts
 * FIT_BATCH // 64
 * ```
 */
export const FIT_BATCH = 64

/**
 * Holds the most UTF-16 code units of a worker fault's text a thread fitter reports, its ending 0
 * included.
 *
 * @example
 * ```ts
 * FIT_MESSAGE // 256
 * ```
 */
export const FIT_MESSAGE = 256

/**
 * Holds the program a thread fitter runs on every worker: the fit arithmetic and the job loop.
 *
 * @remarks
 * A worker starts from text, because the package ships one bundle per face. The program is written by
 * hand rather than built from the fit helpers' own text, because a function's text is the text the
 * running build holds: Vite's module runner, which runs the tests, rewrites an imported binding such
 * as `ADAM_FIRST` to a property of a generated import record, and a consumer's minifier renames every
 * binding. The arithmetic follows `computeStandard`, `buildFeatureMatrix`, `computeClassWeights`,
 * `computeProbabilities`, `computeErrors`, `computeGradient`, and `stepAdam` operation for operation,
 * and the tests hold every head it fits byte-equal to `SerialFitter`'s. The program reads the
 * generation, counts itself into the `ready` slot, reports ready, and waits for a batch. For each batch, it
 * claims job indexes through `Atomics.add` until they run out, fits each claimed job whole, writes the
 * job's means, scales, and model into the job's own result slot, then counts itself idle. It checks
 * the `halt` slot before each claim and each Adam step. A job that throws records its index and text
 * once and halts every worker.
 *
 * @example
 * ```ts
 * FIT_PROGRAM.source.startsWith('function serveThread(setup, post) {') // true
 * ```
 */
export const FIT_PROGRAM: ThreadProgram = Object.freeze({
	source: `function serveThread(setup, post) {
	const control = new Int32Array(setup.control)
	const features = new Float32Array(setup.features)
	const labels = new Int32Array(setup.labels)
	const members = new Uint8Array(setup.members)
	const penalties = new Float64Array(setup.penalties)
	const results = new Float64Array(setup.results)
	const message = new Uint16Array(setup.message)
	let seen = Atomics.load(control, ${FIT_SLOTS.generation})
	Atomics.add(control, ${FIT_SLOTS.ready}, 1)
	post({ ready: true })
	for (;;) {
		Atomics.wait(control, ${FIT_SLOTS.generation}, seen)
		seen = Atomics.load(control, ${FIT_SLOTS.generation})
		const count = Atomics.load(control, ${FIT_SLOTS.count})
		for (;;) {
			if (Atomics.load(control, ${FIT_SLOTS.halt}) !== 0) break
			const job = Atomics.add(control, ${FIT_SLOTS.next}, 1)
			if (job >= count) break
			try {
				fitJob(
					setup,
					control,
					features,
					labels,
					members.subarray(job * setup.rows, (job + 1) * setup.rows),
					penalties[job],
					results.subarray(job * setup.stride, (job + 1) * setup.stride),
				)
			} catch (error) {
				if (Atomics.compareExchange(control, ${FIT_SLOTS.fault}, 0, job + 1) === 0) {
					const text = error instanceof Error ? error.message : String(error)
					const length = Math.min(text.length, message.length - 1)
					for (let unit = 0; unit < length; unit += 1) message[unit] = text.charCodeAt(unit)
					message[length] = 0
				}
				Atomics.store(control, ${FIT_SLOTS.halt}, 1)
			}
		}
		Atomics.add(control, ${FIT_SLOTS.idle}, 1)
		Atomics.notify(control, ${FIT_SLOTS.idle})
	}
}

function fitJob(setup, control, features, labels, member, penalty, result) {
	const columns = setup.columns
	const classes = setup.classes
	const picked = []
	for (let row = 0; row < setup.rows; row += 1) if (member[row] === 1) picked.push(row)
	const count = picked.length
	const mean = new Float64Array(columns)
	for (let column = 0; column < columns; column += 1) {
		let sum = 0
		for (let place = 0; place < count; place += 1) sum += features[picked[place] * columns + column] / count
		mean[column] = sum
	}
	const variance = new Float64Array(columns)
	for (let column = 0; column < columns; column += 1) {
		let sum = 0
		for (let place = 0; place < count; place += 1) {
			const gap = features[picked[place] * columns + column] - mean[column]
			sum += (gap * gap) / count
		}
		variance[column] = sum
	}
	const scale = new Float64Array(columns)
	for (let column = 0; column < columns; column += 1) {
		const deviation = Math.sqrt(variance[column])
		scale[column] = deviation > 0 ? deviation : 1
	}
	const values = new Float64Array(count * columns)
	for (let place = 0; place < count; place += 1) {
		for (let column = 0; column < columns; column += 1) {
			values[place * columns + column] = (features[picked[place] * columns + column] - mean[column]) / scale[column]
		}
	}
	const transpose = new Float64Array(count * columns)
	for (let column = 0; column < columns; column += 1) {
		for (let place = 0; place < count; place += 1) transpose[column * count + place] = values[place * columns + column]
	}
	const matrix = { rows: count, columns, values, transpose }
	const targets = picked.map((row) => labels[row])
	const counts = new Array(classes).fill(0)
	for (const label of targets) counts[label] += 1
	const weights = Float64Array.from(targets, (label) => count / (classes * counts[label]))
	const outputs = classes === 2 ? 1 : classes
	const size = outputs * (columns + 1)
	let state = { model: new Float64Array(size), first: new Float64Array(size), second: new Float64Array(size) }
	for (let step = 1; step <= ${FIT_STEPS}; step += 1) {
		if (Atomics.load(control, ${FIT_SLOTS.halt}) !== 0) return
		const probabilities = computeProbabilities(state.model, matrix, outputs)
		const errors = computeErrors(probabilities, targets, weights, outputs)
		const gradient = computeGradient(errors, matrix, outputs, state.model, penalty)
		state = stepAdam(state, gradient, step, ${FIT_RATE})
	}
	result.set(mean, 0)
	result.set(scale, columns)
	result.set(state.model, 2 * columns)
}

function computeLogistic(value) {
	if (value >= 0) return 1 / (1 + Math.exp(-value))
	const exponent = Math.exp(value)
	return exponent / (1 + exponent)
}

function computeProbabilities(model, matrix, outputs) {
	const { rows, columns, values } = matrix
	const stride = columns + 1
	const blocked = rows - (rows % 4)
	const logits = new Float64Array(rows * outputs)
	for (let row = 0; row < blocked; row += 4) {
		for (let output = 0; output < outputs; output += 1) {
			const weight = output * stride
			const bias = model[weight + columns]
			const one = row * columns
			const two = one + columns
			const three = two + columns
			const four = three + columns
			let first = bias
			let second = bias
			let third = bias
			let fourth = bias
			for (let column = 0; column < columns; column += 1) {
				const coefficient = model[weight + column]
				first += coefficient * values[one + column]
				second += coefficient * values[two + column]
				third += coefficient * values[three + column]
				fourth += coefficient * values[four + column]
			}
			logits[row * outputs + output] = first
			logits[(row + 1) * outputs + output] = second
			logits[(row + 2) * outputs + output] = third
			logits[(row + 3) * outputs + output] = fourth
		}
	}
	for (let row = blocked; row < rows; row += 1) {
		for (let output = 0; output < outputs; output += 1) {
			let sum = model[output * stride + columns]
			for (let column = 0; column < columns; column += 1) {
				sum += model[output * stride + column] * values[row * columns + column]
			}
			logits[row * outputs + output] = sum
		}
	}
	const probabilities = new Float64Array(rows * outputs)
	if (outputs === 1) {
		for (let row = 0; row < rows; row += 1) probabilities[row] = computeLogistic(logits[row])
		return probabilities
	}
	for (let row = 0; row < rows; row += 1) {
		let peak = Number.NEGATIVE_INFINITY
		for (let output = 0; output < outputs; output += 1) {
			peak = Math.max(peak, logits[row * outputs + output])
		}
		let mass = 0
		for (let output = 0; output < outputs; output += 1) {
			mass += Math.exp(logits[row * outputs + output] - peak)
		}
		for (let output = 0; output < outputs; output += 1) {
			probabilities[row * outputs + output] = Math.exp(logits[row * outputs + output] - peak) / mass
		}
	}
	return probabilities
}

function computeErrors(probabilities, labels, weights, outputs) {
	const rows = labels.length
	const errors = new Float64Array(outputs * rows)
	for (let output = 0; output < outputs; output += 1) {
		for (let row = 0; row < rows; row += 1) {
			const target = labels[row] === output ? 1 : 0
			errors[output * rows + row] = ((probabilities[row * outputs + output] - target) * weights[row]) / rows
		}
	}
	return errors
}

function computeGradient(errors, matrix, outputs, model, penalty) {
	const { rows, columns, transpose } = matrix
	const stride = columns + 1
	const blocked = columns - (columns % 4)
	const gradient = new Float64Array(outputs * stride)
	for (let column = 0; column < blocked; column += 4) {
		const one = column * rows
		const two = one + rows
		const three = two + rows
		const four = three + rows
		for (let output = 0; output < outputs; output += 1) {
			const error = output * rows
			const weight = output * stride
			let first = 0
			let second = 0
			let third = 0
			let fourth = 0
			for (let row = 0; row < rows; row += 1) {
				const term = errors[error + row]
				first += term * transpose[one + row]
				second += term * transpose[two + row]
				third += term * transpose[three + row]
				fourth += term * transpose[four + row]
			}
			gradient[weight + column] = first + penalty * model[weight + column]
			gradient[weight + column + 1] = second + penalty * model[weight + column + 1]
			gradient[weight + column + 2] = third + penalty * model[weight + column + 2]
			gradient[weight + column + 3] = fourth + penalty * model[weight + column + 3]
		}
	}
	for (let column = blocked; column < columns; column += 1) {
		const base = column * rows
		for (let output = 0; output < outputs; output += 1) {
			const error = output * rows
			let sum = 0
			for (let row = 0; row < rows; row += 1) {
				sum += errors[error + row] * transpose[base + row]
			}
			gradient[output * stride + column] = sum + penalty * model[output * stride + column]
		}
	}
	for (let output = 0; output < outputs; output += 1) {
		const error = output * rows
		let bias = 0
		for (let row = 0; row < rows; row += 1) bias += errors[error + row]
		gradient[output * stride + columns] = bias
	}
	return gradient
}

function stepAdam(state, gradient, step, rate) {
	const powers = { first: 1, second: 1, base1: ${ADAM_FIRST.decay}, base2: ${ADAM_SECOND.decay} }
	if (Number.isSafeInteger(step) && step >= 0) {
		for (let remaining = step; remaining > 0; remaining = Math.floor(remaining / 2)) {
			if (remaining % 2 === 1) {
				powers.first *= powers.base1
				powers.second *= powers.base2
			}
			powers.base1 *= powers.base1
			powers.base2 *= powers.base2
		}
	} else {
		powers.first = Math.pow(${ADAM_FIRST.decay}, step)
		powers.second = Math.pow(${ADAM_SECOND.decay}, step)
	}
	const firstScale = 1 - powers.first
	const secondScale = 1 - powers.second
	const first = new Float64Array(gradient.length)
	const second = new Float64Array(gradient.length)
	const model = new Float64Array(state.model.length)
	for (let index = 0; index < first.length; index += 1) {
		const value = gradient[index]
		first[index] = ${ADAM_FIRST.decay} * state.first[index] + ${ADAM_FIRST.gain} * value
		second[index] = ${ADAM_SECOND.decay} * state.second[index] + ${ADAM_SECOND.gain} * value * value
	}
	for (let index = 0; index < model.length; index += 1) {
		model[index] =
			state.model[index] -
			(rate * (first[index] / firstScale)) / (Math.sqrt(second[index] / secondScale) + ${ADAM_EPSILON})
	}
	return { model, first, second }
}
`,
})

/**
 * Holds the number of Adam steps a calibration fit runs.
 *
 * @example
 * ```ts
 * CALIBRATION_STEPS // 2000
 * ```
 */
export const CALIBRATION_STEPS = 2000

/**
 * Holds the Adam learning rate of a calibration fit.
 *
 * @example
 * ```ts
 * CALIBRATION_RATE // 0.01
 * ```
 */
export const CALIBRATION_RATE = 0.01

/**
 * Holds the weight of the unit Gaussian prior on the log temperature and on each calibration bias.
 *
 * @remarks
 * The prior counts as one held row, so it moves a calibration fitted on hundreds of rows by little
 * and holds it finite when the held rows separate.
 *
 * @example
 * ```ts
 * CALIBRATION_PRIOR // 1
 * ```
 */
export const CALIBRATION_PRIOR = 1

/**
 * Lists the members of a training row, in the order a refusal names them.
 *
 * @example
 * ```ts
 * ROW_KEYS // ['state', 'label']
 * ```
 */
export const ROW_KEYS: readonly string[] = Object.freeze(['state', 'label'])

/**
 * Holds the extension of a head file's name.
 *
 * @example
 * ```ts
 * HEAD_FILE_EXTENSION // '.gguf'
 * ```
 */
export const HEAD_FILE_EXTENSION = '.gguf'

/**
 * Holds the `general.type` value written into every GGUF v3 training checkpoint.
 *
 * @example
 * ```ts
 * CHECKPOINT_TYPE // 'checkpoint'
 * ```
 */
export const CHECKPOINT_TYPE = 'checkpoint'

/**
 * Holds the schema version written to `orkestrel.checkpoint.version`.
 *
 * @example
 * ```ts
 * CHECKPOINT_VERSION // 1
 * ```
 */
export const CHECKPOINT_VERSION = 1

/**
 * Lists the admitted training checkpoint modes.
 *
 * @example
 * ```ts
 * CHECKPOINT_MODES // ['adapter', 'section']
 * ```
 */
export const CHECKPOINT_MODES: readonly ['adapter', 'section'] = Object.freeze([
	'adapter',
	'section',
])

/**
 * Maps each GGUF metadata key of a training checkpoint to its canonical key name.
 *
 * @example
 * ```ts
 * CHECKPOINT_KEYS.version // 'orkestrel.checkpoint.version'
 * ```
 */
export const CHECKPOINT_KEYS = Object.freeze({
	type: 'general.type',
	version: 'orkestrel.checkpoint.version',
	mode: 'orkestrel.checkpoint.mode',
	base: 'orkestrel.checkpoint.base',
	dataset: 'orkestrel.checkpoint.dataset',
	step: 'orkestrel.checkpoint.step',
	epoch: 'orkestrel.checkpoint.epoch',
	cursor: 'orkestrel.checkpoint.cursor',
	seed: 'orkestrel.checkpoint.seed',
	rng: 'orkestrel.checkpoint.rng',
	fold: 'orkestrel.checkpoint.fold',
	config: 'orkestrel.checkpoint.config',
	targets: 'orkestrel.checkpoint.targets',
} as const)

/**
 * Maps each tensor role in a target triple to its GGUF tensor name prefix.
 *
 * @example
 * ```ts
 * CHECKPOINT_TENSOR_PREFIXES.first // 'adam.m.'
 * ```
 */
export const CHECKPOINT_TENSOR_PREFIXES = Object.freeze({
	parameters: 'param.',
	first: 'adam.m.',
	second: 'adam.v.',
} as const)

/**
 * Holds the frozen pattern that every valid checkpoint store identifier matches.
 *
 * @remarks
 * Admits 1 to 128 ASCII letters, digits, underscores, hyphens, and interior single periods, while
 * refusing empty strings, `.`, `..`, path separators, NUL bytes, trailing or repeated periods, and
 * case-insensitive Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1`–`COM9`,
 * `LPT1`–`LPT9`, bare or before `.`).
 *
 * @example
 * ```ts
 * CHECKPOINT_ID_PATTERN.test('run-1.step_10') // true
 * CHECKPOINT_ID_PATTERN.test('../parent') // false
 * CHECKPOINT_ID_PATTERN.test('nul.step1') // false
 * ```
 */
export const CHECKPOINT_ID_PATTERN: RegExp = Object.freeze(
	/^(?!(?:[Cc][Oo][Nn]|[Pp][Rr][Nn]|[Aa][Uu][Xx]|[Nn][Uu][Ll]|[Cc][Oo][Mm][1-9]|[Ll][Pp][Tt][1-9])(?:\.|$))[A-Za-z0-9](?:[A-Za-z0-9_-]|\.(?=[A-Za-z0-9_-])){0,127}$/u,
)

/**
 * Holds the extension appended to stored checkpoint GGUF files.
 *
 * @example
 * ```ts
 * CHECKPOINT_FILE_EXTENSION // '.gguf'
 * ```
 */
export const CHECKPOINT_FILE_EXTENSION = '.gguf'

/**
 * Holds the canonical Hugging Face PEFT layer prefix for Llama-family adapters and the alias prefix
 * admitted on Qwen3.5 PEFT import.
 *
 * @example
 * ```ts
 * PEFT_LAYERS_PREFIX // 'base_model.model.model.layers.'
 * ```
 */
export const PEFT_LAYERS_PREFIX = 'base_model.model.model.layers.'

/**
 * Holds the canonical Hugging Face PEFT layer prefix for Qwen3.5 adapters.
 *
 * @example
 * ```ts
 * PEFT_QWEN35_PREFIX // 'base_model.model.model.language_model.layers.'
 * ```
 */
export const PEFT_QWEN35_PREFIX = 'base_model.model.model.language_model.layers.'

/**
 * Holds the base Hugging Face safetensors layer prefix for Llama checkpoints and Qwen3.5 aliases.
 *
 * @example
 * ```ts
 * PEFT_BASE_LAYERS_PREFIX // 'model.layers.'
 * ```
 */
export const PEFT_BASE_LAYERS_PREFIX = 'model.layers.'

/**
 * Holds the canonical base Hugging Face safetensors layer prefix for Qwen3.5 checkpoints.
 *
 * @example
 * ```ts
 * PEFT_BASE_QWEN35_PREFIX // 'model.language_model.layers.'
 * ```
 */
export const PEFT_BASE_QWEN35_PREFIX = 'model.language_model.layers.'

/**
 * Maps each GGUF LoRA target stem to its Hugging Face PEFT module path, leaf stem, and admitted
 * decoder families.
 *
 * @example
 * ```ts
 * PEFT_TARGET_SPECS.attn_qkv.module // 'linear_attn.in_proj_qkv'
 * ```
 */
export const PEFT_TARGET_SPECS: Readonly<Partial<Record<AdapterTarget, PEFTTargetSpec>>> =
	Object.freeze({
		attn_q: Object.freeze({
			module: 'self_attn.q_proj',
			leaf: 'q_proj',
			families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
		}),
		attn_k: Object.freeze({
			module: 'self_attn.k_proj',
			leaf: 'k_proj',
			families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
		}),
		attn_v: Object.freeze({
			module: 'self_attn.v_proj',
			leaf: 'v_proj',
			families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
		}),
		attn_output: Object.freeze({
			module: 'self_attn.o_proj',
			leaf: 'o_proj',
			families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
		}),
		attn_qkv: Object.freeze({
			module: 'linear_attn.in_proj_qkv',
			leaf: 'in_proj_qkv',
			families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
		}),
		attn_gate: Object.freeze({
			module: 'linear_attn.in_proj_z',
			leaf: 'in_proj_z',
			families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
		}),
		ssm_beta: Object.freeze({
			module: 'linear_attn.in_proj_b',
			leaf: 'in_proj_b',
			families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
		}),
		ssm_alpha: Object.freeze({
			module: 'linear_attn.in_proj_a',
			leaf: 'in_proj_a',
			families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
		}),
		ssm_out: Object.freeze({
			module: 'linear_attn.out_proj',
			leaf: 'out_proj',
			families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
		}),
		ffn_gate: Object.freeze({
			module: 'mlp.gate_proj',
			leaf: 'gate_proj',
			families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
		}),
		ffn_up: Object.freeze({
			module: 'mlp.up_proj',
			leaf: 'up_proj',
			families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
		}),
		ffn_down: Object.freeze({
			module: 'mlp.down_proj',
			leaf: 'down_proj',
			families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
		}),
	})

/**
 * Matches one Hugging Face PEFT LoRA safetensors tensor name under either the canonical Llama
 * prefix or the canonical Qwen3.5 `language_model` prefix.
 *
 * @example
 * ```ts
 * PEFT_TENSOR_PATTERN.test('base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight') // true
 * ```
 */
export const PEFT_TENSOR_PATTERN: RegExp = Object.freeze(
	/^base_model\.model\.model\.(language_model\.)?layers\.(0|[1-9][0-9]*)\.([a-z0-9_]+\.[a-z0-9_]+)\.lora_(A|B)\.weight$/u,
)

/**
 * Lists the output tensor formats admitted for targeted merged tensors in `mergeGGUF`.
 *
 * @example
 * ```ts
 * MERGE_GGUF_FORMATS // ['F32', 'BF16', 'Q8_0', 'Q4_K']
 * ```
 */
export const MERGE_GGUF_FORMATS: readonly MergeGGUFFormat[] = Object.freeze([
	'F32',
	'BF16',
	'Q8_0',
	'Q4_K',
])

/**
 * Lists the base GGUF tensor formats that `mergeGGUF` widens when a LoRA pair targets the tensor.
 *
 * @example
 * ```ts
 * MERGE_SOURCE_FORMATS.includes('Q8_0') // true
 * ```
 */
export const MERGE_SOURCE_FORMATS: readonly GGUFFormat[] = Object.freeze([
	'F32',
	'F16',
	'BF16',
	'Q5_0',
	'Q8_0',
	'Q4_K',
	'Q6_K',
])

/**
 * Holds the default maximum slice size in bytes when streaming untargeted tensors during merge.
 *
 * @example
 * ```ts
 * MERGE_CHUNK_BYTES // 1048576
 * ```
 */
export const MERGE_CHUNK_BYTES = 1_048_576

/**
 * Holds the default row strip height processed per slice when merging targeted weight tensors.
 *
 * @example
 * ```ts
 * MERGE_ROW_STRIP // 256
 * ```
 */
export const MERGE_ROW_STRIP = 256

/**
 * Lists the default candidate LoRA scales swept by `calibrateAdapter`.
 *
 * @example
 * ```ts
 * ADAPTER_CALIBRATION_SCALES // [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5]
 * ```
 */
export const ADAPTER_CALIBRATION_SCALES: readonly number[] = Object.freeze([
	0, 0.25, 0.5, 0.75, 1, 1.25, 1.5,
])

/**
 * Lists the precision and quantization formats admitted by full-vs-compressed shift comparisons.
 *
 * @example
 * ```ts
 * PRECISION_FORMATS // ['BF16', 'Q8_0', 'Q4_K_M']
 * ```
 */
export const PRECISION_FORMATS: readonly PrecisionFormat[] = Object.freeze([
	'BF16',
	'Q8_0',
	'Q4_K_M',
])

/**
 * Holds the default peak learning rate for `Finetuner`.
 *
 * @example
 * ```ts
 * FINETUNER_RATE // 0.0001
 * ```
 */
export const FINETUNER_RATE = 1e-4

/**
 * Holds the default decoupled AdamW weight decay for `Finetuner`.
 *
 * @example
 * ```ts
 * FINETUNER_DECAY // 0.01
 * ```
 */
export const FINETUNER_DECAY = 0.01

/**
 * Holds the default AdamW first-moment decay (`beta1`) for `Finetuner`.
 *
 * @example
 * ```ts
 * FINETUNER_FIRST // 0.9
 * ```
 */
export const FINETUNER_FIRST = 0.9

/**
 * Holds the default AdamW second-moment decay (`beta2`) for `Finetuner`.
 *
 * @example
 * ```ts
 * FINETUNER_SECOND // 0.999
 * ```
 */
export const FINETUNER_SECOND = 0.999

/**
 * Holds the default AdamW denominator stability floor for `Finetuner`.
 *
 * @example
 * ```ts
 * FINETUNER_EPSILON // 1e-8
 * ```
 */
export const FINETUNER_EPSILON = 1e-8

/**
 * Holds the default global L2 gradient norm clip ceiling for `Finetuner`.
 *
 * @example
 * ```ts
 * FINETUNER_CLIP // 1
 * ```
 */
export const FINETUNER_CLIP = 1

/**
 * Holds the default linear warmup step count for `Finetuner`.
 *
 * @example
 * ```ts
 * FINETUNER_WARMUP // 0
 * ```
 */
export const FINETUNER_WARMUP = 0

/**
 * Lists the learning-rate decay schedules admitted by `Finetuner`.
 *
 * @example
 * ```ts
 * FINETUNER_SCHEDULES // ['cosine', 'constant']
 * ```
 */
export const FINETUNER_SCHEDULES: readonly FinetunerSchedule[] = Object.freeze([
	'cosine',
	'constant',
])

/**
 * Holds the default epoch count for `Finetuner`.
 *
 * @example
 * ```ts
 * FINETUNER_EPOCHS // 1
 * ```
 */
export const FINETUNER_EPOCHS = 1

/**
 * Holds the default mini-batch example accumulation count for `Finetuner`.
 *
 * @example
 * ```ts
 * FINETUNER_BATCH // 1
 * ```
 */
export const FINETUNER_BATCH = 1

/**
 * Holds the default token length limit for `Finetuner` examples.
 *
 * @example
 * ```ts
 * FINETUNER_LIMIT // 2048
 * ```
 */
export const FINETUNER_LIMIT = 2048

/**
 * Holds the default deterministic PRNG seed for `Finetuner`.
 *
 * @example
 * ```ts
 * FINETUNER_SEED // 0
 * ```
 */
export const FINETUNER_SEED = 0

/**
 * Lists every boundary timing metric name emitted by `Finetuner`, in milliseconds.
 *
 * @example
 * ```ts
 * TRAIN_METRICS.includes('export') // true
 * ```
 */
export const TRAIN_METRICS = Object.freeze([
	'step',
	'accumulate',
	'update',
	'rotation',
	'checkpoint',
	'export',
] as const)

/**
 * Holds the default tolerated per-row negative flip rate the `advanceFlipWager` e-process bets
 * against.
 *
 * @example
 * ```ts
 * FLIP_WAGER_RATE // 0.01875
 * ```
 */
export const FLIP_WAGER_RATE = 0.01875

/**
 * Holds the default anytime Type-I bound at which the `advanceFlipWager` e-process rejects.
 *
 * @example
 * ```ts
 * FLIP_WAGER_ALPHA // 0.05
 * ```
 */
export const FLIP_WAGER_ALPHA = 0.05

/**
 * Holds the default held-fold rows `calibrateAdapter` evaluates between wager checks.
 *
 * @example
 * ```ts
 * FLIP_WAGER_BATCH // 8
 * ```
 */
export const FLIP_WAGER_BATCH = 8

/**
 * Holds the initial state of the `advanceFlipWager` e-process: no rows, no flips, zero log-wealth,
 * not rejected.
 *
 * @example
 * ```ts
 * advanceFlipWager(FLIP_WAGER_START, false).rows // 1
 * ```
 */
export const FLIP_WAGER_START: FlipWager = Object.freeze({
	rows: 0,
	negative: 0,
	evidence: 0,
	rejected: false,
})

/**
 * Holds the `general.type` value written into every GGUF v3 section patch file.
 *
 * @example
 * ```ts
 * SECTION_PATCH_TYPE // 'patch'
 * ```
 */
export const SECTION_PATCH_TYPE = 'patch'

/**
 * Holds the schema version written to `orkestrel.patch.version` in every section patch GGUF file.
 *
 * @example
 * ```ts
 * SECTION_PATCH_VERSION // 1
 * ```
 */
export const SECTION_PATCH_VERSION = 1

/**
 * Maps each full-rank `SectionTarget` stem to its Hugging Face safetensors tensor suffix, root
 * placement flag, and admitted decoder families.
 *
 * @example
 * ```ts
 * SECTION_SAFETENSORS_SPECS.ffn_down.suffix // 'mlp.down_proj.weight'
 * ```
 */
export const SECTION_SAFETENSORS_SPECS: Readonly<
	Partial<Record<SectionTarget, SectionTargetSpec>>
> = Object.freeze({
	attn_norm: Object.freeze({
		suffix: 'input_layernorm.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
	}),
	attn_q: Object.freeze({
		suffix: 'self_attn.q_proj.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
	}),
	attn_k: Object.freeze({
		suffix: 'self_attn.k_proj.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
	}),
	attn_v: Object.freeze({
		suffix: 'self_attn.v_proj.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
	}),
	attn_q_norm: Object.freeze({
		suffix: 'self_attn.q_norm.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
	}),
	attn_k_norm: Object.freeze({
		suffix: 'self_attn.k_norm.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
	}),
	attn_output: Object.freeze({
		suffix: 'self_attn.o_proj.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
	}),
	attn_qkv: Object.freeze({
		suffix: 'linear_attn.in_proj_qkv.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
	}),
	attn_gate: Object.freeze({
		suffix: 'linear_attn.in_proj_z.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
	}),
	ssm_beta: Object.freeze({
		suffix: 'linear_attn.in_proj_b.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
	}),
	ssm_alpha: Object.freeze({
		suffix: 'linear_attn.in_proj_a.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
	}),
	ssm_conv1d: Object.freeze({
		suffix: 'linear_attn.conv1d.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
	}),
	ssm_dt: Object.freeze({
		suffix: 'linear_attn.dt_bias',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
	}),
	ssm_a: Object.freeze({
		suffix: 'linear_attn.A_log',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
	}),
	ssm_norm: Object.freeze({
		suffix: 'linear_attn.norm.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
	}),
	ssm_out: Object.freeze({
		suffix: 'linear_attn.out_proj.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
	}),
	ffn_norm: Object.freeze({
		suffix: 'post_attention_layernorm.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['llama']),
	}),
	post_attention_norm: Object.freeze({
		suffix: 'post_attention_layernorm.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['qwen35']),
	}),
	ffn_gate: Object.freeze({
		suffix: 'mlp.gate_proj.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
	}),
	ffn_up: Object.freeze({
		suffix: 'mlp.up_proj.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
	}),
	ffn_down: Object.freeze({
		suffix: 'mlp.down_proj.weight',
		top: false,
		families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
	}),
	token_embd: Object.freeze({
		suffix: 'embed_tokens.weight',
		top: true,
		families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
	}),
	output_norm: Object.freeze({
		suffix: 'norm.weight',
		top: true,
		families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
	}),
	output: Object.freeze({
		suffix: 'lm_head.weight',
		top: true,
		families: Object.freeze<readonly ArchitectureFamily[]>(['llama', 'qwen35']),
	}),
})

/**
 * Holds the default contiguous normalized word-shingle width for `computeMinHashSignature`.
 *
 * @example
 * ```ts
 * MINHASH_SHINGLE // 5
 * ```
 */
export const MINHASH_SHINGLE = 5

/**
 * Holds the default hash permutation count for `computeMinHashSignature`.
 *
 * @example
 * ```ts
 * MINHASH_PERMUTATIONS // 64
 * ```
 */
export const MINHASH_PERMUTATIONS = 64

/**
 * Holds the default locality-sensitive hashing band count for `deduplicateFinetuneRows`.
 *
 * @example
 * ```ts
 * MINHASH_BANDS // 16
 * ```
 */
export const MINHASH_BANDS = 16

/**
 * Holds the default minimum Jaccard similarity treated as a near-duplicate by
 * `deduplicateFinetuneRows`.
 *
 * @example
 * ```ts
 * MINHASH_THRESHOLD // 0.8
 * ```
 */
export const MINHASH_THRESHOLD = 0.8

/**
 * Holds the default deterministic unsigned 32-bit seed for `computeMinHashSignature`.
 *
 * @example
 * ```ts
 * MINHASH_SEED // 0
 * ```
 */
export const MINHASH_SEED = 0

/**
 * Holds the default contiguous normalized word window length checked by `scanSealedOverlap`.
 *
 * @example
 * ```ts
 * OVERLAP_WINDOW // 13
 * ```
 */
export const OVERLAP_WINDOW = 13

/**
 * Holds the default bootstrap resample count for `computePairedBootstrap`.
 *
 * @example
 * ```ts
 * BOOTSTRAP_RESAMPLES // 1000
 * ```
 */
export const BOOTSTRAP_RESAMPLES = 1000

/**
 * Holds the default two-sided confidence level for `computePairedBootstrap`.
 *
 * @example
 * ```ts
 * BOOTSTRAP_CONFIDENCE // 0.95
 * ```
 */
export const BOOTSTRAP_CONFIDENCE = 0.95

/**
 * Holds the default cluster sign-flip permutation count for `computePairedBootstrap`.
 *
 * @example
 * ```ts
 * BOOTSTRAP_PERMUTATIONS // 1000
 * ```
 */
export const BOOTSTRAP_PERMUTATIONS = 1000

/**
 * Holds the default deterministic unsigned 32-bit seed for `computePairedBootstrap`.
 *
 * @example
 * ```ts
 * BOOTSTRAP_SEED // 0
 * ```
 */
export const BOOTSTRAP_SEED = 0

/**
 * Holds the default deterministic unsigned 32-bit seed for `executeCheckedCorrection`.
 *
 * @example
 * ```ts
 * CORRECTION_SEED // 0
 * ```
 */
export const CORRECTION_SEED = 0

/**
 * Lists the deterministic rewrite rule names in canonical evaluation order.
 *
 * @example
 * ```ts
 * REWRITE_RULES[0] // 'verify'
 * ```
 */
export const REWRITE_RULES: readonly RewriteRule[] = Object.freeze([
	'verify',
	'ground',
	'opener',
	'hedge',
	'question',
	'length',
	'repeat',
	'copy',
])

/**
 * Lists default hedge words and phrases refused by the rewrite `hedge` rule.
 *
 * @example
 * ```ts
 * REWRITE_HEDGES.includes('perhaps') // true
 * ```
 */
export const REWRITE_HEDGES: readonly string[] = Object.freeze([
	'maybe',
	'perhaps',
	'probably',
	'possibly',
	'apparently',
	'seems to',
	'might be',
	'could be',
	'likely',
	'appears to',
])

/**
 * Holds the default maximum candidate-to-reference word ratio for `scanRewriteRules`.
 *
 * @example
 * ```ts
 * REWRITE_RATIO // 1.5
 * ```
 */
export const REWRITE_RATIO = 1.5

/**
 * Holds the default copied contiguous word-run threshold for `scanRewriteRules`.
 *
 * @example
 * ```ts
 * REWRITE_WINDOW // 8
 * ```
 */
export const REWRITE_WINDOW = 8

/**
 * Lists valid slot choice literals for blind preference pairs.
 *
 * @example
 * ```ts
 * PREFERENCE_CHOICES // ['first', 'second']
 * ```
 */
export const PREFERENCE_CHOICES: readonly PreferenceChoice[] = Object.freeze(['first', 'second'])

/**
 * Lists supported reference-free preference optimization loss objectives.
 *
 * @example
 * ```ts
 * PREFERENCE_LOSSES // ['orpo', 'simpo']
 * ```
 */
export const PREFERENCE_LOSSES: readonly PreferenceLoss[] = Object.freeze(['orpo', 'simpo'])

/**
 * Lists canonical lifecycle states modeled in `tests/fixtures/matrices/preference.md`.
 *
 * @example
 * ```ts
 * PREFERENCE_STATES[0] // 'paired'
 * ```
 */
export const PREFERENCE_STATES: readonly PreferenceState[] = Object.freeze([
	'paired',
	'chosen',
	'judged',
	'fitted',
	'scaled',
	'sealed',
	'stacked',
	'merged',
	'kept',
	'rejected',
])

/**
 * Holds the default ORPO odds-ratio weighting coefficient (`lambda`).
 *
 * @example
 * ```ts
 * PREFERENCE_WEIGHT // 0.1
 * ```
 */
export const PREFERENCE_WEIGHT = 0.1

/**
 * Holds the default SimPO reward scaling factor (`beta`).
 *
 * @example
 * ```ts
 * PREFERENCE_BETA // 2
 * ```
 */
export const PREFERENCE_BETA = 2

/**
 * Holds the default SimPO target reward margin (`gamma`).
 *
 * @example
 * ```ts
 * PREFERENCE_MARGIN // 0.5
 * ```
 */
export const PREFERENCE_MARGIN = 0.5

/**
 * Holds the lower mean NLL clamp keeping ORPO `1 - P` numerically bounded away from zero.
 *
 * @example
 * ```ts
 * PREFERENCE_FLOOR // 1e-6
 * ```
 */
export const PREFERENCE_FLOOR = 1e-6

/**
 * Holds default gradient-descent steps run by `computeShortcutAudit`.
 *
 * @example
 * ```ts
 * SHORTCUT_STEPS // 300
 * ```
 */
export const SHORTCUT_STEPS = 300

/**
 * Holds default gradient-descent learning rate used by `computeShortcutAudit`.
 *
 * @example
 * ```ts
 * SHORTCUT_RATE // 0.25
 * ```
 */
export const SHORTCUT_RATE = 0.25

/**
 * Holds default L2 penalty weight used by `computeShortcutAudit`.
 *
 * @example
 * ```ts
 * SHORTCUT_PENALTY // 0.01
 * ```
 */
export const SHORTCUT_PENALTY = 0.01

/**
 * Holds default maximum allowed accuracy on evaluation splits in `computeShortcutAudit`.
 *
 * @example
 * ```ts
 * SHORTCUT_CEILING // 0.65
 * ```
 */
export const SHORTCUT_CEILING = 0.65

/**
 * Holds default top positive/negative lexical feature count kept by `computeShortcutAudit`.
 *
 * @example
 * ```ts
 * SHORTCUT_TOP // 8
 * ```
 */
export const SHORTCUT_TOP = 8

/**
 * Holds placeholder token substituted for numeric literals by `extractShortcutFeatures`.
 *
 * @example
 * ```ts
 * SHORTCUT_NUMBER_TOKEN // '<NUM>'
 * ```
 */
export const SHORTCUT_NUMBER_TOKEN = '<NUM>'

/**
 * Holds default numeric comparison tolerance used by `matchesNumberMultiset` and `scanGroundedRecord`.
 *
 * @example
 * ```ts
 * GROUNDED_TOLERANCE // 1e-6
 * ```
 */
export const GROUNDED_TOLERANCE = 1e-6

/**
 * Holds default boolean abstain field key inspected by `scanGroundedRecord`.
 *
 * @example
 * ```ts
 * GROUNDED_RECORD_FLAG // 'abstain'
 * ```
 */
export const GROUNDED_RECORD_FLAG = 'abstain'

/**
 * Lists closed fault reasons emitted by `scanGroundedRecord`.
 *
 * @example
 * ```ts
 * GROUNDED_RECORD_REASONS // ['ungrounded', 'nonnull', 'nonfinite']
 * ```
 */
export const GROUNDED_RECORD_REASONS = Object.freeze([
	'ungrounded',
	'nonnull',
	'nonfinite',
] as const)

/**
 * Lists default token n-gram shingle windows scanned by `admitCorpus`.
 *
 * @example
 * ```ts
 * CORPUS_WINDOWS // [8, 13]
 * ```
 */
export const CORPUS_WINDOWS: readonly number[] = Object.freeze([8, 13])

/**
 * Holds the default standard deviation of seeded weight noise in `buildInitialGGUF`, `growDimension`, and `growLayers`.
 *
 * @example
 * ```ts
 * INITIAL_DEVIATION // 0.02
 * ```
 */
export const INITIAL_DEVIATION = 0.02

/** Holds the Little-Endian `"OSV1"` wire magic written by `buildStaticVectorizer`. */
export const STATIC_VECTORIZER_BUILD_MAGIC = 0x3156534f

/** Holds the `"OSV1"` wire version written by `buildStaticVectorizer`. */
export const STATIC_VECTORIZER_BUILD_VERSION = 1

/** Holds the fixed byte length of the `"OSV1"` wire header. */
export const STATIC_VECTORIZER_BUILD_HEADER_BYTES = 24

/** Holds the default output embedding width produced by `buildStaticVectorizer`. */
export const DEFAULT_STATIC_VECTORIZER_DIMENSION = 256

/** Holds the default maximum lowercase alpha vocabulary size packed by `buildStaticVectorizer`. */
export const DEFAULT_STATIC_VECTORIZER_VOCABULARY = 32000

/** Holds the default Smooth Inverse Frequency smoothing constant `a`. */
export const DEFAULT_STATIC_VECTORIZER_SIF_ALPHA = 1e-3

/** Holds the default count of top principal components removed during anisotropy reduction. */
export const DEFAULT_STATIC_VECTORIZER_DROP_COMPONENTS = 2

/** Holds the default singular-value whitening exponent `sigma ** -whitenPower`. */
export const DEFAULT_STATIC_VECTORIZER_WHITEN_POWER = 0.5
