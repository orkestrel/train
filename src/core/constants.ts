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
 * Holds Adam's first moment decay and the gain of each new gradient.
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
 * Holds Adam's second moment decay and the gain of each new squared gradient.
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
