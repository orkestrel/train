import type { JudgeQuestion, Judgment } from '@orkestrel/agent'
import type {
	BackboneInterface,
	HeadRecord,
	HeadWeights,
	ThreadHostInterface,
	ThreadSetup,
} from '@orkestrel/learn'

/**
 * Carries one labelled training row: the state text a backbone reads and the label it carries.
 *
 * @remarks
 * `state` is the text the judge would read for the same state, such as `user: Refund my order`.
 * `label` names the row's category. Without a trainer `target`, it is one of the question's candidate
 * keys; with one, it is any category, and the rows carrying `target` read the noul's `true`.
 *
 * @example
 * ```ts
 * const row: TrainerRow = { state: 'user: That is not what I said', label: 'correction' }
 * ```
 */
export interface TrainerRow {
	/** Holds the state text the backbone embeds. */
	readonly state: string
	/** Holds the row's category. */
	readonly label: string
}

/**
 * Configures which recorded judgments become training rows: the question they answer and the
 * records to keep.
 *
 * @remarks
 * `question` keeps the records whose question equals it as a JSON value, whatever their key order,
 * as `@orkestrel/agent` compares a recorded question. `filter` keeps a matching record when it
 * returns `true`, such as the records a reviewer wrote under their own `model`; without it, every
 * matching record is kept.
 *
 * @example
 * ```ts
 * const options: JudgmentRowOptions = {
 * 	question: { form: 'noul', instructions: 'Does the customer ask for money back?' },
 * 	filter: (judgment) => judgment.model === 'reviewer',
 * }
 * ```
 */
export interface JudgmentRowOptions {
	/** Holds the question whose records become rows. */
	readonly question: JudgeQuestion
	/** Keeps a matching record when it returns `true`. */
	readonly filter?: (judgment: Judgment) => boolean
}

/**
 * Carries the training rows read from recorded judgments, and the kept records no row carries.
 *
 * @remarks
 * `rows` holds one row per kept record with an answer whose greatest probability one candidate
 * holds, in record order. `refusals` counts the kept records with no answer, and `ties` the kept
 * records whose greatest probability more than one candidate shares.
 *
 * @example
 * ```ts
 * const result: JudgmentRowResult = { rows: [{ state: 'user: refund me', label: 'true' }], refusals: 1, ties: 0 }
 * ```
 */
export interface JudgmentRowResult {
	/** Holds the rows, in record order. */
	readonly rows: readonly TrainerRow[]
	/** Holds the number of kept records with no answer. */
	readonly refusals: number
	/** Holds the number of kept records whose answer names no single candidate. */
	readonly ties: number
}

/**
 * Configures a trainer: the backbone it reads features through, the depth, the question the head
 * answers, and the cross-validation it runs.
 *
 * @remarks
 * `depth` is the number of decoder blocks the feature runs through. `question` fixes the head's
 * labels, its candidate keys in their order, and its signature. `target` names the row label a noul's
 * `true` reads, so rows of many categories fit a binary head for one of them; every other row reads
 * `false`, and the folds still stratify over the rows' own categories. `folds` is the stratified fold
 * count, at least 3; one fold of the first repeat is the held calibration split. Default: 5.
 * `repeats` is the number of fold assignments the cross-validated readings average. Default: 1.
 * `seed` seeds repeat `r`'s assignment with `seed + r`. Default: 0. `penalties` is the L2 grid; with
 * more than one, the trainer chooses by cross-validation inside the rows the head fits on. Default:
 * `TRAINER_PENALTIES`. `threads` creates the thread host the fits run across; the trainer calls it
 * once per `execute`, runs every fold fit and every penalty's inner fit on the host's workers through
 * a `ThreadFitter`, and destroys the host before `execute` settles. A head is byte-identical at any
 * worker count. Without it, the fits run in turn on the calling thread through a `SerialFitter`.
 *
 * @example
 * ```ts
 * const options: TrainerOptions = {
 * 	backbone,
 * 	depth: 18,
 * 	question: { form: 'noul', instructions: 'Does this message correct something said earlier?' },
 * 	target: 'correction',
 * }
 * ```
 */
export interface TrainerOptions {
	/** Holds the backbone that embeds each row's state. */
	readonly backbone: BackboneInterface
	/** Holds the number of decoder blocks the feature runs through. */
	readonly depth: number
	/** Holds the question the head answers. */
	readonly question: JudgeQuestion
	/** Holds the row label a noul's `true` reads. */
	readonly target?: string
	/** Holds the number of stratified folds. */
	readonly folds?: number
	/** Holds the number of fold assignments. */
	readonly repeats?: number
	/** Holds the seed of the first fold assignment. */
	readonly seed?: number
	/** Holds the L2 strengths to choose from. */
	readonly penalties?: readonly number[]
	/** Creates the thread host one `execute` fits across, which the trainer then owns. */
	readonly threads?: () => ThreadHostInterface
}

/**
 * Carries a trainer's options with every default applied and every value checked.
 *
 * @remarks
 * `labels` is the question's candidate keys, in the order the head emits them.
 *
 * @example
 * ```ts
 * resolveTrainerSettings(options).folds // 5
 * ```
 */
export interface TrainerSettings {
	/** Holds the number of decoder blocks the feature runs through. */
	readonly depth: number
	/** Holds the head's labels, in output order. */
	readonly labels: readonly string[]
	/** Holds the row label a noul's `true` reads, or undefined when rows carry the head's labels. */
	readonly target: string | undefined
	/** Holds the number of stratified folds. */
	readonly folds: number
	/** Holds the number of fold assignments. */
	readonly repeats: number
	/** Holds the seed of the first fold assignment. */
	readonly seed: number
	/** Holds the L2 strengths to choose from. */
	readonly penalties: readonly number[]
}

/**
 * Fits and calibrates a frozen-feature decision head over a learn backbone's features.
 *
 * @example
 * ```ts
 * const result = await trainer.execute(rows, signal)
 * await createHead(new MemorySource(result.bytes), { backbone })
 * ```
 */
export interface TrainerInterface {
	/**
	 * Embeds the rows, cross-validates, fits, and calibrates a head, and returns its file.
	 *
	 * @param rows - The labelled rows
	 * @param signal - Cancels the run; it then rejects with the `ABORT` code
	 * @returns The head file and the readings of its fit
	 */
	execute(rows: readonly TrainerRow[], signal?: AbortSignal): Promise<TrainerResult>
}

/**
 * Carries one point of an operating table: a cutoff on a label's calibrated probability and the rows
 * it flags.
 *
 * @remarks
 * `caught` counts the rows of the label whose probability reaches `cutoff`, and `mistaken` the rows
 * of every other label that reach it, which are the false flags.
 *
 * @example
 * ```ts
 * const cut: TrainerCut = { cutoff: 0.31, caught: 9, mistaken: 40 }
 * ```
 */
export interface TrainerCut {
	/** Holds the probability a row reaches to be flagged. */
	readonly cutoff: number
	/** Holds the number of the label's rows flagged. */
	readonly caught: number
	/** Holds the number of other rows flagged. */
	readonly mistaken: number
}

/**
 * Carries one head label's readings: its row count, its cross-validated AUC, and its operating table.
 *
 * @example
 * ```ts
 * const reading: TrainerLabel = { label: 'true', rows: 17, auc: 0.93, table }
 * ```
 */
export interface TrainerLabel {
	/** Holds the head label. */
	readonly label: string
	/** Holds the number of rows that read the label. */
	readonly rows: number
	/** Holds the label-against-rest AUC of the out-of-fold probabilities, averaged over repeats. */
	readonly auc: number
	/** Holds the operating table, one point per distinct probability of a row of the label, falling. */
	readonly table: readonly TrainerCut[]
}

/**
 * Carries one L2 strength's reading in the trainer's choice.
 *
 * @example
 * ```ts
 * const reading: TrainerSelection = { penalty: 0.1, auc: 0.91 }
 * ```
 */
export interface TrainerSelection {
	/** Holds the L2 strength. */
	readonly penalty: number
	/** Holds the mean label-against-rest AUC of its cross-validation inside the fitted rows. */
	readonly auc: number
}

/**
 * Carries a trained head: its file, its record and weights, and the readings of its fit.
 *
 * @remarks
 * `bytes` is the head file `buildHeadGGUF` wrote, which `createHead` loads. `held` lists the indexes
 * of the rows the calibration read, which the head's fit never read. `selection` holds each L2
 * strength's reading, and is empty when the options name one.
 *
 * @example
 * ```ts
 * const result = await trainer.execute(rows)
 * result.record.metrics.auc // 0.93
 * ```
 */
export interface TrainerResult {
	/** Holds the head file's bytes. */
	readonly bytes: Uint8Array<ArrayBuffer>
	/** Holds the head file's `orkestrel.*` record. */
	readonly record: HeadRecord
	/** Holds the head's weights. */
	readonly weights: HeadWeights
	/** Holds each head label's readings, in output order. */
	readonly labels: readonly TrainerLabel[]
	/** Holds each L2 strength's reading. */
	readonly selection: readonly TrainerSelection[]
	/** Holds the indexes of the rows the calibration read, ascending. */
	readonly held: readonly number[]
}

/**
 * Carries the per-column mean and scale a fit standardizes its features with.
 *
 * @remarks
 * Each scale is the column's population deviation over the fitted rows, or 1 for a constant column.
 *
 * @example
 * ```ts
 * const standard: FeatureStandard = { mean: Float64Array.of(0, 1), scale: Float64Array.of(1, 2) }
 * ```
 */
export interface FeatureStandard {
	/** Holds each column's mean. */
	readonly mean: Float64Array
	/** Holds each column's positive scale. */
	readonly scale: Float64Array
}

/**
 * Carries standardized features in both layouts a fit reads.
 *
 * @example
 * ```ts
 * const matrix = buildFeatureMatrix(rows, computeStandard(rows))
 * matrix.values.length === matrix.rows * matrix.columns // true
 * ```
 */
export interface FeatureMatrix {
	/** Holds the number of rows. */
	readonly rows: number
	/** Holds the number of columns. */
	readonly columns: number
	/** Holds the values row by row. */
	readonly values: Float64Array
	/** Holds the values column by column. */
	readonly transpose: Float64Array
}

/**
 * Carries one fit's problem: its standardized rows, their head labels and weights, and its L2
 * strength.
 *
 * @remarks
 * `outputs` is 1 for a two-label head, which fits a logistic model of the first label, and the label
 * count otherwise, which fits a softmax.
 *
 * @example
 * ```ts
 * const task: FitTask = { matrix, labels, weights: computeClassWeights(labels, 2), outputs: 1, penalty: 0.1 }
 * ```
 */
export interface FitTask {
	/** Holds the standardized rows. */
	readonly matrix: FeatureMatrix
	/** Holds each row's head label index. */
	readonly labels: readonly number[]
	/** Holds each row's class weight. */
	readonly weights: Float64Array
	/** Holds the number of model outputs. */
	readonly outputs: number
	/** Holds the L2 strength on every weight but the biases. */
	readonly penalty: number
}

/**
 * Carries Adam's parameters and moment estimates between steps.
 *
 * @example
 * ```ts
 * const state: AdamState = { model: new Float64Array(3), first: new Float64Array(3), second: new Float64Array(3) }
 * ```
 */
export interface AdamState {
	/** Holds the parameters. */
	readonly model: Float64Array
	/** Holds the first moment estimate. */
	readonly first: Float64Array
	/** Holds the second moment estimate. */
	readonly second: Float64Array
}

/**
 * Carries the rows one fold fits on and the rows it scores.
 *
 * @example
 * ```ts
 * const split: FoldSplit = { train: [0, 2, 3], test: [1] }
 * ```
 */
export interface FoldSplit {
	/** Holds the indexes of the rows the fit reads, ascending. */
	readonly train: readonly number[]
	/** Holds the indexes of the rows the fit scores, ascending. */
	readonly test: readonly number[]
}

/**
 * Carries one fold's fitted head and its logits over the fold's scored rows.
 *
 * @example
 * ```ts
 * const outcome: FoldOutcome = { weights, logits: computeHeadLogits(weights, rows) }
 * ```
 */
export interface FoldOutcome {
	/** Holds the fold's head weights. */
	readonly weights: HeadWeights
	/** Holds each scored row's logits, row by row. */
	readonly logits: Float64Array
}

/**
 * Carries one fit a fitter runs: the rows it fits on and its L2 strength.
 *
 * @remarks
 * `rows` lists indexes into the fitter context's rows, strictly ascending, and they hold at least one
 * row of every label, so each class weight is defined. The fit standardizes on those rows, weights
 * each class inversely to its frequency among them, and takes `FIT_STEPS` full-batch Adam steps at
 * `FIT_RATE` from zero.
 *
 * @example
 * ```ts
 * const job: FitJob = { rows: split.train, penalty: 0.1 }
 * ```
 */
export interface FitJob {
	/** Holds the indexes of the rows the fit reads, ascending. */
	readonly rows: readonly number[]
	/** Holds the L2 strength on every weight but the biases. */
	readonly penalty: number
}

/**
 * Carries the rows a fitter fits its jobs over: each row's feature and head label, and the label
 * count.
 *
 * @remarks
 * Every feature has one width, and each label is an integer from 0 to `classes - 1`. `classes` is at
 * least 2; a two-label fit is logistic, as `computeOutputs` states.
 *
 * @example
 * ```ts
 * const context: FitterContext = { features, labels: [0, 1, 1, 0], classes: 2 }
 * ```
 */
export interface FitterContext {
	/** Holds each row's feature. */
	readonly features: readonly Float32Array[]
	/** Holds each row's head label index. */
	readonly labels: readonly number[]
	/** Holds the number of head labels. */
	readonly classes: number
}

/**
 * Fits one head per job over the rows of one context, and returns the heads in job order.
 *
 * @remarks
 * `SerialFitter` runs the jobs in turn on the calling thread, and `ThreadFitter` runs them across a
 * thread host's workers. Both run one arithmetic, so a job's head is byte-identical whichever runs it.
 *
 * @example
 * ```ts
 * await fitter.start({ features, labels, classes: 2 })
 * const [head] = await fitter.fit([{ rows: [0, 1, 2, 3], penalty: 0.1 }])
 * await fitter.destroy()
 * ```
 */
export interface FitterInterface {
	/**
	 * Takes the rows every later fit reads.
	 *
	 * @param context - The features, the labels, and the label count
	 * @param signal - Cancels the start; it then rejects with the `ABORT` code
	 */
	start(context: FitterContext, signal?: AbortSignal): Promise<void>
	/**
	 * Fits one head per job and returns the heads in job order.
	 *
	 * @param jobs - The fits to run
	 * @param signal - Cancels the fits; they then reject with the `ABORT` code
	 * @returns Each job's head weights, in job order
	 */
	fit(jobs: readonly FitJob[], signal?: AbortSignal): Promise<readonly HeadWeights[]>
	/** Releases what the fitter holds; a second call does nothing. */
	destroy(): Promise<void>
}

/**
 * Carries what a thread fitter sends each worker of `FIT_PROGRAM`: the control slots, the shared
 * rows and regions, and their shape.
 *
 * @remarks
 * `features` holds the rows' features as single-precision values, row by row, and `labels` each row's
 * label as a 32-bit integer. `members` holds one byte per row for each of `capacity` jobs, 1 where the
 * job fits on the row. `penalties` holds each job's L2 strength in double precision. `results` holds
 * `stride` doubles per job: the fit's column means, its column scales, then its model, per output the
 * column weights then the bias. `message` holds the first fault's text as UTF-16 code units, ended by a
 * 0. The control slots are the ones `FIT_SLOTS` names.
 *
 * @example
 * ```ts
 * const setup = buildFitSetup({ features, labels, classes: 2 }, 64)
 * await host.start(FIT_PROGRAM, setup)
 * ```
 */
export interface FitSetup extends ThreadSetup {
	/** Holds the rows' features, row by row. */
	readonly features: SharedArrayBuffer
	/** Holds each row's head label index. */
	readonly labels: SharedArrayBuffer
	/** Holds each job's row membership, one byte per row. */
	readonly members: SharedArrayBuffer
	/** Holds each job's L2 strength. */
	readonly penalties: SharedArrayBuffer
	/** Holds each job's fitted means, scales, and model. */
	readonly results: SharedArrayBuffer
	/** Holds the first fault's text. */
	readonly message: SharedArrayBuffer
	/** Holds the number of rows. */
	readonly rows: number
	/** Holds the feature width. */
	readonly columns: number
	/** Holds the number of head labels. */
	readonly classes: number
	/** Holds the most jobs the regions hold at once. */
	readonly capacity: number
	/** Holds the number of doubles one job's result takes. */
	readonly stride: number
}
