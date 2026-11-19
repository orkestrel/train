import type { JudgeQuestion } from '@orkestrel/agent'
import type { BackboneInterface, HeadRecord, HeadWeights } from '@orkestrel/learn'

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
 * `TRAINER_PENALTIES`.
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
 * await createHead(new MemorySource(result.bytes), backbone)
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
