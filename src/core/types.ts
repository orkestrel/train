import type { JudgeQuestion, Judgment, Message } from '@orkestrel/agent'
import type { JSONRecord } from '@orkestrel/contract'
import type { EmitterErrorHandler, EmitterHooks, EmitterInterface } from '@orkestrel/emitter'
import type {
	ADAPTER_FORMATS,
	AdapterInterface,
	AdapterTarget,
	Architecture,
	ArchitectureFamily,
	BackboneInterface,
	BackwardInterface,
	ByteSourceInterface,
	Calibration,
	ChatTemplateInterface,
	Digest,
	GGUFFormat,
	GGUFValue,
	HeadRecord,
	HeadWeights,
	SafetensorsFormat,
	SectionFormat,
	SectionInterface,
	SectionTarget,
	ThreadHostInterface,
	ThreadSetup,
	TokenizerInterface,
	TokenSpan,
} from '@orkestrel/infer'
import type { GROUNDED_RECORD_REASONS, TRAIN_METRICS } from './constants.js'
import type { PoolOptions } from '@orkestrel/pool'
import type { QueueEventMap, QueueStoreInterface } from '@orkestrel/queue'
import type {
	TemplateDocument,
	TemplateFillValues,
	TemplateTreeInterface,
} from '@orkestrel/template'

/**
 * Carries one labelled training row: the state text a backbone reads, its category label, and an
 * optional group identifier kept together in one fold.
 *
 * @remarks
 * `state` is the text the judge would read for the same state, such as `user: Refund my order`.
 * `label` names the row's category. Without a trainer `target`, it is one of the question's candidate
 * keys; with one, it is any category, and the rows carrying `target` read the noul's `true`.
 * `group`, when present, is a non-empty string whose rows are placed into one fold so turns from the
 * same conversation or source never split across train and test folds.
 *
 * @example
 * ```ts
 * const row: TrainerRow = { state: 'user: That is not what I said', label: 'correction', group: 'conv-1' }
 * ```
 */
export interface TrainerRow {
	/** Holds the state text the backbone embeds. */
	readonly state: string
	/** Holds the row's category. */
	readonly label: string
	/** Holds the optional group identifier kept together in one fold. */
	readonly group?: string
}

/**
 * Maps CSV header column names to the fields of a {@link TrainerRow}.
 *
 * @example
 * ```ts
 * const columns: TrainerCSVColumns = { state: 'prompt', label: 'category', group: 'conversation' }
 * ```
 */
export interface TrainerCSVColumns {
	/** Holds the header column name mapped to `state`. Default: `'state'`. */
	readonly state?: string
	/** Holds the header column name mapped to `label`. Default: `'label'`. */
	readonly label?: string
	/** Holds the optional header column name mapped to `group`. Default: `'group'`. */
	readonly group?: string
}

/**
 * Configures CSV training row parsing through `@orkestrel/csv`.
 *
 * @remarks
 * Without `columns`, the CSV header must contain `state` and `label`, may contain `group`, and may
 * contain no extra columns. With `columns`, only the configured columns are projected from the
 * table.
 *
 * @example
 * ```ts
 * const options: TrainerCSVOptions = { columns: { state: 'prompt', label: 'category' }, delimiter: ';' }
 * ```
 */
export interface TrainerCSVOptions {
	/** Holds custom column names mapped to `state`, `label`, and optional `group`. */
	readonly columns?: TrainerCSVColumns
	/** Holds the single-character field delimiter forwarded to `@orkestrel/csv`. Default: `','`. */
	readonly delimiter?: string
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
 * Fits and calibrates a frozen-feature decision head over an `@orkestrel/infer` backbone's features.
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

/**
 * Configures a per-token head attribution trace over a backbone, a head record and weights, and a
 * state text.
 *
 * @remarks
 * `backbone` embeds every causal token prefix at `record.depth` and reconstructs each token's
 * normalized vector in double precision. `signal` cancels the trace before any prefix forward and
 * rejects with the `ABORT` code.
 *
 * @example
 * ```ts
 * const options: HeadTraceOptions = { backbone, record, weights, state: 'user: refund me' }
 * ```
 */
export interface HeadTraceOptions {
	/** Holds the backbone that tokenizes and embeds each prefix. */
	readonly backbone: BackboneInterface
	/** Holds the head's `orkestrel.*` record. */
	readonly record: HeadRecord
	/** Holds the head's weights. */
	readonly weights: HeadWeights
	/** Holds the state text to trace. */
	readonly state: string
	/** Cancels the trace; it then rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Carries one token's identifier, decoded text, reconstructed double-precision normalized vector,
 * and per-label additive logit shares from a head trace.
 *
 * @example
 * ```ts
 * const token: HeadTraceToken = {
 * 	token: 97,
 * 	text: 'a',
 * 	vector: Float64Array.of(0.5, -0.5),
 * 	shares: Float64Array.of(0.2, 0),
 * }
 * ```
 */
export interface HeadTraceToken {
	/** Holds the token identifier. */
	readonly token: number
	/** Holds the decoded text of the token. */
	readonly text: string
	/** Holds the reconstructed normalized token vector in double precision. */
	readonly vector: Float64Array
	/** Holds each label's additive logit share for this token, in label order. */
	readonly shares: Float64Array
}

/**
 * Carries the result of tracing a head over a state: each token's attribution, the full embedding,
 * the uncalibrated logits, and the calibrated label probabilities.
 *
 * @remarks
 * For every label index `k`, `weights.bias[k]` plus the sum of `token.shares[k]` across `tokens`
 * equals `logits[k]`, and `probabilities` matches `Head.predict(embedding)`.
 *
 * @example
 * ```ts
 * const trace = await traceHead({ backbone, record, weights, state: 'user: refund me' })
 * trace.labels.length === trace.probabilities.length // true
 * ```
 */
export interface HeadTraceResult {
	/** Holds the head's labels, in output order. */
	readonly labels: readonly string[]
	/** Holds each token's reconstructed vector and per-label logit shares, in token order. */
	readonly tokens: readonly HeadTraceToken[]
	/** Holds the full-sequence embedding pooled across all tokens. */
	readonly embedding: Float32Array
	/** Holds the head's uncalibrated logits over the full sequence, in label order. */
	readonly logits: Float64Array
	/** Holds the calibrated probabilities over the head's labels, in label order. */
	readonly probabilities: readonly number[]
}

/**
 * Configures a labelled flip comparison between baseline and candidate predictions against expected
 * labels.
 *
 * @typeParam T - The label value type compared with strict equality
 *
 * @example
 * ```ts
 * const options: FlipCountOptions = { expected: ['a', 'b'], before: ['a', 'a'], after: ['a', 'b'] }
 * ```
 */
export interface FlipCountOptions<T = string> {
	/** Holds the expected label for each row. */
	readonly expected: readonly T[]
	/** Holds the baseline prediction for each row. */
	readonly before: readonly T[]
	/** Holds the candidate prediction for each row. */
	readonly after: readonly T[]
}

/**
 * Carries the exact row indexes for each partition of a labelled flip comparison.
 *
 * @remarks
 * `kept`, `negative`, `positive`, and `wrong` form a disjoint partition of every row index; `changed`
 * holds every index where `before` differs from `after`.
 *
 * @example
 * ```ts
 * const indexes: FlipIndexes = { kept: [0], negative: [], positive: [1], wrong: [], changed: [1] }
 * ```
 */
export interface FlipIndexes {
	/** Holds the indexes of rows that stayed right. */
	readonly kept: readonly number[]
	/** Holds the indexes of rows that flipped from right to wrong. */
	readonly negative: readonly number[]
	/** Holds the indexes of rows that flipped from wrong to right. */
	readonly positive: readonly number[]
	/** Holds the indexes of rows that stayed wrong. */
	readonly wrong: readonly number[]
	/** Holds the indexes of rows whose prediction changed. */
	readonly changed: readonly number[]
}

/**
 * Carries the counts, observed negative flip rate, 95% one-sided upper bound, and exact row indexes
 * of a labelled flip comparison.
 *
 * @remarks
 * When `negative` is 0, `bound` is `Math.min(1, 3 / total)` (the rule of three); when `negative` is
 * positive, `bound` is the 95% one-sided Wilson score upper bound.
 *
 * @example
 * ```ts
 * countFlips({ expected: ['a', 'b'], before: ['a', 'a'], after: ['a', 'b'] }).positive // 1
 * ```
 */
export interface FlipCountResult {
	/** Holds the total number of compared rows. */
	readonly total: number
	/** Holds the number of rows that stayed right. */
	readonly kept: number
	/** Holds the number of rows that flipped from right to wrong. */
	readonly negative: number
	/** Holds the number of rows that flipped from wrong to right. */
	readonly positive: number
	/** Holds the number of rows that stayed wrong. */
	readonly wrong: number
	/** Holds the number of rows whose prediction changed. */
	readonly changed: number
	/** Holds the observed negative flip rate. */
	readonly rate: number
	/** Holds the 95% one-sided upper bound on the negative flip rate. */
	readonly bound: number
	/** Holds the row indexes for each flip partition. */
	readonly indexes: FlipIndexes
}

/**
 * Names a model precision or quantization format compared by full-vs-compressed decision shift
 * helpers (`'BF16'`, `'Q8_0'`, or `'Q4_K_M'`).
 *
 * @example
 * ```ts
 * const format: PrecisionFormat = 'Q8_0'
 * ```
 */
export type PrecisionFormat = 'BF16' | 'Q8_0' | 'Q4_K_M'

/**
 * Pairs the baseline and candidate precision formats compared by `countChanges`.
 *
 * @example
 * ```ts
 * const formats: ChangeFormatPair = { before: 'BF16', after: 'Q8_0' }
 * ```
 */
export interface ChangeFormatPair {
	/** Holds the baseline precision format. */
	readonly before: PrecisionFormat
	/** Holds the candidate precision format. */
	readonly after: PrecisionFormat
}

/**
 * Configures a label-free decision shift comparison between baseline and candidate predictions,
 * optionally tagged with their precision formats.
 *
 * @typeParam T - The decision value type compared with strict equality
 *
 * @example
 * ```ts
 * const options: ChangeCountOptions = {
 * 	before: ['admit', 'refuse'],
 * 	after: ['admit', 'admit'],
 * 	formats: { before: 'BF16', after: 'Q8_0' },
 * }
 * ```
 */
export interface ChangeCountOptions<T = string> {
	/** Holds the baseline prediction for each row. */
	readonly before: readonly T[]
	/** Holds the candidate prediction for each row. */
	readonly after: readonly T[]
	/** Holds the optional baseline and candidate precision formats. */
	readonly formats?: ChangeFormatPair
}

/**
 * Carries the counts, observed change rate, shifted row indexes, and optional precision format pair
 * of a label-free decision comparison.
 *
 * @example
 * ```ts
 * countChanges({ before: ['admit', 'refuse'], after: ['admit', 'admit'] }).indexes // [1]
 * ```
 */
export interface ChangeCountResult {
	/** Holds the total number of compared rows. */
	readonly total: number
	/** Holds the number of rows whose prediction stayed unchanged. */
	readonly unchanged: number
	/** Holds the number of rows whose prediction changed. */
	readonly changed: number
	/** Holds the observed change rate. */
	readonly rate: number
	/** Holds the indexes of rows whose prediction changed. */
	readonly indexes: readonly number[]
	/** Holds the compared baseline and candidate precision formats when supplied. */
	readonly formats?: ChangeFormatPair
}

/**
 * Maps precision formats (`'BF16'`, `'Q8_0'`, `'Q4_K_M'`) to their per-row model outputs.
 *
 * @typeParam T - The decision value type compared with strict equality
 *
 * @example
 * ```ts
 * const outputs: FormatOutputMap = { BF16: ['met', 'unmet'], Q8_0: ['met', 'unmet'] }
 * ```
 */
export type FormatOutputMap<T = string> = Readonly<Partial<Record<PrecisionFormat, readonly T[]>>>

/**
 * Configures a full-vs-compressed decision shift comparison across `'BF16'`, `'Q8_0'`, and
 * `'Q4_K_M'` outputs before and optionally after adaptation.
 *
 * @typeParam T - The decision value type compared with strict equality
 *
 * @example
 * ```ts
 * const options: FormatChangeOptions = {
 * 	base: { BF16: ['met', 'unmet'], Q8_0: ['met', 'met'], Q4_K_M: ['met', 'met'] },
 * }
 * ```
 */
export interface FormatChangeOptions<T = string> {
	/** Holds the reference precision format compared against. Default: `'BF16'`. */
	readonly reference?: PrecisionFormat
	/** Holds baseline outputs keyed by precision format. */
	readonly base: FormatOutputMap<T>
	/** Holds optional adapted outputs keyed by precision format. */
	readonly adapted?: FormatOutputMap<T>
	/** Holds optional expected labels for paired labelled flip reports. */
	readonly expected?: readonly T[]
}

/**
 * Carries one compressed format's label-free shifts and optional labelled flips against the
 * reference format and across adaptation.
 *
 * @example
 * ```ts
 * const entry: FormatChangeEntry = { format: 'Q8_0', base }
 * ```
 */
export interface FormatChangeEntry {
	/** Holds the compared compressed format. */
	readonly format: PrecisionFormat
	/** Holds label-free shifts from the reference baseline to this format's baseline outputs. */
	readonly base: ChangeCountResult
	/** Holds label-free shifts from the reference adapted outputs to this format's adapted outputs. */
	readonly adapted?: ChangeCountResult
	/** Holds label-free shifts from baseline to adapted outputs within this format. */
	readonly delta?: ChangeCountResult
	/** Holds labelled flips from the reference baseline to this format's baseline outputs. */
	readonly flips?: FlipCountResult
	/** Holds labelled flips from baseline to adapted outputs within this format. */
	readonly gain?: FlipCountResult
}

/**
 * Carries full-vs-compressed decision shift and optional flip reports across `'BF16'`, `'Q8_0'`,
 * and `'Q4_K_M'` outputs.
 *
 * @example
 * ```ts
 * const report = countFormatChanges({
 * 	base: { BF16: ['met', 'unmet'], Q8_0: ['met', 'unmet'], Q4_K_M: ['met', 'met'] },
 * })
 * report.formats.length // 2
 * ```
 */
export interface FormatChangeResult {
	/** Holds the reference precision format compared against. */
	readonly reference: PrecisionFormat
	/** Holds the total number of compared rows. */
	readonly total: number
	/** Holds baseline-vs-adapted shifts within the reference format when adapted outputs exist. */
	readonly delta?: ChangeCountResult
	/** Holds baseline-vs-adapted labelled flips within the reference format when adapted and expected exist. */
	readonly gain?: FlipCountResult
	/** Holds per-format shift and flip reports in `PRECISION_FORMATS` order. */
	readonly formats: readonly FormatChangeEntry[]
}

/**
 * Carries the provenance fields required for training rows admitted into a fit: origin, licence,
 * local generator, date, and source digest.
 *
 * @remarks
 * Every field holds a non-empty string, and no field may name a hosted-model service or family
 * marker (`anthropic`, `openai`, `google`, `xai`, `claude`, `gpt-`, `gemini`, `grok`, `chatgpt`).
 *
 * @example
 * ```ts
 * const provenance: RowProvenance = {
 * 	source: 'local-reason-berth',
 * 	licence: 'MIT',
 * 	generator: 'orkestrel-reason-local',
 * 	date: '2026-11-30',
 * 	digest: '0'.repeat(64),
 * }
 * ```
 */
export interface RowProvenance {
	/** Holds the origin of the row's text and labels. */
	readonly source: string
	/** Holds the licence under which the row is used. */
	readonly licence: string
	/** Holds the local generator or author that produced the row. */
	readonly generator: string
	/** Holds the recording date of the row. */
	readonly date: string
	/** Holds the SHA-256 digest of the source material. */
	readonly digest: Digest
}

/**
 * Configures how conversation snapshots render into grouped prompt-completion training rows.
 *
 * @remarks
 * `template` is either a compiled `TemplateTreeInterface` or Jinja template source compiled with
 * `@orkestrel/template`. `provenance` is verified through `checkRowProvenance` before any row is
 * emitted. `context` supplies optional template variables such as `tools` or `enable_thinking`
 * beneath `messages` and `add_generation_prompt`.
 *
 * @example
 * ```ts
 * const options: ConversationRowOptions = {
 * 	template: '{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant: ',
 * 	provenance,
 * }
 * ```
 */
export interface ConversationRowOptions {
	/** Holds the template tree or Jinja source that renders conversation prefixes. */
	readonly template: TemplateTreeInterface | string
	/** Holds the provenance record checked before any row is emitted. */
	readonly provenance: RowProvenance
	/** Holds optional extra template values merged beneath `messages` and `add_generation_prompt`. */
	readonly context?: TemplateFillValues
}

/**
 * Carries one rendered prompt-completion training row collected from an `@orkestrel/agent`
 * conversation snapshot, grouped by its source conversation identifier.
 *
 * @example
 * ```ts
 * const row: ConversationRow = {
 * 	prompt: 'user: Check berth A.\nassistant: ',
 * 	completion: 'admit',
 * 	group: 'conv-1',
 * 	provenance,
 * }
 * ```
 */
export interface ConversationRow {
	/** Holds the rendered prompt preceding the assistant turn. */
	readonly prompt: string
	/** Holds the assistant turn's completion text. */
	readonly completion: string
	/** Holds the source conversation's identifier. */
	readonly group: string
	/** Holds the checked provenance record for this row. */
	readonly provenance: RowProvenance
}

/**
 * Names the training mode a resumable checkpoint records, either adapter or section retraining.
 *
 * @example
 * ```ts
 * const mode: CheckpointMode = 'adapter'
 * ```
 */
export type CheckpointMode = 'adapter' | 'section'

/**
 * Carries one trainable target's shape, parameters, and Adam first and second moments in single
 * precision.
 *
 * @remarks
 * Every float array holds `(experts ?? 1) * rows * columns` finite values, expert-major with each
 * expert's slice row-major at offset `e * rows * columns`, matching the GGUF v3 `F32` tensor triple
 * `param.<name>`, `adam.m.<name>`, and `adam.v.<name>` with extents `[columns, rows]`, or
 * `[columns, rows, experts]` for a 3D expert stack. `experts` is omitted on a 1D or 2D target.
 *
 * @example
 * ```ts
 * const target: CheckpointTarget = {
 * 	name: 'blk.0.attn_q.lora_a',
 * 	rows: 4,
 * 	columns: 8,
 * 	parameters: new Float32Array(32),
 * 	first: new Float32Array(32),
 * 	second: new Float32Array(32),
 * }
 * ```
 */
export interface CheckpointTarget {
	/** Holds the unique target identifier, such as `blk.0.attn_q.lora_a`. */
	readonly name: string
	/** Holds the number of rows in the target matrix. */
	readonly rows: number
	/** Holds the number of columns in the target matrix. */
	readonly columns: number
	/** Holds the positive expert stack count of a 3D target; omitted for 1D and 2D targets. */
	readonly experts?: number
	/** Holds the trainable parameters in row-major single precision. */
	readonly parameters: Float32Array
	/** Holds the Adam first-moment estimates in row-major single precision. */
	readonly first: Float32Array
	/** Holds the Adam second-moment estimates in row-major single precision. */
	readonly second: Float32Array
}

/**
 * Carries a resumable training checkpoint: its mode, bindings, counters, generator state,
 * hyperparameters, and ordered trainable targets.
 *
 * @remarks
 * Serialized into one self-describing GGUF v3 file with `general.type = "checkpoint"` and
 * `orkestrel.checkpoint.version = 1`. When `fold` is undefined, the GGUF metadata omits
 * `orkestrel.checkpoint.fold` completely.
 *
 * @example
 * ```ts
 * const checkpoint: Checkpoint = {
 * 	mode: 'adapter',
 * 	base: '0'.repeat(64),
 * 	dataset: '1'.repeat(64),
 * 	step: 10,
 * 	epoch: 1,
 * 	cursor: 4,
 * 	seed: 42,
 * 	rng: 123456,
 * 	config: { rate: 0.001, rank: 4 },
 * 	targets: [target],
 * }
 * ```
 */
export interface Checkpoint {
	/** Holds the training mode: adapter or section. */
	readonly mode: CheckpointMode
	/** Holds the SHA-256 digest of the base model file. */
	readonly base: Digest
	/** Holds the SHA-256 digest of the training dataset. */
	readonly dataset: Digest
	/** Holds the completed optimizer step count. */
	readonly step: number
	/** Holds the completed epoch count. */
	readonly epoch: number
	/** Holds the dataset cursor position. */
	readonly cursor: number
	/** Holds the initial generator seed. */
	readonly seed: number
	/** Holds the unsigned 32-bit generator state. */
	readonly rng: number
	/** Holds the optional cross-validation fold index, omitted when absent. */
	readonly fold?: number
	/** Holds the canonicalizable hyperparameter configuration record. */
	readonly config: JSONRecord
	/** Holds the ordered trainable targets and their optimizer moments. */
	readonly targets: readonly CheckpointTarget[]
}

/**
 * Configures expected bindings and cancellation when reading a GGUF v3 training checkpoint.
 *
 * @example
 * ```ts
 * const options: CheckpointReadOptions = { base: backbone.digest, dataset: datasetDigest }
 * ```
 */
export interface CheckpointReadOptions {
	/** Holds the expected base model digest checked on resume. */
	readonly base?: Digest
	/** Holds the expected dataset digest checked on resume. */
	readonly dataset?: Digest
	/** Cancels the read; it then rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Carries a stored checkpoint's identifier alongside its serialized GGUF v3 bytes.
 *
 * @example
 * ```ts
 * const entry: CheckpointEntry = { id: 'run-1-step-10', bytes }
 * ```
 */
export interface CheckpointEntry {
	/** Holds the validated checkpoint identifier. */
	readonly id: string
	/** Holds the serialized GGUF v3 checkpoint bytes. */
	readonly bytes: Uint8Array<ArrayBuffer>
}

/**
 * Persists serialized training checkpoints across host storage backends by validated identifier.
 *
 * @remarks
 * Every operation is async and validates identifiers against `CHECKPOINT_ID_PATTERN`. Removing a
 * missing identifier is a no-op, and loading one resolves to `undefined`.
 *
 * @example
 * ```ts
 * await store.save({ id: 'step-10', bytes })
 * const loaded = await store.load('step-10')
 * loaded?.id // 'step-10'
 * ```
 */
export interface CheckpointStoreInterface {
	/** Writes a checkpoint entry under its own identifier. */
	save(entry: CheckpointEntry, signal?: AbortSignal): Promise<void>
	/** Loads a stored checkpoint entry by identifier, or `undefined` when absent. */
	load(id: string, signal?: AbortSignal): Promise<CheckpointEntry | undefined>
	/** Checks whether a checkpoint identifier is present in the store. */
	has(id: string, signal?: AbortSignal): Promise<boolean>
	/** Lists the stored checkpoint identifiers in ascending order. */
	list(signal?: AbortSignal): Promise<readonly string[]>
	/** Deletes a checkpoint entry by identifier; a missing identifier is a no-op. */
	remove(id: string, signal?: AbortSignal): Promise<void>
	/** Deletes every stored checkpoint entry. */
	clear(signal?: AbortSignal): Promise<void>
}

/**
 * Transliterates Hugging Face PEFT's `adapter_config.json` wire body for standard LoRA adapters.
 *
 * @remarks
 * Mirrors the external `adapter_config.json` field names verbatim. Refuses non-LoRA adapters,
 * rank-stabilized LoRA (`use_rslora: true`), weight-decomposed LoRA (`use_dora: true`), and
 * non-none bias modes (`bias !== 'none'`).
 *
 * @example
 * ```ts
 * const config: PEFTConfig = {
 * 	peft_type: 'LORA',
 * 	r: 4,
 * 	lora_alpha: 8,
 * 	target_modules: ['q_proj', 'v_proj'],
 * 	bias: 'none',
 * }
 * ```
 */
export interface PEFTConfig {
	/** Holds the PEFT adapter kind; mirrors `peft_type` and admits `'LORA'` alone. */
	readonly peft_type: 'LORA'
	/** Holds the positive integer LoRA rank; mirrors `r`. */
	readonly r: number
	/** Holds the positive finite LoRA scaling numerator; mirrors `lora_alpha`. */
	readonly lora_alpha: number
	/** Holds the adapted module leaf stems; mirrors `target_modules`. */
	readonly target_modules: readonly string[]
	/** Holds the bias policy; mirrors `bias` and admits `'none'` alone. */
	readonly bias: 'none'
	/** Disables rank-stabilized LoRA scaling when present; mirrors `use_rslora`. */
	readonly use_rslora?: false
	/** Disables weight-decomposed LoRA when present; mirrors `use_dora`. */
	readonly use_dora?: false
	/** Holds the optional PEFT task identifier; mirrors `task_type`. */
	readonly task_type?: string
	/** Holds the optional base model identifier; mirrors `base_model_name_or_path`. */
	readonly base_model_name_or_path?: string
}

/**
 * Carries one Hugging Face PEFT LoRA adapter as its validated `adapter_config.json` wire record
 * and its serialized `adapter_model.safetensors` bytes.
 *
 * @example
 * ```ts
 * const bundle: PEFTBundle = buildAdapterPEFT(adapter, { architecture })
 * bundle.config.peft_type // 'LORA'
 * ```
 */
export interface PEFTBundle {
	/** Holds the validated `adapter_config.json` wire record. */
	readonly config: PEFTConfig
	/** Holds the serialized `adapter_model.safetensors` bytes. */
	readonly weights: Uint8Array<ArrayBuffer>
}

/**
 * Describes one GGUF-to-PEFT target stem mapping: its Hugging Face module path, its leaf stem for
 * `target_modules`, and the decoder families that admit it.
 *
 * @example
 * ```ts
 * const spec: PEFTTargetSpec = PEFT_TARGET_SPECS.attn_q
 * spec.leaf // 'q_proj'
 * ```
 */
export interface PEFTTargetSpec {
	/** Holds the Hugging Face layer-relative module path, such as `self_attn.q_proj`. */
	readonly module: string
	/** Holds the leaf module name listed in `target_modules`, such as `q_proj`. */
	readonly leaf: string
	/** Holds the decoder families that admit this target stem. */
	readonly families: readonly ArchitectureFamily[]
}

/**
 * Configures bidirectional conversion between GGUF v3 LoRA adapters and Hugging Face PEFT bundles.
 *
 * @remarks
 * Required (`architecture`) whenever converting a `llama` adapter targeting `attn_q`/`attn_k`
 * (rotary row interleaving) or a `qwen35` adapter targeting DeltaNet projections (value-head
 * permutation when `delta.values !== delta.keys`).
 *
 * @example
 * ```ts
 * const options: PEFTConversionOptions = { family: 'qwen35', architecture }
 * ```
 */
export interface PEFTConversionOptions {
	/** Holds the target decoder family when importing PEFT weights without `architecture`. */
	readonly family?: ArchitectureFamily
	/** Holds the base architecture used for value-head permutation and binding checks. */
	readonly architecture?: Architecture
	/** Holds the optional base model SHA-256 digest written to `orkestrel.base` on GGUF export. */
	readonly base?: Digest
	/** Cancels asynchronous conversion; it then rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Carries one tensor written by `buildSafetensors`: its name, format, row-major shape, and raw
 * little-endian bytes.
 *
 * @remarks
 * `shape` uses safetensors outermost-first order (`[rows, columns]`), the reverse of GGUF's
 * innermost-first `dimensions`. `bytes.byteLength` must equal the element product times the
 * format's byte width.
 *
 * @example
 * ```ts
 * const entry: SafetensorsWriteEntry = {
 * 	name: 'weight',
 * 	format: 'F32',
 * 	shape: [2, 3],
 * 	bytes: new Uint8Array(24),
 * }
 * ```
 */
export interface SafetensorsWriteEntry {
	/** Holds the unique tensor name in the safetensors header. */
	readonly name: string
	/** Holds the safetensors dtype (`'F32'`, `'F16'`, or `'BF16'`). */
	readonly format: SafetensorsFormat
	/** Holds the outermost-first tensor extents. */
	readonly shape: readonly number[]
	/** Holds the raw little-endian tensor bytes matching `format` and `shape`. */
	readonly bytes: Uint8Array
}

/**
 * Receives streamed byte chunks without binding to Node streams or browser writable streams.
 *
 * @remarks
 * `writeByteSink` writes each chunk in order, calls `close` on normal completion, and calls `abort`
 * when an error or abort signal stops the stream.
 *
 * @example
 * ```ts
 * const chunks: Uint8Array[] = []
 * const sink: ByteSinkInterface = {
 * 	write(chunk) {
 * 		chunks.push(chunk)
 * 	},
 * 	close() {},
 * }
 * ```
 */
export interface ByteSinkInterface {
	/** Writes one byte chunk to the sink. */
	write(chunk: Uint8Array): Promise<void> | void
	/** Finalizes the sink after the last chunk is written. */
	close(): Promise<void> | void
	/** Aborts and releases the sink after an error or cancellation. */
	abort?(reason?: unknown): Promise<void> | void
}

/**
 * Names a tensor format a GGUF v3 LoRA adapter file stores, one of `@orkestrel/infer`'s
 * `ADAPTER_FORMATS` members (`'F32'`, `'F16'`, or `'BF16'`).
 *
 * @remarks
 * `'F32'` stores 4 bytes a value and keeps single-precision weights exactly; `'F16'` and `'BF16'`
 * store 2 bytes a value and round. `readAdapter` widens every member to single precision on load.
 *
 * @example
 * ```ts
 * const format: AdapterFormat = 'BF16'
 * ```
 */
export type AdapterFormat = (typeof ADAPTER_FORMATS)[number]

/**
 * Names the output tensor format written for targeted LoRA-merged tensors in a merged GGUF file.
 *
 * @example
 * ```ts
 * const format: MergeGGUFFormat = 'Q8_0'
 * ```
 */
export type MergeGGUFFormat = 'F32' | 'BF16' | 'Q8_0' | 'Q4_K'

/**
 * Configures streaming LoRA adapter or full-rank section merge (or both) over a base safetensors
 * `ByteSourceInterface`.
 *
 * @remarks
 * Reads only the safetensors header upfront, copies untargeted tensors in `chunk`-byte slices, and
 * replaces full-rank `section` entries, adds LoRA `adapter` deltas, or both in strips of `strip`
 * rows without buffering the base file. At least one of `adapter` or `section` must be supplied;
 * when both target the same weight tensor, `section` replaces the base weight first and `adapter`
 * adds its scaled low-rank delta on top. Pass `architecture` whenever `llama` targets
 * `attn_q`/`attn_k` or `qwen35` targets DeltaNet projections.
 *
 * @example
 * ```ts
 * const options: MergeSafetensorsOptions = { source, adapter, section, architecture, scale: 1 }
 * ```
 */
export interface MergeSafetensorsOptions {
	/** Holds the base safetensors byte source. */
	readonly source: ByteSourceInterface
	/** Holds the optional LoRA adapter to merge into targeted base tensors. */
	readonly adapter?: AdapterInterface
	/** Holds the optional full-rank section patch to replace targeted base tensors. */
	readonly section?: SectionInterface
	/** Holds the optional base architecture used for binding checks and layout transforms. */
	readonly architecture?: Architecture
	/** Holds the optional base file SHA-256 digest checked against `adapter.base` and `section.base`. */
	readonly base?: Digest
	/** Holds an optional finite scale override replacing `adapter.scale`. */
	readonly scale?: number
	/** Holds the maximum slice size in bytes for untargeted tensors. Default: `MERGE_CHUNK_BYTES`. */
	readonly chunk?: number
	/** Holds the row strip height for targeted tensors. Default: `MERGE_ROW_STRIP`. */
	readonly strip?: number
	/** Cancels the merge between slices; it then rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Configures streaming LoRA adapter or full-rank section merge (or both) over a base GGUF v3
 * `ByteSourceInterface`.
 *
 * @remarks
 * Copies base metadata verbatim, streams untargeted quantized tensors byte-for-byte unchanged in
 * `chunk`-byte slices, and replaces full-rank `section` entries, adds LoRA `adapter` deltas, or
 * both row-strip by row-strip into `format` (`'F32'`, `'BF16'`, `'Q8_0'`, or `'Q4_K'`), aligned to
 * the file's GGUF alignment. At least one of `adapter` or `section` must be supplied; when both
 * target the same tensor, `section` replaces the base weight first and `adapter` adds its scaled
 * delta on top.
 *
 * @example
 * ```ts
 * const options: MergeGGUFOptions = { source, adapter, section, format: 'F32' }
 * ```
 */
export interface MergeGGUFOptions {
	/** Holds the base GGUF byte source. */
	readonly source: ByteSourceInterface
	/** Holds the optional LoRA adapter to merge into targeted base tensors. */
	readonly adapter?: AdapterInterface
	/** Holds the optional full-rank section patch to replace targeted base tensors. */
	readonly section?: SectionInterface
	/** Holds the output tensor format for merged targeted tensors. Default: `'F32'`. */
	readonly format?: MergeGGUFFormat
	/** Holds the optional base file SHA-256 digest checked against `adapter.base` and `section.base`. */
	readonly base?: Digest
	/** Holds an optional finite scale override replacing `adapter.scale`. */
	readonly scale?: number
	/** Holds the maximum slice size in bytes for untargeted tensors. Default: `MERGE_CHUNK_BYTES`. */
	readonly chunk?: number
	/** Holds the row strip height for targeted tensors. Default: `MERGE_ROW_STRIP`. */
	readonly strip?: number
	/** Cancels the merge between slices; it then rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Configures a traced head refit over initial training rows and labelled development rows.
 *
 * @remarks
 * Scores every `development` row with the initial head, traces every misclassified row through
 * `traceHead`, builds an augmented training set from `train` plus either `augment` or the
 * misclassified development rows repeated `weight` times, refits through `Trainer`, and reports
 * `countFlips` on `development`.
 *
 * @example
 * ```ts
 * const options: RefitHeadOptions = {
 * 	backbone,
 * 	question,
 * 	record,
 * 	weights,
 * 	train,
 * 	development,
 * }
 * ```
 */
export interface RefitHeadOptions {
	/** Holds the backbone that embeds and traces states. */
	readonly backbone: BackboneInterface
	/** Holds the question the head answers. */
	readonly question: JudgeQuestion
	/** Holds the initial head's `orkestrel.*` record. */
	readonly record: HeadRecord
	/** Holds the initial head's weights. */
	readonly weights: HeadWeights
	/** Holds the baseline training rows the initial head trained on. */
	readonly train: readonly TrainerRow[]
	/** Holds the labelled development rows scored and traced for misclassifications. */
	readonly development: readonly TrainerRow[]
	/** Holds optional custom augmentation rows appended to `train` instead of misclassified rows. */
	readonly augment?: readonly TrainerRow[]
	/** Holds the positive integer repetition count applied to each misclassified row when `augment` is omitted. Default: `1`. */
	readonly weight?: number
	/** Holds the row label a noul's `true` reads. */
	readonly target?: string
	/** Holds the number of stratified folds passed to `Trainer`. */
	readonly folds?: number
	/** Holds the number of fold assignments passed to `Trainer`. */
	readonly repeats?: number
	/** Holds the seed of the first fold assignment passed to `Trainer`. */
	readonly seed?: number
	/** Holds the L2 strengths passed to `Trainer`. */
	readonly penalties?: readonly number[]
	/** Creates the thread host `Trainer` fits across. */
	readonly threads?: () => ThreadHostInterface
	/** Cancels embedding, tracing, and refitting; rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Carries one misclassified development row alongside its initial prediction and token trace.
 *
 * @example
 * ```ts
 * const entry: RefitHeadTrace = {
 * 	index: 0,
 * 	row: { state: 'user: refund me', label: 'true' },
 * 	expected: 'true',
 * 	predicted: 'false',
 * 	trace,
 * }
 * ```
 */
export interface RefitHeadTrace {
	/** Holds the zero-based index of the row inside `development`. */
	readonly index: number
	/** Holds the owned copy of the misclassified development row. */
	readonly row: TrainerRow
	/** Holds the expected head label for this row. */
	readonly expected: string
	/** Holds the initial head's predicted label for this row. */
	readonly predicted: string
	/** Holds the per-token head attribution trace for this row. */
	readonly trace: HeadTraceResult
}

/**
 * Carries the refitted head, per-token error traces, augmented training rows, and labelled flip
 * report returned by `refitTracedHead`.
 *
 * @example
 * ```ts
 * const refit = await refitTracedHead({ backbone, question, record, weights, train, development })
 * refit.flips.positive >= 0 // true
 * ```
 */
export interface RefitHeadResult {
	/** Holds the refitted head returned by `Trainer.execute`. */
	readonly result: TrainerResult
	/** Holds the attribution traces of every initially misclassified development row. */
	readonly traces: readonly RefitHeadTrace[]
	/** Holds the `countFlips` report comparing initial and refitted predictions on `development`. */
	readonly flips: FlipCountResult
	/** Holds the augmented training rows passed to `Trainer.execute`. */
	readonly augmented: readonly TrainerRow[]
	/** Holds the initial head's predicted labels on `development`, in row order. */
	readonly before: readonly string[]
	/** Holds the refitted head's predicted labels on `development`, in row order. */
	readonly after: readonly string[]
}

/**
 * Configures frozen-weight readout recalibration (`temperature` and per-label `bias`) for a
 * trained decision head over target-domain labelled rows without updating linear weights.
 *
 * @example
 * ```ts
 * const options: HeadCalibrationOptions = {
 * 	backbone,
 * 	question,
 * 	record,
 * 	weights,
 * 	rows,
 * }
 * ```
 */
export interface HeadCalibrationOptions {
	/** Holds the backbone that embeds each calibration row's state. */
	readonly backbone: BackboneInterface
	/** Holds the decision question matching `record.labels`. */
	readonly question: JudgeQuestion
	/** Holds the source head's `orkestrel.*` record carrying binding metadata and prior calibration. */
	readonly record: HeadRecord
	/** Holds the source head's frozen linear weights, means, and scales. */
	readonly weights: HeadWeights
	/** Holds the target-domain labelled rows used strictly to refit calibration parameters. */
	readonly rows: readonly TrainerRow[]
	/** Holds the optional row label read as `true` when `question.form === 'noul'`. */
	readonly target?: string
	/** Cancels embedding cooperatively; rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Carries the serialized recalibrated head GGUF bytes, updated `HeadRecord`, frozen weights,
 * before/after `Calibration` states, and calibrated target operating tables returned by
 * `calibrateHead`.
 *
 * @example
 * ```ts
 * const outcome: HeadCalibrationResult = await calibrateHead(options)
 * outcome.calibration.temperature > 0 // true
 * ```
 */
export interface HeadCalibrationResult {
	/** Holds the serialized GGUF v3 head bytes carrying the updated calibration parameters. */
	readonly bytes: Uint8Array<ArrayBuffer>
	/** Holds the updated `orkestrel.*` head record carrying `calibration`. */
	readonly record: HeadRecord
	/** Holds the unchanged linear weights carried from the input head. */
	readonly weights: HeadWeights
	/** Holds the fitted target-domain readout temperature and per-label bias vector. */
	readonly calibration: Calibration
	/** Holds the prior `Calibration` carried by the input `record`. */
	readonly before: Calibration
	/** Holds per-label ROC AUC and operating tables measured over `options.rows` under `calibration`. */
	readonly labels: readonly TrainerLabel[]
}

/**
 * Carries one candidate scale's held-fold predictions and optional custom objective score returned
 * by a `calibrateAdapter` evaluator callback.
 *
 * @example
 * ```ts
 * const evaluation: AdapterScaleEvaluation = { predictions: ['met', 'unmet'], score: 0.9 }
 * ```
 */
export interface AdapterScaleEvaluation {
	/** Holds the predicted labels for each held-fold row, in held-fold order. */
	readonly predictions: readonly string[]
	/** Holds an optional finite objective score to maximize; defaults to held-fold accuracy. */
	readonly score?: number
}

/**
 * Carries one evaluated scale candidate from a held-fold `calibrateAdapter` sweep.
 *
 * @example
 * ```ts
 * const candidate: AdapterScaleCandidate = { scale: 0.5, score: 1, flips, predictions: ['met'] }
 * ```
 */
export interface AdapterScaleCandidate {
	/** Holds the candidate LoRA scale multiplier. */
	readonly scale: number
	/** Holds the objective score achieved at this scale. */
	readonly score: number
	/** Holds the `countFlips` comparison against baseline predictions on the held fold. */
	readonly flips: FlipCountResult
	/** Holds the predicted labels on the held fold at this scale. */
	readonly predictions: readonly string[]
	/** Holds the anytime negative-flip wager reached at this scale when `wager` options are set. */
	readonly wager?: FlipWager
}

/**
 * Configures the anytime betting e-process that `advanceFlipWager` runs against the null
 * hypothesis that a candidate's negative flip rate is at most `rate`.
 *
 * @remarks
 * `rate` is the tolerated per-row negative flip rate, `alpha` the anytime Type-I bound that rejects
 * after the wealth reaches `1 / alpha` (Ville's inequality), and `batch` the held-fold row count
 * `calibrateAdapter` evaluates between wager checks.
 *
 * @example
 * ```ts
 * const options: FlipWagerOptions = { rate: 0.01875, alpha: 0.05, batch: 8 }
 * ```
 */
export interface FlipWagerOptions {
	/** Holds the tolerated negative flip rate in `(0, 1)`. Default: `FLIP_WAGER_RATE`. */
	readonly rate?: number
	/** Holds the anytime Type-I bound in `(0, 1)`. Default: `FLIP_WAGER_ALPHA`. */
	readonly alpha?: number
	/** Holds the held-fold rows evaluated between wager checks. Default: `FLIP_WAGER_BATCH`. */
	readonly batch?: number
}

/**
 * Carries the running state of the anytime negative-flip betting e-process advanced by
 * `advanceFlipWager`.
 *
 * @example
 * ```ts
 * const wager: FlipWager = { rows: 12, negative: 3, evidence: 3.2, rejected: true }
 * ```
 */
export interface FlipWager {
	/** Holds the rows observed so far. */
	readonly rows: number
	/** Holds the negative flips observed so far. */
	readonly negative: number
	/** Holds the natural-log wealth of the wager against the null rate. */
	readonly evidence: number
	/** True if `evidence` reaches `Math.log(1 / alpha)`; false otherwise. After becoming true, the wager stays frozen. */
	readonly rejected: boolean
}

/**
 * Configures a held-fold LoRA scale calibration sweep through zero-copy `adapter.scaled(scale)`
 * views with group-leak validation through `checkFolds`.
 *
 * @example
 * ```ts
 * const options: AdapterCalibrationOptions = {
 * 	adapter,
 * 	rows,
 * 	evaluate: async (scaled, held) => ({ predictions: held.map(() => 'met') }),
 * }
 * ```
 */
export interface AdapterCalibrationOptions {
	/** Holds the trained LoRA adapter swept through zero-copy `scaled(scale)` views. */
	readonly adapter: AdapterInterface
	/** Holds the labelled rows whose folds are assigned and checked against group leaks. */
	readonly rows: readonly TrainerRow[]
	/** Evaluates one zero-copy scaled adapter view over the held-fold rows and indexes. */
	readonly evaluate: (
		adapter: AdapterInterface,
		held: readonly TrainerRow[],
		indexes: readonly number[],
		signal?: AbortSignal,
	) => Promise<AdapterScaleEvaluation> | AdapterScaleEvaluation
	/** Holds the candidate scales to sweep. Default: `ADAPTER_CALIBRATION_SCALES`. */
	readonly scales?: readonly number[]
	/** Holds the stratified fold count. Default: `TRAINER_FOLDS`. */
	readonly folds?: number
	/** Holds the zero-based held fold index evaluated by the sweep. Default: `0`. */
	readonly fold?: number
	/** Holds the seed passed to `assignFolds` when `assignment` is omitted. Default: `TRAINER_SEED`. */
	readonly seed?: number
	/** Holds an optional precomputed per-row fold assignment verified through `checkFolds`. */
	readonly assignment?: readonly number[]
	/** Holds optional baseline unadapted predictions on the held fold; otherwise evaluated at scale `0`. */
	readonly baseline?: readonly string[]
	/** Holds optional expected labels on the held fold; defaults to each held row's `label`. */
	readonly expected?: readonly string[]
	/**
	 * Holds the anytime negative-flip wager settings; when set, each candidate scale evaluates its
	 * held fold in seeded batches and stops early when the wager rejects.
	 */
	readonly wager?: FlipWagerOptions
	/** Cancels the sweep between candidate scales; rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Carries the selected zero-copy scaled adapter, held-fold flip metrics, fold assignment, and every
 * candidate scale evaluated by `calibrateAdapter`.
 *
 * @example
 * ```ts
 * const calibrated = await calibrateAdapter({ adapter, rows, evaluate })
 * calibrated.adapter.scale === calibrated.scale // true
 * ```
 */
export interface AdapterCalibrationResult {
	/** Holds the selected scale multiplier. */
	readonly scale: number
	/** Holds the zero-copy `adapter.scaled(scale)` view for the selected scale. */
	readonly adapter: AdapterInterface
	/** Holds the objective score achieved by the selected scale. */
	readonly score: number
	/** Holds the `countFlips` comparison for the selected scale on the held fold. */
	readonly flips: FlipCountResult
	/** True when the selected scale achieves zero negative flips on the held fold. */
	readonly safe: boolean
	/** Holds the zero-based row indexes belonging to the held fold, ascending. */
	readonly held: readonly number[]
	/** Holds the validated per-row fold assignment. */
	readonly assignment: readonly number[]
	/** Holds every candidate scale result in candidate order. */
	readonly candidates: readonly AdapterScaleCandidate[]
}

/**
 * Configures a bounded-memory streaming GGUF weight comparison over two `ByteSourceInterface`
 * inputs.
 *
 * @example
 * ```ts
 * const options: WeightDiffOptions = { before: baseSource, after: mergedSource }
 * ```
 */
export interface WeightDiffOptions {
	/** Holds the baseline GGUF byte source. */
	readonly before: ByteSourceInterface
	/** Holds the candidate GGUF byte source. */
	readonly after: ByteSourceInterface
	/** Holds the maximum raw-byte slice size per read. Default: `MERGE_CHUNK_BYTES`. */
	readonly chunk?: number
	/** Holds the maximum row strip height per widened read. Default: `MERGE_ROW_STRIP`. */
	readonly strip?: number
	/** Cancels the comparison between slices; rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Carries one tensor's streaming weight-difference metrics and raw-byte identity status.
 *
 * @example
 * ```ts
 * const tensor: TensorWeightDiff = {
 * 	name: 'blk.0.attn_q.weight',
 * 	dimensions: [8, 8],
 * 	before: 'F32',
 * 	after: 'F32',
 * 	exact: true,
 * 	bytes: 0,
 * 	frobenius: 0,
 * 	relative: 0,
 * 	maximum: 0,
 * }
 * ```
 */
export interface TensorWeightDiff {
	/** Holds the GGUF tensor name. */
	readonly name: string
	/** Holds the tensor dimensions in GGUF innermost-first order. */
	readonly dimensions: readonly number[]
	/** Holds the baseline tensor format. */
	readonly before: GGUFFormat
	/** Holds the candidate tensor format. */
	readonly after: GGUFFormat
	/** True when both tensors share the same format and every raw byte is identical. */
	readonly exact: boolean
	/** Holds the count of differing raw byte positions (or byte length plus offset diffs across formats). */
	readonly bytes: number
	/** Holds the Frobenius norm of `after - before` accumulated in double precision. */
	readonly frobenius: number
	/** Holds the relative Frobenius norm `frobenius / baselineNorm`. */
	readonly relative: number
	/** Holds the maximum elementwise absolute difference `max |after - before|`. */
	readonly maximum: number
}

/**
 * Carries per-tensor and aggregate streaming GGUF weight-difference metrics returned by
 * `diffWeights`.
 *
 * @example
 * ```ts
 * const report = await diffWeights({ before: baseSource, after: mergedSource })
 * report.unchanged + report.changed === report.tensors.length // true
 * ```
 */
export interface WeightDiffResult {
	/** Holds per-tensor weight difference metrics in baseline tensor order. */
	readonly tensors: readonly TensorWeightDiff[]
	/** Holds the aggregate Frobenius norm across all tensors. */
	readonly frobenius: number
	/** Holds the aggregate relative Frobenius norm across all tensors. */
	readonly relative: number
	/** Holds the maximum elementwise absolute difference across all tensors. */
	readonly maximum: number
	/** Holds the count of tensors with `exact === true`. */
	readonly unchanged: number
	/** Holds the count of tensors with `exact === false`. */
	readonly changed: number
}

/**
 * Pairs one `AdapterInterface` with its scalar combination weight for `combineAdapters`.
 *
 * @example
 * ```ts
 * const entry: AdapterCombinationEntry = { adapter, weight: 0.5 }
 * ```
 */
export interface AdapterCombinationEntry {
	/** Holds the LoRA adapter to include in the combination. */
	readonly adapter: AdapterInterface
	/** Holds the finite scalar weight multiplying this adapter's delta. Default: `1`. */
	readonly weight?: number
}

/**
 * Configures multi-adapter combination through `combineAdapters`.
 *
 * @example
 * ```ts
 * const options: AdapterCombinationOptions = { alpha: 8, base: backbone.digest }
 * ```
 */
export interface AdapterCombinationOptions {
	/** Holds the positive finite LoRA alpha for the combined adapter. Default: first adapter's alpha. */
	readonly alpha?: number
	/** Holds an optional base model SHA-256 digest checked against every input adapter's base binding. */
	readonly base?: Digest
	/** Cancels the combination; rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Names the learning-rate decay schedule a `Finetuner` runs after optional linear warmup.
 *
 * @example
 * ```ts
 * const schedule: FinetunerSchedule = 'cosine'
 * ```
 */
export type FinetunerSchedule = 'cosine' | 'constant'

/**
 * Carries one supervised fine-tuning example: either rendered `prompt` text or chat `messages`
 * rendered through a template, its supervised `completion`, optional fold `group` and `label`, and
 * its checked local `provenance`.
 *
 * @remarks
 * Every row passes `checkRowProvenance` before step 1 so hosted-model markers are refused upfront.
 * Exactly one of `prompt` or `messages` must be supplied.
 *
 * @example
 * ```ts
 * const row: FinetuneRow = {
 * 	prompt: 'user: Check berth A.\nassistant: ',
 * 	completion: 'met',
 * 	group: 'subject-1',
 * 	provenance,
 * }
 * ```
 */
export interface FinetuneRow {
	/** Holds the rendered prompt text preceding the completion when `messages` is omitted. */
	readonly prompt?: string
	/** Holds optional conversation messages rendered into prompt text through the configured template. */
	readonly messages?: readonly Message[]
	/** Holds the supervised completion text scored by teacher-forced cross-entropy. */
	readonly completion: string
	/** Holds the optional rejected completion text paired against `completion` under preference optimization (`rejected !== completion` required when `preference` is active). */
	readonly rejected?: string
	/** Holds the optional group identifier kept together in one cross-validation fold. */
	readonly group?: string
	/** Holds the optional stratum label used for stratified fold assignment. */
	readonly label?: string
	/** Holds the checked local provenance record refusing hosted-model markers. */
	readonly provenance: RowProvenance
}

/**
 * Configures decoupled AdamW hyperparameters and learning-rate schedule for `Finetuner`.
 *
 * @example
 * ```ts
 * const optimizer: FinetunerOptimizerOptions = { rate: 1e-4, decay: 0.01, warmup: 2, schedule: 'cosine' }
 * ```
 */
export interface FinetunerOptimizerOptions {
	/** Holds the peak learning rate. Default: `FINETUNER_RATE`. */
	readonly rate?: number
	/** Holds the decoupled weight decay coefficient. Default: `FINETUNER_DECAY`. */
	readonly decay?: number
	/** Holds the first-moment decay rate (`beta1`). Default: `FINETUNER_FIRST`. */
	readonly first?: number
	/** Holds the second-moment decay rate (`beta2`). Default: `FINETUNER_SECOND`. */
	readonly second?: number
	/** Holds the denominator stability floor. Default: `FINETUNER_EPSILON`. */
	readonly epsilon?: number
	/** Holds the global L2 gradient norm clip ceiling (`0` disables clipping). Default: `FINETUNER_CLIP`. */
	readonly clip?: number
	/** Holds the number of linear warmup steps. Default: `FINETUNER_WARMUP`. */
	readonly warmup?: number
	/** Holds the post-warmup learning-rate schedule (`'cosine'` or `'constant'`). Default: `'cosine'`. */
	readonly schedule?: FinetunerSchedule
}

/**
 * Configures deterministic epoch, batch, segment, step, seed, and fold settings for `Finetuner`.
 *
 * @example
 * ```ts
 * const loop: FinetunerLoopOptions = { epochs: 2, batch: 2, segment: 64, seed: 7 }
 * ```
 */
export interface FinetunerLoopOptions {
	/** Holds the number of passes over the training rows when `steps` is omitted. Default: `FINETUNER_EPOCHS`. */
	readonly epochs?: number
	/** Holds the number of examples accumulated per optimizer step. Default: `FINETUNER_BATCH`. */
	readonly batch?: number
	/** Holds the activation-checkpoint segment width in tokens. Default: `BACKWARD_SEGMENT`. */
	readonly segment?: number
	/** Holds the maximum token length admitted for any prompt plus completion. Default: `2048`. */
	readonly limit?: number
	/** Holds an optional explicit optimizer step cap overriding `epochs * ceil(train / batch)`. */
	readonly steps?: number
	/** Holds the deterministic unsigned 32-bit seed for ordering and initialization. Default: `FINETUNER_SEED`. */
	readonly seed?: number
	/** Holds the zero-based held validation fold index when `folds` is supplied. Default: `0`. */
	readonly fold?: number
	/** Holds the optional stratified group-preserving fold count (`>= 2`). */
	readonly folds?: number
}

/**
 * Configures LoRA adapter rank, scaling numerator, targets, and layers for `Finetuner`.
 *
 * @example
 * ```ts
 * const adapter: FinetunerAdapterOptions = { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] }
 * ```
 */
export interface FinetunerAdapterOptions {
	/** Holds the positive integer LoRA rank. */
	readonly rank: number
	/** Holds the positive finite LoRA alpha scaling numerator. */
	readonly alpha: number
	/** Holds the optional subset of adapter target stems to train. */
	readonly targets?: readonly AdapterTarget[]
	/** Holds the optional 0-based decoder layer indexes to adapt. */
	readonly layers?: readonly number[]
}

/**
 * Configures static surgical or LISA rotating full-rank section retraining for `Finetuner`.
 *
 * @example
 * ```ts
 * const section: FinetunerSectionOptions = { blocks: 1, interval: 5, norms: true, format: 'BF16' }
 * ```
 */
export interface FinetunerSectionOptions {
	/** Holds the number of active blocks rotated per LISA interval. */
	readonly blocks?: number
	/** Holds the number of optimizer steps between LISA block rotations. */
	readonly interval?: number
	/** Holds the optional subset of section target stems to train. */
	readonly targets?: readonly SectionTarget[]
	/** Holds the optional 0-based decoder layer indexes for surgical or LISA selection. */
	readonly layers?: readonly number[]
	/** True to keep all RMSNorm gain vectors unfrozen across layers as persistent anchors. */
	readonly norms?: boolean
	/**
	 * Holds the storage format for inactive overlays and exported section GGUF. Default: `'F32'`.
	 * Setting `'BF16'` or `'Q8_0'` on a rotating section run explicitly opts out of `'F32'` master
	 * weights (used with `stochastic` / `seed`); keep `'F32'` for exact resumable training.
	 */
	readonly format?: SectionFormat
	/**
	 * If `true`, rounds rotated block overlays stochastically with a counter-seeded dither; if
	 * `false`, rounds them to nearest. Default: `false`.
	 */
	readonly stochastic?: boolean
	/** Holds the base seed of the stochastic overlay dither, an unsigned 32-bit integer. Default: `0`. */
	readonly seed?: number
}

/**
 * Configures periodic GGUF v3 checkpointing and exact resume for `Finetuner`.
 *
 * @example
 * ```ts
 * const checkpoint: FinetunerCheckpointOptions = { store, id: 'run-1', every: 5, resume: true }
 * ```
 */
export interface FinetunerCheckpointOptions {
	/** Holds the host checkpoint store used to save and load checkpoints. */
	readonly store: CheckpointStoreInterface
	/** Holds the validated checkpoint identifier written and resumed under. */
	readonly id: string
	/** Holds the positive integer step interval between checkpoint writes. */
	readonly every: number
	/** True to resume from an existing checkpoint under `id` if present in `store`. */
	readonly resume?: boolean
}

/**
 * Configures a cross-host `Finetuner` driving an `@orkestrel/infer` `BackwardInterface`.
 *
 * @example
 * ```ts
 * const options: FinetunerOptions = {
 * 	mode: 'adapter',
 * 	backward,
 * 	tokenizer,
 * 	architecture,
 * 	base,
 * 	rows,
 * 	adapter: { rank: 4, alpha: 8 },
 * }
 * ```
 */
export interface FinetunerOptions {
	/** Selects LoRA adapter fine-tuning or full-rank surgical/LISA section retraining. */
	readonly mode: CheckpointMode
	/** Holds the backward execution engine (CPU WASM SIMD or WebGPU). */
	readonly backward: BackwardInterface
	/** Holds the tokenizer encoding prompts and completions. */
	readonly tokenizer: TokenizerInterface
	/** Holds the base decoder architecture. */
	readonly architecture: Architecture
	/** Holds the 64-character lowercase SHA-256 digest of the frozen base file. */
	readonly base: Digest
	/** Holds the supervised fine-tuning rows. */
	readonly rows: readonly FinetuneRow[]
	/** Holds the optional chat template or Jinja source rendering `row.messages`. */
	readonly template?: ChatTemplateInterface | TemplateTreeInterface | TemplateDocument | string
	/** Holds optional decoupled AdamW optimizer settings. */
	readonly optimizer?: FinetunerOptimizerOptions
	/** Holds optional epoch, batch, segment, limit, step, seed, and fold settings. */
	readonly loop?: FinetunerLoopOptions
	/** Holds LoRA settings required when `mode === 'adapter'`. */
	readonly adapter?: FinetunerAdapterOptions
	/** Holds surgical or LISA settings required when `mode === 'section'`. */
	readonly section?: FinetunerSectionOptions
	/** Holds optional periodic GGUF checkpointing and resume settings. */
	readonly checkpoint?: FinetunerCheckpointOptions
	/** Holds optional reference-free preference loss configuration (`orpo` or `simpo`). */
	readonly preference?: FinetunerPreferenceOptions
	/** Holds optional allowed provenance SPDX licence identifiers enforced before step 1. */
	readonly licences?: readonly string[]
	/** Holds optional initial event listeners wired at construction. */
	readonly on?: EmitterHooks<FinetunerEventMap>
	/** Holds the optional emitter listener-error handler. */
	readonly error?: EmitterErrorHandler
}

/**
 * Carries a `Finetuner`'s validated options with every default resolved.
 *
 * @example
 * ```ts
 * resolveFinetunerSettings(options).optimizer.schedule // 'cosine'
 * ```
 */
export interface FinetunerSettings {
	/** Holds the active training mode (`'adapter'` or `'section'`). */
	readonly mode: CheckpointMode
	/** Holds the base model SHA-256 digest. */
	readonly base: Digest
	/** Holds the resolved decoupled AdamW settings. */
	readonly optimizer: {
		readonly rate: number
		readonly decay: number
		readonly first: number
		readonly second: number
		readonly epsilon: number
		readonly clip: number
		readonly warmup: number
		readonly schedule: FinetunerSchedule
	}
	/** Holds the resolved loop settings. */
	readonly loop: {
		readonly epochs: number
		readonly batch: number
		readonly segment: number
		readonly limit: number
		readonly steps?: number
		readonly seed: number
		readonly fold?: number
		readonly folds?: number
	}
	/** Holds the validated LoRA settings when `mode === 'adapter'`. */
	readonly adapter?: FinetunerAdapterOptions
	/** Holds the validated section settings when `mode === 'section'`. */
	readonly section?: FinetunerSectionOptions
	/** Holds the validated checkpoint settings when configured. */
	readonly checkpoint?: {
		readonly store: CheckpointStoreInterface
		readonly id: string
		readonly every: number
		readonly resume: boolean
	}
	/** Holds resolved preference optimization settings when configured. */
	readonly preference?: FinetunerPreferenceSettings
	/** Holds deduplicated allowed provenance SPDX licence identifiers when configured. */
	readonly licences?: readonly string[]
}

/**
 * Names one runtime boundary timing emitted by `Finetuner`.
 *
 * @example
 * ```ts
 * const name: TrainMetricName = 'update'
 * ```
 */
export type TrainMetricName = (typeof TRAIN_METRICS)[number]

/**
 * Carries the payload emitted when a `Finetuner` starts or resumes execution.
 *
 * @example
 * ```ts
 * const event: FinetunerStartEvent = { mode: 'adapter', step: 0, epoch: 0, resumed: false, total: 10 }
 * ```
 */
export interface FinetunerStartEvent {
	/** Holds the active training mode. */
	readonly mode: CheckpointMode
	/** Holds the starting completed optimizer step count. */
	readonly step: number
	/** Holds the starting completed epoch count. */
	readonly epoch: number
	/** True when execution resumed from a persisted checkpoint. */
	readonly resumed: boolean
	/** Holds the total target optimizer steps for the run. */
	readonly total: number
}

/**
 * Carries the metrics emitted after one completed optimizer step of `Finetuner`.
 *
 * @example
 * ```ts
 * const event: FinetunerStepEvent = { step: 1, epoch: 0, cursor: 1, loss: 2.1, tokens: 8, rate: 1e-4, norm: 0.4 }
 * ```
 */
export interface FinetunerStepEvent {
	/** Holds the 1-based completed optimizer step count. */
	readonly step: number
	/** Holds the completed epoch count after this step. */
	readonly epoch: number
	/** Holds the dataset cursor after this step. */
	readonly cursor: number
	/** Holds the token-weighted mean cross-entropy loss across the batch (chosen completion NLL when preference optimization is active). */
	readonly loss: number
	/** Holds the total target completion tokens scored in the batch (chosen completion tokens when preference optimization is active). */
	readonly tokens: number
	/** Holds the learning rate applied on this step. */
	readonly rate: number
	/** Holds the pre-clip global L2 gradient norm returned by the backward engine. */
	readonly norm: number
	/** Holds mean pairwise `PreferenceScale.loss` across the batch when preference optimization is active. */
	readonly preference?: number
	/** Holds the share of batch pairs where chosen mean NLL is strictly less than rejected mean NLL. */
	readonly wins?: number
}

/**
 * Carries the metrics emitted when `Finetuner` finishes one full pass over the training rows.
 *
 * @example
 * ```ts
 * const event: FinetunerEpochEvent = { epoch: 1, step: 4, loss: 1.5 }
 * ```
 */
export interface FinetunerEpochEvent {
	/** Holds the 1-based completed epoch count. */
	readonly epoch: number
	/** Holds the completed optimizer step count at epoch end. */
	readonly step: number
	/** Holds the token-weighted mean loss over steps in this epoch. */
	readonly loss: number
}

/**
 * Carries the payload emitted after `Finetuner` persists a GGUF v3 checkpoint.
 *
 * @example
 * ```ts
 * const event: FinetunerCheckpointEvent = { id: 'run-1', step: 5, epoch: 1, bytes: 4096 }
 * ```
 */
export interface FinetunerCheckpointEvent {
	/** Holds the persisted checkpoint identifier. */
	readonly id: string
	/** Holds the completed optimizer step recorded in the checkpoint. */
	readonly step: number
	/** Holds the completed epoch recorded in the checkpoint. */
	readonly epoch: number
	/** Holds the serialized GGUF v3 checkpoint byte length. */
	readonly bytes: number
}

/**
 * Carries per-example forward cross-entropy loss emitted during an optimizer batch when a `row` listener subscribes.
 *
 * @example
 * ```ts
 * const event: FinetunerRowEvent = { step: 1, index: 4, loss: 0.42, count: 18, group: 'chunk-0' }
 * ```
 */
export interface FinetunerRowEvent {
	/** Holds the 1-based optimizer step number that consumed the batch. */
	readonly step: number
	/** Holds the zero-based index of the example in `options.rows`. */
	readonly index: number
	/** Holds the mean cross-entropy loss returned for this example. */
	readonly loss: number
	/** Holds the scored completion token count returned for this example. */
	readonly count: number
	/** Holds the optional row stratum label copied from `row.label`. */
	readonly label?: string
	/** Holds the optional row group identifier copied from `row.group`. */
	readonly group?: string
}

/**
 * Maps each `Finetuner` lifecycle event name to its listener argument tuple.
 *
 * @example
 * ```ts
 * finetuner.emitter.on('step', (event) => console.log(event.loss))
 * ```
 */
export type FinetunerEventMap = {
	/** Emitted once when execution starts or resumes. */
	readonly start: readonly [event: FinetunerStartEvent]
	/** Emitted after each completed optimizer step. */
	readonly step: readonly [event: FinetunerStepEvent]
	/** Emitted for each example in an optimizer batch while a listener holds `row`. */
	readonly row: readonly [event: FinetunerRowEvent]
	/** Emitted after each completed epoch. */
	readonly epoch: readonly [event: FinetunerEpochEvent]
	/** Emitted after each persisted checkpoint. */
	readonly checkpoint: readonly [event: FinetunerCheckpointEvent]
	/** Emitted once after export completes. */
	readonly done: readonly [result: FinetunerResult]
	/** Emitted, while a listener holds it, with one boundary timing in milliseconds. */
	readonly metric: readonly [name: TrainMetricName, value: number]
}

/**
 * Carries the exported weights, serialized GGUF v3 bytes, counters, and step history returned by
 * `Finetuner.execute`.
 *
 * @example
 * ```ts
 * const result = await finetuner.execute()
 * result.step // 10
 * ```
 */
export interface FinetunerResult {
	/** Holds the active training mode (`'adapter'` or `'section'`). */
	readonly mode: CheckpointMode
	/** Holds the final completed optimizer step count. */
	readonly step: number
	/** Holds the final completed epoch count. */
	readonly epoch: number
	/** Holds the final dataset cursor. */
	readonly cursor: number
	/** Holds the final unsigned 32-bit generator state. */
	readonly rng: number
	/** Holds the SHA-256 digest of the admitted fine-tuning rows. */
	readonly dataset: Digest
	/** Holds the mean loss across all executed steps, or `0` when zero steps ran. */
	readonly loss: number
	/** Holds the per-step metrics recorded during this execution. */
	readonly history: readonly FinetunerStepEvent[]
	/** Holds the zero-based held validation row indexes when `loop.folds` is configured; empty otherwise. */
	readonly held: readonly number[]
	/** Holds the exported immutable LoRA adapter when `mode === 'adapter'`. */
	readonly adapter?: AdapterInterface
	/** Holds the exported immutable full-rank section patch when `mode === 'section'`. */
	readonly section?: SectionInterface
	/** Holds the serialized GGUF v3 adapter or section patch bytes. */
	readonly bytes: Uint8Array<ArrayBuffer>
}

/**
 * Drives cross-host LoRA adapter and surgical/LISA section fine-tuning over a `BackwardInterface`.
 *
 * @example
 * ```ts
 * const finetuner = createFinetuner(options)
 * const result = await finetuner.execute(signal)
 * ```
 */
export interface FinetunerInterface {
	/** Exposes the typed synchronous lifecycle event emitter. */
	readonly emitter: EmitterInterface<FinetunerEventMap>
	/**
	 * Executes the configured fine-tuning run, resuming from a checkpoint when requested, and
	 * returns the exported adapter or section patch.
	 *
	 * @param signal - Cancels the run cooperatively; rejects with the `ABORT` code
	 * @returns The exported weights, GGUF v3 bytes, counters, and step history
	 */
	execute(signal?: AbortSignal): Promise<FinetunerResult>
}

/**
 * Configures binding checks and cancellation when reading a GGUF v3 section patch through
 * `readSectionGGUF`.
 *
 * @example
 * ```ts
 * const options: SectionReadOptions = { architecture: backbone.architecture, base: backbone.digest }
 * ```
 */
export interface SectionReadOptions {
	/** Holds the optional base architecture verified against every patch entry through `checkSectionBinding`. */
	readonly architecture?: Architecture
	/** Holds the optional base file SHA-256 digest checked against `patch.base`. */
	readonly base?: Digest
	/** Cancels the read; rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Describes how one GGUF `SectionTarget` maps to its Hugging Face safetensors tensor suffix and
 * admitted decoder families.
 *
 * @example
 * ```ts
 * const spec: SectionTargetSpec = SECTION_SAFETENSORS_SPECS.ffn_down
 * spec.suffix // 'mlp.down_proj.weight'
 * ```
 */
export interface SectionTargetSpec {
	/** Holds the Hugging Face tensor suffix beneath the layer prefix or model root. */
	readonly suffix: string
	/** True when this target sits at the model root rather than inside a decoder layer. */
	readonly top: boolean
	/** Holds the decoder families that admit this target stem. */
	readonly families: readonly ArchitectureFamily[]
}

/**
 * Configures per-block and per-target empirical-Fisher sensitivity attribution through `traceSections`.
 *
 * @example
 * ```ts
 * const options: SectionTraceOptions = { backward, architecture, examples }
 * ```
 */
export interface SectionTraceOptions {
	/** Holds the backward engine evaluating exact gradients over frozen base weights. */
	readonly backward: BackwardInterface
	/** Holds the base decoder architecture. */
	readonly architecture: Architecture
	/** Holds the development `TokenSpan` rows whose gradients are averaged and attributed. */
	readonly examples: readonly TokenSpan[]
	/** Holds the optional 0-based decoder layer indexes to trace; defaults to all layers. */
	readonly layers?: readonly number[]
	/** Holds the optional subset of section target stems to trace. */
	readonly targets?: readonly SectionTarget[]
	/** True to include all RMSNorm gain targets across layers. */
	readonly norms?: boolean
	/** Holds the optional activation-checkpoint segment width in tokens. */
	readonly segment?: number
	/** Cancels the attribution pass; rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Carries one target tensor's uncancelled empirical-Fisher and mean-gradient sensitivity
 * attribution returned by `traceSections`.
 *
 * @remarks
 * `fisher` averages the per-example squared gradients, so opposite-polarity examples add rather than
 * cancel; `norm` measures the mean gradient, where they cancel. `coherence` is
 * `min(1, norm² / fisher)`: near `1` when the examples pull one way, near `0` when they cancel.
 *
 * @example
 * ```ts
 * const target: SectionTraceTarget = {
 * 	name: 'blk.0.ffn_down.weight',
 * 	layer: 0,
 * 	target: 'ffn_down',
 * 	elements: 96,
 * 	norm: 0.42,
 * 	rms: 0.043,
 * 	maximum: 0.12,
 * 	fisher: 0.25,
 * 	coherence: 0.7056,
 * }
 * ```
 */
export interface SectionTraceTarget {
	/** Holds the canonical GGUF tensor name. */
	readonly name: string
	/** Holds the 0-based decoder block index, or omitted for top-level targets. */
	readonly layer?: number
	/** Names the section target stem. */
	readonly target: SectionTarget
	/** Holds the total scalar element count of the tensor. */
	readonly elements: number
	/** Holds the L2 norm of the mean gradient across the traced examples. */
	readonly norm: number
	/** Holds the root-mean-square gradient magnitude `norm / sqrt(elements)`. */
	readonly rms: number
	/** Holds the maximum absolute elementwise mean-gradient magnitude. */
	readonly maximum: number
	/** Holds the empirical-Fisher trace: the mean over examples of each example's squared gradient. */
	readonly fisher: number
	/** Holds the gradient coherence `min(1, norm² / fisher)` in `[0, 1]`, or `0` when `fisher` is `0`. */
	readonly coherence: number
}

/**
 * Carries one decoder block's aggregated empirical-Fisher and mean-gradient sensitivity attribution
 * returned by `traceSections`.
 *
 * @example
 * ```ts
 * const block: SectionTraceBlock = {
 * 	layer: 1,
 * 	norm: 0.85,
 * 	rms: 0.05,
 * 	elements: 288,
 * 	fisher: 0.9,
 * 	coherence: 0.8028,
 * 	targets,
 * }
 * ```
 */
export interface SectionTraceBlock {
	/** Holds the 0-based decoder block index. */
	readonly layer: number
	/** Holds the combined L2 mean-gradient norm across all traced targets in this block. */
	readonly norm: number
	/** Holds the root-mean-square gradient magnitude across all traced elements in this block. */
	readonly rms: number
	/** Holds the total traced element count in this block. */
	readonly elements: number
	/** Holds the summed empirical-Fisher trace across all traced targets in this block. */
	readonly fisher: number
	/** Holds the block gradient coherence `min(1, norm² / fisher)`, or `0` when `fisher` is `0`. */
	readonly coherence: number
	/** Holds this block's traced targets ranked by descending empirical-Fisher trace. */
	readonly targets: readonly SectionTraceTarget[]
}

/**
 * Carries the ranked per-block and per-target empirical-Fisher attributions returned by
 * `traceSections`.
 *
 * @example
 * ```ts
 * const trace = await traceSections({ backward, architecture, examples })
 * trace.blocks[0]?.layer // highest-Fisher decoder block
 * ```
 */
export interface SectionTraceResult {
	/** Holds the token-weighted mean cross-entropy loss across all traced examples. */
	readonly loss: number
	/** Holds the total scored target tokens across all traced examples. */
	readonly tokens: number
	/** Holds the global L2 mean-gradient norm across all traced targets. */
	readonly total: number
	/** Holds the global empirical-Fisher trace across all traced targets. */
	readonly fisher: number
	/** Holds the global gradient coherence `min(1, total² / fisher)`, or `0` when `fisher` is `0`. */
	readonly coherence: number
	/** Holds decoder blocks ranked by descending empirical-Fisher trace to guide surgical selection. */
	readonly blocks: readonly SectionTraceBlock[]
	/** Holds every traced target tensor ranked by descending empirical-Fisher trace. */
	readonly targets: readonly SectionTraceTarget[]
}

/**
 * Carries the pooled execution resources leased to each job in `createTrainQueue`.
 *
 * @example
 * ```ts
 * const resource: TrainQueueResource = { backbone, backward }
 * ```
 */
export interface TrainQueueResource {
	/** Holds the optional pooled backbone for tracing and calibration jobs. */
	readonly backbone?: BackboneInterface
	/** Holds the optional pooled backward engine for fine-tuning and section attribution jobs. */
	readonly backward?: BackwardInterface
}

/**
 * Requests one fine-tuning run through `createTrainQueue` using the leased `backward` resource.
 *
 * @example
 * ```ts
 * const job: TrainQueueFinetuneJob = { job: 'finetune', options }
 * ```
 */
export interface TrainQueueFinetuneJob {
	/** Selects fine-tuning execution. */
	readonly job: 'finetune'
	/** Holds the `FinetunerOptions` excluding the pooled `backward` engine. */
	readonly options: Omit<FinetunerOptions, 'backward'>
	/** Optional caller abort signal combined with the queue attempt signal. */
	readonly signal?: AbortSignal
}

/**
 * Requests one held-fold adapter scale calibration sweep through `createTrainQueue`.
 *
 * @example
 * ```ts
 * const job: TrainQueueCalibrateJob = { job: 'calibrate', options }
 * ```
 */
export interface TrainQueueCalibrateJob {
	/** Selects adapter calibration execution. */
	readonly job: 'calibrate'
	/** Holds the `AdapterCalibrationOptions` passed to `calibrateAdapter`. */
	readonly options: AdapterCalibrationOptions
	/** Optional caller abort signal combined with the queue attempt signal. */
	readonly signal?: AbortSignal
}

/**
 * Requests one per-token `traceHead` attribution through `createTrainQueue`.
 *
 * @example
 * ```ts
 * const job: TrainQueueTraceJob = { job: 'trace', options: { record, weights, state } }
 * ```
 */
export interface TrainQueueTraceJob {
	/** Selects head attribution execution. */
	readonly job: 'trace'
	/** Holds the `HeadTraceOptions`, defaulting `backbone` to the leased pooled backbone. */
	readonly options: Omit<HeadTraceOptions, 'backbone' | 'signal'> & {
		readonly backbone?: BackboneInterface
	}
	/** Optional caller abort signal combined with the queue attempt signal. */
	readonly signal?: AbortSignal
}

/**
 * Requests one `traceSections` empirical-Fisher sensitivity attribution through `createTrainQueue`.
 *
 * @example
 * ```ts
 * const job: TrainQueueSectionsJob = { job: 'sections', options: { architecture, examples } }
 * ```
 */
export interface TrainQueueSectionsJob {
	/** Selects section empirical-Fisher sensitivity attribution execution. */
	readonly job: 'sections'
	/** Holds the `SectionTraceOptions` excluding the pooled `backward` engine. */
	readonly options: Omit<SectionTraceOptions, 'backward' | 'signal'>
	/** Optional caller abort signal combined with the queue attempt signal. */
	readonly signal?: AbortSignal
}

/**
 * Requests one GGUF v3 checkpoint serialization and optional store write through `createTrainQueue`.
 *
 * @example
 * ```ts
 * const job: TrainQueueCheckpointJob = { job: 'checkpoint', id: 'step-5', checkpoint, store }
 * ```
 */
export interface TrainQueueCheckpointJob {
	/** Selects checkpoint export execution. */
	readonly job: 'checkpoint'
	/** Holds the validated checkpoint identifier. */
	readonly id: string
	/** Holds the checkpoint payload serialized through `buildCheckpointGGUF`. */
	readonly checkpoint: Checkpoint
	/** Holds an optional checkpoint store to persist the serialized bytes into. */
	readonly store?: CheckpointStoreInterface
	/** Optional caller abort signal combined with the queue attempt signal. */
	readonly signal?: AbortSignal
}

/**
 * Requests one streaming GGUF merge through `createTrainQueue`.
 *
 * @example
 * ```ts
 * const job: TrainQueueMergeGGUFJob = { job: 'mergeGGUF', options: { source, adapter, format: 'Q8_0' } }
 * ```
 */
export interface TrainQueueMergeGGUFJob {
	/** Selects streaming GGUF merge execution. */
	readonly job: 'mergeGGUF'
	/** Holds the `MergeGGUFOptions` forwarded to `mergeGGUF`. */
	readonly options: MergeGGUFOptions
	/** Holds an optional `ByteSinkInterface` receiving streamed chunks instead of buffering bytes. */
	readonly sink?: ByteSinkInterface
	/** Optional caller abort signal combined with the queue attempt signal. */
	readonly signal?: AbortSignal
}

/**
 * Requests one streaming safetensors merge through `createTrainQueue`.
 *
 * @example
 * ```ts
 * const job: TrainQueueMergeSafetensorsJob = { job: 'mergeSafetensors', options: { source, adapter, architecture } }
 * ```
 */
export interface TrainQueueMergeSafetensorsJob {
	/** Selects streaming safetensors merge execution. */
	readonly job: 'mergeSafetensors'
	/** Holds the `MergeSafetensorsOptions` forwarded to `mergeSafetensors`. */
	readonly options: MergeSafetensorsOptions
	/** Holds an optional `ByteSinkInterface` receiving streamed chunks instead of buffering bytes. */
	readonly sink?: ByteSinkInterface
	/** Optional caller abort signal combined with the queue attempt signal. */
	readonly signal?: AbortSignal
}

/**
 * Discriminates every background training job accepted by `createTrainQueue`.
 *
 * @example
 * ```ts
 * const job: TrainQueueJob = { job: 'calibrate', options }
 * ```
 */
export type TrainQueueJob =
	| TrainQueueFinetuneJob
	| TrainQueueCalibrateJob
	| TrainQueueTraceJob
	| TrainQueueSectionsJob
	| TrainQueueCheckpointJob
	| TrainQueueMergeGGUFJob
	| TrainQueueMergeSafetensorsJob

/**
 * Carries the result of a `TrainQueueFinetuneJob`.
 *
 * @example
 * ```ts
 * const out: TrainQueueFinetuneResult = { job: 'finetune', result }
 * ```
 */
export interface TrainQueueFinetuneResult {
	/** Identifies the completed fine-tuning job. */
	readonly job: 'finetune'
	/** Holds the `FinetunerResult` returned by `Finetuner.execute`. */
	readonly result: FinetunerResult
}

/**
 * Carries the result of a `TrainQueueCalibrateJob`.
 *
 * @example
 * ```ts
 * const out: TrainQueueCalibrateResult = { job: 'calibrate', result }
 * ```
 */
export interface TrainQueueCalibrateResult {
	/** Identifies the completed calibration job. */
	readonly job: 'calibrate'
	/** Holds the `AdapterCalibrationResult` returned by `calibrateAdapter`. */
	readonly result: AdapterCalibrationResult
}

/**
 * Carries the result of a `TrainQueueTraceJob`.
 *
 * @example
 * ```ts
 * const out: TrainQueueTraceResult = { job: 'trace', result }
 * ```
 */
export interface TrainQueueTraceResult {
	/** Identifies the completed head attribution job. */
	readonly job: 'trace'
	/** Holds the `HeadTraceResult` returned by `traceHead`. */
	readonly result: HeadTraceResult
}

/**
 * Carries the result of a `TrainQueueSectionsJob`.
 *
 * @example
 * ```ts
 * const out: TrainQueueSectionsResult = { job: 'sections', result }
 * ```
 */
export interface TrainQueueSectionsResult {
	/** Identifies the completed section attribution job. */
	readonly job: 'sections'
	/** Holds the `SectionTraceResult` returned by `traceSections`. */
	readonly result: SectionTraceResult
}

/**
 * Carries the result of a `TrainQueueCheckpointJob`.
 *
 * @example
 * ```ts
 * const out: TrainQueueCheckpointResult = { job: 'checkpoint', id: 'step-5', bytes }
 * ```
 */
export interface TrainQueueCheckpointResult {
	/** Identifies the completed checkpoint export job. */
	readonly job: 'checkpoint'
	/** Holds the exported checkpoint identifier. */
	readonly id: string
	/** Holds the serialized GGUF v3 checkpoint bytes. */
	readonly bytes: Uint8Array<ArrayBuffer>
}

/**
 * Carries the result of a `TrainQueueMergeGGUFJob` or `TrainQueueMergeSafetensorsJob`.
 *
 * @example
 * ```ts
 * const out: TrainQueueMergeResult = { job: 'mergeGGUF', bytes }
 * ```
 */
export interface TrainQueueMergeResult {
	/** Identifies the completed streaming merge job. */
	readonly job: 'mergeGGUF' | 'mergeSafetensors'
	/** Holds the collected merged bytes, or an empty `Uint8Array` when streamed to a `sink`. */
	readonly bytes: Uint8Array<ArrayBuffer>
}

/**
 * Discriminates every result returned by `createTrainQueue`.
 *
 * @example
 * ```ts
 * const out: TrainQueueResult = await queue.enqueue(job)
 * ```
 */
export type TrainQueueResult =
	| TrainQueueFinetuneResult
	| TrainQueueCalibrateResult
	| TrainQueueTraceResult
	| TrainQueueSectionsResult
	| TrainQueueCheckpointResult
	| TrainQueueMergeResult

/**
 * Configures `createTrainQueue`, composing `@orkestrel/worker`'s `createWorker` over pooled
 * `{ backbone, backward }` training resources.
 *
 * @example
 * ```ts
 * const options: TrainQueueOptions = {
 * 	pool: { create: async () => ({ backbone, backward }), destroy: async (r) => { await r.backward?.destroy() } },
 * 	concurrency: 1,
 * }
 * ```
 */
export interface TrainQueueOptions {
	/** Holds the resource pool options forwarded to `@orkestrel/worker`. */
	readonly pool: Omit<PoolOptions<TrainQueueResource>, 'capacity'> & {
		readonly capacity?: never
	}
	/** Holds the maximum concurrent jobs in flight. Default: `1`. */
	readonly concurrency?: number
	/** Holds the default extra attempts per job on failure. Default: `0`. */
	readonly retries?: number
	/** Holds the per-attempt timeout in milliseconds (`0` disables the deadline). */
	readonly timeout?: number
	/** Holds an optional durable queue store forwarded to `@orkestrel/worker`. */
	readonly store?: QueueStoreInterface<TrainQueueJob>
	/** Holds optional initial queue lifecycle listeners. */
	readonly on?: EmitterHooks<QueueEventMap<TrainQueueResult>>
	/** Holds the optional queue emitter listener-error handler. */
	readonly error?: EmitterErrorHandler
}

/**
 * Carries one supervised fine-tuning row prior to provenance admission, where `provenance` can be
 * supplied inline or paired from a sidecar ledger.
 *
 * @example
 * ```ts
 * const row: ProvenanceRow = {
 * 	prompt: 'user: Compute margin.\nassistant: ',
 * 	completion: '12.5%',
 * 	group: 'filing-1',
 * }
 * ```
 */
export interface ProvenanceRow {
	/** Holds the rendered prompt text when `messages` is omitted. */
	readonly prompt?: string
	/** Holds optional conversation messages rendered into prompt text when `prompt` is omitted. */
	readonly messages?: readonly Message[]
	/** Holds the supervised completion text. */
	readonly completion: string
	/** Holds the optional group identifier kept together across folds and deduplication. */
	readonly group?: string
	/** Holds the optional stratum label used for stratified fold assignment. */
	readonly label?: string
	/** Holds an optional inline provenance record verified beside any sidecar entry. */
	readonly provenance?: RowProvenance
}

/**
 * Pairs one zero-based row index with its verified local provenance metadata in a sidecar ledger.
 *
 * @example
 * ```ts
 * const entry: ProvenanceEntry = { index: 0, provenance }
 * ```
 */
export interface ProvenanceEntry {
	/** Holds the zero-based row index paired with `provenance`. */
	readonly index: number
	/** Holds the provenance metadata verified for the row at `index`. */
	readonly provenance: RowProvenance
}

/**
 * Carries fine-tuning rows admitted after sidecar provenance pairing and `checkRowProvenance`
 * verification.
 *
 * @example
 * ```ts
 * const admitted: ProvenanceResult = admitProvenanceRows(rows, ledger)
 * admitted.rows.length === admitted.paired + admitted.inline // true
 * ```
 */
export interface ProvenanceResult {
	/** Holds the admitted fine-tuning rows carrying verified provenance, in input order. */
	readonly rows: readonly FinetuneRow[]
	/** Holds the count of rows paired from the sidecar ledger. */
	readonly paired: number
	/** Holds the count of rows admitted from inline provenance alone. */
	readonly inline: number
	/** Holds the sorted distinct provenance source identifiers across admitted rows. */
	readonly sources: readonly string[]
}

/**
 * Configures seeded word-shingle MinHash signature generation.
 *
 * @remarks
 * `shingle` sets the contiguous normalized word window width, `permutations` sets the signature
 * length, and `seed` pins the deterministic hash permutation stream.
 *
 * @example
 * ```ts
 * const options: MinHashOptions = { shingle: 5, permutations: 64, seed: 0 }
 * ```
 */
export interface MinHashOptions {
	/** Holds the number of contiguous normalized words per shingle. Default: `MINHASH_SHINGLE`. */
	readonly shingle?: number
	/** Holds the number of hash permutations in each signature. Default: `MINHASH_PERMUTATIONS`. */
	readonly permutations?: number
	/** Holds the unsigned 32-bit deterministic seed for hash permutations. Default: `MINHASH_SEED`. */
	readonly seed?: number
}

/**
 * Names why a fine-tuning row was dropped during exact and MinHash near-duplicate filtering.
 *
 * @example
 * ```ts
 * const reason: DeduplicateReason = 'near'
 * ```
 */
export type DeduplicateReason = 'exact' | 'near' | 'group'

/**
 * Configures exact and seeded MinHash/LSH near-duplicate filtering over fine-tuning rows.
 *
 * @remarks
 * `signature` configures word-shingle MinHash generation. `bands` must divide
 * `signature.permutations` evenly so each locality-sensitive hashing band reads equal signature
 * rows. `threshold` sets the minimum Jaccard similarity treated as a near-duplicate. `atomic`
 * drops an entire colliding later group together rather than splitting group rows.
 *
 * @example
 * ```ts
 * const options: DeduplicateOptions = {
 * 	signature: { shingle: 5, permutations: 64, seed: 0 },
 * 	bands: 16,
 * 	threshold: 0.8,
 * 	atomic: true,
 * }
 * ```
 */
export interface DeduplicateOptions {
	/** Holds MinHash signature settings (`shingle`, `permutations`, and `seed`). */
	readonly signature?: MinHashOptions
	/** Holds the locality-sensitive hashing band count dividing `permutations`. Default: `MINHASH_BANDS`. */
	readonly bands?: number
	/** Holds the minimum Jaccard similarity in `(0, 1]` treated as a near-duplicate. Default: `MINHASH_THRESHOLD`. */
	readonly threshold?: number
	/** If `true`, drops an entire later group on any cross-group collision; if `false`, drops colliding rows alone. Default: `true`. */
	readonly atomic?: boolean
}

/**
 * Carries the witness record for one row dropped by `deduplicateFinetuneRows`.
 *
 * @example
 * ```ts
 * const drop: DeduplicateDrop = { index: 2, match: 0, reason: 'near', similarity: 0.85 }
 * ```
 */
export interface DeduplicateDrop {
	/** Holds the zero-based input index of the dropped row. */
	readonly index: number
	/** Holds the zero-based input index of the earlier kept row that matched this row or its group. */
	readonly match: number
	/** Names why the row was dropped (`'exact'`, `'near'`, or `'group'`). */
	readonly reason: DeduplicateReason
	/** Holds the verified shingle Jaccard similarity in `[0, 1]` of the triggering collision. */
	readonly similarity: number
}

/**
 * Carries the deduplicated fine-tuning rows, kept indexes, drop witnesses, and drop counts
 * returned by `deduplicateFinetuneRows`.
 *
 * @example
 * ```ts
 * const dedup = deduplicateFinetuneRows(rows)
 * dedup.kept.length + dedup.dropped.length === rows.length // true
 * ```
 */
export interface DeduplicateResult {
	/** Holds the kept fine-tuning rows in original input order. */
	readonly rows: readonly FinetuneRow[]
	/** Holds the ascending zero-based input indexes of every kept row. */
	readonly kept: readonly number[]
	/** Holds structured witness records for every dropped row, ordered by ascending `index`. */
	readonly dropped: readonly DeduplicateDrop[]
	/** Holds the count of rows dropped as exact canonical duplicates. */
	readonly exact: number
	/** Holds the count of rows dropped as MinHash/LSH near-duplicates. */
	readonly near: number
	/** Holds the count of sibling rows dropped to preserve group atomicity. */
	readonly grouped: number
}

/**
 * Carries one exact contiguous normalized word-window overlap witness between a candidate text and
 * a sealed text.
 *
 * @example
 * ```ts
 * const witness: SealedOverlapMatch = { candidate: 0, sealed: 1, offset: 0, shingle: 'a b c' }
 * ```
 */
export interface SealedOverlapMatch {
	/** Holds the zero-based index of the candidate text carrying the overlapping window. */
	readonly candidate: number
	/** Holds the zero-based index of the first sealed text sharing the window. */
	readonly sealed: number
	/** Holds the zero-based word offset of the match inside the normalized candidate text. */
	readonly offset: number
	/** Holds the normalized contiguous word-window witness shared by both texts. */
	readonly shingle: string
}

/**
 * Carries the structured findings returned by `scanSealedOverlap` without throwing on overlap.
 *
 * @example
 * ```ts
 * const report: SealedOverlapResult = scanSealedOverlap(candidates, sealed, 13)
 * report.clean // true
 * ```
 */
export interface SealedOverlapResult {
	/** True if zero candidates overlap any sealed text; false otherwise. */
	readonly clean: boolean
	/** Holds the contiguous word window length checked. */
	readonly window: number
	/** Holds the count of candidate texts scanned. */
	readonly scanned: number
	/** Holds the count of sealed texts indexed. */
	readonly indexed: number
	/** Holds the ascending distinct candidate indexes that overlapped at least one sealed text. */
	readonly flagged: readonly number[]
	/** Holds structured witness matches ordered by candidate index, then word offset. */
	readonly matches: readonly SealedOverlapMatch[]
}

/**
 * Configures cluster-aware paired bootstrap confidence intervals and seeded label-shuffle null
 * controls in `computePairedBootstrap`.
 *
 * @example
 * ```ts
 * const options: BootstrapOptions = { groups, resamples: 1000, confidence: 0.95, seed: 0 }
 * ```
 */
export interface BootstrapOptions {
	/** Holds optional cluster identifiers aligned with each observation so resamples draw whole groups. */
	readonly groups?: ReadonlyArray<string | undefined>
	/** Holds the positive integer number of bootstrap resamples. Default: `BOOTSTRAP_RESAMPLES`. */
	readonly resamples?: number
	/** Holds the two-sided confidence level strictly inside `(0, 1)`. Default: `BOOTSTRAP_CONFIDENCE`. */
	readonly confidence?: number
	/** Holds the unsigned 32-bit deterministic seed for resampling and null permutation. Default: `BOOTSTRAP_SEED`. */
	readonly seed?: number
	/** Holds the positive integer number of cluster sign-flip null permutations. Default: `BOOTSTRAP_PERMUTATIONS`. */
	readonly permutations?: number
}

/**
 * Carries the percentile confidence interval bounds and confidence level of a paired bootstrap.
 *
 * @example
 * ```ts
 * const interval: BootstrapInterval = { lower: 0.05, upper: 0.25, level: 0.95 }
 * ```
 */
export interface BootstrapInterval {
	/** Holds the lower confidence bound of the paired mean delta. */
	readonly lower: number
	/** Holds the upper confidence bound of the paired mean delta. */
	readonly upper: number
	/** Holds the two-sided confidence level in `(0, 1)` used to form the bounds. */
	readonly level: number
}

/**
 * Carries one seeded paired label-shuffle null control reading produced alongside a paired
 * bootstrap.
 *
 * @example
 * ```ts
 * const control: BootstrapControl = { delta: 0.01, probability: 0.62, seed: 2654435769 }
 * ```
 */
export interface BootstrapControl {
	/** Holds the mean paired delta under one seeded cluster label-shuffle null draw. */
	readonly delta: number
	/** Holds the two-sided permutation probability of that null draw against the null distribution. */
	readonly probability: number
	/** Holds the deterministic unsigned 32-bit seed used for the null control draw. */
	readonly seed: number
}

/**
 * Carries the paired mean delta, confidence interval, two-sided null probability, and seeded
 * label-shuffle control returned by `computePairedBootstrap`.
 *
 * @example
 * ```ts
 * const report: BootstrapResult = computePairedBootstrap([0, 0, 1, 0], [1, 1, 1, 1])
 * report.delta // 0.75
 * ```
 */
export interface BootstrapResult {
	/** Holds the observed mean paired delta (`candidate - baseline`). */
	readonly delta: number
	/** Holds the observed baseline mean score. */
	readonly baseline: number
	/** Holds the observed candidate mean score. */
	readonly candidate: number
	/** Holds the bootstrap standard error of the paired delta across resamples. */
	readonly error: number
	/** Holds the percentile confidence interval for `delta`. */
	readonly interval: BootstrapInterval
	/** Holds the two-sided cluster sign-flip probability testing a zero paired delta. */
	readonly probability: number
	/** Holds the total count of paired observations compared. */
	readonly observations: number
	/** Holds the count of resampling clusters (equals `observations` when ungrouped). */
	readonly clusters: number
	/** Holds the seeded paired label-shuffle null control reading. */
	readonly control: BootstrapControl
}

/**
 * Carries one prompt row sampled during checked self-correction.
 *
 * @example
 * ```ts
 * const prompt: CorrectionPrompt = { prompt: 'user: Add 2 and 3.\nassistant: ', group: 'case-1' }
 * ```
 */
export interface CorrectionPrompt {
	/** Holds the rendered prompt text when `messages` is omitted. */
	readonly prompt?: string
	/** Holds optional conversation messages when `prompt` is omitted. */
	readonly messages?: readonly Message[]
	/** Holds the optional group identifier preserved on admitted correction rows. */
	readonly group?: string
	/** Holds the optional stratum label preserved on admitted correction rows. */
	readonly label?: string
}

/**
 * Carries one sampled completion candidate paired with its prompt index and optional provenance.
 *
 * @example
 * ```ts
 * const candidate: CorrectionCandidate = { index: 0, completion: '5' }
 * ```
 */
export interface CorrectionCandidate {
	/** Holds the zero-based index of the prompt row inside `prompts`. */
	readonly index: number
	/** Holds the sampled completion text for that prompt. */
	readonly completion: string
	/** Holds an optional checked provenance override replacing the round default provenance. */
	readonly provenance?: RowProvenance
}

/**
 * Carries one refitted model paired with the pinned base model digest it was fitted from.
 *
 * @typeParam TModel - The domain model handle returned by the caller's fit callback
 *
 * @example
 * ```ts
 * const fit: CorrectionFit<string> = { model: 'adapter-r1', base: '0'.repeat(64) }
 * ```
 */
export interface CorrectionFit<TModel = unknown> {
	/** Holds the fitted model handle produced from the pinned base. */
	readonly model: TModel
	/** Holds the SHA-256 digest of the frozen base model fitted from; must match `options.base`. */
	readonly base: Digest
}

/**
 * Configures the keep-set regression gate (`countFlips` and `advanceFlipWager`) for checked
 * self-correction.
 *
 * @typeParam TModel - The domain model handle evaluated on the keep-set
 * @typeParam TLabel - The label type compared with strict equality
 *
 * @example
 * ```ts
 * const keep: CorrectionKeep<string> = {
 * 	expected: ['met', 'unmet'],
 * 	predict: () => ['met', 'unmet'],
 * }
 * ```
 */
export interface CorrectionKeep<TModel = unknown, TLabel = string> {
	/** Holds the expected labels for every keep-set row. */
	readonly expected: readonly TLabel[]
	/** Holds optional baseline keep-set predictions; predicted from `initial` when omitted. */
	readonly baseline?: readonly TLabel[]
	/** Holds optional anytime flip-wager settings (`alpha` defaults to `FLIP_WAGER_ALPHA`, `0.05`). */
	readonly wager?: FlipWagerOptions
	/** Holds an optional maximum count of negative flips tolerated on the keep-set. */
	readonly limit?: number
	/** Predicts keep-set labels for a model in keep-set row order. */
	readonly predict: (
		model: TModel,
		round: number,
		signal?: AbortSignal,
	) => Promise<readonly TLabel[]> | readonly TLabel[]
}

/**
 * Configures the unseen evaluation slice gate for checked self-correction.
 *
 * @typeParam TModel - The domain model handle scored on the unseen slice
 *
 * @example
 * ```ts
 * const unseen: CorrectionUnseen<string> = { score: () => 0.9 }
 * ```
 */
export interface CorrectionUnseen<TModel = unknown> {
	/** Holds an optional baseline unseen score; evaluated on `initial` at round `0` when omitted. */
	readonly baseline?: number
	/** Holds an optional minimum score gain required over the active model; omits for strict gain. */
	readonly margin?: number
	/** Evaluates a model on the round's unseen slice and returns a finite score to maximize. */
	readonly score: (model: TModel, round: number, signal?: AbortSignal) => Promise<number> | number
}

/**
 * Names why a checked self-correction round was rejected.
 *
 * @example
 * ```ts
 * const reason: CorrectionReason = 'wager'
 * ```
 */
export type CorrectionReason = 'empty' | 'wager' | 'flips' | 'unseen'

/**
 * Carries one round's audit record from `executeCheckedCorrection`.
 *
 * @typeParam TModel - The domain model handle produced in accepted or evaluated rounds
 * @typeParam TRecipe - Optional deterministic recipe configuration type when `recipes` is supplied
 *
 * @example
 * ```ts
 * const round: CorrectionRound<string> = {
 * 	round: 1,
 * 	accepted: false,
 * 	reason: 'empty',
 * 	base: '0'.repeat(64),
 * 	sampled: 2,
 * 	admitted: 0,
 * 	total: 4,
 * }
 * ```
 */
export interface CorrectionRound<TModel = unknown, TRecipe = undefined> {
	/** Holds the 1-based round number. */
	readonly round: number
	/** True if the round passed every gate and replaced the active model; false otherwise. */
	readonly accepted: boolean
	/** Names the rejecting gate when `accepted` is `false`; omitted when accepted. */
	readonly reason?: CorrectionReason
	/** Holds the SHA-256 digest of the pinned base model refitted from. */
	readonly base: Digest
	/** Holds the count of candidates sampled in this round. */
	readonly sampled: number
	/** Holds the count of checked candidates admitted into this round's training merge after any `balance` and `ratio` caps. */
	readonly admitted: number
	/** Holds the total merged training rows (anchors plus cumulative checked rows) for this round. */
	readonly total: number
	/** Holds the count of recipe attempts evaluated in this round when `recipes` is supplied; omitted when `recipes` is absent or `reason === 'empty'`. */
	readonly attempts?: number
	/** Holds the accepted recipe when `accepted` is `true`, or final tried recipe when `accepted` is `false`; omitted when `recipes` is absent or `reason === 'empty'`. */
	readonly recipe?: TRecipe
	/** Holds the keep-set `countFlips` comparison against the initial baseline, omitted when `reason === 'empty'`. */
	readonly flips?: FlipCountResult
	/** Holds the keep-set `advanceFlipWager` state reached in this round, omitted when `reason === 'empty'`. */
	readonly wager?: FlipWager
	/** Holds the unseen evaluation score achieved in this round, omitted when `reason === 'empty'`. */
	readonly score?: number
	/** Holds the score change `score - previous` on the unseen slice, omitted when `reason === 'empty'`. */
	readonly delta?: number
	/** Holds the fitted model for this round, omitted when `reason === 'empty'`. */
	readonly model?: TModel
}

/**
 * Configures multi-round checked self-correction executed by `executeCheckedCorrection`.
 *
 * @typeParam TModel - The domain model handle produced by fitting from the pinned base
 * @typeParam TLabel - The label type compared on the keep-set
 * @typeParam TRecipe - Optional deterministic recipe configuration type when `recipes` is supplied
 *
 * @example
 * ```ts
 * const options: CorrectionOptions<string> = {
 * 	base: '0'.repeat(64),
 * 	initial: 'base',
 * 	anchors,
 * 	prompts,
 * 	provenance,
 * 	rounds: 2,
 * 	sample,
 * 	check,
 * 	fit,
 * 	keep,
 * 	unseen,
 * }
 * ```
 */
export interface CorrectionOptions<TModel = unknown, TLabel = string, TRecipe = undefined> {
	/** Holds the pinned 64-character SHA-256 digest of the frozen base model refitted every round. */
	readonly base: Digest
	/** Holds the initial baseline model used to sample round 1 and establish baseline readings. */
	readonly initial: TModel
	/** Holds the anchor fine-tuning rows retained in every round's merged training set. */
	readonly anchors: readonly FinetuneRow[]
	/** Holds the prompts sampled for candidate completions in each round. */
	readonly prompts: readonly CorrectionPrompt[]
	/** Holds the checked local provenance attached to admitted candidate completions. */
	readonly provenance: RowProvenance
	/** Holds the positive integer number of self-correction rounds to execute. */
	readonly rounds: number
	/** Holds the unsigned 32-bit deterministic seed for keep-set wager ordering. Default: `CORRECTION_SEED`. */
	readonly seed?: number
	/** When true, caps each round's labelled admitted rows to the smallest present label count (or zero when only one label is admitted beside multi-label anchors); unlabeled rows pass unchanged. Default: `false`. */
	readonly balance?: boolean
	/** Holds the minimum real-anchor share in `(0, 1]` enforced across cumulative merged rows; requires non-empty `anchors`. */
	readonly ratio?: number
	/** Holds ordered deterministic fallback recipes tried in turn per round until one clears every keep and unseen gate; refuses an empty array. */
	readonly recipes?: readonly TRecipe[]
	/** Samples candidate completions from the active model for one round. */
	readonly sample: (
		model: TModel,
		prompts: readonly CorrectionPrompt[],
		round: number,
		signal?: AbortSignal,
	) => Promise<readonly CorrectionCandidate[]> | readonly CorrectionCandidate[]
	/** Checks whether a sampled candidate is verified and eligible to merge with anchors. */
	readonly check: (
		candidate: CorrectionCandidate,
		prompt: CorrectionPrompt,
		round: number,
		signal?: AbortSignal,
	) => Promise<boolean> | boolean
	/** Fits a fresh model from the pinned `base` over the merged anchor and checked rows. */
	readonly fit: (
		rows: readonly FinetuneRow[],
		base: Digest,
		round: number,
		signal?: AbortSignal,
		recipe?: TRecipe,
	) => Promise<CorrectionFit<TModel>> | CorrectionFit<TModel>
	/** Configures the keep-set regression gate (`countFlips` and `advanceFlipWager`). */
	readonly keep: CorrectionKeep<TModel, TLabel>
	/** Configures the unseen evaluation slice gate. */
	readonly unseen: CorrectionUnseen<TModel>
	/** Cancels execution cooperatively between stages and rounds; rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Carries the final accepted model, cumulative admitted rows, scores, and per-round audit trail
 * returned by `executeCheckedCorrection`.
 *
 * @typeParam TModel - The domain model handle returned by fitting from the pinned base
 * @typeParam TRecipe - Optional deterministic recipe configuration type when `recipes` is supplied
 *
 * @example
 * ```ts
 * const result: CorrectionResult<string> = await executeCheckedCorrection(options)
 * result.base === options.base // true
 * ```
 */
export interface CorrectionResult<TModel = unknown, TRecipe = undefined> {
	/** Holds the final accepted model, or `initial` when zero rounds were accepted. */
	readonly model: TModel
	/** Holds the pinned base model SHA-256 digest verified on every fitted round. */
	readonly base: Digest
	/** Holds the unseen evaluation score of `initial` before round 1. */
	readonly baseline: number
	/** Holds the unseen evaluation score of the final accepted `model`. */
	readonly score: number
	/** Holds the cumulative accepted fine-tuning rows (anchors plus all accepted checked rows). */
	readonly rows: readonly FinetuneRow[]
	/** Holds the count of rounds that passed every gate and updated the active model. */
	readonly promotions: number
	/** Holds the per-round audit records in ascending round order. */
	readonly rounds: ReadonlyArray<CorrectionRound<TModel, TRecipe>>
}

/**
 * Names one deterministic structural or verification rule a rewrite must pass.
 *
 * @example
 * ```ts
 * const rule: RewriteRule = 'hedge'
 * ```
 */
export type RewriteRule =
	| 'verify'
	| 'ground'
	| 'opener'
	| 'hedge'
	| 'question'
	| 'length'
	| 'repeat'
	| 'copy'

/**
 * Carries the canonical reference strings one rewrite is checked against.
 *
 * @example
 * ```ts
 * const reference: RewriteReference = { line: 'Loan approval holds', source: 'Loan approval holds', cues: ['holds'], values: ['700'] }
 * ```
 */
export interface RewriteReference {
	/** Holds the non-empty canonical rendering (`>= 1` tokenized word) the `length` rule measures against. */
	readonly line: string
	/** Holds the source account text the rewrite rewords, checked by the `copy` window rule. */
	readonly source: string
	/** Holds valid verdict phrases, at least one of which must stand in the opening sentence for `opener`. */
	readonly cues: readonly string[]
	/** Holds formatted subject values, each allowed in text at most up to its multiplicity in `values`. */
	readonly values: readonly string[]
}

/**
 * Carries the caller's read-back verdict and ungrounded number count for one rewrite.
 *
 * @example
 * ```ts
 * const verification: RewriteVerification = { passed: true, unexpected: 0 }
 * ```
 */
export interface RewriteVerification {
	/** Holds whether read-back verification passed against the result. */
	readonly passed: boolean
	/** Holds the count of numeric tokens present in text yet ungrounded in the result. */
	readonly unexpected: number
}

/**
 * Configures deterministic rewrite rule scanning and selection (`scanRewriteRules` and `selectRewrite`).
 *
 * @example
 * ```ts
 * const options: RewriteRuleOptions = { verify: () => ({ passed: true, unexpected: 0 }) }
 * ```
 */
export interface RewriteRuleOptions {
	/** Reads a candidate rewrite back against the caller's own verification callback (required when `'verify'` or `'ground'` is active). */
	readonly verify?: (
		text: string,
		signal?: AbortSignal,
	) => Promise<RewriteVerification> | RewriteVerification
	/** Holds the subset of deterministic rules to apply. Default: `REWRITE_RULES`. */
	readonly rules?: readonly RewriteRule[]
	/** Holds the greatest tolerated word-count ratio relative to `reference.line`. Default: `REWRITE_RATIO`. */
	readonly ratio?: number
	/** Holds the copied contiguous word-run length failing `copy`. Default: `REWRITE_WINDOW`. */
	readonly window?: number
	/** Holds the hedge words and phrases refused by `hedge`. Default: `REWRITE_HEDGES`. */
	readonly hedges?: readonly string[]
	/** Cancels asynchronous verification; rejects with `InferError` code `'ABORT'`. */
	readonly signal?: AbortSignal
}

/**
 * Carries deterministic rule findings for one rewrite candidate.
 *
 * @example
 * ```ts
 * const result: RewriteRuleResult = { passed: false, failed: ['hedge'], words: 14, ratio: 1.2 }
 * ```
 */
export interface RewriteRuleResult {
	/** Holds whether the candidate passed every active rule. */
	readonly passed: boolean
	/** Holds failed rule names in canonical `REWRITE_RULES` order. */
	readonly failed: readonly RewriteRule[]
	/** Holds total tokenized word count of the candidate. */
	readonly words: number
	/** Holds the word-count ratio against `reference.line`. */
	readonly ratio: number
}

/**
 * Carries the shortest passing best-of-`k` rewrite choice among candidates.
 *
 * @example
 * ```ts
 * const selection: RewriteSelection = { index: 0, text: 'Loan approval holds.', passed: 1, results: [] }
 * ```
 */
export interface RewriteSelection {
	/** Holds the chosen rewrite's zero-based index, omitted when zero candidates passed. */
	readonly index?: number
	/** Holds the chosen rewrite text, omitted when zero candidates passed. */
	readonly text?: string
	/** Holds the count of candidates passing every active rule. */
	readonly passed: number
	/** Holds per-candidate rule evaluations in input order. */
	readonly results: readonly RewriteRuleResult[]
}

/**
 * Carries resolved rewrite rule defaults, reference counts, and verification callbacks.
 *
 * @example
 * ```ts
 * const settings: RewriteSettings = { words: 3, source: ['score', '700'], rules: ['opener'], ratio: 1.5, window: 6, hedges: ['maybe'] }
 * ```
 */
export interface RewriteSettings {
	/** Holds normalized word count of the canonical reference line. */
	readonly words: number
	/** Holds normalized lowercase words tokenized from `reference.source`. */
	readonly source: readonly string[]
	/** Holds active deterministic rules to evaluate. */
	readonly rules: readonly RewriteRule[]
	/** Holds maximum candidate-to-reference word ratio. */
	readonly ratio: number
	/** Holds verbatim n-gram word window threshold for `copy`. */
	readonly window: number
	/** Holds lowercase hedge phrases rejected by `hedge`. */
	readonly hedges: readonly string[]
	/** Holds optional external verification callback required by `verify` and `ground`. */
	readonly verify?: RewriteRuleOptions['verify']
	/** Holds optional abort signal propagated across verification awaits. */
	readonly signal?: AbortSignal
}

/**
 * Names which of two shown rewrites a judge chose.
 *
 * @example
 * ```ts
 * const choice: PreferenceChoice = 'first'
 * ```
 */
export type PreferenceChoice = 'first' | 'second'

/**
 * Carries one blind preference comparison between two distinct rule-passing texts (`first !== second`).
 *
 * @example
 * ```ts
 * const row: PreferenceRow = { context: 'Account', first: 'A', second: 'B', choice: 'first', group: 'loan-001', provenance }
 * ```
 */
export interface PreferenceRow {
	/** Holds the non-empty shared source account or prompt context shown alongside both candidates. */
	readonly context: string
	/** Holds the non-empty candidate shown in slot one (`first !== second`). */
	readonly first: string
	/** Holds the non-empty candidate shown in slot two (`first !== second`). */
	readonly second: string
	/** Holds the chosen preferred candidate (`'first'` or `'second'`). */
	readonly choice: PreferenceChoice
	/** Holds the non-empty subject-level group kept intact inside one cross-validation fold across both orders. */
	readonly group: string
	/** Holds the verified local provenance record refusing hosted-model markers. */
	readonly provenance: RowProvenance
}

/**
 * Carries a preference judge head's forward and reverse slot probabilities for one pair.
 *
 * @example
 * ```ts
 * const comparison: PreferenceComparison = { forward: 0.7, reverse: 0.4, choice: 'first', lengths: [12, 19] }
 * ```
 */
export interface PreferenceComparison {
	/** Holds the predicted first-slot probability when shown in `(first, second)` order. */
	readonly forward: number
	/** Holds the predicted first-slot probability when shown in `(second, first)` order. */
	readonly reverse: number
	/** Holds the human reference choice (`'first'` or `'second'`). */
	readonly choice: PreferenceChoice
	/** Holds the tokenized word counts of `first` and `second`. */
	readonly lengths: readonly [first: number, second: number]
}

/**
 * Carries order-swap consistency, position lean, and length bias metrics over held-out preference pairs.
 *
 * @example
 * ```ts
 * const summary: PreferenceBiasResult = { pairs: 60, agreement: 0.85, flips: 3, rate: 0.05, lean: 0.02, longer: 0.48, baseline: 0.55 }
 * ```
 */
export interface PreferenceBiasResult {
	/** Holds total evaluated preference pairs. */
	readonly pairs: number
	/** Holds agreement of order-averaged scores against `choice`. */
	readonly agreement: number
	/** Holds the count of pairs whose winning side changes when slot order reverses. */
	readonly flips: number
	/** Holds order-swap flip rate (`flips / pairs`). */
	readonly rate: number
	/** Holds mean first-slot score lean relative to `0.5`. */
	readonly lean: number
	/** Holds the share of unequal-length pairs where the judge picks the longer text (`0` when all pairs tie in length). */
	readonly longer: number
	/** Holds the stronger agreement achieved by always picking shorter or always picking longer (equal-length ties split evenly). */
	readonly baseline: number
}

/**
 * Names a supported reference-free pairwise preference loss objective.
 *
 * @example
 * ```ts
 * const loss: PreferenceLoss = 'orpo'
 * ```
 */
export type PreferenceLoss = 'orpo' | 'simpo'

/**
 * Configures pairwise reference-free preference optimization inside `Finetuner`.
 *
 * @example
 * ```ts
 * const preference: FinetunerPreferenceOptions = { loss: 'orpo', weight: 0.1 }
 * ```
 */
export type FinetunerPreferenceOptions =
	| {
			/** Selects ORPO (odds-ratio preference optimization). */
			readonly loss: 'orpo'
			/** Holds ORPO's odds-ratio coefficient (`lambda`). Default: `PREFERENCE_WEIGHT`. */
			readonly weight?: number
	  }
	| {
			/** Selects SimPO (simple preference optimization). */
			readonly loss: 'simpo'
			/** Holds SimPO's reward scaling factor (`beta`). Default: `PREFERENCE_BETA`. */
			readonly beta?: number
			/** Holds SimPO's target log-probability reward margin (`gamma`). Default: `PREFERENCE_MARGIN`. */
			readonly margin?: number
	  }

/**
 * Carries resolved reference-free preference optimization hyperparameters with defaults populated.
 *
 * @example
 * ```ts
 * const settings: FinetunerPreferenceSettings = { loss: 'orpo', weight: 0.1 }
 * ```
 */
export type FinetunerPreferenceSettings =
	| {
			/** Holds active ORPO objective. */
			readonly loss: 'orpo'
			/** Holds resolved ORPO odds-ratio coefficient (`lambda`). */
			readonly weight: number
	  }
	| {
			/** Holds active SimPO objective. */
			readonly loss: 'simpo'
			/** Holds resolved SimPO reward scaling factor (`beta`). */
			readonly beta: number
			/** Holds resolved SimPO target reward margin (`gamma`). */
			readonly margin: number
	  }

/**
 * Carries analytical gradient scales, pairwise loss, and margin computed for one preference pair.
 *
 * @remarks
 * Large positive margins can underflow `sigmoid(-margin)` to `0` (`chosen >= 0`, `rejected <= 0`);
 * callers skip `BackwardInterface.accumulate` when a scale equals `0` because `@orkestrel/infer`
 * refuses zero `TokenSpan.scale`.
 *
 * @example
 * ```ts
 * const scale: PreferenceScale = { chosen: 1.05, rejected: -0.05, loss: 1.4, margin: 0.8 }
 * ```
 */
export interface PreferenceScale {
	/** Holds the gradient multiplier applied to the chosen completion (`>= 0`). */
	readonly chosen: number
	/** Holds the gradient multiplier applied to the rejected completion (`<= 0`). */
	readonly rejected: number
	/** Holds combined ORPO loss (`chosenLoss + weight * oddsLoss`) or SimPO loss (`-logSigmoid(margin)`). */
	readonly loss: number
	/** Holds log-odds gap `logOdds(p_w) - logOdds(p_l)` for ORPO, or post-target margin `beta * (rejectedLoss - chosenLoss) - gamma` for SimPO. */
	readonly margin: number
}

/**
 * Names a preference adapter candidate's lifecycle state in `tests/fixtures/matrices/preference.md`.
 *
 * @example
 * ```ts
 * const state: PreferenceState = 'stacked'
 * ```
 */
export type PreferenceState =
	| 'paired'
	| 'chosen'
	| 'judged'
	| 'fitted'
	| 'scaled'
	| 'sealed'
	| 'stacked'
	| 'merged'
	| 'kept'
	| 'rejected'

/**
 * Carries one text example and binary class flag for `computeShortcutAudit`.
 *
 * @example
 * ```ts
 * const row: ShortcutRow = { text: 'Morning log holds 11.2 m.', positive: false, group: 'matched' }
 * ```
 */
export interface ShortcutRow {
	/** Holds the raw text evaluated by number-blind n-gram features. */
	readonly text: string
	/** Marks whether the example belongs to the positive class (such as abstain). */
	readonly positive: boolean
	/** Holds an optional regime or subgroup label summarized per split. */
	readonly group?: string
}

/**
 * Configures number-blind lexical shortcut classification inside `computeShortcutAudit`.
 *
 * @example
 * ```ts
 * const options: ShortcutOptions = { steps: 300, rate: 0.25, penalty: 0.01, ceiling: 0.65, top: 8 }
 * ```
 */
export interface ShortcutOptions {
	/** Holds gradient-descent iteration count (`>= 1`). Default: `SHORTCUT_STEPS`. */
	readonly steps?: number
	/** Holds gradient-descent learning rate (`> 0`). Default: `SHORTCUT_RATE`. */
	readonly rate?: number
	/** Holds L2 regularization strength (`>= 0`). Default: `SHORTCUT_PENALTY`. */
	readonly penalty?: number
	/** Holds maximum admitted evaluation accuracy (`[0, 1]`). Default: `SHORTCUT_CEILING`. */
	readonly ceiling?: number
	/** Holds maximum ranked positive/negative weights retained (`>= 0`). Default: `SHORTCUT_TOP`. */
	readonly top?: number
}

/**
 * Carries resolved shortcut classifier hyperparameters with defaults populated.
 *
 * @example
 * ```ts
 * const settings: ShortcutSettings = { steps: 300, rate: 0.25, penalty: 0.01, ceiling: 0.65, top: 8 }
 * ```
 */
export interface ShortcutSettings {
	/** Holds resolved gradient-descent iteration count (`>= 1`). */
	readonly steps: number
	/** Holds resolved gradient-descent learning rate (`> 0`). */
	readonly rate: number
	/** Holds resolved L2 regularization strength (`>= 0`). */
	readonly penalty: number
	/** Holds resolved maximum admitted evaluation accuracy (`[0, 1]`). */
	readonly ceiling: number
	/** Holds resolved top positive/negative feature count (`>= 0`). */
	readonly top: number
}

/**
 * Carries one lexical n-gram token and its fitted classifier weight.
 *
 * @example
 * ```ts
 * const entry: ShortcutFeature = { token: '<NUM>', weight: 0.12 }
 * ```
 */
export interface ShortcutFeature {
	/** Holds the normalized unigram or bigram token. */
	readonly token: string
	/** Holds the fitted logistic weight. */
	readonly weight: number
}

/**
 * Carries evaluation accuracy and per-group rates for one split scored by `computeShortcutAudit`.
 *
 * @example
 * ```ts
 * const split: ShortcutSplit = { count: 2, positive: 1, negative: 1, accuracy: 0.5, groups: { clean: 0.5 } }
 * ```
 */
export interface ShortcutSplit {
	/** Holds evaluated example count in the split. */
	readonly count: number
	/** Holds count of positive examples in the split. */
	readonly positive: number
	/** Holds count of negative examples in the split. */
	readonly negative: number
	/** Holds overall classification accuracy on the split. */
	readonly accuracy: number
	/** Holds accuracy keyed by each `ShortcutRow.group` present in the split. */
	readonly groups: Readonly<Record<string, number>>
}

/**
 * Carries complete training, split, and ranked feature metrics from `computeShortcutAudit`.
 *
 * @example
 * ```ts
 * const settings: ShortcutSettings = { steps: 300, rate: 0.25, penalty: 0.01, ceiling: 0.65, top: 8 }
 * const result: ShortcutResult = { count: 4, vocabulary: 6, settings, splits: {}, passed: true, positive: [], negative: [] }
 * ```
 */
export interface ShortcutResult {
	/** Holds number of training examples fitted. */
	readonly count: number
	/** Holds vocabulary size of extracted unigram and bigram tokens. */
	readonly vocabulary: number
	/** Holds resolved classifier hyperparameters and gate ceiling. */
	readonly settings: ShortcutSettings
	/** Holds scored evaluation metrics keyed by split name. */
	readonly splits: Readonly<Record<string, ShortcutSplit>>
	/** Reports whether every non-empty split holds `accuracy <= settings.ceiling`. */
	readonly passed: boolean
	/** Holds strongest tokens predicting `positive === true`. */
	readonly positive: readonly ShortcutFeature[]
	/** Holds strongest tokens predicting `positive === false`. */
	readonly negative: readonly ShortcutFeature[]
}

/**
 * Configures a bounded think-trace completion assembled by `renderThinkCompletion`.
 *
 * @example
 * ```ts
 * const input: ThinkCompletionInput = { trace: ['step: check', 'conflict: none'], answer: '{"abstain":false}' }
 * ```
 */
export interface ThinkCompletionInput {
	/** Holds trace text or non-empty lines placed ahead of `</think>`. */
	readonly trace: string | readonly string[]
	/** Holds final completion text placed after `</think>`. */
	readonly answer: string
	/** Emits a leading `<think>` open tag when true (default false when the prompt opens `<think>`). */
	readonly open?: boolean
	/** Holds separator used when `trace` is passed as an array. Default: `'\n'`. */
	readonly separator?: string
}

/**
 * Names a deterministic fault reason reported by `scanGroundedRecord`.
 *
 * @example
 * ```ts
 * const reason: GroundedRecordReason = 'ungrounded'
 * ```
 */
export type GroundedRecordReason = (typeof GROUNDED_RECORD_REASONS)[number]

/**
 * Carries one numeric grounding or abstain-null violation flagged by `scanGroundedRecord`.
 *
 * @example
 * ```ts
 * const fault: GroundedRecordFault = { field: 'draft', reason: 'ungrounded', value: 99.5 }
 * ```
 */
export interface GroundedRecordFault {
	/** Holds the offending field key in `candidate`. */
	readonly field: string
	/** Names the deterministic violation (`'ungrounded'`, `'nonnull'`, or `'nonfinite'`). */
	readonly reason: GroundedRecordReason
	/** Holds the violating numeric value when numeric. */
	readonly value?: number
}

/**
 * Configures unlabeled numeric grounding and abstain-null validation in `scanGroundedRecord`.
 *
 * @example
 * ```ts
 * const input: GroundedRecordInput = { candidate: { abstain: false, draft: 11.2 }, source: [11.2], fields: ['draft'] }
 * ```
 */
export interface GroundedRecordInput {
	/** Holds candidate extracted record to verify. */
	readonly candidate: Readonly<Record<string, unknown>>
	/** Holds numeric literals grounded in the source passage. */
	readonly source: readonly number[]
	/** Lists numeric field keys checked on `candidate`. */
	readonly fields: readonly string[]
	/** Names the boolean abstain flag key on `candidate`. Default: `GROUNDED_RECORD_FLAG`. */
	readonly flag?: string
	/** Holds numeric match tolerance (`>= 0`). Default: `GROUNDED_TOLERANCE`. */
	readonly tolerance?: number
	/** When `true`, enforces occurrence counts so each source literal grounds at most one field (multiset subbag). Default: `false`. */
	readonly counted?: boolean
}

/**
 * Carries grounding and abstain-null verification status from `scanGroundedRecord`.
 *
 * @example
 * ```ts
 * const result: GroundedRecordResult = { valid: true, abstained: false, faults: [] }
 * ```
 */
export interface GroundedRecordResult {
	/** Reports zero faults across all checked numeric fields. */
	readonly valid: boolean
	/** Reports whether `candidate[flag]` evaluated to `true`. */
	readonly abstained: boolean
	/** Lists every detected grounding or abstain-null fault in field order. */
	readonly faults: readonly GroundedRecordFault[]
}

/**
 * Declares one held-out evaluation split checked for text overlap and optional lexical shortcuts.
 *
 * @example
 * ```ts
 * const split: CorpusSplit = { name: 'seen', texts: ['Vessel entry text.'] }
 * ```
 */
export interface CorpusSplit {
	/** Holds split identifier reported in overlap and shortcut summaries. */
	readonly name: string
	/** Holds split passage texts audited against training texts. */
	readonly texts: readonly string[]
	/** Holds optional number-blind shortcut classification examples for the split. */
	readonly examples?: readonly ShortcutRow[]
}

/**
 * Configures combined provenance, cross-split overlap, and optional shortcut admission in `admitCorpus`.
 *
 * @example
 * ```ts
 * const input: CorpusInput = { rows: [], texts: [], splits: [{ name: 'seen', texts: [] }] }
 * ```
 */
export interface CorpusInput {
	/** Holds fine-tuning rows paired with local provenance. */
	readonly rows: readonly ProvenanceRow[]
	/** Holds training passage texts checked for cross-split leakage against `splits`. */
	readonly texts: readonly string[]
	/** Lists held-out splits audited against `texts`. */
	readonly splits: readonly CorpusSplit[]
	/** Holds optional training examples for the number-blind shortcut gate (`computeShortcutAudit`). */
	readonly examples?: readonly ShortcutRow[]
	/** Lists token n-gram shingle windows scanned per split. Default: `CORPUS_WINDOWS`. */
	readonly windows?: readonly number[]
	/** Holds options forwarded to `computeShortcutAudit` when `examples` is supplied. */
	readonly shortcut?: ShortcutOptions
	/** Holds optional external NDJSON ledger or provenance entries passed to `admitProvenanceRows`. */
	readonly ledger?: readonly ProvenanceEntry[] | string
}

/**
 * Carries exact and windowed n-gram overlap counts between training texts and one evaluation split.
 *
 * @example
 * ```ts
 * const overlap: CorpusOverlap = { split: 'seen', exact: 0, windows: { 8: 0, 13: 0 } }
 * ```
 */
export interface CorpusOverlap {
	/** Holds audited split name. */
	readonly split: string
	/** Holds count of evaluation texts matching normalized training texts verbatim. */
	readonly exact: number
	/** Holds colliding n-gram counts keyed by shingle window length. */
	readonly windows: Readonly<Record<number, number>>
}

/**
 * Carries admitted fine-tuning rows, provenance summary, overlap counts, and optional shortcut verdict.
 *
 * @example
 * ```ts
 * const admitted: CorpusResult = { rows: [], provenance: { paired: 0, passed: 0 }, overlaps: [], clean: true }
 * ```
 */
export interface CorpusResult {
	/** Holds admitted owned `FinetuneRow` records in input order. */
	readonly rows: readonly FinetuneRow[]
	/** Holds provenance verification counts from `admitProvenanceRows`. */
	readonly provenance: ProvenanceResult
	/** Lists per-split overlap counts across `exact` and every scanned shingle window. */
	readonly overlaps: readonly CorpusOverlap[]
	/** Holds lexical shortcut audit output when `examples` were supplied. */
	readonly shortcut?: ShortcutResult
	/** Reports zero cross-split overlaps across all windows and a passing shortcut gate when run. */
	readonly clean: boolean
}

/**
 * Configures a seeded random `llama` base file with a tied embedding for `buildInitialGGUF`.
 *
 * @example
 * ```ts
 * const options: InitialGGUFOptions = { architecture, context: 1024, metadata, seed: 1 }
 * ```
 */
export interface InitialGGUFOptions {
	/** Holds the `llama` architecture the file declares and sizes every tensor from. */
	readonly architecture: Architecture
	/** Holds the context length written under the family's `context_length` key. */
	readonly context: number
	/** Holds extra metadata written after the architecture keys, such as `tokenizerToMetadata` output. */
	readonly metadata?: ReadonlyMap<string, GGUFValue>
	/** Holds the unsigned 32-bit seed of the weight noise. */
	readonly seed: number
	/** Holds the standard deviation of the weight noise. Default: `INITIAL_DEVIATION`. */
	readonly deviation?: number
}

/**
 * Configures a function-preserving residual-width growth of a tied `F32` `llama` file for `growDimension`.
 *
 * @remarks
 * Inherited entries copy, added writer entries (the tied `token_embd` columns and every added
 * `attn_output` and `ffn_down` entry) are zero, added reader entries are seeded noise,
 * normalization gains scale by `sqrt(old / dimension)`, and the epsilon scales by `old / dimension`.
 * The head width `dimension / queries` must equal the source's.
 *
 * @example
 * ```ts
 * const options: GrowDimensionOptions = { source, dimension: 192, queries: 12, groups: 6, width: 512, seed: 1 }
 * ```
 */
export interface GrowDimensionOptions {
	/** Holds the parent `F32` GGUF byte source. */
	readonly source: ByteSourceInterface
	/** Holds the grown residual-stream width. */
	readonly dimension: number
	/** Holds the grown query head count. */
	readonly queries: number
	/** Holds the grown key-value head count. */
	readonly groups: number
	/** Holds the grown feed-forward inner width. */
	readonly width: number
	/** Holds the unsigned 32-bit seed of the reader noise. */
	readonly seed: number
	/** Holds the standard deviation of the reader noise. Default: `INITIAL_DEVIATION`. */
	readonly deviation?: number
	/** Cancels the growth between tensors; it then rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Configures appending identity decoder blocks to a tied `F32` `llama` file for `growLayers`.
 *
 * @example
 * ```ts
 * const options: GrowLayersOptions = { source, layers: 8, seed: 1 }
 * ```
 */
export interface GrowLayersOptions {
	/** Holds the parent `F32` GGUF byte source. */
	readonly source: ByteSourceInterface
	/** Holds the grown decoder block count; inherited block indexes never move. */
	readonly layers: number
	/** Holds the unsigned 32-bit seed of the reader noise in added blocks. */
	readonly seed: number
	/** Holds the standard deviation of the reader noise. Default: `INITIAL_DEVIATION`. */
	readonly deviation?: number
	/** Cancels the growth between tensors; it then rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}

/**
 * Configures deterministic byte-level BPE training into a `tokenizer.json` text for `buildTokenizerJSON`.
 *
 * @remarks
 * The text declares the `smollm` pre-tokenizer (each digit alone, then the GPT-2 pattern), holds
 * every byte token so any text encodes, and ranks merges by count, then by token text.
 *
 * @example
 * ```ts
 * const options: TokenizerJSONOptions = { texts, vocabulary: 4096, specials: ['<|end|>'] }
 * ```
 */
export interface TokenizerJSONOptions {
	/** Holds the training texts. */
	readonly texts: readonly string[]
	/** Holds the token count of the finished vocabulary, special tokens included. */
	readonly vocabulary: number
	/** Holds the special token texts, added as control tokens after the learned tokens. */
	readonly specials?: readonly string[]
}

/**
 * Carries one exact contiguous normalized word-window overlap witness matched inside an `OverlapIndex`.
 *
 * @example
 * ```ts
 * const witness: OverlapWitness = { index: 0, offset: 4, shingle: 'alpha beta gamma' }
 * ```
 */
export interface OverlapWitness {
	/** Holds the zero-based index assigned when the matched text entered the index. */
	readonly index: number
	/** Holds the zero-based word offset of the match inside the scanned text. */
	readonly offset: number
	/** Holds the normalized contiguous word-window shingle shared by both texts. */
	readonly shingle: string
}

/**
 * Configures an incremental normalized word-window overlap index (`createOverlapIndex`).
 *
 * @example
 * ```ts
 * const options: OverlapIndexOptions = { window: 13 }
 * ```
 */
export interface OverlapIndexOptions {
	/** Holds the contiguous normalized word window length. Default: `OVERLAP_WINDOW`. */
	readonly window?: number
}

/**
 * Indexes sealed or reference texts once and scans incoming candidate texts for exact word-window overlap.
 *
 * @example
 * ```ts
 * const index = createOverlapIndex({ window: 13 })
 * index.add('sealed example text spanning thirteen normalized words for overlap testing')
 * index.count // 1
 * ```
 */
export interface OverlapIndexInterface {
	/** Holds the configured contiguous normalized word window length. */
	readonly window: number
	/** Holds the count of indexed texts stored in insertion order. */
	readonly count: number
	/**
	 * Indexes every `window`-word shingle of `text` under the next insertion index and returns that index.
	 *
	 * @param text - Reference text to add to the index
	 * @returns Zero-based index assigned to `text`
	 */
	add(text: string): number
	/**
	 * Scans `text` against indexed shingles and returns structured overlap witnesses.
	 *
	 * @param text - Candidate text to inspect
	 * @returns Matched witnesses in ascending word-offset order
	 */
	scan(text: string): readonly OverlapWitness[]
	/** Clears all indexed texts and shingles and resets `count` to zero. */
	clear(): void
}

/**
 * Carries one near-duplicate match found inside a `MinHashIndex` above the Jaccard threshold.
 *
 * @example
 * ```ts
 * const match: MinHashMatch = { index: 0, similarity: 0.92 }
 * ```
 */
export interface MinHashMatch {
	/** Holds the zero-based index assigned when the matched text entered the index. */
	readonly index: number
	/** Holds the verified shingle Jaccard similarity in `[0, 1]`. */
	readonly similarity: number
}

/**
 * Configures an incremental MinHash/LSH near-duplicate index (`createMinHashIndex`).
 *
 * @example
 * ```ts
 * const options: MinHashIndexOptions = {
 * 	signature: { shingle: 5, permutations: 64, seed: 0 },
 * 	bands: 16,
 * 	threshold: 0.8,
 * }
 * ```
 */
export interface MinHashIndexOptions {
	/** Holds MinHash signature settings (`shingle`, `permutations`, and `seed`). */
	readonly signature?: MinHashOptions
	/** Holds the locality-sensitive hashing band count dividing `permutations`. Default: `MINHASH_BANDS`. */
	readonly bands?: number
	/** Holds the minimum verified Jaccard similarity in `(0, 1]` reported by `query`. Default: `MINHASH_THRESHOLD`. */
	readonly threshold?: number
}

/**
 * Indexes texts incrementally into locality-sensitive MinHash bands and queries verified near-duplicates.
 *
 * @example
 * ```ts
 * const index = createMinHashIndex()
 * index.add('alpha beta gamma delta epsilon')
 * index.count // 1
 * ```
 */
export interface MinHashIndexInterface {
	/** Holds the count of indexed texts stored in insertion order. */
	readonly count: number
	/**
	 * Indexes `text` under its MinHash LSH bands and verified shingle set, returning its insertion index.
	 *
	 * @param text - Document text to add to the index
	 * @returns Zero-based index assigned to `text`
	 */
	add(text: string): number
	/**
	 * Queries indexed texts sharing any LSH band bucket with `text` and returns verified matches at or above `threshold`.
	 *
	 * @param text - Candidate document text to query
	 * @returns Verified matches ordered by descending similarity, then ascending index
	 */
	query(text: string): readonly MinHashMatch[]
	/** Clears all indexed texts, LSH buckets, and shingles and resets `count` to zero. */
	clear(): void
}

/**
 * Configures offline construction of a quantized `"OSV1"` static word-embedding vectorizer from a
 * GGUF base model's `token_embd.weight` tensor and a background text corpus.
 *
 * @example
 * ```ts
 * import type { StaticVectorizerBuildOptions } from '@orkestrel/train'
 *
 * const options: StaticVectorizerBuildOptions = {
 * 	source,
 * 	corpus: ['valve pressure sensor reading'],
 * 	dimension: 256,
 * }
 * ```
 */
export interface StaticVectorizerBuildOptions {
	/** Holds the GGUF base model byte source carrying `token_embd.weight` and tokenizer metadata. */
	readonly source: ByteSourceInterface
	/** Holds the background text corpus used to select words, estimate frequencies, and center embeddings. */
	readonly corpus: readonly string[]
	/** Holds the output embedding width after dropping leading components. Default: `256`. */
	readonly dimension?: number
	/** Holds the maximum lowercase alpha vocabulary size packed into the artifact. Default: `32000`. */
	readonly vocabulary?: number
	/** Holds the Smooth Inverse Frequency weighting constant `a` in `a / (a + f)`. Default: `1e-3`. */
	readonly sifAlpha?: number
	/** Holds the number of top principal components dropped for anisotropy removal. Default: `2`. */
	readonly dropComponents?: number
	/** Holds the whitening exponent applied as `sigma ** -whitenPower`. Default: `0.5`. */
	readonly whitenPower?: number
	/** Holds the deterministic PRNG seed for randomized SVD initialization. Default: `1`. */
	readonly seed?: number
	/** Aborts GGUF reads when signaled. */
	readonly signal?: AbortSignal
}

/**
 * Carries the packed `"OSV1"` static vectorizer binary artifact and build diagnostics produced by
 * `buildStaticVectorizer`.
 *
 * @example
 * ```ts
 * import type { StaticVectorizerBuildResult } from '@orkestrel/train'
 *
 * const result: StaticVectorizerBuildResult = {
 * 	bytes: new Uint8Array(),
 * 	words: 0,
 * 	dimension: 256,
 * 	eigenvalues: [],
 * 	sourceWords: 0,
 * }
 * ```
 */
export interface StaticVectorizerBuildResult {
	/** Holds the complete Little-Endian `"OSV1"` wire buffer ready for `StaticVectorizer`. */
	readonly bytes: Uint8Array
	/** Holds the exact count of lowercase alpha words stored in the artifact. */
	readonly words: number
	/** Holds the output vector width per word. */
	readonly dimension: number
	/** Holds the leading singular-value-squared eigenvalues captured before component removal. */
	readonly eigenvalues: readonly number[]
	/** Holds the count of distinct lowercase alpha words observed across `corpus` (or fallback vocabulary). */
	readonly sourceWords: number
}
