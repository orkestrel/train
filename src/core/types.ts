import type { JudgeQuestion, Judgment } from '@orkestrel/agent'
import type { JSONRecord } from '@orkestrel/contract'
import type {
	AdapterInterface,
	Architecture,
	ArchitectureFamily,
	BackboneInterface,
	ByteSourceInterface,
	Digest,
	GGUFFormat,
	HeadRecord,
	HeadWeights,
	SafetensorsFormat,
	ThreadHostInterface,
	ThreadSetup,
} from '@orkestrel/learn'
import type { TemplateFillValues, TemplateTreeInterface } from '@orkestrel/template'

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
 * Every float array holds `rows * columns` finite values in row-major order, matching the GGUF v3
 * `F32` tensor triple `param.<name>`, `adam.m.<name>`, and `adam.v.<name>` with extents
 * `[columns, rows]`.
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
 * Names the output tensor format written for targeted LoRA-merged tensors in a merged GGUF file.
 *
 * @example
 * ```ts
 * const format: MergeGGUFFormat = 'Q8_0'
 * ```
 */
export type MergeGGUFFormat = 'F32' | 'BF16' | 'Q8_0' | 'Q4_K'

/**
 * Configures streaming LoRA merge over a base safetensors `ByteSourceInterface`.
 *
 * @remarks
 * Reads only the safetensors header upfront, copies untargeted tensors in `chunk`-byte slices, and
 * widens and merges targeted tensors in strips of `strip` rows without buffering the base file.
 * Pass `architecture` whenever `llama` targets `attn_q`/`attn_k` or `qwen35` targets DeltaNet
 * projections.
 *
 * @example
 * ```ts
 * const options: MergeSafetensorsOptions = { source, adapter, architecture, scale: 1 }
 * ```
 */
export interface MergeSafetensorsOptions {
	/** Holds the base safetensors byte source. */
	readonly source: ByteSourceInterface
	/** Holds the LoRA adapter to merge into targeted base tensors. */
	readonly adapter: AdapterInterface
	/** Holds the optional base architecture used for binding checks and 4B value-head permutation. */
	readonly architecture?: Architecture
	/** Holds the optional base file SHA-256 digest checked against `adapter.base`. */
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
 * Configures streaming LoRA merge over a base GGUF v3 `ByteSourceInterface`.
 *
 * @remarks
 * Copies base metadata verbatim, streams untargeted quantized tensors byte-for-byte unchanged in
 * `chunk`-byte slices, and widens and merges targeted tensors row-strip by row-strip into `format`
 * (`'F32'`, `'BF16'`, `'Q8_0'`, or `'Q4_K'`), aligned to the file's GGUF alignment.
 *
 * @example
 * ```ts
 * const options: MergeGGUFOptions = { source, adapter, format: 'F32' }
 * ```
 */
export interface MergeGGUFOptions {
	/** Holds the base GGUF byte source. */
	readonly source: ByteSourceInterface
	/** Holds the LoRA adapter to merge into targeted base tensors. */
	readonly adapter: AdapterInterface
	/** Holds the output tensor format for merged targeted tensors. Default: `'F32'`. */
	readonly format?: MergeGGUFFormat
	/** Holds the optional base file SHA-256 digest checked against `adapter.base`. */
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
