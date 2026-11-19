import type { JudgeQuestion } from '@orkestrel/agent'
import type { BackboneInterface, Calibration, HeadRecord, HeadWeights } from '@orkestrel/learn'
import type {
	AdamState,
	FitTask,
	FoldOutcome,
	FoldSplit,
	TrainerInterface,
	TrainerOptions,
	TrainerResult,
	TrainerRow,
	TrainerSelection,
	TrainerSettings,
} from '../types.js'
import {
	buildHeadGGUF,
	checkSignal,
	computeSignature,
	LearnError,
	yieldTurn,
} from '@orkestrel/learn'
import { FIT_RATE, FIT_STEPS } from '../constants.js'
import {
	admitRows,
	assignFolds,
	buildFeatureMatrix,
	buildHeadWeights,
	buildOperatingTable,
	buildSplits,
	checkFolds,
	checkLabels,
	collectRows,
	computeAccuracy,
	computeClassWeights,
	computeDatasetDigest,
	computeDistributions,
	computeErrors,
	computeGradient,
	computeHeadLogits,
	computeLabelAUCs,
	computeOutputs,
	computeProbabilities,
	computeStandard,
	encodeStates,
	extractScores,
	fitCalibration,
	inferRowLabels,
	inferStrata,
	poolOutcomes,
	resolveTrainerSettings,
	selectPenalty,
	stepAdam,
} from '../helpers.js'

/**
 * Fits and calibrates a frozen-feature decision head over a learn backbone's features, and writes
 * the head file learn's `createHead` loads.
 *
 * @remarks
 * `execute` admits the rows, maps each to a head label, and assigns stratified folds over the rows'
 * own labels before it embeds anything, so a refusal costs no forward. It then embeds every row's
 * state at the depth, mean-pooled, and:
 *
 * - **Chooses the L2 strength.** With more than one penalty, it cross-validates each one over the
 *   first repeat's folds other than the held fold, inside the rows the head fits on, and keeps the
 *   highest mean label-against-rest AUC, the stronger penalty on a tie.
 * - **Cross-validates.** Each repeat fits one head per fold on the other folds' rows, standardized on
 *   them, with inverse-frequency class weights, by `FIT_STEPS` full-batch Adam steps at `FIT_RATE`
 *   from zero, and scores the fold's rows through the head's own arithmetic. The AUCs and the
 *   accuracy average the repeats.
 * - **Keeps the head the held fold scored.** Fold 0 of the first repeat is the held split, and its
 *   fold's head is the head the file carries, so the fit never read a held row.
 * - **Calibrates on the held rows.** It fits a temperature and per-label biases on the held rows'
 *   logits alone, as `fitCalibration` states.
 * - **Reports an operating table** per label from the first repeat's out-of-fold logits under the
 *   head's calibration; the caller picks the cutoff.
 *
 * Every refusal rejects with a `LearnError`: the `ARGUMENT` code for rows `admitRows`,
 * `inferRowLabels`, `checkLabels`, `checkFolds`, or `encodeStates` refuses, and the `ABORT` code when
 * the signal aborts, checked before the rows are read, before each forward, and before each
 * optimizer step of a head fit, which yields the thread. The constructor throws as
 * `resolveTrainerSettings` states.
 *
 * @example
 * ```ts
 * const trainer = new Trainer({ backbone, depth: 18, question, target: 'correction' })
 * const result = await trainer.execute(rows, signal)
 * const head = await createHead(new MemorySource(result.bytes), backbone)
 * ```
 */
export class Trainer implements TrainerInterface {
	readonly #backbone: BackboneInterface
	readonly #question: JudgeQuestion
	readonly #settings: TrainerSettings

	/**
	 * Creates a trainer over a backbone and a question.
	 *
	 * @param options - The backbone, the depth, the question, and the cross-validation settings
	 */
	constructor(options: TrainerOptions) {
		this.#settings = resolveTrainerSettings(options)
		this.#backbone = options.backbone
		this.#question = options.question
	}

	/**
	 * Embeds the rows, cross-validates, fits, and calibrates a head, and returns its file.
	 *
	 * @param rows - The labelled rows
	 * @param signal - Cancels the run; it then rejects with the `ABORT` code
	 * @returns The head file and the readings of its fit
	 */
	async execute(rows: readonly TrainerRow[], signal?: AbortSignal): Promise<TrainerResult> {
		checkSignal(signal, 'The training')
		const settings = this.#settings
		const backbone = this.#backbone
		const admitted = admitRows(rows)
		const labels = inferRowLabels(admitted, settings)
		checkLabels(labels, settings)
		const strata = inferStrata(admitted)
		const assignments = Array.from({ length: settings.repeats }, (_, repeat) =>
			assignFolds(strata, settings.folds, settings.seed + repeat),
		)
		for (const assignment of assignments) checkFolds(assignment, labels, settings)
		const tokens = encodeStates(admitted, backbone.tokenizer, backbone.limit)
		const features = await this.#extract(tokens, signal)
		const [primary = []] = assignments
		const selection =
			settings.penalties.length > 1 ? await this.#select(features, labels, primary, signal) : []
		const penalty = selection.length > 0 ? selectPenalty(selection) : (settings.penalties[0] ?? 0)
		const repeats: Array<readonly FoldOutcome[]> = []
		for (const assignment of assignments) {
			const splits = buildSplits(assignment, settings.folds, undefined)
			repeats.push(await this.#validate(features, labels, splits, penalty, signal))
		}
		const all = admitted.map((_, row) => row)
		const classes = settings.labels.length
		const identity: Calibration = { temperature: 1, bias: settings.labels.map(() => 0) }
		const pooled = assignments.map((assignment, repeat) =>
			poolOutcomes(
				buildSplits(assignment, settings.folds, undefined),
				(repeats[repeat] ?? []).map((outcome) => outcome.logits),
				all,
				classes,
			),
		)
		const distributions = pooled.map((logits) =>
			computeDistributions(logits, classes, identity, backbone.strict),
		)
		const aucs = distributions.map((values) => computeLabelAUCs(values, labels, classes))
		const [deployed] = repeats[0] ?? []
		if (deployed === undefined) {
			throw new LearnError('The first repeat fitted no fold to keep.', { code: 'ARGUMENT' })
		}
		const held = primary.flatMap((fold, row) => (fold === 0 ? [row] : []))
		const calibration = fitCalibration(
			computeHeadLogits(deployed.weights, collectRows(features, held)),
			collectRows(labels, held),
			classes,
		)
		const operating = computeDistributions(
			pooled[0] ?? new Float64Array(0),
			classes,
			calibration,
			backbone.strict,
		)
		const readings = settings.labels.map((label, position) => ({
			label,
			rows: labels.filter((value) => value === position).length,
			auc: aucs.reduce((sum, values) => sum + (values[position] ?? 0), 0) / aucs.length,
			table: buildOperatingTable(
				extractScores(operating, classes, position),
				labels.map((value) => value === position),
			),
		}))
		const accuracies = distributions.map((values) => computeAccuracy(values, labels, classes))
		const record: HeadRecord = {
			base: backbone.digest,
			depth: settings.depth,
			pooling: 'mean',
			signature: await computeSignature(this.#question),
			labels: [...settings.labels],
			calibration,
			dataset: await computeDatasetDigest(admitted),
			seed: settings.seed,
			metrics: {
				auc: readings.reduce((sum, reading) => sum + reading.auc, 0) / readings.length,
				accuracy: accuracies.reduce((sum, value) => sum + value, 0) / accuracies.length,
				penalty,
				rows: admitted.length,
				held: held.length,
				folds: settings.folds,
				repeats: settings.repeats,
			},
		}
		return {
			bytes: buildHeadGGUF(record, deployed.weights),
			record,
			weights: deployed.weights,
			labels: readings,
			selection,
			held,
		}
	}

	// Embeds each row's tokens in turn at the settings' depth.
	async #extract(
		tokens: ReadonlyArray<readonly number[]>,
		signal: AbortSignal | undefined,
	): Promise<readonly Float32Array[]> {
		const features: Float32Array[] = []
		for (const state of tokens) {
			features.push(await this.#backbone.embed(state, this.#settings.depth, signal))
		}
		return features
	}

	// Reads each penalty's mean label AUC over the first repeat's folds but the held one, inside the
	// rows the head fits on.
	async #select(
		features: readonly Float32Array[],
		labels: readonly number[],
		assignment: readonly number[],
		signal: AbortSignal | undefined,
	): Promise<readonly TrainerSelection[]> {
		const settings = this.#settings
		const classes = settings.labels.length
		const splits = buildSplits(assignment, settings.folds, 0)
		const fitted = assignment.flatMap((fold, row) => (fold === 0 ? [] : [row]))
		const identity: Calibration = { temperature: 1, bias: settings.labels.map(() => 0) }
		const selection: TrainerSelection[] = []
		for (const penalty of settings.penalties) {
			const outcomes = await this.#validate(features, labels, splits, penalty, signal)
			const distributions = computeDistributions(
				poolOutcomes(
					splits,
					outcomes.map((outcome) => outcome.logits),
					fitted,
					classes,
				),
				classes,
				identity,
				this.#backbone.strict,
			)
			const aucs = computeLabelAUCs(distributions, collectRows(labels, fitted), classes)
			selection.push({ penalty, auc: aucs.reduce((sum, auc) => sum + auc, 0) / aucs.length })
		}
		return selection
	}

	// Fits one head per split and scores the split's rows through it.
	async #validate(
		features: readonly Float32Array[],
		labels: readonly number[],
		splits: readonly FoldSplit[],
		penalty: number,
		signal: AbortSignal | undefined,
	): Promise<readonly FoldOutcome[]> {
		const outcomes: FoldOutcome[] = []
		for (const split of splits) {
			const weights = await this.#fit(
				collectRows(features, split.train),
				collectRows(labels, split.train),
				penalty,
				signal,
			)
			outcomes.push({
				weights,
				logits: computeHeadLogits(weights, collectRows(features, split.test)),
			})
		}
		return outcomes
	}

	// Fits one head on feature rows, standardized on them, with inverse-frequency class weights.
	async #fit(
		rows: readonly Float32Array[],
		labels: readonly number[],
		penalty: number,
		signal: AbortSignal | undefined,
	): Promise<HeadWeights> {
		const classes = this.#settings.labels.length
		const standard = computeStandard(rows)
		const matrix = buildFeatureMatrix(rows, standard)
		const outputs = computeOutputs(classes)
		const size = outputs * (matrix.columns + 1)
		const task: FitTask = {
			matrix,
			labels,
			weights: computeClassWeights(labels, classes),
			outputs,
			penalty,
		}
		const state: AdamState = {
			model: new Float64Array(size),
			first: new Float64Array(size),
			second: new Float64Array(size),
		}
		const fitted = await this.#descend(task, state, 1, signal)
		return buildHeadWeights(fitted.model, standard, classes)
	}

	// Takes the Adam steps from `step` to FIT_STEPS, yielding the thread and checking the signal before
	// each one.
	async #descend(
		task: FitTask,
		state: AdamState,
		step: number,
		signal: AbortSignal | undefined,
	): Promise<AdamState> {
		if (step > FIT_STEPS) return state
		checkSignal(signal, 'The training')
		await yieldTurn()
		const probabilities = computeProbabilities(state.model, task.matrix, task.outputs)
		const errors = computeErrors(probabilities, task.labels, task.weights, task.outputs)
		const gradient = computeGradient(errors, task.matrix, task.outputs, state.model, task.penalty)
		return this.#descend(task, stepAdam(state, gradient, step, FIT_RATE), step + 1, signal)
	}
}
