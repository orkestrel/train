import type { JudgeQuestion } from '@orkestrel/agent'
import type {
	BackboneInterface,
	Calibration,
	HeadRecord,
	ThreadHostInterface,
} from '@orkestrel/infer'
import type {
	FitterInterface,
	FoldOutcome,
	FoldSplit,
	TrainerInterface,
	TrainerOptions,
	TrainerResult,
	TrainerRow,
	TrainerSelection,
	TrainerSettings,
} from '../types.js'
import { buildHeadGGUF, checkSignal, computeSignature, InferError } from '@orkestrel/infer'
import { SerialFitter } from '../fitters/SerialFitter.js'
import { ThreadFitter } from '../fitters/ThreadFitter.js'
import {
	admitRows,
	assignFolds,
	buildOperatingTable,
	buildSplits,
	checkFolds,
	checkLabels,
	collectRows,
	computeAccuracy,
	computeDatasetDigest,
	computeDistributions,
	computeHeadLogits,
	computeLabelAUCs,
	encodeStates,
	extractScores,
	fitCalibration,
	inferRowLabels,
	inferStrata,
	poolOutcomes,
	resolveTrainerSettings,
	selectPenalty,
} from '../helpers.js'

/**
 * Fits and calibrates a frozen-feature decision head over an `@orkestrel/infer` backbone's features, and writes
 * the head file `@orkestrel/infer`'s `createHead` loads.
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
 * Every penalty's inner fits run as one batch of independent jobs, and every repeat's fold fits as
 * another. Without the `threads` option, a `SerialFitter` runs them in turn on the calling thread.
 * With it, the trainer calls `threads` once per `execute`, before the first forward, and runs the
 * batches through a `ThreadFitter` over the host it returns; the result is byte-identical. The
 * trainer owns that host: it destroys it before `execute` settles, on every path. It never holds a
 * host it did not create, so it destroys none.
 *
 * Every refusal rejects with a `InferError`: the `ARGUMENT` code for rows `admitRows`,
 * `inferRowLabels`, `checkLabels`, `checkFolds`, or `encodeStates` refuses; the `HOST` code, before
 * any forward, when `threads` is given on a host without `SharedArrayBuffer`; the codes the host's
 * own `start` rejects with, after the forwards; and the `ABORT` code when the signal aborts, checked
 * before the rows are read, before each forward, before the fits start, and before each optimizer
 * step of a head fit, or between the slices a threaded fit waits in. The constructor throws as
 * `resolveTrainerSettings` states.
 *
 * @example
 * ```ts
 * const trainer = new Trainer({ backbone, depth: 18, question, target: 'correction' })
 * const result = await trainer.execute(rows, signal)
 * const head = await createHead(new MemorySource(result.bytes), { backbone })
 * ```
 */
export class Trainer implements TrainerInterface {
	readonly #backbone: BackboneInterface
	readonly #question: JudgeQuestion
	readonly #settings: TrainerSettings
	readonly #threads: (() => ThreadHostInterface) | undefined

	/**
	 * Creates a trainer over a backbone and a question.
	 *
	 * @param options - The backbone, the depth, the question, the cross-validation settings, and the
	 * thread host factory
	 */
	constructor(options: TrainerOptions) {
		this.#settings = resolveTrainerSettings(options)
		this.#backbone = options.backbone
		this.#question = options.question
		this.#threads = options.threads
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
		const admitted = admitRows(rows)
		const labels = inferRowLabels(admitted, settings)
		checkLabels(labels, settings)
		const strata = inferStrata(admitted)
		const groups = admitted.some((row) => row.group !== undefined)
			? admitted.map((row) => row.group)
			: undefined
		const assignments = Array.from({ length: settings.repeats }, (_, repeat) =>
			assignFolds(strata, settings.folds, settings.seed + repeat, groups),
		)
		for (const assignment of assignments) checkFolds(assignment, labels, settings, groups)
		const tokens = encodeStates(admitted, this.#backbone.tokenizer, this.#backbone.limit)
		const fitter = await this.#createFitter()
		try {
			const features = await this.#extract(tokens, signal)
			await fitter.start({ features, labels, classes: settings.labels.length }, signal)
			return await this.#train(admitted, labels, assignments, features, fitter, signal)
		} finally {
			await fitter.destroy()
		}
	}

	// Creates the fitter one execute runs its fits through, destroying the host it created when the
	// thread fitter refuses that host.
	async #createFitter(): Promise<FitterInterface> {
		const threads = this.#threads
		if (threads === undefined) return new SerialFitter()
		const host = threads()
		try {
			return new ThreadFitter(host)
		} catch (error) {
			await host.destroy()
			throw error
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

	// Chooses the penalty, cross-validates every repeat, calibrates the held head, and writes its file.
	async #train(
		admitted: readonly TrainerRow[],
		labels: readonly number[],
		assignments: ReadonlyArray<readonly number[]>,
		features: readonly Float32Array[],
		fitter: FitterInterface,
		signal: AbortSignal | undefined,
	): Promise<TrainerResult> {
		const settings = this.#settings
		const backbone = this.#backbone
		const [primary = []] = assignments
		const selection =
			settings.penalties.length > 1
				? await this.#select(fitter, features, labels, primary, signal)
				: []
		const penalty = selection.length > 0 ? selectPenalty(selection) : (settings.penalties[0] ?? 0)
		const splits = assignments.map((assignment) =>
			buildSplits(assignment, settings.folds, undefined),
		)
		const [fitted = []] = await this.#validate(fitter, features, splits.flat(), [penalty], signal)
		const repeats = splits.map((_, repeat) =>
			fitted.slice(repeat * settings.folds, (repeat + 1) * settings.folds),
		)
		const all = admitted.map((_, row) => row)
		const classes = settings.labels.length
		const identity: Calibration = { temperature: 1, bias: settings.labels.map(() => 0) }
		const pooled = splits.map((repeat, index) =>
			poolOutcomes(
				repeat,
				(repeats[index] ?? []).map((outcome) => outcome.logits),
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
			throw new InferError('The first repeat fitted no fold to keep.', { code: 'ARGUMENT' })
		}
		const held = primary.flatMap((fold, row) => (fold === 0 ? [row] : []))
		const calibration = fitCalibration(
			computeHeadLogits(deployed.weights, collectRows(features, held)),
			collectRows(labels, held),
			classes,
			backbone.strict,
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

	// Reads each penalty's mean label AUC over the first repeat's folds but the held one, inside the
	// rows the head fits on.
	async #select(
		fitter: FitterInterface,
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
		const groups = await this.#validate(fitter, features, splits, settings.penalties, signal)
		return settings.penalties.map((penalty, index) => {
			const distributions = computeDistributions(
				poolOutcomes(
					splits,
					(groups[index] ?? []).map((outcome) => outcome.logits),
					fitted,
					classes,
				),
				classes,
				identity,
				this.#backbone.strict,
			)
			const aucs = computeLabelAUCs(distributions, collectRows(labels, fitted), classes)
			return { penalty, auc: aucs.reduce((sum, auc) => sum + auc, 0) / aucs.length }
		})
	}

	// Fits one head per penalty and split as one batch, penalty by penalty, and scores each split's rows
	// through its head; returns each penalty's outcomes in split order.
	async #validate(
		fitter: FitterInterface,
		features: readonly Float32Array[],
		splits: readonly FoldSplit[],
		penalties: readonly number[],
		signal: AbortSignal | undefined,
	): Promise<ReadonlyArray<readonly FoldOutcome[]>> {
		const jobs = penalties.flatMap((penalty) =>
			splits.map((split) => ({ rows: split.train, penalty })),
		)
		const heads = await fitter.fit(jobs, signal)
		return penalties.map((_, group) =>
			splits.map((split, index) => {
				const weights = heads[group * splits.length + index]
				if (weights === undefined) {
					throw new InferError(
						`The fitter returned ${heads.length} heads for ${jobs.length} jobs.`,
						{ code: 'ARGUMENT' },
					)
				}
				return { weights, logits: computeHeadLogits(weights, collectRows(features, split.test)) }
			}),
		)
	}
}
