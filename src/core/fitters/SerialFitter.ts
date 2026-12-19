import type { HeadWeights } from '@orkestrel/infer'
import type { AdamState, FitJob, FitTask, FitterContext, FitterInterface } from '../types.js'
import { checkSignal, InferError, yieldTurn } from '@orkestrel/infer'
import { FIT_RATE, FIT_STEPS } from '../constants.js'
import {
	buildFeatureMatrix,
	buildHeadWeights,
	checkFitJobs,
	checkFitterContext,
	collectRows,
	computeClassWeights,
	computeErrors,
	computeGradient,
	computeOutputs,
	computeProbabilities,
	computeStandard,
	stepAdam,
} from '../helpers.js'

/**
 * Fits one head per job in turn on the calling thread.
 *
 * @remarks
 * The trainer's default fitter. `start` checks the context as `checkFitterContext` states and keeps
 * its own copy of the rows. `fit` checks the jobs as `checkFitJobs` states, then fits each job on its
 * rows, standardized on them, with inverse-frequency class weights, by `FIT_STEPS` full-batch Adam
 * steps at `FIT_RATE` from zero, yielding the thread and checking the signal before each step; on
 * abort it rejects with the `ABORT` code. A second `start` throws with the `ARGUMENT` code, as does a
 * `fit` before `start`; after `destroy`, both throw with the `DESTROYED` code.
 *
 * @example
 * ```ts
 * const fitter = new SerialFitter()
 * await fitter.start({ features, labels: [0, 0, 1, 1], classes: 2 })
 * const [head] = await fitter.fit([{ rows: [0, 1, 2, 3], penalty: 0.1 }])
 * await fitter.destroy()
 * ```
 */
export class SerialFitter implements FitterInterface {
	#context: FitterContext | undefined
	#destroyed = false

	/**
	 * Takes the rows every later fit reads.
	 *
	 * @param context - The features, the labels, and the label count
	 * @param signal - Cancels the start; it then rejects with the `ABORT` code
	 */
	async start(context: FitterContext, signal?: AbortSignal): Promise<void> {
		if (this.#destroyed) {
			throw new InferError('The fitter has been destroyed.', { code: 'DESTROYED' })
		}
		if (this.#context !== undefined) {
			throw new InferError('The fitter has already started; destroy it and create another.', {
				code: 'ARGUMENT',
			})
		}
		checkFitterContext(context)
		checkSignal(signal, 'The fit start')
		this.#context = {
			features: context.features.map((feature) => Float32Array.from(feature)),
			labels: [...context.labels],
			classes: context.classes,
		}
	}

	/**
	 * Fits one head per job and returns the heads in job order.
	 *
	 * @param jobs - The fits to run
	 * @param signal - Cancels the fits; they then reject with the `ABORT` code
	 * @returns Each job's head weights, in job order
	 */
	async fit(jobs: readonly FitJob[], signal?: AbortSignal): Promise<readonly HeadWeights[]> {
		const context = this.#context
		if (context === undefined) {
			throw this.#destroyed
				? new InferError('The fitter has been destroyed.', { code: 'DESTROYED' })
				: new InferError('The fitter has not started; start it with the rows its jobs read.', {
						code: 'ARGUMENT',
					})
		}
		checkFitJobs(jobs, context.labels, context.classes)
		checkSignal(signal, 'The fit')
		const heads: HeadWeights[] = []
		for (const job of jobs) heads.push(await this.#fit(context, job, signal))
		return heads
	}

	/** Releases the rows; a second call does nothing. */
	async destroy(): Promise<void> {
		this.#destroyed = true
		this.#context = undefined
	}

	// Fits one job on its rows, standardized on them, with inverse-frequency class weights.
	async #fit(
		context: FitterContext,
		job: FitJob,
		signal: AbortSignal | undefined,
	): Promise<HeadWeights> {
		const rows = collectRows(context.features, job.rows)
		const labels = collectRows(context.labels, job.rows)
		const standard = computeStandard(rows)
		const matrix = buildFeatureMatrix(rows, standard)
		const outputs = computeOutputs(context.classes)
		const size = outputs * (matrix.columns + 1)
		const task: FitTask = {
			matrix,
			labels,
			weights: computeClassWeights(labels, context.classes),
			outputs,
			penalty: job.penalty,
		}
		const state: AdamState = {
			model: new Float64Array(size),
			first: new Float64Array(size),
			second: new Float64Array(size),
		}
		const fitted = await this.#descend(task, state, 1, signal)
		return buildHeadWeights(fitted.model, standard, context.classes)
	}

	// Takes the Adam steps from `step` to FIT_STEPS, yielding the thread and checking the signal before
	// each one.
	async #descend(
		task: FitTask,
		state: AdamState,
		step: number,
		signal: AbortSignal | undefined,
	): Promise<AdamState> {
		if (this.#destroyed) {
			throw new InferError('The fitter has been destroyed.', { code: 'DESTROYED' })
		}
		if (step > FIT_STEPS) return state
		checkSignal(signal, 'The fit')
		await yieldTurn()
		if (this.#destroyed) {
			throw new InferError('The fitter has been destroyed.', { code: 'DESTROYED' })
		}
		const probabilities = computeProbabilities(state.model, task.matrix, task.outputs)
		const errors = computeErrors(probabilities, task.labels, task.weights, task.outputs)
		const gradient = computeGradient(errors, task.matrix, task.outputs, state.model, task.penalty)
		return this.#descend(task, stepAdam(state, gradient, step, FIT_RATE), step + 1, signal)
	}
}
