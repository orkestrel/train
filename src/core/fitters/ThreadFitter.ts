import type { HeadWeights, ThreadHostInterface } from '@orkestrel/infer'
import type { FitJob, FitSetup, FitterContext, FitterInterface } from '../types.js'
import { checkSignal, InferError, yieldTurn } from '@orkestrel/infer'
import { FIT_BATCH, FIT_PROGRAM, FIT_SLICE, FIT_SLOTS } from '../constants.js'
import { buildFitSetup, checkFitJobs, checkFitterContext, readFitWeights } from '../helpers.js'

/**
 * Fits one head per job across the worker threads of a host, over one shared copy of the rows.
 *
 * @remarks
 * The fitter owns its host: `start` copies the context's features and labels into shared memory once
 * and starts the host's workers on `FIT_PROGRAM`, and `destroy` stops the workers and destroys the
 * host. `fit` writes each batch's jobs into the shared job regions, wakes the workers, and waits in
 * the host's `wait` for slices of `FIT_SLICE` milliseconds, yielding a turn and reading the signal
 * between them. Each worker claims job indexes through `Atomics.add` and fits each claimed job whole,
 * through the same arithmetic as `SerialFitter`, into the job's own result slot, so the heads are read
 * by job index and are byte-identical to `SerialFitter`'s at any worker count and in any completion
 * order. A list longer than the regions hold, `FIT_BATCH` jobs or the host's size if more, runs in
 * batches.
 *
 * Construction refuses a host without `SharedArrayBuffer`, such as a page that is not
 * `crossOriginIsolated`, with the `HOST` code. `start` checks the context as `checkFitterContext`
 * states and rejects as the host's `start` does, the `HOST` and `THREAD` codes included. `fit` checks
 * the jobs as `checkFitJobs` states. On abort, `fit` halts every worker at its next Adam step and
 * rejects with the `ABORT` code; a job that throws on its worker halts every worker and fails the call
 * with the `THREAD` code, naming the job and its text. After either, and after a failed start, `fit`
 * throws with the `THREAD` code, so destroy the fitter. A second `start` throws with the `ARGUMENT`
 * code, as does a `fit` before `start`; after `destroy`, both throw with the `DESTROYED` code. No job
 * is bounded by time: a worker that dies without reporting, such as one the host's memory limit ends,
 * leaves `fit` waiting until the signal aborts.
 *
 * @example
 * ```ts
 * const fitter = new ThreadFitter(createNodeThreadHost({ size: 4 }))
 * await fitter.start({ features, labels: [0, 0, 1, 1], classes: 2 })
 * const [head] = await fitter.fit([{ rows: [0, 1, 2, 3], penalty: 0.1 }])
 * await fitter.destroy()
 * ```
 */
export class ThreadFitter implements FitterInterface {
	readonly #host: ThreadHostInterface
	readonly #active = new Set<symbol>()
	#setup: FitSetup | undefined
	#destroyed = false

	/**
	 * Creates a fitter over a thread host it then owns.
	 *
	 * @param host - The host whose workers run the jobs
	 */
	constructor(host: ThreadHostInterface) {
		if (typeof SharedArrayBuffer !== 'function') {
			throw new InferError(
				'A thread fitter shares its rows with the workers through a SharedArrayBuffer, which this host lacks; on a page, serve the document with Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp, or fit without threads.',
				{ code: 'HOST' },
			)
		}
		this.#host = host
	}

	/**
	 * Copies the rows into shared memory and starts the host's workers on them.
	 *
	 * @param context - The features, the labels, and the label count
	 * @param signal - Cancels the start; it then rejects with the `ABORT` code
	 */
	async start(context: FitterContext, signal?: AbortSignal): Promise<void> {
		if (this.#destroyed) {
			throw new InferError('The fitter has been destroyed.', { code: 'DESTROYED' })
		}
		if (this.#setup !== undefined) {
			throw new InferError('The fitter has already started; destroy it and create another.', {
				code: 'ARGUMENT',
			})
		}
		checkFitterContext(context)
		checkSignal(signal, 'The fit start')
		const setup = buildFitSetup(context, Math.max(FIT_BATCH, this.#host.size))
		this.#setup = setup
		await this.#host.start(FIT_PROGRAM, setup, signal)
		if (this.#destroyed) {
			const control = new Int32Array(setup.control)
			Atomics.store(control, FIT_SLOTS.halt, 1)
			Atomics.notify(control, FIT_SLOTS.idle)
			await this.#host.destroy()
			throw new InferError('The fitter has been destroyed.', { code: 'DESTROYED' })
		}
	}

	/**
	 * Fits one head per job across the workers and returns the heads in job order.
	 *
	 * @param jobs - The fits to run
	 * @param signal - Cancels the fits; they then reject with the `ABORT` code
	 * @returns Each job's head weights, in job order
	 */
	async fit(jobs: readonly FitJob[], signal?: AbortSignal): Promise<readonly HeadWeights[]> {
		const setup = this.#setup
		if (setup === undefined) {
			throw this.#destroyed
				? new InferError('The fitter has been destroyed.', { code: 'DESTROYED' })
				: new InferError('The fitter has not started; start it with the rows its jobs read.', {
						code: 'ARGUMENT',
					})
		}
		const control = new Int32Array(setup.control)
		if (Atomics.load(control, FIT_SLOTS.ready) < this.#host.size) {
			throw new InferError(
				'Not every worker of the thread fitter is running, because its start failed; destroy it and create another.',
				{ code: 'THREAD' },
			)
		}
		if (Atomics.load(control, FIT_SLOTS.halt) !== 0) {
			throw new InferError(
				'The thread fitter halted its workers after an abort or a failed job; destroy it and create another.',
				{ code: 'THREAD' },
			)
		}
		if (this.#active.size > 0) {
			throw new InferError(
				'A fit batch is already running on this thread fitter; wait for it to settle before starting another.',
				{ code: 'ARGUMENT' },
			)
		}
		checkFitJobs(jobs, new Int32Array(setup.labels), setup.classes)
		checkSignal(signal, 'The fit')
		const firsts = Array.from(
			{ length: Math.ceil(jobs.length / setup.capacity) },
			(_, batch) => batch * setup.capacity,
		)
		const run = Symbol('fit')
		this.#active.add(run)
		try {
			const batches: Array<readonly HeadWeights[]> = []
			for (const first of firsts) {
				batches.push(
					await this.#run(setup, jobs.slice(first, first + setup.capacity), first, signal),
				)
			}
			return batches.flat()
		} finally {
			this.#active.delete(run)
		}
	}

	/** Halts the workers and destroys the host; a second call does nothing. */
	async destroy(): Promise<void> {
		this.#destroyed = true
		const setup = this.#setup
		this.#setup = undefined
		if (setup !== undefined) {
			const control = new Int32Array(setup.control)
			Atomics.store(control, FIT_SLOTS.halt, 1)
			Atomics.notify(control, FIT_SLOTS.idle)
		}
		await this.#host.destroy()
	}

	// Posts one batch of jobs, waits until every worker has claimed past its last job, and reads each
	// job's head from its own result slot.
	async #run(
		setup: FitSetup,
		batch: readonly FitJob[],
		first: number,
		signal: AbortSignal | undefined,
	): Promise<readonly HeadWeights[]> {
		const control = new Int32Array(setup.control)
		const chosen = batch.map((job) => new Set(job.rows))
		new Uint8Array(setup.members).set(
			Uint8Array.from({ length: batch.length * setup.rows }, (_, flat) =>
				chosen[Math.floor(flat / setup.rows)]?.has(flat % setup.rows) === true ? 1 : 0,
			),
		)
		new Float64Array(setup.penalties).set(batch.map((job) => job.penalty))
		Atomics.store(control, FIT_SLOTS.count, batch.length)
		Atomics.store(control, FIT_SLOTS.next, 0)
		Atomics.store(control, FIT_SLOTS.idle, 0)
		Atomics.add(control, FIT_SLOTS.generation, 1)
		Atomics.notify(control, FIT_SLOTS.generation)
		await this.#wait(control, signal)
		const fault = Atomics.load(control, FIT_SLOTS.fault)
		if (fault !== 0) {
			const units = new Uint16Array(setup.message)
			const end = units.indexOf(0)
			const text = String.fromCharCode(...units.subarray(0, end < 0 ? units.length : end))
			throw new InferError(`Fit job ${first + fault - 1} threw on a worker thread: ${text}`, {
				code: 'THREAD',
				context: { job: first + fault - 1 },
			})
		}
		const results = new Float64Array(setup.results)
		return batch.map((_, job) => readFitWeights(results, job, setup))
	}

	// Blocks in the host's wait in slices until every worker is idle, yielding a turn between slices and
	// halting the workers when the signal aborts.
	async #wait(control: Int32Array, signal: AbortSignal | undefined): Promise<void> {
		for (;;) {
			if (this.#destroyed) {
				throw new InferError('The fitter has been destroyed.', { code: 'DESTROYED' })
			}
			const idle = Atomics.load(control, FIT_SLOTS.idle)
			if (idle >= this.#host.size) return
			this.#host.wait(control, FIT_SLOTS.idle, idle, FIT_SLICE)
			await yieldTurn()
			if (this.#destroyed) {
				throw new InferError('The fitter has been destroyed.', { code: 'DESTROYED' })
			}
			if (signal?.aborted === true) {
				Atomics.store(control, FIT_SLOTS.halt, 1)
				checkSignal(signal, 'The fit')
			}
		}
	}
}
