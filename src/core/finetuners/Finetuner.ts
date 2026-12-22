import type { JSONRecord } from '@orkestrel/contract'
import type { EmitterInterface } from '@orkestrel/emitter'
import type {
	AdapterOptions,
	Architecture,
	BackwardInterface,
	ChatTemplateInterface,
	Digest,
	ParameterState,
	SectionOptions,
	StepReading,
	TokenizerInterface,
	TokenSpan,
	TrainPlan,
} from '@orkestrel/infer'
import type { TemplateDocument, TemplateTreeInterface } from '@orkestrel/template'
import type {
	Checkpoint,
	CheckpointTarget,
	FinetuneRow,
	FinetunerEventMap,
	FinetunerInterface,
	FinetunerOptions,
	FinetunerResult,
	FinetunerSettings,
	FinetunerStepEvent,
	TrainerSettings,
} from '../types.js'
import { isArray, isSafeInteger, isString, pickDefined } from '@orkestrel/contract'
import { Emitter } from '@orkestrel/emitter'
import {
	Adapter,
	checkSignal,
	digestBytes,
	InferError,
	MemorySource,
	readSection,
	Section,
} from '@orkestrel/infer'
import {
	admitFinetuneRows,
	assignFolds,
	buildAdapterGGUF,
	buildCheckpointGGUF,
	buildSectionGGUF,
	checkFolds,
	checkRowLicence,
	computeFinetuneDatasetDigest,
	computeFinetunerRate,
	computePreferenceScale,
	readCheckpointGGUF,
	resolveFinetunerSettings,
	stateToTarget,
	stepRandom,
	targetToState,
} from '../helpers.js'

/**
 * Drives cross-host LoRA adapter fine-tuning and static surgical or LISA rotating full-rank
 * section retraining over an `@orkestrel/infer` `BackwardInterface`.
 *
 * @remarks
 * Validates options at construction through `resolveFinetunerSettings`, enforces local row
 * provenance through `checkRowProvenance` and prompt-masked tokenization through
 * `admitFinetuneRows` before step 1, partitions group-preserving folds through `assignFolds` and
 * `checkFolds`, advances example ordering deterministically through `stepRandom(rng)`, applies
 * linear warmup with cosine or constant schedules, persists GGUF v3 checkpoints every
 * `checkpoint.every` steps through `stateToTarget`, resumes bit-for-bit through `targetToState` on
 * matching `base` and `dataset` bindings (`BINDING` on mismatch), keeps 3D expert-stacked
 * parameters as `[experts, rows, columns]` across save and resume, emits typed lifecycle events on
 * `emitter`, and honors `AbortSignal` cooperatively with the `ABORT` code.
 *
 * @example
 * ```ts
 * const finetuner = new Finetuner({
 * 	mode: 'adapter',
 * 	backward,
 * 	tokenizer: backbone.tokenizer,
 * 	architecture: backbone.architecture,
 * 	base: backbone.digest,
 * 	rows,
 * 	adapter: { rank: 4, alpha: 8 },
 * })
 * const result = await finetuner.execute()
 * ```
 */
export class Finetuner implements FinetunerInterface {
	readonly #settings: FinetunerSettings
	readonly #backward: BackwardInterface
	readonly #tokenizer: TokenizerInterface
	readonly #architecture: Architecture
	readonly #rows: readonly FinetuneRow[]
	readonly #template:
		| ChatTemplateInterface
		| TemplateTreeInterface
		| TemplateDocument
		| string
		| undefined
	readonly #emitter: Emitter<FinetunerEventMap>
	readonly #active = new Set<symbol>()
	#step = 0
	#epoch = 0
	#cursor = 0
	#rng = 0
	#epochRng = 0
	#order: number[] = []

	/**
	 * Creates a cross-host finetuner over a backward engine, tokenizer, architecture, and rows.
	 *
	 * @param options - The training mode, backward engine, tokenizer, architecture, base digest,
	 * rows, optional template, optimizer/loop/mode/checkpoint settings, and emitter hooks
	 */
	constructor(options: FinetunerOptions) {
		this.#settings = resolveFinetunerSettings(options)
		this.#backward = options.backward
		this.#tokenizer = options.tokenizer
		this.#architecture = options.architecture
		this.#rows = [...options.rows]
		this.#template = options.template
		this.#emitter = new Emitter<FinetunerEventMap>(
			pickDefined({ on: options.on, error: options.error }),
		)
	}

	/** Exposes the typed synchronous lifecycle event emitter. */
	get emitter(): EmitterInterface<FinetunerEventMap> {
		return this.#emitter
	}

	/**
	 * Executes the configured fine-tuning run, resuming from a checkpoint when configured, and
	 * returns the exported immutable weights, GGUF v3 bytes, counters, and step history.
	 *
	 * @param signal - Cancels the run cooperatively; rejects with the `ABORT` code
	 * @returns The completed fine-tuning result
	 */
	async execute(signal?: AbortSignal): Promise<FinetunerResult> {
		checkSignal(signal, 'The fine-tuning')
		if (this.#active.size > 0) {
			throw new InferError(
				'A fine-tuning run is already executing on this finetuner; wait for it to settle before executing again.',
				{ code: 'ARGUMENT' },
			)
		}
		const run = Symbol('execute')
		this.#active.add(run)
		try {
			return await this.#executeRun(signal)
		} finally {
			this.#active.delete(run)
		}
	}

	// Executes one admitted fine-tuning run while holding an active registry token.
	async #executeRun(signal: AbortSignal | undefined): Promise<FinetunerResult> {
		const settings = this.#settings
		if (settings.licences !== undefined) {
			for (const row of this.#rows) {
				checkRowLicence(row.provenance, settings.licences)
			}
		}
		const spans = admitFinetuneRows(
			this.#rows,
			this.#tokenizer,
			settings.loop.limit,
			this.#template,
		)
		const rejectedSpans =
			settings.preference === undefined
				? undefined
				: admitFinetuneRows(
						this.#rows.map((row) => ({ ...row, completion: row.rejected ?? '' })),
						this.#tokenizer,
						settings.loop.limit,
						this.#template,
					)
		const [trainIndices, held] = this.#partitionRows()
		const dataset = await computeFinetuneDatasetDigest(this.#rows)
		checkSignal(signal, 'The fine-tuning')
		const pendingResume = await this.#loadResumeCheckpoint(dataset, signal)
		const plan: TrainPlan = {
			mode: settings.mode,
			segment: settings.loop.segment,
			...pickDefined({
				adapter:
					settings.adapter === undefined
						? undefined
						: { ...settings.adapter, seed: settings.loop.seed },
				// An engine stores a block it rotates out in BF16 when the plan names no format, which rounds
				// weights the run trains again, so the documented F32 default is always named.
				section:
					settings.section === undefined
						? undefined
						: { ...settings.section, format: settings.section.format ?? 'F32' },
			}),
		}
		await this.#backward.configure(plan)
		checkSignal(signal, 'The fine-tuning')

		this.#step = 0
		this.#epoch = 0
		this.#cursor = 0
		this.#rng = settings.loop.seed >>> 0
		this.#epochRng = this.#rng
		this.#order = [...trainIndices]

		const resumed =
			pendingResume === undefined
				? false
				: await this.#applyResumeCheckpoint(pendingResume, trainIndices, signal)
		const stepsPerEpoch = Math.max(1, Math.ceil(trainIndices.length / settings.loop.batch))
		const totalSteps = settings.loop.steps ?? settings.loop.epochs * stepsPerEpoch
		this.#emitter.emit('start', {
			mode: settings.mode,
			step: this.#step,
			epoch: this.#epoch,
			resumed,
			total: totalSteps,
		})

		const history: FinetunerStepEvent[] = []
		const remainingSteps = Math.max(0, totalSteps - this.#step)
		let totalLossWeighted = 0
		let totalTokens = 0
		let epochLossWeighted = 0
		let epochTokens = 0
		for (let stepOffset = 0; stepOffset < remainingSteps; stepOffset += 1) {
			checkSignal(signal, 'The fine-tuning')
			const metered = this.#emitter.count('metric') > 0
			const emitRow = this.#emitter.count('row') > 0
			const begun = metered ? performance.now() : 0
			const [batch, epochFinished] = this.#drawBatch(trainIndices, settings.loop.batch)
			const batchStats =
				settings.preference !== undefined && rejectedSpans !== undefined
					? await this.#accumulatePreferenceBatch({
							batch,
							spans,
							rejectedSpans,
							preference: settings.preference,
							emitRow,
							metered,
							signal,
						})
					: await this.#accumulateSupervisedBatch({
							batch,
							spans,
							emitRow,
							metered,
							signal,
						})
			checkSignal(signal, 'The fine-tuning')
			const nextStep = this.#step + 1
			const rate = computeFinetunerRate(
				nextStep,
				totalSteps,
				settings.optimizer.rate,
				settings.optimizer.warmup,
				settings.optimizer.schedule,
			)
			const updateBegun = metered ? performance.now() : 0
			const norm = await this.#backward.step(
				{
					step: nextStep,
					rate,
					decay: settings.optimizer.decay,
					first: settings.optimizer.first,
					second: settings.optimizer.second,
					epsilon: settings.optimizer.epsilon,
					clip: settings.optimizer.clip,
					scale: batchStats.stepScale,
				},
				signal,
			)
			if (metered) {
				const interval = settings.section?.interval
				const rotates =
					settings.mode === 'section' && interval !== undefined && nextStep % interval === 0
				const finished = performance.now()
				this.#emitter.emit('metric', rotates ? 'rotation' : 'update', finished - updateBegun)
				this.#emitter.emit('metric', 'step', finished - begun)
			}
			this.#step = nextStep
			const stepLoss = batchStats.tokens > 0 ? batchStats.lossWeighted / batchStats.tokens : 0
			totalLossWeighted += batchStats.lossWeighted
			totalTokens += batchStats.tokens
			epochLossWeighted += batchStats.lossWeighted
			epochTokens += batchStats.tokens
			const event: FinetunerStepEvent = {
				step: this.#step,
				epoch: this.#epoch,
				cursor: this.#cursor,
				loss: stepLoss,
				tokens: batchStats.tokens,
				rate,
				norm,
				...pickDefined({
					preference: batchStats.preference,
					wins: batchStats.wins,
				}),
			}
			history.push(event)
			this.#emitter.emit('step', event)
			if (batchStats.rowMetrics !== undefined) {
				for (const metric of batchStats.rowMetrics) {
					const row = this.#rows[metric.index]
					this.#emitter.emit('row', {
						step: this.#step,
						index: metric.index,
						loss: metric.loss,
						count: metric.count,
						...pickDefined({ label: row?.label, group: row?.group }),
					})
				}
			}
			if (epochFinished) {
				this.#emitter.emit('epoch', {
					epoch: this.#epoch,
					step: this.#step,
					loss: epochTokens > 0 ? epochLossWeighted / epochTokens : 0,
				})
				epochLossWeighted = 0
				epochTokens = 0
			}
			if (settings.checkpoint !== undefined && this.#step % settings.checkpoint.every === 0) {
				const checkpointBegun = metered ? performance.now() : 0
				await this.#saveCheckpoint(dataset, signal)
				if (metered) {
					this.#emitter.emit('metric', 'checkpoint', performance.now() - checkpointBegun)
				}
			}
		}

		checkSignal(signal, 'The fine-tuning')
		const exportMetered = this.#emitter.count('metric') > 0
		const exportBegun = exportMetered ? performance.now() : 0
		const exported = await this.#backward.export(signal)
		const loss = totalTokens > 0 ? totalLossWeighted / totalTokens : 0
		const result = await this.#buildExportResult(exported, dataset, loss, history, held, signal)
		if (exportMetered) {
			this.#emitter.emit('metric', 'export', performance.now() - exportBegun)
		}
		this.#emitter.emit('done', result)
		return result
	}

	// Accumulates standard teacher-forced supervised cross-entropy gradients for one batch.
	async #accumulateSupervisedBatch(options: {
		readonly batch: readonly number[]
		readonly spans: readonly TokenSpan[]
		readonly emitRow: boolean
		readonly metered: boolean
		readonly signal: AbortSignal | undefined
	}): Promise<{
		readonly lossWeighted: number
		readonly tokens: number
		readonly stepScale: number
		readonly preference?: number
		readonly wins?: number
		readonly rowMetrics?: ReadonlyArray<{
			readonly index: number
			readonly loss: number
			readonly count: number
		}>
	}> {
		await this.#backward.zero()
		const batchItems = options.batch.flatMap((rowIndex) => {
			const span = options.spans[rowIndex]
			return span === undefined ? [] : [{ rowIndex, span }]
		})
		const readings = await this.#runAccumulateBatch(
			batchItems.map((item) => item.span),
			options.metered,
			options.signal,
		)
		const rowMetrics = options.emitRow
			? batchItems.map((item, slot) => {
					const reading = readings[slot]
					return {
						index: item.rowIndex,
						loss: reading?.loss ?? 0,
						count: reading?.count ?? 0,
					}
				})
			: undefined
		return {
			lossWeighted: readings.reduce((sum, reading) => sum + reading.loss * reading.count, 0),
			tokens: readings.reduce((sum, reading) => sum + reading.count, 0),
			stepScale: 1 / Math.max(1, options.batch.length),
			...pickDefined({ rowMetrics }),
		}
	}

	// Accumulates pairwise ORPO or SimPO preference gradients (1-phase fast path for SimPO batch=1; 2-phase otherwise).
	async #accumulatePreferenceBatch(options: {
		readonly batch: readonly number[]
		readonly spans: readonly TokenSpan[]
		readonly rejectedSpans: readonly TokenSpan[]
		readonly preference: NonNullable<FinetunerSettings['preference']>
		readonly emitRow: boolean
		readonly metered: boolean
		readonly signal: AbortSignal | undefined
	}): Promise<{
		readonly lossWeighted: number
		readonly tokens: number
		readonly stepScale: number
		readonly preference: number
		readonly wins: number
		readonly rowMetrics?: ReadonlyArray<{
			readonly index: number
			readonly loss: number
			readonly count: number
		}>
	}> {
		if (options.preference.loss === 'simpo' && options.batch.length === 1) {
			const rowIndex = options.batch[0]
			const chosenSpan = rowIndex === undefined ? undefined : options.spans[rowIndex]
			const rejectedSpan = rowIndex === undefined ? undefined : options.rejectedSpans[rowIndex]
			if (rowIndex !== undefined && chosenSpan !== undefined && rejectedSpan !== undefined) {
				await this.#backward.zero()
				const readings = await this.#runAccumulateBatch(
					[chosenSpan, { ...rejectedSpan, scale: -1 }],
					options.metered,
					options.signal,
				)
				const chosenReading = readings[0]
				const rejectedReading = readings[1]
				if (chosenReading === undefined || rejectedReading === undefined) {
					throw new InferError(
						'The backward batch call must return one reading per preference span.',
						{ code: 'BINDING', context: { expected: 2, received: readings.length } },
					)
				}
				const chosenLoss = chosenReading.loss
				const rejectedLoss = Math.max(0, -rejectedReading.loss)
				const scaled = computePreferenceScale(chosenLoss, rejectedLoss, options.preference)
				if (scaled.chosen === 0) {
					await this.#backward.zero()
				}
				return {
					lossWeighted: chosenLoss * chosenReading.count,
					tokens: chosenReading.count,
					stepScale: scaled.chosen === 0 ? 1 : scaled.chosen,
					preference: scaled.loss,
					wins: chosenLoss < rejectedLoss ? 1 : 0,
					...pickDefined({
						rowMetrics: options.emitRow
							? [{ index: rowIndex, loss: chosenLoss, count: chosenReading.count }]
							: undefined,
					}),
				}
			}
		}

		// Phase 1: measure current losses on both chosen and rejected completions without stepping weights.
		await this.#backward.zero()
		const pairs = options.batch.flatMap((rowIndex) => {
			const chosenSpan = options.spans[rowIndex]
			const rejectedSpan = options.rejectedSpans[rowIndex]
			return chosenSpan === undefined || rejectedSpan === undefined
				? []
				: [{ rowIndex, chosenSpan, rejectedSpan }]
		})
		const phase1Readings = await this.#runAccumulateBatch(
			pairs.flatMap((pair) => [pair.chosenSpan, pair.rejectedSpan]),
			options.metered,
			options.signal,
		)
		const measured = pairs.flatMap((pair, slot) => {
			const chosenReading = phase1Readings[slot * 2]
			const rejectedReading = phase1Readings[slot * 2 + 1]
			if (chosenReading === undefined || rejectedReading === undefined) return []
			return [
				{
					rowIndex: pair.rowIndex,
					chosenSpan: pair.chosenSpan,
					rejectedSpan: pair.rejectedSpan,
					scale: computePreferenceScale(
						chosenReading.loss,
						rejectedReading.loss,
						options.preference,
					),
					chosenLoss: chosenReading.loss,
					rejectedLoss: rejectedReading.loss,
					chosenCount: chosenReading.count,
				},
			]
		})

		// Phase 2: apply exact analytical signed preference multipliers at unchanged weights.
		await this.#backward.zero()
		const phase2Spans = measured.flatMap((entry) => [
			...(entry.scale.chosen > 0 ? [{ ...entry.chosenSpan, scale: entry.scale.chosen }] : []),
			...(entry.scale.rejected < 0 ? [{ ...entry.rejectedSpan, scale: entry.scale.rejected }] : []),
		])
		await this.#runAccumulateBatch(phase2Spans, options.metered, options.signal)

		const pairCount = Math.max(1, measured.length)
		return {
			lossWeighted: measured.reduce((sum, item) => sum + item.chosenLoss * item.chosenCount, 0),
			tokens: measured.reduce((sum, item) => sum + item.chosenCount, 0),
			stepScale: 1 / pairCount,
			preference: measured.reduce((sum, item) => sum + item.scale.loss, 0) / pairCount,
			wins: measured.filter((item) => item.chosenLoss < item.rejectedLoss).length / pairCount,
			...pickDefined({
				rowMetrics: options.emitRow
					? measured.map((item) => ({
							index: item.rowIndex,
							loss: item.chosenLoss,
							count: item.chosenCount,
						}))
					: undefined,
			}),
		}
	}

	// Accumulates one span group through BackwardInterface.batch and emits per-span accumulate metrics.
	async #runAccumulateBatch(
		spans: readonly TokenSpan[],
		metered: boolean,
		signal: AbortSignal | undefined,
	): Promise<readonly StepReading[]> {
		if (spans.length === 0) return []
		checkSignal(signal, 'The fine-tuning')
		const begun = metered ? performance.now() : 0
		const readings = await this.#backward.batch(spans, signal)
		if (readings.length !== spans.length) {
			throw new InferError('The backward batch call must return one reading per span.', {
				code: 'BINDING',
				context: { expected: spans.length, received: readings.length },
			})
		}
		if (metered) {
			const perSpanMs = Math.max(0, performance.now() - begun) / spans.length
			readings.forEach(() => {
				this.#emitter.emit('metric', 'accumulate', perSpanMs)
			})
		}
		return readings
	}

	// Builds the final adapter or section result and GGUF bytes from the backward engine export.
	async #buildExportResult(
		exported: AdapterOptions | SectionOptions,
		dataset: Digest,
		loss: number,
		history: readonly FinetunerStepEvent[],
		held: readonly number[],
		signal: AbortSignal | undefined,
	): Promise<FinetunerResult> {
		const settings = this.#settings
		if (settings.mode === 'adapter' && 'pairs' in exported) {
			const bytes = buildAdapterGGUF(exported)
			const adapter = new Adapter({ ...exported, digest: await digestBytes(bytes) })
			return {
				mode: 'adapter',
				step: this.#step,
				epoch: this.#epoch,
				cursor: this.#cursor,
				rng: this.#rng,
				dataset,
				loss,
				history,
				held,
				adapter,
				bytes,
			}
		}
		if (settings.mode === 'section' && 'entries' in exported) {
			const format = settings.section?.format ?? 'F32'
			const bytes = buildSectionGGUF(exported, format)
			const section =
				format === 'F32'
					? new Section({ ...exported, digest: await digestBytes(bytes) })
					: new Section(await readSection(new MemorySource(bytes), signal))
			return {
				mode: 'section',
				step: this.#step,
				epoch: this.#epoch,
				cursor: this.#cursor,
				rng: this.#rng,
				dataset,
				loss,
				history,
				held,
				section,
				bytes,
			}
		}
		throw new InferError(
			`The backward engine exported a payload incompatible with mode "${settings.mode}".`,
			{ code: 'FORMAT', context: { mode: settings.mode } },
		)
	}

	// Partitions admitted rows into training and optional held validation indexes preserving groups.
	#partitionRows(): readonly [train: readonly number[], held: readonly number[]] {
		const { folds, fold, seed } = this.#settings.loop
		if (folds === undefined) {
			return [this.#rows.map((_, index) => index), []]
		}
		const uniqueLabels = [...new Set(this.#rows.map((row) => row.label ?? 'default'))]
		const labelOrder = new Map(uniqueLabels.map((label, place) => [label, place]))
		const strata = this.#rows.map((row) => labelOrder.get(row.label ?? 'default') ?? 0)
		const groups = this.#rows.some((row) => row.group !== undefined)
			? this.#rows.map((row) => row.group)
			: undefined
		const assignment = assignFolds(strata, folds, seed, groups)
		const foldSettings: TrainerSettings = {
			depth: this.#architecture.layers,
			labels: uniqueLabels,
			target: undefined,
			folds,
			repeats: 1,
			seed,
			penalties: [0],
		}
		checkFolds(assignment, strata, foldSettings, groups)
		const heldFold = fold ?? 0
		const held = assignment.flatMap((assigned, index) => (assigned === heldFold ? [index] : []))
		const train = assignment.flatMap((assigned, index) => (assigned === heldFold ? [] : [index]))
		if (train.length === 0) {
			throw new InferError(`Holding fold ${heldFold} out of ${folds} leaves no training rows.`, {
				code: 'ARGUMENT',
				context: { fold: heldFold, folds },
			})
		}
		return [train, held]
	}

	// Draws the next batch of training row indexes through incremental Fisher-Yates using stepRandom.
	#drawBatch(
		trainIndices: readonly number[],
		batchSize: number,
	): readonly [batch: readonly number[], epochFinished: boolean] {
		const batch: number[] = []
		let completed = 0
		for (let slot = 0; slot < batchSize; slot += 1) {
			if (this.#cursor === 0) {
				this.#order = [...trainIndices]
				this.#epochRng = this.#rng
			}
			const remaining = this.#order.length - this.#cursor
			const [draw, nextRng] = stepRandom(this.#rng)
			this.#rng = nextRng
			const pick = this.#cursor + Math.floor(draw * remaining)
			const chosen = this.#order[pick] ?? trainIndices[0] ?? 0
			this.#order[pick] = this.#order[this.#cursor] ?? chosen
			this.#order[this.#cursor] = chosen
			batch.push(chosen)
			this.#cursor += 1
			if (this.#cursor >= this.#order.length) {
				this.#cursor = 0
				this.#epoch += 1
				completed += 1
			}
		}
		return [batch, completed > 0]
	}

	// Loads and validates any stored resume checkpoint before touching the backward engine.
	async #loadResumeCheckpoint(
		dataset: Digest,
		signal: AbortSignal | undefined,
	): Promise<Checkpoint | undefined> {
		const checkpoint = this.#settings.checkpoint
		if (checkpoint === undefined || !checkpoint.resume) return undefined
		const entry = await checkpoint.store.load(checkpoint.id, signal)
		if (entry === undefined) return undefined
		const loaded = await readCheckpointGGUF(new MemorySource(entry.bytes), {
			base: this.#settings.base,
			dataset,
			...pickDefined({ signal }),
		})
		if (loaded.mode !== this.#settings.mode) {
			throw new InferError(
				`The checkpoint mode is "${loaded.mode}", not expected "${this.#settings.mode}".`,
				{ code: 'BINDING', context: { expected: this.#settings.mode, actual: loaded.mode } },
			)
		}
		if (loaded.fold !== this.#settings.loop.fold) {
			throw new InferError(
				`The checkpoint fold is ${String(loaded.fold)}, not expected ${String(this.#settings.loop.fold)}.`,
				{ code: 'BINDING', context: { expected: this.#settings.loop.fold, actual: loaded.fold } },
			)
		}
		return loaded
	}

	// Restores validated checkpoint weights, AdamW moments, counters, and permutation state.
	async #applyResumeCheckpoint(
		loaded: Checkpoint,
		trainIndices: readonly number[],
		signal: AbortSignal | undefined,
	): Promise<boolean> {
		const rawInactive = loaded.config['inactive']
		const inactive = new Set<string>(isArray(rawInactive) ? rawInactive.filter(isString) : [])
		const flat = this.#settings.mode === 'section'
		const states: readonly ParameterState[] = loaded.targets.map((target) => {
			const state = targetToState(target, flat)
			return inactive.has(target.name)
				? { ...state, first: new Float32Array(0), second: new Float32Array(0) }
				: state
		})
		await this.#backward.restore(states, signal)
		this.#step = loaded.step
		this.#epoch = loaded.epoch
		this.#cursor = loaded.cursor
		this.#rng = loaded.rng
		const rawEpochRng = loaded.config['epochRng']
		this.#epochRng =
			isSafeInteger(rawEpochRng) && rawEpochRng >= 0 && rawEpochRng <= 0xffff_ffff
				? rawEpochRng
				: loaded.rng
		this.#order = [...trainIndices]
		if (this.#cursor > 0) {
			let replay = this.#epochRng
			for (let pos = 0; pos < this.#cursor && pos < this.#order.length; pos += 1) {
				const remaining = this.#order.length - pos
				const [draw, nextReplay] = stepRandom(replay)
				replay = nextReplay
				const pick = pos + Math.floor(draw * remaining)
				const chosen = this.#order[pick] ?? this.#order[pos] ?? 0
				this.#order[pick] = this.#order[pos] ?? chosen
				this.#order[pos] = chosen
			}
		}
		return true
	}

	// Snapshots active and inactive parameter states into a GGUF v3 checkpoint and persists it.
	async #saveCheckpoint(dataset: Digest, signal: AbortSignal | undefined): Promise<void> {
		const checkpoint = this.#settings.checkpoint
		if (checkpoint === undefined) return
		const step = this.#step
		const epoch = this.#epoch
		const cursor = this.#cursor
		const rng = this.#rng
		const epochRng = this.#epochRng
		const states = await this.#backward.snapshot(signal)
		const inactive = states
			.filter((state) => state.first.length === 0 && state.second.length === 0)
			.map((state) => state.name)
		const targets: readonly CheckpointTarget[] = states.map(stateToTarget)
		const config: JSONRecord = {
			rate: this.#settings.optimizer.rate,
			decay: this.#settings.optimizer.decay,
			first: this.#settings.optimizer.first,
			second: this.#settings.optimizer.second,
			epsilon: this.#settings.optimizer.epsilon,
			clip: this.#settings.optimizer.clip,
			warmup: this.#settings.optimizer.warmup,
			schedule: this.#settings.optimizer.schedule,
			batch: this.#settings.loop.batch,
			epochs: this.#settings.loop.epochs,
			epochRng,
			...(inactive.length === 0 ? {} : { inactive }),
		}
		const record: Checkpoint = {
			mode: this.#settings.mode,
			base: this.#settings.base,
			dataset,
			step,
			epoch,
			cursor,
			seed: this.#settings.loop.seed,
			rng,
			...pickDefined({ fold: this.#settings.loop.fold }),
			config,
			targets,
		}
		const bytes = buildCheckpointGGUF(record)
		await checkpoint.store.save({ id: checkpoint.id, bytes }, signal)
		this.#emitter.emit('checkpoint', {
			id: checkpoint.id,
			step,
			epoch,
			bytes: bytes.byteLength,
		})
	}
}
