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
	TokenizerInterface,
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
import { isArray, isSafeInteger, isString } from '@orkestrel/contract'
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
	computeFinetuneDatasetDigest,
	computeFinetunerRate,
	readCheckpointGGUF,
	resolveFinetunerSettings,
	stepRandom,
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
 * `checkpoint.every` steps, resumes bit-for-bit on matching `base` and `dataset` bindings
 * (`BINDING` on mismatch), emits typed lifecycle events on `emitter`, and honors `AbortSignal`
 * cooperatively with the `ABORT` code.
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
		this.#emitter = new Emitter<FinetunerEventMap>({
			...(options.on === undefined ? {} : { on: options.on }),
			...(options.error === undefined ? {} : { error: options.error }),
		})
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
		const settings = this.#settings
		const spans = admitFinetuneRows(
			this.#rows,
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
			...(settings.adapter === undefined
				? {}
				: { adapter: { ...settings.adapter, seed: settings.loop.seed } }),
			...(settings.section === undefined ? {} : { section: settings.section }),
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
			const begun = metered ? performance.now() : 0
			const [batch, epochFinished] = this.#drawBatch(trainIndices, settings.loop.batch)
			await this.#backward.zero()
			let batchLossWeighted = 0
			let batchTokens = 0
			for (let slot = 0; slot < batch.length; slot += 1) {
				checkSignal(signal, 'The fine-tuning')
				const rowIndex = batch[slot]
				const span = rowIndex === undefined ? undefined : spans[rowIndex]
				if (span === undefined) continue
				const accumulateBegun = metered ? performance.now() : 0
				const reading = await this.#backward.accumulate(span, signal)
				if (metered) {
					this.#emitter.emit('metric', 'accumulate', performance.now() - accumulateBegun)
				}
				batchLossWeighted += reading.loss * reading.count
				batchTokens += reading.count
			}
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
					scale: 1 / batch.length,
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
			const stepLoss = batchTokens > 0 ? batchLossWeighted / batchTokens : 0
			totalLossWeighted += batchLossWeighted
			totalTokens += batchTokens
			epochLossWeighted += batchLossWeighted
			epochTokens += batchTokens
			const event: FinetunerStepEvent = {
				step: this.#step,
				epoch: this.#epoch,
				cursor: this.#cursor,
				loss: stepLoss,
				tokens: batchTokens,
				rate,
				norm,
			}
			history.push(event)
			this.#emitter.emit('step', event)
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
			...(signal === undefined ? {} : { signal }),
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
		const states: readonly ParameterState[] = loaded.targets.map((target) => {
			const shape =
				this.#settings.mode === 'section' && target.rows === 1
					? [target.columns]
					: [target.rows, target.columns]
			if (inactive.has(target.name)) {
				return {
					name: target.name,
					shape,
					values: target.parameters,
					first: new Float32Array(0),
					second: new Float32Array(0),
				}
			}
			return {
				name: target.name,
				shape,
				values: target.parameters,
				first: target.first,
				second: target.second,
			}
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
		const states = await this.#backward.snapshot(signal)
		const inactive: string[] = []
		const targets: readonly CheckpointTarget[] = states.map((state) => {
			const rows = state.shape.length === 1 ? 1 : (state.shape[0] ?? 1)
			const columns = state.shape.length === 1 ? (state.shape[0] ?? 1) : (state.shape[1] ?? 1)
			const isInactive = state.first.length === 0 && state.second.length === 0
			if (isInactive) inactive.push(state.name)
			return {
				name: state.name,
				rows,
				columns,
				parameters: state.values,
				first: isInactive ? new Float32Array(state.values.length) : state.first,
				second: isInactive ? new Float32Array(state.values.length) : state.second,
			}
		})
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
			epochRng: this.#epochRng,
			...(inactive.length === 0 ? {} : { inactive }),
		}
		const record: Checkpoint = {
			mode: this.#settings.mode,
			base: this.#settings.base,
			dataset,
			step: this.#step,
			epoch: this.#epoch,
			cursor: this.#cursor,
			seed: this.#settings.loop.seed,
			rng: this.#rng,
			...(this.#settings.loop.fold === undefined ? {} : { fold: this.#settings.loop.fold }),
			config,
			targets,
		}
		const bytes = buildCheckpointGGUF(record)
		await checkpoint.store.save({ id: checkpoint.id, bytes }, signal)
		this.#emitter.emit('checkpoint', {
			id: checkpoint.id,
			step: this.#step,
			epoch: this.#epoch,
			bytes: bytes.byteLength,
		})
	}
}
