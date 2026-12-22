import type { AdapterOptions, SectionOptions, TrainPlan } from '@orkestrel/infer'
import type {
	FinetuneRow,
	FinetunerCheckpointEvent,
	FinetunerRowEvent,
	FinetunerStepEvent,
	TrainMetricName,
} from '@src/core'
import {
	ChatTemplate,
	digestBytes,
	isInferError,
	MemorySource,
	readAdapter,
	readGGUFHeader,
	readSection,
	widenTensor,
} from '@orkestrel/infer'
import { compileTemplate } from '@orkestrel/template'
import { captureError, captureProduction, createRecorder, requireValue } from '@orkestrel/test'
import {
	buildCheckpointGGUF,
	computeFinetuneDatasetDigest,
	encodeGGUFValues,
	Finetuner,
	readCheckpointGGUF,
	readSectionGGUF,
	TRAIN_METRICS,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildFinetuneRows,
	buildSectionFinetunerOptions,
	buildSeededTinyBase,
	buildTinyBase,
	createCountingBatchProxy,
	createFailingCheckpointStore,
	createGatedCheckpointStore,
	createKernelBackwardHandle,
	createMemoryCheckpointStore,
	createQuotaCheckpointStore,
	createSequentialBatchProxy,
	extractCode,
	FINETUNE_LOCAL_PROVENANCE,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
	TINY_MOE_ARCHITECTURE,
	viewBytes,
	wrapFailingExportBackward,
} from '../../../setup.js'

const CONVERGENCE_LLAMA = {
	...TINY_ARCHITECTURE,
	dimension: 32,
	width: 64,
	queries: 4,
	groups: 2,
	head: 8,
	rotary: 8,
} as const

const CONVERGENCE_QWEN35 = {
	...TINY_HYBRID_ARCHITECTURE,
	dimension: 32,
	width: 64,
	queries: 4,
	groups: 2,
	head: 8,
	rotary: 4,
	delta: {
		interval: 2,
		keys: 2,
		values: 4,
		head: 8,
		taps: 4,
	},
} as const

describe('Finetuner', () => {
	it.for([
		{ name: 'tiny-llama', architecture: CONVERGENCE_LLAMA, mode: 'adapter' as const },
		{ name: 'tiny-qwen35', architecture: CONVERGENCE_QWEN35, mode: 'adapter' as const },
		{ name: 'tiny-llama-section', architecture: CONVERGENCE_LLAMA, mode: 'section' as const },
		{
			name: 'tiny-qwen35-section',
			architecture: CONVERGENCE_QWEN35,
			mode: 'section' as const,
		},
	])(
		'decreases loss over 20 AdamW steps and preserves base GGUF SHA-256 immutability on $name',
		async ({ architecture, mode }) => {
			const baseBytes = buildSeededTinyBase(architecture)
			const beforeDigest = await digestBytes(baseBytes)
			const handle = await createKernelBackwardHandle(baseBytes)
			try {
				const rows = buildFinetuneRows(2)
				const events: FinetunerStepEvent[] = []
				const epochs: number[] = []
				const starts: number[] = []
				const finetuner = new Finetuner({
					mode,
					backward: handle.backward,
					tokenizer: handle.tokenizer,
					architecture: handle.architecture,
					base: handle.base,
					rows,
					...(mode === 'adapter'
						? { adapter: { rank: 4, alpha: 8 } }
						: {
								section: {
									blocks: 1,
									interval: 5,
									targets: ['ffn_gate', 'ffn_up', 'ffn_down', 'output'],
									norms: true,
								},
							}),
					optimizer: { rate: 0.05, warmup: 2, schedule: 'cosine', clip: 2, decay: 0 },
					loop: { epochs: 20, batch: 2, steps: 20, seed: 29 },
				})
				finetuner.emitter.on('start', (event) => {
					starts.push(event.total)
				})
				finetuner.emitter.on('step', (event) => {
					events.push(event)
				})
				finetuner.emitter.on('epoch', (event) => {
					epochs.push(event.epoch)
				})

				const result = await finetuner.execute()
				const afterDigest = await digestBytes(baseBytes)
				expect(afterDigest).toBe(beforeDigest)
				expect(starts).toStrictEqual([20])
				expect(events).toHaveLength(20)
				expect(epochs.length).toBeGreaterThanOrEqual(6)
				expect(result.step).toBe(20)
				const initialLoss = requireValue(result.history[0]).loss
				const finalLoss = requireValue(result.history.at(-1)).loss
				expect(finalLoss).toBeLessThan(0.6 * initialLoss)
				expect(result.bytes.byteLength).toBeGreaterThan(0)
				expect(result.adapter !== undefined).toBe(mode === 'adapter')
				expect(result.section !== undefined).toBe(mode === 'section')
				const parsedSection =
					mode === 'section'
						? await readSectionGGUF(new MemorySource(result.bytes), { base: handle.base })
						: undefined
				expect(parsedSection?.entries.map((entry) => entry.name)).toStrictEqual(
					result.section?.entries.map((entry) => entry.name),
				)
				expect(
					result.section === undefined ||
						result.section.entries.some((entry) => entry.name.includes('norm')),
				).toBe(true)
			} finally {
				await handle.destroy()
			}
		},
	)

	it.for([
		{
			label: 'adapter',
			mode: 'adapter' as const,
			section: undefined,
		},
		{
			label: 'section-static',
			mode: 'section' as const,
			section: { layers: [0] as const, targets: ['ffn_down'] as const, norms: true },
		},
		{
			label: 'section-lisa',
			mode: 'section' as const,
			section: {
				blocks: 1,
				interval: 3,
				targets: ['ffn_down'] as const,
				norms: true,
			},
		},
	])(
		'matches uninterrupted 10 steps bit-for-bit after 5+save+restore+5 resume in $label mode and catches tampered rng',
		async ({ mode, section }) => {
			const baseBytes = buildTinyBase()
			const rows = buildFinetuneRows(6)
			const store = createMemoryCheckpointStore()
			const checkpointId = `run-${mode}-${section?.blocks === undefined ? 'static' : 'lisa'}`

			const fullHandle = await createKernelBackwardHandle(baseBytes)
			const firstHandle = await createKernelBackwardHandle(baseBytes)
			const secondHandle = await createKernelBackwardHandle(baseBytes)
			const tamperedHandle = await createKernelBackwardHandle(baseBytes)
			const modeOptions =
				mode === 'adapter'
					? { adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] as const } }
					: { section }
			try {
				const uninterrupted = await new Finetuner({
					mode,
					backward: fullHandle.backward,
					tokenizer: fullHandle.tokenizer,
					architecture: fullHandle.architecture,
					base: fullHandle.base,
					rows,
					...modeOptions,
					optimizer: { rate: 0.015, warmup: 2, schedule: 'cosine', clip: 1, decay: 0 },
					loop: { epochs: 10, batch: 2, steps: 10, seed: 47 },
				}).execute()

				const savedEvents: FinetunerCheckpointEvent[] = []
				const firstRun = new Finetuner({
					mode,
					backward: firstHandle.backward,
					tokenizer: firstHandle.tokenizer,
					architecture: firstHandle.architecture,
					base: firstHandle.base,
					rows,
					...modeOptions,
					optimizer: { rate: 0.015, warmup: 2, schedule: 'cosine', clip: 1, decay: 0 },
					loop: { epochs: 10, batch: 2, steps: 10, seed: 47 },
					checkpoint: { store, id: checkpointId, every: 5 },
				})
				const stopAtFive = new AbortController()
				firstRun.emitter.on('checkpoint', (event) => {
					savedEvents.push(event)
					if (event.step === 5) stopAtFive.abort()
				})
				const stoppedOutcome = await captureProduction(() => firstRun.execute(stopAtFive.signal))
				expect(extractCode(stoppedOutcome)).toBe('ABORT')
				expect(savedEvents).toHaveLength(1)
				expect(savedEvents[0]?.step).toBe(5)
				// Snapshot step-5 checkpoint before resumed run overwrites checkpointId at step 10.
				const stepFiveEntry = requireValue(await store.load(checkpointId))

				const resumed = await new Finetuner({
					mode,
					backward: secondHandle.backward,
					tokenizer: secondHandle.tokenizer,
					architecture: secondHandle.architecture,
					base: secondHandle.base,
					rows,
					...modeOptions,
					optimizer: { rate: 0.015, warmup: 2, schedule: 'cosine', clip: 1, decay: 0 },
					loop: { epochs: 10, batch: 2, steps: 10, seed: 47 },
					checkpoint: { store, id: checkpointId, every: 5, resume: true },
				}).execute()

				expect(resumed.step).toBe(uninterrupted.step)
				expect(resumed.epoch).toBe(uninterrupted.epoch)
				expect(resumed.cursor).toBe(uninterrupted.cursor)
				expect(resumed.rng).toBe(uninterrupted.rng)
				expect(resumed.bytes).toStrictEqual(uninterrupted.bytes)
				expect(resumed.history.map((entry) => entry.loss)).toStrictEqual(
					uninterrupted.history.slice(5).map((entry) => entry.loss),
				)

				// Planted negative control: tampering step-5 checkpoint rng diverges at step 6.
				const decoded = await readCheckpointGGUF(new MemorySource(stepFiveEntry.bytes))
				const tamperedStore = createMemoryCheckpointStore()
				await tamperedStore.save({
					id: checkpointId,
					bytes: buildCheckpointGGUF({ ...decoded, rng: (decoded.rng + 1) >>> 0 }),
				})
				const diverged = await new Finetuner({
					mode,
					backward: tamperedHandle.backward,
					tokenizer: tamperedHandle.tokenizer,
					architecture: tamperedHandle.architecture,
					base: tamperedHandle.base,
					rows,
					...modeOptions,
					optimizer: { rate: 0.015, warmup: 2, schedule: 'cosine', clip: 1, decay: 0 },
					loop: { epochs: 10, batch: 2, steps: 10, seed: 47 },
					checkpoint: { store: tamperedStore, id: checkpointId, every: 5, resume: true },
				}).execute()
				expect(diverged.bytes).not.toStrictEqual(resumed.bytes)
			} finally {
				await fullHandle.destroy()
				await firstHandle.destroy()
				await secondHandle.destroy()
				await tamperedHandle.destroy()
			}
		},
	)

	it.for([
		{
			label: 'adapter',
			mode: 'adapter' as const,
			options: {
				adapter: {
					rank: 2,
					alpha: 4,
					targets: ['attn_q', 'ffn_gate_exps', 'ffn_up_exps', 'ffn_down_exps'] as const,
				},
			},
		},
		{
			label: 'section',
			mode: 'section' as const,
			options: {
				section: {
					layers: [0] as const,
					targets: ['ffn_gate_exps', 'ffn_down_exps'] as const,
					norms: true,
				},
			},
		},
	])(
		'resumes a granitemoe $label run bit-for-bit through 3D expert-stacked checkpoint targets and catches tampered rng',
		{ timeout: 60_000 },
		async ({ mode, options }) => {
			const baseBytes = buildSeededTinyBase(TINY_MOE_ARCHITECTURE)
			const rows = buildFinetuneRows(6)
			const store = createMemoryCheckpointStore()
			const checkpointId = `moe-${mode}`
			const fullHandle = await createKernelBackwardHandle(baseBytes)
			const firstHandle = await createKernelBackwardHandle(baseBytes)
			const secondHandle = await createKernelBackwardHandle(baseBytes)
			const tamperedHandle = await createKernelBackwardHandle(baseBytes)
			try {
				const uninterrupted = await new Finetuner({
					mode,
					backward: fullHandle.backward,
					tokenizer: fullHandle.tokenizer,
					architecture: fullHandle.architecture,
					base: fullHandle.base,
					rows,
					...options,
					optimizer: { rate: 0.02, warmup: 1, schedule: 'constant', clip: 1, decay: 0 },
					loop: { epochs: 6, batch: 2, steps: 6, seed: 53 },
				}).execute()

				const firstRun = new Finetuner({
					mode,
					backward: firstHandle.backward,
					tokenizer: firstHandle.tokenizer,
					architecture: firstHandle.architecture,
					base: firstHandle.base,
					rows,
					...options,
					optimizer: { rate: 0.02, warmup: 1, schedule: 'constant', clip: 1, decay: 0 },
					loop: { epochs: 6, batch: 2, steps: 6, seed: 53 },
					checkpoint: { store, id: checkpointId, every: 3 },
				})
				const stopAtThree = new AbortController()
				firstRun.emitter.on('checkpoint', (event) => {
					if (event.step === 3) stopAtThree.abort()
				})
				const stoppedOutcome = await captureProduction(() => firstRun.execute(stopAtThree.signal))
				expect(extractCode(stoppedOutcome)).toBe('ABORT')

				const saved = await readCheckpointGGUF(
					new MemorySource(requireValue(await store.load(checkpointId)).bytes),
				)
				const stacked = saved.targets.filter((target) => target.name.includes('_exps'))
				const flat = saved.targets.filter((target) => !target.name.includes('_exps'))
				expect(stacked.length).toBeGreaterThan(0)
				expect(flat.length).toBeGreaterThan(0)
				expect(stacked.every((target) => target.experts === 4)).toBe(true)
				expect(flat.some((target) => Object.hasOwn(target, 'experts'))).toBe(false)
				expect(
					stacked.every((target) => target.parameters.length === 4 * target.rows * target.columns),
				).toBe(true)

				const resumed = await new Finetuner({
					mode,
					backward: secondHandle.backward,
					tokenizer: secondHandle.tokenizer,
					architecture: secondHandle.architecture,
					base: secondHandle.base,
					rows,
					...options,
					optimizer: { rate: 0.02, warmup: 1, schedule: 'constant', clip: 1, decay: 0 },
					loop: { epochs: 6, batch: 2, steps: 6, seed: 53 },
					checkpoint: { store, id: checkpointId, every: 3, resume: true },
				}).execute()

				expect(resumed.step).toBe(uninterrupted.step)
				expect(resumed.epoch).toBe(uninterrupted.epoch)
				expect(resumed.cursor).toBe(uninterrupted.cursor)
				expect(resumed.rng).toBe(uninterrupted.rng)
				expect(resumed.bytes).toStrictEqual(uninterrupted.bytes)
				expect(resumed.history.map((entry) => entry.loss)).toStrictEqual(
					uninterrupted.history.slice(3).map((entry) => entry.loss),
				)
				const exportedTensors = readGGUFHeader(resumed.bytes).tensors
				const exportedStacks = exportedTensors.filter((tensor) => tensor.name.includes('_exps'))
				expect(exportedStacks.length).toBeGreaterThan(0)
				expect(
					exportedStacks.every(
						(tensor) => tensor.dimensions.length === 3 && tensor.dimensions[2] === 4,
					),
				).toBe(true)
				expect(
					exportedTensors
						.filter((tensor) => !tensor.name.includes('_exps'))
						.every((tensor) => tensor.dimensions.length <= 2),
				).toBe(true)

				// Planted negative control: tampering the step-3 checkpoint rng diverges at step 4.
				const tamperedStore = createMemoryCheckpointStore()
				await tamperedStore.save({
					id: checkpointId,
					bytes: buildCheckpointGGUF({ ...saved, rng: (saved.rng + 1) >>> 0 }),
				})
				const diverged = await new Finetuner({
					mode,
					backward: tamperedHandle.backward,
					tokenizer: tamperedHandle.tokenizer,
					architecture: tamperedHandle.architecture,
					base: tamperedHandle.base,
					rows,
					...options,
					optimizer: { rate: 0.02, warmup: 1, schedule: 'constant', clip: 1, decay: 0 },
					loop: { epochs: 6, batch: 2, steps: 6, seed: 53 },
					checkpoint: { store: tamperedStore, id: checkpointId, every: 3, resume: true },
				}).execute()
				expect(diverged.bytes).not.toStrictEqual(resumed.bytes)
			} finally {
				await fullHandle.destroy()
				await firstHandle.destroy()
				await secondHandle.destroy()
				await tamperedHandle.destroy()
			}
		},
	)

	it('renders ChatTemplate and @orkestrel/template message rows with prompt loss masking and group-preserving folds', async () => {
		const baseBytes = buildTinyBase()
		const chatHandle = await createKernelBackwardHandle(baseBytes)
		const docHandle = await createKernelBackwardHandle(baseBytes)
		try {
			const messageRows: readonly FinetuneRow[] = [
				{
					messages: [{ id: 'm1', role: 'user', content: 'refund order one' }],
					completion: ' admit',
					group: 'g1',
					provenance: FINETUNE_LOCAL_PROVENANCE,
				},
				{
					messages: [{ id: 'm2', role: 'user', content: 'refund order two' }],
					completion: ' admit',
					group: 'g1',
					provenance: FINETUNE_LOCAL_PROVENANCE,
				},
				{
					messages: [{ id: 'm3', role: 'user', content: 'hello world three' }],
					completion: ' refuse',
					group: 'g2',
					provenance: FINETUNE_LOCAL_PROVENANCE,
				},
				{
					messages: [{ id: 'm4', role: 'user', content: 'hello world four' }],
					completion: ' refuse',
					group: 'g2',
					provenance: FINETUNE_LOCAL_PROVENANCE,
				},
				{
					messages: [{ id: 'm5', role: 'user', content: 'cancel order five' }],
					completion: ' admit',
					group: 'g3',
					provenance: FINETUNE_LOCAL_PROVENANCE,
				},
				{
					messages: [{ id: 'm6', role: 'user', content: 'casual chat six' }],
					completion: ' refuse',
					group: 'g3',
					provenance: FINETUNE_LOCAL_PROVENANCE,
				},
			]
			const source =
				'{% for message in messages %}{{ message.role }}: {{ message.content }}\n{% endfor %}assistant:'
			const chatTemplate = new ChatTemplate({ source })
			const compiledTemplate = compileTemplate(source)

			const chatResult = await new Finetuner({
				mode: 'adapter',
				backward: chatHandle.backward,
				tokenizer: chatHandle.tokenizer,
				architecture: chatHandle.architecture,
				base: chatHandle.base,
				rows: messageRows,
				adapter: { rank: 2, alpha: 4, targets: ['attn_q'] },
				template: chatTemplate,
				loop: { epochs: 2, batch: 2, steps: 2, folds: 3, fold: 0, seed: 19 },
			}).execute()

			const docResult = await new Finetuner({
				mode: 'adapter',
				backward: docHandle.backward,
				tokenizer: docHandle.tokenizer,
				architecture: docHandle.architecture,
				base: docHandle.base,
				rows: messageRows,
				adapter: { rank: 2, alpha: 4, targets: ['attn_q'] },
				template: compiledTemplate,
				loop: { epochs: 2, batch: 2, steps: 2, folds: 3, fold: 0, seed: 19 },
			}).execute()

			expect(chatResult.held).toHaveLength(2)
			expect(docResult.held).toStrictEqual(chatResult.held)
			expect(chatResult.bytes).toStrictEqual(docResult.bytes)
		} finally {
			await chatHandle.destroy()
			await docHandle.destroy()
		}
	})

	it('refuses invalid mode combinations, hosted provenance, mismatched bindings, mid-segment abort, and destroyed backends', async () => {
		const baseBytes = buildTinyBase()
		const handle = await createKernelBackwardHandle(baseBytes)
		const rows = buildFinetuneRows(4)
		const adapter = { rank: 2, alpha: 4, targets: ['attn_q'] as const }
		try {
			// 1. mode: 'adapter' with section settings -> ARGUMENT at construction.
			const badCombo = captureError(
				() =>
					new Finetuner({
						mode: 'adapter',
						backward: handle.backward,
						tokenizer: handle.tokenizer,
						architecture: handle.architecture,
						base: handle.base,
						rows,
						adapter,
						section: { layers: [0] },
					}),
			)
			expect(isInferError(badCombo) && badCombo.code).toBe('ARGUMENT')

			// 2. Hosted provenance -> ARGUMENT before step 1.
			const hostedSteps: number[] = []
			const hostedFinetuner = new Finetuner({
				mode: 'adapter',
				backward: handle.backward,
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
				rows: [
					{
						prompt: 'q:',
						completion: ' a',
						provenance: {
							...FINETUNE_LOCAL_PROVENANCE,
							generator: 'gpt-4o',
						},
					},
				],
				adapter,
				loop: { epochs: 1, batch: 1, steps: 2 },
			})
			hostedFinetuner.emitter.on('step', (event) => {
				hostedSteps.push(event.step)
			})
			const hostedOutcome = await captureProduction(() => hostedFinetuner.execute())
			expect(extractCode(hostedOutcome)).toBe('ARGUMENT')
			expect(hostedSteps).toStrictEqual([])

			// 3. Mismatched checkpoint base or dataset -> BINDING before step 1.
			const store = createMemoryCheckpointStore()
			await new Finetuner({
				mode: 'adapter',
				backward: handle.backward,
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
				rows,
				adapter,
				loop: { epochs: 2, batch: 2, steps: 2, seed: 7 },
				checkpoint: { store, id: 'bind-check', every: 2 },
			}).execute()

			const wrongDatasetOutcome = await captureProduction(() =>
				new Finetuner({
					mode: 'adapter',
					backward: handle.backward,
					tokenizer: handle.tokenizer,
					architecture: handle.architecture,
					base: handle.base,
					rows: buildFinetuneRows(6),
					adapter,
					loop: { epochs: 2, batch: 2, steps: 4, seed: 7 },
					checkpoint: { store, id: 'bind-check', every: 2, resume: true },
				}).execute(),
			)
			expect(extractCode(wrongDatasetOutcome)).toBe('BINDING')

			const entry = requireValue(await store.load('bind-check'))
			const decoded = await readCheckpointGGUF(new MemorySource(entry.bytes))
			const wrongBaseStore = createMemoryCheckpointStore()
			await wrongBaseStore.save({
				id: 'bind-check',
				bytes: buildCheckpointGGUF({ ...decoded, base: 'f'.repeat(64) }),
			})
			const wrongBaseOutcome = await captureProduction(() =>
				new Finetuner({
					mode: 'adapter',
					backward: handle.backward,
					tokenizer: handle.tokenizer,
					architecture: handle.architecture,
					base: handle.base,
					rows,
					adapter,
					loop: { epochs: 2, batch: 2, steps: 4, seed: 7 },
					checkpoint: { store: wrongBaseStore, id: 'bind-check', every: 2, resume: true },
				}).execute(),
			)
			expect(extractCode(wrongBaseOutcome)).toBe('BINDING')

			// 4. Mid-segment AbortSignal -> ABORT.
			const controller = new AbortController()
			const abortingFinetuner = new Finetuner({
				mode: 'adapter',
				backward: handle.backward,
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
				rows,
				adapter,
				loop: { epochs: 4, batch: 2, steps: 4, seed: 7 },
			})
			abortingFinetuner.emitter.on('step', (event) => {
				if (event.step === 1) controller.abort()
			})
			const abortOutcome = await captureProduction(() =>
				abortingFinetuner.execute(controller.signal),
			)
			expect(extractCode(abortOutcome)).toBe('ABORT')

			// 5. Destroyed backward -> DESTROYED.
			await handle.backward.destroy()
			const destroyedOutcome = await captureProduction(() =>
				new Finetuner({
					mode: 'adapter',
					backward: handle.backward,
					tokenizer: handle.tokenizer,
					architecture: handle.architecture,
					base: handle.base,
					rows,
					adapter,
					loop: { epochs: 1, batch: 2, steps: 1, seed: 7 },
				}).execute(),
			)
			expect(extractCode(destroyedOutcome)).toBe('DESTROYED')
		} finally {
			await handle.destroy()
		}
	})

	it('matches serialized adapter digest while preserving zero-copy Float32Array pair buffers', async () => {
		const baseBytes = buildSeededTinyBase(CONVERGENCE_LLAMA)
		const handle = await createKernelBackwardHandle(baseBytes)
		try {
			const exports = createRecorder<readonly [AdapterOptions | SectionOptions]>()
			const result = await new Finetuner({
				mode: 'adapter',
				backward: {
					configure: (plan) => handle.backward.configure(plan),
					zero: () => handle.backward.zero(),
					accumulate: (example, signal) => handle.backward.accumulate(example, signal),
					batch: (examples, signal) => handle.backward.batch(examples, signal),
					step: (options, signal) => handle.backward.step(options, signal),
					measure: (options, signal) => handle.backward.measure(options, signal),
					snapshot: (signal) => handle.backward.snapshot(signal),
					restore: (states, signal) => handle.backward.restore(states, signal),
					export: async (signal) => {
						const exported = await handle.backward.export(signal)
						exports.handler(exported)
						return exported
					},
					destroy: () => handle.backward.destroy(),
				},
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
				rows: buildFinetuneRows(2),
				adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] },
				optimizer: { rate: 0.02, warmup: 1, schedule: 'constant', clip: 1, decay: 0 },
				loop: { epochs: 2, batch: 2, steps: 2, seed: 37 },
			}).execute()
			const adapter = requireValue(result.adapter)
			const reloaded = await readAdapter(new MemorySource(result.bytes))
			const [rawExport] = requireValue(exports.calls[0])
			const rawPairs = 'pairs' in rawExport ? rawExport.pairs : []
			expect(rawPairs).toHaveLength(adapter.pairs.length)
			expect(adapter.digest).toBe(reloaded.digest)
			expect(adapter.digest).toBe(await digestBytes(result.bytes))
			expect(
				adapter.pairs.every((pair, index) => {
					const rawPair = rawPairs[index]
					return (
						rawPair !== undefined &&
						Object.is(pair.down, rawPair.down) &&
						Object.is(pair.up, rawPair.up)
					)
				}),
			).toBe(true)
		} finally {
			await handle.destroy()
		}
	})

	it.for(['F32', 'BF16', 'Q8_0'] as const)(
		'matches serialized section digest and tensor bytes for %s format and preserves zero-copy F32 buffers',
		async (format) => {
			const baseBytes = buildSeededTinyBase(CONVERGENCE_LLAMA)
			const handle = await createKernelBackwardHandle(baseBytes)
			try {
				const exports = createRecorder<readonly [AdapterOptions | SectionOptions]>()
				const result = await new Finetuner({
					mode: 'section',
					backward: {
						configure: (plan) => handle.backward.configure(plan),
						zero: () => handle.backward.zero(),
						accumulate: (example, signal) => handle.backward.accumulate(example, signal),
						batch: (examples, signal) => handle.backward.batch(examples, signal),
						step: (options, signal) => handle.backward.step(options, signal),
						measure: (options, signal) => handle.backward.measure(options, signal),
						snapshot: (signal) => handle.backward.snapshot(signal),
						restore: (states, signal) => handle.backward.restore(states, signal),
						export: async (signal) => {
							const exported = await handle.backward.export(signal)
							exports.handler(exported)
							return exported
						},
						destroy: () => handle.backward.destroy(),
					},
					tokenizer: handle.tokenizer,
					architecture: handle.architecture,
					base: handle.base,
					rows: buildFinetuneRows(2),
					section: {
						layers: [0],
						targets: ['ffn_down'],
						norms: true,
						format,
					},
					optimizer: { rate: 0.02, warmup: 1, schedule: 'constant', clip: 1, decay: 0 },
					loop: { epochs: 2, batch: 2, steps: 2, seed: 37 },
				}).execute()
				const section = requireValue(result.section)
				const reloaded = await readSection(new MemorySource(result.bytes))
				const [rawExport] = requireValue(exports.calls[0])
				const rawEntries = 'entries' in rawExport ? rawExport.entries : []
				expect(rawEntries).toHaveLength(section.entries.length)
				expect(section.digest).toBe(reloaded.digest)
				expect(section.digest).toBe(await digestBytes(result.bytes))
				expect(section.entries.map((entry) => entry.name)).toStrictEqual(
					reloaded.entries.map((entry) => entry.name),
				)
				for (const [index, entry] of section.entries.entries()) {
					const reloadedEntry = requireValue(reloaded.entries[index])
					expect(viewBytes(entry.values)).toStrictEqual(viewBytes(reloadedEntry.values))
				}
				const ffnEntry = requireValue(section.entries.find((entry) => entry.target === 'ffn_down'))
				const rawFfnEntry = requireValue(rawEntries.find((entry) => entry.target === 'ffn_down'))
				expect(Object.is(ffnEntry.values, rawFfnEntry.values)).toBe(format === 'F32')
				const bytesEqual =
					viewBytes(ffnEntry.values).byteLength === viewBytes(rawFfnEntry.values).byteLength &&
					viewBytes(ffnEntry.values).every(
						(byte, offset) => byte === viewBytes(rawFfnEntry.values)[offset],
					)
				// Quantized formats alter ffn_down bytes relative to F32, proving non-vacuous parity.
				expect(bytesEqual).toBe(format === 'F32')
			} finally {
				await handle.destroy()
			}
		},
	)

	it('emits every boundary metric name with a finite non-negative value in a LISA section run', async () => {
		const handle = await createKernelBackwardHandle(buildTinyBase())
		try {
			const names: TrainMetricName[] = []
			const values: number[] = []
			const finetuner = new Finetuner({
				mode: 'section',
				backward: handle.backward,
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
				rows: buildFinetuneRows(4),
				section: { blocks: 1, interval: 2, targets: ['ffn_down'], norms: true },
				optimizer: { rate: 0.015, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
				loop: { epochs: 4, batch: 2, steps: 4, seed: 53 },
				checkpoint: { store: createMemoryCheckpointStore(), id: 'metrics-ckpt', every: 2 },
			})
			finetuner.emitter.on('metric', (name, value) => {
				names.push(name)
				values.push(value)
			})
			await finetuner.execute()
			expect(new Set(names)).toStrictEqual(new Set(TRAIN_METRICS))
			expect(TRAIN_METRICS).toHaveLength(6)
			expect(names.filter((name) => name === 'step')).toHaveLength(4)
			expect(names.filter((name) => name === 'rotation')).toHaveLength(2)
			expect(names.filter((name) => name === 'update')).toHaveLength(2)
			expect(names.filter((name) => name === 'accumulate')).toHaveLength(8)
			expect(names.filter((name) => name === 'checkpoint')).toHaveLength(2)
			expect(names.filter((name) => name === 'export')).toHaveLength(1)
			expect(names.at(-1)).toBe('export')
			expect(values.every((value) => Number.isFinite(value) && value >= 0)).toBe(true)
		} finally {
			await handle.destroy()
		}
	})

	it('emits metric names in exact positional order and before each step event', async () => {
		const handle = await createKernelBackwardHandle(buildTinyBase())
		try {
			const trace: string[] = []
			const finetuner = new Finetuner({
				mode: 'section',
				backward: handle.backward,
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
				rows: buildFinetuneRows(4),
				section: { blocks: 1, interval: 2, targets: ['ffn_down'], norms: true },
				optimizer: { rate: 0.015, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
				loop: { epochs: 4, batch: 1, steps: 4, seed: 53 },
			})
			finetuner.emitter.on('metric', (name) => {
				trace.push(`metric:${name}`)
			})
			finetuner.emitter.on('step', (event) => {
				trace.push(`step:${event.step}`)
			})
			await finetuner.execute()
			const names = trace
				.filter((entry) => entry.startsWith('metric:'))
				.map((entry) => entry.slice(7))
			expect(names).toStrictEqual([
				'accumulate',
				'update',
				'step',
				'accumulate',
				'rotation',
				'step',
				'accumulate',
				'update',
				'step',
				'accumulate',
				'rotation',
				'step',
				'export',
			])
			expect(trace).toStrictEqual([
				'metric:accumulate',
				'metric:update',
				'metric:step',
				'step:1',
				'metric:accumulate',
				'metric:rotation',
				'metric:step',
				'step:2',
				'metric:accumulate',
				'metric:update',
				'metric:step',
				'step:3',
				'metric:accumulate',
				'metric:rotation',
				'metric:step',
				'step:4',
				'metric:export',
			])
		} finally {
			await handle.destroy()
		}
	})

	it('yields bit-identical bytes and history with and without a metric listener', async () => {
		const baseBytes = buildTinyBase()
		const metered = await createKernelBackwardHandle(baseBytes)
		const silent = await createKernelBackwardHandle(baseBytes)
		try {
			const rows = buildFinetuneRows(4)
			const timings: number[] = []
			const meteredRun = new Finetuner({
				mode: 'section',
				backward: metered.backward,
				tokenizer: metered.tokenizer,
				architecture: metered.architecture,
				base: metered.base,
				rows,
				section: { blocks: 1, interval: 2, targets: ['ffn_down'], norms: true },
				optimizer: { rate: 0.015, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
				loop: { epochs: 4, batch: 2, steps: 4, seed: 53 },
			})
			meteredRun.emitter.on('metric', (_name, value) => {
				timings.push(value)
			})
			const silentRun = new Finetuner({
				mode: 'section',
				backward: silent.backward,
				tokenizer: silent.tokenizer,
				architecture: silent.architecture,
				base: silent.base,
				rows,
				section: { blocks: 1, interval: 2, targets: ['ffn_down'], norms: true },
				optimizer: { rate: 0.015, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
				loop: { epochs: 4, batch: 2, steps: 4, seed: 53 },
			})
			const withListener = await meteredRun.execute()
			const withoutListener = await silentRun.execute()
			expect(timings.length).toBeGreaterThan(0)
			expect(silentRun.emitter.count('metric')).toBe(0)
			expect(await digestBytes(withListener.bytes)).toBe(await digestBytes(withoutListener.bytes))
			expect(withListener.history).toStrictEqual(withoutListener.history)
		} finally {
			await metered.destroy()
			await silent.destroy()
		}
	})

	it('emits export metric in mode: adapter and omits checkpoint and export metrics when their handlers throw', async () => {
		const adapterHandle = await createKernelBackwardHandle(buildTinyBase())
		const saveFailHandle = await createKernelBackwardHandle(buildTinyBase())
		const exportFailHandle = await createKernelBackwardHandle(buildTinyBase())
		try {
			const adapterNames: TrainMetricName[] = []
			const adapterFinetuner = new Finetuner({
				mode: 'adapter',
				backward: adapterHandle.backward,
				tokenizer: adapterHandle.tokenizer,
				architecture: adapterHandle.architecture,
				base: adapterHandle.base,
				rows: buildFinetuneRows(4),
				adapter: { rank: 2, alpha: 4, targets: ['attn_q'] },
				optimizer: { rate: 0.015, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
				loop: { epochs: 2, batch: 2, steps: 2, seed: 59 },
			})
			adapterFinetuner.emitter.on('metric', (name) => {
				adapterNames.push(name)
			})
			await adapterFinetuner.execute()
			expect(adapterNames.filter((name) => name === 'export')).toHaveLength(1)
			expect(adapterNames.at(-1)).toBe('export')

			const failingStore = createFailingCheckpointStore()
			const saveFailNames: TrainMetricName[] = []
			const saveFailFinetuner = new Finetuner({
				mode: 'section',
				backward: saveFailHandle.backward,
				tokenizer: saveFailHandle.tokenizer,
				architecture: saveFailHandle.architecture,
				base: saveFailHandle.base,
				rows: buildFinetuneRows(4),
				section: { blocks: 1, interval: 2, targets: ['ffn_down'] },
				optimizer: { rate: 0.015, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
				loop: { epochs: 2, batch: 2, steps: 2, seed: 59 },
				checkpoint: { store: failingStore, id: 'fail-ckpt', every: 2 },
			})
			saveFailFinetuner.emitter.on('metric', (name) => {
				saveFailNames.push(name)
			})
			const saveOutcome = await captureProduction(() => saveFailFinetuner.execute())
			expect(saveOutcome.status).toBe('rejected')
			expect(saveFailNames).not.toContain('checkpoint')
			expect(saveFailNames).not.toContain('export')

			const failingBackward = wrapFailingExportBackward(exportFailHandle.backward)
			const exportFailNames: TrainMetricName[] = []
			const exportFailFinetuner = new Finetuner({
				mode: 'adapter',
				backward: failingBackward,
				tokenizer: exportFailHandle.tokenizer,
				architecture: exportFailHandle.architecture,
				base: exportFailHandle.base,
				rows: buildFinetuneRows(4),
				adapter: { rank: 2, alpha: 4, targets: ['attn_q'] },
				optimizer: { rate: 0.015, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
				loop: { epochs: 2, batch: 2, steps: 2, seed: 59 },
			})
			exportFailFinetuner.emitter.on('metric', (name) => {
				exportFailNames.push(name)
			})
			const exportOutcome = await captureProduction(() => exportFailFinetuner.execute())
			expect(exportOutcome.status).toBe('rejected')
			expect(exportFailNames).not.toContain('export')
		} finally {
			await adapterHandle.destroy()
			await saveFailHandle.destroy()
			await exportFailHandle.destroy()
		}
	})

	it('forwards section stochastic and seed through Finetuner and isolates round-to-nearest-even default against seeded BF16 LISA', async () => {
		const baseBytes = buildSeededTinyBase(CONVERGENCE_LLAMA)
		const handles = await Promise.all(
			Array.from({ length: 6 }, () => createKernelBackwardHandle(baseBytes)),
		)
		try {
			const handleA = requireValue(handles[0])
			const handleB = requireValue(handles[1])
			const handleC = requireValue(handles[2])
			const handleD = requireValue(handles[3])
			const handleE = requireValue(handles[4])
			const handleF = requireValue(handles[5])
			const plansA = createRecorder<readonly [TrainPlan]>()
			const rows = buildFinetuneRows(4)
			const baseSection = {
				blocks: 1,
				interval: 2,
				targets: ['ffn_down'] as const,
				format: 'BF16' as const,
			}
			const runA = await new Finetuner(
				buildSectionFinetunerOptions(
					handleA,
					rows,
					{ ...baseSection, stochastic: true, seed: 7 },
					{
						configure: (plan) => {
							plansA.handler(plan)
							return handleA.backward.configure(plan)
						},
						zero: () => handleA.backward.zero(),
						accumulate: (example, signal) => handleA.backward.accumulate(example, signal),
						batch: (examples, signal) => handleA.backward.batch(examples, signal),
						step: (options, signal) => handleA.backward.step(options, signal),
						measure: (options, signal) => handleA.backward.measure(options, signal),
						snapshot: (signal) => handleA.backward.snapshot(signal),
						restore: (states, signal) => handleA.backward.restore(states, signal),
						export: (signal) => handleA.backward.export(signal),
						destroy: () => handleA.backward.destroy(),
					},
				),
			).execute()
			const runB = await new Finetuner(
				buildSectionFinetunerOptions(handleB, rows, { ...baseSection, stochastic: true, seed: 7 }),
			).execute()
			const runC = await new Finetuner(
				buildSectionFinetunerOptions(handleC, rows, { ...baseSection, stochastic: true, seed: 19 }),
			).execute()
			const runDefault = await new Finetuner(
				buildSectionFinetunerOptions(handleD, rows, { ...baseSection, seed: 7 }),
			).execute()
			const runFalse = await new Finetuner(
				buildSectionFinetunerOptions(handleE, rows, {
					...baseSection,
					stochastic: false,
					seed: 19,
				}),
			).execute()
			const mutableTargets: Array<'ffn_down' | 'ffn_up'> = ['ffn_down']
			const isolatedFinetuner = new Finetuner(
				buildSectionFinetunerOptions(handleF, rows, {
					...baseSection,
					targets: mutableTargets,
					stochastic: true,
					seed: 7,
				}),
			)
			mutableTargets.push('ffn_up')
			const runIsolated = await isolatedFinetuner.execute()

			const [forwardedPlan] = requireValue(plansA.calls[0])
			expect(forwardedPlan.section?.stochastic).toBe(true)
			expect(forwardedPlan.section?.seed).toBe(7)
			expect(runA.bytes).toStrictEqual(runB.bytes)
			expect(runA.bytes).toStrictEqual(runIsolated.bytes)
			expect(runA.bytes).not.toStrictEqual(runC.bytes)
			expect(runDefault.bytes).toStrictEqual(runFalse.bytes)
			expect(runDefault.bytes).not.toStrictEqual(runA.bytes)
		} finally {
			for (const entry of handles) await entry.destroy()
		}
	})

	it('trains Finetuner with ORPO and SimPO preference losses, tracks dataset digests, and resumes cleanly', async () => {
		const baseBytes = buildSeededTinyBase(CONVERGENCE_LLAMA)
		const baseDigest = await digestBytes(baseBytes)
		const rowA: FinetuneRow = {
			prompt: 'A:',
			completion: ' good',
			rejected: ' bad',
			group: 'g1',
			label: 'met',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		}
		const rowB: FinetuneRow = {
			prompt: 'B:',
			completion: ' right',
			rejected: ' wrong',
			group: 'g2',
			label: 'unmet',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		}
		const rows: readonly FinetuneRow[] = [rowA, rowB]

		const digestBefore = await computeFinetuneDatasetDigest(rows)
		const digestChanged = await computeFinetuneDatasetDigest([
			{ ...rowA, rejected: ' worse' },
			rowB,
		])
		expect(digestChanged).not.toBe(digestBefore)

		const hSimpo1 = await createKernelBackwardHandle(baseBytes)
		try {
			const simpoEvents: FinetunerStepEvent[] = []
			const ft = new Finetuner({
				mode: 'adapter',
				backward: hSimpo1.backward,
				tokenizer: hSimpo1.tokenizer,
				architecture: hSimpo1.architecture,
				base: baseDigest,
				rows,
				adapter: { rank: 4, alpha: 8 },
				optimizer: { rate: 5e-3, warmup: 0, schedule: 'constant', decay: 0 },
				loop: { epochs: 4, batch: 1, steps: 6, segment: 8, limit: 32, seed: 7 },
				preference: { loss: 'simpo', beta: 2, margin: 0.5 },
				on: { step: (ev) => simpoEvents.push(ev) },
			})
			const res = await ft.execute()
			expect(simpoEvents.length).toBe(6)
			expect(
				simpoEvents.every((e) => typeof e.preference === 'number' && typeof e.wins === 'number'),
			).toBe(true)
			expect(simpoEvents.some((e) => e.wins === 1)).toBe(true)
			expect(simpoEvents.at(-1)?.wins).toBe(1)
			expect(res.bytes.byteLength).toBeGreaterThan(0)
			expect((simpoEvents[5]?.preference ?? 99) < (simpoEvents[0]?.preference ?? 0)).toBe(true)
		} finally {
			await hSimpo1.destroy()
		}

		const hSimpoScaleLow = await createKernelBackwardHandle(baseBytes)
		const hSimpoBatched = await createKernelBackwardHandle(baseBytes)
		try {
			const eventsHigh: FinetunerStepEvent[] = []
			const resHigh = await new Finetuner({
				mode: 'adapter',
				backward: hSimpoScaleLow.backward,
				tokenizer: hSimpoScaleLow.tokenizer,
				architecture: hSimpoScaleLow.architecture,
				base: baseDigest,
				rows,
				adapter: { rank: 4, alpha: 8 },
				optimizer: { rate: 5e-3, warmup: 0, schedule: 'constant', decay: 0 },
				loop: { epochs: 2, batch: 1, steps: 1, segment: 8, limit: 32, seed: 7 },
				preference: { loss: 'simpo', beta: 2, margin: 0 },
				on: { step: (ev) => eventsHigh.push(ev) },
			}).execute()
			const resLow = await new Finetuner({
				mode: 'adapter',
				backward: hSimpoBatched.backward,
				tokenizer: hSimpoBatched.tokenizer,
				architecture: hSimpoBatched.architecture,
				base: baseDigest,
				rows,
				adapter: { rank: 4, alpha: 8 },
				optimizer: { rate: 5e-3, warmup: 0, schedule: 'constant', decay: 0 },
				loop: { epochs: 2, batch: 1, steps: 1, segment: 8, limit: 32, seed: 7 },
				preference: { loss: 'simpo', beta: 0.25, margin: 0 },
			}).execute()
			expect(resHigh.bytes).not.toStrictEqual(resLow.bytes)

			const batchedEvents: FinetunerStepEvent[] = []
			const resBatched = await new Finetuner({
				mode: 'adapter',
				backward: hSimpoBatched.backward,
				tokenizer: hSimpoBatched.tokenizer,
				architecture: hSimpoBatched.architecture,
				base: baseDigest,
				rows,
				adapter: { rank: 4, alpha: 8 },
				optimizer: { rate: 5e-3, warmup: 0, schedule: 'constant', decay: 0 },
				loop: { epochs: 6, batch: 2, steps: 6, segment: 8, limit: 32, seed: 7 },
				preference: { loss: 'simpo', beta: 2, margin: 0.5 },
				on: { step: (ev) => batchedEvents.push(ev) },
			}).execute()
			const resBatchedLow = await new Finetuner({
				mode: 'adapter',
				backward: hSimpoScaleLow.backward,
				tokenizer: hSimpoScaleLow.tokenizer,
				architecture: hSimpoScaleLow.architecture,
				base: baseDigest,
				rows,
				adapter: { rank: 4, alpha: 8 },
				optimizer: { rate: 5e-3, warmup: 0, schedule: 'constant', decay: 0 },
				loop: { epochs: 6, batch: 2, steps: 6, segment: 8, limit: 32, seed: 7 },
				preference: { loss: 'simpo', beta: 0.25, margin: 0.5 },
			}).execute()
			expect(batchedEvents.length).toBe(6)
			expect(
				batchedEvents.every(
					(ev) => typeof ev.preference === 'number' && Number.isFinite(ev.preference),
				),
			).toBe(true)
			expect(batchedEvents.some((ev) => ev.wins === 1)).toBe(true)
			expect(batchedEvents.at(-1)?.wins).toBe(1)
			expect((batchedEvents.at(-1)?.preference ?? 99) < (batchedEvents[0]?.preference ?? 0)).toBe(
				true,
			)
			expect(resBatched.bytes.byteLength).toBeGreaterThan(0)
			expect(resBatched.bytes).not.toStrictEqual(resBatchedLow.bytes)
		} finally {
			await hSimpoScaleLow.destroy()
			await hSimpoBatched.destroy()
		}

		const store = createMemoryCheckpointStore()
		const hOrpoA = await createKernelBackwardHandle(baseBytes)
		const hOrpoB = await createKernelBackwardHandle(baseBytes)
		try {
			const cont = new Finetuner({
				mode: 'adapter',
				backward: hOrpoA.backward,
				tokenizer: hOrpoA.tokenizer,
				architecture: hOrpoA.architecture,
				base: baseDigest,
				rows,
				adapter: { rank: 4, alpha: 8 },
				optimizer: { rate: 5e-3, warmup: 0, schedule: 'constant', decay: 0 },
				loop: { epochs: 3, batch: 2, steps: 4, segment: 8, limit: 32, seed: 11 },
				preference: { loss: 'orpo', weight: 0.1 },
			})
			const resCont = await cont.execute()

			const firstHalf = new Finetuner({
				mode: 'adapter',
				backward: hOrpoB.backward,
				tokenizer: hOrpoB.tokenizer,
				architecture: hOrpoB.architecture,
				base: baseDigest,
				rows,
				adapter: { rank: 4, alpha: 8 },
				optimizer: { rate: 5e-3, warmup: 0, schedule: 'constant', decay: 0 },
				loop: { epochs: 3, batch: 2, steps: 2, segment: 8, limit: 32, seed: 11 },
				checkpoint: { store, id: 'orpo-ckpt', every: 2, resume: false },
				preference: { loss: 'orpo', weight: 0.1 },
			})
			await firstHalf.execute()
			const resumed = new Finetuner({
				mode: 'adapter',
				backward: hOrpoB.backward,
				tokenizer: hOrpoB.tokenizer,
				architecture: hOrpoB.architecture,
				base: baseDigest,
				rows,
				adapter: { rank: 4, alpha: 8 },
				optimizer: { rate: 5e-3, warmup: 0, schedule: 'constant', decay: 0 },
				loop: { epochs: 3, batch: 2, steps: 4, segment: 8, limit: 32, seed: 11 },
				checkpoint: { store, id: 'orpo-ckpt', every: 2, resume: true },
				preference: { loss: 'orpo', weight: 0.1 },
			})
			const resResumed = await resumed.execute()
			expect(resResumed.bytes).toStrictEqual(resCont.bytes)

			expect(
				() =>
					new Finetuner({
						mode: 'section',
						backward: hOrpoA.backward,
						tokenizer: hOrpoA.tokenizer,
						architecture: hOrpoA.architecture,
						base: baseDigest,
						rows,
						preference: { loss: 'orpo' },
					}),
			).toThrow(/requires mode "adapter"/)
			expect(
				() =>
					new Finetuner({
						mode: 'adapter',
						backward: hOrpoA.backward,
						tokenizer: hOrpoA.tokenizer,
						architecture: hOrpoA.architecture,
						base: baseDigest,
						rows: [
							{
								prompt: 'A:',
								completion: ' same',
								rejected: ' same',
								provenance: FINETUNE_LOCAL_PROVENANCE,
							},
						],
						preference: { loss: 'simpo' },
					}),
			).toThrow(/distinct non-empty "rejected" completion/)
		} finally {
			await hOrpoA.destroy()
			await hOrpoB.destroy()
		}
	})

	it('accumulates supervised batches through BackwardInterface.batch with zero accumulate calls and bit-exact weights', async () => {
		const baseBytes = buildSeededTinyBase(CONVERGENCE_LLAMA)
		const handleBatched = await createKernelBackwardHandle(baseBytes)
		const handleSequential = await createKernelBackwardHandle(baseBytes)
		try {
			const batchCounts = { accumulate: 0, batch: 0 }
			const sequentialMetrics: TrainMetricName[] = []
			const batchedMetrics: TrainMetricName[] = []
			const rows = buildFinetuneRows(4)
			const sequentialFinetuner = new Finetuner({
				mode: 'adapter',
				backward: createSequentialBatchProxy(handleSequential.backward),
				tokenizer: handleSequential.tokenizer,
				architecture: handleSequential.architecture,
				base: handleSequential.base,
				rows,
				adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] },
				optimizer: { rate: 0.02, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
				loop: { epochs: 2, batch: 2, steps: 2, seed: 37 },
			})
			sequentialFinetuner.emitter.on('metric', (name) => sequentialMetrics.push(name))
			const sequentialResult = await sequentialFinetuner.execute()

			const batchedFinetuner = new Finetuner({
				mode: 'adapter',
				backward: createCountingBatchProxy(handleBatched.backward, batchCounts),
				tokenizer: handleBatched.tokenizer,
				architecture: handleBatched.architecture,
				base: handleBatched.base,
				rows,
				adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] },
				optimizer: { rate: 0.02, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
				loop: { epochs: 2, batch: 2, steps: 2, seed: 37 },
			})
			batchedFinetuner.emitter.on('metric', (name) => batchedMetrics.push(name))
			const batchedResult = await batchedFinetuner.execute()

			expect(batchCounts.batch).toBe(2)
			expect(batchCounts.accumulate).toBe(0)
			expect(batchedMetrics).toStrictEqual(sequentialMetrics)
			expect(batchedMetrics.filter((name) => name === 'accumulate')).toHaveLength(4)
			expect(batchedResult.bytes).toStrictEqual(sequentialResult.bytes)
		} finally {
			await handleBatched.destroy()
			await handleSequential.destroy()
		}
	})

	it('routes SimPO and ORPO preference passes through BackwardInterface.batch with zero accumulate calls', async () => {
		const baseBytes = buildSeededTinyBase(CONVERGENCE_LLAMA)
		const rows = [
			{
				prompt: 'A:',
				completion: ' 1 2',
				rejected: ' 9 8',
				provenance: FINETUNE_LOCAL_PROVENANCE,
			},
			{
				prompt: 'B:',
				completion: ' 3 4',
				rejected: ' 7 6',
				provenance: FINETUNE_LOCAL_PROVENANCE,
			},
		] as const
		const hSimpo = await createKernelBackwardHandle(baseBytes)
		const hOrpo = await createKernelBackwardHandle(baseBytes)
		try {
			const simpoCounts = { accumulate: 0, batch: 0 }
			const simpoMetrics: TrainMetricName[] = []
			const simpoFinetuner = new Finetuner({
				mode: 'adapter',
				backward: createCountingBatchProxy(hSimpo.backward, simpoCounts),
				tokenizer: hSimpo.tokenizer,
				architecture: hSimpo.architecture,
				base: hSimpo.base,
				rows,
				adapter: { rank: 4, alpha: 8 },
				optimizer: { rate: 5e-3, warmup: 0, schedule: 'constant', decay: 0 },
				loop: { epochs: 2, batch: 1, steps: 2, segment: 8, limit: 32, seed: 11 },
				preference: { loss: 'simpo', margin: 0.5, beta: 2 },
			})
			simpoFinetuner.emitter.on('metric', (name) => simpoMetrics.push(name))
			await simpoFinetuner.execute()
			expect(simpoCounts.batch).toBe(2)
			expect(simpoCounts.accumulate).toBe(0)
			expect(simpoMetrics.filter((name) => name === 'accumulate')).toHaveLength(4)

			const orpoCounts = { accumulate: 0, batch: 0 }
			await new Finetuner({
				mode: 'adapter',
				backward: createCountingBatchProxy(hOrpo.backward, orpoCounts),
				tokenizer: hOrpo.tokenizer,
				architecture: hOrpo.architecture,
				base: hOrpo.base,
				rows,
				adapter: { rank: 4, alpha: 8 },
				optimizer: { rate: 5e-3, warmup: 0, schedule: 'constant', decay: 0 },
				loop: { epochs: 2, batch: 2, steps: 2, segment: 8, limit: 32, seed: 11 },
				preference: { loss: 'orpo', weight: 0.1 },
			}).execute()
			expect(orpoCounts.batch).toBeGreaterThanOrEqual(2)
			expect(orpoCounts.accumulate).toBe(0)
		} finally {
			await hSimpo.destroy()
			await hOrpo.destroy()
		}
	})

	it('refuses disallowed provenance licences before step 1 with zero backward invocations', async () => {
		const baseBytes = buildTinyBase()
		const handle = await createKernelBackwardHandle(baseBytes)
		try {
			const counts = { accumulate: 0, batch: 0 }
			const [r0, r1, r2, r3] = buildFinetuneRows(4)
			const rejectedRow1 = requireValue(r1)
			const rejectedRows: readonly FinetuneRow[] = [
				requireValue(r0),
				{
					...rejectedRow1,
					provenance: { ...FINETUNE_LOCAL_PROVENANCE, licence: 'GPL-3.0' },
				},
				requireValue(r2),
				requireValue(r3),
			]
			const rejectedFinetuner = new Finetuner({
				mode: 'adapter',
				backward: createCountingBatchProxy(handle.backward, counts),
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
				rows: rejectedRows,
				licences: ['MIT', 'Apache-2.0'],
				adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] },
				optimizer: { rate: 0.01, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
				loop: { epochs: 1, batch: 2, steps: 2, seed: 5 },
			})
			const outcome = await captureProduction(() => rejectedFinetuner.execute())
			expect(extractCode(outcome)).toBe('ARGUMENT')
			expect(counts.batch).toBe(0)
			expect(counts.accumulate).toBe(0)
		} finally {
			await handle.destroy()
		}
	})

	it('emits row events with label and group across supervised and SimPO runs', async () => {
		const baseBytes = buildTinyBase()
		const handleSup = await createKernelBackwardHandle(baseBytes)
		const handleSimpo = await createKernelBackwardHandle(baseBytes)
		try {
			const baseRows = buildFinetuneRows(4)
			const supervisedEvents: FinetunerRowEvent[] = []
			const supervised = new Finetuner({
				mode: 'adapter',
				backward: handleSup.backward,
				tokenizer: handleSup.tokenizer,
				architecture: handleSup.architecture,
				base: handleSup.base,
				rows: baseRows,
				adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] },
				optimizer: { rate: 0.01, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
				loop: { epochs: 1, batch: 2, steps: 2, seed: 7 },
				on: {
					row(event) {
						supervisedEvents.push(event)
					},
				},
			})
			await supervised.execute()
			expect(supervisedEvents.length).toBeGreaterThanOrEqual(4)
			expect(supervisedEvents[0]?.step).toBe(1)
			expect(supervisedEvents[0]?.count).toBeGreaterThanOrEqual(4)
			expect(supervisedEvents.every((event) => event.index >= 0)).toBe(true)
			expect(supervisedEvents.every((event) => Number.isFinite(event.loss))).toBe(true)
			expect(supervisedEvents.every((event) => typeof event.group === 'string')).toBe(true)

			const prefRows = [
				{
					prompt: 'A:',
					completion: ' 1 2',
					rejected: ' 9 8',
					group: 'pref-a',
					provenance: FINETUNE_LOCAL_PROVENANCE,
				},
				{
					prompt: 'B:',
					completion: ' 3 4',
					rejected: ' 7 6',
					group: 'pref-b',
					provenance: FINETUNE_LOCAL_PROVENANCE,
				},
			] as const
			const simpoEvents: FinetunerRowEvent[] = []
			const simpoWithEvents = new Finetuner({
				mode: 'adapter',
				backward: handleSimpo.backward,
				tokenizer: handleSimpo.tokenizer,
				architecture: handleSimpo.architecture,
				base: handleSimpo.base,
				rows: prefRows,
				adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] },
				optimizer: { rate: 5e-3, warmup: 0, schedule: 'constant', decay: 0 },
				loop: { epochs: 1, batch: 1, steps: 2, segment: 8, limit: 32, seed: 11 },
				preference: { loss: 'simpo', margin: 0.5, beta: 2 },
				on: {
					row(event) {
						simpoEvents.push(event)
					},
				},
			})
			await simpoWithEvents.execute()
			expect(simpoEvents).toHaveLength(2)
			expect(simpoEvents.every((event) => typeof event.group === 'string')).toBe(true)
			expect(simpoEvents.every((event) => Number.isFinite(event.loss))).toBe(true)
		} finally {
			await handleSup.destroy()
			await handleSimpo.destroy()
		}
	})

	it('refuses overlapping execute calls with ARGUMENT and allows sequential reruns once settled', async () => {
		const handle = await createKernelBackwardHandle(buildTinyBase())
		const gated = createGatedCheckpointStore(createMemoryCheckpointStore())
		try {
			const finetuner = new Finetuner({
				mode: 'adapter',
				backward: handle.backward,
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
				rows: buildFinetuneRows(2),
				adapter: { rank: 4, alpha: 8, targets: ['attn_q'] },
				optimizer: { rate: 0.01, warmup: 0, schedule: 'constant', decay: 0 },
				loop: { epochs: 1, batch: 2, steps: 1, seed: 7 },
				checkpoint: { store: gated.store, id: 'overlap', every: 1 },
			})
			const first = finetuner.execute()
			await gated.entered
			const concurrent = await captureProduction(() => finetuner.execute())
			expect(extractCode(concurrent)).toBe('ARGUMENT')
			gated.release()
			const completed = await first
			expect(completed.step).toBe(1)
			const rerun = await finetuner.execute()
			expect(rerun.step).toBe(1)
		} finally {
			await handle.destroy()
		}
	})

	// Gate BF-1, over an in-memory store.
	it.for([
		{
			label: 'adapter',
			mode: 'adapter' as const,
			options: { adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] as const } },
			exported: 'F32',
		},
		{
			label: 'BF16-exporting section',
			mode: 'section' as const,
			options: {
				section: {
					layers: [0] as const,
					targets: ['ffn_down'] as const,
					norms: true,
					format: 'BF16' as const,
				},
			},
			exported: 'BF16',
		},
		{
			label: 'rotating section',
			mode: 'section' as const,
			options: {
				section: { blocks: 1, interval: 3, targets: ['ffn_down'] as const, norms: true },
			},
			exported: 'F32',
		},
	])(
		'resumes a $label run from step 25 to 50 on F32 weights, and keeps step 25 through a QuotaExceededError at step 26',
		{ timeout: 120_000 },
		async ({ mode, options, exported }) => {
			const baseBytes = buildTinyBase()
			const rows = buildFinetuneRows(6)
			const store = createMemoryCheckpointStore()
			const id = `gate-${mode}`
			const handles = await Promise.all(
				Array.from({ length: 4 }, () => createKernelBackwardHandle(baseBytes)),
			)
			const [full, first, blocked, second] = handles.map((handle) => ({
				mode,
				backward: handle.backward,
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
				rows,
				...options,
				optimizer: { rate: 0.015, warmup: 2, schedule: 'cosine' as const, clip: 1, decay: 0 },
				loop: { epochs: 50, batch: 2, steps: 50, seed: 47 },
			}))
			try {
				const uninterrupted = await new Finetuner(requireValue(full)).execute()

				const stopAtHalf = new AbortController()
				const firstRun = new Finetuner({
					...requireValue(first),
					checkpoint: { store, id, every: 25 },
				})
				firstRun.emitter.on('checkpoint', () => {
					stopAtHalf.abort()
				})
				const stopped = await captureProduction(() => firstRun.execute(stopAtHalf.signal))
				expect(extractCode(stopped)).toBe('ABORT')
				const held = requireValue(await store.load(id)).bytes
				const decoded = await readCheckpointGGUF(new MemorySource(held))
				expect(decoded.step).toBe(25)
				expect(new Set(readGGUFHeader(held).tensors.map((tensor) => tensor.format))).toStrictEqual(
					new Set(['F32']),
				)
				// Every trained tensor, a rotated-out one included, holds weights BF16 cannot represent.
				expect(
					decoded.targets
						.filter((target) => {
							const narrowed = widenTensor(encodeGGUFValues(target.parameters, 'BF16'), 'BF16')
							return target.parameters.every((value, index) => value === narrowed[index])
						})
						.map((target) => target.name),
				).toStrictEqual([])

				const steps = createRecorder<readonly [FinetunerStepEvent]>()
				const blockedRun = new Finetuner({
					...requireValue(blocked),
					checkpoint: { store: createQuotaCheckpointStore(store), id, every: 1, resume: true },
				})
				blockedRun.emitter.on('step', steps.handler)
				const refused = await captureProduction(() => blockedRun.execute())
				expect(refused).toMatchObject({
					status: 'rejected',
					reason: { name: 'QuotaExceededError' },
				})
				expect(steps.calls.map(([event]) => event.step)).toStrictEqual([26])
				expect(requireValue(await store.load(id)).bytes).toStrictEqual(held)

				const resumed = await new Finetuner({
					...requireValue(second),
					checkpoint: { store, id, every: 25, resume: true },
				}).execute()
				expect(resumed.step).toBe(50)
				expect(resumed.history).toHaveLength(25)
				const gaps = resumed.history.map((event, index) =>
					Math.abs(event.loss - requireValue(uninterrupted.history[25 + index]).loss),
				)
				expect(Math.max(...gaps)).toBeLessThan(1e-4)
				expect(resumed.bytes).toStrictEqual(uninterrupted.bytes)
				expect(
					new Set(readGGUFHeader(resumed.bytes).tensors.map((tensor) => tensor.format)),
				).toStrictEqual(new Set([exported]))
			} finally {
				for (const handle of handles) await handle.destroy()
			}
		},
	)
})
