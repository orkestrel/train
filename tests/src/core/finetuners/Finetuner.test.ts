import { ChatTemplate, digestBytes, isLearnError, MemorySource } from '@orkestrel/learn'
import { compileTemplate } from '@orkestrel/template'
import { captureError, captureProduction, requireValue } from '@orkestrel/test'
import type { FinetuneRow, FinetunerCheckpointEvent, FinetunerStepEvent } from '@src/core'
import { buildCheckpointGGUF, Finetuner, readCheckpointGGUF, readSectionGGUF } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildFinetuneRows,
	buildSeededTinyBase,
	buildTinyBase,
	createKernelBackwardHandle,
	createMemoryCheckpointStore,
	extractCode,
	FINETUNE_LOCAL_PROVENANCE,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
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
			expect(isLearnError(badCombo) && badCombo.code).toBe('ARGUMENT')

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
})
