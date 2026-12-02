import { createBackbone, createSerialExecutor, MemorySource } from '@orkestrel/infer'
import { captureProduction, createRecorder, requireValue } from '@orkestrel/test'
import { createWorker } from '@orkestrel/worker'
import type { TrainQueueResource } from '@src/core'
import { createFinetuner, createTrainQueue, Finetuner, readSectionGGUF, Trainer } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildFinetuneRows,
	buildSampleAdapter,
	buildSampleCheckpoint,
	buildSampleSafetensorsBase,
	buildSampleSection,
	buildTinyBase,
	createKernelBackwardHandle,
	createMemoryCheckpointStore,
	extractCode,
	REFUND_QUESTION,
	TINY_ARCHITECTURE,
	TOPIC_ROWS,
} from '../../setup.js'

describe('createFinetuner', () => {
	it('constructs a Finetuner instance and runs adapter fine-tuning', async () => {
		const handle = await createKernelBackwardHandle(buildTinyBase())
		try {
			const finetuner = createFinetuner({
				mode: 'adapter',
				backward: handle.backward,
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
				rows: buildFinetuneRows(4),
				adapter: { rank: 2, alpha: 4, targets: ['attn_q'] },
				loop: { epochs: 1, batch: 2, steps: 2, seed: 13 },
			})
			expect(finetuner).toBeInstanceOf(Finetuner)
			const result = await finetuner.execute()
			expect(result.step).toBe(2)
			expect(result.adapter).toBeDefined()
		} finally {
			await handle.destroy()
		}
	})
})

describe('createTrainQueue', () => {
	it('executes finetune, calibrate, trace, sections, checkpoint, mergeGGUF, and mergeSafetensors jobs with pause/resume and idempotent destroy', async () => {
		const baseBytes = buildTinyBase()
		const baseSource = new MemorySource(baseBytes)
		const created = createRecorder<readonly [number]>()
		const destroyed = createRecorder<readonly [number]>()
		const handles = new WeakMap<TrainQueueResource, () => Promise<void>>()
		const counter = { next: 0 }
		const probeHandle = await createKernelBackwardHandle(baseBytes)
		const queue = createTrainQueue({
			concurrency: 1,
			pool: {
				max: 1,
				create: async (): Promise<TrainQueueResource> => {
					counter.next += 1
					created.handler(counter.next)
					const backbone = await createBackbone(baseSource, {
						executor: createSerialExecutor(),
						strict: true,
					})
					const handle = await createKernelBackwardHandle(baseBytes)
					const resource: TrainQueueResource = { backbone, backward: handle.backward }
					handles.set(resource, async () => {
						await handle.destroy()
						await backbone.destroy()
					})
					return resource
				},
				destroy: async (resource) => {
					destroyed.handler(1)
					const teardown = handles.get(resource)
					if (teardown !== undefined) await teardown()
				},
			},
		})

		try {
			// Pause and resume verification.
			queue.pause()
			const rows = buildFinetuneRows(4)
			const finetuneTask = queue.enqueue({
				job: 'finetune',
				options: {
					mode: 'section',
					tokenizer: probeHandle.tokenizer,
					architecture: probeHandle.architecture,
					base: probeHandle.base,
					rows,
					section: { layers: [0, 1], targets: ['ffn_down'], norms: true },
					loop: { epochs: 1, batch: 2, steps: 2, seed: 17 },
				},
			})
			const settledWhilePaused = await Promise.race([
				finetuneTask.then(() => 'done'),
				new Promise<string>((resolve) => setTimeout(() => resolve('paused'), 30)),
			])
			expect(settledWhilePaused).toBe('paused')
			queue.resume()

			const finetuneResult = await finetuneTask
			if (finetuneResult.job !== 'finetune') throw new Error('Expected finetune result.')
			const trainedSection = requireValue(finetuneResult.result.section)
			const parsed = await readSectionGGUF(new MemorySource(finetuneResult.result.bytes))
			expect(parsed.entries.length).toBeGreaterThan(0)

			// traceSections job
			const sectionsResult = await queue.enqueue({
				job: 'sections',
				options: {
					architecture: probeHandle.architecture,
					examples: [{ tokens: Uint32Array.of(1, 45, 50, 55, 60), prompt: 2 }],
				},
			})
			if (sectionsResult.job !== 'sections') throw new Error('Expected sections result.')
			expect(sectionsResult.result.blocks.length).toBeGreaterThan(0)

			// checkpoint export job
			const store = createMemoryCheckpointStore()
			const ckptResult = await queue.enqueue({
				job: 'checkpoint',
				store,
				id: 'queued-ckpt',
				checkpoint: buildSampleCheckpoint({ mode: 'section' }),
			})
			expect(ckptResult.job).toBe('checkpoint')
			expect(await store.has('queued-ckpt')).toBe(true)

			// mergeGGUF job
			const mergeGGUFResult = await queue.enqueue({
				job: 'mergeGGUF',
				options: {
					source: baseSource,
					section: trainedSection,
					format: 'F32',
				},
			})
			if (mergeGGUFResult.job !== 'mergeGGUF') throw new Error('Expected mergeGGUF result.')
			expect(mergeGGUFResult.bytes.byteLength).toBeGreaterThan(baseBytes.byteLength - 64)

			// mergeSafetensors job
			const sfBase = buildSampleSafetensorsBase(TINY_ARCHITECTURE, 'F32')
			const section = buildSampleSection(TINY_ARCHITECTURE, { includeNorms: false })
			const mergeSfResult = await queue.enqueue({
				job: 'mergeSafetensors',
				options: {
					source: new MemorySource(sfBase),
					section,
					architecture: TINY_ARCHITECTURE,
				},
			})
			if (mergeSfResult.job !== 'mergeSafetensors') {
				throw new Error('Expected mergeSafetensors result.')
			}
			expect(mergeSfResult.bytes.byteLength).toBeGreaterThan(0)

			// traceHead & calibrateAdapter jobs
			const tempBackbone = await createBackbone(baseSource, {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const headTrained = await new Trainer({
					backbone: tempBackbone,
					depth: 2,
					question: REFUND_QUESTION,
					target: 'refund',
					folds: 3,
					penalties: [0.1],
				}).execute(TOPIC_ROWS)

				const traceResult = await queue.enqueue({
					job: 'trace',
					options: {
						record: headTrained.record,
						weights: headTrained.weights,
						state: requireValue(TOPIC_ROWS[0]).state,
					},
				})
				expect(traceResult.job).toBe('trace')

				const adapter = buildSampleAdapter(TINY_ARCHITECTURE, { rank: 2, alpha: 4 })
				const calResult = await queue.enqueue({
					job: 'calibrate',
					options: {
						adapter,
						rows: [
							{ state: 'user: refund one', label: 'a', group: 'g1' },
							{ state: 'user: refund two', label: 'b', group: 'g1' },
							{ state: 'user: chatter one', label: 'a', group: 'g2' },
							{ state: 'user: chatter two', label: 'b', group: 'g2' },
						],
						folds: 2,
						scales: [0, 0.5, 1],
						evaluate: (_scaled, held) => ({ predictions: held.map((row) => row.label) }),
					},
				})
				if (calResult.job !== 'calibrate') throw new Error('Expected calibrate result.')
				expect(calResult.result.safe).toBe(true)
			} finally {
				await tempBackbone.destroy()
			}

			expect(created.count).toBe(1)
		} finally {
			// Idempotent destroy barrier.
			await queue.destroy()
			await queue.destroy()
			await probeHandle.destroy()
		}
		expect(destroyed.count).toBe(1)
	})

	it('cancels an enqueued job with AbortSignal, releases the pooled resource in finally, and catches an ignored-signal negative control', async () => {
		const baseBytes = buildTinyBase()
		const baseSource = new MemorySource(baseBytes)
		const releases = createRecorder<readonly [string]>()
		const handles = new WeakMap<TrainQueueResource, () => Promise<void>>()
		const probeHandle = await createKernelBackwardHandle(baseBytes)
		const queue = createTrainQueue({
			concurrency: 1,
			pool: {
				max: 1,
				create: async (): Promise<TrainQueueResource> => {
					const backbone = await createBackbone(baseSource, {
						executor: createSerialExecutor(),
						strict: true,
					})
					const handle = await createKernelBackwardHandle(baseBytes)
					const resource: TrainQueueResource = { backbone, backward: handle.backward }
					handles.set(resource, async () => {
						await handle.destroy()
						await backbone.destroy()
					})
					return resource
				},
				destroy: async (resource) => {
					releases.handler('destroy')
					const teardown = handles.get(resource)
					if (teardown !== undefined) await teardown()
				},
			},
		})

		try {
			const controller = new AbortController()
			const abortedJob = captureProduction(() =>
				queue.enqueue({
					job: 'finetune',
					signal: controller.signal,
					options: {
						mode: 'adapter',
						tokenizer: probeHandle.tokenizer,
						architecture: probeHandle.architecture,
						base: probeHandle.base,
						rows: buildFinetuneRows(6),
						adapter: { rank: 2, alpha: 4, targets: ['attn_q'] },
						loop: { epochs: 40, batch: 1, steps: 40, seed: 5 },
						on: {
							step: (event) => {
								if (event.step === 1) controller.abort()
							},
						},
					},
				}),
			)
			const outcome = await abortedJob
			expect(extractCode(outcome)).toBe('ABORT')

			// Subsequent job immediately acquires the released single-slot resource and succeeds.
			const followUp = await queue.enqueue({
				job: 'sections',
				options: {
					architecture: probeHandle.architecture,
					examples: [{ tokens: Uint32Array.of(1, 45, 50, 55), prompt: 2 }],
				},
			})
			expect(followUp.job).toBe('sections')
		} finally {
			await queue.destroy()
			await probeHandle.destroy()
		}
		expect(releases.count).toBe(1)

		// Planted negative control (Claim S4-C17): a worker handler that ignores context.signal holds
		// its single pooled slot past abort, blocking the next job for >= 80ms after abort.
		const uncooperative = createWorker<number, { readonly id: number }, number>({
			concurrency: 1,
			pool: {
				max: 1,
				create: async () => ({ id: 1 }),
			},
			handler: async (delayMs) => {
				await new Promise((resolve) => setTimeout(resolve, delayMs))
				return delayMs
			},
		})
		try {
			const controlAbort = new AbortController()
			const pending = captureProduction(() =>
				uncooperative.enqueue(120, { signal: controlAbort.signal }),
			)
			setTimeout(() => controlAbort.abort(), 10)
			await pending
			const afterAbort = performance.now()
			await uncooperative.enqueue(1)
			const poolWait = performance.now() - afterAbort
			// Because the handler ignored context.signal, the pooled slot stayed pinned until the timer expired.
			expect(poolWait).toBeGreaterThanOrEqual(70)
		} finally {
			await uncooperative.destroy()
		}
	})
})
