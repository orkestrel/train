import type { ThreadHostInterface } from '@orkestrel/infer'
import { isRecord } from '@orkestrel/contract'
import {
	computeMixers,
	createBackbone,
	createGraphicsBackward,
	createHead,
	createInferJudge,
	createSerialExecutor,
	digestBytes,
	joinBytes,
	MemorySource,
	readGGUFHeader,
	readSafetensors,
} from '@orkestrel/infer'
import { createWebThreadHost } from '@orkestrel/infer/browser'
import {
	captureProduction,
	createRecorder,
	parseMatrix,
	requireValue,
	scanMatrixCases,
	scanMatrixIdle,
	scanMatrixSilent,
} from '@orkestrel/test'
import type {
	Checkpoint,
	CheckpointTarget,
	FinetunerStepEvent,
	TrainQueueResource,
} from '@src/core'
import {
	buildCheckpointFile,
	createIndexedDBCheckpointStore,
	readCheckpointStream,
	readStreamBytes,
	streamMergedGGUF,
	streamMergedSafetensors,
} from '@src/browser'
import {
	buildCheckpointGGUF,
	buildSectionGGUF,
	computeDistributions,
	computeHeadLogits,
	createTrainQueue,
	Finetuner,
	FIT_PROGRAM,
	readCheckpointGGUF,
	readSectionGGUF,
	stepCheckpointAdam,
	stepRandom,
	ThreadFitter,
	Trainer,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import checkpointMatrixSource from '../../fixtures/matrices/checkpoint.md?raw'
import trainerMatrixSource from '../../fixtures/matrices/trainer.md?raw'
import {
	buildClusterRows,
	buildFinetuneRows,
	buildFitContext,
	buildSampleSafetensorsBase,
	buildSampleSection,
	buildSeededTinyBase,
	buildTinyBase,
	cloneProvenanceCaseWithObserved,
	collectCheckpointStoreMatrixCases,
	collectTrainerMatrixCases,
	computeCosine,
	CONVERGENCE_LLAMA_ARCHITECTURE,
	CONVERGENCE_QWEN35_ARCHITECTURE,
	createKernelBackwardHandle,
	createTableBackbone,
	extractCode,
	FITTER_CASES,
	flattenArtifactParameters,
	listTableEntries,
	NOUL_QUESTION,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_HEADS,
	TINY_Q80_ARCHITECTURE,
	TOPIC_QUESTION,
	TOPIC_ROWS,
	viewBytes,
	viewWeightBytes,
} from '../../setup.js'

describe('heads on the tiny hybrid base in Chromium', () => {
	it("reads Node's features and fits Node's head weights at a delta depth and an attention depth, and loads and judges with each head", async () => {
		const backbone = await createBackbone(
			new MemorySource(buildTinyBase(TINY_HYBRID_ARCHITECTURE)),
			{ executor: createSerialExecutor(), strict: true },
		)
		try {
			const mixers = computeMixers(backbone.architecture)
			expect(TINY_HYBRID_HEADS.map(({ depth }) => mixers[depth - 1])).toStrictEqual([
				'delta',
				'attention',
			])
			for (const { depth, features, weights, file } of TINY_HYBRID_HEADS) {
				const embedded = []
				for (const row of TOPIC_ROWS) {
					embedded.push(await backbone.embed(backbone.tokenizer.encode(row.state), depth))
				}
				const trainer = new Trainer({
					backbone,
					depth,
					question: TOPIC_QUESTION,
					folds: 3,
					repeats: 2,
					penalties: [0.01, 1],
				})
				const result = await trainer.execute(TOPIC_ROWS)
				const fitted = joinBytes(viewWeightBytes(result.weights))
				expect(await digestBytes(joinBytes(embedded.map((row) => viewBytes(row))))).toBe(features)
				expect(await digestBytes(fitted)).toBe(weights)
				expect(await digestBytes(result.bytes)).toBe(file)
				const head = await createHead(new MemorySource(result.bytes), { backbone })
				expect(head.record).toEqual(result.record)
				const judge = createInferJudge({ backbone, heads: [head] })
				const state = requireValue(TOPIC_ROWS[0]).state
				const request = { state, questions: { topic: TOPIC_QUESTION } }
				const answer = await judge.ask(request, new AbortController().signal)
				const feature = await backbone.embed(backbone.tokenizer.encode(state), depth)
				const logits = computeHeadLogits(result.weights, [feature])
				const calibration = result.record.calibration
				const distribution = computeDistributions(logits, 3, calibration, backbone.strict)
				const probabilities = Object.fromEntries(
					result.record.labels.map((label, index) => [label, distribution[index]]),
				)
				expect(answer.refusals).toBeUndefined()
				expect(answer.answers['topic']).toStrictEqual({ form: 'choice', probabilities })
			}
		} finally {
			await backbone.destroy()
		}
	})
})

describe('threaded fits on a page that is not cross-origin isolated', () => {
	it('runs on a page that is not cross-origin isolated', () => {
		expect(globalThis.crossOriginIsolated).not.toBe(true)
	})

	it('refuses a thread fitter with the HOST code before any worker starts', async () => {
		const host = createWebThreadHost({ size: 2 })
		const context = buildFitContext(requireValue(FITTER_CASES[0]))
		const outcome = await captureProduction(async () => {
			const fitter = new ThreadFitter(host)
			try {
				await fitter.start(context)
			} finally {
				await fitter.destroy()
			}
		})
		await host.destroy()
		expect(extractCode(outcome)).toBe('HOST')
	})

	it('refuses a threaded trainer with the HOST code, and destroys its host', async () => {
		const rows = buildClusterRows(
			[
				['fact', 10],
				['correction', 6],
				['chatter', 10],
			],
			3,
			0.3,
		)
		const embeds = createRecorder<readonly [string]>()
		const hosts = createRecorder<readonly [ThreadHostInterface]>()
		const trainer = new Trainer({
			backbone: createTableBackbone(listTableEntries(rows), { record: embeds.handler }),
			depth: 2,
			question: NOUL_QUESTION,
			target: 'correction',
			folds: 3,
			threads: () => {
				const host = createWebThreadHost({ size: 2 })
				hosts.handler(host)
				return host
			},
		})
		const outcome = await captureProduction(() => trainer.execute(rows.map((entry) => entry.row)))
		const [host] = requireValue(hosts.calls[0])
		const args = [FIT_PROGRAM, {}]
		const restart = await captureProduction((): unknown => Reflect.apply(host.start, host, args))
		// A page without SharedArrayBuffer refuses before the first forward, and one that holds it
		// refuses at the host's start, after the forwards.
		const sharable = typeof SharedArrayBuffer === 'function'
		expect([extractCode(outcome), extractCode(restart)]).toStrictEqual(['HOST', 'DESTROYED'])
		expect(embeds.count).toBe(sharable ? rows.length : 0)
	})
})

describe('IndexedDBCheckpointStore resume and browser persistence in Chromium', () => {
	it.for([
		{ mode: 'adapter' as const, fold: undefined },
		{ mode: 'section' as const, fold: 2 },
	])(
		'resumes Adam training bit-for-bit after IndexedDBCheckpointStore and File stream round-trips for %o',
		async ({ mode, fold }) => {
			const store = createIndexedDBCheckpointStore({
				name: `train-idb-c9-${mode}-${crypto.randomUUID()}`,
			})
			try {
				const initialTargets: readonly CheckpointTarget[] = [
					{
						name: 'blk.0.attn_q.lora_a',
						rows: 2,
						columns: 2,
						parameters: Float32Array.of(0.1, 0.2, 0.3, 0.4),
						first: new Float32Array(4),
						second: new Float32Array(4),
					},
					{
						name: 'blk.0.attn_q.lora_b',
						rows: 2,
						columns: 2,
						parameters: Float32Array.of(-0.2, 0.4, -0.6, 0.8),
						first: new Float32Array(4),
						second: new Float32Array(4),
					},
				]
				const baseCheckpoint: Checkpoint = {
					mode,
					base: 'a'.repeat(64),
					dataset: 'b'.repeat(64),
					step: 0,
					epoch: 0,
					cursor: 0,
					seed: 19,
					rng: 19,
					...(fold === undefined ? {} : { fold }),
					config: { rate: 0.015 },
					targets: initialTargets,
				}
				const [uninterrupted, interrupted] = [7, 3].map((count) =>
					Array.from({ length: count }).reduce<Checkpoint>((current) => {
						const nextStep = current.step + 1
						const stepped = current.targets.reduce<{
							readonly rng: number
							readonly targets: readonly CheckpointTarget[]
						}>(
							(state, target) => {
								const draws = Array.from({ length: target.parameters.length }).reduce<{
									readonly rng: number
									readonly values: readonly number[]
								}>(
									(acc, _, index) => {
										const [draw, updated] = stepRandom(acc.rng)
										return {
											rng: updated,
											values: [
												...acc.values,
												Math.fround((draw - 0.5) * 0.4 + 0.05 * Math.sin(nextStep + index)),
											],
										}
									},
									{ rng: state.rng, values: [] },
								)
								return {
									rng: draws.rng,
									targets: [
										...state.targets,
										stepCheckpointAdam(target, Float32Array.from(draws.values), nextStep, 0.015),
									],
								}
							},
							{ rng: current.rng, targets: [] },
						)
						const nextCursor = (current.cursor + 1) % 4
						return {
							...current,
							step: nextStep,
							epoch: nextCursor === 0 ? current.epoch + 1 : current.epoch,
							cursor: nextCursor,
							rng: stepped.rng,
							targets: stepped.targets,
						}
					}, baseCheckpoint),
				)
				await store.save({
					id: `ckpt-${mode}`,
					bytes: buildCheckpointGGUF(requireValue(interrupted)),
				})
				const loaded = requireValue(await store.load(`ckpt-${mode}`))
				const file = await buildCheckpointFile(loaded.bytes, `ckpt-${mode}`)
				const restored = await readCheckpointStream(file, {
					base: baseCheckpoint.base,
					dataset: baseCheckpoint.dataset,
				})
				const [resumed, wrongRng] = [restored, { ...restored, rng: baseCheckpoint.seed }].map(
					(start) =>
						Array.from({ length: 4 }).reduce<Checkpoint>((current) => {
							const nextStep = current.step + 1
							const stepped = current.targets.reduce<{
								readonly rng: number
								readonly targets: readonly CheckpointTarget[]
							}>(
								(state, target) => {
									const draws = Array.from({ length: target.parameters.length }).reduce<{
										readonly rng: number
										readonly values: readonly number[]
									}>(
										(acc, _, index) => {
											const [draw, updated] = stepRandom(acc.rng)
											return {
												rng: updated,
												values: [
													...acc.values,
													Math.fround((draw - 0.5) * 0.4 + 0.05 * Math.sin(nextStep + index)),
												],
											}
										},
										{ rng: state.rng, values: [] },
									)
									return {
										rng: draws.rng,
										targets: [
											...state.targets,
											stepCheckpointAdam(target, Float32Array.from(draws.values), nextStep, 0.015),
										],
									}
								},
								{ rng: current.rng, targets: [] },
							)
							const nextCursor = (current.cursor + 1) % 4
							return {
								...current,
								step: nextStep,
								epoch: nextCursor === 0 ? current.epoch + 1 : current.epoch,
								cursor: nextCursor,
								rng: stepped.rng,
								targets: stepped.targets,
							}
						}, start),
				)
				const expectedFinal = requireValue(uninterrupted)
				const actualResumed = requireValue(resumed)
				const divergedRun = requireValue(wrongRng)

				expect(actualResumed.step).toBe(expectedFinal.step)
				expect(actualResumed.epoch).toBe(expectedFinal.epoch)
				expect(actualResumed.cursor).toBe(expectedFinal.cursor)
				expect(actualResumed.rng).toBe(expectedFinal.rng)
				expect(actualResumed.fold).toBe(expectedFinal.fold)
				expect(Object.hasOwn(restored, 'fold')).toBe(fold !== undefined)
				for (const [index, expectedTarget] of expectedFinal.targets.entries()) {
					const gotTarget = requireValue(actualResumed.targets[index])
					expect(viewBytes(gotTarget.parameters)).toStrictEqual(
						viewBytes(expectedTarget.parameters),
					)
					expect(viewBytes(gotTarget.first)).toStrictEqual(viewBytes(expectedTarget.first))
					expect(viewBytes(gotTarget.second)).toStrictEqual(viewBytes(expectedTarget.second))
				}

				expect(viewBytes(requireValue(divergedRun.targets[0]).parameters)).not.toStrictEqual(
					viewBytes(requireValue(expectedFinal.targets[0]).parameters),
				)

				const missingRead = await captureProduction(() =>
					readCheckpointGGUF(new MemorySource(loaded.bytes), { base: 'c'.repeat(64) }),
				)
				expect(extractCode(missingRead)).toBe('BINDING')
			} finally {
				await store.clear()
			}
		},
	)

	it('passes all 120 live IndexedDBCheckpointStore checkpoint matrix lifecycle cells in Chromium and catches planted drift', async () => {
		const checkpointMatrix = parseMatrix('checkpoint', checkpointMatrixSource)
		const cases = await collectCheckpointStoreMatrixCases('indexeddb', () => {
			const store = createIndexedDBCheckpointStore({
				name: `train-idb-matrix-${crypto.randomUUID()}`,
			})
			return {
				store,
				cleanup: async () => {
					await store.clear()
				},
			}
		})
		expect(cases).toHaveLength(120)
		expect(scanMatrixCases(checkpointMatrix, cases, 'today')).toStrictEqual([])
		expect(scanMatrixCases(checkpointMatrix, cases, 'ruled')).toStrictEqual([])
		expect(
			scanMatrixSilent(
				checkpointMatrix,
				cases.map((entry) => entry.subject),
				'outcome',
				'today',
			),
		).toStrictEqual([])
		// Every store row (checkpoint-6..18) fires live in Chromium IndexedDB; only codec rows stay idle here.
		expect(
			scanMatrixIdle(
				checkpointMatrix,
				cases.map((entry) => entry.subject),
				'today',
			).map((finding) => finding.id),
		).toStrictEqual([
			'checkpoint-1',
			'checkpoint-2',
			'checkpoint-3',
			'checkpoint-4',
			'checkpoint-5',
		])

		const missingCase = requireValue(
			cases.find((entry) => entry.label === 'store/indexeddb/absent/load/valid/active'),
		)
		const drifted = scanMatrixCases(
			checkpointMatrix,
			[cloneProvenanceCaseWithObserved(missingCase, 'outcome', 'loaded')],
			'today',
		)
		expect(drifted.some((finding) => finding.rule === 'outcome')).toBe(true)
	}, 60_000)
})

describe('Finetuner, Section GGUF, and createTrainQueue offline in Chromium', () => {
	it.for([
		{ name: 'tiny-llama', architecture: CONVERGENCE_LLAMA_ARCHITECTURE },
		{ name: 'tiny-qwen35', architecture: CONVERGENCE_QWEN35_ARCHITECTURE },
	])(
		'converges over 20 AdamW steps in Chromium and preserves base GGUF SHA-256 immutability on $name',
		{ timeout: 30_000 },
		async ({ architecture }) => {
			const baseBytes = buildSeededTinyBase(architecture)
			const beforeDigest = await digestBytes(baseBytes)
			const handle = await createKernelBackwardHandle(baseBytes)
			try {
				const result = await new Finetuner({
					mode: 'adapter',
					backward: handle.backward,
					tokenizer: handle.tokenizer,
					architecture: handle.architecture,
					base: handle.base,
					rows: buildFinetuneRows(2),
					adapter: { rank: 4, alpha: 8 },
					optimizer: { rate: 0.05, warmup: 2, schedule: 'cosine', clip: 2, decay: 0 },
					loop: { epochs: 20, batch: 2, steps: 20, seed: 29 },
				}).execute()

				expect(await digestBytes(baseBytes)).toBe(beforeDigest)
				expect(result.step).toBe(20)
				expect(requireValue(result.history.at(-1)).loss).toBeLessThan(
					0.6 * requireValue(result.history[0]).loss,
				)
			} finally {
				await handle.destroy()
			}
		},
	)

	it.for([
		{ mode: 'adapter' as const, section: undefined },
		{
			mode: 'section' as const,
			section: {
				blocks: 1,
				interval: 3,
				targets: ['ffn_down'] as const,
				norms: true,
			},
		},
	])(
		'resumes 10-step Finetuner bit-for-bit in Chromium IndexedDBCheckpointStore for $mode mode',
		{ timeout: 30_000 },
		async ({ mode, section }) => {
			const store = createIndexedDBCheckpointStore({
				name: `train-idb-ft-${mode}-${crypto.randomUUID()}`,
			})
			const baseBytes = buildTinyBase()
			const rows = buildFinetuneRows(6)
			const modeOptions =
				mode === 'adapter'
					? { adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] as const } }
					: { section }
			const fullHandle = await createKernelBackwardHandle(baseBytes)
			const firstHandle = await createKernelBackwardHandle(baseBytes)
			const secondHandle = await createKernelBackwardHandle(baseBytes)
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

				const stopAtFive = new AbortController()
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
					checkpoint: { store, id: `idb-${mode}`, every: 5 },
				})
				firstRun.emitter.on('checkpoint', (event) => {
					if (event.step === 5) stopAtFive.abort()
				})
				const stopped = await captureProduction(() => firstRun.execute(stopAtFive.signal))
				expect(extractCode(stopped)).toBe('ABORT')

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
					checkpoint: { store, id: `idb-${mode}`, every: 5, resume: true },
				}).execute()

				expect(resumed.step).toBe(uninterrupted.step)
				expect(resumed.rng).toBe(uninterrupted.rng)
				expect(resumed.bytes).toStrictEqual(uninterrupted.bytes)
			} finally {
				await fullHandle.destroy()
				await firstHandle.destroy()
				await secondHandle.destroy()
				await store.clear()
			}
		},
	)

	// Gate BF-1. The pointer record alone holds `slot`, and a slot record alone holds `bytes`.
	it.for(['bytes', 'slot'] as const)(
		'resumes step 25 to 50 within 1e-4 loss and 1e-5 logits, and keeps step 25 byte-intact when the step 26 write holding %s exceeds the quota',
		{ timeout: 120_000 },
		async (field) => {
			const store = createIndexedDBCheckpointStore({
				name: `train-idb-gate-${field}-${crypto.randomUUID()}`,
			})
			const descriptor = requireValue(
				Object.getOwnPropertyDescriptor(IDBObjectStore.prototype, 'put'),
			)
			const baseBytes = buildTinyBase()
			const handles = await Promise.all(
				Array.from({ length: 4 }, () => createKernelBackwardHandle(baseBytes)),
			)
			const [full, first, blocked, second] = handles.map((handle) => ({
				mode: 'adapter' as const,
				backward: handle.backward,
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
				rows: buildFinetuneRows(6),
				adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] as const },
				optimizer: { rate: 0.015, warmup: 2, schedule: 'cosine' as const, clip: 1, decay: 0 },
				loop: { epochs: 50, batch: 2, steps: 50, seed: 47 },
			}))
			try {
				const uninterrupted = await new Finetuner(requireValue(full)).execute()

				const stopAtHalf = new AbortController()
				const firstRun = new Finetuner({
					...requireValue(first),
					checkpoint: { store, id: 'gate', every: 25 },
				})
				firstRun.emitter.on('checkpoint', () => {
					stopAtHalf.abort()
				})
				const stopped = await captureProduction(() => firstRun.execute(stopAtHalf.signal))
				expect(extractCode(stopped)).toBe('ABORT')
				const held = requireValue(await store.load('gate')).bytes
				expect((await readCheckpointGGUF(new MemorySource(held))).step).toBe(25)
				expect(new Set(readGGUFHeader(held).tensors.map((tensor) => tensor.format))).toStrictEqual(
					new Set(['F32']),
				)

				const steps = createRecorder<readonly [FinetunerStepEvent]>()
				const blockedRun = new Finetuner({
					...requireValue(blocked),
					checkpoint: { store, id: 'gate', every: 1, resume: true },
				})
				blockedRun.emitter.on('step', steps.handler)
				Reflect.defineProperty(IDBObjectStore.prototype, 'put', {
					...descriptor,
					value(this: IDBObjectStore, ...args: readonly unknown[]): unknown {
						const [record] = args
						if (isRecord(record) && Object.hasOwn(record, field)) {
							throw new DOMException('The quota has been exceeded.', 'QuotaExceededError')
						}
						return Reflect.apply(descriptor.value, this, args)
					},
				})
				const refused = await captureProduction(() => blockedRun.execute())
				Reflect.defineProperty(IDBObjectStore.prototype, 'put', descriptor)
				expect(extractCode(refused)).toBe('SOURCE')
				expect(refused).toMatchObject({
					reason: { cause: { cause: { name: 'QuotaExceededError' } } },
				})
				expect(steps.calls.map(([event]) => event.step)).toStrictEqual([26])
				expect(requireValue(await store.load('gate')).bytes).toStrictEqual(held)

				const resumed = await new Finetuner({
					...requireValue(second),
					checkpoint: { store, id: 'gate', every: 25, resume: true },
				}).execute()
				expect(resumed.step).toBe(50)
				expect(resumed.history).toHaveLength(25)
				const gaps = resumed.history.map((event, index) =>
					Math.abs(event.loss - requireValue(uninterrupted.history[25 + index]).loss),
				)
				expect(Math.max(...gaps)).toBeLessThan(1e-4)

				const backbone = await createBackbone(new MemorySource(baseBytes), {
					executor: createSerialExecutor(),
					strict: true,
				})
				try {
					const tokens = backbone.tokenizer.encode('ask: refund one')
					const plain = await backbone.predict(tokens)
					await requireValue(backbone.adapt).call(backbone, uninterrupted.adapter)
					const expected = await backbone.predict(tokens)
					await requireValue(backbone.adapt).call(backbone, resumed.adapter)
					const actual = await backbone.predict(tokens)
					const deltas = Array.from(expected, (value, index) =>
						Math.abs(value - (actual[index] ?? Number.NaN)),
					)
					expect(Math.max(...deltas)).toBeLessThanOrEqual(1e-5)
					expect(expected).not.toStrictEqual(plain)
				} finally {
					await backbone.destroy()
				}
			} finally {
				Reflect.defineProperty(IDBObjectStore.prototype, 'put', descriptor)
				for (const handle of handles) await handle.destroy()
				await store.clear()
			}
		},
	)

	it('round-trips buildSectionGGUF/readSectionGGUF with Backbone.section and runs createTrainQueue offline in Chromium', async () => {
		const baseBytes = buildTinyBase(TINY_Q80_ARCHITECTURE)
		const baseDigest = await digestBytes(baseBytes)
		const section = buildSampleSection(TINY_Q80_ARCHITECTURE, { base: baseDigest })
		const sectionBytes = buildSectionGGUF(section, 'F32')
		const reloaded = await readSectionGGUF(new MemorySource(sectionBytes), { base: baseDigest })
		const backbone = await createBackbone(new MemorySource(baseBytes), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			await requireValue(backbone.section).call(backbone, reloaded)
			const logits = await backbone.predict([1, 45, 72])
			expect(logits.length).toBeGreaterThan(0)
			expect(Array.from(logits).every(Number.isFinite)).toBe(true)
		} finally {
			await backbone.destroy()
		}

		const smallBase = buildTinyBase()
		const probe = await createKernelBackwardHandle(smallBase)
		const handles = new WeakMap<TrainQueueResource, () => Promise<void>>()
		const queue = createTrainQueue({
			concurrency: 1,
			pool: {
				max: 1,
				create: async (): Promise<TrainQueueResource> => {
					const handle = await createKernelBackwardHandle(smallBase)
					const pooledBackbone = await createBackbone(new MemorySource(smallBase), {
						executor: createSerialExecutor(),
						strict: true,
					})
					const resource: TrainQueueResource = {
						backbone: pooledBackbone,
						backward: handle.backward,
					}
					handles.set(resource, async () => {
						await handle.destroy()
						await pooledBackbone.destroy()
					})
					return resource
				},
				destroy: async (resource) => {
					const teardown = handles.get(resource)
					if (teardown !== undefined) await teardown()
				},
			},
		})
		try {
			queue.pause()
			const abortController = new AbortController()
			const pendingAbort = captureProduction(() =>
				queue.enqueue({
					job: 'finetune',
					signal: abortController.signal,
					options: {
						mode: 'adapter',
						tokenizer: probe.tokenizer,
						architecture: probe.architecture,
						base: probe.base,
						rows: buildFinetuneRows(4),
						adapter: { rank: 2, alpha: 4, targets: ['attn_q'] },
						loop: { epochs: 20, batch: 2, steps: 20, seed: 5 },
						on: {
							step: (event) => {
								if (event.step === 1) abortController.abort()
							},
						},
					},
				}),
			)
			queue.resume()
			expect(extractCode(await pendingAbort)).toBe('ABORT')

			const traced = await queue.enqueue({
				job: 'sections',
				options: {
					architecture: probe.architecture,
					examples: [{ tokens: Uint32Array.of(1, 45, 50, 55), prompt: 2 }],
				},
			})
			expect(traced.job).toBe('sections')
		} finally {
			await queue.destroy()
			await queue.destroy()
			await probe.destroy()
		}
	}, 30_000)
})

describe('WebGPU GraphicsBackward Finetuner parity, IndexedDB resume, and offline browser streaming merge', () => {
	it.for([
		{ name: 'tiny-llama', architecture: CONVERGENCE_LLAMA_ARCHITECTURE },
		{ name: 'tiny-qwen35', architecture: CONVERGENCE_QWEN35_ARCHITECTURE },
	])(
		'matches KernelBackward 20-step loss and parameter cosine on WebGPU GraphicsBackward with monotonic convergence for $name',
		{ timeout: 60_000 },
		async ({ architecture }) => {
			const baseBytes = buildSeededTinyBase(architecture)
			const beforeDigest = await digestBytes(baseBytes)
			const rows = buildFinetuneRows(2)
			const kernelHandle = await createKernelBackwardHandle(baseBytes)
			const gpuBackward = await createGraphicsBackward({
				context: kernelHandle.context,
				weights: kernelHandle.weights,
				base: kernelHandle.base,
			})
			try {
				const sharedOptions = {
					mode: 'adapter' as const,
					tokenizer: kernelHandle.tokenizer,
					architecture: kernelHandle.architecture,
					base: kernelHandle.base,
					rows,
					adapter: { rank: 4, alpha: 8 },
					optimizer: { rate: 0.012, warmup: 2, schedule: 'cosine' as const, clip: 2, decay: 0 },
					loop: { epochs: 20, batch: 2, steps: 20, seed: 29 },
				}
				const kernelResult = await new Finetuner({
					...sharedOptions,
					backward: kernelHandle.backward,
				}).execute()
				const gpuResult = await new Finetuner({
					...sharedOptions,
					backward: gpuBackward,
				}).execute()

				expect(await digestBytes(baseBytes)).toBe(beforeDigest)
				expect(gpuResult.step).toBe(20)
				expect(gpuResult.history).toHaveLength(20)
				const gpuLosses = gpuResult.history.map((entry) => entry.loss)
				const initialLoss = requireValue(gpuLosses[0])
				const finalLoss = requireValue(gpuLosses.at(-1))
				expect(finalLoss).toBeLessThan(0.6 * initialLoss)
				for (const [index, loss] of gpuLosses.slice(1).entries()) {
					expect(loss).toBeLessThanOrEqual(requireValue(gpuLosses[index]))
				}
				const maxLossDiff = Math.max(
					...kernelResult.history.map((entry, index) =>
						Math.abs(entry.loss - (gpuResult.history[index]?.loss ?? 0)),
					),
				)
				expect(maxLossDiff).toBeLessThanOrEqual(1e-4)
				const cosine = computeCosine(
					flattenArtifactParameters(requireValue(kernelResult.adapter)),
					flattenArtifactParameters(requireValue(gpuResult.adapter)),
				)
				expect(cosine).toBeGreaterThanOrEqual(0.9999)
			} finally {
				await gpuBackward.destroy()
				await kernelHandle.destroy()
			}
		},
	)

	it.for([
		{ mode: 'adapter' as const, section: undefined },
		{
			mode: 'section' as const,
			section: {
				blocks: 1,
				interval: 3,
				targets: ['ffn_down'] as const,
				norms: true,
			},
		},
	])(
		'resumes 10-step WebGPU GraphicsBackward Finetuner bit-for-bit through IndexedDBCheckpointStore in $mode mode',
		{ timeout: 60_000 },
		async ({ mode, section }) => {
			const store = createIndexedDBCheckpointStore({
				name: `train-webgpu-idb-${mode}-${crypto.randomUUID()}`,
			})
			const baseBytes = buildTinyBase()
			const rows = buildFinetuneRows(6)
			const modeOptions =
				mode === 'adapter'
					? { adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] as const } }
					: { section }
			const fullHandle = await createKernelBackwardHandle(baseBytes)
			const firstHandle = await createKernelBackwardHandle(baseBytes)
			const secondHandle = await createKernelBackwardHandle(baseBytes)
			const fullGpu = await createGraphicsBackward({
				context: fullHandle.context,
				weights: fullHandle.weights,
				base: fullHandle.base,
			})
			const firstGpu = await createGraphicsBackward({
				context: firstHandle.context,
				weights: firstHandle.weights,
				base: firstHandle.base,
			})
			const secondGpu = await createGraphicsBackward({
				context: secondHandle.context,
				weights: secondHandle.weights,
				base: secondHandle.base,
			})
			try {
				const uninterrupted = await new Finetuner({
					mode,
					backward: fullGpu,
					tokenizer: fullHandle.tokenizer,
					architecture: fullHandle.architecture,
					base: fullHandle.base,
					rows,
					...modeOptions,
					optimizer: { rate: 0.015, warmup: 2, schedule: 'cosine', clip: 1, decay: 0 },
					loop: { epochs: 10, batch: 2, steps: 10, seed: 47 },
				}).execute()

				const stopAtFive = new AbortController()
				const firstRun = new Finetuner({
					mode,
					backward: firstGpu,
					tokenizer: firstHandle.tokenizer,
					architecture: firstHandle.architecture,
					base: firstHandle.base,
					rows,
					...modeOptions,
					optimizer: { rate: 0.015, warmup: 2, schedule: 'cosine', clip: 1, decay: 0 },
					loop: { epochs: 10, batch: 2, steps: 10, seed: 47 },
					checkpoint: { store, id: `webgpu-${mode}`, every: 5 },
				})
				firstRun.emitter.on('checkpoint', (event) => {
					if (event.step === 5) stopAtFive.abort()
				})
				const stopped = await captureProduction(() => firstRun.execute(stopAtFive.signal))
				expect(extractCode(stopped)).toBe('ABORT')

				const resumed = await new Finetuner({
					mode,
					backward: secondGpu,
					tokenizer: secondHandle.tokenizer,
					architecture: secondHandle.architecture,
					base: secondHandle.base,
					rows,
					...modeOptions,
					optimizer: { rate: 0.015, warmup: 2, schedule: 'cosine', clip: 1, decay: 0 },
					loop: { epochs: 10, batch: 2, steps: 10, seed: 47 },
					checkpoint: { store, id: `webgpu-${mode}`, every: 5, resume: true },
				}).execute()

				expect(resumed.step).toBe(uninterrupted.step)
				expect(resumed.epoch).toBe(uninterrupted.epoch)
				expect(resumed.cursor).toBe(uninterrupted.cursor)
				expect(resumed.rng).toBe(uninterrupted.rng)
				expect(resumed.bytes).toStrictEqual(uninterrupted.bytes)
				expect(resumed.history.map((entry) => entry.loss)).toStrictEqual(
					uninterrupted.history.slice(5).map((entry) => entry.loss),
				)
			} finally {
				await fullGpu.destroy()
				await firstGpu.destroy()
				await secondGpu.destroy()
				await fullHandle.destroy()
				await firstHandle.destroy()
				await secondHandle.destroy()
				await store.clear()
			}
		},
	)

	it('streams merged GGUF and safetensors offline in Chromium from WebGPU-trained adapter and section patches', async () => {
		const baseBytes = buildSeededTinyBase(TINY_ARCHITECTURE)
		const sfBase = buildSampleSafetensorsBase(TINY_ARCHITECTURE, 'F32')
		const rows = buildFinetuneRows(4)
		const adapterHandle = await createKernelBackwardHandle(baseBytes)
		const sectionHandle = await createKernelBackwardHandle(baseBytes)
		const adapterGpu = await createGraphicsBackward({
			context: adapterHandle.context,
			weights: adapterHandle.weights,
			base: adapterHandle.base,
		})
		const sectionGpu = await createGraphicsBackward({
			context: sectionHandle.context,
			weights: sectionHandle.weights,
			base: sectionHandle.base,
		})
		try {
			const adapterRun = await new Finetuner({
				mode: 'adapter',
				backward: adapterGpu,
				tokenizer: adapterHandle.tokenizer,
				architecture: adapterHandle.architecture,
				base: adapterHandle.base,
				rows,
				adapter: { rank: 2, alpha: 4, targets: ['attn_q', 'attn_v', 'ffn_down'] },
				optimizer: { rate: 0.03, warmup: 1, schedule: 'cosine', clip: 1, decay: 0 },
				loop: { epochs: 4, batch: 2, steps: 4, seed: 31 },
			}).execute()
			const sectionRun = await new Finetuner({
				mode: 'section',
				backward: sectionGpu,
				tokenizer: sectionHandle.tokenizer,
				architecture: sectionHandle.architecture,
				base: sectionHandle.base,
				rows,
				section: { layers: [0], targets: ['attn_q', 'ffn_down'], norms: false },
				optimizer: { rate: 0.02, warmup: 1, schedule: 'cosine', clip: 1, decay: 0 },
				loop: { epochs: 4, batch: 2, steps: 4, seed: 31 },
			}).execute()

			const trainedAdapter = requireValue(adapterRun.adapter)
			const trainedSection = requireValue(sectionRun.section)

			const adapterMergedGGUF = await readStreamBytes(
				streamMergedGGUF({
					source: new MemorySource(baseBytes),
					adapter: trainedAdapter,
					format: 'F32',
				}),
			)
			const sectionMergedGGUF = await readStreamBytes(
				streamMergedGGUF({
					source: new MemorySource(baseBytes),
					section: trainedSection,
					format: 'F32',
				}),
			)

			const dynBackbone = await createBackbone(new MemorySource(baseBytes), {
				executor: createSerialExecutor(),
				strict: true,
			})
			const adapterMergedBackbone = await createBackbone(new MemorySource(adapterMergedGGUF), {
				executor: createSerialExecutor(),
				strict: true,
			})
			const sectionMergedBackbone = await createBackbone(new MemorySource(sectionMergedGGUF), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const tokens = dynBackbone.tokenizer.encode('hi')
				await requireValue(dynBackbone.adapt).call(dynBackbone, trainedAdapter)
				const dynAdapterLogits = await dynBackbone.predict(tokens)
				const mergedAdapterLogits = await adapterMergedBackbone.predict(tokens)
				const adapterDiff = Math.max(
					...Array.from(dynAdapterLogits, (value, index) =>
						Math.abs(value - (mergedAdapterLogits[index] ?? 0)),
					),
				)
				expect(adapterDiff).toBeLessThanOrEqual(1e-4)

				await requireValue(dynBackbone.adapt).call(dynBackbone, undefined)
				await requireValue(dynBackbone.section).call(dynBackbone, trainedSection)
				const dynSectionLogits = await dynBackbone.predict(tokens)
				const mergedSectionLogits = await sectionMergedBackbone.predict(tokens)
				const sectionDiff = Math.max(
					...Array.from(dynSectionLogits, (value, index) =>
						Math.abs(value - (mergedSectionLogits[index] ?? 0)),
					),
				)
				expect(sectionDiff).toBeLessThanOrEqual(1e-4)
			} finally {
				await dynBackbone.destroy()
				await adapterMergedBackbone.destroy()
				await sectionMergedBackbone.destroy()
			}

			const sfAdapterUnchanged = await readStreamBytes(
				streamMergedSafetensors({
					source: new MemorySource(sfBase),
					adapter: trainedAdapter,
					architecture: TINY_ARCHITECTURE,
					scale: 0,
				}),
			)
			const sfAdapterMerged = await readStreamBytes(
				streamMergedSafetensors({
					source: new MemorySource(sfBase),
					adapter: trainedAdapter,
					architecture: TINY_ARCHITECTURE,
					scale: 1,
				}),
			)
			const sfSectionMerged = await readStreamBytes(
				streamMergedSafetensors({
					source: new MemorySource(sfBase),
					section: trainedSection,
					architecture: TINY_ARCHITECTURE,
				}),
			)
			expect(sfAdapterUnchanged).toStrictEqual(sfBase)
			expect(sfAdapterMerged.byteLength).toBe(sfBase.byteLength)
			expect(sfAdapterMerged).not.toStrictEqual(sfBase)
			expect(readSafetensors(sfAdapterMerged)[0].length).toBe(readSafetensors(sfBase)[0].length)
			expect(sfSectionMerged.byteLength).toBe(sfBase.byteLength)
			expect(sfSectionMerged).not.toStrictEqual(sfBase)
			expect(readSafetensors(sfSectionMerged)[0].length).toBe(readSafetensors(sfBase)[0].length)
		} finally {
			await adapterGpu.destroy()
			await sectionGpu.destroy()
			await adapterHandle.destroy()
			await sectionHandle.destroy()
		}
	}, 60_000)

	it('passes all live WebGPU GraphicsBackward trainer matrix cells (trainer-1..trainer-13) and catches planted drift', async () => {
		const trainerMatrix = parseMatrix('trainer', trainerMatrixSource)
		const cases = await collectTrainerMatrixCases({
			host: 'webgpu',
			includeCalibrate: false,
			createHandle: async (baseBytes) => {
				const kernelHandle = await createKernelBackwardHandle(baseBytes)
				const gpuBackward = await createGraphicsBackward({
					context: kernelHandle.context,
					weights: kernelHandle.weights,
					base: kernelHandle.base,
				})
				return {
					backward: gpuBackward,
					context: kernelHandle.context,
					weights: kernelHandle.weights,
					architecture: kernelHandle.architecture,
					tokenizer: kernelHandle.tokenizer,
					base: kernelHandle.base,
					destroy: async () => {
						await gpuBackward.destroy()
						await kernelHandle.destroy()
					},
				}
			},
		})
		const subjects = cases.map((entry) => entry.subject)
		expect(cases).toHaveLength(96)
		expect(scanMatrixCases(trainerMatrix, cases, 'today')).toStrictEqual([])
		expect(scanMatrixCases(trainerMatrix, cases, 'ruled')).toStrictEqual([])
		expect(scanMatrixSilent(trainerMatrix, subjects, 'outcome', 'today')).toStrictEqual([])
		// Every finetune row (trainer-1..trainer-13) fires live on WebGPU; only calibrate rows stay idle here.
		expect(
			scanMatrixIdle(trainerMatrix, subjects, 'today').map((finding) => finding.id),
		).toStrictEqual(['trainer-14', 'trainer-15', 'trainer-16', 'trainer-17'])

		const resumedCase = requireValue(
			cases.find((entry) => entry.label === 'finetune/section/lisa/webgpu/matching/clean/active'),
		)
		const drifted = scanMatrixCases(
			trainerMatrix,
			[cloneProvenanceCaseWithObserved(resumedCase, 'outcome', 'converged')],
			'today',
		)
		expect(drifted.some((finding) => finding.rule === 'outcome')).toBe(true)
	}, 120_000)
})
