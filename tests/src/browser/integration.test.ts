import type { ThreadHostInterface } from '@orkestrel/learn'
import {
	computeMixers,
	createBackbone,
	createHead,
	createLearnJudge,
	createSerialExecutor,
	digestBytes,
	joinBytes,
	MemorySource,
} from '@orkestrel/learn'
import { createWebThreadHost } from '@orkestrel/learn/browser'
import {
	captureProduction,
	createRecorder,
	parseMatrix,
	requireValue,
	scanMatrixCases,
	scanMatrixIdle,
	scanMatrixSilent,
} from '@orkestrel/test'
import type { Checkpoint, CheckpointTarget } from '@src/core'
import {
	buildCheckpointFile,
	createIndexedDBCheckpointStore,
	readCheckpointStream,
} from '@src/browser'
import {
	buildCheckpointGGUF,
	computeDistributions,
	computeHeadLogits,
	FIT_PROGRAM,
	readCheckpointGGUF,
	stepCheckpointAdam,
	stepRandom,
	ThreadFitter,
	Trainer,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import checkpointMatrixSource from '../../fixtures/matrices/checkpoint.md?raw'
import {
	buildClusterRows,
	buildFitContext,
	buildTinyBase,
	cloneProvenanceCaseWithObserved,
	collectCheckpointStoreMatrixCases,
	createTableBackbone,
	extractCode,
	FITTER_CASES,
	listTableEntries,
	NOUL_QUESTION,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_HEADS,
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
				const judge = createLearnJudge({ backbone, heads: [head] })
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
