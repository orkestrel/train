import type { ThreadHostInterface } from '@orkestrel/learn'
import { createBackbone, createSerialExecutor, digestBytes, MemorySource } from '@orkestrel/learn'
import { createNodeThreadHost } from '@orkestrel/learn/server'
import {
	captureProduction,
	createRecorder,
	requireValue,
	scanMatrixCases,
	scanMatrixIdle,
	scanMatrixSilent,
} from '@orkestrel/test'
import { createScratch, readMatrix } from '@orkestrel/test/server'
import {
	buildCheckpointGGUF,
	FIT_BATCH,
	FIT_PROGRAM,
	readCheckpointGGUF,
	SerialFitter,
	ThreadFitter,
	Trainer,
} from '@src/core'
import { createFileCheckpointStore } from '@src/server'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	ABORT_FITTER_CASE,
	buildClusterRows,
	buildFitContext,
	buildFoldJobs,
	buildSampleCheckpoint,
	buildTinyBase,
	cloneProvenanceCaseWithObserved,
	collectCheckpointStoreMatrixCases,
	createTableBackbone,
	extractCode,
	FITTER_CASES,
	FITTER_PENALTIES,
	listTableEntries,
	LONG_FITTER_CASE,
	NOUL_QUESTION,
	REFUND_QUESTION,
	THREAD_SIZES,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_HEADS,
	TOPIC_QUESTION,
	TOPIC_ROWS,
	viewBytes,
	viewHeadBytes,
	viewWeightBytes,
} from '../../setup.js'
import { PROVENANCE_MATRIX_DIRECTORY, runCheckpointAdamSchedule } from '../../setupServer.js'

const BASE = buildTinyBase()
const CASES = FITTER_CASES.map((fitterCase) => [fitterCase.classes, fitterCase] as const)

describe('ThreadFitter on Node workers', () => {
	it.each(CASES)('fits every %i-label head as SerialFitter does', async (_, fitterCase) => {
		const context = buildFitContext(fitterCase)
		const jobs = buildFoldJobs(fitterCase.rows, fitterCase.folds, FITTER_PENALTIES)
		const serial = new SerialFitter()
		await serial.start(context)
		const expected = (await serial.fit(jobs)).map((head) => viewWeightBytes(head))
		const readings: Array<ReadonlyArray<readonly Uint8Array[]>> = []
		for (const size of THREAD_SIZES) {
			const fitter = new ThreadFitter(createNodeThreadHost({ size }))
			try {
				await fitter.start(context)
				readings.push((await fitter.fit(jobs)).map((head) => viewWeightBytes(head)))
			} finally {
				await fitter.destroy()
			}
		}
		expect(readings).toStrictEqual(THREAD_SIZES.map(() => expected))
	})

	it('runs a list longer than its regions hold in batches, as SerialFitter does', async () => {
		const fitterCase = requireValue(FITTER_CASES[0])
		const context = buildFitContext(fitterCase)
		const penalties = Array.from({ length: 10 }, (_, index) => index / 10)
		const jobs = buildFoldJobs(fitterCase.rows, 7, penalties)
		const serial = new SerialFitter()
		await serial.start(context)
		const expected = (await serial.fit(jobs)).map((head) => viewWeightBytes(head))
		const fitter = new ThreadFitter(createNodeThreadHost({ size: 3 }))
		try {
			await fitter.start(context)
			const heads = (await fitter.fit(jobs)).map((head) => viewWeightBytes(head))
			expect(jobs.length).toBeGreaterThan(FIT_BATCH)
			expect(heads).toStrictEqual(expected)
		} finally {
			await fitter.destroy()
		}
	})

	it('reads each head by job index: the order jobs finish in breaks the equality', async () => {
		const context = buildFitContext(LONG_FITTER_CASE)
		const all = Array.from({ length: LONG_FITTER_CASE.rows }, (_, row) => row)
		const quick = Array.from({ length: 6 }, (_, index) => ({
			rows: all.slice(index + 1, index + 13),
			penalty: (index + 1) / 100,
		}))
		const jobs = [{ rows: all, penalty: 0.1 }, ...quick]
		const serial = new SerialFitter()
		await serial.start(context)
		const expected = (await serial.fit(jobs)).map((head) => viewWeightBytes(head))
		const fitter = new ThreadFitter(createNodeThreadHost({ size: 2 }))
		try {
			await fitter.start(context)
			const heads = (await fitter.fit(jobs)).map((head) => viewWeightBytes(head))
			// Job 0 fits every row on one worker while the other worker fits the six quick jobs, so the
			// quick jobs finish first and job 0 finishes last.
			const finished = [...heads.slice(1), ...heads.slice(0, 1)]
			expect(heads).toStrictEqual(expected)
			expect(finished).not.toStrictEqual(expected)
		} finally {
			await fitter.destroy()
		}
	})

	it('halts the workers and rejects with ABORT when the signal aborts mid-batch', async () => {
		const context = buildFitContext(ABORT_FITTER_CASE)
		const all = Array.from({ length: ABORT_FITTER_CASE.rows }, (_, row) => row)
		const jobs = [{ rows: all, penalty: 0.1 }]
		const fitter = new ThreadFitter(createNodeThreadHost({ size: 1 }))
		try {
			await fitter.start(context)
			const controller = new AbortController()
			const started = performance.now()
			const pending = captureProduction(() => fitter.fit(jobs, controller.signal))
			setTimeout(() => controller.abort(), 0)
			const outcome = await pending
			const elapsed = performance.now() - started
			const halted = await captureProduction(() => fitter.fit(jobs))
			expect([extractCode(outcome), extractCode(halted)]).toStrictEqual(['ABORT', 'THREAD'])
			expect(elapsed).toBeLessThan(1000)
		} finally {
			await fitter.destroy()
		}
	})
})

describe('Trainer with threads on Node workers', () => {
	it.each([
		['a binary refund head', { question: REFUND_QUESTION, target: 'refund' }],
		['a three-way topic head', { question: TOPIC_QUESTION }],
	])('writes %s byte-identical to the serial trainer at each size', async (_, change) => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const options = { backbone, depth: 2, folds: 3, repeats: 2, ...change }
			const serial = await new Trainer(options).execute(TOPIC_ROWS)
			const hosts = createRecorder<readonly [ThreadHostInterface]>()
			for (const size of THREAD_SIZES) {
				const trainer = new Trainer({
					...options,
					threads: () => {
						const host = createNodeThreadHost({ size })
						hosts.handler(host)
						return host
					},
				})
				const threaded = await trainer.execute(TOPIC_ROWS)
				const facts = [threaded.record, threaded.labels, threaded.selection, threaded.held]
				expect(threaded.bytes).toStrictEqual(serial.bytes)
				expect(viewHeadBytes(threaded.weights, threaded.record.calibration)).toStrictEqual(
					viewHeadBytes(serial.weights, serial.record.calibration),
				)
				expect(facts).toStrictEqual([serial.record, serial.labels, serial.selection, serial.held])
			}
			const setup = { control: new SharedArrayBuffer(4) }
			const restarts = await Promise.all(
				hosts.calls.map(([host]) => captureProduction(() => host.start(FIT_PROGRAM, setup))),
			)
			const codes = restarts.map((outcome) => extractCode(outcome))
			expect(serial.selection.length).toBe(5)
			expect(hosts.count).toBe(THREAD_SIZES.length)
			expect(codes).toStrictEqual(THREAD_SIZES.map(() => 'DESTROYED'))
		} finally {
			await backbone.destroy()
		}
	})

	it('writes a head on the tiny hybrid base byte-identical to the serial trainer at each size and depth', async () => {
		const backbone = await createBackbone(
			new MemorySource(buildTinyBase(TINY_HYBRID_ARCHITECTURE)),
			{ executor: createSerialExecutor(), strict: true },
		)
		try {
			for (const { depth, file } of TINY_HYBRID_HEADS) {
				const options = {
					backbone,
					depth,
					question: TOPIC_QUESTION,
					folds: 3,
					repeats: 2,
					penalties: [0.01, 1],
				}
				const serial = await new Trainer(options).execute(TOPIC_ROWS)
				expect(await digestBytes(serial.bytes)).toBe(file)
				for (const size of THREAD_SIZES) {
					const trainer = new Trainer({
						...options,
						threads: () => createNodeThreadHost({ size }),
					})
					const threaded = await trainer.execute(TOPIC_ROWS)
					expect(threaded.bytes).toStrictEqual(serial.bytes)
					expect([threaded.record, threaded.selection, threaded.held]).toStrictEqual([
						serial.record,
						serial.selection,
						serial.held,
					])
				}
			}
		} finally {
			await backbone.destroy()
		}
	})

	it('rejects with ABORT in the threaded phase, and destroys its host', async () => {
		const rows = buildClusterRows(
			[
				['fact', 10],
				['correction', 6],
				['chatter', 10],
			],
			3,
			0.3,
		)
		const controller = new AbortController()
		const last = rows.at(-1)?.row.state
		const backbone = createTableBackbone(listTableEntries(rows), {
			record: (state) => {
				if (state === last) setTimeout(() => controller.abort(), 0)
			},
		})
		const hosts = createRecorder<readonly [ThreadHostInterface]>()
		const trainer = new Trainer({
			backbone,
			depth: 2,
			question: NOUL_QUESTION,
			target: 'correction',
			folds: 3,
			threads: () => {
				const host = createNodeThreadHost({ size: 2 })
				hosts.handler(host)
				return host
			},
		})
		const states = rows.map((entry) => entry.row)
		const outcome = await captureProduction(() => trainer.execute(states, controller.signal))
		const [host] = requireValue(hosts.calls[0])
		const setup = { control: new SharedArrayBuffer(4) }
		const restart = await captureProduction(() => host.start(FIT_PROGRAM, setup))
		expect([extractCode(outcome), extractCode(restart)]).toStrictEqual(['ABORT', 'DESTROYED'])
	})

	it('surfaces a refused host start with its code, and destroys the host', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const hosts = createRecorder<readonly [ThreadHostInterface]>()
			const trainer = new Trainer({
				backbone,
				depth: 2,
				question: REFUND_QUESTION,
				target: 'refund',
				folds: 3,
				threads: () => {
					const host = createNodeThreadHost({ size: 1, timeout: 1 })
					hosts.handler(host)
					return host
				},
			})
			const outcome = await captureProduction(() => trainer.execute(TOPIC_ROWS))
			const [host] = requireValue(hosts.calls[0])
			const setup = { control: new SharedArrayBuffer(4) }
			const restart = await captureProduction(() => host.start(FIT_PROGRAM, setup))
			expect([extractCode(outcome), extractCode(restart)]).toStrictEqual(['THREAD', 'DESTROYED'])
		} finally {
			await backbone.destroy()
		}
	})
})

const CHECKPOINT_MATRIX = readMatrix(PROVENANCE_MATRIX_DIRECTORY, 'checkpoint')

describe('FileCheckpointStore persistence, resume, and matrix lifecycle', () => {
	it.for([
		{ mode: 'adapter' as const, fold: undefined },
		{ mode: 'section' as const, fold: 1 },
	])(
		'resumes Adam training bit-for-bit after FileCheckpointStore round-trip for %o',
		async ({ mode, fold }) => {
			const scratch = createScratch()
			try {
				const store = createFileCheckpointStore({ directory: join(scratch.path, 'checkpoints') })
				const initial = buildSampleCheckpoint({ mode, ...(fold === undefined ? {} : { fold }) })
				const uninterrupted = runCheckpointAdamSchedule({ initial, steps: 9, rate: 0.015 })
				const partial = runCheckpointAdamSchedule({ initial, steps: 4, rate: 0.015 })
				await store.save({ id: `run-${mode}`, bytes: buildCheckpointGGUF(partial) })

				const entry = requireValue(await store.load(`run-${mode}`))
				const restored = await readCheckpointGGUF(new MemorySource(entry.bytes), {
					base: initial.base,
					dataset: initial.dataset,
				})
				const resumed = runCheckpointAdamSchedule({ initial: restored, steps: 5, rate: 0.015 })

				expect(resumed.step).toBe(uninterrupted.step)
				expect(resumed.epoch).toBe(uninterrupted.epoch)
				expect(resumed.cursor).toBe(uninterrupted.cursor)
				expect(resumed.rng).toBe(uninterrupted.rng)
				expect(resumed.fold).toBe(uninterrupted.fold)
				expect(Object.hasOwn(restored, 'fold')).toBe(fold !== undefined)
				for (const [index, target] of uninterrupted.targets.entries()) {
					const got = requireValue(resumed.targets[index])
					expect(viewBytes(got.parameters)).toStrictEqual(viewBytes(target.parameters))
					expect(viewBytes(got.first)).toStrictEqual(viewBytes(target.first))
					expect(viewBytes(got.second)).toStrictEqual(viewBytes(target.second))
				}

				const wrongBinding = await captureProduction(() =>
					readCheckpointGGUF(new MemorySource(entry.bytes), { base: 'f'.repeat(64) }),
				)
				expect(extractCode(wrongBinding)).toBe('BINDING')
			} finally {
				scratch.destroy()
			}
		},
	)

	it('passes all FileCheckpointStore checkpoint matrix lifecycle combinations and catches planted drift', async () => {
		const scratch = createScratch()
		try {
			const cases = await collectCheckpointStoreMatrixCases('file', () => {
				const runScratch = createScratch()
				return {
					store: createFileCheckpointStore({ directory: join(runScratch.path, 'store') }),
					cleanup: () => runScratch.destroy(),
				}
			})
			expect(cases).toHaveLength(120)
			expect(scanMatrixCases(CHECKPOINT_MATRIX, cases, 'today')).toStrictEqual([])
			expect(scanMatrixCases(CHECKPOINT_MATRIX, cases, 'ruled')).toStrictEqual([])
			expect(
				scanMatrixSilent(
					CHECKPOINT_MATRIX,
					cases.map((entry) => entry.subject),
					'outcome',
					'today',
				),
			).toStrictEqual([])
			expect(
				scanMatrixIdle(
					CHECKPOINT_MATRIX,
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
				cases.find((entry) => entry.label === 'store/file/absent/load/valid/active'),
			)
			const drifted = scanMatrixCases(
				CHECKPOINT_MATRIX,
				[cloneProvenanceCaseWithObserved(missingCase, 'outcome', 'loaded')],
				'today',
			)
			expect(drifted.some((finding) => finding.rule === 'outcome')).toBe(true)
		} finally {
			scratch.destroy()
		}
	})
})
