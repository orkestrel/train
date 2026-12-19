import { captureProduction, createRecorder, requireValue } from '@orkestrel/test'
import { FIT_BATCH, ThreadFitter } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildFitContext,
	createControlledThreadHost,
	createInertHost,
	extractCode,
	FITTER_CASES,
	readSharedBuffer,
} from '../../../setup.js'

const context = buildFitContext(requireValue(FITTER_CASES[0]))

describe('ThreadFitter', () => {
	describe('start', () => {
		it('starts its host once, over the rows copied into shared memory', async () => {
			const recorder = createRecorder<readonly [string, unknown]>()
			const fitter = new ThreadFitter(createInertHost(3, recorder.handler))
			await fitter.start(context)
			const setup = recorder.calls[0]?.[1]
			const features = new Float32Array(readSharedBuffer(setup, 'features'))
			const labels = new Int32Array(readSharedBuffer(setup, 'labels'))
			const rows = context.features.flatMap((row) => Array.from(row))
			expect(recorder.calls.map(([call]) => call)).toStrictEqual(['start'])
			expect(Array.from(features)).toStrictEqual(rows)
			expect(Array.from(labels)).toStrictEqual(context.labels)
			expect(Reflect.get(Object(setup), 'capacity')).toBe(FIT_BATCH)
		})

		it('holds as many jobs as its host has workers, past FIT_BATCH', async () => {
			const recorder = createRecorder<readonly [string, unknown]>()
			const fitter = new ThreadFitter(createInertHost(FIT_BATCH + 6, recorder.handler))
			await fitter.start(context)
			expect(Reflect.get(Object(recorder.calls[0]?.[1]), 'capacity')).toBe(FIT_BATCH + 6)
		})

		it('refuses a malformed context and an aborted signal before the host starts', async () => {
			const recorder = createRecorder<readonly [string, unknown]>()
			const fitter = new ThreadFitter(createInertHost(2, recorder.handler))
			const malformed = await captureProduction(() => fitter.start({ ...context, classes: 1 }))
			const aborted = await captureProduction(() => fitter.start(context, AbortSignal.abort()))
			expect([extractCode(malformed), extractCode(aborted)]).toStrictEqual(['ARGUMENT', 'ABORT'])
			expect(recorder.count).toBe(0)
		})
	})

	describe('fit', () => {
		it('refuses a fit before start, and one over workers that never counted ready', async () => {
			const fitter = new ThreadFitter(createInertHost(2, createRecorder().handler))
			const early = await captureProduction(() => fitter.fit([]))
			await fitter.start(context)
			const idle = await captureProduction(() => fitter.fit([]))
			expect([extractCode(early), extractCode(idle)]).toStrictEqual(['ARGUMENT', 'THREAD'])
			expect(idle.status === 'rejected' && String(idle.reason)).toMatch(/Not every worker/)
		})
	})

	describe('destroy', () => {
		it('destroys its host, and refuses a start and a fit after', async () => {
			const recorder = createRecorder<readonly [string, unknown]>()
			const fitter = new ThreadFitter(createInertHost(2, recorder.handler))
			await fitter.start(context)
			const again = await captureProduction(() => fitter.start(context))
			await fitter.destroy()
			const restart = await captureProduction(() => fitter.start(context))
			const late = await captureProduction(() => fitter.fit([]))
			const codes = [again, restart, late].map((outcome) => extractCode(outcome))
			expect(codes).toStrictEqual(['ARGUMENT', 'DESTROYED', 'DESTROYED'])
			expect(recorder.calls.map(([call]) => call)).toStrictEqual(['start', 'destroy'])
		})

		it('rejects start with DESTROYED and destroys the host when destroyed mid-start', async () => {
			const controlled = createControlledThreadHost(2)
			const fitter = new ThreadFitter(controlled.host)
			const starting = captureProduction(() => fitter.start(context))
			await fitter.destroy()
			controlled.releaseStart()
			expect(extractCode(await starting)).toBe('DESTROYED')
			expect(controlled.calls).toStrictEqual(['start', 'destroy', 'destroy'])
		})

		it('refuses overlapping fit calls with ARGUMENT and rejects waiting fits on destroy', async () => {
			const controlled = createControlledThreadHost(2)
			const fitter = new ThreadFitter(controlled.host)
			controlled.releaseStart()
			await fitter.start(context)
			controlled.markReady()
			const jobs = [{ rows: [0, 1, 2], penalty: 0.1 }]
			const activeFit = fitter.fit(jobs)
			const overlap = await captureProduction(() => fitter.fit(jobs))
			expect(extractCode(overlap)).toBe('ARGUMENT')
			controlled.markIdle()
			expect(await activeFit).toHaveLength(1)

			const waitingFit = captureProduction(() => fitter.fit(jobs))
			await fitter.destroy()
			expect(extractCode(await waitingFit)).toBe('DESTROYED')
		})
	})
})
