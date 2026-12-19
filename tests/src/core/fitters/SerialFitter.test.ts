import { captureProduction, requireValue } from '@orkestrel/test'
import { collectRows, SerialFitter } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildFitContext,
	buildFoldJobs,
	extractCode,
	FITTER_CASES,
	FITTER_PENALTIES,
	fitBaselineHead,
	viewWeightBytes,
} from '../../../setup.js'

const binary = buildFitContext(requireValue(FITTER_CASES[0]))
const cases = FITTER_CASES.map((fitterCase) => [fitterCase.classes, fitterCase] as const)

describe('SerialFitter', () => {
	describe('fit', () => {
		it.each(cases)('fits each %i-label job byte-equal to the baseline', async (_, fitterCase) => {
			const context = buildFitContext(fitterCase)
			const jobs = buildFoldJobs(fitterCase.rows, fitterCase.folds, FITTER_PENALTIES)
			const fitter = new SerialFitter()
			await fitter.start(context)
			const heads = (await fitter.fit(jobs)).map((head) => viewWeightBytes(head))
			await fitter.destroy()
			const baseline = jobs.map((job) => {
				const rows = collectRows(context.features, job.rows)
				const labels = collectRows(context.labels, job.rows)
				return viewWeightBytes(fitBaselineHead(rows, labels, context.classes, job.penalty))
			})
			expect(heads).toStrictEqual(baseline)
			expect(heads[1]).not.toStrictEqual(baseline[0])
		})

		it('returns no head for no job', async () => {
			const fitter = new SerialFitter()
			await fitter.start(binary)
			expect(await fitter.fit([])).toStrictEqual([])
		})

		it('fits the rows it took at start, whatever the caller writes after', async () => {
			const features = binary.features.map((feature) => Float32Array.from(feature))
			const jobs = buildFoldJobs(features.length, 3, [0.1])
			const kept = new SerialFitter()
			await kept.start({ ...binary, features })
			for (const feature of features) feature.fill(0)
			const fresh = new SerialFitter()
			await fresh.start(binary)
			const heads = (await kept.fit(jobs)).map((head) => viewWeightBytes(head))
			expect(heads).toStrictEqual((await fresh.fit(jobs)).map((head) => viewWeightBytes(head)))
		})

		it('checks the jobs first, and rejects with ABORT on an aborted signal', async () => {
			const fitter = new SerialFitter()
			await fitter.start(binary)
			const unordered = [{ rows: [2, 1, 0], penalty: 0 }]
			const refused = await captureProduction(() => fitter.fit(unordered, AbortSignal.abort()))
			const jobs = buildFoldJobs(binary.features.length, 3, [0.1])
			const aborted = await captureProduction(() => fitter.fit(jobs, AbortSignal.abort()))
			expect([extractCode(refused), extractCode(aborted)]).toStrictEqual(['ARGUMENT', 'ABORT'])
		})
	})

	describe('start and destroy', () => {
		it('refuses a fit before start, a second start, and both after destroy', async () => {
			const fitter = new SerialFitter()
			const early = await captureProduction(() => fitter.fit([]))
			await fitter.start(binary)
			const again = await captureProduction(() => fitter.start(binary))
			await fitter.destroy()
			await fitter.destroy()
			const restart = await captureProduction(() => fitter.start(binary))
			const late = await captureProduction(() => fitter.fit([]))
			const codes = [early, again, restart, late].map((outcome) => extractCode(outcome))
			expect(codes).toStrictEqual(['ARGUMENT', 'ARGUMENT', 'DESTROYED', 'DESTROYED'])
		})

		it('refuses a context a fit cannot read, and an aborted start', async () => {
			const fitter = new SerialFitter()
			const short = await captureProduction(() => fitter.start({ ...binary, labels: [0, 1] }))
			const aborted = await captureProduction(() => fitter.start(binary, AbortSignal.abort()))
			expect([extractCode(short), extractCode(aborted)]).toStrictEqual(['ARGUMENT', 'ABORT'])
			await fitter.start(binary)
			expect(await fitter.fit([])).toStrictEqual([])
		})

		it('rejects an in-flight fit with DESTROYED when destroyed before completion', async () => {
			const fitter = new SerialFitter()
			await fitter.start(binary)
			const jobs = buildFoldJobs(binary.features.length, 3, [0.1])
			const pending = captureProduction(() => fitter.fit(jobs))
			await fitter.destroy()
			expect(extractCode(await pending)).toBe('DESTROYED')
		})
	})
})
