import type { ThreadHostInterface } from '@orkestrel/learn'
import { createWebThreadHost } from '@orkestrel/learn/browser'
import { captureProduction, createRecorder, requireValue } from '@orkestrel/test'
import { FIT_PROGRAM, ThreadFitter, Trainer } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildClusterRows,
	buildFitContext,
	createTableBackbone,
	extractCode,
	FITTER_CASES,
	listTableEntries,
	NOUL_QUESTION,
} from '../../setup.js'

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
