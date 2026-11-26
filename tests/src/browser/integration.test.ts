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
import { captureProduction, createRecorder, requireValue } from '@orkestrel/test'
import {
	computeDistributions,
	computeHeadLogits,
	FIT_PROGRAM,
	ThreadFitter,
	Trainer,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildClusterRows,
	buildFitContext,
	buildTinyBase,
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
			for (const { depth, features, weights } of TINY_HYBRID_HEADS) {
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
