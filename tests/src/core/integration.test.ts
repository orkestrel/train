import { createConversation, createMemoryConversationStore } from '@orkestrel/agent'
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
import { captureProduction } from '@orkestrel/test'
import {
	collectJudgmentRows,
	computeDatasetDigest,
	computeDistributions,
	computeHeadLogits,
	Trainer,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildTinyBase,
	extractCode,
	JUDGE_MODEL,
	REFUND_QUESTION,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_HEADS,
	TOPIC_QUESTION,
	TOPIC_ROWS,
	TOPIC_TEXTS,
	viewBytes,
	viewWeightBytes,
} from '../../setup.js'

describe('src core integration', () => {
	it('trains a head on the judgments stored conversations recorded, corrections included, and learn answers with it', async () => {
		const texts = [
			...Object.entries(TOPIC_TEXTS).flatMap(([label, states]) =>
				states.map((text) => ({ text, label })),
			),
			{ text: 'what is this', label: 'refused' },
			{ text: 'maybe later', label: 'tied' },
		]
		const conversations = texts.map(({ text, label }) => {
			const conversation = createConversation()
			const message = conversation.add({ role: 'user', content: text })
			const record = { id: 'refund', question: REFUND_QUESTION, sources: [message.id] }
			const state = `user: ${text}`
			if (label === 'refused') {
				conversation.judgments.add({
					...record,
					refusal: { missing: ['true', 'false'] },
					model: JUDGE_MODEL,
					state,
				})
				return conversation
			}
			const noul = label === 'refund' ? 0.3 : label === 'tied' ? 0.5 : 0.1
			conversation.judgments.add({
				...record,
				answer: { form: 'noul', noul },
				model: JUDGE_MODEL,
				state,
			})
			if (label === 'refund') {
				conversation.judgments.add({
					...record,
					answer: { form: 'noul', noul: 0.95 },
					model: 'reviewer',
					state,
				})
			}
			return conversation
		})
		const store = createMemoryConversationStore()
		await Promise.all(conversations.map((conversation) => store.set(conversation.snapshot())))
		const stored = await Promise.all(
			conversations.map((conversation) => store.get(conversation.id)),
		)
		const judgments = stored.flatMap((snapshot) => snapshot?.judgments ?? [])
		expect(judgments).toHaveLength(texts.length)
		expect(judgments.filter((judgment) => judgment.model === 'reviewer')).toHaveLength(6)

		const collected = collectJudgmentRows(judgments, { question: REFUND_QUESTION })
		const labels = collected.rows.map((row) => row.label)
		expect([collected.refusals, collected.ties]).toStrictEqual([1, 1])
		const expected = [6, 10].flatMap((count, place) =>
			Array.from({ length: count }, () => (place === 0 ? 'true' : 'false')),
		)
		expect(labels).toStrictEqual(expected)
		expect(collected.rows[0]).toStrictEqual({ state: 'user: refund me', label: 'true' })

		const source = new MemorySource(buildTinyBase())
		const backbone = await createBackbone(source, { executor: createSerialExecutor() })
		try {
			const trainer = new Trainer({
				backbone,
				depth: 2,
				question: REFUND_QUESTION,
				folds: 3,
				penalties: [0.1],
			})
			const result = await trainer.execute(collected.rows)
			expect(result.record.labels).toStrictEqual(['true', 'false'])
			expect(result.labels.map((reading) => reading.rows)).toStrictEqual([6, 10])
			expect(result.record.dataset).toBe(await computeDatasetDigest(collected.rows))
			const head = await createHead(new MemorySource(result.bytes), { backbone })
			const judge = createLearnJudge({ backbone, heads: [head] })
			const state = collected.rows[0]?.state ?? ''
			const request = { state, questions: { refund: REFUND_QUESTION } }
			const answer = await judge.ask(request, new AbortController().signal)
			const feature = await backbone.embed(backbone.tokenizer.encode(state), 2)
			const logits = computeHeadLogits(result.weights, [feature])
			const calibration = result.record.calibration
			const [noul] = computeDistributions(logits, 2, calibration, backbone.strict)
			expect(answer.refusals).toBeUndefined()
			expect(answer.answers['refund']).toStrictEqual({ form: 'noul', noul })
		} finally {
			await backbone.destroy()
		}
	})

	it('trains, calibrates, writes, loads, binds, and judges with a head on the tiny hybrid base at a delta depth and an attention depth', async () => {
		const hybrid = await createBackbone(new MemorySource(buildTinyBase(TINY_HYBRID_ARCHITECTURE)), {
			executor: createSerialExecutor(),
			strict: true,
		})
		const llama = await createBackbone(new MemorySource(buildTinyBase()), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const mixers = computeMixers(hybrid.architecture)
			expect(TINY_HYBRID_HEADS.map(({ depth }) => mixers[depth - 1])).toStrictEqual([
				'delta',
				'attention',
			])
			for (const { depth, features, weights, file } of TINY_HYBRID_HEADS) {
				const embedded = []
				for (const row of TOPIC_ROWS) {
					embedded.push(await hybrid.embed(hybrid.tokenizer.encode(row.state), depth))
				}
				const trainer = new Trainer({
					backbone: hybrid,
					depth,
					question: TOPIC_QUESTION,
					folds: 3,
					repeats: 2,
					penalties: [0.01, 1],
				})
				const result = await trainer.execute(TOPIC_ROWS)
				const calibration = result.record.calibration
				const fitted = joinBytes(viewWeightBytes(result.weights))
				expect(await digestBytes(joinBytes(embedded.map((row) => viewBytes(row))))).toBe(features)
				expect(await digestBytes(fitted)).toBe(weights)
				expect(await digestBytes(result.bytes)).toBe(file)
				expect(result.record.depth).toBe(depth)
				expect(result.record.base).toBe(hybrid.digest)
				expect(result.labels.map((reading) => [reading.label, reading.rows])).toStrictEqual([
					['refund', 6],
					['chatter', 5],
					['fact', 5],
				])
				expect(result.selection.map((reading) => reading.penalty)).toStrictEqual([0.01, 1])
				expect(result.held.length).toBeGreaterThan(0)
				expect([calibration.temperature, ...calibration.bias].every(Number.isFinite)).toBe(true)
				const head = await createHead(new MemorySource(result.bytes), { backbone: hybrid })
				expect(head.record).toEqual(result.record)
				const foreign = await captureProduction(() =>
					createHead(new MemorySource(result.bytes), { backbone: llama }),
				)
				expect(extractCode(foreign)).toBe('BINDING')
				const judge = createLearnJudge({ backbone: hybrid, heads: [head] })
				for (const row of TOPIC_ROWS) {
					const request = { state: row.state, questions: { topic: TOPIC_QUESTION } }
					const answer = await judge.ask(request, new AbortController().signal)
					const feature = await hybrid.embed(hybrid.tokenizer.encode(row.state), depth)
					const logits = computeHeadLogits(result.weights, [feature])
					const distribution = computeDistributions(logits, 3, calibration, hybrid.strict)
					const probabilities = Object.fromEntries(
						result.record.labels.map((label, index) => [label, distribution[index]]),
					)
					expect(answer.refusals).toBeUndefined()
					expect(answer.answers['topic']).toStrictEqual({ form: 'choice', probabilities })
				}
			}
		} finally {
			await hybrid.destroy()
			await llama.destroy()
		}
	})
})
