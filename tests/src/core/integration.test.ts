import { createConversation, createMemoryConversationStore } from '@orkestrel/agent'
import {
	computeMixers,
	createBackbone,
	createHead,
	createLearnJudge,
	createSerialExecutor,
	digestBytes,
	isLearnError,
	joinBytes,
	MemorySource,
} from '@orkestrel/learn'
import {
	buildMatrixDefinition,
	captureError,
	captureProduction,
	collectMatrixOwed,
	scanMatrix,
	scanMatrixCases,
	scanMatrixConflicts,
	scanMatrixIdle,
	scanMatrixReason,
	scanMatrixSilent,
	scanMatrixSpoken,
	scanMatrixUnlisted,
} from '@orkestrel/test'
import { readMatrix } from '@orkestrel/test/server'
import {
	checkFolds,
	checkRowProvenance,
	collectConversationRows,
	collectJudgmentRows,
	computeDatasetDigest,
	computeDistributions,
	computeHeadLogits,
	resolveTrainerSettings,
	traceHead,
	Trainer,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildTinyBase,
	CHOICE_QUESTION,
	createTableBackbone,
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
import {
	buildPairedReasonRecords,
	buildSampleSnapshot,
	cloneProvenanceCaseWithObserved,
	cloneProvenanceMatrixWithConflict,
	cloneProvenanceMatrixWithoutRow,
	cloneProvenanceMatrixWithWhy,
	collectProvenanceMatrixCases,
	CONVERSATION_PROMPT_TEMPLATE,
	createProvenanceReasonEngine,
	LOCAL_ROW_PROVENANCE,
	PROVENANCE_FIELD_STATES,
	PROVENANCE_GROUP_COUNTS,
	PROVENANCE_LABEL_FOLDS,
	PROVENANCE_LEAK_STATES,
	PROVENANCE_MARKERS,
	PROVENANCE_MATRIX_DIRECTORY,
	PROVENANCE_ROW_GROUPS,
	PROVENANCE_SNAPSHOT_STATES,
	PROVENANCE_SPOKEN_RULES,
	PROVENANCE_SURFACES,
} from '../../setupServer.js'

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

	it('traces paired reason records with exact logit identity, calibrated Head.predict parity, and bit-identical causal prefixes', async () => {
		const backbone = await createBackbone(new MemorySource(buildTinyBase()), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const trainer = new Trainer({
				backbone,
				depth: 2,
				question: REFUND_QUESTION,
				target: 'refund',
				folds: 3,
				penalties: [0.1],
			})
			const trained = await trainer.execute(TOPIC_ROWS)
			const head = await createHead(new MemorySource(trained.bytes), { backbone })
			const [firstRecord, secondRecord] = buildPairedReasonRecords()
			const firstTrace = await traceHead({
				backbone,
				record: trained.record,
				weights: trained.weights,
				state: firstRecord.state,
			})
			const secondTrace = await traceHead({
				backbone,
				record: trained.record,
				weights: trained.weights,
				state: secondRecord.state,
			})
			const firstDivergence = firstTrace.tokens.findIndex(
				(token, index) => token.token !== secondTrace.tokens[index]?.token,
			)
			expect(firstRecord.verdict).toBe('admit')
			expect(secondRecord.verdict).toBe('refuse')
			expect(firstDivergence).toBeGreaterThan(0)
			for (const trace of [firstTrace, secondTrace]) {
				const reconstructed = trained.record.labels.map(
					(_, label) =>
						(trained.weights.bias[label] ?? 0) +
						trace.tokens.reduce((sum, token) => sum + (token.shares[label] ?? 0), 0),
				)
				const maxError = Math.max(
					...reconstructed.map((value, label) => Math.abs(value - (trace.logits[label] ?? 0))),
				)
				expect(maxError).toBeLessThanOrEqual(1e-4)
				expect(trace.probabilities).toStrictEqual(head.predict(trace.embedding))
			}
			const prefixEqual = Array.from({ length: firstDivergence }, (_, position) =>
				viewBytes(firstTrace.tokens[position]?.vector ?? new Float64Array(0)).every(
					(byte, offset) =>
						byte === viewBytes(secondTrace.tokens[position]?.vector ?? new Float64Array(0))[offset],
				),
			)
			expect(prefixEqual.every(Boolean)).toBe(true)
			expect(
				viewBytes(firstTrace.tokens[firstDivergence]?.vector ?? new Float64Array(0)),
			).not.toStrictEqual(
				viewBytes(secondTrace.tokens[firstDivergence]?.vector ?? new Float64Array(0)),
			)
		} finally {
			await backbone.destroy()
		}
	})
})

const PROVENANCE_MATRIX = readMatrix(PROVENANCE_MATRIX_DIRECTORY, 'provenance')

describe('src core provenance and fold matrix', () => {
	it('passes structural, conflict, catalog, case, silent, idle, spoken, and @orkestrel/reason parity scans', () => {
		const cases = collectProvenanceMatrixCases()
		const subjects = cases.map((entry) => entry.subject)
		const engine = createProvenanceReasonEngine()
		const todayDefinition = buildMatrixDefinition(PROVENANCE_MATRIX, 'today')
		const ruledDefinition = buildMatrixDefinition(PROVENANCE_MATRIX, 'ruled')

		expect(PROVENANCE_MATRIX.rows).toHaveLength(10)
		expect(PROVENANCE_MATRIX.findings).toStrictEqual([])
		expect(scanMatrix(PROVENANCE_MATRIX)).toStrictEqual([])
		expect(scanMatrixConflicts(PROVENANCE_MATRIX.rows, 'ruled')).toStrictEqual([])
		expect(scanMatrixConflicts(PROVENANCE_MATRIX.rows, 'today')).toStrictEqual([])
		expect(collectMatrixOwed([PROVENANCE_MATRIX])).toStrictEqual([])
		expect(scanMatrixUnlisted(PROVENANCE_MATRIX, 'surface', PROVENANCE_SURFACES)).toStrictEqual([])
		expect(scanMatrixUnlisted(PROVENANCE_MATRIX, 'fields', PROVENANCE_FIELD_STATES)).toStrictEqual(
			[],
		)
		expect(scanMatrixUnlisted(PROVENANCE_MATRIX, 'marker', PROVENANCE_MARKERS)).toStrictEqual([])
		expect(
			scanMatrixUnlisted(PROVENANCE_MATRIX, 'snapshot', PROVENANCE_SNAPSHOT_STATES),
		).toStrictEqual([])
		expect(scanMatrixUnlisted(PROVENANCE_MATRIX, 'rowGroup', PROVENANCE_ROW_GROUPS)).toStrictEqual(
			[],
		)
		expect(
			scanMatrixUnlisted(PROVENANCE_MATRIX, 'groupCount', PROVENANCE_GROUP_COUNTS),
		).toStrictEqual([])
		expect(scanMatrixUnlisted(PROVENANCE_MATRIX, 'leak', PROVENANCE_LEAK_STATES)).toStrictEqual([])
		expect(
			scanMatrixUnlisted(PROVENANCE_MATRIX, 'labelFold', PROVENANCE_LABEL_FOLDS),
		).toStrictEqual([])
		expect(scanMatrixCases(PROVENANCE_MATRIX, cases, 'today')).toStrictEqual([])
		expect(scanMatrixCases(PROVENANCE_MATRIX, cases, 'ruled')).toStrictEqual([])
		expect(scanMatrixSilent(PROVENANCE_MATRIX, subjects, 'outcome', 'today')).toStrictEqual([])
		expect(scanMatrixIdle(PROVENANCE_MATRIX, subjects, 'today')).toStrictEqual([])
		expect(scanMatrixIdle(PROVENANCE_MATRIX, subjects, 'ruled')).toStrictEqual([])
		expect(scanMatrixSpoken(PROVENANCE_MATRIX, PROVENANCE_SPOKEN_RULES)).toStrictEqual([])
		expect(engine.validate(todayDefinition).valid).toBe(true)
		expect(engine.validate(ruledDefinition).valid).toBe(true)
		expect(scanMatrixReason(PROVENANCE_MATRIX, subjects, engine, 'today')).toStrictEqual([])
		expect(scanMatrixReason(PROVENANCE_MATRIX, subjects, engine, 'ruled')).toStrictEqual([])
	})

	it('catches planted negative controls across matrix scanners, reason parity, fold leaks, and hosted markers', () => {
		const cases = collectProvenanceMatrixCases()
		const subjects = cases.map((entry) => entry.subject)
		const engine = createProvenanceReasonEngine()

		// 1. Subject divergence control.
		const admittedCase = cases.find((entry) => entry.label === 'provenance/complete/local/valid')
		expect(admittedCase).toBeDefined()
		const diverged =
			admittedCase === undefined
				? []
				: scanMatrixCases(
						PROVENANCE_MATRIX,
						[cloneProvenanceCaseWithObserved(admittedCase, 'outcome', 'ARGUMENT')],
						'today',
					)
		expect(diverged.some((finding) => finding.rule === 'outcome')).toBe(true)

		// 2. Dropped row control.
		const withoutRow = cloneProvenanceMatrixWithoutRow(PROVENANCE_MATRIX, 'provenance-1')
		expect(scanMatrixSilent(withoutRow, subjects, 'outcome', 'today').length).toBeGreaterThan(0)
		expect(scanMatrixCases(withoutRow, cases, 'today').some((f) => f.rule === 'outcome')).toBe(true)

		// 3. Conflicting outcome control.
		const conflicted = cloneProvenanceMatrixWithConflict(
			PROVENANCE_MATRIX,
			'provenance-1',
			'provenance-999',
			'outcome',
			'ARGUMENT',
		)
		expect(scanMatrix(conflicted).some((finding) => finding.rule === 'conflict')).toBe(true)

		// 4. Ungrounded prose control.
		const ungrounded = cloneProvenanceMatrixWithWhy(
			PROVENANCE_MATRIX,
			'provenance-7',
			'Refuses empty row groups when a fold gap occurs.',
		)
		expect(
			scanMatrixSpoken(ungrounded, PROVENANCE_SPOKEN_RULES).some(
				(finding) => finding.id === 'provenance-7' && finding.rule === 'condition',
			),
		).toBe(true)

		// 5. Unlisted catalog value control.
		expect(
			scanMatrixUnlisted(PROVENANCE_MATRIX, 'marker', [...PROVENANCE_MARKERS, 'cohere']).map(
				(finding) => finding.id,
			),
		).toStrictEqual(['cohere'])

		// 6. Wrong fold leak control.
		const tableBackbone = createTableBackbone([['a', Float32Array.of(1, 2)]], { layers: 2 })
		const foldSettings = resolveTrainerSettings({
			backbone: tableBackbone,
			depth: 1,
			question: CHOICE_QUESTION,
			folds: 3,
		})
		const leakError = captureError(() =>
			checkFolds([0, 1, 2, 1, 0, 2, 0, 1, 2], [0, 0, 0, 1, 1, 1, 2, 2, 2], foldSettings, [
				'g0',
				'g1',
				'g2',
				'g0',
				'g1',
				'g2',
				'g0',
				'g1',
				'g2',
			]),
		)
		expect(isLearnError(leakError) && leakError.code).toBe('ARGUMENT')
		expect(isLearnError(leakError) && leakError.context).toStrictEqual({
			group: 'g0',
			folds: [0, 1],
		})

		// 7. Hosted marker control in direct provenance check and conversation row collection.
		const hostedCheck = captureError(() =>
			checkRowProvenance({ ...LOCAL_ROW_PROVENANCE, source: 'OpenAI-finetune' }),
		)
		const hostedCollect = captureError(() =>
			collectConversationRows([buildSampleSnapshot('conv-hosted')], {
				template: CONVERSATION_PROMPT_TEMPLATE,
				provenance: { ...LOCAL_ROW_PROVENANCE, generator: 'claude-3.5-sonnet' },
			}),
		)
		expect(isLearnError(hostedCheck) && hostedCheck.code).toBe('ARGUMENT')
		expect(isLearnError(hostedCollect) && hostedCollect.code).toBe('ARGUMENT')

		// 8. Reason-engine parity negative control: a disagreeing engine is caught by scanMatrixReason.
		const disagreeing = scanMatrixReason(PROVENANCE_MATRIX, subjects.slice(0, 1), {
			validate: (definition) => engine.validate(definition),
			reason: () => ({
				reasoning: 'logical',
				rules: [{ id: 'provenance-1', state: 'unmet' }],
			}),
		})
		expect(disagreeing.some((finding) => finding.id === 'provenance-1')).toBe(true)
	})
})
