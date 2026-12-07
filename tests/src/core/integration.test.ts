import { createConversation, createMemoryConversationStore } from '@orkestrel/agent'
import {
	computeMixers,
	createBackbone,
	createHead,
	createInferJudge,
	createSerialExecutor,
	digestBytes,
	isInferError,
	joinBytes,
	MemorySource,
} from '@orkestrel/infer'
import {
	appendMatrixConflict,
	buildMatrixDefinition,
	captureError,
	captureProduction,
	collectMatrixOwed,
	dropMatrixRow,
	parseMatrix,
	replaceMatrixWhy,
	requireValue,
	scanMatrix,
	scanMatrixCases,
	scanMatrixConflicts,
	scanMatrixIdle,
	scanMatrixReason,
	scanMatrixSilent,
	scanMatrixSpoken,
	scanMatrixTransitions,
	scanMatrixUnlisted,
	traceMatrix,
} from '@orkestrel/test'
import { readMatrix } from '@orkestrel/test/server'
import { readFileSync } from 'node:fs'
import {
	admitProvenanceRows,
	buildCheckpointGGUF,
	checkFolds,
	checkRowProvenance,
	CHECKPOINT_KEYS,
	collectConversationRows,
	collectJudgmentRows,
	computeDatasetDigest,
	computeDistributions,
	computeHeadLogits,
	computePairedBootstrap,
	deduplicateFinetuneRows,
	executeCheckedCorrection,
	Finetuner,
	PREFERENCE_STATES,
	readCheckpointGGUF,
	resolveTrainerSettings,
	scanSealedOverlap,
	stepCheckpointAdam,
	traceHead,
	Trainer,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildSampleCheckpoint,
	buildTinyBase,
	CHECKPOINT_MATRIX_EVENTS,
	CHECKPOINT_MATRIX_IDENTIFIERS,
	CHECKPOINT_MATRIX_PRESENCES,
	CHECKPOINT_MATRIX_SIGNALS,
	CHOICE_QUESTION,
	cloneProvenanceCaseWithObserved,
	collectTrainerMatrixCases,
	createKernelBackwardHandle,
	createTableBackbone,
	FINETUNE_LOCAL_PROVENANCE,
	extractCode,
	JUDGE_MODEL,
	PREFERENCE_SPOKEN_RULES,
	REFUND_QUESTION,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_HEADS,
	TOPIC_QUESTION,
	TOPIC_ROWS,
	TOPIC_TEXTS,
	TRAINER_MATRIX_CALIBRATIONS,
	TRAINER_MATRIX_HOSTS,
	TRAINER_MATRIX_MODES,
	TRAINER_MATRIX_PROVENANCES,
	TRAINER_MATRIX_RESUMES,
	TRAINER_MATRIX_ROTATIONS,
	TRAINER_MATRIX_SIGNALS,
	TRAINER_MATRIX_SPOKEN_RULES,
	TRAINER_MATRIX_SURFACES,
	viewBytes,
	viewWeightBytes,
} from '../../setup.js'
import {
	ADAPTER_FORMAT_BINDINGS,
	ADAPTER_FORMAT_CONTAINERS,
	ADAPTER_FORMAT_FAMILIES,
	ADAPTER_FORMAT_OPTIONS,
	ADAPTER_FORMAT_PREFIXES,
	ADAPTER_FORMAT_SCALES,
	ADAPTER_FORMAT_SIGNALS,
	ADAPTER_FORMAT_SPOKEN_RULES,
	ADAPTER_FORMAT_SURFACES,
	buildCheckpointStoreGuards,
	buildPairedReasonRecords,
	buildSampleSnapshot,
	CHECKPOINT_MATRIX_BACKENDS,
	CHECKPOINT_MATRIX_BINDINGS,
	CHECKPOINT_MATRIX_FOLDS,
	CHECKPOINT_MATRIX_FORMATS,
	CHECKPOINT_MATRIX_MODES,
	CHECKPOINT_MATRIX_SURFACES,
	CHECKPOINT_SPOKEN_RULES,
	collectAdapterFormatMatrixCases,
	collectCheckpointCodecMatrixCases,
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
	runCheckpointAdamSchedule,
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
			const judge = createInferJudge({ backbone, heads: [head] })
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
				const judge = createInferJudge({ backbone: hybrid, heads: [head] })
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
		expect(scanMatrixUnlisted(PROVENANCE_MATRIX, 'group', PROVENANCE_ROW_GROUPS)).toStrictEqual([])
		expect(scanMatrixUnlisted(PROVENANCE_MATRIX, 'groups', PROVENANCE_GROUP_COUNTS)).toStrictEqual(
			[],
		)
		expect(scanMatrixUnlisted(PROVENANCE_MATRIX, 'leak', PROVENANCE_LEAK_STATES)).toStrictEqual([])
		expect(scanMatrixUnlisted(PROVENANCE_MATRIX, 'labels', PROVENANCE_LABEL_FOLDS)).toStrictEqual(
			[],
		)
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
		const withoutRow = dropMatrixRow(PROVENANCE_MATRIX, 'provenance-1')
		expect(scanMatrixSilent(withoutRow, subjects, 'outcome', 'today').length).toBeGreaterThan(0)
		expect(scanMatrixCases(withoutRow, cases, 'today').some((f) => f.rule === 'outcome')).toBe(true)

		// 3. Conflicting outcome control.
		const conflicted = appendMatrixConflict(
			PROVENANCE_MATRIX,
			'provenance-1',
			'outcome',
			'ARGUMENT',
			'provenance-999',
		)
		expect(scanMatrix(conflicted).some((finding) => finding.rule === 'conflict')).toBe(true)

		// 4. Ungrounded prose control.
		const ungrounded = replaceMatrixWhy(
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
		expect(isInferError(leakError) && leakError.code).toBe('ARGUMENT')
		expect(isInferError(leakError) && leakError.context).toStrictEqual({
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
		expect(isInferError(hostedCheck) && hostedCheck.code).toBe('ARGUMENT')
		expect(isInferError(hostedCollect) && hostedCollect.code).toBe('ARGUMENT')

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

const CHECKPOINT_MATRIX = readMatrix(PROVENANCE_MATRIX_DIRECTORY, 'checkpoint')

describe('src core checkpoint resume and matrix', () => {
	it.for([
		{ mode: 'adapter' as const, fold: undefined },
		{ mode: 'section' as const, fold: 2 },
	])(
		'matches uninterrupted Adam training bit-for-bit after GGUF resume for %o',
		async ({ mode, fold }) => {
			const initial = buildSampleCheckpoint({ mode, ...(fold === undefined ? {} : { fold }) })
			const uninterrupted = runCheckpointAdamSchedule({ initial, steps: 8, rate: 0.015 })
			const beforeInterrupt = runCheckpointAdamSchedule({ initial, steps: 3, rate: 0.015 })
			const encoded = buildCheckpointGGUF(beforeInterrupt)
			const restored = await readCheckpointGGUF(new MemorySource(encoded), {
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
			expect(resumed.targets.map((target) => target.name)).toStrictEqual(
				uninterrupted.targets.map((target) => target.name),
			)
			for (const [index, target] of uninterrupted.targets.entries()) {
				const got = resumed.targets[index]
				expect(got).toBeDefined()
				expect(viewBytes(got?.parameters ?? new Float32Array(0))).toStrictEqual(
					viewBytes(target.parameters),
				)
				expect(viewBytes(got?.first ?? new Float32Array(0))).toStrictEqual(viewBytes(target.first))
				expect(viewBytes(got?.second ?? new Float32Array(0))).toStrictEqual(
					viewBytes(target.second),
				)
			}
		},
	)

	it('catches planted resume divergence when rng restore is skipped or adam.m tensor is dropped', async () => {
		const initial = buildSampleCheckpoint({ mode: 'adapter', fold: 0 })
		const uninterrupted = runCheckpointAdamSchedule({ initial, steps: 6, rate: 0.015 })
		const beforeInterrupt = runCheckpointAdamSchedule({ initial, steps: 3, rate: 0.015 })
		const restored = await readCheckpointGGUF(
			new MemorySource(buildCheckpointGGUF(beforeInterrupt)),
		)
		const wrongRng = runCheckpointAdamSchedule({
			initial: { ...restored, rng: initial.seed >>> 0 },
			steps: 3,
			rate: 0.015,
		})
		expect(viewBytes(wrongRng.targets[0]?.parameters ?? new Float32Array(0))).not.toStrictEqual(
			viewBytes(uninterrupted.targets[0]?.parameters ?? new Float32Array(0)),
		)

		const restoredFirst = requireValue(restored.targets[0])
		const zeroMoments = {
			...restoredFirst,
			first: new Float32Array(restoredFirst.first.length),
		}
		const gradient = Float32Array.from({ length: restoredFirst.parameters.length }, () => 0.1)
		const corruptedMoments = stepCheckpointAdam(zeroMoments, gradient, restored.step + 1, 0.015)
		const intactNext = stepCheckpointAdam(restoredFirst, gradient, restored.step + 1, 0.015)
		expect(viewBytes(corruptedMoments.parameters)).not.toStrictEqual(
			viewBytes(intactNext.parameters),
		)
		expect(Object.keys(CHECKPOINT_KEYS).length).toBeGreaterThan(0)
	})

	it('passes structural, conflict, catalog, transition, codec case, silent, idle, spoken, and @orkestrel/reason parity scans', async () => {
		const codecCases = await collectCheckpointCodecMatrixCases()
		const codecSubjects = codecCases.map((entry) => entry.subject)
		const engine = createProvenanceReasonEngine()

		expect(CHECKPOINT_MATRIX.rows).toHaveLength(18)
		expect(CHECKPOINT_MATRIX.findings).toStrictEqual([])
		expect(scanMatrix(CHECKPOINT_MATRIX)).toStrictEqual([])
		expect(scanMatrixConflicts(CHECKPOINT_MATRIX.rows, 'ruled')).toStrictEqual([])
		expect(scanMatrixConflicts(CHECKPOINT_MATRIX.rows, 'today')).toStrictEqual([])
		expect(collectMatrixOwed([CHECKPOINT_MATRIX])).toStrictEqual([])
		expect(
			scanMatrixUnlisted(CHECKPOINT_MATRIX, 'surface', CHECKPOINT_MATRIX_SURFACES),
		).toStrictEqual([])
		expect(scanMatrixUnlisted(CHECKPOINT_MATRIX, 'mode', CHECKPOINT_MATRIX_MODES)).toStrictEqual([])
		expect(scanMatrixUnlisted(CHECKPOINT_MATRIX, 'fold', CHECKPOINT_MATRIX_FOLDS)).toStrictEqual([])
		expect(
			scanMatrixUnlisted(CHECKPOINT_MATRIX, 'format', CHECKPOINT_MATRIX_FORMATS),
		).toStrictEqual([])
		expect(
			scanMatrixUnlisted(CHECKPOINT_MATRIX, 'binding', CHECKPOINT_MATRIX_BINDINGS),
		).toStrictEqual([])
		expect(
			scanMatrixUnlisted(CHECKPOINT_MATRIX, 'backend', CHECKPOINT_MATRIX_BACKENDS),
		).toStrictEqual([])
		expect(
			scanMatrixUnlisted(CHECKPOINT_MATRIX, 'from', CHECKPOINT_MATRIX_PRESENCES),
		).toStrictEqual([])
		expect(scanMatrixUnlisted(CHECKPOINT_MATRIX, 'event', CHECKPOINT_MATRIX_EVENTS)).toStrictEqual(
			[],
		)
		expect(
			scanMatrixUnlisted(CHECKPOINT_MATRIX, 'identifier', CHECKPOINT_MATRIX_IDENTIFIERS),
		).toStrictEqual([])
		expect(
			scanMatrixUnlisted(CHECKPOINT_MATRIX, 'signal', CHECKPOINT_MATRIX_SIGNALS),
		).toStrictEqual([])
		expect(scanMatrixCases(CHECKPOINT_MATRIX, codecCases, 'today')).toStrictEqual([])
		expect(scanMatrixCases(CHECKPOINT_MATRIX, codecCases, 'ruled')).toStrictEqual([])
		expect(
			scanMatrixTransitions(CHECKPOINT_MATRIX, {
				states: CHECKPOINT_MATRIX_PRESENCES,
				events: CHECKPOINT_MATRIX_EVENTS,
				initial: ['absent'],
				guards: buildCheckpointStoreGuards(),
				time: 'today',
			}),
		).toStrictEqual([])
		expect(scanMatrixSilent(CHECKPOINT_MATRIX, codecSubjects, 'outcome', 'today')).toStrictEqual([])
		const idleInCore = scanMatrixIdle(CHECKPOINT_MATRIX, codecSubjects, 'today')
		// Only store rows (checkpoint-6..18) remain idle in core; server and browser suites execute all 120 live store cells each.
		expect(idleInCore.map((finding) => finding.id)).toStrictEqual(
			Array.from({ length: 13 }, (_, index) => `checkpoint-${index + 6}`),
		)
		expect(scanMatrixSpoken(CHECKPOINT_MATRIX, CHECKPOINT_SPOKEN_RULES)).toStrictEqual([])
		expect(engine.validate(buildMatrixDefinition(CHECKPOINT_MATRIX, 'today')).valid).toBe(true)
		expect(scanMatrixReason(CHECKPOINT_MATRIX, codecSubjects, engine, 'today')).toStrictEqual([])
		expect(scanMatrixReason(CHECKPOINT_MATRIX, codecSubjects, engine, 'ruled')).toStrictEqual([])
	})

	it('catches planted negative controls on checkpoint matrix', async () => {
		const codecCases = await collectCheckpointCodecMatrixCases()
		const codecSubjects = codecCases.map((entry) => entry.subject)
		const admitted = codecCases.find(
			(entry) => entry.label === 'codec/adapter/omitted/valid/matched',
		)
		expect(admitted).toBeDefined()
		const diverged = scanMatrixCases(
			CHECKPOINT_MATRIX,
			admitted === undefined
				? []
				: [cloneProvenanceCaseWithObserved(admitted, 'outcome', 'FORMAT')],
			'today',
		)
		expect(diverged.some((finding) => finding.rule === 'outcome')).toBe(true)

		const withoutRow = dropMatrixRow(CHECKPOINT_MATRIX, 'checkpoint-5')
		expect(scanMatrixSilent(withoutRow, codecSubjects, 'outcome', 'today').length).toBeGreaterThan(
			0,
		)

		const conflicted = appendMatrixConflict(
			CHECKPOINT_MATRIX,
			'checkpoint-1',
			'outcome',
			'BINDING',
			'checkpoint-999',
		)
		expect(scanMatrix(conflicted).some((finding) => finding.rule === 'conflict')).toBe(true)

		const ungrounded = replaceMatrixWhy(
			CHECKPOINT_MATRIX,
			'checkpoint-6',
			'Aborts any store operation for an empty identifier when the abort signal is aborted.',
		)
		expect(
			scanMatrixSpoken(ungrounded, CHECKPOINT_SPOKEN_RULES).some(
				(finding) => finding.id === 'checkpoint-6' && finding.rule === 'condition',
			),
		).toBe(true)
	})
})

const ADAPTER_FORMAT_MATRIX = readMatrix(PROVENANCE_MATRIX_DIRECTORY, 'adapterFormat')

describe('src core adapterFormat matrix', () => {
	it('passes structural, conflict, catalog, case, silent, idle, spoken, and @orkestrel/reason parity scans', async () => {
		const cases = await collectAdapterFormatMatrixCases()
		const subjects = cases.map((entry) => entry.subject)
		const engine = createProvenanceReasonEngine()

		expect(ADAPTER_FORMAT_MATRIX.rows).toHaveLength(9)
		expect(ADAPTER_FORMAT_MATRIX.findings).toStrictEqual([])
		expect(scanMatrix(ADAPTER_FORMAT_MATRIX)).toStrictEqual([])
		expect(scanMatrixConflicts(ADAPTER_FORMAT_MATRIX.rows, 'ruled')).toStrictEqual([])
		expect(scanMatrixConflicts(ADAPTER_FORMAT_MATRIX.rows, 'today')).toStrictEqual([])
		expect(collectMatrixOwed([ADAPTER_FORMAT_MATRIX])).toStrictEqual([])
		expect(
			scanMatrixUnlisted(ADAPTER_FORMAT_MATRIX, 'surface', ADAPTER_FORMAT_SURFACES),
		).toStrictEqual([])
		expect(
			scanMatrixUnlisted(ADAPTER_FORMAT_MATRIX, 'family', ADAPTER_FORMAT_FAMILIES),
		).toStrictEqual([])
		expect(
			scanMatrixUnlisted(ADAPTER_FORMAT_MATRIX, 'prefix', ADAPTER_FORMAT_PREFIXES),
		).toStrictEqual([])
		expect(
			scanMatrixUnlisted(ADAPTER_FORMAT_MATRIX, 'option', ADAPTER_FORMAT_OPTIONS),
		).toStrictEqual([])
		expect(
			scanMatrixUnlisted(ADAPTER_FORMAT_MATRIX, 'format', ADAPTER_FORMAT_CONTAINERS),
		).toStrictEqual([])
		expect(scanMatrixUnlisted(ADAPTER_FORMAT_MATRIX, 'scale', ADAPTER_FORMAT_SCALES)).toStrictEqual(
			[],
		)
		expect(
			scanMatrixUnlisted(ADAPTER_FORMAT_MATRIX, 'binding', ADAPTER_FORMAT_BINDINGS),
		).toStrictEqual([])
		expect(
			scanMatrixUnlisted(ADAPTER_FORMAT_MATRIX, 'signal', ADAPTER_FORMAT_SIGNALS),
		).toStrictEqual([])
		expect(scanMatrixCases(ADAPTER_FORMAT_MATRIX, cases, 'today')).toStrictEqual([])
		expect(scanMatrixCases(ADAPTER_FORMAT_MATRIX, cases, 'ruled')).toStrictEqual([])
		expect(scanMatrixSilent(ADAPTER_FORMAT_MATRIX, subjects, 'outcome', 'today')).toStrictEqual([])
		expect(scanMatrixIdle(ADAPTER_FORMAT_MATRIX, subjects, 'today')).toStrictEqual([])
		expect(scanMatrixSpoken(ADAPTER_FORMAT_MATRIX, ADAPTER_FORMAT_SPOKEN_RULES)).toStrictEqual([])
		expect(engine.validate(buildMatrixDefinition(ADAPTER_FORMAT_MATRIX, 'today')).valid).toBe(true)
		expect(scanMatrixReason(ADAPTER_FORMAT_MATRIX, subjects, engine, 'today')).toStrictEqual([])
		expect(scanMatrixReason(ADAPTER_FORMAT_MATRIX, subjects, engine, 'ruled')).toStrictEqual([])
	})

	it('catches planted negative controls on adapterFormat matrix', async () => {
		const cases = await collectAdapterFormatMatrixCases()
		const subjects = cases.map((entry) => entry.subject)
		const groupedCase = requireValue(
			cases.find((entry) => entry.label === 'bijection/grouped/canonical/standard'),
		)
		const diverged = scanMatrixCases(
			ADAPTER_FORMAT_MATRIX,
			[cloneProvenanceCaseWithObserved(groupedCase, 'outcome', 'exact')],
			'today',
		)
		expect(diverged.some((finding) => finding.rule === 'outcome')).toBe(true)

		const withoutRow = dropMatrixRow(ADAPTER_FORMAT_MATRIX, 'adapterFormat-5')
		expect(scanMatrixSilent(withoutRow, subjects, 'outcome', 'today').length).toBeGreaterThan(0)

		const conflicted = appendMatrixConflict(
			ADAPTER_FORMAT_MATRIX,
			'adapterFormat-3',
			'outcome',
			'BINDING',
			'adapterFormat-999',
		)
		expect(scanMatrix(conflicted).some((finding) => finding.rule === 'conflict')).toBe(true)

		const ungrounded = replaceMatrixWhy(
			ADAPTER_FORMAT_MATRIX,
			'adapterFormat-6',
			'Aborts streaming safetensors merge for llama when the abort signal is aborted.',
		)
		expect(
			scanMatrixSpoken(ungrounded, ADAPTER_FORMAT_SPOKEN_RULES).some(
				(finding) => finding.id === 'adapterFormat-6' && finding.rule === 'condition',
			),
		).toBe(true)
	})
})

const TRAINER_MATRIX = readMatrix(PROVENANCE_MATRIX_DIRECTORY, 'trainer')

describe('src core trainer matrix', () => {
	it('passes structural, conflict, catalog, case, silent, idle, spoken, and @orkestrel/reason parity scans', async () => {
		const cases = await collectTrainerMatrixCases()
		const subjects = cases.map((entry) => entry.subject)
		const engine = createProvenanceReasonEngine()

		expect(TRAINER_MATRIX.rows).toHaveLength(17)
		expect(TRAINER_MATRIX.findings).toStrictEqual([])
		expect(scanMatrix(TRAINER_MATRIX)).toStrictEqual([])
		expect(scanMatrixConflicts(TRAINER_MATRIX.rows, 'ruled')).toStrictEqual([])
		expect(scanMatrixConflicts(TRAINER_MATRIX.rows, 'today')).toStrictEqual([])
		expect(collectMatrixOwed([TRAINER_MATRIX])).toStrictEqual([])
		expect(scanMatrixUnlisted(TRAINER_MATRIX, 'surface', TRAINER_MATRIX_SURFACES)).toStrictEqual([])
		expect(scanMatrixUnlisted(TRAINER_MATRIX, 'mode', TRAINER_MATRIX_MODES)).toStrictEqual([])
		expect(scanMatrixUnlisted(TRAINER_MATRIX, 'rotation', TRAINER_MATRIX_ROTATIONS)).toStrictEqual(
			[],
		)
		expect(scanMatrixUnlisted(TRAINER_MATRIX, 'host', TRAINER_MATRIX_HOSTS)).toStrictEqual([])
		expect(scanMatrixUnlisted(TRAINER_MATRIX, 'resume', TRAINER_MATRIX_RESUMES)).toStrictEqual([])
		expect(
			scanMatrixUnlisted(TRAINER_MATRIX, 'provenance', TRAINER_MATRIX_PROVENANCES),
		).toStrictEqual([])
		expect(
			scanMatrixUnlisted(TRAINER_MATRIX, 'calibration', TRAINER_MATRIX_CALIBRATIONS),
		).toStrictEqual([])
		expect(scanMatrixUnlisted(TRAINER_MATRIX, 'signal', TRAINER_MATRIX_SIGNALS)).toStrictEqual([])
		expect(scanMatrixCases(TRAINER_MATRIX, cases, 'today')).toStrictEqual([])
		expect(scanMatrixCases(TRAINER_MATRIX, cases, 'ruled')).toStrictEqual([])
		expect(scanMatrixSilent(TRAINER_MATRIX, subjects, 'outcome', 'today')).toStrictEqual([])
		expect(scanMatrixIdle(TRAINER_MATRIX, subjects, 'today')).toStrictEqual([])
		expect(scanMatrixIdle(TRAINER_MATRIX, subjects, 'ruled')).toStrictEqual([])
		expect(scanMatrixSpoken(TRAINER_MATRIX, TRAINER_MATRIX_SPOKEN_RULES)).toStrictEqual([])
		expect(engine.validate(buildMatrixDefinition(TRAINER_MATRIX, 'today')).valid).toBe(true)
		expect(scanMatrixReason(TRAINER_MATRIX, subjects, engine, 'today')).toStrictEqual([])
		expect(scanMatrixReason(TRAINER_MATRIX, subjects, engine, 'ruled')).toStrictEqual([])
	}, 60_000)

	it('catches planted negative controls on trainer matrix', async () => {
		const cases = await collectTrainerMatrixCases()
		const subjects = cases.map((entry) => entry.subject)
		const resumedCase = requireValue(
			cases.find((entry) => entry.label === 'finetune/section/lisa/cpu/matching/clean/active'),
		)
		const diverged = scanMatrixCases(
			TRAINER_MATRIX,
			[cloneProvenanceCaseWithObserved(resumedCase, 'outcome', 'drifted')],
			'today',
		)
		expect(diverged.some((finding) => finding.rule === 'outcome')).toBe(true)

		const withoutRow = dropMatrixRow(TRAINER_MATRIX, 'trainer-13')
		expect(scanMatrixSilent(withoutRow, subjects, 'outcome', 'today').length).toBeGreaterThan(0)

		const conflicted = appendMatrixConflict(
			TRAINER_MATRIX,
			'trainer-10',
			'outcome',
			'BINDING',
			'trainer-999',
		)
		expect(scanMatrix(conflicted).some((finding) => finding.rule === 'conflict')).toBe(true)

		const ungrounded = replaceMatrixWhy(
			TRAINER_MATRIX,
			'trainer-6',
			'Aborts an adapter run when the zero-flip abort signal fires mid-segment with ABORT.',
		)
		expect(
			scanMatrixSpoken(ungrounded, TRAINER_MATRIX_SPOKEN_RULES).some(
				(finding) => finding.id === 'trainer-6' && finding.rule === 'condition',
			),
		).toBe(true)
	}, 60_000)
})

const PREFERENCE_GUARD_DEFAULT = {
	rules: 'pass',
	provenance: 'local',
	overlap: 'clean',
	repeat: 'steady',
	head: 'met',
	wager: 'safe',
	alone: 'zero',
	stack: 'zero',
	orthogonal: 'absent',
	control: 'beaten',
} as const

const PREFERENCE_TODAY_GUARDS = [
	PREFERENCE_GUARD_DEFAULT,
	{ ...PREFERENCE_GUARD_DEFAULT, rules: 'fail' },
	{ ...PREFERENCE_GUARD_DEFAULT, provenance: 'hosted' },
	{ ...PREFERENCE_GUARD_DEFAULT, overlap: 'flagged' },
	{ ...PREFERENCE_GUARD_DEFAULT, repeat: 'unsteady' },
	{ ...PREFERENCE_GUARD_DEFAULT, head: 'unmet' },
	{ ...PREFERENCE_GUARD_DEFAULT, wager: 'unsafe' },
	{ ...PREFERENCE_GUARD_DEFAULT, alone: 'some' },
	{ ...PREFERENCE_GUARD_DEFAULT, stack: 'some', orthogonal: 'absent' },
	{ ...PREFERENCE_GUARD_DEFAULT, control: 'unbeaten' },
] as const

const PREFERENCE_MATRIX_GUARDS = [
	...PREFERENCE_TODAY_GUARDS,
	{ ...PREFERENCE_GUARD_DEFAULT, stack: 'some', orthogonal: 'zero' },
	{ ...PREFERENCE_GUARD_DEFAULT, stack: 'some', orthogonal: 'some' },
] as const

const PREFERENCE_RULED_CASES = [
	{
		label: 'preference-1',
		subject: { phase: 'paired', ...PREFERENCE_GUARD_DEFAULT },
		observed: { next: 'chosen' },
	},
	{
		label: 'preference-2',
		subject: { phase: 'paired', ...PREFERENCE_GUARD_DEFAULT, rules: 'fail' },
		observed: { next: 'rejected' },
	},
	{
		label: 'preference-3',
		subject: { phase: 'paired', ...PREFERENCE_GUARD_DEFAULT, provenance: 'hosted' },
		observed: { next: 'rejected' },
	},
	{
		label: 'preference-4',
		subject: { phase: 'paired', ...PREFERENCE_GUARD_DEFAULT, overlap: 'flagged' },
		observed: { next: 'rejected' },
	},
	{
		label: 'preference-5',
		subject: { phase: 'chosen', ...PREFERENCE_GUARD_DEFAULT },
		observed: { next: 'judged' },
	},
	{
		label: 'preference-6',
		subject: { phase: 'chosen', ...PREFERENCE_GUARD_DEFAULT, repeat: 'unsteady' },
		observed: { next: 'rejected' },
	},
	{
		label: 'preference-7',
		subject: { phase: 'chosen', ...PREFERENCE_GUARD_DEFAULT, head: 'unmet' },
		observed: { next: 'rejected' },
	},
	{
		label: 'preference-8',
		subject: { phase: 'judged', ...PREFERENCE_GUARD_DEFAULT },
		observed: { next: 'fitted' },
	},
	{
		label: 'preference-9',
		subject: { phase: 'fitted', ...PREFERENCE_GUARD_DEFAULT },
		observed: { next: 'scaled' },
	},
	{
		label: 'preference-10',
		subject: { phase: 'fitted', ...PREFERENCE_GUARD_DEFAULT, wager: 'unsafe' },
		observed: { next: 'rejected' },
	},
	{
		label: 'preference-11',
		subject: { phase: 'scaled', ...PREFERENCE_GUARD_DEFAULT },
		observed: { next: 'sealed' },
	},
	{
		label: 'preference-12',
		subject: { phase: 'scaled', ...PREFERENCE_GUARD_DEFAULT, alone: 'some' },
		observed: { next: 'rejected' },
	},
	{
		label: 'preference-13',
		subject: { phase: 'sealed', ...PREFERENCE_GUARD_DEFAULT },
		observed: { next: 'stacked' },
	},
	{
		label: 'preference-14',
		subject: { phase: 'sealed', ...PREFERENCE_GUARD_DEFAULT, stack: 'some', orthogonal: 'absent' },
		observed: { next: 'rejected' },
	},
	{
		label: 'preference-15',
		subject: { phase: 'sealed', ...PREFERENCE_GUARD_DEFAULT, stack: 'some', orthogonal: 'zero' },
		observed: { next: 'merged' },
	},
	{
		label: 'preference-16',
		subject: { phase: 'sealed', ...PREFERENCE_GUARD_DEFAULT, stack: 'some', orthogonal: 'some' },
		observed: { next: 'rejected' },
	},
	{
		label: 'preference-17',
		subject: { phase: 'stacked', ...PREFERENCE_GUARD_DEFAULT },
		observed: { next: 'kept' },
	},
	{
		label: 'preference-18',
		subject: { phase: 'merged', ...PREFERENCE_GUARD_DEFAULT },
		observed: { next: 'kept' },
	},
	{
		label: 'preference-19',
		subject: { phase: 'stacked', ...PREFERENCE_GUARD_DEFAULT, control: 'unbeaten' },
		observed: { next: 'rejected' },
	},
	{
		label: 'preference-20',
		subject: { phase: 'merged', ...PREFERENCE_GUARD_DEFAULT, control: 'unbeaten' },
		observed: { next: 'rejected' },
	},
	{
		label: 'preference-21',
		subject: { phase: 'kept', ...PREFERENCE_GUARD_DEFAULT },
		observed: { next: 'kept' },
	},
	{
		label: 'preference-22',
		subject: { phase: 'rejected', ...PREFERENCE_GUARD_DEFAULT },
		observed: { next: 'rejected' },
	},
] as const

const PREFERENCE_TODAY_CASES = PREFERENCE_RULED_CASES.filter(
	(entry) =>
		entry.label !== 'preference-15' &&
		entry.label !== 'preference-16' &&
		entry.label !== 'preference-18' &&
		entry.label !== 'preference-20',
)

describe('src core cleaning and checked self-correction pipeline', () => {
	it('chains provenance admission, deduplication, overlap scanning, pinned-base Finetuner self-correction, and paired bootstrap end to end', async () => {
		const baseBytes = buildTinyBase()
		const handle = await createKernelBackwardHandle(baseBytes)
		try {
			const rawRows = [
				{ prompt: 'alpha beta gamma ', completion: 'delta', group: 'doc-1' },
				{ prompt: 'ALPHA BETA GAMMA ', completion: 'delta', group: 'doc-1' },
				{ prompt: 'epsilon zeta eta ', completion: 'theta', group: 'doc-2' },
			]
			const ledger = rawRows
				.map((_, index) => JSON.stringify({ index, provenance: FINETUNE_LOCAL_PROVENANCE }))
				.join('\n')
			const admitted = admitProvenanceRows(rawRows, ledger)
			expect(admitted.paired).toBe(3)
			const deduplicated = deduplicateFinetuneRows(admitted.rows)
			expect(deduplicated.exact).toBe(1)
			expect(deduplicated.rows).toHaveLength(2)

			const sealed = [
				'sealed one two three four five six seven eight nine ten eleven twelve thirteen',
			]
			const overlap = scanSealedOverlap(
				deduplicated.rows.map((row) => `${row.prompt ?? ''} ${row.completion}`),
				sealed,
			)
			expect(overlap.clean).toBe(true)

			const correction = await executeCheckedCorrection<{ readonly loss: number } | undefined>({
				base: handle.base,
				initial: undefined,
				anchors: deduplicated.rows,
				prompts: [{ prompt: 'iota kappa ', group: 'prompt-1' }],
				provenance: FINETUNE_LOCAL_PROVENANCE,
				rounds: 1,
				sample: () => [{ index: 0, completion: 'lambda' }],
				check: (candidate) => candidate.completion === 'lambda',
				fit: async (rows, base, _round, signal) => {
					const finetuner = new Finetuner({
						mode: 'adapter',
						backward: handle.backward,
						tokenizer: handle.tokenizer,
						architecture: handle.architecture,
						base,
						rows,
						adapter: { rank: 2, alpha: 4, targets: ['attn_q'], layers: [0] },
						optimizer: { rate: 0.02, schedule: 'constant' },
						loop: { steps: 3, batch: 1, seed: 7 },
					})
					const fitted = await finetuner.execute(signal)
					const adapterBase = requireValue(requireValue(fitted.adapter).base)
					return { model: { loss: fitted.loss }, base: adapterBase }
				},
				keep: {
					expected: ['ok', 'ok', 'ok', 'ok'],
					baseline: ['ok', 'ok', 'ok', 'ok'],
					predict: () => ['ok', 'ok', 'ok', 'ok'],
				},
				unseen: {
					baseline: 0.5,
					score: (model) => (model === undefined ? 0.5 : 0.8),
				},
			})
			expect(correction.promotions).toBe(1)
			expect(correction.base).toBe(handle.base)
			expect(correction.rows).toHaveLength(3)
			expect(correction.model?.loss).toBeGreaterThan(0)

			const bootstrap = computePairedBootstrap([0, 0, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0], {
				groups: ['g1', 'g2', 'g3', 'g4', 'g5', 'g6'],
				resamples: 200,
				permutations: 200,
				seed: 0,
			})
			expect(bootstrap.delta).toBeCloseTo(4 / 6, 10)
			expect(bootstrap.interval.lower).toBeGreaterThan(0)
		} finally {
			await handle.destroy()
		}
	}, 60_000)

	it('parses and verifies tests/fixtures/matrices/preference.md cleanly', () => {
		const raw = readFileSync(
			new URL('../../fixtures/matrices/preference.md', import.meta.url),
			'utf8',
		)
		const parsed = parseMatrix('preference', raw)
		const engine = createProvenanceReasonEngine()
		const ruledSubjects = PREFERENCE_RULED_CASES.map((entry) => entry.subject)
		const todaySubjects = PREFERENCE_TODAY_CASES.map((entry) => entry.subject)

		expect(parsed.findings).toStrictEqual([])
		expect(parsed.rows.length).toBe(22)
		expect(scanMatrix(parsed)).toStrictEqual([])
		expect(scanMatrixConflicts(parsed.rows, 'ruled')).toStrictEqual([])
		expect(scanMatrixConflicts(parsed.rows, 'today')).toStrictEqual([])
		expect(collectMatrixOwed([parsed])).toStrictEqual([
			{ unit: '11', ids: ['preference-15', 'preference-16', 'preference-18', 'preference-20'] },
		])
		expect(scanMatrixUnlisted(parsed, 'phase', PREFERENCE_STATES)).toStrictEqual([])
		expect(scanMatrixUnlisted(parsed, 'rules', ['pass', 'fail'])).toStrictEqual([])
		expect(scanMatrixUnlisted(parsed, 'provenance', ['local', 'hosted'])).toStrictEqual([])
		expect(scanMatrixUnlisted(parsed, 'overlap', ['clean', 'flagged'])).toStrictEqual([])
		expect(scanMatrixUnlisted(parsed, 'repeat', ['steady', 'unsteady'])).toStrictEqual([])
		expect(scanMatrixUnlisted(parsed, 'head', ['met', 'unmet'])).toStrictEqual([])
		expect(scanMatrixUnlisted(parsed, 'wager', ['safe', 'unsafe'])).toStrictEqual([])
		expect(scanMatrixUnlisted(parsed, 'alone', ['zero', 'some'])).toStrictEqual([])
		expect(scanMatrixUnlisted(parsed, 'stack', ['zero', 'some'])).toStrictEqual([])
		expect(scanMatrixUnlisted(parsed, 'orthogonal', ['absent', 'zero', 'some'])).toStrictEqual([])
		expect(scanMatrixUnlisted(parsed, 'control', ['beaten', 'unbeaten'])).toStrictEqual([])

		expect(
			traceMatrix(
				parsed,
				{ phase: 'sealed', ...PREFERENCE_GUARD_DEFAULT, stack: 'some', orthogonal: 'absent' },
				'today',
			).outcomes,
		).toStrictEqual({ next: 'rejected' })
		expect(
			traceMatrix(
				parsed,
				{ phase: 'sealed', ...PREFERENCE_GUARD_DEFAULT, stack: 'some', orthogonal: 'zero' },
				'ruled',
			).outcomes,
		).toStrictEqual({ next: 'merged' })

		expect(scanMatrixCases(parsed, PREFERENCE_RULED_CASES, 'ruled')).toStrictEqual([])
		expect(scanMatrixCases(parsed, PREFERENCE_TODAY_CASES, 'today')).toStrictEqual([])
		expect(scanMatrixSilent(parsed, ruledSubjects, 'next', 'ruled')).toStrictEqual([])
		expect(scanMatrixSilent(parsed, todaySubjects, 'next', 'today')).toStrictEqual([])
		expect(scanMatrixIdle(parsed, ruledSubjects, 'ruled')).toStrictEqual([])
		expect(scanMatrixIdle(parsed, todaySubjects, 'today')).toStrictEqual([])
		expect(
			scanMatrixTransitions(parsed, {
				from: 'phase',
				to: 'next',
				states: PREFERENCE_STATES,
				events: ['advance'],
				initial: ['paired'],
				terminal: ['kept', 'rejected'],
				guards: PREFERENCE_MATRIX_GUARDS,
				time: 'ruled',
			}),
		).toStrictEqual([])
		expect(
			scanMatrixTransitions(parsed, {
				from: 'phase',
				to: 'next',
				states: PREFERENCE_STATES.filter((state) => state !== 'merged'),
				events: ['advance'],
				initial: ['paired'],
				terminal: ['kept', 'rejected'],
				guards: PREFERENCE_TODAY_GUARDS,
				time: 'today',
			}),
		).toStrictEqual([])
		expect(scanMatrixSpoken(parsed, PREFERENCE_SPOKEN_RULES)).toStrictEqual([])
		expect(engine.validate(buildMatrixDefinition(parsed, 'today')).valid).toBe(true)
		expect(engine.validate(buildMatrixDefinition(parsed, 'ruled')).valid).toBe(true)
		expect(scanMatrixReason(parsed, todaySubjects, engine, 'today')).toStrictEqual([])
		expect(scanMatrixReason(parsed, ruledSubjects, engine, 'ruled')).toStrictEqual([])

		const diverged = scanMatrixCases(
			parsed,
			[cloneProvenanceCaseWithObserved(requireValue(PREFERENCE_TODAY_CASES[0]), 'next', 'kept')],
			'today',
		)
		expect(diverged.some((finding) => finding.rule === 'outcome')).toBe(true)

		const withoutRow = dropMatrixRow(parsed, 'preference-14')
		expect(scanMatrixSilent(withoutRow, todaySubjects, 'next', 'today').length).toBeGreaterThan(0)
		const conflicted = appendMatrixConflict(
			parsed,
			'preference-11',
			'next',
			'kept',
			'preference-999',
		)
		expect(scanMatrix(conflicted).some((finding) => finding.rule === 'conflict')).toBe(true)

		const ungrounded = replaceMatrixWhy(
			parsed,
			'preference-8',
			'Fits and exports after the keep-set wager passes.',
		)
		expect(
			scanMatrixSpoken(ungrounded, PREFERENCE_SPOKEN_RULES).some(
				(finding) => finding.id === 'preference-8' && finding.rule === 'condition',
			),
		).toBe(true)

		const terminalExit = parseMatrix(
			'preference',
			raw.replace(
				/(\|\s*preference-21\s*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\|\s*)kept(\s*\|)/u,
				'$1rejected$2',
			),
		)
		expect(
			scanMatrixTransitions(terminalExit, {
				from: 'phase',
				to: 'next',
				states: PREFERENCE_STATES,
				events: ['advance'],
				initial: ['paired'],
				terminal: ['kept', 'rejected'],
				guards: PREFERENCE_MATRIX_GUARDS,
				time: 'ruled',
			}).some((finding) => finding.detail.includes('terminal state transitions to rejected')),
		).toBe(true)
	})
})
