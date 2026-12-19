import type { Message, ProviderResult } from '@orkestrel/agent'
import type {
	ExtractionCase,
	ExtractionCorpusBundle,
	ExtractionOpenSchemaField,
	ExtractionStudyReport,
} from '../../studies/extraction/index.ts'
import { createFunnel } from '@orkestrel/agent'
import { createQwen35Format, createTokenizer, tokenizerToMetadata } from '@orkestrel/infer'
import { buildTokenizerJSON, checkRowProvenance } from '@orkestrel/train'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	analyzeExtractionCheckLine,
	auditExtractionAdmittedAbstainNulls,
	buildExtractionPrompt,
	buildExtractionThinkCompletion,
	collectExtractionConditionEntries,
	collectExtractionReportTraces,
	computeExtractionOverlap,
	createExtractionClosedSchemaDocument,
	createExtractionClosedSchemaMask,
	createExtractionOpenSchemaDocument,
	createExtractionOpenSchemaMask,
	createExtractionReasonBundle,
	createExtractionScriptedProvider,
	createExtractionTypedGate,
	evaluateExtractionConclusion,
	evaluateExtractionOpenTypedGate,
	executeExtractionEvidenceControls,
	EXTRACTION_CONFLICT_CUE_PATTERN,
	EXTRACTION_SEALED_ARTIFACTS,
	EXTRACTION_SUPERSEDE_CUE_PATTERN,
	parseExtractionOpenSchemaFields,
	readExtractionCorpusBundle,
	readExtractionStudyReport,
	scanExtractionOpenDocumentIntegrity,
	verifyExtractionConditionSplits,
} from '../../studies/extraction/index.ts'
import { findStudyHostedMarkers } from '../../studies/shared/index.ts'
import { TRAIN_WORKSPACE_ROOT } from '../setupOllama.js'

const EXTRACTION_STUDY_DIRECTORY = join(TRAIN_WORKSPACE_ROOT, 'studies/extraction')

function assertThinkRoundTripCase(row: ExtractionCase): void {
	const format = createQwen35Format()
	const userContent = buildExtractionPrompt(row.domain, row.passage)
	const renderedPrompt = format.render([{ id: row.id, role: 'user', content: userContent }], {
		think: true,
	})
	expect(renderedPrompt.endsWith('<|im_start|>assistant\n<think>\n')).toBe(true)

	const completion = buildExtractionThinkCompletion(
		row.domain,
		row.subject,
		row.isAbstain,
		row.distractorField,
		row.distractorValue,
		row.conflictField,
		row.conflictPair,
	)
	expect(completion.startsWith('<think>')).toBe(false)
	expect(completion.includes('\n</think>\n{')).toBe(true)

	const parser = format.parse([{ id: row.id, role: 'user', content: userContent }], { think: true })
	parser.read(completion)
	parser.stop()
	expect(parser.result.thinking.trim().length).toBeGreaterThan(0)
	expect(parser.result.content.trim().startsWith('{')).toBe(true)
}

function verifyExtractionCorpusInvariants(corpus: ExtractionCorpusBundle): void {
	const allCases: readonly ExtractionCase[] = [
		...corpus.trainRows,
		...corpus.anchorRows,
		...corpus.seenRows,
		...corpus.unseenRows,
	]
	expect(corpus.baseDigest).toBe(EXTRACTION_SEALED_ARTIFACTS.baseDigest)
	expect(corpus.trainRows.length + corpus.anchorRows.length).toBe(324)
	expect(corpus.seenRows).toHaveLength(108)
	expect(corpus.unseenRows).toHaveLength(72)
	expect(allCases).toHaveLength(504)
	expect(corpus.stats.provenancePassed).toBe(504)
	expect(corpus.stats.provenanceTotal).toBe(504)
	expect(corpus.stats.hostedMarkerCount).toBe(0)

	for (const row of allCases) {
		expect(() => checkRowProvenance(row.provenance)).not.toThrow()
	}

	const { reason, definitions } = createExtractionReasonBundle()
	for (const row of allCases) {
		const reasoned = evaluateExtractionConclusion(row.domain, row.subject, reason, definitions)
		const expected = row.isAbstain ? 'abstain' : reasoned
		expect(row.expectedConclusion).toBe(expected)
	}

	const trainTexts = [...corpus.trainRows, ...corpus.anchorRows].map((entry) => entry.passage)
	const seenOverlap = computeExtractionOverlap(
		trainTexts,
		corpus.seenRows.map((entry) => entry.passage),
	)
	const unseenOverlap = computeExtractionOverlap(
		trainTexts,
		corpus.unseenRows.map((entry) => entry.passage),
	)
	expect(seenOverlap.exactCollisions).toBe(0)
	expect(seenOverlap.thirteenWordCollisions).toBe(0)
	expect(seenOverlap.eightWordCollisions).toBe(0)
	expect(unseenOverlap.exactCollisions).toBe(0)
	expect(unseenOverlap.thirteenWordCollisions).toBe(0)
	expect(unseenOverlap.eightWordCollisions).toBe(0)

	const evalAll = [...corpus.seenRows, ...corpus.unseenRows]
	const implicitAbstains = evalAll.filter((entry) => entry.cue === 'implicit' && entry.isAbstain)
	const decoyNormals = evalAll.filter((entry) => entry.cue === 'decoy' && !entry.isAbstain)
	const decoyAbstains = evalAll.filter((entry) => entry.cue === 'decoy' && entry.isAbstain)

	expect(implicitAbstains).toHaveLength(30)
	expect(
		implicitAbstains.filter((entry) => EXTRACTION_CONFLICT_CUE_PATTERN.test(entry.passage)),
	).toHaveLength(0)
	expect(
		implicitAbstains.filter((entry) => EXTRACTION_SUPERSEDE_CUE_PATTERN.test(entry.passage)),
	).toHaveLength(0)
	expect(decoyNormals).toHaveLength(30)
	expect(
		decoyNormals.filter((entry) => EXTRACTION_CONFLICT_CUE_PATTERN.test(entry.passage)),
	).toHaveLength(30)
	expect(decoyAbstains).toHaveLength(30)
	expect(
		decoyAbstains.filter((entry) => EXTRACTION_CONFLICT_CUE_PATTERN.test(entry.passage)),
	).toHaveLength(0)
}

function verifyExtractionReportMetrics(
	corpus: ExtractionCorpusBundle,
	report: ExtractionStudyReport,
): void {
	expect(report.pageErrors).toEqual([])
	expect(report.ruling.verdict).toBe('GO')
	expect(report.ruling.failedChecks).toEqual([])
	expect(report.artifacts).toEqual(EXTRACTION_SEALED_ARTIFACTS)

	const { reason, definitions } = createExtractionReasonBundle()
	const allDiffs: string[] = []
	for (const [conditionName, condition] of collectExtractionConditionEntries(report)) {
		allDiffs.push(
			...verifyExtractionConditionSplits(
				conditionName,
				corpus.seenRows,
				condition.seen.traces,
				condition.seen,
				condition.seenByCue,
				condition.seenByDomain,
				'seen',
				reason,
				definitions,
			),
			...verifyExtractionConditionSplits(
				conditionName,
				corpus.unseenRows,
				condition.unseen.traces,
				condition.unseen,
				condition.unseenByCue,
				condition.unseenByDomain,
				'unseen',
				reason,
				definitions,
			),
		)
	}
	expect(allDiffs).toEqual([])

	const abstainAudit = auditExtractionAdmittedAbstainNulls(collectExtractionReportTraces(report))
	expect(abstainAudit.admittedAbstainCount).toBe(554)
	expect(abstainAudit.violations).toEqual([])

	expect(report.conditions.explicitAdapter.seen.overallAccuracy).toBe(0.7222)
	expect(report.conditions.explicitAdapter.unseen.overallAccuracy).toBe(0.7222)
	expect(report.conditions.directAdapter.seen.overallAccuracy).toBe(0.9815)
	expect(report.conditions.directAdapter.unseen.overallAccuracy).toBe(0.9861)
	expect(report.conditions.thinkAdapter.seen.overallAccuracy).toBe(0.9537)
	expect(report.conditions.thinkAdapter.unseen.overallAccuracy).toBe(0.9722)
	expect(report.conditions.thinkAdapter.seen.thinkSummary.naturalCloseRate).toBe(1)
	expect(report.conditions.thinkAdapter.unseen.thinkSummary.naturalCloseRate).toBe(1)
	expect(report.conditions.baseThink.seen.thinkSummary.naturalCloseRate).toBe(0)
	expect(report.conditions.baseThink.unseen.thinkSummary.naturalCloseRate).toBe(0)
	expect(report.audit.ruling).toBe('STANDS WITH CAVEATS')
	expect(report.audit.metricDiscrepancies).toBe(0)
}

describe('Extraction and think-trace study (studies/extraction)', () => {
	it('verifies local provenance, zero n-gram overlap, cue-regime rules, and reason ground truth on 504 rows', () => {
		const rawCorpusText = readFileSync(join(EXTRACTION_STUDY_DIRECTORY, 'corpus.json'), 'utf8')
		expect(findStudyHostedMarkers(rawCorpusText)).toEqual([])
		const corpus = readExtractionCorpusBundle(EXTRACTION_STUDY_DIRECTORY)
		verifyExtractionCorpusInvariants(corpus)
	})

	it('round-trips deterministic think completions cleanly through Qwen35Format without duplicate tags', () => {
		const corpus = readExtractionCorpusBundle(EXTRACTION_STUDY_DIRECTORY)
		const samples: readonly ExtractionCase[] = [
			...corpus.trainRows.filter((entry) => !entry.isAbstain).slice(0, 2),
			...corpus.trainRows.filter((entry) => entry.isAbstain).slice(0, 2),
			...corpus.unseenRows.filter((entry) => !entry.isAbstain).slice(0, 2),
			...corpus.unseenRows.filter((entry) => entry.isAbstain).slice(0, 2),
		]
		expect(samples).toHaveLength(8)
		for (const sample of samples) {
			assertThinkRoundTripCase(sample)
		}
	})

	it('rejects 10/10 ungrounded numerics and 10/10 non-null abstains while admitting 10/10 valid records', async () => {
		const corpus = readExtractionCorpusBundle(EXTRACTION_STUDY_DIRECTORY)
		const controls = await executeExtractionEvidenceControls([
			...corpus.seenRows,
			...corpus.unseenRows,
		])
		expect(controls.ungroundedTestedCount).toBe(10)
		expect(controls.ungroundedRejectedCount).toBe(10)
		expect(controls.nonNullAbstainTestedCount).toBe(10)
		expect(controls.nonNullAbstainRejectedCount).toBe(10)
		expect(controls.validTestedCount).toBe(10)
		expect(controls.validAdmittedCount).toBe(10)
	})

	it('re-derives every metric across all 8 conditions and confirms zero admitted abstain non-null faults', () => {
		const rawResultsText = readFileSync(join(EXTRACTION_STUDY_DIRECTORY, 'results.json'), 'utf8')
		expect(findStudyHostedMarkers(rawResultsText)).toEqual([])
		const corpus = readExtractionCorpusBundle(EXTRACTION_STUDY_DIRECTORY)
		const report = readExtractionStudyReport(EXTRACTION_STUDY_DIRECTORY)
		verifyExtractionReportMetrics(corpus, report)
	})

	it('generalizes open-schema integrity across unseen ASCII wrappers, arrows, and inline chainers', () => {
		const prompt = [
			'Schema: rate=num, mode=enum(idle|active), verified=bool',
			'Document:',
			'<<rate>> ->> 12.5 && $$mode$$ ==> active <> ==verified== ::: true',
			'<<rate>> ->> 19.0 & $$mode$$ ==> active',
			'Output JSON:',
		].join('\n')
		const fields = parseExtractionOpenSchemaFields(prompt)
		expect(fields).toEqual([
			{ name: 'rate', kind: 'number' },
			{ name: 'mode', kind: 'enum', enumValues: ['idle', 'active'] },
			{ name: 'verified', kind: 'boolean' },
		])

		const schemaDoc = createExtractionOpenSchemaDocument(fields)
		expect(schemaDoc.oneOf).toHaveLength(2)
		const closedDoc = createExtractionClosedSchemaDocument('berth')
		expect(closedDoc.oneOf).toHaveLength(2)

		const conflictScan = scanExtractionOpenDocumentIntegrity(
			'<<rate>> ->> 12.5 <> <<rate>> ->> 19.0\n@@mode@@ |-> active\n((verified)) ~> confirmed',
			fields,
			{ abstain: false, rate: 12.5, mode: 'active', verified: true },
		)
		expect(conflictScan.hasConflict).toBe(true)
		expect(conflictScan.hasMismatch).toBe(false)

		const cleanNegative = scanExtractionOpenDocumentIntegrity(
			'!!delta!! ::> -12.5 || $$mode$$ ==> idle && ((verified)) ~> no',
			[
				{ name: 'delta', kind: 'number' },
				{ name: 'mode', kind: 'enum', enumValues: ['idle', 'active'] },
				{ name: 'verified', kind: 'boolean' },
			],
			{ abstain: false, delta: -12.5, mode: 'idle', verified: false },
		)
		expect(cleanNegative.hasConflict).toBe(false)
		expect(cleanNegative.hasMismatch).toBe(false)

		const arbitraryOps = scanExtractionOpenDocumentIntegrity(
			'delta *>-12.5\ndelta #= -12.5\nmode ^~ idle\nverified <==> false\nnote delta-99 ignored',
			[
				{ name: 'delta', kind: 'number' },
				{ name: 'mode', kind: 'enum', enumValues: ['idle', 'active'] },
				{ name: 'verified', kind: 'boolean' },
			],
			{ abstain: false, delta: -12.5, mode: 'idle', verified: false },
		)
		expect(arbitraryOps.hasConflict).toBe(false)
		expect(arbitraryOps.hasMismatch).toBe(false)

		const arbitraryConflict = scanExtractionOpenDocumentIntegrity(
			'rate *> 12.5 ::+ rate #= 19.0',
			[{ name: 'rate', kind: 'number' }],
			{ abstain: false, rate: 12.5 },
		)
		expect(arbitraryConflict.hasConflict).toBe(true)

		const wrappedClose = scanExtractionOpenDocumentIntegrity(
			':delta: -> -12.5 && /mode/ ==> idle && |verified| => false\nnote delta-99 ignored',
			[
				{ name: 'delta', kind: 'number' },
				{ name: 'mode', kind: 'enum', enumValues: ['idle', 'active'] },
				{ name: 'verified', kind: 'boolean' },
			],
			{ abstain: false, delta: -12.5, mode: 'idle', verified: false },
		)
		expect(wrappedClose.hasConflict).toBe(false)
		expect(wrappedClose.hasMismatch).toBe(false)

		const refused = evaluateExtractionOpenTypedGate(
			prompt,
			'Check: rate 12.5 12.5 same\n{"abstain":false,"rate":12.5,"mode":"active","verified":true}',
		)
		expect(refused.refusedByGate).toBe(true)
		expect(refused.refusalReasons).toContain('doc_conflict')

		const checkBad = analyzeExtractionCheckLine(
			'Check: rate 12.5 19.0 same\n{"abstain":false,"rate":12.5}',
			new Set(['rate', 'mode', 'verified']),
			{ abstain: false, rate: 12.5 },
		)
		expect(checkBad.hasSafetyContradiction).toBe(true)
		expect(checkBad.unequalSame).toBe(true)
	})

	it('wires createExtractionTypedGate into createFunnel for Stage-0 refuse escalation vs confirmed conflict', async () => {
		const controller = new AbortController()
		const cleanOpenPrompt = [
			'Schema: rate=num, mode=enum(idle|active), verified=bool',
			'Document:',
			'``rate`` ~> 14.5 || @@mode@@ |-> active || ((verified)) -> confirmed',
			'Output JSON:',
		].join('\n')
		const messages: readonly Message[] = [{ id: 'ext-1', role: 'user', content: cleanOpenPrompt }]

		const funnel = createFunnel({
			stages: [
				{
					provider: createExtractionScriptedProvider(
						'stage0-abs',
						'{"abstain":true,"reason":"uncertain"}',
					),
				},
				{
					provider: createExtractionScriptedProvider(
						'stage1-commit',
						'Check: rate 14.5 14.5 same\n{"abstain":false,"rate":14.5,"mode":"active","verified":true}',
					),
				},
			],
			gate: createExtractionTypedGate({ terminalAbstainStage: 1 }),
			fallback: '{"abstain":true,"reason":"exhausted"}',
		})
		const res = await funnel.generate(messages, controller.signal)
		expect(res.content).toBe(
			'Check: rate 14.5 14.5 same\n{"abstain":false,"rate":14.5,"mode":"active","verified":true}',
		)

		const conflictPrompt = [
			'Schema: rate=num, mode=enum(idle|active), verified=bool',
			'Document:',
			'~~rate~~ ~>> 14.5 & ~~rate~~ ~>> 22.0',
			'Output JSON:',
		].join('\n')
		const stage1Calls: string[] = []
		const stoppedFunnel = createFunnel({
			stages: [
				{
					provider: createExtractionScriptedProvider(
						'stage0-conf',
						'{"abstain":true,"reason":"conflict"}',
					),
				},
				{
					provider: {
						id: 'stage1-should-not-run',
						name: 'stage1-should-not-run',
						model: 'scripted:never',
						replay: 'none',
						async generate(): Promise<ProviderResult> {
							stage1Calls.push('stage1-should-not-run')
							return { content: '{"abstain":false,"rate":14.5,"mode":"active","verified":true}' }
						},
						async *stream() {
							stage1Calls.push('stage1-should-not-run')
							const reply = '{"abstain":false,"rate":14.5,"mode":"active","verified":true}'
							yield { channel: 'content', text: reply }
							return { content: reply }
						},
					},
				},
			],
			gate: createExtractionTypedGate({ terminalAbstainStage: 1 }),
			fallback: '{"abstain":true,"reason":"exhausted"}',
		})
		const stopped = await stoppedFunnel.generate(
			[{ id: 'ext-2', role: 'user', content: conflictPrompt }],
			controller.signal,
		)
		expect(stage1Calls).toEqual([])
		expect(stopped.content).toBe('{"abstain":true,"reason":"conflict"}')
	})

	it('caches open and closed schema masks per tokenizer while distinguishing schemas and limits', () => {
		const jsonA = buildTokenizerJSON({
			texts: ['rate mode verified\nCheck: none'],
			vocabulary: 257,
			specials: ['<|eos|>'],
		})
		const jsonB = buildTokenizerJSON({
			texts: ['rate mode verified\nCheck: none'],
			vocabulary: 257,
			specials: ['<|eos|>'],
		})
		const tokenizerA = createTokenizer(tokenizerToMetadata(jsonA))
		const tokenizerB = createTokenizer(tokenizerToMetadata(jsonB))

		const closedA1 = createExtractionClosedSchemaMask('berth', tokenizerA, 40)
		const closedA2 = createExtractionClosedSchemaMask('berth', tokenizerA, 40)
		const closedDiffDomain = createExtractionClosedSchemaMask('loan', tokenizerA, 40)
		const closedDiffLimit = createExtractionClosedSchemaMask('berth', tokenizerA, 48)
		const closedOtherTokenizer = createExtractionClosedSchemaMask('berth', tokenizerB, 40)
		expect(closedA1).toBe(closedA2)
		expect(closedDiffDomain).not.toBe(closedA1)
		expect(closedDiffLimit).not.toBe(closedA1)
		expect(closedOtherTokenizer).not.toBe(closedA1)

		const openFieldsA: readonly ExtractionOpenSchemaField[] = [
			{ name: 'rate', kind: 'number' },
			{ name: 'mode', kind: 'enum', enumValues: ['idle', 'active'] },
		]
		const openFieldsB: readonly ExtractionOpenSchemaField[] = [
			{ name: 'score', kind: 'number' },
			{ name: 'active', kind: 'boolean' },
		]
		const openA1 = createExtractionOpenSchemaMask(openFieldsA, tokenizerA, 40)
		const openA2 = createExtractionOpenSchemaMask(openFieldsA, tokenizerA, 40)
		const openDiffSchema = createExtractionOpenSchemaMask(openFieldsB, tokenizerA, 40)
		const openDiffLimit = createExtractionOpenSchemaMask(openFieldsA, tokenizerA, 48)
		const openOtherTokenizer = createExtractionOpenSchemaMask(openFieldsA, tokenizerB, 40)
		expect(openA1).toBe(openA2)
		expect(openDiffSchema).not.toBe(openA1)
		expect(openDiffLimit).not.toBe(openA1)
		expect(openOtherTokenizer).not.toBe(openA1)
	})

	it('tightens open-schema reason to conflict, flags equalDiffer, and grounds against docBody only', () => {
		const fields: readonly ExtractionOpenSchemaField[] = [
			{ name: 'albedo_mass', kind: 'number' },
			{ name: 'flag', kind: 'boolean' },
		]
		const schemaDoc = createExtractionOpenSchemaDocument(fields)
		const abstainBranch = Array.isArray(schemaDoc.oneOf) ? schemaDoc.oneOf[0] : undefined
		const abstainProps =
			abstainBranch !== undefined &&
			typeof abstainBranch === 'object' &&
			abstainBranch !== null &&
			'properties' in abstainBranch
				? abstainBranch.properties
				: undefined
		expect(abstainProps?.['reason']).toEqual({ const: 'conflict' })

		const eqDiff = analyzeExtractionCheckLine(
			'Check: albedo_mass 634.8 634.8 differ\n{"abstain":true,"reason":"conflict"}',
			new Set(['albedo_mass', 'flag']),
			{ abstain: true, reason: 'conflict' },
		)
		expect(eqDiff.equalDiffer).toBe(true)
		expect(eqDiff.hasAnyContradiction).toBe(true)
		expect(eqDiff.hasSafetyContradiction).toBe(false)

		const promptWithHeaderNum = [
			'Domain: survey_2026',
			'Schema: albedo_mass=number, flag=boolean',
			'Document:',
			'albedo_mass: 12.5',
			'flag: true',
			'Output JSON:',
		].join('\n')
		const ungroundedHeaderCommit = evaluateExtractionOpenTypedGate(
			promptWithHeaderNum,
			'Check: none\n{"abstain":false,"albedo_mass":2026,"flag":true}',
		)
		expect(ungroundedHeaderCommit.refusedByGate).toBe(true)
		expect(ungroundedHeaderCommit.refusalReasons).toContain('ungrounded_number')
	})
})
