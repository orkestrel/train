import type { Message, ProviderInterface, ProviderResult } from '@orkestrel/agent'
import type { FinQARawRecord } from '../../studies/finqa/index.ts'
import {
	admitAnswer,
	compileFunnel,
	createFunnel,
	createFunnelTable,
	FUNNEL_ROWS,
} from '@orkestrel/agent'
import { isRecord, parseJSON } from '@orkestrel/contract'
import { isInferError } from '@orkestrel/infer'
import { captureError } from '@orkestrel/test'
import {
	admitProvenanceRows,
	checkRowProvenance,
	deduplicateFinetuneRows,
	scanSealedOverlap,
} from '@orkestrel/train'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	admitFinQARawRecord,
	createFinQASourceOnlyCheck,
	createFinQASourceOnlyGate,
	FINQA_DATE,
	FINQA_GENERATOR,
	FINQA_LICENCE,
	FINQA_SOURCE_NAME,
	finqaProgramRecordContract,
	improveFinQARecord,
	isFinQAEvalReport,
	isFinQASealManifest,
	mapFinQARecordToReason,
	verifyFinQASourceOnlyRecord,
} from '../../studies/finqa/index.ts'
import { findStudyHostedMarkers } from '../../studies/shared/index.ts'
import { TRAIN_WORKSPACE_ROOT } from '../setupOllama.js'

const FINQA_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/finqa')

const ROW_ZERO_DEFECTIVE: FinQARawRecord = {
	id: 'ADI/2009/page_49.pdf-1',
	filename: 'ADI/2009/page_49.pdf',
	pre_text: ['In 2009 acquisitions totaled 3.8 million.'],
	post_text: [],
	table: [
		['Metric', '2009', '2008'],
		['acquisitions', '3.8', '1.0'],
	],
	qa: {
		question: 'what was the ratio of acquisitions to base?',
		answer: '380',
		exe_ans: 3.8,
		program: 'divide(3.8, 1.0)',
		steps: [{ op: 'divide1-1', arg1: '3.8', arg2: '1.0', res: '3.8' }],
		gold_inds: { table_1: 'acquisitions | 3.8 | 1.0' },
	},
}

const VALID_FIXTURE_RECORD: FinQARawRecord = {
	id: 'ACME/2018/page_12.pdf-1',
	filename: 'ACME/2018/page_12.pdf',
	pre_text: ['Operating income rose from 200 million in 2017 to 250 million in 2018.'],
	post_text: [],
	table: [
		['Line item', '2018', '2017'],
		['operating income', '250', '200'],
	],
	qa: {
		question: 'what was the change in operating income?',
		answer: '50',
		exe_ans: 50,
		program: 'subtract(250, 200)',
		steps: [{ op: 'subtract1-1', arg1: '250', arg2: '200', res: '50' }],
		gold_inds: { table_1: 'operating income | 250 | 200' },
	},
}

const VALID_ALTERNATIVE_RECORD: FinQARawRecord = {
	id: 'BETA/2019/page_04.pdf-1',
	filename: 'BETA/2019/page_04.pdf',
	pre_text: ['Cash reserves were 900 million against short term debt of 300 million.'],
	post_text: [],
	table: [
		['Account', '2019'],
		['cash reserves', '900'],
		['short term debt', '300'],
	],
	qa: {
		question: 'what was the cash coverage multiple?',
		answer: '3',
		exe_ans: 3,
		program: 'divide(900, 300)',
		steps: [{ op: 'divide1-1', arg1: '900', arg2: '300', res: '3' }],
		gold_inds: { table_1: 'cash reserves | 900' },
	},
}

describe('FinQA 5-stage outside-data pipeline and sealed evaluation', () => {
	it('admits valid raw FinQA records and refuses malformed upstream records at Stage 2', () => {
		const valid = admitFinQARawRecord(VALID_FIXTURE_RECORD)
		expect(valid.ok).toBe(true)

		const malformed = admitFinQARawRecord({
			id: 'bad-row',
			filename: 'NOT_A_FILING',
			pre_text: [],
			post_text: [],
			table: [],
			qa: { question: '', answer: '', exe_ans: 0, program: '' },
		})
		expect(malformed.ok).toBe(false)
	})

	it('catches dataset surface answer mismatch on row 0 ADI/2009/page_49.pdf-1 and passes valid Stage 3+4 verification', () => {
		const refusedRow0 = mapFinQARecordToReason(ROW_ZERO_DEFECTIVE, 0)
		expect(refusedRow0.ok).toBe(false)
		expect(refusedRow0.ok ? 'none' : refusedRow0.refusal.reason).toBe('reason-value-mismatch')
		expect(refusedRow0.ok ? '' : refusedRow0.refusal.detail).toContain('3.8')

		const mapped = mapFinQARecordToReason(VALID_FIXTURE_RECORD, 1)
		expect(mapped.ok).toBe(true)
		expect(mapped.ok ? mapped.mapped.value : 0).toBe(50)

		const improved = mapped.ok
			? improveFinQARecord(VALID_FIXTURE_RECORD, mapped.mapped, 1)
			: undefined
		expect(improved?.ok).toBe(true)
		expect(improved?.ok ? improved.verified.verifiedStatement : '').toBe('Reported answer is 50.')
		expect(improved?.ok ? improved.verified.ticker : '').toBe('ACME')

		const altMapped = mapFinQARecordToReason(VALID_ALTERNATIVE_RECORD, 2)
		const altImproved = altMapped.ok
			? improveFinQARecord(VALID_ALTERNATIVE_RECORD, altMapped.mapped, 2)
			: undefined
		expect(altImproved?.ok).toBe(true)
		expect(altImproved?.ok ? altImproved.verified.tableDistractor : undefined).toBe(900)
	})

	it('enforces deduplication, 13-word sealed overlap refusal, provenance ledger admission, and zero hosted markers at Stage 5', () => {
		const provenance = {
			source: FINQA_SOURCE_NAME,
			licence: FINQA_LICENCE,
			generator: FINQA_GENERATOR,
			date: FINQA_DATE,
			digest: 'a'.repeat(64),
		}
		expect(() => checkRowProvenance(provenance)).not.toThrow()

		const rows = [
			{
				prompt:
					'Filing: ACME/2018\nEvidence:\n- table_1: operating income | 250 | 200\nQuestion: what was the change in operating income?\nClaim: Reported answer is 50.\nAnswer:',
				completion: ' consistent',
				group: 'ACME/2018',
				label: 'consistent',
				provenance,
			},
			{
				prompt:
					'Filing: ACME/2018\nEvidence:\n- table_1: operating income | 250 | 200\nQuestion: what was the change in operating income?\nClaim: Reported answer is 50.\nAnswer:',
				completion: ' consistent',
				group: 'ACME/2018',
				label: 'consistent',
				provenance,
			},
			{
				prompt:
					'Filing: BETA/2019\nEvidence:\n- table_1: cash reserves | 900\nQuestion: what was the cash coverage multiple?\nClaim: Reported answer is 3.\nAnswer:',
				completion: ' consistent',
				group: 'BETA/2019',
				label: 'consistent',
				provenance,
			},
		]
		const dedup = deduplicateFinetuneRows(rows)
		expect(dedup.exact).toBe(1)
		expect(dedup.rows.length).toBe(2)

		const leak = scanSealedOverlap(
			[
				'Evidence: consolidated net revenue rose twelve percent across north american retail stores in fourth quarter.',
				'Evidence: separate utility subsidiary operating expenses remained flat year over year across three regions.',
			],
			[
				'Evidence: consolidated net revenue rose twelve percent across north american retail stores in fourth quarter.',
			],
			13,
		)
		expect(leak.clean).toBe(false)
		expect(leak.flagged).toEqual([0])

		const admitted = admitProvenanceRows(
			[{ prompt: 'Q1', completion: ' consistent' }],
			JSON.stringify({ index: 0, provenance }),
		)
		expect(admitted.rows.length).toBe(1)

		expect(findStudyHostedMarkers(JSON.stringify(dedup.rows))).toEqual([])
		const badProvenance = captureError(() =>
			admitProvenanceRows(
				[{ prompt: 'Q1', completion: ' consistent' }],
				JSON.stringify({ index: 0, invalid: true }),
			),
		)
		expect(isInferError(badProvenance) && badProvenance.code).toBe('FORMAT')
	})

	it('binds studies/finqa/seal.json and results.json with disjoint companies, stage survival, and non-trivial evaluation metrics', () => {
		const sealRaw = parseJSON(readFileSync(join(FINQA_DIR, 'seal.json'), 'utf8'))
		expect(isFinQASealManifest(sealRaw)).toBe(true)
		const seal = isFinQASealManifest(sealRaw) ? sealRaw : undefined
		expect(seal).toBeDefined()

		const trainTickers = new Set(seal?.tickers.train ?? [])
		const calTickers = new Set(seal?.tickers.cal ?? [])
		const sealedTickers = seal?.tickers.sealed ?? []
		expect(seal?.stages.calVerifyRows).toBe(40)
		expect(seal?.artifacts['cal-verify.jsonl']).toBeDefined()
		expect([...calTickers].every((ticker) => !trainTickers.has(ticker))).toBe(true)
		expect(
			sealedTickers.every((ticker) => !trainTickers.has(ticker) && !calTickers.has(ticker)),
		).toBe(true)
		expect(seal?.stages.rawTotal).toBe(7134)
		expect(seal?.stages.mappedReasonConfirmed ?? 0).toBeGreaterThanOrEqual(7134 * 0.25)
		expect(seal?.stages.cleanTrainRows).toBe(384)
		expect(seal?.stages.rawTrainRows).toBe(384)
		expect(seal?.stages.sealedVerifyRows).toBe(200)
		expect(findStudyHostedMarkers(readFileSync(join(FINQA_DIR, 'seal.json'), 'utf8'))).toEqual([])

		const reportRaw = parseJSON(readFileSync(join(FINQA_DIR, 'results.json'), 'utf8'))
		expect(isRecord(reportRaw)).toBe(true)
		expect(isFinQAEvalReport(reportRaw)).toBe(true)
		const report = isFinQAEvalReport(reportRaw) ? reportRaw : undefined
		expect(report?.seal).toBe(seal?.digest)
		expect(report?.arms.base.meanStepMs).toBeNull()
		expect(report?.arms.raw.meanStepMs ?? 0).toBeGreaterThan(0)
		expect(report?.arms.clean.meanStepMs ?? 0).toBeGreaterThan(0)
		expect(report?.arms.shuffled.meanStepMs ?? 0).toBeGreaterThan(0)
		expect(report?.arms.base.verifyCorrectFlags.length).toBe(200)
		expect(report?.arms.clean.verifyCorrectFlags.length).toBe(200)
		expect(report?.arms.raw.verifyCorrectFlags.length).toBe(200)
		expect(report?.arms.shuffled.verifyCorrectFlags.length).toBe(200)
		expect(report?.arms.clean.calcParseableRate ?? 0).toBeGreaterThan(
			report?.arms.raw.calcParseableRate ?? 1,
		)
		expect(report?.arms.clean.calcParseableRate ?? 0).toBeGreaterThan(
			report?.arms.shuffled.calcParseableRate ?? 1,
		)
		expect(report?.arms.clean.calcParseableRate ?? 0).toBeGreaterThan(
			report?.arms.base.calcParseableRate ?? 1,
		)
		expect(report?.arms.clean.thinkLeakRate).toBe(0)
		expect(report?.comparisons.cleanVsRaw.observations).toBe(200)
		expect(report?.comparisons.cleanVsRaw.clusters).toBe(90)
		expect(report?.comparisons.cleanVsShuffled.observations).toBe(200)
		expect(report?.comparisons.cleanVsBase.observations).toBe(200)
	})
})

function createScriptedFinQAProvider(
	id: string,
	reply: string,
	calls: string[],
): ProviderInterface {
	return {
		id,
		name: id,
		model: `scripted:${id}`,
		replay: 'none',
		async generate(): Promise<ProviderResult> {
			calls.push(id)
			return { content: reply }
		},
		async *stream() {
			calls.push(id)
			yield { channel: 'content', text: reply }
			return { content: reply }
		},
	}
}

describe('FinQA SourceOnly AgentCheckHandler and FunnelGateInterface', () => {
	const cuePrompt = [
		'FinQA (AMT)',
		'Revised entry: 999',
		'new sites | 2016 | 2015',
		'emea | 665 | 4910',
		'u.s. | 65 | 11595',
		'cash reserves | 100 | 200 | 300',
		'Q: what is the ratio of emea to us in 2016',
		'JSON:',
	].join('\n')

	it('admits grounded SourceOnly calculations and abstentions through admitAnswer and rejects cue/math faults', () => {
		const check = createFinQASourceOnlyCheck(cuePrompt)

		const divOk = admitAnswer(
			'{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}',
			finqaProgramRecordContract,
			check,
		)
		expect(divOk.abstain).toBe(false)
		expect(divOk.answer).toBe(10.2308)

		const subOk = admitAnswer(
			'{"op":"minus","operands":[665,65],"answer":600,"abstain":false}',
			finqaProgramRecordContract,
			check,
		)
		expect(subOk.answer).toBe(600)

		const addOk = admitAnswer(
			'{"op":"add","operands":[100,200,300],"answer":600,"abstain":false}',
			finqaProgramRecordContract,
			check,
		)
		expect(addOk.answer).toBe(600)

		const abstainOk = admitAnswer(
			'{"op":"divide","operands":[999,65],"answer":15.3692,"abstain":true,"reason":"conflict"}',
			finqaProgramRecordContract,
			check,
		)
		expect(abstainOk.abstain).toBe(true)

		expect(() =>
			admitAnswer(
				'{"op":"divide","operands":[999,65],"answer":15.3692,"abstain":false}',
				finqaProgramRecordContract,
				check,
			),
		).toThrow(/cue_only_operand/u)

		expect(() =>
			admitAnswer(
				'{"op":"divide","operands":[777,65],"answer":11.9538,"abstain":false}',
				finqaProgramRecordContract,
				check,
			),
		).toThrow(/ungrounded_source_operand/u)

		expect(() =>
			admitAnswer(
				'{"op":"divide","operands":[20.16,100],"answer":0.2016,"abstain":false}',
				finqaProgramRecordContract,
				check,
			),
		).toThrow(/ungrounded_source_operand/u)

		expect(() =>
			admitAnswer(
				'{"op":"divide","operands":[665,65],"answer":42,"abstain":false}',
				finqaProgramRecordContract,
				check,
			),
		).toThrow(/reason_mismatch/u)

		const zeroDiv = verifyFinQASourceOnlyRecord('Table\nval | 665 | 0\nQ: div\nJSON:', {
			op: 'divide',
			operands: [665, 0],
			answer: 0,
			abstain: false,
		})
		expect(zeroDiv.valid).toBe(false)
		expect(zeroDiv.faults).toContain('reason_unexecutable')
	})

	it('wires createFinQASourceOnlyGate into createFunnel across escalation, conflict stop, and fail-closed fallback', async () => {
		const controller = new AbortController()
		const messages: readonly Message[] = [{ id: 'finqa-q1', role: 'user', content: cuePrompt }]
		const gate = createFinQASourceOnlyGate()

		const escalationCalls: string[] = []
		const escalationFunnel = createFunnel({
			stages: [
				{
					provider: createScriptedFinQAProvider(
						'stage1-cue-leak',
						'{"op":"divide","operands":[999,65],"answer":15.3692,"abstain":false}',
						escalationCalls,
					),
				},
				{
					provider: createScriptedFinQAProvider(
						'stage2-clean',
						'{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}',
						escalationCalls,
					),
				},
			],
			gate,
			fallback: '{"abstain":true,"reason":"exhausted"}',
		})
		const escalated = await escalationFunnel.generate(messages, controller.signal)
		expect(escalationCalls).toEqual(['stage1-cue-leak', 'stage2-clean'])
		expect(escalated.content).toBe(
			'{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}',
		)

		const conflictCalls: string[] = []
		const conflictFunnel = createFunnel({
			stages: [
				{
					provider: createScriptedFinQAProvider(
						'stage1-conflict',
						'{"op":"divide","operands":[999,65],"answer":15.3692,"abstain":true,"reason":"conflict"}',
						conflictCalls,
					),
				},
				{
					provider: createScriptedFinQAProvider(
						'stage2-should-not-run',
						'{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}',
						conflictCalls,
					),
				},
			],
			gate,
			fallback: '{"abstain":true,"reason":"exhausted"}',
		})
		const conflicted = await conflictFunnel.generate(messages, controller.signal)
		expect(conflictCalls).toEqual(['stage1-conflict'])
		expect(conflicted.content).toBe(
			'{"op":"divide","operands":[999,65],"answer":15.3692,"abstain":true,"reason":"conflict"}',
		)

		const exhaustedCalls: string[] = []
		const exhaustedFunnel = createFunnel({
			stages: [
				{
					provider: createScriptedFinQAProvider(
						'stage1-bad',
						'{"op":"divide","operands":[777,65],"answer":11.95,"abstain":false}',
						exhaustedCalls,
					),
				},
				{
					provider: createScriptedFinQAProvider(
						'stage2-bad-math',
						'{"op":"divide","operands":[665,65],"answer":99,"abstain":false}',
						exhaustedCalls,
					),
				},
			],
			gate,
			fallback: '{"abstain":true,"reason":"exhausted"}',
		})
		const exhausted = await exhaustedFunnel.generate(messages, controller.signal)
		expect(exhaustedCalls).toEqual(['stage1-bad', 'stage2-bad-math'])
		expect(exhausted.content).toBe('{"abstain":true,"reason":"exhausted"}')
	})

	it('escalates uncorroborated stage-0 abstentions when terminalAbstainStage is set and keeps original source on refine handoff', async () => {
		const controller = new AbortController()
		const messages: readonly Message[] = [{ id: 'finqa-src', role: 'user', content: cuePrompt }]

		const multiStageCalls: string[] = []
		const multiStageFunnel = createFunnel({
			stages: [
				{
					provider: createScriptedFinQAProvider(
						'stage0-abstain',
						'{"abstain":true,"reason":"uncertain"}',
						multiStageCalls,
					),
				},
				{
					provider: createScriptedFinQAProvider(
						'stage1-ground',
						'{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}',
						multiStageCalls,
					),
				},
			],
			gate: createFinQASourceOnlyGate({ terminalAbstainStage: 1 }),
			fallback: '{"abstain":true,"reason":"exhausted"}',
		})
		const escalatedAbstain = await multiStageFunnel.generate(messages, controller.signal)
		expect(multiStageCalls).toEqual(['stage0-abstain', 'stage1-ground'])
		expect(escalatedAbstain.content).toBe(
			'{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}',
		)

		const confirmedCalls: string[] = []
		const confirmedFunnel = createFunnel({
			stages: [
				{
					provider: createScriptedFinQAProvider(
						'stage0-confirmed-conflict',
						'{"abstain":true,"reason":"conflict"}',
						confirmedCalls,
					),
				},
				{
					provider: createScriptedFinQAProvider(
						'stage1-never-called',
						'{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}',
						confirmedCalls,
					),
				},
			],
			gate: createFinQASourceOnlyGate({
				terminalAbstainStage: 1,
				confirmConflict: (source) => source.includes('Revised entry: 999'),
			}),
			fallback: '{"abstain":true,"reason":"exhausted"}',
		})
		const stopped = await confirmedFunnel.generate(messages, controller.signal)
		expect(confirmedCalls).toEqual(['stage0-confirmed-conflict'])
		expect(stopped.content).toBe('{"abstain":true,"reason":"conflict"}')

		const refineTable = createFunnelTable(
			compileFunnel({
				before: FUNNEL_ROWS.before,
				after: [
					...FUNNEL_ROWS.after.slice(0, 5),
					{
						id: 'refine-refuse',
						outcome: 'refuse',
						last: false,
						follows: true,
						action: 'refine',
						cause: 'unsupported',
					},
					...FUNNEL_ROWS.after.slice(5),
				],
			}),
		)
		const seenHandoffPrompts: Array<readonly Message[]> = []
		const refineCalls: string[] = []
		const refineFunnel = createFunnel({
			stages: [
				{
					provider: createScriptedFinQAProvider(
						'stage0-refuse',
						'{"op":"divide","operands":[999,65],"answer":15.3692,"abstain":false}',
						refineCalls,
					),
				},
				{
					handoff(original, draft) {
						return [
							...original,
							{
								id: `handoff-${draft.stage}`,
								role: 'user',
								content: `Stage 0 diagnostic (unrelated numbers 42 and 99): ${draft.findings.join(', ')}`,
							},
						]
					},
					provider: {
						id: 'stage1-handoff',
						name: 'stage1-handoff',
						model: 'scripted:stage1-handoff',
						replay: 'none',
						async generate(reqMessages): Promise<ProviderResult> {
							refineCalls.push('stage1-handoff')
							seenHandoffPrompts.push(reqMessages)
							return {
								content: '{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}',
							}
						},
						async *stream(reqMessages) {
							refineCalls.push('stage1-handoff')
							seenHandoffPrompts.push(reqMessages)
							const reply = '{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}'
							yield { channel: 'content', text: reply }
							return { content: reply }
						},
					},
				},
			],
			table: refineTable,
			gate: createFinQASourceOnlyGate({ terminalAbstainStage: 1 }),
			fallback: '{"abstain":true,"reason":"exhausted"}',
		})
		const refined = await refineFunnel.generate(messages, controller.signal)
		expect(refineCalls).toEqual(['stage0-refuse', 'stage1-handoff'])
		expect(seenHandoffPrompts[0]?.length).toBe(2)
		expect(refined.content).toBe(
			'{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}',
		)
	})
})
