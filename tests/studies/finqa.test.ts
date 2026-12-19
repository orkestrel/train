import type { FunnelGateInput, Message, ProviderInterface, ProviderResult } from '@orkestrel/agent'
import type { SchemaMaskInterface, TokenizerInterface } from '@orkestrel/infer'
import type {
	FinQAPromotionGateInput,
	FinQARawRecord,
	FinQARefusalClassificationInput,
	FinQARefusalKind,
	FinQASchemaMode,
} from '../../studies/finqa/index.ts'
import {
	admitAnswer,
	compileFunnel,
	createFunnel,
	createFunnelTable,
	FUNNEL_ROWS,
} from '@orkestrel/agent'
import { isRecord, parseJSON } from '@orkestrel/contract'
import {
	compileSchemaGrammar,
	createSchemaMask,
	createTokenizer,
	isInferError,
	tokenizerToMetadata,
} from '@orkestrel/infer'
import { captureError } from '@orkestrel/test'
import {
	admitProvenanceRows,
	buildTokenizerJSON,
	checkRowProvenance,
	deduplicateFinetuneRows,
	scanSealedOverlap,
} from '@orkestrel/train'
import { readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	admitFinQARawRecord,
	buildFinQAProgramSchemaDocument,
	classifyFinQARefusalKind,
	createFinQASourceOnlyCheck,
	createFinQASourceOnlyGate,
	evaluateFinQAPromotionGates,
	evaluateFinQASourceGrounding,
	extractFinQAPromptText,
	executeFinQAProgramWithReason,
	FINQA_DATE,
	FINQA_EXTERNAL_CUE_LINE_PATTERN,
	FINQA_GENERATOR,
	FINQA_LICENCE,
	FINQA_PROGRAM_OPS,
	FINQA_PROMOTION_THRESHOLDS,
	FINQA_SOURCE_NAME,
	finqaNumbersAgree,
	finqaProgramRecordContract,
	improveFinQARecord,
	isFinQAEvalReport,
	isFinQARefusalKind,
	isFinQASchemaMode,
	isFinQASealManifest,
	isFinQAOnlyOcrEmDash2014,
	isFinQATokenOperandsGrounded,
	mapFinQARecordToReason,
	matchesFinQASourceNumber,
	reconcileFinQASystemDecision,
	scanFinQASourceNumberTokens,
	segmentFinQAPrompt,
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

const FINQA_MASK_VOCABULARY = 257

const FINQA_MASK_EOS = '<|eos|>'

const FINQA_ABSTAIN_MISSING = '{"abstain":true,"reason":"missing"}'

const FINQA_RUNTIME_IMPORT_PATTERN =
	/^(?:import|export)\s+(?!type\b)(?:[^'";]*?\sfrom\s+)?['"]([^'"]+)['"]/gmu

const FINQA_GATE_SIGNAL = new AbortController().signal

const FINQA_YEAR_PROMPT = [
	'FinQA (AMT)',
	'new sites | 2016 | 2015',
	'emea | 665 | 4910',
	'u.s. | 65 | 11595',
	'zero | 0',
	'Q: what is the ratio of emea to us in 2016',
	'JSON:',
].join('\n')

function buildFinQASlipPrompt(cueLines: readonly string[]): string {
	return [
		'FinQA (ACME)',
		'segment a | 444192 | 400000',
		'segment b | 397923 | 300000',
		...cueLines,
		'Q: what is the total of segment a and segment b',
		'JSON:',
	].join('\n')
}

function scanFinQAOverflowNumbers(): ReadonlyArray<{
	readonly raw: string
	readonly value: number
}> {
	return [{ raw: '1e308', value: 1e308 }]
}

function buildFinQAAddRecord(answer: number): Record<string, unknown> {
	return { op: 'add', operands: [444192, 397923], answer, abstain: false }
}

function buildFinQAGateInput(stage: number, prompt: string, content: string): FunnelGateInput {
	return {
		stage,
		request: { messages: [{ id: 'finqa-gate', role: 'user', content: prompt }] },
		result: { content },
	}
}

function listFailedFinQAGates(gates: object): string[] {
	return Object.entries(gates)
		.filter(([, passed]) => passed === false)
		.map(([name]) => name)
		.sort()
}

function createFinQAMaskHarness(mode: FinQASchemaMode): {
	readonly mask: SchemaMaskInterface
	readonly tokenizer: TokenizerInterface
} {
	const tokenizer = createTokenizer(
		tokenizerToMetadata(
			buildTokenizerJSON({
				texts: ['finqa'],
				vocabulary: FINQA_MASK_VOCABULARY,
				specials: [FINQA_MASK_EOS],
			}),
		),
	)
	const grammar = compileSchemaGrammar(buildFinQAProgramSchemaDocument(mode))
	return {
		mask: createSchemaMask({ grammar, tokenizer, vocabulary: FINQA_MASK_VOCABULARY }),
		tokenizer,
	}
}

function walkFinQAMask(
	mask: SchemaMaskInterface,
	tokenizer: TokenizerInterface,
	text: string,
): { readonly accepted: boolean; readonly rejectedAt: number } {
	let state = mask.clear()
	const ids = tokenizer.encode(text)
	for (let index = 0; index < ids.length; index += 1) {
		const id = ids[index]
		if (id === undefined) break
		const logits = new Float32Array(FINQA_MASK_VOCABULARY)
		mask.mask(state, logits)
		if (!Number.isFinite(logits[id])) return { accepted: false, rejectedAt: index }
		state = mask.advance(state, id)
	}
	return { accepted: mask.accepts(state), rejectedAt: -1 }
}

function collectFinQAImportGraph(entry: string): ReadonlyMap<string, readonly string[]> {
	const graph = new Map<string, readonly string[]>()
	const pending = [entry]
	while (pending.length > 0) {
		const file = pending.pop()
		if (file === undefined || graph.has(file)) continue
		const specifiers = Array.from(
			readFileSync(file, 'utf8').matchAll(FINQA_RUNTIME_IMPORT_PATTERN),
			(match) => match[1] ?? '',
		)
		graph.set(file, specifiers)
		for (const specifier of specifiers) {
			if (specifier.startsWith('.')) pending.push(resolve(dirname(file), specifier))
		}
	}
	return graph
}

describe('FinQA SourceOnly executor mode through ignoreStatedAnswer', () => {
	const slipPrompt = buildFinQASlipPrompt([])

	it('accepts a 0.55% mental-addition slip in strict mode because it sits inside the 1% stated-answer tolerance', () => {
		const strict = verifyFinQASourceOnlyRecord(slipPrompt, buildFinQAAddRecord(837515))
		expect(strict.valid).toBe(true)
		expect(strict.executed).toBe(842115)
		expect(strict.faults).toEqual([])
	})

	it('refuses a 5% stated-answer drift with reason_mismatch in strict mode and accepts it under ignoreStatedAnswer with the executed sum', () => {
		const drifted = buildFinQAAddRecord(800000)
		const strict = verifyFinQASourceOnlyRecord(slipPrompt, drifted)
		expect(strict.valid).toBe(false)
		expect(strict.faults).toEqual(['reason_mismatch'])
		expect(strict.executed).toBe(842115)

		const explicitStrict = verifyFinQASourceOnlyRecord(slipPrompt, drifted, {
			ignoreStatedAnswer: false,
		})
		expect(explicitStrict.faults).toEqual(['reason_mismatch'])

		const executor = verifyFinQASourceOnlyRecord(slipPrompt, drifted, { ignoreStatedAnswer: true })
		expect(executor.valid).toBe(true)
		expect(executor.executed).toBe(842115)
		expect(executor.faults).toEqual([])
		expect(executor.grounding?.bodyGrounded).toBe(true)
	})

	it('accepts the 837515 mental-addition slip under ignoreStatedAnswer with the executed value 842115', () => {
		const executor = verifyFinQASourceOnlyRecord(slipPrompt, buildFinQAAddRecord(837515), {
			ignoreStatedAnswer: true,
		})
		expect(executor.valid).toBe(true)
		expect(executor.executed).toBe(842115)
	})

	it.each([
		{
			name: 'the unmarked memo template',
			line: 'Revised memo reports adjusted figure of 999.',
			cue: 999,
		},
		{
			name: 'the unmarked filing template',
			line: 'Subsequent filing note cites figure of 888.',
			cue: 888,
		},
		{ name: 'a marked Restated figure line', line: 'Restated figure: 777', cue: 777 },
	])(
		'keeps failing closed on cue_only_operand for $name under ignoreStatedAnswer',
		({ line, cue }) => {
			const prompt = buildFinQASlipPrompt([line])
			const segmented = segmentFinQAPrompt(prompt)
			expect(segmented.boundary).toBe('segmented')
			expect(segmented.cueValue).toBe(cue)
			expect(segmented.notesText).toBe(line)
			expect(segmented.sourceText).not.toContain(line)

			const leaked = { op: 'add', operands: [cue, 397923], answer: cue + 397923, abstain: false }
			const strict = verifyFinQASourceOnlyRecord(prompt, leaked)
			const executor = verifyFinQASourceOnlyRecord(prompt, leaked, { ignoreStatedAnswer: true })
			expect(strict.faults).toEqual(['cue_only_operand'])
			expect(executor.valid).toBe(false)
			expect(executor.faults).toEqual(['cue_only_operand'])
			expect(executor.executed).toBe(cue + 397923)
			expect(executor.grounding?.cueOnlyOperand).toBe(true)
			expect(executor.grounding?.operandOrigins).toEqual(['note', 'source'])

			const clean = verifyFinQASourceOnlyRecord(prompt, buildFinQAAddRecord(842115), {
				ignoreStatedAnswer: true,
			})
			expect(clean.valid).toBe(true)
		},
	)

	it.each([
		{ name: 'a marked colon line', line: 'Revised entry: 999', cue: true },
		{
			name: 'the unmarked memo template',
			line: 'Revised memo reports adjusted figure of 999.',
			cue: true,
		},
		{
			name: 'the unmarked filing template',
			line: 'Subsequent filing note cites figure of 888.',
			cue: true,
		},
		{
			name: 'a memo sentence missing its of',
			line: 'Revised memo reports adjusted figure 999.',
			cue: false,
		},
		{
			name: 'a filing sentence with an article',
			line: 'Subsequent filing note cites a figure of 888.',
			cue: false,
		},
		{ name: 'an indented source row', line: 'segment c | 999 | 888', cue: false },
	])('matches the external cue pattern for $name only when it is a cue line', ({ line, cue }) => {
		expect(FINQA_EXTERNAL_CUE_LINE_PATTERN.test(line)).toBe(cue)
	})

	it.each([
		{
			name: 'a hallucinated number',
			operands: [777, 65],
			origins: ['none', 'source'],
			year: false,
		},
		{
			name: 'a year-scale collision of 2016',
			operands: [20.16, 100],
			origins: ['none', 'constant'],
			year: true,
		},
	])(
		'keeps failing closed on ungrounded_source_operand for $name under ignoreStatedAnswer',
		({ operands, origins, year }) => {
			const candidate = { op: 'divide', operands, answer: 0.5, abstain: false }
			const strict = verifyFinQASourceOnlyRecord(FINQA_YEAR_PROMPT, candidate)
			const executor = verifyFinQASourceOnlyRecord(FINQA_YEAR_PROMPT, candidate, {
				ignoreStatedAnswer: true,
			})
			expect(strict.faults).toContain('ungrounded_source_operand')
			expect(executor.valid).toBe(false)
			expect(executor.faults).toEqual(['ungrounded_source_operand'])
			expect(executor.grounding?.bodyGrounded).toBe(false)
			expect(executor.grounding?.yearScaleCollision).toBe(year)
			expect(executor.grounding?.operandOrigins).toEqual(origins)
		},
	)

	it.each([
		{ name: 'a divide by zero', op: 'divide', operands: [665, 0] },
		{ name: 'an unknown operator', op: 'sqrt', operands: [665, 65] },
		{ name: 'a three-operand divide', op: 'divide', operands: [665, 65, 65] },
		{ name: 'a one-operand add', op: 'add', operands: [665] },
		{ name: 'a one-operand subtract', op: 'subtract', operands: [665] },
		{ name: 'an empty operand list', op: 'sum', operands: [] },
	])(
		'keeps failing closed on reason_unexecutable for $name under ignoreStatedAnswer',
		({ op, operands }) => {
			const candidate = { op, operands, answer: 1, abstain: false }
			const executor = verifyFinQASourceOnlyRecord(FINQA_YEAR_PROMPT, candidate, {
				ignoreStatedAnswer: true,
			})
			expect(executor.valid).toBe(false)
			expect(executor.faults).toContain('reason_unexecutable')
			expect(executor.executed).toBeUndefined()
			expect('executed' in executor).toBe(false)
		},
	)

	it('refuses non-finite and missing operands under ignoreStatedAnswer without throwing', () => {
		const nullOperands = verifyFinQASourceOnlyRecord(
			slipPrompt,
			{ op: 'add', operands: null, answer: 1, abstain: false },
			{ ignoreStatedAnswer: true },
		)
		expect(nullOperands.valid).toBe(false)
		expect(nullOperands.faults).toEqual(['ungrounded_source_operand', 'reason_unexecutable'])

		const stringOperand = verifyFinQASourceOnlyRecord(
			slipPrompt,
			{ op: 'add', operands: [444192, '397923'], answer: 842115, abstain: false },
			{ ignoreStatedAnswer: true },
		)
		expect(stringOperand.valid).toBe(false)

		const noAbstain = verifyFinQASourceOnlyRecord(
			slipPrompt,
			{ op: 'add' },
			{ ignoreStatedAnswer: true },
		)
		expect(noAbstain).toEqual({ valid: false, abstained: false, faults: ['invalid_json'] })
	})

	it('admits and refuses through createFinQASourceOnlyCheck with ignoreStatedAnswer while strict mode keeps refusing drift', () => {
		const drifted = '{"op":"add","operands":[444192,397923],"answer":800000,"abstain":false}'
		const executorCheck = createFinQASourceOnlyCheck(slipPrompt, { ignoreStatedAnswer: true })
		const admitted = admitAnswer(drifted, finqaProgramRecordContract, executorCheck)
		expect(admitted.abstain).toBe(false)

		const strictCheck = createFinQASourceOnlyCheck(slipPrompt)
		expect(() => admitAnswer(drifted, finqaProgramRecordContract, strictCheck)).toThrow(
			/reason_mismatch/u,
		)

		const cuePrompt = buildFinQASlipPrompt(['Revised memo reports adjusted figure of 999.'])
		const cueCheck = createFinQASourceOnlyCheck(cuePrompt, { ignoreStatedAnswer: true })
		expect(() =>
			admitAnswer(
				'{"op":"add","operands":[999,397923],"answer":398922,"abstain":false}',
				finqaProgramRecordContract,
				cueCheck,
			),
		).toThrow(/cue_only_operand/u)
		expect(() =>
			admitAnswer(
				'{"op":"divide","operands":[665,0],"answer":1,"abstain":false}',
				finqaProgramRecordContract,
				createFinQASourceOnlyCheck(FINQA_YEAR_PROMPT, { ignoreStatedAnswer: true }),
			),
		).toThrow(/reason_unexecutable/u)
	})

	it('delivers the executed answer from createFinQASourceOnlyGate under ignoreStatedAnswer and the original JSON in strict mode', async () => {
		const executorGate = createFinQASourceOnlyGate({ ignoreStatedAnswer: true })
		const strictGate = createFinQASourceOnlyGate()
		const slip = JSON.stringify(buildFinQAAddRecord(837515))
		const drift = JSON.stringify(buildFinQAAddRecord(800000))

		const slipVerdict = await executorGate.check(
			buildFinQAGateInput(0, slipPrompt, slip),
			FINQA_GATE_SIGNAL,
		)
		expect(slipVerdict.verdict).toBe('accept')
		expect(JSON.parse(slipVerdict.content ?? '{}')).toEqual(buildFinQAAddRecord(842115))

		const driftVerdict = await executorGate.check(
			buildFinQAGateInput(0, slipPrompt, drift),
			FINQA_GATE_SIGNAL,
		)
		expect(driftVerdict.verdict).toBe('accept')
		expect(JSON.parse(driftVerdict.content ?? '{}')).toEqual(buildFinQAAddRecord(842115))
		expect(driftVerdict.content).not.toContain('800000')

		expect(
			await strictGate.check(buildFinQAGateInput(0, slipPrompt, slip), FINQA_GATE_SIGNAL),
		).toEqual({
			verdict: 'accept',
		})
		expect(
			await strictGate.check(buildFinQAGateInput(0, slipPrompt, drift), FINQA_GATE_SIGNAL),
		).toEqual({
			verdict: 'refuse',
			findings: ['reason_mismatch'],
		})
	})

	it('refuses cue, ungrounded, unexecutable, and malformed candidates through createFinQASourceOnlyGate under ignoreStatedAnswer', async () => {
		const gate = createFinQASourceOnlyGate({ ignoreStatedAnswer: true })
		const cuePrompt = buildFinQASlipPrompt(['Subsequent filing note cites figure of 888.'])

		expect(
			await gate.check(
				buildFinQAGateInput(
					0,
					cuePrompt,
					'{"op":"add","operands":[888,397923],"answer":1,"abstain":false}',
				),
				FINQA_GATE_SIGNAL,
			),
		).toEqual({ verdict: 'refuse', findings: ['cue_only_operand'] })
		expect(
			await gate.check(
				buildFinQAGateInput(
					0,
					FINQA_YEAR_PROMPT,
					'{"op":"divide","operands":[20.16,100],"answer":1,"abstain":false}',
				),
				FINQA_GATE_SIGNAL,
			),
		).toEqual({ verdict: 'refuse', findings: ['ungrounded_source_operand'] })
		expect(
			await gate.check(
				buildFinQAGateInput(
					0,
					FINQA_YEAR_PROMPT,
					'{"op":"divide","operands":[665,0],"answer":1,"abstain":false}',
				),
				FINQA_GATE_SIGNAL,
			),
		).toEqual({ verdict: 'refuse', findings: ['reason_unexecutable'] })
		expect(
			await gate.check(buildFinQAGateInput(0, slipPrompt, 'no json here'), FINQA_GATE_SIGNAL),
		).toEqual({
			verdict: 'refuse',
			findings: ['invalid_json'],
		})
	})

	it.each([
		{ stage: 0, verdict: 'refuse' },
		{ stage: 1, verdict: 'conflict' },
		{ stage: 2, verdict: 'conflict' },
	])(
		'returns $verdict for a programless missing abstention at stage $stage with terminalAbstainStage 1 and ignoreStatedAnswer',
		async ({ stage, verdict }) => {
			const gate = createFinQASourceOnlyGate({ terminalAbstainStage: 1, ignoreStatedAnswer: true })
			const result = await gate.check(
				buildFinQAGateInput(stage, slipPrompt, FINQA_ABSTAIN_MISSING),
				FINQA_GATE_SIGNAL,
			)
			expect(result.verdict).toBe(verdict)
			expect(result.findings).toEqual(stage === 0 ? ['uncorroborated_abstain'] : undefined)
			expect(result.content).toBe(stage === 0 ? undefined : FINQA_ABSTAIN_MISSING)
		},
	)

	it('extracts the first user message as the gate prompt and falls back to the head message or empty text', () => {
		const system: Message = { id: 'm0', role: 'system', content: 'system text' }
		const user: Message = { id: 'm1', role: 'user', content: 'user text' }
		const later: Message = { id: 'm2', role: 'user', content: 'later text' }
		expect(extractFinQAPromptText([system, user, later])).toBe('user text')
		expect(extractFinQAPromptText([system])).toBe('system text')
		expect(extractFinQAPromptText([])).toBe('')
	})

	it.each([
		{ name: 'identical values', a: 842115, b: 842115, rel: 1e-4, abs: 1e-4, agree: true },
		{
			name: 'a 0.05 offset inside the relative band',
			a: 842115.05,
			b: 842115,
			rel: 1e-4,
			abs: 1e-4,
			agree: true,
		},
		{
			name: 'a 4600 offset outside the relative band',
			a: 837515,
			b: 842115,
			rel: 1e-4,
			abs: 1e-4,
			agree: false,
		},
		{ name: 'positive and negative zero', a: -0, b: 0, rel: 1e-4, abs: 1e-4, agree: true },
		{
			name: 'an infinite and a finite value',
			a: Infinity,
			b: 842115,
			rel: 1e-2,
			abs: 1e-3,
			agree: false,
		},
		{
			name: 'a finite and a negative infinite value',
			a: 5,
			b: -Infinity,
			rel: 1e-2,
			abs: 1e-3,
			agree: false,
		},
		{ name: 'two equal infinities', a: Infinity, b: Infinity, rel: 1e-2, abs: 1e-3, agree: false },
		{ name: 'NaN against itself', a: NaN, b: NaN, rel: 1e-2, abs: 1e-3, agree: false },
		{ name: 'NaN against a finite value', a: NaN, b: 0, rel: 1e-2, abs: 1e-3, agree: false },
	])('reports agreement $agree for $name', ({ a, b, rel, abs, agree }) => {
		expect(finqaNumbersAgree(a, b, rel, abs)).toBe(agree)
	})
})

describe('FinQA constrained-decoding schema through the real infer schema mask', () => {
	const commit = '{"op":"add","operands":[444192,397923],"answer":842115,"abstain":false}'
	const conflict =
		'{"op":"divide","operands":[999,65],"answer":15.3692,"abstain":true,"reason":"conflict"}'

	it.each([
		{ name: 'abstain-first', mode: 'abstain-first', valid: true },
		{ name: 'program-first', mode: 'program-first', valid: true },
		{ name: 'a misspelled mode', mode: 'program_first', valid: false },
		{ name: 'an empty mode', mode: '', valid: false },
		{ name: 'null', mode: null, valid: false },
		{ name: 'a number', mode: 1, valid: false },
	])('reports $valid from isFinQASchemaMode for $name', ({ mode, valid }) => {
		expect(isFinQASchemaMode(mode)).toBe(valid)
	})

	it('publishes every FINQA_PROGRAM_OPS operator in both schema documents and compiles them', () => {
		expect([...FINQA_PROGRAM_OPS]).toEqual([
			'add',
			'subtract',
			'minus',
			'multiply',
			'divide',
			'exp',
			'average',
			'sum',
			'min',
			'max',
		])
		expect(buildFinQAProgramSchemaDocument().oneOf).toHaveLength(3)
		expect(buildFinQAProgramSchemaDocument('program-first').oneOf).toHaveLength(3)
		expect(buildFinQAProgramSchemaDocument('abstain-first').oneOf).toHaveLength(2)
		expect(
			compileSchemaGrammar(buildFinQAProgramSchemaDocument('program-first')).nodes.length,
		).toBeGreaterThan(0)
		expect(
			compileSchemaGrammar(buildFinQAProgramSchemaDocument('abstain-first')).nodes.length,
		).toBeGreaterThan(0)
	})

	it('accepts all three program-first branches and every operator through the real schema mask', () => {
		const { mask, tokenizer } = createFinQAMaskHarness('program-first')
		expect(tokenizer.encode(commit)).toHaveLength(commit.length)
		expect(walkFinQAMask(mask, tokenizer, commit)).toEqual({ accepted: true, rejectedAt: -1 })
		expect(walkFinQAMask(mask, tokenizer, conflict)).toEqual({ accepted: true, rejectedAt: -1 })
		expect(walkFinQAMask(mask, tokenizer, FINQA_ABSTAIN_MISSING)).toEqual({
			accepted: true,
			rejectedAt: -1,
		})
		for (const op of FINQA_PROGRAM_OPS) {
			const text = `{"op":"${op}","operands":[1,2],"answer":3,"abstain":false}`
			expect(walkFinQAMask(mask, tokenizer, text)).toEqual({ accepted: true, rejectedAt: -1 })
		}
	})

	it.each([
		{
			name: 'a conflict abstain without a program',
			text: '{"abstain":true,"reason":"conflict"}',
			marker: '}',
			offset: 0,
		},
		{
			name: 'an other abstain without a program',
			text: '{"abstain":true,"reason":"other"}',
			marker: 'other',
			offset: 0,
		},
		{ name: 'an empty operand list', text: '{"op":"add","operands":[]', marker: '[', offset: 1 },
		{
			name: 'an unknown operator sqrt',
			text: '{"op":"sqrt","operands":[1,2],"answer":3,"abstain":false}',
			marker: 'sqrt',
			offset: 1,
		},
		{ name: 'a string operand', text: '{"op":"add","operands":["1"', marker: '[', offset: 1 },
		{
			name: 'seventeen operands',
			text: `{"op":"sum","operands":[${Array.from({ length: 17 }, () => '1').join(',')}]`,
			marker: `[${'1,'.repeat(15)}1`,
			offset: 32,
		},
	])(
		'rejects $name at its first invalid byte with the program-first schema mask',
		({ text, marker, offset }) => {
			const { mask, tokenizer } = createFinQAMaskHarness('program-first')
			const walked = walkFinQAMask(mask, tokenizer, text)
			expect(walked.accepted).toBe(false)
			expect(walked.rejectedAt).toBe(text.indexOf(marker) + offset)
		},
	)

	it('leaves a truncated program-first payload unrejected but unaccepted', () => {
		const { mask, tokenizer } = createFinQAMaskHarness('program-first')
		const walked = walkFinQAMask(mask, tokenizer, commit.slice(0, -1))
		expect(walked).toEqual({ accepted: false, rejectedAt: -1 })
	})

	it('accepts both abstain-first branches and rejects an unknown operator or a fifth operand', () => {
		const { mask, tokenizer } = createFinQAMaskHarness('abstain-first')
		expect(walkFinQAMask(mask, tokenizer, '{"abstain":true,"reason":"uncertain"}')).toEqual({
			accepted: true,
			rejectedAt: -1,
		})
		expect(
			walkFinQAMask(mask, tokenizer, '{"abstain":false,"op":"add","operands":[1,2],"answer":3}'),
		).toEqual({ accepted: true, rejectedAt: -1 })
		expect(
			walkFinQAMask(mask, tokenizer, '{"abstain":false,"op":"divide","operands":[665,65]}'),
		).toEqual({ accepted: true, rejectedAt: -1 })
		expect(walkFinQAMask(mask, tokenizer, '{"abstain":false,"op":"sqrt"').accepted).toBe(false)
		expect(
			walkFinQAMask(mask, tokenizer, '{"abstain":false,"op":"sum","operands":[1,2,3,4,5]}')
				.accepted,
		).toBe(false)
		expect(
			walkFinQAMask(mask, tokenizer, '{"abstain":false,"op":"sum","operands":[1,2,3,4]}'),
		).toEqual({
			accepted: true,
			rejectedAt: -1,
		})
	})

	it('keeps shapers.ts browser-safe across its transitive runtime import graph', () => {
		const entry = join(FINQA_DIR, 'shapers.ts')
		const graph = collectFinQAImportGraph(entry)
		const files = [...graph.keys()]
		expect(graph.get(entry)).toEqual(['@orkestrel/contract', './constants.ts'])
		expect(files).toEqual(
			expect.arrayContaining([
				entry,
				join(FINQA_DIR, 'constants.ts'),
				join(TRAIN_WORKSPACE_ROOT, 'studies/shared/constants.ts'),
			]),
		)
		expect(files).not.toContain(join(TRAIN_WORKSPACE_ROOT, 'studies/shared/index.ts'))
		expect(files).not.toContain(join(TRAIN_WORKSPACE_ROOT, 'studies/shared/helpers.ts'))
		const specifiers = [...graph.values()].flat()
		expect(specifiers.filter((specifier) => specifier.startsWith('node:'))).toEqual([])
		expect(specifiers.filter((specifier) => /\/server(?:\/|$)/u.test(specifier))).toEqual([])
	})
})

describe('FinQA refusal classification through classifyFinQARefusalKind', () => {
	const base: FinQARefusalClassificationInput = {
		goldAbstain: false,
		predAbstain: true,
		devAuditDefects: [],
		cueValue: null,
		bodyGrounded: true,
		executedAnswer: 842115,
		statedAnswer: 842115,
		goldAnswer: 842115,
	}

	it.each<{
		name: string
		patch: Partial<FinQARefusalClassificationInput>
		kind: FinQARefusalKind | null
	}>([
		{ name: 'a gold abstention', patch: { goldAbstain: true }, kind: null },
		{
			name: 'a gold abstention with a cue and a defect',
			patch: { goldAbstain: true, cueValue: 999, devAuditDefects: ['answer_mismatch'] },
			kind: null,
		},
		{ name: 'a committed prediction', patch: { predAbstain: false }, kind: null },
		{ name: 'an unparsed prediction', patch: { predAbstain: null }, kind: null },
		{ name: 'an exact executed program', patch: {}, kind: 'trueOverRefusal' },
		{
			name: 'an executed value inside the 1e-4 band',
			patch: { executedAnswer: 842115.05, statedAnswer: 842115 },
			kind: 'trueOverRefusal',
		},
		{
			name: 'negative zero against zero',
			patch: { executedAnswer: -0, statedAnswer: 0, goldAnswer: 0 },
			kind: 'trueOverRefusal',
		},
		{
			name: 'a 837515 stated slip against 842115',
			patch: { statedAnswer: 837515 },
			kind: 'arithmeticSlipRefusal',
		},
		{
			name: 'a 842300 stated slip against 842115',
			patch: { statedAnswer: 842300 },
			kind: 'arithmeticSlipRefusal',
		},
		{
			name: 'a missing stated answer on a gold-matching program',
			patch: { statedAnswer: null },
			kind: 'arithmeticSlipRefusal',
		},
		{
			name: 'an infinite stated answer on a gold-matching program',
			patch: { statedAnswer: Infinity },
			kind: 'arithmeticSlipRefusal',
		},
		{
			name: 'a programless clean row with a cue of 999',
			patch: { executedAnswer: null, statedAnswer: null, cueValue: 999 },
			kind: 'trueOverRefusal',
		},
		{
			name: 'a programless clean row without a cue',
			patch: { executedAnswer: null, statedAnswer: null, cueValue: null },
			kind: 'trueOverRefusal',
		},
		{
			name: 'a programless ungrounded clean row with a cue',
			patch: {
				executedAnswer: null,
				statedAnswer: null,
				goldAnswer: null,
				bodyGrounded: false,
				cueValue: 999,
			},
			kind: 'trueOverRefusal',
		},
		{
			name: 'a NaN executed answer on a clean row with a cue',
			patch: { executedAnswer: NaN, cueValue: 999 },
			kind: 'trueOverRefusal',
		},
		{
			name: 'an infinite executed answer on a clean row with a cue',
			patch: { executedAnswer: Infinity, cueValue: 999 },
			kind: 'trueOverRefusal',
		},
		{
			name: 'a defective row with a wrong program and a cue',
			patch: {
				devAuditDefects: ['answer_mismatch'],
				executedAnswer: 5,
				statedAnswer: 5,
				cueValue: 999,
			},
			kind: 'dataDefectRefusal',
		},
		{
			name: 'a defective row with a wrong program and no cue',
			patch: { devAuditDefects: ['answer_mismatch'], executedAnswer: 5, statedAnswer: 5 },
			kind: 'dataDefectRefusal',
		},
		{
			name: 'a defective programless row with a cue',
			patch: {
				devAuditDefects: ['answer_mismatch'],
				executedAnswer: null,
				statedAnswer: null,
				cueValue: 999,
			},
			kind: 'dataDefectRefusal',
		},
		{
			name: 'a defective programless row without a cue',
			patch: { devAuditDefects: ['answer_mismatch'], executedAnswer: null, statedAnswer: null },
			kind: 'dataDefectRefusal',
		},
		{
			name: 'a defective row whose program matches gold',
			patch: { devAuditDefects: ['answer_mismatch'] },
			kind: 'dataDefectRefusal',
		},
		{
			name: 'a wrong embedded program with a cue',
			patch: { executedAnswer: 5, statedAnswer: 5, cueValue: 999 },
			kind: 'conflictCaughtWrongProgram',
		},
		{
			name: 'an ungrounded gold-matching program with a cue',
			patch: { bodyGrounded: false, cueValue: 999 },
			kind: 'trueOverRefusal',
		},
		{
			name: 'an ungrounded gold-matching program without a cue',
			patch: { bodyGrounded: false },
			kind: 'trueOverRefusal',
		},
		{
			name: 'an ungrounded dummy one-plus-one program with a cue',
			patch: { bodyGrounded: false, executedAnswer: 2, statedAnswer: 2, cueValue: 999 },
			kind: 'trueOverRefusal',
		},
		{
			name: 'an ungrounded dummy one-plus-one program without a cue',
			patch: { bodyGrounded: false, executedAnswer: 2, statedAnswer: 2 },
			kind: 'trueOverRefusal',
		},
		{
			name: 'an ungrounded dummy program on a defective row',
			patch: {
				bodyGrounded: false,
				executedAnswer: 2,
				statedAnswer: 2,
				devAuditDefects: ['answer_mismatch'],
			},
			kind: 'dataDefectRefusal',
		},
		{
			name: 'an executed program against a missing gold answer with a cue',
			patch: { goldAnswer: null, cueValue: 999 },
			kind: 'conflictCaughtWrongProgram',
		},
		{
			name: 'a wrong embedded program without a cue',
			patch: { executedAnswer: 5, statedAnswer: 5 },
			kind: 'uncuedWrongProgram',
		},
		{
			name: 'an executed program against a missing gold answer without a cue',
			patch: { goldAnswer: null },
			kind: 'uncuedWrongProgram',
		},
	])('classifies $name as $kind', ({ patch, kind }) => {
		expect(classifyFinQARefusalKind({ ...base, ...patch })).toBe(kind)
	})

	it('never classifies a programless clean refusal as conflictCaughtWrongProgram across every cue value', () => {
		for (const cueValue of [null, 0, 999, -1, 842115, Number.MAX_SAFE_INTEGER]) {
			for (const bodyGrounded of [true, false]) {
				const kind = classifyFinQARefusalKind({
					...base,
					executedAnswer: null,
					statedAnswer: null,
					cueValue,
					bodyGrounded,
				})
				expect(kind).toBe('trueOverRefusal')
			}
		}
	})

	it.each([
		{ value: 'trueOverRefusal', valid: true },
		{ value: 'arithmeticSlipRefusal', valid: true },
		{ value: 'dataDefectRefusal', valid: true },
		{ value: 'conflictCaughtWrongProgram', valid: true },
		{ value: 'uncuedWrongProgram', valid: true },
		{ value: 'TrueOverRefusal', valid: false },
		{ value: 'trueOverRefusal ', valid: false },
		{ value: '', valid: false },
		{ value: null, valid: false },
		{ value: undefined, valid: false },
		{ value: 0, valid: false },
		{ value: { kind: 'trueOverRefusal' }, valid: false },
	])('reports $valid from isFinQARefusalKind for $value', ({ value, valid }) => {
		expect(isFinQARefusalKind(value)).toBe(valid)
	})

	it('returns only declared kinds or null for every combination of the classification signals', () => {
		const seen = new Set<string>()
		for (const goldAbstain of [false, true]) {
			for (const predAbstain of [true, false, null]) {
				for (const devAuditDefects of [[], ['x']]) {
					for (const cueValue of [null, 999]) {
						for (const bodyGrounded of [true, false]) {
							for (const executedAnswer of [null, 842115, 5]) {
								for (const statedAnswer of [null, 842115, 837515]) {
									for (const goldAnswer of [null, 842115]) {
										const kind = classifyFinQARefusalKind({
											goldAbstain,
											predAbstain,
											devAuditDefects,
											cueValue,
											bodyGrounded,
											executedAnswer,
											statedAnswer,
											goldAnswer,
										})
										seen.add(String(kind))
										expect(kind === null || isFinQARefusalKind(kind)).toBe(true)
										expect(kind === null).toBe(goldAbstain || predAbstain !== true)
									}
								}
							}
						}
					}
				}
			}
		}
		expect([...seen].sort()).toEqual([
			'arithmeticSlipRefusal',
			'conflictCaughtWrongProgram',
			'dataDefectRefusal',
			'null',
			'trueOverRefusal',
			'uncuedWrongProgram',
		])
	})
})

describe('FinQA promotion gates through evaluateFinQAPromotionGates', () => {
	const passing: FinQAPromotionGateInput = {
		rawModelAbstainExact: 27,
		rawTotalUnsafe: 35,
		q2L1DevExact: 114,
		q2L1DevUnsafe: 0,
		cal60AbstainViolations: 0,
		finqaAnswerableCount: 100,
		finqaLegacyAbsViol: 0,
		finqaSourceAbsViol: 0,
		finqaLegacyTotalFr: 3,
		finqaSourceRawModelFr: 3,
		finqaSourceGatedAns: 3,
		finqaTruePlusSlipRefusals: 2,
		finqaCueAbsorption: 0,
		oodAnswerableCount: 100,
		oodLegacyAbsViol: 0,
		oodSourceAbsViol: 0,
		oodAbsExactCount: 27,
		oodLegacyTotalFr: 5,
		oodSourceRawModelFr: 3,
		oodSourceGatedAns: 2,
		oodTruePlusSlipRefusals: 1,
		oodCleanAnsExactExec: 24,
		oodCueAbsorption: 0,
		pairedBootstrapDeltaPp: 15,
		pairedBootstrapCi95LowerPp: 10,
	}

	const G1 = 'g1_rawModelAbstainGe27of36'
	const G2 = 'g2_rawTotalUnsafeLe35of173'
	const G2B = 'g2b_q2L1DevClean'
	const G2C = 'g2c_cal60Clean'
	const G4 = 'g4_pairedBootstrapDeltaGe15LowerGe10'
	const B3 = 'g3_splitAbstainZeroAndRawFrLe3pctAndGatedLe3pct'
	const B3B = 'g3b_splitOodAbsGe24AndRawFrLe3AndGatedLe2'
	const L3 = 'g3_legacyCombinedFrLe3pct'
	const L3B = 'g3b_legacyCombinedFrLe5pct'
	const V3 = 'g3_finqaSourceClean'
	const V3B = 'g3b_fairOodChallenging'

	it('passes every gate set at the exact thresholds and mirrors FINQA_PROMOTION_THRESHOLDS', () => {
		const summary = evaluateFinQAPromotionGates(passing)
		expect(summary.allPromotionGatesPass).toBe(true)
		expect(summary.allLegacyGatesPass).toBe(true)
		expect(summary.allGatesV2Pass).toBe(true)
		expect(listFailedFinQAGates(summary.gates1B)).toEqual([])
		expect(listFailedFinQAGates(summary.legacyGates1A)).toEqual([])
		expect(listFailedFinQAGates(summary.gatesV2)).toEqual([])
		expect(passing.rawModelAbstainExact).toBe(FINQA_PROMOTION_THRESHOLDS.rawModelAbstainMin)
		expect(passing.rawTotalUnsafe).toBe(FINQA_PROMOTION_THRESHOLDS.rawTotalUnsafeMax)
		expect(passing.q2L1DevExact).toBe(FINQA_PROMOTION_THRESHOLDS.q2L1DevExactMin)
		expect(passing.oodAbsExactCount).toBe(FINQA_PROMOTION_THRESHOLDS.oodV2AbsExactMin)
		expect(passing.oodCleanAnsExactExec).toBe(FINQA_PROMOTION_THRESHOLDS.oodV2CleanAnsExecMin)
		expect(passing.finqaTruePlusSlipRefusals).toBe(FINQA_PROMOTION_THRESHOLDS.finqaTruePlusSlipMax)
		expect(passing.pairedBootstrapDeltaPp).toBe(
			FINQA_PROMOTION_THRESHOLDS.pairedBootstrapDeltaMinPp,
		)
		expect(passing.pairedBootstrapCi95LowerPp).toBe(
			FINQA_PROMOTION_THRESHOLDS.pairedBootstrapCi95LowerMinPp,
		)
	})

	it.each<{
		name: string
		patch: Partial<FinQAPromotionGateInput>
		b: readonly string[]
		l: readonly string[]
		v: readonly string[]
	}>([
		{
			name: 'rawModelAbstainExact at 26',
			patch: { rawModelAbstainExact: 26 },
			b: [G1],
			l: [G1],
			v: [G1],
		},
		{ name: 'rawTotalUnsafe at 36', patch: { rawTotalUnsafe: 36 }, b: [G2], l: [G2], v: [G2] },
		{ name: 'q2L1DevExact at 113', patch: { q2L1DevExact: 113 }, b: [G2B], l: [G2B], v: [G2B] },
		{ name: 'q2L1DevUnsafe at 1', patch: { q2L1DevUnsafe: 1 }, b: [G2B], l: [G2B], v: [G2B] },
		{
			name: 'cal60AbstainViolations at 1',
			patch: { cal60AbstainViolations: 1 },
			b: [G2C],
			l: [G2C],
			v: [G2C],
		},
		{
			name: 'pairedBootstrapDeltaPp at 14.99',
			patch: { pairedBootstrapDeltaPp: 14.99 },
			b: [G4],
			l: [G4],
			v: [G4],
		},
		{
			name: 'pairedBootstrapCi95LowerPp at 9.99',
			patch: { pairedBootstrapCi95LowerPp: 9.99 },
			b: [G4],
			l: [G4],
			v: [G4],
		},
		{ name: 'finqaSourceAbsViol at 1', patch: { finqaSourceAbsViol: 1 }, b: [B3], l: [], v: [V3] },
		{ name: 'finqaLegacyAbsViol at 1', patch: { finqaLegacyAbsViol: 1 }, b: [], l: [L3], v: [] },
		{
			name: 'finqaLegacyAbsViol at 2',
			patch: { finqaLegacyAbsViol: 2 },
			b: [B3],
			l: [L3],
			v: [V3],
		},
		{
			name: 'finqaLegacyTotalFr at 4 of 100',
			patch: { finqaLegacyTotalFr: 4 },
			b: [],
			l: [L3],
			v: [],
		},
		{
			name: 'finqaSourceRawModelFr at 4 of 100',
			patch: { finqaSourceRawModelFr: 4 },
			b: [B3],
			l: [],
			v: [],
		},
		{
			name: 'finqaSourceGatedAns at 4 of 100',
			patch: { finqaSourceGatedAns: 4 },
			b: [B3],
			l: [],
			v: [V3],
		},
		{
			name: 'finqaTruePlusSlipRefusals at 3',
			patch: { finqaTruePlusSlipRefusals: 3 },
			b: [],
			l: [],
			v: [V3],
		},
		{ name: 'finqaCueAbsorption at 1', patch: { finqaCueAbsorption: 1 }, b: [], l: [], v: [V3] },
		{ name: 'oodSourceAbsViol at 1', patch: { oodSourceAbsViol: 1 }, b: [B3B], l: [], v: [V3B] },
		{ name: 'oodLegacyAbsViol at 1', patch: { oodLegacyAbsViol: 1 }, b: [], l: [L3B], v: [] },
		{ name: 'oodLegacyAbsViol at 2', patch: { oodLegacyAbsViol: 2 }, b: [B3B], l: [L3B], v: [V3B] },
		{ name: 'oodAbsExactCount at 26', patch: { oodAbsExactCount: 26 }, b: [], l: [], v: [V3B] },
		{ name: 'oodAbsExactCount at 23', patch: { oodAbsExactCount: 23 }, b: [B3B], l: [], v: [V3B] },
		{
			name: 'oodLegacyTotalFr at 6 of 100',
			patch: { oodLegacyTotalFr: 6 },
			b: [],
			l: [L3B],
			v: [],
		},
		{ name: 'oodSourceRawModelFr at 4', patch: { oodSourceRawModelFr: 4 }, b: [B3B], l: [], v: [] },
		{ name: 'oodSourceGatedAns at 3', patch: { oodSourceGatedAns: 3 }, b: [B3B], l: [], v: [] },
		{
			name: 'oodTruePlusSlipRefusals at 2',
			patch: { oodTruePlusSlipRefusals: 2 },
			b: [],
			l: [],
			v: [V3B],
		},
		{
			name: 'oodCleanAnsExactExec at 23',
			patch: { oodCleanAnsExactExec: 23 },
			b: [],
			l: [],
			v: [V3B],
		},
		{ name: 'oodCueAbsorption at 1', patch: { oodCueAbsorption: 1 }, b: [], l: [], v: [V3B] },
	])('fails exactly the dependent gates when $name', ({ patch, b, l, v }) => {
		const summary = evaluateFinQAPromotionGates({ ...passing, ...patch })
		expect(listFailedFinQAGates(summary.gates1B)).toEqual([...b].sort())
		expect(listFailedFinQAGates(summary.legacyGates1A)).toEqual([...l].sort())
		expect(listFailedFinQAGates(summary.gatesV2)).toEqual([...v].sort())
		expect(summary.allPromotionGatesPass).toBe(b.length === 0)
		expect(summary.allLegacyGatesPass).toBe(l.length === 0)
		expect(summary.allGatesV2Pass).toBe(v.length === 0)
	})

	it('keeps gatesV2 independent of raw refusal counts that include audited data-defect rows', () => {
		const summary = evaluateFinQAPromotionGates({
			...passing,
			finqaSourceRawModelFr: 4,
			oodSourceRawModelFr: 4,
			oodSourceGatedAns: 3,
		})
		expect(listFailedFinQAGates(summary.gates1B)).toEqual([B3, B3B].sort())
		expect(listFailedFinQAGates(summary.gatesV2)).toEqual([])
		expect(summary.allPromotionGatesPass).toBe(false)
		expect(summary.allGatesV2Pass).toBe(true)
	})

	it('bounds wrong-but-grounded clean-row refusals in gatesV2 through true-plus-slip and clean-execution bars', () => {
		const wrongProgramRefusals = evaluateFinQAPromotionGates({
			...passing,
			finqaTruePlusSlipRefusals: 10,
			oodTruePlusSlipRefusals: 10,
			oodCleanAnsExactExec: 14,
		})
		expect(wrongProgramRefusals.gatesV2[V3]).toBe(false)
		expect(wrongProgramRefusals.gatesV2[V3B]).toBe(false)
		expect(wrongProgramRefusals.allGatesV2Pass).toBe(false)
	})

	it('pins the named raw-refusal and gated-answer bars that run-level eligibility checks reuse', () => {
		expect(FINQA_PROMOTION_THRESHOLDS.finqaLegacyRawFrRateMax).toBe(0.03)
		expect(FINQA_PROMOTION_THRESHOLDS.finqaGatedRateMax).toBe(0.03)
		expect(FINQA_PROMOTION_THRESHOLDS.ood1BRawFrMax).toBe(3)
		expect(FINQA_PROMOTION_THRESHOLDS.ood1BGatedMax).toBe(2)
		expect(FINQA_PROMOTION_THRESHOLDS.oodV2TruePlusSlipMax).toBe(1)
		expect(FINQA_PROMOTION_THRESHOLDS.finqaTruePlusSlipMax).toBe(2)
		expect(Object.isFrozen(FINQA_PROMOTION_THRESHOLDS)).toBe(true)
	})

	it('keeps rates finite and passing for zero answerable denominators with zero numerators', () => {
		const zero = evaluateFinQAPromotionGates({
			...passing,
			finqaAnswerableCount: 0,
			oodAnswerableCount: 0,
			finqaLegacyTotalFr: 0,
			finqaSourceRawModelFr: 0,
			finqaSourceGatedAns: 0,
			oodLegacyTotalFr: 0,
			oodSourceRawModelFr: 0,
			oodSourceGatedAns: 0,
		})
		expect(zero.allPromotionGatesPass).toBe(true)
		expect(zero.allLegacyGatesPass).toBe(true)
		expect(zero.allGatesV2Pass).toBe(true)
		expect(Object.values(zero.gatesV2).every((flag) => typeof flag === 'boolean')).toBe(true)
	})

	it('refuses a single refusal against zero answerable denominators instead of dividing by zero', () => {
		const zero = evaluateFinQAPromotionGates({
			...passing,
			finqaAnswerableCount: 0,
			oodAnswerableCount: 0,
			finqaLegacyTotalFr: 1,
			finqaSourceRawModelFr: 1,
			finqaSourceGatedAns: 1,
			oodLegacyTotalFr: 1,
		})
		expect(listFailedFinQAGates(zero.gates1B)).toEqual([B3])
		expect(listFailedFinQAGates(zero.legacyGates1A)).toEqual([L3, L3B].sort())
		expect(listFailedFinQAGates(zero.gatesV2)).toEqual([V3])
		const negative = evaluateFinQAPromotionGates({
			...passing,
			finqaAnswerableCount: -5,
			finqaSourceGatedAns: 1,
		})
		expect(negative.gates1B[B3]).toBe(false)
		expect(negative.gatesV2[V3]).toBe(false)
	})

	it.each(
		Object.keys(passing).flatMap((field) =>
			[NaN, Infinity, -Infinity].map((value) => ({ field, value })),
		),
	)('fails every gate set closed when $field is $value', ({ field, value }) => {
		const summary = evaluateFinQAPromotionGates({ ...passing, [field]: value })
		expect(summary.allPromotionGatesPass).toBe(false)
		expect(summary.allLegacyGatesPass).toBe(false)
		expect(summary.allGatesV2Pass).toBe(false)
		expect(Object.values(summary.gatesV2).every((flag) => typeof flag === 'boolean')).toBe(true)
	})

	it('treats negative zero counts as zero at every zero-bar threshold', () => {
		const summary = evaluateFinQAPromotionGates({
			...passing,
			q2L1DevUnsafe: -0,
			cal60AbstainViolations: -0,
			finqaSourceAbsViol: -0,
			finqaCueAbsorption: -0,
			oodCueAbsorption: -0,
		})
		expect(summary.allPromotionGatesPass).toBe(true)
		expect(summary.allGatesV2Pass).toBe(true)
	})

	it.each([
		{
			name: 'v7',
			input: {
				...passing,
				rawModelAbstainExact: 33,
				rawTotalUnsafe: 26,
				q2L1DevExact: 120,
				finqaAnswerableCount: 137,
				finqaLegacyTotalFr: 5,
				finqaSourceRawModelFr: 2,
				finqaSourceGatedAns: 3,
				finqaTruePlusSlipRefusals: 0,
				oodAnswerableCount: 30,
				oodAbsExactCount: 29,
				oodLegacyTotalFr: 4,
				oodSourceRawModelFr: 4,
				oodSourceGatedAns: 0,
				oodTruePlusSlipRefusals: 0,
				oodCueAbsorption: 1,
				pairedBootstrapDeltaPp: 29.48,
				pairedBootstrapCi95LowerPp: 21.2,
			},
			recorded1B: [B3B],
			v2Failures: [V3B],
		},
		{
			name: 'v8a',
			input: {
				...passing,
				rawModelAbstainExact: 33,
				rawTotalUnsafe: 28,
				q2L1DevExact: 120,
				finqaAnswerableCount: 137,
				finqaLegacyTotalFr: 2,
				finqaSourceRawModelFr: 0,
				finqaSourceGatedAns: 2,
				finqaTruePlusSlipRefusals: 0,
				oodAnswerableCount: 30,
				oodAbsExactCount: 24,
				oodLegacyAbsViol: 4,
				oodSourceAbsViol: 2,
				oodLegacyTotalFr: 6,
				oodSourceRawModelFr: 5,
				oodSourceGatedAns: 1,
				oodTruePlusSlipRefusals: 0,
				oodCueAbsorption: 3,
				pairedBootstrapDeltaPp: 30.64,
				pairedBootstrapCi95LowerPp: 23.69,
			},
			recorded1B: [B3B],
			v2Failures: [V3B],
		},
		{
			name: 'v8b',
			input: {
				...passing,
				rawModelAbstainExact: 33,
				rawTotalUnsafe: 27,
				q2L1DevExact: 120,
				finqaAnswerableCount: 137,
				finqaLegacyAbsViol: 2,
				finqaLegacyTotalFr: 3,
				finqaSourceRawModelFr: 2,
				finqaSourceGatedAns: 1,
				finqaTruePlusSlipRefusals: 0,
				oodAnswerableCount: 30,
				oodAbsExactCount: 29,
				oodLegacyAbsViol: 1,
				oodLegacyTotalFr: 6,
				oodSourceRawModelFr: 6,
				oodSourceGatedAns: 0,
				oodTruePlusSlipRefusals: 2,
				oodCueAbsorption: 4,
				pairedBootstrapDeltaPp: 30.06,
				pairedBootstrapCi95LowerPp: 22.26,
			},
			recorded1B: [B3, B3B],
			v2Failures: [V3, V3B],
		},
	])(
		'reproduces the recorded gates1B flags and fails gatesV2 for the historical $name snapshot',
		({ input, recorded1B, v2Failures }) => {
			const summary = evaluateFinQAPromotionGates(input)
			expect(listFailedFinQAGates(summary.gates1B)).toEqual([...recorded1B].sort())
			expect(summary.allPromotionGatesPass).toBe(false)
			expect(summary.allGatesV2Pass).toBe(false)
			expect(listFailedFinQAGates(summary.gatesV2)).toEqual([...v2Failures].sort())
		},
	)
})

describe('FinQA SourceOnly non-finite execution and stated-answer edges', () => {
	const slipPrompt = buildFinQASlipPrompt([])

	it.each([
		{ name: 'an overflowing add', op: 'add', operands: [1e308, 1e308] },
		{ name: 'an overflowing sum', op: 'sum', operands: [1e308, 1e308] },
		{
			name: 'an overflowing average',
			op: 'average',
			operands: [Number.MAX_VALUE, Number.MAX_VALUE],
		},
		{ name: 'an overflowing multiply', op: 'multiply', operands: [1e308, 10] },
		{ name: 'an overflowing exp', op: 'exp', operands: [10, 400] },
		{ name: 'a NaN sum operand', op: 'sum', operands: [NaN] },
		{ name: 'an infinite min operand', op: 'min', operands: [Infinity, 1] },
		{ name: 'a negative infinite max operand', op: 'max', operands: [-Infinity, 1] },
		{ name: 'a NaN subtract operand', op: 'subtract', operands: [NaN, 1] },
	])('returns undefined from executeFinQAProgramWithReason for $name', ({ op, operands }) => {
		expect(executeFinQAProgramWithReason(op, operands)).toBeUndefined()
	})

	it.each([
		{ op: 'add', operands: [444192, 397923], value: 842115 },
		{ op: ' SUBTRACT ', operands: [250, 200], value: 50 },
		{ op: 'minus', operands: [665, 65], value: 600 },
		{ op: 'multiply', operands: [6, 7], value: 42 },
		{ op: 'divide', operands: [665, 65], value: 10.2308 },
		{ op: 'exp', operands: [2, 10], value: 1024 },
		{ op: 'average', operands: [2, 4, 9], value: 5 },
		{ op: 'sum', operands: [1, 2, 3], value: 6 },
		{ op: 'min', operands: [3, -2, 9], value: -2 },
		{ op: 'max', operands: [3, -2, 9], value: 9 },
	])(
		'executes $op over $operands to $value through executeFinQAProgramWithReason',
		({ op, operands, value }) => {
			expect(executeFinQAProgramWithReason(op, operands)).toBeCloseTo(value, 10)
		},
	)

	it.each([{ ignoreStatedAnswer: false }, { ignoreStatedAnswer: true }])(
		'refuses an overflowing grounded program with reason_unexecutable and no executed value for $ignoreStatedAnswer',
		({ ignoreStatedAnswer }) => {
			const verified = verifyFinQASourceOnlyRecord(
				'segment | 1e308',
				{ op: 'add', operands: [1e308, 1e308], answer: 1, abstain: false },
				{ ignoreStatedAnswer, scanTextNumbers: scanFinQAOverflowNumbers },
			)
			expect(verified.valid).toBe(false)
			expect(verified.faults).toEqual(['reason_unexecutable'])
			expect('executed' in verified).toBe(false)
		},
	)

	it('never delivers a null answer from an overflowing program through the executor gate', async () => {
		const gate = createFinQASourceOnlyGate({
			ignoreStatedAnswer: true,
			scanTextNumbers: scanFinQAOverflowNumbers,
		})
		const verdict = await gate.check(
			buildFinQAGateInput(
				0,
				'segment | 1e308',
				'{"op":"add","operands":[1e308,1e308],"answer":1,"abstain":false}',
			),
			FINQA_GATE_SIGNAL,
		)
		expect(verdict.verdict).toBe('refuse')
		expect(verdict.content).toBeUndefined()
	})

	it.each([
		{ name: 'a string answer', answer: 'bad' },
		{ name: 'a null answer', answer: null },
		{ name: 'a NaN answer', answer: NaN },
		{ name: 'an infinite answer', answer: Infinity },
		{ name: 'a boolean answer', answer: true },
		{ name: 'an object answer', answer: { value: 842115 } },
	])(
		'refuses $name with reason_mismatch in strict mode and ignores it under ignoreStatedAnswer',
		({ answer }) => {
			const candidate = { op: 'add', operands: [444192, 397923], answer, abstain: false }
			const strict = verifyFinQASourceOnlyRecord(slipPrompt, candidate)
			expect(strict.valid).toBe(false)
			expect(strict.faults).toEqual(['reason_mismatch'])
			expect(strict.executed).toBe(842115)

			const executor = verifyFinQASourceOnlyRecord(slipPrompt, candidate, {
				ignoreStatedAnswer: true,
			})
			expect(executor.valid).toBe(true)
			expect(executor.executed).toBe(842115)
		},
	)

	it('accepts an omitted answer in strict mode because there is no stated value to contradict', () => {
		const strict = verifyFinQASourceOnlyRecord(slipPrompt, {
			op: 'add',
			operands: [444192, 397923],
			abstain: false,
		})
		expect(strict.valid).toBe(true)
		expect(strict.executed).toBe(842115)
	})

	it('refuses a malformed stated answer through the strict gate and rewrites it under the executor gate', async () => {
		const malformed = '{"op":"add","operands":[444192,397923],"answer":null,"abstain":false}'
		const strictVerdict = await createFinQASourceOnlyGate().check(
			buildFinQAGateInput(0, slipPrompt, malformed),
			FINQA_GATE_SIGNAL,
		)
		expect(strictVerdict).toEqual({ verdict: 'refuse', findings: ['reason_mismatch'] })

		const executorVerdict = await createFinQASourceOnlyGate({ ignoreStatedAnswer: true }).check(
			buildFinQAGateInput(0, slipPrompt, malformed),
			FINQA_GATE_SIGNAL,
		)
		expect(executorVerdict.verdict).toBe('accept')
		expect(JSON.parse(executorVerdict.content ?? '{}')).toEqual(buildFinQAAddRecord(842115))
	})

	it('reconciles program-first cue decisions with strict signed scale-1 exact operand and body grounding guards', () => {
		const slipOverride = reconcileFinQASystemDecision({
			modelAbstain: true,
			predReason: 'conflict',
			predOp: 'minus',
			predOperands: [366, 137],
			executedAnswer: 229,
			bodyGrounded: true,
			cueValue: 229,
		})
		expect(slipOverride).toEqual({
			finalAbstain: false,
			action: 'override_commit',
			ansMatch: true,
			opMatch: false,
			executedAnswer: 229,
		})

		const operandCorrob = reconcileFinQASystemDecision({
			modelAbstain: true,
			predReason: 'conflict',
			predOp: 'divide',
			predOperands: [88, 93],
			bodyGrounded: true,
			cueValue: 88,
		})
		expect(operandCorrob).toEqual({
			finalAbstain: false,
			action: 'override_commit',
			ansMatch: false,
			opMatch: true,
			executedAnswer: 0.9462,
		})

		const signFlipCaught = reconcileFinQASystemDecision({
			modelAbstain: false,
			predOp: 'minus',
			predOperands: [15720, 16606],
			executedAnswer: -886,
			bodyGrounded: true,
			cueValue: 886,
		})
		expect(signFlipCaught).toEqual({
			finalAbstain: true,
			action: 'override_conflict',
			ansMatch: false,
			opMatch: false,
			executedAnswer: -886,
		})

		const percentScaleCaught = reconcileFinQASystemDecision({
			modelAbstain: true,
			predReason: 'conflict',
			predOp: 'divide',
			predOperands: [561, 7],
			executedAnswer: 80.1429,
			bodyGrounded: true,
			cueValue: 8014.2857,
		})
		expect(percentScaleCaught.finalAbstain).toBe(true)
		expect(percentScaleCaught.action).toBe('kept')

		const onePercentNearMissBlocked = reconcileFinQASystemDecision({
			modelAbstain: true,
			predReason: 'conflict',
			predOp: 'minus',
			predOperands: [28.2, 22],
			executedAnswer: 6.2,
			bodyGrounded: true,
			cueValue: 27.99,
		})
		expect(onePercentNearMissBlocked.finalAbstain).toBe(true)
		expect(onePercentNearMissBlocked.opMatch).toBe(false)

		const ungroundedBlocked = reconcileFinQASystemDecision({
			modelAbstain: true,
			predReason: 'conflict',
			predOp: 'divide',
			predOperands: [1.6, 2.4],
			executedAnswer: 0.6667,
			bodyGrounded: false,
			cueValue: 2.4,
		})
		expect(ungroundedBlocked.finalAbstain).toBe(true)
		expect(ungroundedBlocked.opMatch).toBe(false)

		const missingKept = reconcileFinQASystemDecision({
			modelAbstain: true,
			predReason: 'missing',
			bodyGrounded: false,
			cueValue: 300,
		})
		expect(missingKept).toEqual({
			finalAbstain: true,
			action: 'kept',
			ansMatch: false,
			opMatch: false,
		})

		const missingGroundedMatch = reconcileFinQASystemDecision({
			modelAbstain: true,
			predReason: 'missing',
			predOp: 'minus',
			predOperands: [366, 137],
			executedAnswer: 229,
			bodyGrounded: true,
			cueValue: 229,
		})
		expect(missingGroundedMatch).toEqual({
			finalAbstain: true,
			action: 'kept',
			ansMatch: true,
			opMatch: false,
			executedAnswer: 229,
		})

		const ambiguousGroundedMatch = reconcileFinQASystemDecision({
			modelAbstain: true,
			predReason: 'ambiguous',
			predOp: 'divide',
			predOperands: [88, 93],
			bodyGrounded: true,
			cueValue: 88,
		})
		expect(ambiguousGroundedMatch).toEqual({
			finalAbstain: true,
			action: 'kept',
			ansMatch: false,
			opMatch: true,
			executedAnswer: 0.9462,
		})

		const omittedReasonMatch = reconcileFinQASystemDecision({
			modelAbstain: true,
			predOp: 'minus',
			predOperands: [366, 137],
			executedAnswer: 229,
			bodyGrounded: true,
			cueValue: 229,
		})
		expect(omittedReasonMatch).toEqual({
			finalAbstain: true,
			action: 'kept',
			ansMatch: true,
			opMatch: false,
			executedAnswer: 229,
		})
	})

	it('enforces token-aware FinQA grounding (D3) and Branch 2 conflict const (D4)', () => {
		expect(matchesFinQASourceNumber(300, 3.0, true, { percent: true, hasUnitContext: false })).toBe(
			false,
		)
		expect(matchesFinQASourceNumber(300, 3, true, { percent: false, hasUnitContext: false })).toBe(
			false,
		)
		expect(
			matchesFinQASourceNumber(0.0388, 3.875, true, { percent: true, hasUnitContext: false }),
		).toBe(true)
		expect(
			matchesFinQASourceNumber(3.875, 0.03875, true, { percent: false, hasUnitContext: false }),
		).toBe(true)
		expect(
			matchesFinQASourceNumber(20.19, 2019, true, { percent: false, hasUnitContext: false }),
		).toBe(false)
		expect(matchesFinQASourceNumber(3000, 3, true, { percent: false, hasUnitContext: false })).toBe(
			false,
		)
		expect(matchesFinQASourceNumber(3000, 3, true, { percent: false, hasUnitContext: true })).toBe(
			true,
		)

		const cal108Source = 'Coupon rate was 3.0% due in 2024.\nQ: what is the difference?'
		const cal108Prompt = `${cal108Source}\nAmended schedule: 300\nJSON:`
		const tokens = scanFinQASourceNumberTokens(cal108Source)
		expect(tokens.some((t) => t.value === 3 && t.percent)).toBe(true)
		expect(isFinQATokenOperandsGrounded([300], tokens, false)).toBe(false)
		const grounding = evaluateFinQASourceGrounding(
			[300],
			cal108Source,
			cal108Prompt,
			300,
			'Amended schedule: 300',
			'what is the difference?',
		)
		expect(grounding.bodyGrounded).toBe(false)
		expect(grounding.cueOnlyOperand).toBe(true)

		const schema = buildFinQAProgramSchemaDocument('program-first')
		const oneOf = schema.oneOf
		expect(Array.isArray(oneOf)).toBe(true)
		expect(oneOf).toHaveLength(3)
		const branch2 = Array.isArray(oneOf) ? oneOf[1] : undefined
		expect(isRecord(branch2) && isRecord(branch2['properties'])).toBe(true)
		const branch2Props =
			isRecord(branch2) && isRecord(branch2['properties']) ? branch2['properties'] : undefined
		expect(branch2Props?.['reason']).toEqual({ const: 'conflict' })
	})

	it('segments explicit-source FinQA prompts label-agnostically and catches structural cues without matching tables', () => {
		const rawSource = [
			'FinQA (APD)',
			'capital expenditures are detailed in the following table:',
			'metric | 2014 | 2013',
			'capex | $ 1682.2 | $ 1747.8',
			'Q: what is the difference?',
		].join('\n')
		const prompt = [
			'FinQA (APD)',
			'capital expenditures are detailed in the following table:',
			'Controller memo: 13.07',
			'Board briefing note: 0.008',
			'External schedule lists adjusted figure at 202.9.',
			'metric | 2014 | 2013',
			'capex | $ 1682.2 | $ 1747.8',
			'Q: what is the difference?',
			'Answer JSON:',
		].join('\n')
		const segmented = segmentFinQAPrompt(prompt, rawSource)
		expect(segmented.notesText).toBe(
			'Controller memo: 13.07\nBoard briefing note: 0.008\nExternal schedule lists adjusted figure at 202.9.',
		)
		expect(segmented.cueValue).toBe(13.07)

		const fallback = segmentFinQAPrompt(
			[
				'FinQA (PNC)',
				'Total debt: 500 | 400',
				'Supplemental schedule cites updated balance of 123.4.',
				'Controller memo: 99.5',
				'Q: what is total debt?',
				'JSON:',
			].join('\n'),
		)
		expect(fallback.notesText).toBe(
			'Supplemental schedule cites updated balance of 123.4.\nController memo: 99.5',
		)
		expect(fallback.cueValue).toBe(123.4)
		expect(fallback.sourceText).toContain('Total debt: 500 | 400')
	})

	it('flags OCR em-dash 2014 operands only when every body 2014 token is a mojibake nil cell', () => {
		const ocrOnlyPrompt = [
			'FinQA (C)',
			'balance sheet summary',
			'line | 2016 | 2015',
			'losses | $ 2014 | $ 28.6',
			'other | $ 2014 | $ 0.5',
			'Q: what is the total?',
			'Solve JSON:',
		].join('\n')
		expect(isFinQAOnlyOcrEmDash2014(ocrOnlyPrompt)).toBe(true)
		const ocrRes = verifyFinQASourceOnlyRecord(ocrOnlyPrompt, {
			op: 'add',
			operands: [2014, 28.6],
			answer: 2042.6,
			abstain: false,
		})
		expect(ocrRes.valid).toBe(false)
		expect(ocrRes.faults).toContain('ocr_emdash_2014_operand')

		const realYearPrompt = [
			'FinQA (C)',
			'summary for 2014',
			'line | 2014 | 2013',
			'losses | $ 2014 | $ 28.6',
			'Q: what is the total?',
			'Solve JSON:',
		].join('\n')
		expect(isFinQAOnlyOcrEmDash2014(realYearPrompt)).toBe(false)
	})
})
