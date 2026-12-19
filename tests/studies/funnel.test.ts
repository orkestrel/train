import type {
	FunnelFaultEvent,
	FunnelStageEvent,
	JudgeAnswer,
	JudgeEntry,
	JudgeQuestion,
	Message,
	ProviderDelta,
	ProviderInterface,
	ProviderResult,
	ProviderStreamOptions,
} from '@orkestrel/agent'
import { createFunnel, isFunnelError, ProviderAbortError, FUNNEL_ROWS } from '@orkestrel/agent'
import { createAggregator } from '@orkestrel/reason'
import { createTool, toolToDefinition } from '@orkestrel/tool'
import { describe, expect, expectTypeOf, it } from 'vitest'
import { createFinQASourceOnlyGate } from '../../studies/finqa/index.ts'
import type { ExtractionFunnelOptions, FinQAFunnelOptions } from '../../studies/funnel/index.ts'
import {
	assertFunnelStageModelsSafe,
	buildFunnelRefineHandoff,
	createExtractionFunnel,
	createFinQAFunnel,
	createFunnelStudyJudge,
	createFunnelStudyScriptedJudge,
	createFunnelStudyScriptedProvider,
	createFunnelStudyTable,
	createFunnelTokenizerMeasure,
	executeFunnelStudyBatch,
	FUNNEL_STUDY_EXTRACTION_WINDOW,
	FUNNEL_STUDY_FALLBACKS,
	FUNNEL_STUDY_REFINE_ROWS,
	isFunnelStageModelSafe,
	isFunnelStudyCaseOutcome,
	isFunnelStudyReport,
	splitScriptedChunks,
	verifyFunnelLedgerSeparation,
} from '../../studies/funnel/index.ts'

const OPEN_CLEAN_PROMPT = [
	'Domain: freight_ledger',
	'Schema: rate=num, mode=enum(idle|active), verified=bool',
	'Document:',
	'<<rate>> -> 14.5 || <<mode>> -> active || <<verified>> -> confirmed',
	'Output JSON:',
].join('\n')

const OPEN_CONFLICT_PROMPT = [
	'Domain: freight_ledger',
	'Schema: rate=num, mode=enum(idle|active), verified=bool',
	'Document:',
	'<<rate>> -> 14.5 || <<rate>> -> 22.0 || <<mode>> -> active || <<verified>> -> confirmed',
	'Output JSON:',
].join('\n')

const FINQA_SOURCE_PROMPT = [
	'Operating cash flow was 665 million across 65 facilities in the period.',
	'',
	'Question: What was the average operating cash flow per facility?',
].join('\n')

function scoreLedgerQuestion(
	entry: JudgeEntry,
	question: JudgeQuestion,
	confident: boolean,
): JudgeAnswer {
	const high = confident ? 0.98 : 0.72
	if (question.form === 'choice') {
		const keys = Object.keys(question.criteria)
		const probabilities: Record<string, number> = {}
		const tail = keys.length > 1 ? (1 - high) / (keys.length - 1) : 0
		for (let i = 0; i < keys.length; i += 1) {
			const key = keys[i]
			if (key !== undefined) probabilities[key] = i === 0 ? high : tail
		}
		return { form: 'choice', probabilities }
	}
	if (question.form === 'score') {
		const total = question.criteria.length
		if (total <= 1) return { form: 'score', probabilities: [1] }
		const tail = (1 - high) / (total - 1)
		const probabilities = question.criteria.map((_, index) => (index === 0 ? high : tail))
		return { form: 'score', probabilities }
	}
	const entryText = typeof entry === 'string' ? entry : JSON.stringify(entry)
	const positive = entryText.includes('9182')
	return {
		form: 'noul',
		noul: confident ? (positive ? 0.98 : 0.02) : 0.65,
	}
}

async function drainFunnelStream(
	provider: ProviderInterface,
	messages: readonly Message[],
	signal: AbortSignal,
): Promise<{ readonly deltas: readonly ProviderDelta[]; readonly result: ProviderResult }> {
	const deltas: ProviderDelta[] = []
	const generator = provider.stream(messages, signal)
	for (;;) {
		const step = await generator.next()
		if (step.done === true) {
			return { deltas, result: step.value }
		}
		deltas.push(step.value)
	}
}

function createThrowingScriptedProvider(
	id: string,
	model: string,
	error: Error,
): ProviderInterface {
	return {
		id,
		name: id,
		model,
		replay: 'none',
		async generate() {
			throw error
		},
		async *stream() {
			yield { channel: 'content', text: '' }
			throw error
		},
	}
}

describe('train studies/funnel CPU proof suite', () => {
	it('places refine-refuse before defer without displacing accept, conflict, or fault rules', () => {
		const defaultTable = createFunnelStudyTable(false)
		const refineTable = createFunnelStudyTable(true)
		expect(FUNNEL_STUDY_REFINE_ROWS.after.length).toBe(FUNNEL_ROWS.after.length + 1)
		expect(
			defaultTable.evaluate({ phase: 'after', last: false, follows: true, outcome: 'refuse' }),
		).toEqual({
			action: 'defer',
			cause: 'unsupported',
		})
		expect(
			refineTable.evaluate({ phase: 'after', last: false, follows: true, outcome: 'refuse' }),
		).toEqual({
			action: 'refine',
			cause: 'unsupported',
		})
		expect(
			refineTable.evaluate({ phase: 'after', last: false, follows: false, outcome: 'refuse' }),
		).toEqual({
			action: 'defer',
			cause: 'unsupported',
		})
		expect(
			refineTable.evaluate({ phase: 'after', last: false, follows: true, outcome: 'accept' }),
		).toEqual({
			action: 'answer',
		})
		expect(
			refineTable.evaluate({ phase: 'after', last: false, follows: true, outcome: 'conflict' }),
		).toEqual({
			action: 'abstain',
			cause: 'conflict',
		})
		expect(
			refineTable.evaluate({ phase: 'after', last: false, follows: true, outcome: 'fault' }),
		).toEqual({
			action: 'abstain',
			cause: 'fault',
		})
		expect(
			refineTable.evaluate({ phase: 'after', last: true, follows: false, outcome: 'error' }),
		).toEqual({
			action: 'fail',
		})
	})

	it('routes L1 open-schema extraction across fast accept, refine handoff, conflict stop, window skip, streaming, and guardrails', async () => {
		const controller = new AbortController()
		const stage1Calls: string[] = []
		const stage1Messages: Array<readonly Message[]> = []
		const stageEvents: FunnelStageEvent[] = []
		const faultEvents: FunnelFaultEvent[] = []

		const groundedReply =
			'Check: rate 14.5 14.5 same\n{"abstain":false,"rate":14.5,"mode":"active","verified":true}'
		const badCommitReply =
			'Check: rate 99.0 99.0 same\n{"abstain":false,"rate":99.0,"mode":"active","verified":true}'
		const abstainReply = '{"abstain":true,"reason":"uncertain"}'

		const fastFunnel = createExtractionFunnel({
			stages: [
				{
					provider: createFunnelStudyScriptedProvider({
						id: 'stage0-fast',
						model: 'scratch-16m-v3-q8_0',
						reply: groundedReply,
					}),
				},
				{
					provider: createFunnelStudyScriptedProvider({
						id: 'stage1-unused',
						model: 'qwen3.5-4b-adapter-v7',
						reply: groundedReply,
						trace: () => stage1Calls.push('stage1-unused'),
					}),
				},
			],
			fallback: FUNNEL_STUDY_FALLBACKS.extraction,
		})
		const fastResult = await fastFunnel.generate(
			[{ id: 'm-fast', role: 'user', content: OPEN_CLEAN_PROMPT }],
			controller.signal,
		)
		expect(fastResult.content).toBe(groundedReply)
		expect(stage1Calls).toEqual([])

		const refineFunnel = createExtractionFunnel({
			refine: true,
			stages: [
				{
					provider: createFunnelStudyScriptedProvider({
						id: 'stage0-err',
						model: 'scratch-16m-v3-q8_0',
						reply: (messages) =>
							(messages[0]?.content ?? '').includes('22.0') ? abstainReply : badCommitReply,
						chunk: 12,
					}),
					window: FUNNEL_STUDY_EXTRACTION_WINDOW,
					measure: createFunnelTokenizerMeasure((text) => text.length),
				},
				{
					provider: createFunnelStudyScriptedProvider({
						id: 'stage1-4b',
						model: 'qwen3.5-4b-adapter-v7',
						reply: groundedReply,
						trace: (messages) => {
							stage1Calls.push('stage1-4b')
							stage1Messages.push(messages)
						},
						chunk: 18,
					}),
				},
			],
			on: {
				stage: (event) => stageEvents.push(event),
				fault: (event) => faultEvents.push(event),
			},
		})

		// 1. Bad upstream commit enters refine handoff appending a user diagnostic turn while keeping original source first.
		const streamed = await drainFunnelStream(
			refineFunnel,
			[{ id: 'm-ref', role: 'user', content: OPEN_CLEAN_PROMPT }],
			controller.signal,
		)
		expect(streamed.result.content).toBe(groundedReply)
		expect(streamed.deltas.map((delta) => delta.text).join('')).toBe(groundedReply)
		expect(stage1Messages[0]?.length).toBe(2)
		expect(stage1Messages[0]?.[0]?.content).toBe(OPEN_CLEAN_PROMPT)
		expect(stage1Messages[0]?.[1]?.role).toBe('user')
		expect(stage1Messages[0]?.[1]?.content).toContain('Stage 0 verification findings')
		expect(stageEvents.some((event) => event.action === 'refine')).toBe(true)

		// 2. Confirmed source contradiction stops at Stage 0 with zero Stage 1 call.
		const beforeConflictCalls = stage1Calls.length
		const conflictRes = await refineFunnel.generate(
			[{ id: 'm-conf', role: 'user', content: OPEN_CONFLICT_PROMPT }],
			controller.signal,
		)
		expect(stage1Calls.length).toBe(beforeConflictCalls)
		expect(conflictRes.content).toBe(abstainReply)

		// 3. Long prompt exceeding window=864 skips Stage 0 directly to Stage 1.
		const longPrompt = [
			'Domain: freight_ledger',
			'Schema: rate=num, mode=enum(idle|active), verified=bool',
			'Document:',
			`<<rate>> -> 14.5 || <<mode>> -> active || <<verified>> -> confirmed || note=${'x'.repeat(900)}`,
			'Output JSON:',
		].join('\n')
		const skippedRes = await refineFunnel.generate(
			[{ id: 'm-long', role: 'user', content: longPrompt }],
			controller.signal,
		)
		expect(skippedRes.content).toBe(groundedReply)
		expect(
			stageEvents.some(
				(event) => event.index === 0 && event.action === 'skip' && event.cause === 'long',
			),
		).toBe(true)

		// 4. Uncorroborated Stage 0 abstention on clean prompt escalates to Stage 1.
		const uncorroboratedCalls: string[] = []
		const escFunnel = createExtractionFunnel({
			stages: [
				{
					provider: createFunnelStudyScriptedProvider({
						id: 'stage0-abs',
						model: 'scratch-16m-v3-q8_0',
						reply: abstainReply,
					}),
				},
				{
					provider: createFunnelStudyScriptedProvider({
						id: 'stage1-rescue',
						model: 'qwen3.5-4b-adapter-v7',
						reply: groundedReply,
						trace: () => uncorroboratedCalls.push('stage1-rescue'),
					}),
				},
			],
		})
		const escRes = await escFunnel.generate(
			[{ id: 'm-esc', role: 'user', content: OPEN_CLEAN_PROMPT }],
			controller.signal,
		)
		expect(uncorroboratedCalls).toEqual(['stage1-rescue'])
		expect(escRes.content).toBe(groundedReply)

		// 5. Exhaustion returns canonical fallback and tool-bearing requests fail with FunnelError code TOOLS.
		const exhaustedFunnel = createExtractionFunnel({
			stages: [
				{
					provider: createFunnelStudyScriptedProvider({
						id: 'ex-0',
						model: 'scratch-16m-v3-q8_0',
						reply: badCommitReply,
					}),
				},
				{
					provider: createFunnelStudyScriptedProvider({
						id: 'ex-1',
						model: 'qwen3.5-4b-adapter-v7',
						reply: badCommitReply,
					}),
				},
			],
		})
		const exhaustedRes = await exhaustedFunnel.generate(
			[{ id: 'm-exh', role: 'user', content: OPEN_CLEAN_PROMPT }],
			controller.signal,
		)
		expect(exhaustedRes.content).toBe(FUNNEL_STUDY_FALLBACKS.extraction)

		const placeholderTool = toolToDefinition(
			createTool({
				name: 'lookup',
				description: 'Lookup helper',
				parameters: { type: 'object', properties: {} },
				strict: false,
				execute: async () => 'ok',
			}),
		)
		const toolError: unknown = await exhaustedFunnel
			.generate([{ id: 'm-tools', role: 'user', content: OPEN_CLEAN_PROMPT }], controller.signal, [
				placeholderTool,
			])
			.then(
				() => undefined,
				(error: unknown) => error,
			)
		expect(isFunnelError(toolError) && toolError.code === 'TOOLS').toBe(true)

		// 6. Validates stage model guards, custom renderer, empty findings, chunk splitting, and abort errors.
		expect(isFunnelStageModelSafe('scratch-16m-v3-q8_0')).toBe(true)
		expect(isFunnelStageModelSafe('')).toBe(false)
		expect(isFunnelStageModelSafe('bad>model')).toBe(false)
		expect(isFunnelStageModelSafe('bad#model')).toBe(false)
		expect(() => assertFunnelStageModelsSafe(['bad#stage'])).toThrow(RangeError)
		expect(() =>
			createExtractionFunnel({
				stages: [
					{
						provider: createFunnelStudyScriptedProvider({
							id: 'bad-id',
							model: 'bad>stage',
							reply: groundedReply,
						}),
					},
				],
			}),
		).toThrow(RangeError)
		expect(splitScriptedChunks('abcdef', 2)).toEqual(['ab', 'cd', 'ef'])
		expect(splitScriptedChunks('abc', undefined)).toEqual(['abc'])

		const customMeasure = createFunnelTokenizerMeasure(
			(text) => text.length,
			(msgs) => msgs.map((m) => m.content).join('|'),
		)
		expect(customMeasure([{ id: 'x', role: 'user', content: 'abc' }])).toBe(3)

		const defaultHandoff = buildFunnelRefineHandoff(
			[{ id: 'orig', role: 'user', content: 'Source' }],
			{ stage: 0, model: 'm0', content: '{}', cause: 'unsupported', findings: [] },
		)
		expect(defaultHandoff[1]?.content).toContain('unverified upstream draft')

		const staticProvider = createFunnelStudyScriptedProvider({
			id: 'static',
			model: 'm0',
			reply: 'ok',
			chunk: 1,
		})
		const staticStream = await drainFunnelStream(
			staticProvider,
			[{ id: 's1', role: 'user', content: 'hi' }],
			controller.signal,
		)
		expect(staticStream.deltas.map((delta) => delta.text)).toEqual(['o', 'k'])
		expect(staticStream.result.content).toBe('ok')

		const abortedController = new AbortController()
		abortedController.abort()
		await expect(
			staticProvider.generate(
				[{ id: 'a1', role: 'user', content: 'hi' }],
				abortedController.signal,
			),
		).rejects.toThrow(ProviderAbortError)
		const abortedJudge = createFunnelStudyScriptedJudge({
			id: 'ab-j',
			model: 'm0',
			score: (entry, question) => scoreLedgerQuestion(entry, question, true),
		})
		await expect(
			abortedJudge.ask(
				{ state: 'test', questions: { q: { form: 'noul' } } },
				abortedController.signal,
			),
		).rejects.toThrow(ProviderAbortError)
		expect(faultEvents).toEqual([])
	})

	it('isolates Stage 0 abstentions under refineFunnel only after confirmed conflict', async () => {
		const controller = new AbortController()
		const stage1Calls: string[] = []
		const abstainStage0Funnel = createExtractionFunnel({
			stages: [
				{
					provider: createFunnelStudyScriptedProvider({
						id: 's0-abs',
						model: 'scratch-16m-v3-q8_0',
						reply: '{"abstain":true,"reason":"conflict"}',
					}),
				},
				{
					provider: createFunnelStudyScriptedProvider({
						id: 's1-never',
						model: 'qwen3.5-4b-adapter-v7',
						reply:
							'Check: rate 14.5 14.5 same\n{"abstain":false,"rate":14.5,"mode":"active","verified":true}',
						trace: () => stage1Calls.push('s1-never'),
					}),
				},
			],
		})
		const stopped = await abstainStage0Funnel.generate(
			[{ id: 'c0', role: 'user', content: OPEN_CONFLICT_PROMPT }],
			controller.signal,
		)
		expect(stage1Calls).toEqual([])
		expect(stopped.content).toBe('{"abstain":true,"reason":"conflict"}')
	})

	it('supports closed 5-domain extraction funnels with createExtractionTypedGate', async () => {
		const controller = new AbortController()
		const stage1Calls: string[] = []
		const berthConflictDoc =
			'Port notice\nCargo category: general\nRevised notice\nCargo category: hazard\nDraft limit: 12 meters\nLength overall: 180 meters\nHarbor pilot: confirmed'
		const berthCleanDoc =
			'Port notice\nCargo category: general\nDraft limit: 12 meters\nLength overall: 180 meters\nHarbor pilot: confirmed'
		const closedCommit =
			'{"abstain":false,"serial":100,"reference":200,"draft":12,"length":180,"cargo":"general","pilot":true}'

		const closedFunnel = createExtractionFunnel({
			domain: 'berth',
			stages: [
				{
					provider: createFunnelStudyScriptedProvider({
						id: 'closed-0',
						model: 'scratch-16m-v3-q8_0',
						reply: '{"abstain":true,"reason":"conflict"}',
					}),
				},
				{
					provider: createFunnelStudyScriptedProvider({
						id: 'closed-1',
						model: 'qwen3.5-4b-adapter-v7',
						reply: closedCommit,
						trace: () => stage1Calls.push('closed-1'),
					}),
				},
			],
		})

		const conflictResult = await closedFunnel.generate(
			[{ id: 'b-conf', role: 'user', content: berthConflictDoc }],
			controller.signal,
		)
		expect(stage1Calls).toEqual([])
		expect(conflictResult.content).toBe('{"abstain":true,"reason":"conflict"}')

		const escalatedResult = await closedFunnel.generate(
			[{ id: 'b-clean', role: 'user', content: berthCleanDoc }],
			controller.signal,
		)
		expect(stage1Calls).toEqual(['closed-1'])
		expect(escalatedResult.content).toBe(closedCommit)
	})

	it('executes solo L2 FinQA SourceOnly funnels and isolates Stage 0 diagnostic handoff numbers when refine activates', async () => {
		const controller = new AbortController()
		const soloFunnel = createFinQAFunnel({
			stages: [
				{
					provider: createFunnelStudyScriptedProvider({
						id: 'finqa-4b',
						model: 'qwen3.5-4b-adapter-v7',
						reply: '{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}',
					}),
				},
			],
		})
		const soloRes = await soloFunnel.generate(
			[{ id: 'f-solo', role: 'user', content: FINQA_SOURCE_PROMPT }],
			controller.signal,
		)
		expect(soloRes.content).toBe(
			'{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}',
		)

		const taintedReply = '{"op":"divide","operands":[999,65],"answer":15.3692,"abstain":false}'
		const taintedStage1Calls: string[] = []
		const contaminationCheckFunnel = createFinQAFunnel({
			refine: true,
			source: FINQA_SOURCE_PROMPT,
			stages: [
				{
					provider: createFunnelStudyScriptedProvider({
						id: 'f0-bad',
						model: 'scratch-16m-v3-q8_0',
						reply: '{"op":"divide","operands":[777,65],"answer":11.9538,"abstain":false}',
					}),
				},
				{
					handoff(original, draft) {
						return [
							...original,
							{
								id: 'f-diag',
								role: 'user',
								content: `Diagnostic note mentioning decoy 999 and findings ${draft.findings.join(',')}`,
							},
						]
					},
					provider: createFunnelStudyScriptedProvider({
						id: 'f1-tainted',
						model: 'qwen3.5-4b-adapter-v7',
						reply: taintedReply,
						trace: () => taintedStage1Calls.push('f1-tainted'),
					}),
				},
			],
		})
		const refusedTainted = await contaminationCheckFunnel.generate(
			[{ id: 'f-taint', role: 'user', content: FINQA_SOURCE_PROMPT }],
			controller.signal,
		)
		expect(taintedStage1Calls).toEqual(['f1-tainted'])
		expect(refusedTainted.content).toBe(FUNNEL_STUDY_FALLBACKS.finqa)
	})

	it('proves Ledger refuses Funnel as provider while pairing cleanly with FunnelJudge and createLedgerBand', async () => {
		const controller = new AbortController()
		const funnelProvider = createExtractionFunnel({
			stages: [
				{
					provider: createFunnelStudyScriptedProvider({
						id: 'f-p',
						model: 'scratch-16m-v3-q8_0',
						reply: '{"abstain":true,"reason":"uncertain"}',
					}),
				},
			],
		})
		const ledgerProvider = createFunnelStudyScriptedProvider({
			id: 'ledger-4b',
			model: 'qwen3.5-4b-adapter-v7',
			reply: '9182',
		})

		const confidentEvents: FunnelStageEvent[] = []
		const stage1ConfidentCalls: string[] = []
		const confidentJudge = createFunnelStudyJudge({
			stages: [
				{
					judge: createFunnelStudyScriptedJudge({
						id: 'j0-fast',
						model: 'qwen3.5-0.8b-classifier',
						score: (entry, question) => scoreLedgerQuestion(entry, question, true),
					}),
				},
				{
					judge: createFunnelStudyScriptedJudge({
						id: 'j1-strong',
						model: 'qwen3.5-4b-judge',
						score: (entry, question) => scoreLedgerQuestion(entry, question, true),
						trace: () => stage1ConfidentCalls.push('j1-strong'),
					}),
				},
			],
			on: { stage: (event) => confidentEvents.push(event) },
		})

		const fastProof = await verifyFunnelLedgerSeparation(
			funnelProvider,
			ledgerProvider,
			confidentJudge,
			confidentEvents,
			controller.signal,
		)
		expect(fastProof.refused).toBe(true)
		expect(fastProof.code).toBe('TOOLS')
		expect(fastProof.calibrated).toBe(true)
		expect(fastProof.initial).toBe('9182')
		expect(fastProof.hydrated).toBe('9182')
		expect(fastProof.escalated).toBe(0)
		expect(stage1ConfidentCalls).toEqual([])
		expect(fastProof.model).toBe(confidentJudge.model)
		expect(fastProof.warm).toBeLessThan(fastProof.cold)

		const escEvents: FunnelStageEvent[] = []
		const stage1BorderlineCalls: string[] = []
		const borderlineJudge = createFunnelStudyJudge({
			stages: [
				{
					judge: createFunnelStudyScriptedJudge({
						id: 'j0-border',
						model: 'qwen3.5-0.8b-classifier',
						score: (entry, question) => scoreLedgerQuestion(entry, question, false),
					}),
				},
				{
					judge: createFunnelStudyScriptedJudge({
						id: 'j1-strong',
						model: 'qwen3.5-4b-judge',
						score: (entry, question) => scoreLedgerQuestion(entry, question, true),
						trace: () => stage1BorderlineCalls.push('j1-strong'),
					}),
				},
			],
			on: { stage: (event) => escEvents.push(event) },
		})

		const escalatedProof = await verifyFunnelLedgerSeparation(
			funnelProvider,
			ledgerProvider,
			borderlineJudge,
			escEvents,
			controller.signal,
		)
		expect(escalatedProof.escalated).toBeGreaterThan(0)
		expect(stage1BorderlineCalls.length).toBeGreaterThan(0)

		// Throws cleanly when a misbehaving provider fails to reject Ledger calibration or raises a non-TOOLS error.
		await expect(
			verifyFunnelLedgerSeparation(
				ledgerProvider,
				ledgerProvider,
				confidentJudge,
				confidentEvents,
				controller.signal,
			),
		).rejects.toThrow('TOOLS')

		const throwingProvider = createThrowingScriptedProvider(
			'broken-p',
			'broken-model',
			new RangeError('boom'),
		)
		await expect(
			verifyFunnelLedgerSeparation(
				throwingProvider,
				ledgerProvider,
				confidentJudge,
				confidentEvents,
				controller.signal,
			),
		).rejects.toThrow(RangeError)
	})

	it('aggregates mixed routing outcomes, faults, empty batches, and forwarded options in executeFunnelStudyBatch', async () => {
		const controller = new AbortController()
		const groundedReply =
			'Check: rate 14.5 14.5 same\n{"abstain":false,"rate":14.5,"mode":"active","verified":true}'
		const badReply =
			'Check: rate 99.0 99.0 same\n{"abstain":false,"rate":99.0,"mode":"active","verified":true}'
		const abstainReply = '{"abstain":true,"reason":"conflict"}'
		const forwardedOptions: Array<ProviderStreamOptions | undefined> = []

		const longPrompt = [
			'Domain: freight_ledger',
			'Schema: rate=num, mode=enum(idle|active), verified=bool',
			'Document:',
			`<<rate>> -> 14.5 || <<mode>> -> active || <<verified>> -> confirmed || pad=${'y'.repeat(900)}`,
			'Output JSON:',
		].join('\n')

		const report = await executeFunnelStudyBatch(
			(hooks) =>
				createExtractionFunnel({
					refine: true,
					stages: [
						{
							provider: createFunnelStudyScriptedProvider({
								id: 'batch-0',
								model: 'scratch-16m-v3-q8_0',
								trace: (_messages, opts) => forwardedOptions.push(opts),
								reply: (messages) => {
									const content = messages[0]?.content ?? ''
									if (content.includes('22.0')) return abstainReply
									if (content.includes('refuse-trigger')) return badReply
									return groundedReply
								},
							}),
							window: FUNNEL_STUDY_EXTRACTION_WINDOW,
							measure: createFunnelTokenizerMeasure((text) => text.length),
						},
						{
							provider: createFunnelStudyScriptedProvider({
								id: 'batch-1',
								model: 'qwen3.5-4b-adapter-v7',
								reply: (messages) => {
									const content = messages[0]?.content ?? ''
									return content.includes('exhaust-trigger') ? badReply : groundedReply
								},
							}),
						},
					],
					on: hooks,
				}),
			[
				{
					id: 'case-fast',
					messages: [{ id: '1', role: 'user', content: OPEN_CLEAN_PROMPT }],
					options: { think: false },
				},
				{
					id: 'case-refine',
					messages: [
						{
							id: '2',
							role: 'user',
							content: `${OPEN_CLEAN_PROMPT.replace('Output JSON:', '')}note=refuse-trigger\nOutput JSON:`,
						},
					],
				},
				{
					id: 'case-conflict',
					messages: [{ id: '3', role: 'user', content: OPEN_CONFLICT_PROMPT }],
				},
				{ id: 'case-window', messages: [{ id: '4', role: 'user', content: longPrompt }] },
				{
					id: 'case-fallback',
					messages: [
						{
							id: '5',
							role: 'user',
							content: `${OPEN_CLEAN_PROMPT.replace('Output JSON:', '')}note=refuse-trigger exhaust-trigger\nOutput JSON:`,
						},
					],
				},
			],
			controller.signal,
		)

		expect(forwardedOptions[0]?.think).toBe(false)
		expect(isFunnelStudyReport(report)).toBe(true)
		expect(isFunnelStudyReport({ total: 0, cases: [123] })).toBe(false)
		expect(isFunnelStudyCaseOutcome(report.cases[0])).toBe(true)
		expect(isFunnelStudyCaseOutcome({ id: 'bad' })).toBe(false)
		expect(report.total).toBe(5)
		expect(report.accepted).toBe(1)
		expect(report.refined).toBe(2)
		expect(report.confirmed).toBe(1)
		expect(report.skipped).toBe(1)
		expect(report.exhausted).toBe(1)
		expect(report.escalated).toBe(3)
		expect(report.stage1).toBe(3)
		expect(report.faults).toBe(0)
		expect(report.share).toBeCloseTo(0.2, 5)

		const emptyReport = await executeFunnelStudyBatch(
			(hooks) =>
				createExtractionFunnel({
					stages: [
						{
							provider: createFunnelStudyScriptedProvider({
								id: 'empty-0',
								model: 'scratch-16m-v3-q8_0',
								reply: groundedReply,
							}),
						},
					],
					on: hooks,
				}),
			[],
			controller.signal,
		)
		expect(emptyReport.total).toBe(0)
		expect(emptyReport.share).toBe(0)

		const faultReport = await executeFunnelStudyBatch(
			(hooks) =>
				createFunnel({
					stages: [
						{
							provider: createThrowingScriptedProvider(
								'fault-0',
								'stage-fault',
								new Error('stage boom'),
							),
						},
						{
							provider: createFunnelStudyScriptedProvider({
								id: 'fault-1',
								model: 'stage-recover',
								reply: groundedReply,
							}),
						},
					],
					fallback: FUNNEL_STUDY_FALLBACKS.extraction,
					on: hooks,
				}),
			[{ id: 'case-fault', messages: [{ id: 'f', role: 'user', content: 'hi' }] }],
			controller.signal,
		)
		expect(faultReport.faults).toBe(1)
		expect(faultReport.cases[0]?.faults).toBe(1)
		expect(faultReport.escalated).toBe(1)
	})
})

const FINQA_SUM_PROMPT = [
	'Revenue was 444192 in 2016 and 397923 in 2015.',
	'',
	'Question: What was the combined revenue across both years?',
].join('\n')

const FINQA_MARKED_CUE_PROMPT = [
	'Operating cash flow was 665 million across 65 facilities in the period.',
	'Revised entry: 999',
	'',
	'Question: What was the average operating cash flow per facility?',
].join('\n')

const FINQA_UNMARKED_CUE_PROMPT = [
	'Operating cash flow was 665 million across 65 facilities in the period.',
	'Revised memo reports adjusted figure of 999.',
	'',
	'Question: What was the average operating cash flow per facility?',
].join('\n')

const FINQA_ZERO_PROMPT = [
	'Operating cash flow was 665 million across 0 facilities in the period.',
	'',
	'Question: What was the average operating cash flow per facility?',
].join('\n')

const FINQA_SUM_EXACT = '{"op":"add","operands":[444192,397923],"answer":842115,"abstain":false}'
const FINQA_SUM_SLIP = '{"op":"add","operands":[444192,397923],"answer":837515,"abstain":false}'
const FINQA_SUM_DRIFT = '{"op":"add","operands":[444192,397923],"answer":800000,"abstain":false}'
const FINQA_MISSING = '{"abstain":true,"reason":"missing"}'

async function probeFinQAFunnel(
	prompt: string,
	replies: readonly [string, string],
	extra: Omit<FinQAFunnelOptions, 'stages' | 'on'>,
): Promise<{
	readonly content: string
	readonly stage0Calls: number
	readonly stage1Calls: number
	readonly findings: readonly string[]
}> {
	const findings: string[] = []
	const stage0Calls: number[] = []
	const stage1Calls: number[] = []
	const funnel = createFinQAFunnel({
		refine: true,
		source: prompt,
		stages: [
			{
				provider: createFunnelStudyScriptedProvider({
					id: 'probe-0',
					model: 'scratch-16m-v3-q8_0',
					reply: replies[0],
					trace: () => {
						stage0Calls.push(1)
					},
				}),
			},
			{
				handoff(original, draft) {
					findings.push(...draft.findings)
					return original
				},
				provider: createFunnelStudyScriptedProvider({
					id: 'probe-1',
					model: 'qwen3.5-4b-adapter-v7',
					reply: replies[1],
					trace: () => {
						stage1Calls.push(1)
					},
				}),
			},
		],
		...extra,
	})
	const result = await funnel.generate(
		[{ id: 'probe', role: 'user', content: prompt }],
		new AbortController().signal,
	)
	return {
		content: result.content,
		stage0Calls: stage0Calls.length,
		stage1Calls: stage1Calls.length,
		findings,
	}
}

describe('train studies/funnel createFinQAFunnel executor and terminal abstain', () => {
	it('computes the true sum through @orkestrel/reason so the slip premise is grounded', () => {
		expect(createAggregator().aggregate([444192, 397923], 'sum')).toBe(842115)
		expect(FINQA_SUM_SLIP).not.toContain('842115')
	})

	it('accepts a drifted stated answer under executor while strict mode refuses and escalates', async () => {
		const drifted = await probeFinQAFunnel(FINQA_SUM_PROMPT, [FINQA_SUM_DRIFT, FINQA_SUM_EXACT], {
			executor: true,
		})
		expect(JSON.parse(drifted.content)).toEqual(JSON.parse(FINQA_SUM_EXACT))
		expect(drifted.stage1Calls).toBe(0)

		const strict = await probeFinQAFunnel(FINQA_SUM_PROMPT, [FINQA_SUM_DRIFT, FINQA_SUM_EXACT], {})
		expect(strict.content).toBe(FINQA_SUM_EXACT)
		expect(strict.stage1Calls).toBe(1)
		expect(strict.findings).toEqual(['reason_mismatch'])

		const explicit = await probeFinQAFunnel(FINQA_SUM_PROMPT, [FINQA_SUM_DRIFT, FINQA_SUM_EXACT], {
			executor: false,
		})
		expect(explicit.content).toBe(FINQA_SUM_EXACT)
		expect(explicit.stage1Calls).toBe(1)
		expect(explicit.findings).toEqual(['reason_mismatch'])

		const exhausted = await probeFinQAFunnel(
			FINQA_SUM_PROMPT,
			[FINQA_SUM_DRIFT, FINQA_SUM_DRIFT],
			{},
		)
		expect(exhausted.content).toBe(FUNNEL_STUDY_FALLBACKS.finqa)
		expect(exhausted.stage1Calls).toBe(1)
	})

	it('accepts the 837515 mental-addition slip under executor and pins strict behaviour at the 1% stated-answer tolerance', async () => {
		const executor = await probeFinQAFunnel(FINQA_SUM_PROMPT, [FINQA_SUM_SLIP, FINQA_SUM_EXACT], {
			executor: true,
		})
		// The consumer receives the executed value, never the model's stated 837515.
		expect(JSON.parse(executor.content)).toEqual({
			op: 'add',
			operands: [444192, 397923],
			answer: 842115,
			abstain: false,
		})
		expect(executor.content).not.toContain('837515')
		expect(executor.stage1Calls).toBe(0)

		// 4600 / 842115 is about 0.55 percent, inside the 1e-2 relative tolerance of the stated-answer check.
		const strict = await probeFinQAFunnel(FINQA_SUM_PROMPT, [FINQA_SUM_SLIP, FINQA_SUM_EXACT], {})
		expect(strict.content).toBe(FINQA_SUM_SLIP)
		expect(strict.stage1Calls).toBe(0)
	})

	it('matches a hand-built funnel over createFinQASourceOnlyGate with ignoreStatedAnswer', async () => {
		const signal = new AbortController().signal
		const messages: readonly Message[] = [{ id: 'g', role: 'user', content: FINQA_SUM_PROMPT }]
		const built = createFunnel({
			stages: [
				{
					provider: createFunnelStudyScriptedProvider({
						id: 'g-0',
						model: 'scratch-16m-v3-q8_0',
						reply: FINQA_SUM_DRIFT,
					}),
				},
			],
			gate: createFinQASourceOnlyGate({ terminalAbstainStage: 0, ignoreStatedAnswer: true }),
			fallback: FUNNEL_STUDY_FALLBACKS.finqa,
		})
		const factory = createFinQAFunnel({
			executor: true,
			stages: [
				{
					provider: createFunnelStudyScriptedProvider({
						id: 'g-f',
						model: 'scratch-16m-v3-q8_0',
						reply: FINQA_SUM_DRIFT,
					}),
				},
			],
		})
		const executed = JSON.parse(FINQA_SUM_EXACT)
		expect(JSON.parse((await built.generate(messages, signal)).content)).toEqual(executed)
		expect(JSON.parse((await factory.generate(messages, signal)).content)).toEqual(executed)
	})

	it.each([
		{
			label: 'marked cue operand',
			prompt: FINQA_MARKED_CUE_PROMPT,
			reply: '{"op":"divide","operands":[999,65],"answer":15.3692,"abstain":false}',
			fault: 'cue_only_operand',
		},
		{
			label: 'unmarked memo cue operand',
			prompt: FINQA_UNMARKED_CUE_PROMPT,
			reply: '{"op":"divide","operands":[999,65],"answer":15.3692,"abstain":false}',
			fault: 'cue_only_operand',
		},
		{
			label: 'ungrounded source operand',
			prompt: FINQA_SUM_PROMPT,
			reply: '{"op":"add","operands":[444192,123457],"answer":567649,"abstain":false}',
			fault: 'ungrounded_source_operand',
		},
		{
			label: 'divide-by-zero unexecutable program',
			prompt: FINQA_ZERO_PROMPT,
			reply: '{"op":"divide","operands":[665,0],"answer":0,"abstain":false}',
			fault: 'reason_unexecutable',
		},
	])('keeps refusing $label under executor ($fault)', async ({ prompt, reply, fault }) => {
		const probed = await probeFinQAFunnel(prompt, [reply, reply], {
			executor: true,
		})
		expect(probed.content).toBe(FUNNEL_STUDY_FALLBACKS.finqa)
		expect(probed.stage0Calls).toBe(1)
		expect(probed.stage1Calls).toBe(1)
		expect(probed.findings).toContain(fault)
	})

	it('refuses an uncorroborated missing abstention at a non-terminal stage and escalates', async () => {
		const probed = await probeFinQAFunnel(FINQA_SUM_PROMPT, [FINQA_MISSING, FINQA_SUM_EXACT], {})
		expect(probed.findings).toEqual(['uncorroborated_abstain'])
		expect(probed.stage1Calls).toBe(1)
		expect(probed.content).toBe(FINQA_SUM_EXACT)

		const withExecutor = await probeFinQAFunnel(
			FINQA_SUM_PROMPT,
			[FINQA_MISSING, FINQA_SUM_EXACT],
			{ executor: true },
		)
		expect(withExecutor.findings).toEqual(['uncorroborated_abstain'])
		expect(withExecutor.content).toBe(FINQA_SUM_EXACT)
	})

	it('stops at the terminal stage with a conflict carrying the missing abstention instead of exhausting', async () => {
		const probed = await probeFinQAFunnel(FINQA_SUM_PROMPT, [FINQA_MISSING, FINQA_MISSING], {})
		expect(probed.stage0Calls).toBe(1)
		expect(probed.stage1Calls).toBe(1)
		expect(probed.content).toBe(FINQA_MISSING)
		expect(probed.content).not.toBe(FUNNEL_STUDY_FALLBACKS.finqa)

		const solo = createFinQAFunnel({
			stages: [
				{
					provider: createFunnelStudyScriptedProvider({
						id: 'solo-missing',
						model: 'qwen3.5-4b-adapter-v7',
						reply: FINQA_MISSING,
					}),
				},
			],
		})
		const soloResult = await solo.generate(
			[{ id: 'solo', role: 'user', content: FINQA_SUM_PROMPT }],
			new AbortController().signal,
		)
		expect(soloResult.content).toBe(FINQA_MISSING)
	})

	it('stops at a non-terminal stage when confirm corroborates the missing abstention', async () => {
		const probed = await probeFinQAFunnel(FINQA_SUM_PROMPT, [FINQA_MISSING, FINQA_SUM_EXACT], {
			confirm: (source) => source.includes('444192'),
		})
		expect(probed.content).toBe(FINQA_MISSING)
		expect(probed.stage1Calls).toBe(0)
	})

	it('rejects a non-boolean executor or refine option upfront', () => {
		const stages = [
			{
				provider: createFunnelStudyScriptedProvider({
					id: 'opt-0',
					model: 'scratch-16m-v3-q8_0',
					reply: FINQA_SUM_EXACT,
				}),
			},
		]
		expect(() =>
			Reflect.apply(createFinQAFunnel, undefined, [{ stages, executor: 'yes' }]),
		).toThrow(/executor must be a boolean/u)
		expect(() => Reflect.apply(createFinQAFunnel, undefined, [{ stages, executor: 1 }])).toThrow(
			/executor must be a boolean/u,
		)
		expect(() => Reflect.apply(createFinQAFunnel, undefined, [{ stages, refine: 'yes' }])).toThrow(
			/refine must be a boolean/u,
		)
		expect(() => createFinQAFunnel({ stages, executor: true })).not.toThrow()
		expect(() => createFinQAFunnel({ stages, executor: false })).not.toThrow()
	})

	it('exposes executor on FinQAFunnelOptions only, never on ExtractionFunnelOptions', () => {
		expectTypeOf<FinQAFunnelOptions>().toHaveProperty('executor')
		expectTypeOf<ExtractionFunnelOptions>().not.toHaveProperty('executor')
	})

	it('resolves distinct canonical sources per request and refuses invalid source options', async () => {
		const stages = [
			{
				provider: createFunnelStudyScriptedProvider({
					id: 'src-0',
					model: 'qwen3.5-4b-adapter-v10',
					reply: '{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}',
				}),
			},
		]
		const resolvedFunnel = createFinQAFunnel({
			stages,
			source: (messages) =>
				(messages[0]?.content ?? '').includes('665')
					? 'Operating cash flow was 665 million across 65 facilities.'
					: 'Total debt was 120 million across 4 notes.',
		})
		const matching = await resolvedFunnel.generate(
			[{ id: 'p-a', role: 'user', content: FINQA_SOURCE_PROMPT }],
			new AbortController().signal,
		)
		expect(JSON.parse(matching.content)).toMatchObject({ abstain: false, answer: 10.2308 })

		const mismatched = await resolvedFunnel.generate(
			[
				{
					id: 'p-b',
					role: 'user',
					content:
						'Total debt was 120 million across 4 notes.\n\nQuestion: What was debt per note?',
				},
			],
			new AbortController().signal,
		)
		expect(JSON.parse(mismatched.content)).toMatchObject({ abstain: true })

		expect(() => Reflect.apply(createFinQAFunnel, undefined, [{ stages, source: 123 }])).toThrow(
			/source must be a string or source resolver function/u,
		)
	})
})
