import type {
	FunnelDraft,
	FunnelEventMap,
	FunnelFaultEvent,
	FunnelStage,
	FunnelStageEvent,
	JudgeInterface,
	LedgerOptions,
	LedgerSnapshot,
	Message,
	ProviderInterface,
} from '@orkestrel/agent'
import type { EmitterHooks } from '@orkestrel/emitter'
import type {
	FunnelLedgerSeparationProof,
	FunnelStudyCase,
	FunnelStudyCaseOutcome,
	FunnelStudyReport,
	FunnelStudyStageSpec,
} from './types.ts'
import { createLedger, isFunnelError, LEDGER_QUESTIONS } from '@orkestrel/agent'
import { pickDefined } from '@orkestrel/contract'
import { randomUUID } from 'node:crypto'
import { FUNNEL_STUDY_LEDGER_THRESHOLDS } from './constants.ts'
import { isFunnelStageModelSafe } from './validators.ts'

/**
 * Validates that every stage model identifier omits `Funnel` composite delimiters `>` and `#`.
 *
 * @param models - Ordered stage model names to inspect
 * @throws {RangeError} Thrown when any model string is empty or contains `>` or `#`
 * @example
 * ```ts
 * assertFunnelStageModelsSafe(['scratch-16m-v3-q8_0', 'qwen3.5-4b-adapter-v7'])
 * ```
 */
export function assertFunnelStageModelsSafe(models: readonly string[]): void {
	for (const model of models) {
		if (!isFunnelStageModelSafe(model)) {
			throw new RangeError(
				`Invalid funnel stage model "${model}": stage model forbids '>' and '#' and cannot be empty.`,
			)
		}
	}
}

/**
 * Splits text into fixed-size string slices when a positive `chunk` bound applies.
 *
 * @param text - Response content to emit across streamed deltas
 * @param chunk - Optional maximum character width per slice
 * @returns Ordered slices covering `text`
 * @example
 * ```ts
 * splitScriptedChunks('abcdef', 2) // ['ab', 'cd', 'ef']
 * ```
 */
export function splitScriptedChunks(text: string, chunk: number | undefined): readonly string[] {
	if (chunk === undefined || chunk <= 0 || chunk >= text.length) return [text]
	const slices: string[] = []
	for (let offset = 0; offset < text.length; offset += chunk) {
		slices.push(text.slice(offset, offset + chunk))
	}
	return slices
}

/**
 * Renders ordered conversation messages into role-prefixed text for tokenizer counting.
 *
 * @param messages - Ordered messages to format
 * @returns Concatenated plain-text prompt representation
 * @example
 * ```ts
 * renderFunnelMessagesText([{ id: '1', role: 'user', content: 'Hi' }]) // 'user:\nHi'
 * ```
 */
export function renderFunnelMessagesText(messages: readonly Message[]): string {
	return messages.map((message) => `${message.role}:\n${message.content}`).join('\n\n')
}

/**
 * Appends one untrusted diagnostic `user` turn describing Stage 0 refusal findings so Stage 1
 * can re-verify against the untouched original source messages (`validateFunnelHandoff` safe).
 *
 * @param original - Original caller message sequence sent to Stage 0
 * @param draft - Sanitized candidate draft and gate findings from the refusing stage
 * @returns New append-only message sequence preserving `original` verbatim at the head
 * @example
 * ```ts
 * buildFunnelRefineHandoff([{ id: '1', role: 'user', content: 'Doc' }], {
 *   stage: 0, model: 'm0', content: '{}', cause: 'unsupported', findings: ['doc_mismatch'],
 * })
 * ```
 */
export function buildFunnelRefineHandoff(
	original: readonly Message[],
	draft: FunnelDraft,
): readonly Message[] {
	const summary =
		draft.findings.length > 0 ? draft.findings.join('; ') : 'unverified upstream draft'
	const nextMessage: Message = {
		id: `handoff-${String(draft.stage)}-${randomUUID()}`,
		role: 'user',
		content: `Stage ${String(draft.stage)} verification findings (${draft.cause}): ${summary}. Re-verify strictly against the original source document.`,
	}
	return [...original, nextMessage]
}

/**
 * Maps study stage specifications onto `FunnelStage` descriptors with optional Stage 1 `refine` handoff.
 *
 * @param stages - Study stage configurations ordered from cheapest to strongest
 * @param refine - If `true`, attaches `buildFunnelRefineHandoff` to stages past index 0 when unset; if `false`, leaves `handoff` omitted unless supplied explicitly
 * @returns Frozen array of `FunnelStage` objects ready for `createFunnel`
 * @throws {RangeError} Thrown when any stage provider declares an unsafe `model`
 * @example
 * ```ts
 * mapFunnelStudyStages([{ provider }], false)
 * ```
 */
export function mapFunnelStudyStages(
	stages: readonly FunnelStudyStageSpec[],
	refine: boolean,
): readonly FunnelStage[] {
	assertFunnelStageModelsSafe(stages.map((stage) => stage.provider.model))
	return stages.map((stage, index): FunnelStage => ({
		provider: stage.provider,
		...pickDefined({
			window: stage.window,
			measure: stage.measure,
			handoff: stage.handoff ?? (refine && index > 0 ? buildFunnelRefineHandoff : undefined),
			budget: stage.budget,
			table: stage.table,
		}),
	}))
}

/**
 * Executes a batch of CPU study cases through one hooked `Funnel` and derives aggregate routing totals.
 *
 * @param createTargetFunnel - Factory receiving study stage/fault hooks and returning a `ProviderInterface`
 * @param items - Ordered study cases to execute sequentially against the hooked funnel
 * @param signal - Abort signal forwarded to each `ProviderInterface.generate` call
 * @returns Frozen `FunnelStudyReport` summarizing per-case and batch escalation behavior
 * @example
 * ```ts
 * await executeFunnelStudyBatch((hooks) => createExtractionFunnel({ stages, on: hooks }), [], signal)
 * ```
 */
export async function executeFunnelStudyBatch(
	createTargetFunnel: (hooks: EmitterHooks<FunnelEventMap>) => ProviderInterface,
	items: readonly FunnelStudyCase[],
	signal: AbortSignal,
): Promise<FunnelStudyReport> {
	const allStages: FunnelStageEvent[] = []
	const allFaults: FunnelFaultEvent[] = []
	const funnel = createTargetFunnel({
		stage: (event) => allStages.push(event),
		fault: (event) => allFaults.push(event),
	})

	const cases: FunnelStudyCaseOutcome[] = []
	for (const item of items) {
		const stageStart = allStages.length
		const faultStart = allFaults.length
		const result = await funnel.generate(item.messages, signal, undefined, item.options)
		const events = allStages.slice(stageStart)
		const caseFaults = allFaults.slice(faultStart)

		const visited = new Set<number>()
		for (const event of events) visited.add(event.index)
		const stages = Array.from(visited).sort((a, b) => a - b)

		const answerEvent = events.find((event) => event.action === 'answer')
		const accepted = answerEvent?.index
		const escalated = events.some((event) => event.index > 0)
		const refined = events.some((event) => event.action === 'refine')
		const skipped = events.some((event) => event.action === 'skip' && event.cause === 'long')
		const confirmed = events.some(
			(event) => event.outcome === 'conflict' && event.action === 'abstain',
		)
		const exhausted =
			answerEvent === undefined && !confirmed && events.some((event) => event.action === 'abstain')

		cases.push(
			Object.freeze({
				id: item.id,
				content: result.content,
				stages: Object.freeze(stages),
				...pickDefined({ accepted }),
				escalated,
				refined,
				skipped,
				confirmed,
				exhausted,
				faults: caseFaults.length,
				events: Object.freeze(events),
			}),
		)
	}

	const total = cases.length
	const accepted = cases.filter((entry) => entry.accepted === 0).length
	const escalated = cases.filter((entry) => entry.escalated).length
	const refined = cases.filter((entry) => entry.refined).length
	const skipped = cases.filter((entry) => entry.skipped).length
	const confirmed = cases.filter((entry) => entry.confirmed).length
	const exhausted = cases.filter((entry) => entry.exhausted).length
	const stage1 = allStages.filter((event) => event.index > 0).length
	return Object.freeze({
		total,
		accepted,
		escalated,
		refined,
		skipped,
		confirmed,
		exhausted,
		faults: allFaults.length,
		share: total === 0 ? 0 : accepted / total,
		stage1,
		cases: Object.freeze(cases),
	})
}

async function captureLedgerToolRefusal(
	funnel: ProviderInterface,
	ledgerOptions: LedgerOptions,
	signal: AbortSignal,
): Promise<Readonly<{ readonly refused: boolean; readonly code?: string }>> {
	const badLedger = createLedger(funnel, ledgerOptions)
	try {
		await badLedger.calibrate(signal)
		return Object.freeze({ refused: false })
	} catch (error) {
		if (isFunnelError(error) && error.code === 'TOOLS') {
			return Object.freeze({ refused: true, code: error.code })
		}
		throw error
	} finally {
		badLedger.destroy()
	}
}

async function executeColdLedgerPass(
	singleProvider: ProviderInterface,
	ledgerOptions: LedgerOptions,
	stageEvents: readonly FunnelStageEvent[],
	signal: AbortSignal,
): Promise<
	Readonly<{
		readonly calibrated: boolean
		readonly initial: string
		readonly cold: number
		readonly snapshot: LedgerSnapshot
	}>
> {
	const firstLedger = createLedger(singleProvider, ledgerOptions)
	try {
		await firstLedger.calibrate(signal)
		firstLedger.conversation.add({ role: 'user', content: 'My delivery code is 4471.' })
		firstLedger.conversation.add({
			role: 'user',
			content: 'Actually my delivery code changed to 9182.',
		})
		const initialReply = await firstLedger.respond(
			'What is my delivery code now? Reply with the number only.',
			signal,
		)
		return Object.freeze({
			calibrated: firstLedger.gauge !== undefined,
			initial: initialReply.content,
			cold: stageEvents.length,
			snapshot: firstLedger.snapshot(),
		})
	} finally {
		firstLedger.destroy()
	}
}

/**
 * Proves the runtime boundary between `Funnel` and `Ledger`:
 * 1. Passing a `Funnel` as `Ledger`'s `provider` fails calibration with a `FunnelError` carrying code `'TOOLS'`.
 * 2. Pairing a tool-capable single-model `Ledger` with `FunnelJudge` calibrates, escalates
 *    borderline judgments, and reuses `snapshot()` state across hydration.
 *
 * @param funnel - Multi-stage toolless `Funnel` tested for `Ledger` refusal
 * @param singleProvider - Single-model tool-capable `ProviderInterface` paired with `Ledger`
 * @param judge - `FunnelJudge` composite wired with `createLedgerBand`
 * @param stageEvents - Captured stage trace array populated by `judge`'s listener
 * @param signal - Abort signal bounding calibration and response calls
 * @returns Frozen proof object recording tool refusal, calibration, replies, and escalations
 * @throws {Error} Thrown when `Ledger.calibrate` unexpectedly succeeds on `funnel` or fails with a non-`'TOOLS'` error
 * @example
 * ```ts
 * await verifyFunnelLedgerSeparation(funnel, singleProvider, judge, stageEvents, signal)
 * ```
 */
export async function verifyFunnelLedgerSeparation(
	funnel: ProviderInterface,
	singleProvider: ProviderInterface,
	judge: JudgeInterface,
	stageEvents: readonly FunnelStageEvent[],
	signal: AbortSignal,
): Promise<FunnelLedgerSeparationProof> {
	const ledgerOptions: LedgerOptions = {
		judge,
		system: 'You are a concise support desk assistant.',
		topics: [{ name: 'orders', criterion: 'Orders, deliveries, refunds, or delivery codes.' }],
		questions: LEDGER_QUESTIONS,
		thresholds: FUNNEL_STUDY_LEDGER_THRESHOLDS,
		capacity: 900,
		predict: 32,
		think: false,
		agent: { limit: 3 },
	}

	const refusal = await captureLedgerToolRefusal(funnel, ledgerOptions, signal)
	if (!refusal.refused) {
		throw new Error(
			'Expected Ledger calibration with Funnel provider to fail with FunnelError code TOOLS.',
		)
	}

	const coldPass = await executeColdLedgerPass(singleProvider, ledgerOptions, stageEvents, signal)
	const warmLedger = createLedger(singleProvider, {
		...ledgerOptions,
		snapshot: coldPass.snapshot,
	})
	try {
		const hydratedReply = await warmLedger.respond('Confirm the current delivery code.', signal)
		const warm = stageEvents.length - coldPass.cold
		const escalated = stageEvents.filter((event) => event.index === 1).length
		return Object.freeze({
			refused: refusal.refused,
			...pickDefined({ code: refusal.code }),
			calibrated: coldPass.calibrated,
			initial: coldPass.initial,
			hydrated: hydratedReply.content,
			cold: coldPass.cold,
			warm,
			escalated,
			model: judge.model,
		})
	} finally {
		warmLedger.destroy()
	}
}
