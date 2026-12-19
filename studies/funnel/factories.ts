import type {
	FunnelJudgeStage,
	FunnelMeasureHandler,
	FunnelTableInterface,
	JudgeInterface,
	JudgeRequest,
	JudgeResult,
	Message,
	ProviderInterface,
	ProviderResult,
} from '@orkestrel/agent'
import type {
	ExtractionFunnelOptions,
	FinQAFunnelOptions,
	FinQAFunnelSource,
	FunnelStudyJudgeOptions,
	FunnelStudyScriptedJudgeOptions,
	FunnelStudyScriptedProviderOptions,
} from './types.ts'
import {
	buildProviderResult,
	compileFunnel,
	createFunnel,
	createFunnelJudge,
	createFunnelTable,
	createLedgerBand,
	FUNNEL_ROWS,
	ProviderAbortError,
} from '@orkestrel/agent'
import {
	isBoolean,
	isFunction,
	isSafeInteger,
	isString,
	optionalOption,
	pickDefined,
	resolveOptions,
} from '@orkestrel/contract'
import { createExtractionTypedGate } from '../extraction/index.ts'
import { createFinQASourceOnlyGate } from '../finqa/index.ts'
import {
	FUNNEL_STUDY_FALLBACKS,
	FUNNEL_STUDY_LEDGER_MARGIN,
	FUNNEL_STUDY_LEDGER_THRESHOLDS,
	FUNNEL_STUDY_REFINE_ROWS,
} from './constants.ts'
import {
	assertFunnelStageModelsSafe,
	mapFunnelStudyStages,
	renderFunnelMessagesText,
	splitScriptedChunks,
} from './helpers.ts'

/**
 * Compiles the default escalation table or the study refinement table adding `refine-refuse`.
 *
 * @param refine - If `true`, compiles `FUNNEL_STUDY_REFINE_ROWS`; if `false`, compiles `FUNNEL_ROWS`
 * @returns Compiled `FunnelTableInterface` queried during funnel execution
 * @example
 * ```ts
 * createFunnelStudyTable(true)
 * ```
 */
export function createFunnelStudyTable(refine: boolean): FunnelTableInterface {
	const compiled = compileFunnel(refine ? FUNNEL_STUDY_REFINE_ROWS : FUNNEL_ROWS)
	return createFunnelTable(compiled)
}

/**
 * Creates a stage-native `FunnelMeasureHandler` using the supplied token counter and message renderer.
 *
 * @param countTokens - Tokenizer length function bound to a single stage vocabulary
 * @param render - Optional prompt renderer overriding `renderFunnelMessagesText`
 * @returns Synchronous `FunnelMeasureHandler` invoked before entering a bounded stage
 * @example
 * ```ts
 * createFunnelTokenizerMeasure((text) => text.length)
 * ```
 */
export function createFunnelTokenizerMeasure(
	countTokens: (text: string) => number,
	render?: (messages: readonly Message[]) => string,
): FunnelMeasureHandler {
	const resolved = resolveOptions(
		{ render },
		{
			render: optionalOption(
				(value: unknown): value is (messages: readonly Message[]) => string => isFunction(value),
				{ limit: 'a message rendering function' },
			),
		},
	)
	const formatter = resolved.render ?? renderFunnelMessagesText
	return (messages) => countTokens(formatter(messages))
}

/**
 * Creates the task-typed L1 structured extraction `Funnel` backed by `createExtractionTypedGate`.
 *
 * @param options - Ordered escalation stages, opt-in refinement toggle, closed-domain bindings, and listeners
 * @returns Configured `ProviderInterface` backed by `Funnel`
 * @throws {RangeError} Thrown when any stage provider declares an unsafe `model`
 * @example
 * ```ts
 * createExtractionFunnel({ stages: [{ provider }] })
 * ```
 */
export function createExtractionFunnel(options: ExtractionFunnelOptions): ProviderInterface {
	const refine =
		resolveOptions(
			{ refine: options.refine },
			{ refine: optionalOption(isBoolean, { limit: 'a boolean' }) },
		).refine === true
	const stages = mapFunnelStudyStages(options.stages, refine)
	const gate = createExtractionTypedGate({
		terminalAbstainStage: stages.length - 1,
		...pickDefined({
			domain: options.domain,
			documents: options.documents,
			confirmConflict: options.confirm,
		}),
	})
	return createFunnel({
		stages,
		gate,
		table: createFunnelStudyTable(refine),
		fallback: options.fallback ?? FUNNEL_STUDY_FALLBACKS.extraction,
		...pickDefined({
			cumulative: options.cumulative,
			timeout: options.timeout,
			on: options.on,
			error: options.error,
		}),
	})
}

/**
 * Creates the task-typed L2 FinQA `SourceOnly` `Funnel` backed by `createFinQASourceOnlyGate`.
 *
 * @param options - Ordered escalation stages, opt-in refinement and executor toggles, canonical source pin, and listeners
 * @returns Configured `ProviderInterface` backed by `Funnel`
 * @throws {RangeError} Thrown when any stage provider declares an unsafe `model`
 * @throws {Error} Thrown when `refine` or `executor` is supplied as a non-boolean value
 * @example
 * ```ts
 * createFinQAFunnel({ stages: [{ provider }], executor: true })
 * ```
 */
export function createFinQAFunnel(options: FinQAFunnelOptions): ProviderInterface {
	const resolved = resolveOptions(
		{ refine: options.refine, executor: options.executor, source: options.source },
		{
			refine: optionalOption(isBoolean, { limit: 'a boolean' }),
			executor: optionalOption(isBoolean, { limit: 'a boolean' }),
			source: optionalOption(
				(value): value is FinQAFunnelSource => isString(value) || isFunction(value),
				{ limit: 'a string or source resolver function' },
			),
		},
	)
	const refine = resolved.refine === true
	const stages = mapFunnelStudyStages(options.stages, refine)
	const gate = createFinQASourceOnlyGate({
		terminalAbstainStage: stages.length - 1,
		...pickDefined({
			explicitSourceText: resolved.source,
			scanTextNumbers: options.numbers,
			ignoreStatedAnswer: resolved.executor,
			confirmConflict: options.confirm,
		}),
	})
	return createFunnel({
		stages,
		gate,
		table: createFunnelStudyTable(refine),
		fallback: options.fallback ?? FUNNEL_STUDY_FALLBACKS.finqa,
		...pickDefined({
			cumulative: options.cumulative,
			timeout: options.timeout,
			on: options.on,
			error: options.error,
		}),
	})
}

/**
 * Creates a `FunnelJudge` applying `createLedgerBand` to every non-final judge stage.
 *
 * @param options - Ordered judge stages, filing thresholds, margin width, deadline, and listeners
 * @returns Configured `JudgeInterface` backed by `FunnelJudge`
 * @throws {RangeError} Thrown when any judge declares an unsafe `model`
 * @example
 * ```ts
 * createFunnelStudyJudge({ stages: [{ judge }] })
 * ```
 */
export function createFunnelStudyJudge(options: FunnelStudyJudgeOptions): JudgeInterface {
	assertFunnelStageModelsSafe(options.stages.map((stage) => stage.judge.model))
	const band = createLedgerBand({
		thresholds: options.thresholds ?? FUNNEL_STUDY_LEDGER_THRESHOLDS,
		margin: options.margin ?? FUNNEL_STUDY_LEDGER_MARGIN,
	})
	const stages: readonly FunnelJudgeStage[] = options.stages.map(
		(stage, index): FunnelJudgeStage => ({
			judge: stage.judge,
			...pickDefined({
				band: index < options.stages.length - 1 ? band : undefined,
				window: stage.window,
				measure: stage.measure,
				budget: stage.budget,
				table: stage.table,
			}),
		}),
	)
	return createFunnelJudge({
		stages,
		...pickDefined({
			timeout: options.timeout,
			on: options.on,
			error: options.error,
		}),
	})
}

/**
 * Creates a deterministic zero-GPU scripted `ProviderInterface` for study CPU proofs.
 *
 * @param options - Provider identity, safe stage model, scripted reply, token usage, chunk size, and trace callback
 * @returns Deterministic `ProviderInterface` implementing buffered and chunked streaming generation
 * @throws {RangeError} Thrown when `options.model` contains `>` or `#` or is empty
 * @example
 * ```ts
 * createFunnelStudyScriptedProvider({ id: 'p0', model: 'm0', reply: 'ok' })
 * ```
 */
export function createFunnelStudyScriptedProvider(
	options: FunnelStudyScriptedProviderOptions,
): ProviderInterface {
	assertFunnelStageModelsSafe([options.model])
	const resolved = resolveOptions(
		{ chunk: options.chunk },
		{
			chunk: optionalOption(isSafeInteger, { limit: 'a safe integer chunk size' }),
		},
	)
	const usage = options.usage ?? { prompt: 120, completion: 24, total: 144 }

	return {
		id: options.id,
		name: options.id,
		model: options.model,
		replay: 'none',
		async generate(messages, signal, _tools, streamOptions): Promise<ProviderResult> {
			if (signal.aborted) throw new ProviderAbortError({ content: '' })
			options.trace?.(messages, streamOptions)
			const content = isString(options.reply) ? options.reply : options.reply(messages)
			return buildProviderResult(content, '', [], usage, undefined)
		},
		async *stream(messages, signal, _tools, streamOptions) {
			if (signal.aborted) throw new ProviderAbortError({ content: '' })
			options.trace?.(messages, streamOptions)
			const content = isString(options.reply) ? options.reply : options.reply(messages)
			for (const slice of splitScriptedChunks(content, resolved.chunk)) {
				yield { channel: 'content', text: slice }
			}
			return buildProviderResult(content, '', [], usage, undefined)
		},
	}
}

/**
 * Creates a deterministic zero-GPU scripted `JudgeInterface` for `FunnelJudge` CPU proofs.
 *
 * @param options - Judge identity, safe stage model, deterministic criterion scorer, and trace callback
 * @returns Deterministic `JudgeInterface` implementing `ask`
 * @throws {RangeError} Thrown when `options.model` contains `>` or `#` or is empty
 * @example
 * ```ts
 * createFunnelStudyScriptedJudge({ id: 'j0', model: 'm0', score: () => ({ form: 'noul', noul: 0.9 }) })
 * ```
 */
export function createFunnelStudyScriptedJudge(
	options: FunnelStudyScriptedJudgeOptions,
): JudgeInterface {
	assertFunnelStageModelsSafe([options.model])
	return {
		id: options.id,
		name: options.id,
		model: options.model,
		async ask(request: JudgeRequest, signal: AbortSignal): Promise<JudgeResult> {
			if (signal.aborted) throw new ProviderAbortError({ content: '' })
			options.trace?.(request)
			const answers = Object.fromEntries(
				Object.entries(request.questions).map(([key, question]) => [
					key,
					options.score(request.state, question),
				]),
			)
			return { model: options.model, answers }
		},
	}
}
