import type {
	FunnelEventMap,
	FunnelHandoffHandler,
	FunnelJudgeMeasureHandler,
	FunnelMeasureHandler,
	FunnelStageEvent,
	FunnelTableInterface,
	JudgeAnswer,
	JudgeEntry,
	JudgeInterface,
	JudgeQuestion,
	JudgeRequest,
	LedgerThreshold,
	Message,
	ProviderInterface,
	ProviderStreamOptions,
} from '@orkestrel/agent'
import type { BudgetInterface, TokenUsage } from '@orkestrel/budget'
import type { EmitterErrorHandler, EmitterHooks } from '@orkestrel/emitter'
import type { ExtractionDomain, ExtractionTypedGateOptions } from '../extraction/index.ts'
import type { FinQASourceOnlyOptions } from '../finqa/index.ts'

/** Configures one ordered provider stage passed to a study funnel factory. */
export interface FunnelStudyStageSpec {
	/** Supplies the stage provider, whose `model` forbids `>` and `#`. */
	readonly provider: ProviderInterface
	/** Caps prompt tokens in this stage's tokenizer scale; requires `measure` when set. */
	readonly window?: number
	/** Measures prompt tokens before invoking this stage; required when `window` is set. */
	readonly measure?: FunnelMeasureHandler
	/** Overrides the stage transition handoff when `refine` activates. */
	readonly handoff?: FunnelHandoffHandler
	/** Bounds cumulative stage token consumption through `@orkestrel/budget`. */
	readonly budget?: BudgetInterface<TokenUsage>
	/** Overrides the compiled funnel transition table for this stage alone. */
	readonly table?: FunnelTableInterface
}

/** Configures a task-typed L1 structured extraction `Funnel`. */
export interface ExtractionFunnelOptions {
	/** Holds ordered escalation stages from cheapest to strongest (`length >= 1`). */
	readonly stages: readonly FunnelStudyStageSpec[]
	/** Enables opt-in single-hop `refine` handoffs on non-final `refuse` outcomes. Default: `false`. */
	readonly refine?: boolean
	/** Overrides the canonical exhausted-abstention JSON payload. */
	readonly fallback?: string
	/** Sums token usage across visited stages when `true`. Default: `false`. */
	readonly cumulative?: boolean
	/** Bounds whole-funnel execution duration in milliseconds. */
	readonly timeout?: number
	/** Selects the closed 5-domain extraction target when prompts omit open `Schema:` headers. */
	readonly domain?: ExtractionDomain
	/** Supplies external closed-domain source documents checked by `createExtractionTypedGate`. */
	readonly documents?: readonly string[]
	/** Supplies deterministic conflict corroboration for upstream abstentions. */
	readonly confirm?: ExtractionTypedGateOptions['confirmConflict']
	/** Registers initial stage and fault event listeners on the underlying `Funnel`. */
	readonly on?: EmitterHooks<FunnelEventMap>
	/** Receives uncaught errors thrown by registered funnel listeners. */
	readonly error?: EmitterErrorHandler
}

/** Supplies either a static canonical source text or a per-request resolver from conversation messages. */
export type FinQAFunnelSource = string | ((messages: readonly Message[]) => string | undefined)

/** Configures a task-typed L2 FinQA `SourceOnly` `Funnel`. */
export interface FinQAFunnelOptions {
	/** Holds ordered escalation stages from cheapest to strongest (`length >= 1`). */
	readonly stages: readonly FunnelStudyStageSpec[]
	/** Enables opt-in single-hop `refine` handoffs on non-final `refuse` outcomes. Default: `false`. */
	readonly refine?: boolean
	/** Delegates accepted FinQA program arithmetic to `@orkestrel/reason`, ignoring stated-answer drift and delivering the executed `answer`. Default: `false`. */
	readonly executor?: boolean
	/** Overrides the canonical exhausted-abstention JSON payload. */
	readonly fallback?: string
	/** Sums token usage across visited stages when `true`. Default: `false`. */
	readonly cumulative?: boolean
	/** Bounds whole-funnel execution duration in milliseconds. */
	readonly timeout?: number
	/** Pins canonical caller source text or resolves it per request across multi-stage `refine` handoffs. */
	readonly source?: FinQAFunnelSource
	/** Injects a custom numeric scanner forwarded to `verifyFinQASourceOnlyRecord`. */
	readonly numbers?: FinQASourceOnlyOptions['scanTextNumbers']
	/** Supplies deterministic conflict corroboration for upstream abstentions. */
	readonly confirm?: FinQASourceOnlyOptions['confirmConflict']
	/** Registers initial stage and fault event listeners on the underlying `Funnel`. */
	readonly on?: EmitterHooks<FunnelEventMap>
	/** Receives uncaught errors thrown by registered funnel listeners. */
	readonly error?: EmitterErrorHandler
}

/** Configures one ordered judge stage inside `FunnelStudyJudgeOptions`. */
export interface FunnelStudyJudgeStageSpec {
	/** Supplies the stage judge, whose `model` forbids `>` and `#`. */
	readonly judge: JudgeInterface
	/** Caps single-question state and criteria tokens; requires `measure` when set. */
	readonly window?: number
	/** Measures question state tokens before invoking this stage; required when `window` is set. */
	readonly measure?: FunnelJudgeMeasureHandler
	/** Bounds cumulative stage token consumption through `@orkestrel/budget`. */
	readonly budget?: BudgetInterface<TokenUsage>
	/** Overrides the compiled funnel judge transition table for this stage alone. */
	readonly table?: FunnelTableInterface
}

/** Configures a `FunnelJudge` wired with `createLedgerBand` for non-final judge stages. */
export interface FunnelStudyJudgeOptions {
	/** Holds ordered judge escalation stages from fastest to strongest (`length >= 1`). */
	readonly stages: readonly FunnelStudyJudgeStageSpec[]
	/** Supplies per-question threshold cutoffs passed to `createLedgerBand`. */
	readonly thresholds?: LedgerThreshold
	/** Supplies the unconfirmed margin around each threshold cutoff. Default: `0.1`. */
	readonly margin?: number
	/** Bounds whole-funnel judgment duration in milliseconds. */
	readonly timeout?: number
	/** Registers initial stage and fault event listeners on the underlying `FunnelJudge`. */
	readonly on?: EmitterHooks<FunnelEventMap>
	/** Receives uncaught errors thrown by registered judge listeners. */
	readonly error?: EmitterErrorHandler
}

/** Describes one CPU study prompt case executed through `executeFunnelStudyBatch`. */
export interface FunnelStudyCase {
	/** Holds the stable case identifier. */
	readonly id: string
	/** Holds the ordered conversation messages passed to `ProviderInterface.generate`. */
	readonly messages: readonly Message[]
	/** Supplies optional request generation options (for example `schema` or `think`). */
	readonly options?: ProviderStreamOptions
}

/** Records observed escalation, refinement, and outcome state for one executed case. */
export interface FunnelStudyCaseOutcome {
	/** Holds the executed case identifier. */
	readonly id: string
	/** Holds the final candidate or fallback response text returned by `Funnel`. */
	readonly content: string
	/** Lists distinct stage indices recorded for this case. */
	readonly stages: readonly number[]
	/** Holds the stage index that yielded an accepted answer, when present. */
	readonly accepted?: number
	/** Reports whether any stage index above zero participated. */
	readonly escalated: boolean
	/** Reports whether an upstream stage entered a `refine` handoff. */
	readonly refined: boolean
	/** Reports whether a stage skipped because its input exceeded `window`. */
	readonly skipped: boolean
	/** Reports whether a corroborated `conflict` abstained immediately. */
	readonly confirmed: boolean
	/** Reports whether the funnel exhausted stages and returned `fallback`. */
	readonly exhausted: boolean
	/** Counts contained fault events emitted during this case. */
	readonly faults: number
	/** Captures stage trace events emitted during this case. */
	readonly events: readonly FunnelStageEvent[]
}

/** Summarizes aggregate routing and cost behavior across a batch of study funnel cases. */
export interface FunnelStudyReport {
	/** Counts executed cases in the batch. */
	readonly total: number
	/** Counts cases answered directly at stage zero without escalating. */
	readonly accepted: number
	/** Counts cases that visited stage index one or above. */
	readonly escalated: number
	/** Counts cases that exercised an opt-in `refine` handoff. */
	readonly refined: number
	/** Counts cases that bypassed stage zero due to `window` limits. */
	readonly skipped: number
	/** Counts cases terminated early by a confirmed `conflict` abstention. */
	readonly confirmed: number
	/** Counts cases resolved through canonical `fallback` exhaustion. */
	readonly exhausted: number
	/** Counts contained fault events recorded across the batch. */
	readonly faults: number
	/** Holds the share of cases answered at stage zero (`0..1`). */
	readonly share: number
	/** Counts stage events emitted on stage indices strictly above zero. */
	readonly stage1: number
	/** Holds per-case trace summaries in batch order. */
	readonly cases: readonly FunnelStudyCaseOutcome[]
}

/** Reports the proof that `Ledger` refuses `Funnel` as provider while pairing cleanly with `FunnelJudge`. */
export interface FunnelLedgerSeparationProof {
	/** Confirms `Ledger.calibrate` refused `Funnel` when passed as `Ledger` provider. */
	readonly refused: boolean
	/** Holds the machine error code raised by the rejected `Funnel` calibration. */
	readonly code?: string
	/** Confirms the single-model `Ledger` calibrated cleanly against `FunnelJudge`. */
	readonly calibrated: boolean
	/** Holds the reply returned before snapshot hydration. */
	readonly initial: string
	/** Holds the reply returned after hydrating the snapshot into a fresh `Ledger`. */
	readonly hydrated: string
	/** Counts judge stage events recorded during the cold pass. */
	readonly cold: number
	/** Counts additional judge stage events recorded during the warm hydrated pass. */
	readonly warm: number
	/** Counts stage-1 judge escalations recorded across both passes. */
	readonly escalated: number
	/** Holds the composite `JudgeInterface.model` preserved across calibration and hydration. */
	readonly model: string
}

/** Supplies either a constant response string or a prompt-derived scripted reply handler. */
export type FunnelStudyScriptedReply = string | ((messages: readonly Message[]) => string)

/** Configures a deterministic zero-GPU scripted `ProviderInterface` for study proofs. */
export interface FunnelStudyScriptedProviderOptions {
	/** Holds the provider identifier. */
	readonly id: string
	/** Holds the model identifier (forbids `>` and `#`). */
	readonly model: string
	/** Supplies static response text or a message-keyed reply handler. */
	readonly reply: FunnelStudyScriptedReply
	/** Observes each call's ordered messages and options when supplied. */
	readonly trace?: (messages: readonly Message[], options?: ProviderStreamOptions) => void
	/** Reports synthetic token usage per call. Default: `{ prompt: 120, completion: 24, total: 144 }`. */
	readonly usage?: TokenUsage
	/** Splits streamed text into fixed character chunks. Default: unsplit single delta. */
	readonly chunk?: number
}

/** Configures a deterministic zero-GPU scripted `JudgeInterface` for `FunnelJudge` proofs. */
export interface FunnelStudyScriptedJudgeOptions {
	/** Holds the judge identifier. */
	readonly id: string
	/** Holds the judge model identifier (forbids `>` and `#`). */
	readonly model: string
	/** Computes deterministic criterion answers for one state and question. */
	readonly score: (entry: JudgeEntry, question: JudgeQuestion) => JudgeAnswer
	/** Observes each `JudgeInterface.ask` request when supplied. */
	readonly trace?: (request: JudgeRequest) => void
}
