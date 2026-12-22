import type { CardBucket } from '../eval/types.ts'
import type {
	TABULAR_COMMUTATIVES,
	TABULAR_DIVISIONS,
	TABULAR_FORMS,
	TABULAR_INTENTS,
	TABULAR_INTRINSICS,
	TABULAR_POSITIONAL_OPS,
	TABULAR_REASONS,
	TABULAR_REFUSALS,
	TABULAR_RELATIONS,
	TABULAR_ROUNDINGS,
	TABULAR_SCALES,
} from './constants.ts'

/** Names a value scale of `orkestrel.tabular-program/v1`. */
export type TabularScale = (typeof TABULAR_SCALES)[number]

/** Names what the executor derived a value to be, which fixes the answer scales it admits. */
export type TabularForm = (typeof TABULAR_FORMS)[number]

/** Names how `from` and `to` relate. */
export type TabularRelation = (typeof TABULAR_RELATIONS)[number]

/** Names the signed reading a question asks of a change. */
export type TabularIntent = (typeof TABULAR_INTENTS)[number]

/** Names how a numerator relates to its denominator. */
export type TabularDivision = (typeof TABULAR_DIVISIONS)[number]

/** Names an operator whose operands have no order. */
export type TabularCommutative = (typeof TABULAR_COMMUTATIVES)[number]

/** Names why a program abstains. */
export type TabularReason = (typeof TABULAR_REASONS)[number]

/** Names a refusal of the validator or executor. */
export type TabularRefusalCode = (typeof TABULAR_REFUSALS)[number]

/** Names a rounding rule. */
export type TabularRounding = (typeof TABULAR_ROUNDINGS)[number]

/** Names an operator of the positional control format. */
export type TabularPositionalOp = (typeof TABULAR_POSITIONAL_OPS)[number]

/** Holds an exact fraction in lowest terms with `den > 0n`. */
export interface TabularRational {
	readonly num: bigint
	readonly den: bigint
}

/** Points at one table cell by its ids. */
export interface TabularCell {
	readonly table: string
	readonly row: string
	readonly column: string
}

/** Points at one passage by its id. */
export interface TabularPassagePointer {
	readonly passage: string
}

/** Declares an operand read from a table cell. */
export interface TabularCellOperand {
	readonly source: 'cell'
	readonly cell: TabularCell
	readonly quote: string
	readonly period: string | null
	readonly unit: string
	readonly scale: TabularScale
}

/** Declares an operand read from an exact span of a passage. */
export interface TabularProseOperand {
	readonly source: 'prose'
	readonly passage: string
	readonly quote: string
	readonly period: string | null
	readonly unit: string
	readonly scale: TabularScale
}

/** Declares an operand that is the result of an earlier step. */
export interface TabularStepOperand {
	readonly source: 'step'
	readonly step: string
}

/** Declares an operand read from an exact span of the question. */
export interface TabularQuestionOperand {
	readonly source: 'question'
	readonly quote: string
}

/** Declares one of the closed constants with the purpose it serves. */
export interface TabularIntrinsicOperand {
	readonly source: 'intrinsic'
	readonly value: (typeof TABULAR_INTRINSICS)[number]['value']
	readonly purpose: (typeof TABULAR_INTRINSICS)[number]['purpose']
}

/** Declares one operand, discriminated by `source`. */
export type TabularOperand =
	| TabularCellOperand
	| TabularProseOperand
	| TabularStepOperand
	| TabularQuestionOperand
	| TabularIntrinsicOperand

/** Declares a difference or a relative change between two named roles. */
export interface TabularChangeStep {
	readonly id: string
	readonly op: 'minus' | 'percent_change'
	readonly from: TabularOperand
	readonly to: TabularOperand
	readonly relation: TabularRelation
	readonly intent: TabularIntent
}

/** Declares a quotient of two named roles. */
export interface TabularDivideStep {
	readonly id: string
	readonly op: 'divide'
	readonly numerator: TabularOperand
	readonly denominator: TabularOperand
	readonly relation: TabularDivision
}

/** Declares an order-free step. */
export interface TabularCommutativeStep {
	readonly id: string
	readonly op: TabularCommutative
	readonly operands: readonly TabularOperand[]
}

/** Declares a step that reads one value. */
export interface TabularLookupStep {
	readonly id: string
	readonly op: 'lookup'
	readonly value: TabularCellOperand | TabularProseOperand
}

/** Declares one step, discriminated by `op`. */
export type TabularStep =
	| TabularChangeStep
	| TabularDivideStep
	| TabularCommutativeStep
	| TabularLookupStep

/** Declares a program that answers. */
export interface TabularAnswer {
	readonly status: 'answer'
	readonly steps: readonly TabularStep[]
	readonly result: string
	readonly unit: string
	readonly scale: TabularScale
}

/** Declares a program that abstains. */
export interface TabularAbstain {
	readonly status: 'abstain'
	readonly reason: TabularReason
	readonly evidence: ReadonlyArray<TabularCell | TabularPassagePointer>
}

/** Declares one `orkestrel.tabular-program/v1` program. */
export type TabularProgram = TabularAnswer | TabularAbstain

/** Describes the metadata a table, row, or column can state about its cells. */
export interface TabularMetadata {
	readonly period?: string
	readonly unit?: string
	readonly scale?: TabularScale
}

/** Describes one column. `total` is the id of the column that holds its total. */
export interface TabularColumn extends TabularMetadata {
	readonly id: string
	readonly measure?: string
	readonly total?: string
}

/** Describes one row, with one cell text per column. `total` is the id of the row that holds its total. */
export interface TabularRow extends TabularMetadata {
	readonly id: string
	readonly measure?: string
	readonly total?: string
	readonly cells: readonly string[]
}

/** Describes one source table. A row overrides a column, and a column overrides the table. */
export interface TabularTable extends TabularMetadata {
	readonly id: string
	readonly columns: readonly TabularColumn[]
	readonly rows: readonly TabularRow[]
}

/** Describes one source passage. */
export interface TabularPassage {
	readonly id: string
	readonly text: string
	readonly period?: string
	readonly unit?: string
	readonly measure?: string
}

/** Maps a period label to its dates. A point in time has equal dates. */
export interface TabularPeriod {
	readonly label: string
	readonly startDate: string
	readonly endDate: string
}

/** Fixes how an item rounds its displayed answer. */
export interface TabularPrecision {
	readonly digits: number
	readonly rounding: TabularRounding
}

/** Describes the question and the sources a program is executed against. */
export interface TabularItem {
	readonly question: string
	readonly tables: readonly TabularTable[]
	readonly passages: readonly TabularPassage[]
	readonly periods: readonly TabularPeriod[]
	readonly precision: TabularPrecision
}

/** Holds a canonical interval. `durationDays` is `0` for a point in time and counts both end days otherwise. */
export interface TabularInterval {
	readonly startDate: string
	readonly endDate: string
	readonly durationDays: number
}

/** Holds the exact number a text states. `value` has `scale` applied. */
export interface TabularNumber {
	readonly value: TabularRational
	readonly scale: TabularScale
	readonly currency?: string
}

/** Locates a number in a text. `number` is absent when the closed grammar refuses it. */
export interface TabularToken {
	readonly start: number
	readonly end: number
	readonly number?: TabularNumber
}

/** Locates a quote, and the number it holds, in its source text. */
export interface TabularSpan {
	readonly start: number
	readonly end: number
	readonly number: TabularNumber
	readonly tail: string
}

/** Records one source value that a quantity was computed from. */
export interface TabularOrigin {
	readonly cell?: TabularCell
	readonly passage?: string
	readonly measure?: string
	readonly interval?: TabularInterval
}

/** Holds an exact value in base units with its derived types. A constant has no origin. */
export interface TabularQuantity {
	readonly value: TabularRational
	readonly unit: string
	readonly form: TabularForm
	readonly scale: TabularScale
	readonly interval?: TabularInterval
	readonly origins: readonly TabularOrigin[]
}

/** Records one resolved operand, with the matched span of a quote. */
export interface TabularOperandTrace {
	readonly operand: TabularOperand
	readonly quantity: TabularQuantity
	readonly start?: number
	readonly end?: number
}

/** Records one executed step. */
export interface TabularTrace {
	readonly id: string
	readonly operands: readonly TabularOperandTrace[]
	readonly quantity: TabularQuantity
}

/** Counts the uses that a report lists in their own buckets. */
export interface TabularUses {
	readonly reversals: number
	readonly intrinsics: number
}

/** Holds an executed answer. `value` is in base units, and `shown` is in the answer scale before rounding. */
export interface TabularExecution {
	readonly value: TabularRational
	readonly shown: TabularRational
	readonly decimal: string
	readonly unit: string
	readonly scale: TabularScale
	readonly form: TabularForm
	readonly digest: string
	readonly uses: TabularUses
	readonly trace: readonly TabularTrace[]
}

/** Explains why a program was refused. The message carries no value read from the item. */
export interface TabularRefusal {
	readonly code: TabularRefusalCode
	readonly message: string
	readonly step?: string
}

/** Reports an executed answer. */
export interface TabularCommit {
	readonly status: 'answer'
	readonly program: TabularAnswer
	readonly execution: TabularExecution
}

/** Reports an abstention. */
export interface TabularAbstention {
	readonly status: 'abstain'
	readonly program: TabularAbstain
}

/** Reports a refused program. */
export interface TabularDenial {
	readonly status: 'refused'
	readonly refusal: TabularRefusal
}

/** Reports what became of one model output. */
export type TabularDisposition = TabularCommit | TabularAbstention | TabularDenial

/** Holds one operand of the positional control format. */
export type TabularPositionalOperand =
	| { readonly source: 'literal'; readonly value: TabularRational }
	| { readonly source: 'step'; readonly step: number }

/** Holds one step of the positional control format. */
export interface TabularPositionalStep {
	readonly op: TabularPositionalOp
	readonly operands: readonly TabularPositionalOperand[]
}

/** Holds one program of the positional control format, for the dev-only A/B control. */
export type TabularPositional =
	| { readonly status: 'answer'; readonly steps: readonly TabularPositionalStep[] }
	| { readonly status: 'abstain' }

/** Holds a gold answer. `program` lets a miss be assigned to a cell, period, or operator bucket. */
export interface TabularGoldAnswer {
	readonly status: 'answer'
	readonly value: string
	readonly unit: string
	readonly scale: TabularScale
	readonly program?: TabularAnswer
}

/** Holds a gold abstention. */
export interface TabularGoldAbstain {
	readonly status: 'abstain'
	readonly reason: TabularReason
}

/** Holds the gold label of an item. */
export type TabularGold = TabularGoldAnswer | TabularGoldAbstain

/** Names the outcome of a graded item. `G5` has no later stage, so no item is `escalated`. */
export type TabularOutcome =
	| 'exact'
	| 'wrong_commit'
	| 'correct_abstain'
	| 'missed_abstain'
	| 'false_abstain'
	| 'gated_refusal'
	| 'invalid_output'

/** Holds the grade of one model output. Every member survives JSON. */
export interface TabularGrade {
	readonly outcome: TabularOutcome
	readonly signFlip: boolean
	readonly bucket?: CardBucket
	readonly refusal?: TabularRefusalCode
	readonly decimal?: string
}
