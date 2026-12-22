import type { Message } from '@orkestrel/agent'
import type { RandomFunction } from '@orkestrel/contract'
import type { CardBucket } from '../eval/types.ts'
import type {
	TabularAnswer,
	TabularCellOperand,
	TabularGoldAnswer,
	TabularGrade,
	TabularItem,
	TabularOutcome,
	TabularRational,
	TabularRefusalCode,
	TabularScale,
	TabularStep,
} from './types.ts'
import { seededRandom } from '@orkestrel/contract'
import { InferError } from '@orkestrel/infer'
import { computeStudyTextSHA256 } from '../shared/helpers.ts'
import { TABULAR_DIGIT_LIMIT } from './constants.ts'
import {
	buildRational,
	executeTabularAnswer,
	gradePositionalText,
	gradeTabularText,
	renderFraction,
	renderRational,
	swapStepRoles,
} from './helpers.ts'

/** Lists the column orders every case is asked in. */
export const SCHEMA_ORDERS = Object.freeze(['newest-first', 'oldest-first'] as const)

/** Lists the compared program formats, the control first. */
export const SCHEMA_ARMS = Object.freeze(['positional', 'roles'] as const)

/** Lists the question families, each with the same number of cases. */
export const SCHEMA_FAMILIES = Object.freeze([
	'change',
	'comparison',
	'percent_change',
	'points',
	'divide',
] as const)

/** Fixes the number of cases in each family. */
export const SCHEMA_FAMILY_CASES = 8

/** Seeds the synthetic figures. */
export const SCHEMA_SEED = 20_261_221

/** Lists the periods of a case, oldest first. */
export const SCHEMA_YEARS: readonly string[] = Object.freeze(['FY2022', 'FY2023', 'FY2024'])

/** Lists the periods of a few-shot example, oldest first. No case uses them. */
export const SCHEMA_EXAMPLE_YEARS: readonly string[] = Object.freeze(['FY2020', 'FY2021'])

/** Names a column order. */
export type SchemaOrder = (typeof SCHEMA_ORDERS)[number]

/** Names a program format. */
export type SchemaArm = (typeof SCHEMA_ARMS)[number]

/** Names a question family. */
export type SchemaFamily = (typeof SCHEMA_FAMILIES)[number]

/** Holds one table row as integer tenths, oldest period first. `total` is the id of its total row. */
export interface SchemaSeries {
	readonly id: string
	readonly tenths: readonly number[]
	readonly share: boolean
	readonly total?: string
}

/** Points at one figure of a case. */
export interface SchemaReference {
	readonly row: string
	readonly year: string
}

/**
 * Plans one question.
 *
 * @remarks
 * A `minus` or `percent_change` runs from `first` to `second`, and `decrease` asks for its negation. A
 * quotient divides `first` by `second`. `raised` fixes which of the two figures is larger.
 */
export interface SchemaPlan {
	readonly family: SchemaFamily
	readonly operation: 'minus' | 'percent_change' | 'part_of_whole' | 'ratio'
	readonly question: string
	readonly first: SchemaReference
	readonly second: SchemaReference
	readonly decrease: boolean
	readonly raised?: boolean
}

/** Holds one case: its table in both column orders, its gold answer, and its gold text in both arms. */
export interface SchemaCase {
	readonly id: string
	readonly family: SchemaFamily
	readonly items: Readonly<Record<SchemaOrder, TabularItem>>
	readonly gold: TabularGoldAnswer
	readonly program: TabularAnswer
	readonly texts: Readonly<Record<SchemaArm, string>>
}

/** Holds one few-shot example, shown in one column order. */
export interface SchemaExample {
	readonly case: SchemaCase
	readonly order: SchemaOrder
}

/** Holds one conversation to complete. Its last message is the question. */
export interface SchemaPrompt {
	readonly id: string
	readonly arm: SchemaArm
	readonly order: SchemaOrder
	readonly case: SchemaCase
	readonly messages: readonly Message[]
}

/** Holds one graded completion. */
export interface SchemaReading {
	readonly prompt: SchemaPrompt
	readonly text: string
	readonly tokens: number
	readonly truncated: boolean
	readonly grade: TabularGrade
}

/** Counts the graded completions of one arm. */
export interface SchemaCounts {
	readonly total: number
	readonly exact: number
	readonly wrongCommits: number
	readonly signFlips: number
	readonly reversedOperands: number
	readonly refusals: number
	readonly abstentions: number
	readonly invalid: number
	readonly truncated: number
	readonly buckets: Readonly<Partial<Record<CardBucket, number>>>
	readonly refusalCodes: Readonly<Partial<Record<TabularRefusalCode, number>>>
}

/** Counts paired outcomes from the control to the role schema, with an exact two-sided McNemar `p`. */
export interface SchemaTransition {
	readonly fixed: number
	readonly broken: number
	readonly unchanged: number
	readonly p: number
	readonly fraction: string
}

/** Compares the two arms over one slice of the suite. */
export interface SchemaComparison {
	readonly pairs: number
	readonly arms: Readonly<Record<SchemaArm, SchemaCounts>>
	readonly paired: {
		readonly signFlips: SchemaTransition
		readonly wrongCommits: SchemaTransition
		readonly exact: SchemaTransition
	}
}

/** Counts the cases whose two column orders end the same way. */
export interface SchemaConsistency {
	readonly cases: number
	readonly consistent: number
	readonly exact: number
}

/** Holds the verdict of `browser-1b-v3-eval-spec.md` §2.6.6: sign flips fall and wrong commits do not rise. */
export interface SchemaVerdict {
	readonly passed: boolean
	readonly recommendation: string
	readonly caveats: readonly string[]
}

/** States the reading rules both arms receive word for word. */
export const SCHEMA_RULES = [
	'You answer questions about financial tables by writing one JSON program. An executor runs the program, so never write a computed number.',
	'Reply with one line of JSON and nothing else.',
	'A change is the later value minus the earlier value, whatever the column order. An increase, gain, or growth is a change too. A fall gives a negative change.',
	'A decrease or decline is the earlier value minus the later value. A fall gives a positive decrease, and a rise gives a negative decrease.',
	'A percent change is the change divided by the earlier value. A percent decrease is the decrease divided by the earlier value.',
	'"How much higher was X than Y", "X minus Y", and "how much X exceeds Y" are X minus Y. "How much lower was X than Y" and "how much X is below Y" are Y minus X.',
	'A percent or share of a total is the part divided by the total. A ratio of X to Y is X divided by Y.',
].join('\n')

/** States the format of each arm after the shared rules. */
export const SCHEMA_FORMATS: Readonly<Record<SchemaArm, string>> = Object.freeze({
	positional: [
		'Format: {"steps":[{"op":OP,"operands":[a,b]}]}',
		'OP is "minus" for a - b, "divide" for a / b, "add", or "multiply".',
		'Each operand is a table number without separators or percent signs, or "#0" for the result of the first step.',
		'If the table has no such value, reply {"status":"abstain"}.',
	].join('\n'),
	roles: [
		'Format: {"status":"answer","steps":[STEP],"result":"s1","unit":UNIT,"scale":SCALE}',
		'"minus" and "percent_change" steps name "from" and "to". Intent "change" computes to - from. Intent "decrease" computes from - to.',
		'Only the words of the question set the intent, never the figures, the unit, or the op. Use "decrease" when it asks for a decrease or decline. Use "change" for every other wording, such as a change, increase, gain, or growth.',
		'Relation "temporal" compares one row in two periods. "from" is the earlier period and "to" is the later period, with either intent.',
		'Relation "comparison" compares two rows in one period, with intent "change". For A minus B, "to" is A and "from" is B.',
		'A percent change or percent decrease is one "percent_change" step. Its answer has unit "percent" and scale "percent".',
		'A difference in percentage points is one "minus" step on two percents. Its answer has unit "percent" and scale "percentage_points".',
		'"divide" steps name "numerator" and "denominator". Their relation is "part_of_whole" or "ratio".',
		'Each operand copies one cell: its table, row, and column, the exact cell text as "quote", and its period, unit, and scale.',
		'The scale is "millions" for USD, "percent" for a percent, "percentage_points" for a difference of percents, and "ones" for a ratio.',
		'If the table has no such value, reply {"status":"abstain","reason":"missing_cell","evidence":[]}.',
	].join('\n'),
})

/** Lists the wording of a change, for a row, an earlier period, and a later period. */
export const SCHEMA_CHANGE_QUESTIONS: ReadonlyArray<{
	readonly decrease: boolean
	readonly text: string
}> = Object.freeze([
	{ decrease: false, text: 'What was the change in {row} from {first} to {second}?' },
	{ decrease: false, text: 'What was the change in {row} in {second} compared with {first}?' },
	{
		decrease: false,
		text: 'Compared with {first}, by how much did {row} increase in {second}? Give a signed answer.',
	},
	{
		decrease: true,
		text: 'By how much did {row} decrease from {first} to {second}? Give a signed answer.',
	},
])

/** Lists the wording of a percent change. */
export const SCHEMA_PERCENT_QUESTIONS: typeof SCHEMA_CHANGE_QUESTIONS = Object.freeze([
	{ decrease: false, text: 'What was the percent change in {row} from {first} to {second}?' },
	{ decrease: false, text: 'By what percent did {row} change in {second} compared with {first}?' },
	{ decrease: false, text: 'What was the {second} growth rate of {row} over {first}, in percent?' },
	{
		decrease: true,
		text: 'By what percent did {row} decrease from {first} to {second}? Give a signed answer.',
	},
])

/** Lists the wording of a change between two percents. */
export const SCHEMA_POINTS_QUESTIONS: typeof SCHEMA_CHANGE_QUESTIONS = Object.freeze([
	{
		decrease: false,
		text: 'By how many percentage points did {row} change from {first} to {second}?',
	},
	{
		decrease: false,
		text: 'What was the change in {row} in {second} compared with {first}, in percentage points?',
	},
	{
		decrease: false,
		text: 'Compared with {first}, how many percentage points did {row} gain in {second}? Give a signed answer.',
	},
	{
		decrease: true,
		text: 'By how many percentage points did {row} decrease from {first} to {second}? Give a signed answer.',
	},
])

/** Lists the wording of a comparison of row `x` with row `y`. `lower` asks for `y` minus `x`. */
export const SCHEMA_COMPARISON_QUESTIONS: ReadonlyArray<{
	readonly lower: boolean
	readonly text: string
}> = Object.freeze([
	{ lower: false, text: 'In {year}, how much higher was {x} than {y}? Give a signed answer.' },
	{ lower: false, text: 'What was {x} minus {y} in {year}?' },
	{ lower: true, text: 'In {year}, how much lower was {x} than {y}? Give a signed answer.' },
	{ lower: false, text: 'By how much did {x} exceed {y} in {year}? Give a signed answer.' },
])

/** Lists the wording and rows of a quotient. */
export const SCHEMA_DIVIDE_QUESTIONS: ReadonlyArray<{
	readonly operation: 'part_of_whole' | 'ratio'
	readonly x: string
	readonly y: string
	readonly text: string
}> = Object.freeze([
	{
		operation: 'part_of_whole',
		x: 'cloud_revenue',
		y: 'total_revenue',
		text: 'What percent of {y} in {year} was {x}?',
	},
	{
		operation: 'part_of_whole',
		x: 'hardware_revenue',
		y: 'total_revenue',
		text: 'What share of {y} did {x} represent in {year}, in percent?',
	},
	{
		operation: 'ratio',
		x: 'cost_of_revenue',
		y: 'total_revenue',
		text: 'What was the ratio of {x} to {y} in {year}?',
	},
	{
		operation: 'ratio',
		x: 'operating_expense',
		y: 'cost_of_revenue',
		text: 'What was the {year} ratio of {x} to {y}?',
	},
])

/** Lists the rows a change can ask about. */
export const SCHEMA_CHANGE_ROWS: readonly string[] = Object.freeze([
	'cloud_revenue',
	'cost_of_revenue',
	'hardware_revenue',
	'operating_expense',
])

/** Lists the percent rows a point change can ask about. */
export const SCHEMA_POINTS_ROWS: readonly string[] = Object.freeze([
	'cloud_margin',
	'hardware_margin',
])

/** Lists the row pairs a comparison can ask about. */
export const SCHEMA_COMPARISON_ROWS: ReadonlyArray<readonly [string, string]> = Object.freeze([
	['cloud_revenue', 'hardware_revenue'],
	['operating_expense', 'cost_of_revenue'],
])

/** Lists the period pairs of a change, earlier first. */
export const SCHEMA_SPANS: ReadonlyArray<readonly [string, string]> = Object.freeze([
	['FY2022', 'FY2023'],
	['FY2023', 'FY2024'],
	['FY2022', 'FY2024'],
])

/** Renders integer tenths as a table cell, such as `1,250.4` or `42.1%`. */
export function renderSchemaFigure(tenths: number, share: boolean): string {
	const whole = Math.trunc(tenths / 10).toLocaleString('en-US')
	return `${whole}.${tenths % 10}${share ? '%' : ''}`
}

/** Renders a row id as the words a question uses. */
export function renderSchemaMeasure(row: string): string {
	return row.replaceAll('_', ' ')
}

/** Renders a question template, where each `{name}` takes a slot. */
export function renderSchemaQuestion(
	template: string,
	slots: Readonly<Record<string, string>>,
): string {
	return template.replaceAll(/\{(\w+)\}/gu, (match, name: string) => slots[name] ?? match)
}

/** Computes the next figure of a row: 4 to 28 percent above or below the last one. */
export function computeSchemaShift(tenths: number, random: RandomFunction): number {
	const percent = 4 + Math.floor(random() * 25)
	return Math.round((tenths * (random() < 0.5 ? 100 - percent : 100 + percent)) / 100)
}

/** Builds one row of synthetic figures for the three case periods. */
export function buildSchemaSeries(
	id: string,
	share: boolean,
	random: RandomFunction,
	total?: string,
): SchemaSeries {
	const first = share ? 200 + Math.floor(random() * 350) : 3_000 + Math.floor(random() * 42_000)
	const second = computeSchemaShift(first, random)
	const tenths = [first, second, computeSchemaShift(second, random)]
	return { id, tenths, share, ...(total === undefined ? {} : { total }) }
}

/** Builds the rows of a case table. The total row is added by `resolveSchemaSeries`. */
export function buildSchemaTable(random: RandomFunction): readonly SchemaSeries[] {
	for (let attempt = 0; attempt < 64; attempt += 1) {
		const rows = [
			buildSchemaSeries('cloud_revenue', false, random, 'total_revenue'),
			buildSchemaSeries('hardware_revenue', false, random, 'total_revenue'),
			buildSchemaSeries('cost_of_revenue', false, random),
			buildSchemaSeries('operating_expense', false, random),
			buildSchemaSeries('cloud_margin', true, random),
			buildSchemaSeries('hardware_margin', true, random),
		]
		const [cloud, hardware] = rows
		const totals = (cloud?.tenths ?? []).map((value, i) => value + (hardware?.tenths[i] ?? 0))
		const values = [...rows.flatMap((row) => row.tenths), ...totals]
		if (new Set(values).size === values.length) return rows
	}
	throw new InferError('Could not generate a table with distinct cells.', { code: 'ARGUMENT' })
}

/**
 * Reads one figure of a table.
 *
 * @throws {InferError} Thrown with code `ARGUMENT` when the table has no such figure
 */
export function readSchemaTenths(
	series: readonly SchemaSeries[],
	years: readonly string[],
	reference: SchemaReference,
): number {
	const tenths = series.find((row) => row.id === reference.row)?.tenths[
		years.indexOf(reference.year)
	]
	if (tenths === undefined) {
		throw new InferError(`The table has no ${reference.row} for ${reference.year}.`, {
			code: 'ARGUMENT',
		})
	}
	return tenths
}

/**
 * Resolves the final rows of a planned case.
 *
 * @remarks
 * The two figures of the plan trade places when they run against `raised`, which balances the sign of
 * the gold answers. The total row is summed after that, so it always agrees with its parts.
 */
export function resolveSchemaSeries(
	series: readonly SchemaSeries[],
	years: readonly string[],
	plan: SchemaPlan,
): readonly SchemaSeries[] {
	const swapped =
		plan.raised !== undefined &&
		readSchemaTenths(series, years, plan.second) > readSchemaTenths(series, years, plan.first) !==
			plan.raised
	const placed = swapped
		? series.map((row) => ({
				...row,
				tenths: row.tenths.map((tenths, index) => {
					const year = years[index]
					if (row.id === plan.first.row && year === plan.first.year) {
						return readSchemaTenths(series, years, plan.second)
					}
					if (row.id === plan.second.row && year === plan.second.year) {
						return readSchemaTenths(series, years, plan.first)
					}
					return tenths
				}),
			}))
		: series
	const parts = placed.filter((row) => row.total !== undefined)
	const total = parts[0]?.total
	if (total === undefined || placed.some((row) => row.id === total)) return placed
	const sums = years.map((_, index) =>
		parts.reduce((sum, row) => sum + (row.tenths[index] ?? 0), 0),
	)
	return [...parts, { id: total, tenths: sums, share: false }, ...placed.slice(parts.length)]
}

/** Builds the source item of a case in one column order. */
export function buildSchemaItem(
	series: readonly SchemaSeries[],
	years: readonly string[],
	question: string,
	order: SchemaOrder,
): TabularItem {
	const columns = order === 'newest-first' ? years.toReversed() : years
	return {
		question,
		tables: [
			{
				id: 't1',
				unit: 'USD',
				scale: 'millions',
				columns: columns.map((year) => ({ id: year, period: year })),
				rows: series.map((row) => ({
					id: row.id,
					...(row.total === undefined ? {} : { total: row.total }),
					...(row.share ? { unit: 'percent', scale: 'percent' as const } : {}),
					cells: columns.map((year) =>
						renderSchemaFigure(readSchemaTenths(series, years, { row: row.id, year }), row.share),
					),
				})),
			},
		],
		passages: [],
		periods: years.map((label) => ({
			label,
			startDate: `${label.slice(2)}-01-01`,
			endDate: `${label.slice(2)}-12-31`,
		})),
		precision: { digits: 2, rounding: 'half_away_from_zero' },
	}
}

/** Builds the role operand of one figure. */
export function buildSchemaOperand(
	series: readonly SchemaSeries[],
	years: readonly string[],
	reference: SchemaReference,
): TabularCellOperand {
	const share = series.some((row) => row.id === reference.row && row.share)
	return {
		source: 'cell',
		cell: { table: 't1', row: reference.row, column: reference.year },
		quote: renderSchemaFigure(readSchemaTenths(series, years, reference), share),
		period: reference.year,
		unit: share ? 'percent' : 'USD',
		scale: share ? 'percent' : 'millions',
	}
}

/** Builds the gold program of the role schema. */
export function buildSchemaProgram(
	series: readonly SchemaSeries[],
	years: readonly string[],
	plan: SchemaPlan,
): TabularAnswer {
	const first = buildSchemaOperand(series, years, plan.first)
	const second = buildSchemaOperand(series, years, plan.second)
	const step: TabularStep =
		plan.operation === 'minus' || plan.operation === 'percent_change'
			? {
					id: 's1',
					op: plan.operation,
					relation: plan.first.year === plan.second.year ? 'comparison' : 'temporal',
					intent: plan.decrease ? 'decrease' : 'change',
					from: first,
					to: second,
				}
			: {
					id: 's1',
					op: 'divide',
					relation: plan.operation,
					numerator: first,
					denominator: second,
				}
	const scale: TabularScale =
		plan.operation === 'ratio'
			? 'ones'
			: plan.operation === 'minus'
				? first.scale === 'percent'
					? 'percentage_points'
					: 'millions'
				: 'percent'
	const unit = scale === 'millions' ? 'USD' : scale === 'ones' ? 'ratio' : 'percent'
	return { status: 'answer', steps: [step], result: 's1', unit, scale }
}

/** Builds the gold text of the positional control. A percent change is a `minus` and a `divide`. */
export function buildSchemaPositional(
	series: readonly SchemaSeries[],
	years: readonly string[],
	plan: SchemaPlan,
): string {
	const first = readSchemaTenths(series, years, plan.first) / 10
	const second = readSchemaTenths(series, years, plan.second) / 10
	const minus = { op: 'minus', operands: plan.decrease ? [first, second] : [second, first] }
	const steps =
		plan.operation === 'minus'
			? [minus]
			: plan.operation === 'percent_change'
				? [minus, { op: 'divide', operands: ['#0', first] }]
				: [{ op: 'divide', operands: [first, second] }]
	return JSON.stringify({ steps })
}

/**
 * Builds one case from its rows and plan. The gold value comes from the exact executor.
 *
 * @throws {InferError} Thrown with code `ARGUMENT` when the gold program does not execute
 */
export function buildSchemaCase(
	id: string,
	drawn: readonly SchemaSeries[],
	years: readonly string[],
	plan: SchemaPlan,
): SchemaCase {
	const series = resolveSchemaSeries(drawn, years, plan)
	const program = buildSchemaProgram(series, years, plan)
	const items = {
		'newest-first': buildSchemaItem(series, years, plan.question, 'newest-first'),
		'oldest-first': buildSchemaItem(series, years, plan.question, 'oldest-first'),
	}
	const outcome = executeTabularAnswer(items['oldest-first'], program)
	if (!outcome.success) {
		throw new InferError(`The gold program of ${id} is refused: ${outcome.error.code}.`, {
			code: 'ARGUMENT',
		})
	}
	return {
		id,
		family: plan.family,
		items,
		gold: {
			status: 'answer',
			value: outcome.value.decimal,
			unit: program.unit,
			scale: program.scale,
			program,
		},
		program,
		texts: {
			positional: buildSchemaPositional(series, years, plan),
			roles: JSON.stringify(program),
		},
	}
}

/** Builds the plan of a change of one row between two periods. */
export function buildSchemaChangePlan(
	family: 'change' | 'percent_change' | 'points',
	index: number,
): SchemaPlan {
	const questions = {
		change: SCHEMA_CHANGE_QUESTIONS,
		percent_change: SCHEMA_PERCENT_QUESTIONS,
		points: SCHEMA_POINTS_QUESTIONS,
	}[family]
	const rows = family === 'points' ? SCHEMA_POINTS_ROWS : SCHEMA_CHANGE_ROWS
	const { decrease, text } = questions[Math.floor(index / 2) % questions.length] ?? {
		decrease: false,
		text: '',
	}
	const row = rows[(index + Math.floor(index / 4)) % rows.length] ?? ''
	const [first, second] = SCHEMA_SPANS[index % SCHEMA_SPANS.length] ?? ['', '']
	return {
		family,
		operation: family === 'percent_change' ? 'percent_change' : 'minus',
		question: renderSchemaQuestion(text, { row: renderSchemaMeasure(row), first, second }),
		first: { row, year: first },
		second: { row, year: second },
		decrease,
		raised: index % 2 === 0,
	}
}

/** Builds the plan of a comparison of two rows in one period. */
export function buildSchemaComparisonPlan(index: number): SchemaPlan {
	const { lower, text } = SCHEMA_COMPARISON_QUESTIONS[
		Math.floor(index / 2) % SCHEMA_COMPARISON_QUESTIONS.length
	] ?? { lower: false, text: '' }
	const [x, y] = SCHEMA_COMPARISON_ROWS[
		(index + Math.floor(index / 2)) % SCHEMA_COMPARISON_ROWS.length
	] ?? ['', '']
	const year = SCHEMA_YEARS[index % SCHEMA_YEARS.length] ?? ''
	return {
		family: 'comparison',
		operation: 'minus',
		question: renderSchemaQuestion(text, {
			x: renderSchemaMeasure(x),
			y: renderSchemaMeasure(y),
			year,
		}),
		first: { row: lower ? x : y, year },
		second: { row: lower ? y : x, year },
		decrease: false,
		raised: index % 2 === 0,
	}
}

/** Builds the plan of a quotient of two rows in one period. */
export function buildSchemaDividePlan(index: number): SchemaPlan {
	const { operation, x, y, text } = SCHEMA_DIVIDE_QUESTIONS[
		index % SCHEMA_DIVIDE_QUESTIONS.length
	] ?? { operation: 'ratio', x: '', y: '', text: '' }
	const year = SCHEMA_YEARS[index % SCHEMA_YEARS.length] ?? ''
	return {
		family: 'divide',
		operation,
		question: renderSchemaQuestion(text, {
			x: renderSchemaMeasure(x),
			y: renderSchemaMeasure(y),
			year,
		}),
		first: { row: x, year },
		second: { row: y, year },
		decrease: false,
	}
}

/** Builds the plan of a case by its family and its place in it. */
export function buildSchemaPlan(family: SchemaFamily, index: number): SchemaPlan {
	switch (family) {
		case 'comparison':
			return buildSchemaComparisonPlan(index)
		case 'divide':
			return buildSchemaDividePlan(index)
		default:
			return buildSchemaChangePlan(family, index)
	}
}

/** Builds the whole synthetic suite. The same code always builds the same suite. */
export function buildSchemaCases(): readonly SchemaCase[] {
	return SCHEMA_FAMILIES.flatMap((family, position) =>
		Array.from({ length: SCHEMA_FAMILY_CASES }, (_, index) =>
			buildSchemaCase(
				`${family}-${index + 1}`,
				buildSchemaTable(seededRandom(SCHEMA_SEED + position * SCHEMA_FAMILY_CASES + index)),
				SCHEMA_YEARS,
				buildSchemaPlan(family, index),
			),
		),
	)
}

/**
 * Builds the few-shot examples both arms share.
 *
 * @remarks
 * Half show each column order, so the place of a column predicts no operand. Each change and each
 * comparison is asked two times over the same cells, in opposite column orders and with opposite signs.
 * The wording is then the only thing that predicts the intent or the direction. The rows and periods of
 * the examples appear in no case.
 */
export function buildSchemaExamples(): readonly SchemaExample[] {
	const [earlier = '', later = ''] = SCHEMA_EXAMPLE_YEARS
	const sales: readonly SchemaSeries[] = [
		{ id: 'services_revenue', tenths: [8_126, 9_475], share: false, total: 'net_sales' },
		{ id: 'product_revenue', tenths: [11_038, 10_264], share: false, total: 'net_sales' },
		{ id: 'marketing_expense', tenths: [2_124, 1_879], share: false },
		{ id: 'gross_margin', tenths: [384, 341], share: true },
	]
	const plans: ReadonlyArray<{ readonly order: SchemaOrder; readonly plan: SchemaPlan }> = [
		{
			order: 'newest-first',
			plan: {
				family: 'change',
				operation: 'minus',
				question: 'What was the change in marketing expense from FY2020 to FY2021?',
				first: { row: 'marketing_expense', year: earlier },
				second: { row: 'marketing_expense', year: later },
				decrease: false,
			},
		},
		{
			order: 'oldest-first',
			plan: {
				family: 'change',
				operation: 'minus',
				question: 'What was the decrease in marketing expense from FY2020 to FY2021?',
				first: { row: 'marketing_expense', year: earlier },
				second: { row: 'marketing_expense', year: later },
				decrease: true,
			},
		},
		{
			order: 'oldest-first',
			plan: {
				family: 'percent_change',
				operation: 'percent_change',
				question: 'By what percent did services revenue change in FY2021 compared with FY2020?',
				first: { row: 'services_revenue', year: earlier },
				second: { row: 'services_revenue', year: later },
				decrease: false,
			},
		},
		{
			order: 'newest-first',
			plan: {
				family: 'percent_change',
				operation: 'percent_change',
				question:
					'What was the percent decrease in services revenue from FY2020 to FY2021? Give a signed answer.',
				first: { row: 'services_revenue', year: earlier },
				second: { row: 'services_revenue', year: later },
				decrease: true,
			},
		},
		{
			order: 'oldest-first',
			plan: {
				family: 'points',
				operation: 'minus',
				question:
					'By how many percentage points did gross margin decrease from FY2020 to FY2021? Give a signed answer.',
				first: { row: 'gross_margin', year: earlier },
				second: { row: 'gross_margin', year: later },
				decrease: true,
			},
		},
		{
			order: 'newest-first',
			plan: {
				family: 'points',
				operation: 'minus',
				question:
					'What was the percentage-point change in gross margin from FY2020 to FY2021? Give a signed answer.',
				first: { row: 'gross_margin', year: earlier },
				second: { row: 'gross_margin', year: later },
				decrease: false,
			},
		},
		{
			order: 'newest-first',
			plan: {
				family: 'comparison',
				operation: 'minus',
				question:
					'In FY2021, how much higher was services revenue than product revenue? Give a signed answer.',
				first: { row: 'product_revenue', year: later },
				second: { row: 'services_revenue', year: later },
				decrease: false,
			},
		},
		{
			order: 'oldest-first',
			plan: {
				family: 'comparison',
				operation: 'minus',
				question:
					'By how much was services revenue below product revenue in FY2021? Give a signed answer.',
				first: { row: 'services_revenue', year: later },
				second: { row: 'product_revenue', year: later },
				decrease: false,
			},
		},
		{
			order: 'newest-first',
			plan: {
				family: 'divide',
				operation: 'part_of_whole',
				question: 'What percent of net sales in FY2020 was product revenue?',
				first: { row: 'product_revenue', year: earlier },
				second: { row: 'net_sales', year: earlier },
				decrease: false,
			},
		},
		{
			order: 'oldest-first',
			plan: {
				family: 'divide',
				operation: 'ratio',
				question: 'What was the ratio of marketing expense to net sales in FY2021?',
				first: { row: 'marketing_expense', year: later },
				second: { row: 'net_sales', year: later },
				decrease: false,
			},
		},
	]
	return plans.map(({ order, plan }, index) => ({
		order,
		case: buildSchemaCase(`example-${index + 1}`, sales, SCHEMA_EXAMPLE_YEARS, plan),
	}))
}

/** Renders the user turn of an item. Both arms receive the same text. */
export function renderSchemaTurn(item: TabularItem): string {
	const tables = item.tables.map((table) =>
		[
			`Table ${table.id} (${table.unit ?? ''}, ${table.scale ?? ''})`,
			`| row | ${table.columns.map((column) => column.id).join(' | ')} |`,
			...table.rows.map((row) => `| ${row.id} | ${row.cells.join(' | ')} |`),
		].join('\n'),
	)
	return [...tables, `Question: ${item.question}`].join('\n')
}

/** Builds every conversation, one arm after the other so that each arm reuses one prompt prefix. */
export function buildSchemaPrompts(
	cases: readonly SchemaCase[],
	examples: readonly SchemaExample[],
): readonly SchemaPrompt[] {
	return SCHEMA_ARMS.flatMap((arm) => {
		const head: readonly Message[] = [
			{ id: 'system', role: 'system', content: `${SCHEMA_RULES}\n${SCHEMA_FORMATS[arm]}` },
			...examples.flatMap((example): readonly Message[] => [
				{
					id: `${example.case.id}-user`,
					role: 'user',
					content: renderSchemaTurn(example.case.items[example.order]),
				},
				{
					id: `${example.case.id}-assistant`,
					role: 'assistant',
					content: example.case.texts[arm],
				},
			]),
		]
		return cases.flatMap((entry) =>
			SCHEMA_ORDERS.map((order) => ({
				id: `${arm}/${entry.id}/${order}`,
				arm,
				order,
				case: entry,
				messages: [
					...head,
					{ id: 'question', role: 'user' as const, content: renderSchemaTurn(entry.items[order]) },
				],
			})),
		)
	})
}

/** Computes the digest of the conversations and their token cap, which names one run of the suite. */
export function computeSchemaDigest(prompts: readonly SchemaPrompt[], cap: number): string {
	return computeStudyTextSHA256(
		JSON.stringify([cap, prompts.map((prompt) => [prompt.id, prompt.messages])]),
	)
}

/** Grades one completion by the grader of its arm. */
export function gradeSchemaText(prompt: SchemaPrompt, text: string): TabularGrade {
	const item = prompt.case.items[prompt.order]
	return prompt.arm === 'roles'
		? gradeTabularText(item, prompt.case.gold, text)
		: gradePositionalText(item, prompt.case.gold, text)
}

/**
 * Scans the suite for a case that cannot measure what it claims to.
 *
 * @remarks
 * Every gold text must grade exact in its arm and in both column orders. Swapped operands must miss in
 * both arms: a swapped difference is a sign flip where it commits, and the role schema refuses a
 * swapped period order.
 */
export function scanSchemaSuite(cases: readonly SchemaCase[]): readonly string[] {
	const shown = cases.map((entry) => renderSchemaTurn(entry.items['oldest-first']))
	const repeated = new Set(shown).size === shown.length ? [] : ['Two cases show the same text.']
	const prompts = buildSchemaPrompts(cases, [])
	const faults = prompts.flatMap((prompt) => {
		const { program, texts, items } = prompt.case
		const cells = items[prompt.order].tables.flatMap((table) =>
			table.rows.flatMap((row) => row.cells),
		)
		const [step] = program.steps
		if (step === undefined) return [`${prompt.id}: the gold program has no step.`]
		const swapped =
			prompt.arm === 'roles'
				? JSON.stringify({ ...program, steps: [swapStepRoles(step)] })
				: texts.positional.replace(/\[([\d.]+),([\d.]+)\]/u, '[$2,$1]')
		const gold = gradeSchemaText(prompt, texts[prompt.arm])
		const miss = gradeSchemaText(prompt, swapped)
		const temporal = step.op !== 'divide' && prompt.case.family !== 'comparison'
		const caught =
			step.op === 'divide'
				? miss.outcome !== 'exact'
				: prompt.arm === 'roles' && temporal
					? miss.refusal === 'role_period_inverted'
					: miss.signFlip
		return [
			...(gold.outcome === 'exact' ? [] : [`${prompt.id}: the gold text grades ${gold.outcome}.`]),
			...(caught ? [] : [`${prompt.id}: swapped operands grade ${miss.outcome}.`]),
			...(new Set(cells).size === cells.length ? [] : [`${prompt.id}: two cells are equal.`]),
		]
	})
	return [...repeated, ...faults]
}

/** Counts how many times each key occurs. */
export function countSchemaKeys<Key extends string>(
	keys: readonly Key[],
): Readonly<Partial<Record<Key, number>>> {
	const counts: Partial<Record<Key, number>> = {}
	for (const key of keys) counts[key] = (counts[key] ?? 0) + 1
	return counts
}

/** Counts the graded completions of one arm. */
export function countSchemaReadings(readings: readonly SchemaReading[]): SchemaCounts {
	const outcomes: Readonly<Partial<Record<TabularOutcome, number>>> = countSchemaKeys(
		readings.map(({ grade }) => grade.outcome),
	)
	return {
		total: readings.length,
		exact: outcomes.exact ?? 0,
		wrongCommits: outcomes.wrong_commit ?? 0,
		signFlips: readings.filter(({ grade }) => grade.signFlip).length,
		reversedOperands: readings.filter(({ grade }) => grade.bucket === 'reversed_operands').length,
		refusals: outcomes.gated_refusal ?? 0,
		abstentions: outcomes.false_abstain ?? 0,
		invalid: outcomes.invalid_output ?? 0,
		truncated: readings.filter((reading) => reading.truncated).length,
		buckets: countSchemaKeys(
			readings.flatMap(({ grade }) => (grade.bucket === undefined ? [] : [grade.bucket])),
		),
		refusalCodes: countSchemaKeys(
			readings.flatMap(({ grade }) => (grade.refusal === undefined ? [] : [grade.refusal])),
		),
	}
}

/** Computes the sum of the binomial coefficients of `total` from `index` to `last`. */
export function computeBinomialSum(
	total: bigint,
	last: bigint,
	index = 0n,
	coefficient = 1n,
): bigint {
	return index >= last
		? coefficient
		: coefficient +
				computeBinomialSum(total, last, index + 1n, (coefficient * (total - index)) / (index + 1n))
}

/** Computes the exact two-sided McNemar probability of two discordant counts as a fraction. */
export function computeSchemaProbability(fixed: number, broken: number): TabularRational {
	const total = BigInt(fixed + broken)
	const tail = 2n * computeBinomialSum(total, BigInt(Math.min(fixed, broken)))
	const space = 2n ** total
	return tail >= space ? { num: 1n, den: 1n } : buildRational(tail, space)
}

/** Compares the arms pair by pair on one fault. A pair is fixed when only the control has the fault. */
export function compareSchemaPairs(
	pairs: ReadonlyArray<Readonly<Record<SchemaArm, SchemaReading>>>,
	matchesFault: (grade: TabularGrade) => boolean,
): SchemaTransition {
	const faults = pairs.map((pair) => ({
		control: matchesFault(pair.positional.grade),
		candidate: matchesFault(pair.roles.grade),
	}))
	const fixed = faults.filter(({ control, candidate }) => control && !candidate).length
	const broken = faults.filter(({ control, candidate }) => !control && candidate).length
	const probability = computeSchemaProbability(fixed, broken)
	return {
		fixed,
		broken,
		unchanged: pairs.length - fixed - broken,
		p: Number(renderRational(probability, TABULAR_DIGIT_LIMIT, 'half_even')),
		fraction: renderFraction(probability),
	}
}

/**
 * Pairs the readings of the two arms by case and column order.
 *
 * @throws {InferError} Thrown with code `ARGUMENT` when a control reading has no partner
 */
export function pairSchemaReadings(
	readings: readonly SchemaReading[],
): ReadonlyArray<Readonly<Record<SchemaArm, SchemaReading>>> {
	const roles = new Map(
		readings
			.filter(({ prompt }) => prompt.arm === 'roles')
			.map((reading) => [`${reading.prompt.case.id}/${reading.prompt.order}`, reading]),
	)
	const controls = readings.filter(({ prompt }) => prompt.arm === 'positional')
	if (controls.length !== roles.size) {
		throw new InferError('The two arms hold different numbers of readings.', { code: 'ARGUMENT' })
	}
	return controls.map((positional) => {
		const partner = roles.get(`${positional.prompt.case.id}/${positional.prompt.order}`)
		if (partner === undefined) {
			throw new InferError(`${positional.prompt.id} has no partner reading.`, { code: 'ARGUMENT' })
		}
		return { positional, roles: partner }
	})
}

/** Compares the two arms over a slice of readings. */
export function compareSchemaReadings(readings: readonly SchemaReading[]): SchemaComparison {
	const pairs = pairSchemaReadings(readings)
	return {
		pairs: pairs.length,
		arms: {
			positional: countSchemaReadings(pairs.map((pair) => pair.positional)),
			roles: countSchemaReadings(pairs.map((pair) => pair.roles)),
		},
		paired: {
			signFlips: compareSchemaPairs(pairs, (grade) => grade.signFlip),
			wrongCommits: compareSchemaPairs(pairs, (grade) => grade.outcome === 'wrong_commit'),
			exact: compareSchemaPairs(pairs, (grade) => grade.outcome !== 'exact'),
		},
	}
}

/** Computes how many cases of one arm end the same way in both column orders. */
export function computeSchemaConsistency(
	readings: readonly SchemaReading[],
	arm: SchemaArm,
): SchemaConsistency {
	const own = readings.filter(({ prompt }) => prompt.arm === arm)
	const endings = Map.groupBy(own, ({ prompt }) => prompt.case.id)
	const consistent = [...endings.values()].filter(
		(entries) =>
			new Set(
				entries.map(({ grade }) => JSON.stringify([grade.outcome, grade.decimal, grade.refusal])),
			).size === 1,
	)
	return {
		cases: endings.size,
		consistent: consistent.length,
		exact: consistent.filter((entries) => entries[0]?.grade.outcome === 'exact').length,
	}
}

/** Derives the verdict of `browser-1b-v3-eval-spec.md` §2.6.6 from the overall comparison. */
export function deriveSchemaVerdict(comparison: SchemaComparison): SchemaVerdict {
	const { positional, roles } = comparison.arms
	const fell = roles.signFlips < positional.signFlips
	const held = roles.wrongCommits <= positional.wrongCommits
	const passed = fell && held
	const recommendation = passed
		? 'Pass: sign flips fell and wrong commits did not rise. The role schema meets the G5 A/B gate.'
		: positional.signFlips === 0
			? 'Not passed: the positional control made no sign flip, so none could fall. The suite is too easy for this base to test the claim. Do not seal G5 on this run.'
			: 'Fail: stop. Do not seal v3. Return the G5 schema and its B5 programs to draft, and send the owner the transition table.'
	return {
		passed,
		recommendation,
		caveats: [
			'The two column orders of a case are not independent, so the overall p is optimistic. Read the p of each order beside it.',
			'The gate reads counts and needs no significant p. The suite is synthetic and is not a power-sized test.',
			...(roles.exact < positional.exact
				? [
						'The role schema has fewer exact answers than the control. Part of the drop in errors is refused or invalid output.',
					]
				: []),
			...(positional.truncated + roles.truncated > 0
				? ['Some completions reached the token cap. They are counted as they were written.']
				: []),
		],
	}
}
