import type {
	TabularAnswer,
	TabularCellOperand,
	TabularChangeStep,
	TabularDivideStep,
	TabularGoldAnswer,
	TabularItem,
	TabularProseOperand,
	TabularScale,
	TabularStep,
} from '../../studies/tabular/index.ts'
import { describe, expect, it } from 'vitest'
import {
	admitTabularText,
	computeTabularDigest,
	executeTabularAnswer,
	executeTabularText,
	gradePositionalText,
	gradeTabularText,
	isTabularItem,
	isTabularProgram,
	parsePositionalProgram,
	parseRational,
	parseTabularPhrase,
	renderRational,
	resolveTabularOperand,
	TABULAR_PURE_UNIT,
} from '../../studies/tabular/index.ts'

const ITEM: TabularItem = {
	question: 'What was the change in operating margin from FY2022 to FY2023?',
	periods: [
		{ label: 'FY2022', startDate: '2021-07-01', endDate: '2022-06-30' },
		{ label: 'FY2023', startDate: '2022-07-01', endDate: '2023-06-30' },
	],
	tables: [
		{
			id: 'income',
			unit: 'USD',
			scale: 'millions',
			columns: [
				{ id: 'FY2022', period: 'FY2022' },
				{ id: 'FY2023', period: 'FY2023' },
			],
			rows: [
				{ id: 'revenue', cells: ['1,000', '1,200'] },
				{ id: 'operating_income', cells: ['150', '216'] },
				{ id: 'net_income', cells: ['(50)', '20'] },
				{ id: 'discontinued', cells: ['0', '0'] },
				{ id: 'shares', unit: 'shares', cells: ['40', '50'] },
			],
		},
		{
			id: 'balance',
			unit: 'USD',
			scale: 'millions',
			columns: [{ id: 'FY2023', period: 'FY2023' }],
			rows: [
				{ id: 'cash', total: 'assets', cells: ['40'] },
				{ id: 'receivables', total: 'assets', cells: ['60'] },
				{ id: 'assets', cells: ['100'] },
			],
		},
		{
			id: 'rates',
			columns: [
				{ id: 'FY2022', period: 'FY2022' },
				{ id: 'FY2023', period: 'FY2023' },
			],
			rows: [{ id: 'margin', cells: ['15%', '18%'] }],
		},
		{
			id: 'exact',
			unit: 'USD',
			scale: 'ones',
			columns: [{ id: 'value' }],
			rows: [
				{ id: 'tenth', cells: ['0.1'] },
				{ id: 'fifth', cells: ['0.2'] },
				{ id: 'tie', cells: ['1.005'] },
				{ id: 'loss', cells: ['(1.005)'] },
				{ id: 'zero', cells: ['0'] },
				{ id: 'large', cells: ['9007199254740993'] },
			],
		},
	],
	passages: [
		{
			id: 'p1',
			text: 'Revenue rose to $1,200 million in FY2023 from $1,000 million in FY2022, the 2025 plan said.',
		},
	],
	precision: { digits: 2, rounding: 'half_away_from_zero' },
}

const QUARTERS: TabularItem = {
	question: 'What was the change in revenue from Q4 2023 to Q1 2024?',
	periods: [
		{ label: 'Q1 2024', startDate: '2024-01-01', endDate: '2024-03-31' },
		{ label: 'Q4 2023', startDate: '2023-10-01', endDate: '2023-12-31' },
		{ label: 'FY2023', startDate: '2023-01-01', endDate: '2023-12-31' },
	],
	tables: [
		{
			id: 'income',
			unit: 'USD',
			scale: 'millions',
			columns: [
				{ id: 'q1', period: 'Q1 2024' },
				{ id: 'q4', period: 'Q4 2023' },
				{ id: 'year', period: 'FY2023' },
				{ id: 'undated' },
			],
			rows: [{ id: 'revenue', cells: ['330', '300', '1,100', '10'] }],
		},
	],
	passages: [],
	precision: { digits: 2, rounding: 'half_away_from_zero' },
}

function buildQuarter(column: string, quote: string, period: string | null): TabularCellOperand {
	return { ...buildCell('income', 'revenue', column, quote), period }
}

function buildCell(table: string, row: string, column: string, quote: string): TabularCellOperand {
	return {
		source: 'cell',
		cell: { table, row, column },
		quote,
		period: column,
		unit: 'USD',
		scale: 'millions',
	}
}

function buildRate(column: string, quote: string): TabularCellOperand {
	return { ...buildCell('rates', 'margin', column, quote), unit: '%', scale: 'percent' }
}

function buildExact(row: string, quote: string): TabularCellOperand {
	return { ...buildCell('exact', row, 'value', quote), period: null, scale: 'ones' }
}

function buildProse(quote: string, period: string): TabularProseOperand {
	return {
		source: 'prose',
		passage: 'p1',
		quote,
		period,
		unit: 'USD',
		scale: 'millions',
	}
}

function buildAnswer(
	steps: readonly TabularStep[],
	scale: TabularScale,
	unit = 'USD',
): TabularAnswer {
	return { status: 'answer', steps, result: steps.at(-1)?.id ?? 's1', unit, scale }
}

const REVENUE_2022 = buildCell('income', 'revenue', 'FY2022', '1,000')
const REVENUE_2023 = buildCell('income', 'revenue', 'FY2023', '1,200')
const OPERATING_2022 = buildCell('income', 'operating_income', 'FY2022', '150')
const OPERATING_2023 = buildCell('income', 'operating_income', 'FY2023', '216')
const LOSS_2022 = buildCell('income', 'net_income', 'FY2022', '(50)')
const PROFIT_2023 = buildCell('income', 'net_income', 'FY2023', '20')
const ZERO_2022 = buildCell('income', 'discontinued', 'FY2022', '0')
const ZERO_2023 = buildCell('income', 'discontinued', 'FY2023', '0')
const SHARES_2023: TabularCellOperand = {
	...buildCell('income', 'shares', 'FY2023', '50'),
	unit: 'shares',
}
const CASH = buildCell('balance', 'cash', 'FY2023', '40')
const RECEIVABLES = buildCell('balance', 'receivables', 'FY2023', '60')
const ASSETS = buildCell('balance', 'assets', 'FY2023', '100')

const CHANGE: TabularChangeStep = {
	id: 's1',
	op: 'minus',
	from: REVENUE_2022,
	to: REVENUE_2023,
	relation: 'temporal',
	intent: 'change',
}

const GROWTH: TabularChangeStep = { ...CHANGE, op: 'percent_change' }

const COMPARISON: TabularChangeStep = {
	id: 's1',
	op: 'minus',
	from: OPERATING_2023,
	to: REVENUE_2023,
	relation: 'comparison',
	intent: 'change',
}

const MARGINS: readonly TabularStep[] = [
	{
		id: 's1',
		op: 'divide',
		numerator: OPERATING_2022,
		denominator: REVENUE_2022,
		relation: 'part_of_whole',
	},
	{
		id: 's2',
		op: 'divide',
		numerator: OPERATING_2023,
		denominator: REVENUE_2023,
		relation: 'part_of_whole',
	},
	{
		id: 's3',
		op: 'minus',
		from: { source: 'step', step: 's1' },
		to: { source: 'step', step: 's2' },
		relation: 'temporal',
		intent: 'change',
	},
]

const COMPARISON_GOLD: TabularGoldAnswer = {
	status: 'answer',
	value: '984',
	unit: 'USD',
	scale: 'millions',
	program: buildAnswer([COMPARISON], 'millions'),
}

describe('executeTabularAnswer', () => {
	it('executes a single-step difference and relative change', () => {
		expect(isTabularItem(ITEM)).toBe(true)
		expect(executeTabularAnswer(ITEM, buildAnswer([CHANGE], 'millions'))).toMatchObject({
			success: true,
			value: { decimal: '200.00', unit: 'USD', form: 'amount', scale: 'millions' },
		})
		expect(executeTabularAnswer(ITEM, buildAnswer([GROWTH], 'percent', '%'))).toMatchObject({
			success: true,
			value: { decimal: '20.00', unit: TABULAR_PURE_UNIT, form: 'ratio', scale: 'percent' },
		})
	})

	it('executes a multi-step operating margin change in percentage points', () => {
		const program = buildAnswer(MARGINS, 'percentage_points', 'pp')

		expect(isTabularProgram(program)).toBe(true)
		expect(executeTabularAnswer(ITEM, program)).toMatchObject({
			success: true,
			value: {
				value: { num: 3n, den: 100n },
				decimal: '3.00',
				form: 'difference',
				uses: { reversals: 0, intrinsics: 0 },
			},
		})
	})

	it('refuses a step graph that leaves a step unused or names a later step', () => {
		const unused = buildAnswer([CHANGE, { ...GROWTH, id: 's2' }], 'percent', '%')
		const forward = buildAnswer(MARGINS.toReversed(), 'percentage_points', 'pp')

		expect(isTabularProgram(unused)).toBe(false)
		expect(executeTabularAnswer(ITEM, unused)).toMatchObject({
			success: false,
			error: { code: 'invalid_program' },
		})
		expect(executeTabularAnswer(ITEM, { ...forward, result: 's3' })).toMatchObject({
			success: false,
			error: { code: 'invalid_program' },
		})
	})

	it('refuses reversed temporal roles and negates a comparison exactly on a role swap', () => {
		const reversed = buildAnswer([{ ...CHANGE, from: REVENUE_2023, to: REVENUE_2022 }], 'millions')
		const swapped = buildAnswer(
			[{ ...COMPARISON, from: REVENUE_2023, to: OPERATING_2023 }],
			'millions',
		)

		expect(executeTabularAnswer(ITEM, reversed)).toMatchObject({
			success: false,
			error: { code: 'role_period_inverted', step: 's1' },
		})
		expect(executeTabularAnswer(ITEM, buildAnswer([COMPARISON], 'millions'))).toMatchObject({
			success: true,
			value: { value: { num: 984_000_000n, den: 1n }, decimal: '984.00' },
		})
		expect(executeTabularAnswer(ITEM, swapped)).toMatchObject({
			success: true,
			value: { value: { num: -984_000_000n, den: 1n }, decimal: '-984.00' },
		})
	})

	it('admits a reverse temporal reading only for a question worded backward', () => {
		const program = buildAnswer(
			[{ ...CHANGE, from: REVENUE_2023, to: REVENUE_2022, relation: 'reverse_temporal' }],
			'millions',
		)
		const backward = { ...ITEM, question: 'What was the change from FY2023 to FY2022?' }

		expect(executeTabularAnswer(ITEM, program)).toMatchObject({
			success: false,
			error: { code: 'role_period_inverted' },
		})
		expect(executeTabularAnswer(backward, program)).toMatchObject({
			success: true,
			value: { decimal: '-200.00', uses: { reversals: 1 } },
		})
	})

	it('refuses reversed temporal roles that pass through lookup steps', () => {
		const program = buildAnswer(
			[
				{ id: 's1', op: 'lookup', value: REVENUE_2023 },
				{ id: 's2', op: 'lookup', value: REVENUE_2022 },
				{
					...CHANGE,
					id: 's3',
					from: { source: 'step', step: 's1' },
					to: { source: 'step', step: 's2' },
				},
			],
			'millions',
		)
		const mislabeled = buildAnswer(
			[
				{ id: 's1', op: 'lookup', value: REVENUE_2022 },
				{ id: 's2', op: 'lookup', value: REVENUE_2023 },
				{
					...COMPARISON,
					id: 's3',
					from: { source: 'step', step: 's1' },
					to: { source: 'step', step: 's2' },
				},
			],
			'millions',
		)

		expect(executeTabularAnswer(ITEM, program)).toMatchObject({
			success: false,
			error: { code: 'role_period_inverted', step: 's3' },
		})
		expect(executeTabularAnswer(ITEM, mislabeled)).toMatchObject({
			success: false,
			error: { code: 'comparison_mislabeled', step: 's3' },
		})
	})

	it('propagates the interval, unit, and scale of a lookup to the step that reads it', () => {
		const amounts = buildAnswer(
			[
				{ id: 's1', op: 'lookup', value: REVENUE_2022 },
				{ id: 's2', op: 'lookup', value: REVENUE_2023 },
				{
					...CHANGE,
					id: 's3',
					from: { source: 'step', step: 's1' },
					to: { source: 'step', step: 's2' },
				},
			],
			'millions',
		)
		const units = buildAnswer(
			[
				{ id: 's1', op: 'lookup', value: SHARES_2023 },
				{ id: 's2', op: 'lookup', value: REVENUE_2023 },
				{
					...COMPARISON,
					id: 's3',
					from: { source: 'step', step: 's1' },
					to: { source: 'step', step: 's2' },
				},
			],
			'millions',
		)

		expect(executeTabularAnswer(ITEM, amounts)).toMatchObject({
			success: true,
			value: {
				decimal: '200.00',
				trace: [
					{ quantity: { unit: 'USD', scale: 'millions', interval: { endDate: '2022-06-30' } } },
					{ quantity: { unit: 'USD', scale: 'millions', interval: { endDate: '2023-06-30' } } },
					{
						quantity: {
							unit: 'USD',
							scale: 'millions',
							interval: { startDate: '2021-07-01', endDate: '2023-06-30' },
						},
					},
				],
			},
		})
		expect(executeTabularAnswer(ITEM, units)).toMatchObject({
			success: false,
			error: { code: 'unit_mismatch', step: 's3' },
		})
	})

	it('reports two percent cells as percentage points and their relative change as percent', () => {
		const from = buildRate('FY2022', '15%')
		const to = buildRate('FY2023', '18%')
		const points: TabularChangeStep = { ...CHANGE, from, to }
		const relative: TabularChangeStep = { ...GROWTH, from, to }

		expect(
			executeTabularAnswer(ITEM, buildAnswer([points], 'percentage_points', '%')),
		).toMatchObject({ success: true, value: { decimal: '3.00', form: 'percentage_points' } })
		expect(executeTabularAnswer(ITEM, buildAnswer([points], 'percent', '%'))).toMatchObject({
			success: false,
			error: { code: 'percent_kind_mismatch' },
		})
		expect(executeTabularAnswer(ITEM, buildAnswer([relative], 'percent', '%'))).toMatchObject({
			success: true,
			value: { decimal: '20.00', form: 'ratio' },
		})
		expect(
			executeTabularAnswer(ITEM, buildAnswer([relative], 'percentage_points', '%')),
		).toMatchObject({ success: false, error: { code: 'percent_kind_mismatch' } })
	})

	it('displays a difference of ratios 100 times larger in points and never as percent', () => {
		expect(executeTabularAnswer(ITEM, buildAnswer(MARGINS, 'ones', 'ratio'))).toMatchObject({
			success: true,
			value: { decimal: '0.03' },
		})
		expect(executeTabularAnswer(ITEM, buildAnswer(MARGINS, 'basis_points', 'bps'))).toMatchObject({
			success: true,
			value: { decimal: '300.00' },
		})
		expect(executeTabularAnswer(ITEM, buildAnswer(MARGINS, 'percent', '%'))).toMatchObject({
			success: false,
			error: { code: 'percent_kind_mismatch' },
		})
	})

	it('refuses a relative change from a negative or zero base', () => {
		const negative: TabularChangeStep = { ...GROWTH, from: LOSS_2022, to: PROFIT_2023 }
		const zero: TabularChangeStep = { ...GROWTH, from: ZERO_2022, to: PROFIT_2023 }

		expect(executeTabularAnswer(ITEM, buildAnswer([negative], 'percent', '%'))).toMatchObject({
			success: false,
			error: { code: 'negative_base' },
		})
		expect(executeTabularAnswer(ITEM, buildAnswer([zero], 'percent', '%'))).toMatchObject({
			success: false,
			error: { code: 'undefined_operation' },
		})
		expect(
			executeTabularAnswer(
				ITEM,
				buildAnswer([{ ...CHANGE, from: LOSS_2022, to: PROFIT_2023 }], 'millions'),
			),
		).toMatchObject({ success: true, value: { decimal: '70.00' } })
	})

	it('admits a part of its declared total and refuses every other part of whole reading', () => {
		const share: TabularDivideStep = {
			id: 's1',
			op: 'divide',
			numerator: CASH,
			denominator: ASSETS,
			relation: 'part_of_whole',
		}

		expect(executeTabularAnswer(ITEM, buildAnswer([share], 'percent', '%'))).toMatchObject({
			success: true,
			value: { decimal: '40.00' },
		})
		expect(
			executeTabularAnswer(
				ITEM,
				buildAnswer([{ ...share, numerator: ASSETS, denominator: CASH }], 'percent', '%'),
			),
		).toMatchObject({ success: false, error: { code: 'part_exceeds_whole' } })
		expect(
			executeTabularAnswer(
				ITEM,
				buildAnswer([{ ...share, denominator: RECEIVABLES }], 'percent', '%'),
			),
		).toMatchObject({ success: false, error: { code: 'total_mismatch' } })
		expect(
			executeTabularAnswer(
				ITEM,
				buildAnswer(
					[{ ...share, numerator: REVENUE_2023, denominator: OPERATING_2023 }],
					'percent',
					'%',
				),
			),
		).toMatchObject({ success: false, error: { code: 'part_exceeds_whole' } })
	})

	it('refuses a plain ratio for a question that asks for a part of a whole', () => {
		const item = { ...ITEM, question: 'What percentage of total assets was cash in FY2023?' }
		const program = buildAnswer(
			[{ id: 's1', op: 'divide', numerator: CASH, denominator: ASSETS, relation: 'ratio' }],
			'percent',
			'%',
		)

		expect(executeTabularAnswer(item, program)).toMatchObject({
			success: false,
			error: { code: 'relation_mismatch' },
		})
	})

	it('refuses a division by zero', () => {
		const ratio = buildAnswer(
			[
				{
					id: 's1',
					op: 'divide',
					numerator: REVENUE_2022,
					denominator: ZERO_2022,
					relation: 'ratio',
				},
			],
			'ones',
			'ratio',
		)
		const empty = buildAnswer(
			[
				{
					id: 's1',
					op: 'divide',
					numerator: ZERO_2023,
					denominator: ZERO_2023,
					relation: 'part_of_whole',
				},
			],
			'percent',
			'%',
		)

		expect(executeTabularAnswer(ITEM, ratio)).toMatchObject({
			success: false,
			error: { code: 'undefined_operation' },
		})
		expect(executeTabularAnswer(ITEM, empty)).toMatchObject({
			success: false,
			error: { code: 'undefined_operation' },
		})
	})

	it('adds decimals and large integers without binary floating point drift', () => {
		const exact: TabularItem = { ...ITEM, precision: { digits: 20, rounding: 'half_even' } }
		const small = buildAnswer(
			[{ id: 's1', op: 'add', operands: [buildExact('tenth', '0.1'), buildExact('fifth', '0.2')] }],
			'ones',
		)
		const large = buildAnswer(
			[
				{
					id: 's1',
					op: 'add',
					operands: [buildExact('large', '9007199254740993'), buildExact('zero', '0')],
				},
			],
			'ones',
		)

		expect(executeTabularAnswer(exact, small)).toMatchObject({
			success: true,
			value: { value: { num: 3n, den: 10n }, decimal: '0.30000000000000000000' },
		})
		expect(executeTabularAnswer(ITEM, large)).toMatchObject({
			success: true,
			value: { decimal: '9007199254740993.00' },
		})
	})

	it('rounds a tie at display by the item rounding rule', () => {
		const even: TabularItem = { ...ITEM, precision: { digits: 2, rounding: 'half_even' } }
		const gain = buildAnswer(
			[{ id: 's1', op: 'lookup', value: buildExact('tie', '1.005') }],
			'ones',
		)
		const loss = buildAnswer(
			[{ id: 's1', op: 'lookup', value: buildExact('loss', '(1.005)') }],
			'ones',
		)

		expect(executeTabularAnswer(ITEM, gain)).toMatchObject({ value: { decimal: '1.01' } })
		expect(executeTabularAnswer(ITEM, loss)).toMatchObject({ value: { decimal: '-1.01' } })
		expect(executeTabularAnswer(even, gain)).toMatchObject({ value: { decimal: '1.00' } })
		expect(executeTabularAnswer(even, loss)).toMatchObject({ value: { decimal: '-1.00' } })
	})
})

describe('executeTabularAnswer periods and operators', () => {
	const later = buildQuarter('q1', '330', 'Q1 2024')
	const earlier = buildQuarter('q4', '300', 'Q4 2023')

	it('orders Q4 2023 before Q1 2024 by date, not by label', () => {
		const forward = buildAnswer([{ ...CHANGE, from: earlier, to: later }], 'millions')
		const reversed = buildAnswer([{ ...CHANGE, from: later, to: earlier }], 'millions')

		expect(executeTabularAnswer(QUARTERS, forward)).toMatchObject({
			success: true,
			value: { decimal: '30.00' },
		})
		expect(executeTabularAnswer(QUARTERS, reversed)).toMatchObject({
			success: false,
			error: { code: 'role_period_inverted' },
		})
	})

	it('refuses temporal roles of different lengths or without a period', () => {
		const year = buildQuarter('year', '1,100', 'FY2023')
		const undated = buildQuarter('undated', '10', null)

		expect(
			executeTabularAnswer(
				QUARTERS,
				buildAnswer([{ ...CHANGE, from: year, to: later }], 'millions'),
			),
		).toMatchObject({ success: false, error: { code: 'period_duration_mismatch' } })
		expect(
			executeTabularAnswer(
				QUARTERS,
				buildAnswer([{ ...CHANGE, from: undated, to: later }], 'millions'),
			),
		).toMatchObject({ success: false, error: { code: 'role_period_missing' } })
	})

	it('averages its operands', () => {
		const program = buildAnswer(
			[{ id: 's1', op: 'average', operands: [REVENUE_2022, REVENUE_2023] }],
			'millions',
		)

		expect(executeTabularAnswer(ITEM, program)).toMatchObject({
			success: true,
			value: { decimal: '1100.00', unit: 'USD', form: 'amount' },
		})
	})

	it('divides per unit only across two different units', () => {
		const step: TabularDivideStep = {
			id: 's1',
			op: 'divide',
			numerator: REVENUE_2023,
			denominator: SHARES_2023,
			relation: 'per_unit',
		}

		expect(executeTabularAnswer(ITEM, buildAnswer([step], 'ones', 'USD/share'))).toMatchObject({
			success: true,
			value: { decimal: '24.00', unit: 'USD/share' },
		})
		expect(
			executeTabularAnswer(
				ITEM,
				buildAnswer([{ ...step, denominator: REVENUE_2022 }], 'ones', 'ratio'),
			),
		).toMatchObject({ success: false, error: { code: 'unit_mismatch' } })
	})
})

describe('computeTabularDigest', () => {
	it('ignores key order and step ids, and changes with the roles', () => {
		const program = buildAnswer([CHANGE], 'millions')
		const reordered: TabularAnswer = {
			scale: 'millions',
			unit: 'USD',
			result: 's7',
			steps: [
				{
					intent: 'change',
					relation: 'temporal',
					to: REVENUE_2023,
					from: REVENUE_2022,
					op: 'minus',
					id: 's7',
				},
			],
			status: 'answer',
		}
		const swapped = buildAnswer([{ ...CHANGE, from: REVENUE_2023, to: REVENUE_2022 }], 'millions')
		const digest = computeTabularDigest(program)

		expect(digest).toMatch(/^[0-9a-f]{64}$/u)
		expect(computeTabularDigest(reordered)).toBe(digest)
		expect(computeTabularDigest(swapped)).not.toBe(digest)
		expect(executeTabularAnswer(ITEM, program)).toMatchObject({ value: { digest } })
	})

	it('ignores a percent scale marker', () => {
		const share: TabularDivideStep = {
			id: 's1',
			op: 'divide',
			numerator: CASH,
			denominator: ASSETS,
			relation: 'part_of_whole',
		}
		const marked = buildAnswer(
			[
				share,
				{
					id: 's2',
					op: 'multiply',
					operands: [
						{ source: 'step', step: 's1' },
						{ source: 'intrinsic', value: 100, purpose: 'percent_scale' },
					],
				},
			],
			'percent',
			'%',
		)

		expect(computeTabularDigest(marked)).toBe(
			computeTabularDigest(buildAnswer([share], 'percent', '%')),
		)
	})
})

describe('parseTabularPhrase', () => {
	it.each([
		['twenty-five', 25n, 1n, 'ones'],
		['one hundred and five', 105n, 1n, 'ones'],
		['two thousand three hundred', 2_300n, 1n, 'ones'],
		['three million', 3_000_000n, 1n, 'millions'],
		['five percent', 1n, 20n, 'percent'],
	])('reads %s', (text, num, den, scale) => {
		expect(parseTabularPhrase(text)).toEqual({ value: { num, den }, scale })
	})

	it.each(['hundred five', 'million three', 'twenty twelve'])('refuses %s', (text) => {
		expect(parseTabularPhrase(text)).toBeUndefined()
	})

	it('resolves number words quoted from the question', () => {
		const item = { ...ITEM, question: 'What if revenue grew by three million?' }

		expect(
			resolveTabularOperand(item, { source: 'question', quote: 'three million' }, []),
		).toMatchObject({
			success: true,
			value: { quantity: { value: { num: 3_000_000n, den: 1n }, unit: TABULAR_PURE_UNIT } },
		})
	})
})

describe('renderRational', () => {
	it('renders a value that rounds to zero without a sign', () => {
		const value = parseRational('-0.001')

		expect(value).toEqual({ num: -1n, den: 1000n })
		expect(value === undefined ? '' : renderRational(value, 2, 'half_even')).toBe('0.00')
	})
})

describe('resolveTabularOperand', () => {
	it('refuses a bare year quoted from the question or a passage', () => {
		const item = { ...ITEM, question: 'What is the plan for 2025?' }

		expect(resolveTabularOperand(item, { source: 'question', quote: '2025' }, [])).toMatchObject({
			success: false,
			error: { code: 'year_constant' },
		})
		expect(
			resolveTabularOperand(
				ITEM,
				{ ...buildProse('2025', 'FY2023'), unit: 'ratio', scale: 'ones' },
				[],
			),
		).toMatchObject({ success: false, error: { code: 'year_constant' } })
	})

	it('refuses a quote that slices part of a number', () => {
		const item = { ...ITEM, question: 'What is the plan for 2025?' }

		expect(resolveTabularOperand(item, { source: 'question', quote: '25' }, [])).toMatchObject({
			success: false,
			error: { code: 'constant_not_in_question' },
		})
		expect(resolveTabularOperand(item, { source: 'question', quote: '20' }, [])).toMatchObject({
			success: false,
			error: { code: 'constant_not_in_question' },
		})
		expect(
			resolveTabularOperand(
				ITEM,
				{ ...buildProse('25', 'FY2023'), unit: 'ratio', scale: 'ones' },
				[],
			),
		).toMatchObject({ success: false, error: { code: 'constant_not_in_passage' } })
	})

	it('resolves a prose operand to the exact span of its passage', () => {
		const resolved = resolveTabularOperand(ITEM, buildProse('$1,200 million', 'FY2023'), [])
		const text = ITEM.passages[0]?.text ?? ''

		expect(resolved).toMatchObject({
			success: true,
			value: { quantity: { value: { num: 1_200_000_000n, den: 1n }, unit: 'USD' } },
		})
		expect(
			resolved.success ? text.slice(resolved.value.start, resolved.value.end) : undefined,
		).toBe('$1,200 million')
	})

	it('refuses a prose operand that differs from its passage', () => {
		const operand = buildProse('$1,200 million', 'FY2023')

		for (const quote of ['$1,300 million', '1200 million', '$1,200', '200 million']) {
			expect(resolveTabularOperand(ITEM, { ...operand, quote }, [])).toMatchObject({
				success: false,
				error: { code: 'constant_not_in_passage' },
			})
		}
		expect(resolveTabularOperand(ITEM, { ...operand, period: 'FY2021' }, [])).toMatchObject({
			success: false,
			error: { code: 'period_mismatch' },
		})
		expect(resolveTabularOperand(ITEM, { ...operand, scale: 'thousands' }, [])).toMatchObject({
			success: false,
			error: { code: 'scale_mismatch' },
		})
		expect(resolveTabularOperand(ITEM, { ...operand, unit: 'EUR' }, [])).toMatchObject({
			success: false,
			error: { code: 'unit_mismatch' },
		})
		expect(resolveTabularOperand(ITEM, { ...operand, passage: 'p2' }, [])).toMatchObject({
			success: false,
			error: { code: 'missing_passage' },
		})
	})

	it('refuses an intrinsic value paired with the purpose of another constant', () => {
		expect(
			resolveTabularOperand(ITEM, { source: 'intrinsic', value: 100, purpose: 'unity' }, []),
		).toMatchObject({ success: false, error: { code: 'invalid_program' } })
	})
})

describe('executeTabularText', () => {
	it('accepts a listed intrinsic with its purpose and marks the ratio as percent', () => {
		const program = buildAnswer(
			[
				{
					id: 's1',
					op: 'divide',
					numerator: OPERATING_2023,
					denominator: REVENUE_2023,
					relation: 'part_of_whole',
				},
				{
					id: 's2',
					op: 'multiply',
					operands: [
						{ source: 'step', step: 's1' },
						{ source: 'intrinsic', value: 100, purpose: 'percent_scale' },
					],
				},
			],
			'percent',
			'%',
		)

		expect(executeTabularText(ITEM, JSON.stringify(program))).toMatchObject({
			status: 'answer',
			execution: { decimal: '18.00', form: 'percent', uses: { intrinsics: 1 } },
		})
	})

	it('refuses an intrinsic that omits its purpose or names an unlisted constant', () => {
		const operands = [
			{ source: 'intrinsic', value: 100 },
			{ source: 'intrinsic', value: 3, purpose: 'unity' },
			{ source: 'intrinsic', value: 100, purpose: 'unity' },
		]

		for (const operand of operands) {
			const text = JSON.stringify({
				status: 'answer',
				steps: [{ id: 's1', op: 'multiply', operands: [REVENUE_2023, operand] }],
				result: 's1',
				unit: 'USD',
				scale: 'millions',
			})

			expect(executeTabularText(ITEM, text)).toMatchObject({
				status: 'refused',
				refusal: { code: 'invalid_program' },
			})
		}
	})
})

describe('admitTabularText', () => {
	it('refuses legacy positional operands on every asymmetric operator', () => {
		const pair = [REVENUE_2022, REVENUE_2023]
		const steps = [
			{ id: 's1', op: 'minus', args: pair },
			{ id: 's1', op: 'divide', operands: pair },
			{ id: 's1', op: 'percent_change', args: pair },
		]

		for (const step of steps) {
			const text = JSON.stringify({
				status: 'answer',
				steps: [step],
				result: 's1',
				unit: 'USD',
				scale: 'millions',
			})

			expect(admitTabularText(text)).toMatchObject({
				success: false,
				error: { code: 'positional_operands' },
			})
		}
		expect(parsePositionalProgram('{"op":"minus","args":[1,2]}')).toMatchObject({
			status: 'answer',
		})
		expect(admitTabularText('{"op":"minus","args":[1,2]}')).toMatchObject({
			success: false,
			error: { code: 'positional_operands' },
		})
	})

	it('refuses text that names one key two times', () => {
		const text = JSON.stringify(buildAnswer([CHANGE], 'millions'))
		const repeated = text.replace('{', '{"status":"answer",')

		expect(admitTabularText(text)).toMatchObject({ success: true })
		expect(admitTabularText(repeated)).toMatchObject({
			success: false,
			error: { code: 'invalid_program' },
		})
	})

	it('refuses an operand that lacks source or carries kind', () => {
		const { source, ...bare } = REVENUE_2023
		const operands = [bare, { ...bare, kind: source }, { ...REVENUE_2023, kind: source }]

		for (const value of operands) {
			const text = JSON.stringify({
				status: 'answer',
				steps: [{ id: 's1', op: 'lookup', value }],
				result: 's1',
				unit: 'USD',
				scale: 'millions',
			})

			expect(admitTabularText(text)).toMatchObject({
				success: false,
				error: { code: 'invalid_program' },
			})
		}
		expect(
			admitTabularText(
				JSON.stringify(buildAnswer([{ id: 's1', op: 'lookup', value: REVENUE_2023 }], 'millions')),
			),
		).toMatchObject({ success: true })
	})
})

describe('gradeTabularText', () => {
	it('grades a matching answer as exact', () => {
		const text = JSON.stringify(buildAnswer([COMPARISON], 'millions'))

		expect(gradeTabularText(ITEM, COMPARISON_GOLD, text)).toEqual({
			outcome: 'exact',
			signFlip: false,
			decimal: '984.00',
		})
	})

	it('marks a swapped comparison as a sign flip with reversed operands', () => {
		const text = JSON.stringify(
			buildAnswer([{ ...COMPARISON, from: REVENUE_2023, to: OPERATING_2023 }], 'millions'),
		)

		expect(gradeTabularText(ITEM, COMPARISON_GOLD, text)).toEqual({
			outcome: 'wrong_commit',
			signFlip: true,
			bucket: 'reversed_operands',
			decimal: '-984.00',
		})
	})

	it('marks an opposite intent as a sign flip with the wrong intent', () => {
		const gold: TabularGoldAnswer = {
			status: 'answer',
			value: '200',
			unit: 'USD',
			scale: 'millions',
		}
		const text = JSON.stringify(buildAnswer([{ ...CHANGE, intent: 'decrease' }], 'millions'))

		expect(gradeTabularText(ITEM, gold, text)).toMatchObject({
			outcome: 'wrong_commit',
			signFlip: true,
			bucket: 'wrong_intent',
		})
	})

	it('gates reversed temporal roles instead of grading a sign flip', () => {
		const text = JSON.stringify(
			buildAnswer([{ ...CHANGE, from: REVENUE_2023, to: REVENUE_2022 }], 'millions'),
		)

		expect(gradeTabularText(ITEM, COMPARISON_GOLD, text)).toEqual({
			outcome: 'gated_refusal',
			signFlip: false,
			bucket: 'reversed_operands',
			refusal: 'role_period_inverted',
		})
	})

	it('credits an abstention on a negative base and buckets an attempted answer as missed', () => {
		const gold = { status: 'abstain', reason: 'undefined_base' } as const
		const abstention = JSON.stringify({
			status: 'abstain',
			reason: 'undefined_base',
			evidence: [LOSS_2022.cell],
		})
		const attempt = JSON.stringify(
			buildAnswer([{ ...GROWTH, from: LOSS_2022, to: PROFIT_2023 }], 'percent', '%'),
		)

		expect(gradeTabularText(ITEM, gold, abstention)).toEqual({
			outcome: 'correct_abstain',
			signFlip: false,
		})
		expect(gradeTabularText(ITEM, gold, attempt)).toEqual({
			outcome: 'gated_refusal',
			signFlip: false,
			bucket: 'missed_abstain',
			refusal: 'negative_base',
		})
		expect(gradeTabularText(ITEM, COMPARISON_GOLD, abstention)).toMatchObject({
			outcome: 'false_abstain',
		})
	})
})

describe('gradePositionalText', () => {
	it('marks swapped positional operands as a sign flip with reversed operands', () => {
		expect(
			gradePositionalText(ITEM, COMPARISON_GOLD, '{"op":"subtract","operands":[216,1200]}'),
		).toEqual({
			outcome: 'wrong_commit',
			signFlip: true,
			bucket: 'reversed_operands',
			decimal: '-984.00',
		})
		expect(
			gradePositionalText(ITEM, COMPARISON_GOLD, '{"op":"subtract","operands":[1200,216]}'),
		).toEqual({ outcome: 'exact', signFlip: false, decimal: '984.00' })
	})
})
