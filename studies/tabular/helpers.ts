import type { Failure, Result } from '@orkestrel/contract'
import type { CardBucket } from '../eval/types.ts'
import type {
	TabularAnswer,
	TabularCell,
	TabularCellOperand,
	TabularChangeStep,
	TabularColumn,
	TabularCommutativeStep,
	TabularDisposition,
	TabularDivideStep,
	TabularExecution,
	TabularForm,
	TabularGold,
	TabularGoldAnswer,
	TabularGrade,
	TabularIntent,
	TabularInterval,
	TabularItem,
	TabularOperand,
	TabularOperandTrace,
	TabularOrigin,
	TabularOutcome,
	TabularPassage,
	TabularPositionalStep,
	TabularPrecision,
	TabularProgram,
	TabularProseOperand,
	TabularQuantity,
	TabularRational,
	TabularRefusal,
	TabularRefusalCode,
	TabularRounding,
	TabularRow,
	TabularScale,
	TabularSpan,
	TabularStep,
	TabularTable,
	TabularToken,
	TabularTrace,
} from './types.ts'
import {
	canonicalStringify,
	escapeRegExp,
	failure,
	isArray,
	isRecord,
	isString,
	parseJSON,
	success,
} from '@orkestrel/contract'
import { InferError } from '@orkestrel/infer'
import { computeStudyTextSHA256 } from '../shared/helpers.ts'
import {
	TABULAR_ASYMMETRIC_OPS,
	TABULAR_CURRENCIES,
	TABULAR_DAY_MS,
	TABULAR_DURATION_TOLERANCE,
	TABULAR_FORM_SCALES,
	TABULAR_INTENTS,
	TABULAR_INTRINSICS,
	TABULAR_KEY_PATTERN,
	TABULAR_NUMBER_PATTERN,
	TABULAR_PART_PATTERN,
	TABULAR_POSITIONAL_KEYS,
	TABULAR_PURE_NAMES,
	TABULAR_PURE_UNIT,
	TABULAR_REFUSAL_BUCKETS,
	TABULAR_SCALE_FACTORS,
	TABULAR_SCALES,
	TABULAR_SCHEMA,
	TABULAR_TAIL_PATTERN,
	TABULAR_TEXT_LIMIT,
	TABULAR_YEAR_CEILING,
	TABULAR_YEAR_FLOOR,
} from './constants.ts'
import {
	parsePositionalProgram,
	parseRational,
	parseTabularCell,
	parseTabularDisplay,
	parseTabularFigure,
	parseTabularPhrase,
} from './parsers.ts'
import { isTabularItem, isTabularStructure } from './validators.ts'

/** Computes the greatest common divisor of two integers, never negative. */
export function computeDivisor(left: bigint, right: bigint): bigint {
	const magnitude = left < 0n ? -left : left
	return right === 0n ? magnitude : computeDivisor(right, magnitude % right)
}

/**
 * Builds a fraction in lowest terms with a positive denominator.
 *
 * @throws {InferError} Thrown with code `ARGUMENT` when `den` is zero
 */
export function buildRational(num: bigint, den: bigint): TabularRational {
	if (den === 0n) {
		throw new InferError('A fraction must have a non-zero denominator.', { code: 'ARGUMENT' })
	}
	const divisor = computeDivisor(num, den)
	const signed = den < 0n ? -divisor : divisor
	return { num: num / signed, den: den / signed }
}

/** Adds two fractions exactly. */
export function addRationals(left: TabularRational, right: TabularRational): TabularRational {
	return buildRational(left.num * right.den + right.num * left.den, left.den * right.den)
}

/** Subtracts `right` from `left` exactly. */
export function subtractRationals(left: TabularRational, right: TabularRational): TabularRational {
	return buildRational(left.num * right.den - right.num * left.den, left.den * right.den)
}

/** Multiplies two fractions exactly. */
export function multiplyRationals(left: TabularRational, right: TabularRational): TabularRational {
	return buildRational(left.num * right.num, left.den * right.den)
}

/**
 * Divides `left` by `right` exactly.
 *
 * @throws {InferError} Thrown with code `ARGUMENT` when `right` is zero
 */
export function divideRationals(left: TabularRational, right: TabularRational): TabularRational {
	return buildRational(left.num * right.den, left.den * right.num)
}

/** Computes the difference of two fractions over a common positive denominator, whose sign orders them. */
export function compareRationals(left: TabularRational, right: TabularRational): bigint {
	return left.num * right.den - right.num * left.den
}

/**
 * Rounds a fraction to `digits` decimals and returns it as a count of the last decimal place.
 *
 * @example
 * ```ts
 * roundRational({ num: -5n, den: 2n }, 0, 'half_away_from_zero') // -3n
 * roundRational({ num: -5n, den: 2n }, 0, 'half_even') // -2n
 * ```
 */
export function roundRational(
	value: TabularRational,
	digits: number,
	rounding: TabularRounding,
): bigint {
	const negative = value.num < 0n
	const scaled = (negative ? -value.num : value.num) * 10n ** BigInt(digits)
	const floor = scaled / value.den
	const twice = (scaled % value.den) * 2n
	const tied = twice === value.den
	const raised =
		twice > value.den || (tied && (rounding === 'half_away_from_zero' || floor % 2n === 1n))
	const magnitude = raised ? floor + 1n : floor
	return negative ? -magnitude : magnitude
}

/** Renders a fraction as a decimal with exactly `digits` decimals. A value that rounds to zero has no sign. */
export function renderRational(
	value: TabularRational,
	digits: number,
	rounding: TabularRounding,
): string {
	const rounded = roundRational(value, digits, rounding)
	const text = String(rounded < 0n ? -rounded : rounded).padStart(digits + 1, '0')
	const split = text.length - digits
	const whole = text.slice(0, split)
	const sign = rounded < 0n ? '-' : ''
	return digits === 0 ? `${sign}${whole}` : `${sign}${whole}.${text.slice(split)}`
}

/** Renders a fraction as `num/den`, which JSON can carry. */
export function renderFraction(value: TabularRational): string {
	return `${value.num}/${value.den}`
}

/** Builds the failed result of a refusal. */
export function refuseTabular(code: TabularRefusalCode, message: string): Failure<TabularRefusal> {
	return failure({ code, message })
}

/** Computes the count of UTC days from the epoch to a calendar date. */
export function computeEpochDay(date: string): number {
	return Date.parse(`${date}T00:00:00.000Z`) / TABULAR_DAY_MS
}

/** Builds the canonical interval of two dates. Equal dates are a point in time. */
export function buildTabularInterval(startDate: string, endDate: string): TabularInterval {
	const days = computeEpochDay(endDate) - computeEpochDay(startDate)
	return { startDate, endDate, durationDays: days === 0 ? 0 : days + 1 }
}

/** Checks whether two intervals have the same dates. Two absent intervals are not equal. */
export function matchesTabularInterval(
	left: TabularInterval | undefined,
	right: TabularInterval | undefined,
): boolean {
	return (
		left !== undefined &&
		right !== undefined &&
		computeEpochDay(left.startDate) === computeEpochDay(right.startDate) &&
		computeEpochDay(left.endDate) === computeEpochDay(right.endDate)
	)
}

/** Checks whether `left` both starts and ends before `right`. */
export function matchesEarlierInterval(left: TabularInterval, right: TabularInterval): boolean {
	return (
		computeEpochDay(left.startDate) < computeEpochDay(right.startDate) &&
		computeEpochDay(left.endDate) < computeEpochDay(right.endDate)
	)
}

/** Resolves a period label to its interval. A label is only looked up, never compared or ordered. */
export function resolveTabularPeriod(
	item: TabularItem,
	label: string | null | undefined,
): TabularInterval | undefined {
	const period = item.periods.find((entry) => entry.label === label)
	return period === undefined ? undefined : buildTabularInterval(period.startDate, period.endDate)
}

/** Checks that an item aligns its cells, orders its dates, and declares each period it names one time. */
export function matchesItemPeriods(item: TabularItem): boolean {
	const labels = new Set(item.periods.map((period) => period.label))
	const named = [
		...item.passages.map((passage) => passage.period),
		...item.tables.flatMap((table) => [
			table.period,
			...table.columns.map((column) => column.period),
			...table.rows.map((row) => row.period),
		]),
	]
	return (
		labels.size === item.periods.length &&
		named.every((label) => label === undefined || labels.has(label)) &&
		item.periods.every(
			(period) => computeEpochDay(period.startDate) <= computeEpochDay(period.endDate),
		) &&
		item.tables.every((table) =>
			table.rows.every((row) => row.cells.length === table.columns.length),
		)
	)
}

/** Normalizes one unit name: upper case for a currency, else lower case and singular. */
export function normalizeUnitName(name: string): string {
	const trimmed = name.trim().replaceAll(/\s+/gu, ' ')
	const code = trimmed.toUpperCase()
	if (Object.values(TABULAR_CURRENCIES).some((codes) => codes.includes(code))) return code
	const lower = trimmed.toLowerCase()
	if (TABULAR_PURE_NAMES.includes(lower)) return TABULAR_PURE_UNIT
	const singular =
		lower.length > 4 && lower.endsWith('ies')
			? `${lower.slice(0, -3)}y`
			: lower.length > 3 && /[^su]s$/u.test(lower)
				? lower.slice(0, -1)
				: lower
	return TABULAR_PURE_NAMES.includes(singular) ? TABULAR_PURE_UNIT : singular
}

/** Splits a unit such as `USD/share` into its numerator and denominator names. */
export function extractUnitNames(unit: string): readonly [readonly string[], readonly string[]] {
	const [head = '', ...tail] = unit.replaceAll(/\s+per\s+/giu, '/').split('/')
	return [
		head
			.split('*')
			.map(normalizeUnitName)
			.filter((name) => name !== TABULAR_PURE_UNIT),
		tail
			.flatMap((part) => part.split('*'))
			.map(normalizeUnitName)
			.filter((name) => name !== TABULAR_PURE_UNIT),
	]
}

/** Combines units into one canonical unit, with equal names cancelled across the quotient. */
export function combineTabularUnits(
	numerators: readonly string[],
	denominators: readonly string[],
): string {
	const upper = numerators.map(extractUnitNames)
	const lower = denominators.map(extractUnitNames)
	const above = [...upper.flatMap(([names]) => names), ...lower.flatMap(([, names]) => names)]
	const below = [...upper.flatMap(([, names]) => names), ...lower.flatMap(([names]) => names)]
	const powers = [...new Set([...above, ...below])].toSorted().map((name) => ({
		name,
		power:
			above.filter((entry) => entry === name).length -
			below.filter((entry) => entry === name).length,
	}))
	const top = powers.flatMap(({ name, power }) =>
		Array.from({ length: Math.max(0, power) }, () => name),
	)
	const bottom = powers.flatMap(({ name, power }) =>
		Array.from({ length: Math.max(0, -power) }, () => name),
	)
	if (top.length === 0 && bottom.length === 0) return TABULAR_PURE_UNIT
	return [top.length === 0 ? '1' : top.join('*'), ...bottom].join('/')
}

/** Normalizes a unit text to its canonical unit. */
export function normalizeTabularUnit(unit: string): string {
	return combineTabularUnits([unit], [])
}

/** Collects every unit name the item declares. */
export function collectTabularUnits(item: TabularItem): ReadonlySet<string> {
	const units = [
		...item.passages.map((passage) => passage.unit),
		...item.tables.flatMap((table) => [
			table.unit,
			...table.columns.map((column) => column.unit),
			...table.rows.map((row) => row.unit),
		]),
	]
	return new Set(units.flatMap((unit) => (unit === undefined ? [] : extractUnitNames(unit).flat())))
}

/** Resolves a currency symbol to the first of its codes the candidates name, else its most common code. */
export function resolveTabularCurrency(
	symbol: string,
	candidates: ReadonlySet<string>,
): string | undefined {
	const codes = TABULAR_CURRENCIES[symbol] ?? []
	return codes.find((code) => candidates.has(code)) ?? codes[0]
}

/**
 * Scans a text for every number at its full extent.
 *
 * @remarks
 * A leading currency symbol is outside the extent, and a sign, parentheses, percent sign, and scale
 * word are inside it. A figure that the closed grammar refuses has no `number`. Digits inside a date,
 * range, or identifier produce no token.
 */
export function scanTabularNumbers(text: string): readonly TabularToken[] {
	return Array.from(text.matchAll(TABULAR_NUMBER_PATTERN), (match) => {
		const raw = match[0]
		const number = /\d/u.test(raw) ? parseTabularFigure(raw) : parseTabularPhrase(raw)
		const symbol = /^[$€£¥]\s?/u.exec(raw)?.[0] ?? ''
		return {
			start: match.index + symbol.length,
			end: match.index + raw.length,
			...(number === undefined ? {} : { number }),
		}
	})
}

/** Collects the start of every occurrence of `quote` in `text`. */
export function collectQuoteStarts(text: string, quote: string): readonly number[] {
	return Array.from(text.matchAll(new RegExp(`(?=${escapeRegExp(quote)})`, 'gu')), (match) => {
		return match.index
	})
}

/**
 * Resolves a quote to the one place in a text where it holds exactly one whole number.
 *
 * @remarks
 * An occurrence that cuts a number, holds two numbers, or holds digits outside a number does not
 * match. No match and more than one match both return `undefined`.
 */
export function resolveTabularSpan(text: string, quote: string): TabularSpan | undefined {
	const tokens = scanTabularNumbers(text)
	const spans = collectQuoteStarts(text, quote).flatMap((start): readonly TabularSpan[] => {
		const end = start + quote.length
		const inside = tokens.filter((token) => token.start < end && token.end > start)
		const token = inside[0]
		if (token?.number === undefined || inside.length !== 1) return []
		if (token.start < start || token.end > end) return []
		const rest = `${text.slice(start, token.start)} ${text.slice(token.end, end)}`
		return /\p{N}/u.test(rest)
			? []
			: [{ start, end, number: token.number, tail: text.slice(token.end) }]
	})
	return spans.length === 1 ? spans[0] : undefined
}

/** Resolves the unit named by the word after a number, when the item declares that unit. */
export function resolveTailUnit(tail: string, units: ReadonlySet<string>): string | undefined {
	const word = TABULAR_TAIL_PATTERN.exec(tail)?.[1]
	const name = word === undefined ? undefined : normalizeUnitName(word)
	return name !== undefined && units.has(name) ? name : undefined
}

/**
 * Checks whether a matched number is a bare calendar year.
 *
 * @remarks
 * A declared unit after the number exempts it, unless a period label holds the same number.
 */
export function matchesTabularYear(item: TabularItem, span: TabularSpan): boolean {
	const { value, scale, currency } = span.number
	if (value.den !== 1n || scale !== 'ones' || currency !== undefined) return false
	if (value.num < TABULAR_YEAR_FLOOR || value.num > TABULAR_YEAR_CEILING) return false
	const label = new RegExp(`(?<!\\d)${value.num}(?!\\d)`, 'u')
	return (
		resolveTailUnit(span.tail, collectTabularUnits(item)) === undefined ||
		item.periods.some((period) => label.test(period.label))
	)
}

/** Infers the form of a source value from its canonical unit and scale. */
export function inferTabularForm(unit: string, scale: TabularScale): TabularForm {
	if (unit !== TABULAR_PURE_UNIT) return 'amount'
	return scale === 'percent' || scale === 'percentage_points' || scale === 'basis_points'
		? scale
		: 'ratio'
}

/** Builds a quantity. Only an amount keeps a magnitude scale. */
export function buildTabularQuantity(
	value: TabularRational,
	unit: string,
	form: TabularForm,
	scale: TabularScale,
	origins: readonly TabularOrigin[],
	interval?: TabularInterval,
): TabularQuantity {
	const derived = form === 'ratio' || form === 'difference' ? 'ones' : form
	return {
		value,
		unit,
		form,
		scale: derived === 'amount' ? scale : derived,
		origins,
		...(interval === undefined ? {} : { interval }),
	}
}

/** Checks whether a scale is a share of one, which leaves no room for another unit. */
export function matchesShareScale(scale: TabularScale): boolean {
	return !TABULAR_FORM_SCALES.amount.includes(scale)
}

/** Resolves a cell pointer to its table, row, column, and text. Exactly one must match. */
export function resolveTabularCell(
	item: TabularItem,
	cell: TabularCell,
): Result<
	{
		readonly table: TabularTable
		readonly row: TabularRow
		readonly column: TabularColumn
		readonly text: string
	},
	TabularRefusal
> {
	const matches = item.tables
		.filter((table) => table.id === cell.table)
		.flatMap((table) =>
			table.rows
				.filter((row) => row.id === cell.row)
				.flatMap((row) =>
					table.columns.flatMap((column, index) =>
						column.id === cell.column ? [{ table, row, column, text: row.cells[index] ?? '' }] : [],
					),
				),
		)
	const match = matches[0]
	if (match === undefined) return refuseTabular('missing_cell', 'The named cell does not exist.')
	return matches.length === 1
		? success(match)
		: refuseTabular('ambiguous_source', 'The named cell matches more than one cell.')
}

/** Resolves the measure a cell reports, from metadata, else from the axis that carries no period. */
export function resolveCellMeasure(
	table: TabularTable,
	row: TabularRow,
	column: TabularColumn,
): string {
	return (
		row.measure ??
		column.measure ??
		JSON.stringify(
			row.period === undefined ? [table.id, 'row', row.id] : [table.id, 'column', column.id],
		)
	)
}

/** Resolves a cell operand. The value is parsed from the source cell, never from the quote. */
export function resolveCellOperand(
	item: TabularItem,
	operand: TabularCellOperand,
): Result<TabularOperandTrace, TabularRefusal> {
	const resolved = resolveTabularCell(item, operand.cell)
	if (!resolved.success) return resolved
	const { table, row, column, text } = resolved.value
	const number = parseTabularCell(text)
	if (number === undefined) {
		return refuseTabular('missing_cell', 'The named cell holds no readable number.')
	}
	if (operand.quote.trim() !== text.trim()) {
		return refuseTabular('quote_mismatch', 'The quote is not the text of the named cell.')
	}
	const label = row.period ?? column.period ?? table.period
	const interval = resolveTabularPeriod(item, label)
	if (
		operand.period === null
			? interval !== undefined
			: !matchesTabularInterval(resolveTabularPeriod(item, operand.period), interval)
	) {
		return refuseTabular('period_mismatch', 'The period is not the period of the named cell.')
	}
	const stated = row.scale ?? column.scale ?? table.scale
	const scale = number.scale === 'ones' ? stated : number.scale
	if (scale === undefined || operand.scale !== scale) {
		return refuseTabular('scale_mismatch', 'The scale is not the scale of the named cell.')
	}
	const declared = row.unit ?? column.unit ?? table.unit
	const symbol = number.currency
	const units = new Set(declared === undefined ? [] : extractUnitNames(declared).flat())
	const currency = symbol === undefined ? undefined : resolveTabularCurrency(symbol, units)
	const unit = matchesShareScale(scale)
		? TABULAR_PURE_UNIT
		: declared === undefined
			? currency
			: normalizeTabularUnit(declared)
	if (
		unit === undefined ||
		normalizeTabularUnit(operand.unit) !== unit ||
		(currency !== undefined && declared !== undefined && !units.has(currency))
	) {
		return refuseTabular('unit_mismatch', 'The unit is not the unit of the named cell.')
	}
	const value =
		number.scale === 'ones'
			? multiplyRationals(number.value, TABULAR_SCALE_FACTORS[scale])
			: number.value
	const origin: TabularOrigin = {
		cell: operand.cell,
		measure: resolveCellMeasure(table, row, column),
		...(interval === undefined ? {} : { interval }),
	}
	const form = inferTabularForm(unit, scale)
	return success({
		operand,
		quantity: buildTabularQuantity(value, unit, form, scale, [origin], interval),
	})
}

/** Resolves the unit a passage states for a matched number. */
export function resolveProseUnit(
	item: TabularItem,
	passage: TabularPassage,
	span: TabularSpan,
): string {
	if (matchesShareScale(span.number.scale)) return TABULAR_PURE_UNIT
	const units = collectTabularUnits(item)
	const own = new Set(passage.unit === undefined ? [] : extractUnitNames(passage.unit).flat())
	const symbol = span.number.currency
	const currency =
		symbol === undefined ? undefined : resolveTabularCurrency(symbol, new Set([...own, ...units]))
	return (
		currency ??
		resolveTailUnit(span.tail, units) ??
		(passage.unit === undefined ? TABULAR_PURE_UNIT : normalizeTabularUnit(passage.unit))
	)
}

/** Checks whether a period label is a whole-word span of a text. */
export function matchesLabelSpan(text: string, label: string): boolean {
	return new RegExp(`(?<![\\p{L}\\p{N}])${escapeRegExp(label)}(?![\\p{L}\\p{N}])`, 'u').test(text)
}

/** Resolves a prose operand. The value and scale are parsed from the matched span. */
export function resolveProseOperand(
	item: TabularItem,
	operand: TabularProseOperand,
): Result<TabularOperandTrace, TabularRefusal> {
	const passages = item.passages.filter((entry) => entry.id === operand.passage)
	const passage = passages[0]
	if (passage === undefined) {
		return refuseTabular('missing_passage', 'The named passage does not exist.')
	}
	if (passages.length > 1) {
		return refuseTabular('ambiguous_source', 'The passage id matches more than one passage.')
	}
	const span = resolveTabularSpan(passage.text, operand.quote)
	if (span === undefined) {
		return refuseTabular(
			'constant_not_in_passage',
			'The quote is not one exact span of the passage that holds one whole number.',
		)
	}
	if (matchesTabularYear(item, span)) {
		return refuseTabular('year_constant', 'A bare calendar year is not an amount.')
	}
	const interval = resolveTabularPeriod(item, operand.period)
	const stated =
		operand.period === null
			? passage.period === undefined
			: interval !== undefined &&
				(operand.period === passage.period || matchesLabelSpan(passage.text, operand.period))
	if (!stated) {
		return refuseTabular('period_mismatch', 'The passage does not state the period.')
	}
	const { value, scale } = span.number
	if (operand.scale !== scale) {
		return refuseTabular('scale_mismatch', 'The scale is not the scale of the matched span.')
	}
	const unit = resolveProseUnit(item, passage, span)
	if (normalizeTabularUnit(operand.unit) !== unit) {
		return refuseTabular('unit_mismatch', 'The unit is not the unit of the matched span.')
	}
	const origin: TabularOrigin = {
		passage: passage.id,
		...(passage.measure === undefined ? {} : { measure: passage.measure }),
		...(interval === undefined ? {} : { interval }),
	}
	const form = inferTabularForm(unit, scale)
	return success({
		operand,
		quantity: buildTabularQuantity(value, unit, form, scale, [origin], interval),
		start: span.start,
		end: span.end,
	})
}

/** Resolves any operand to an exact quantity with derived types. */
export function resolveTabularOperand(
	item: TabularItem,
	operand: TabularOperand,
	trace: readonly TabularTrace[],
): Result<TabularOperandTrace, TabularRefusal> {
	switch (operand.source) {
		case 'cell':
			return resolveCellOperand(item, operand)
		case 'prose':
			return resolveProseOperand(item, operand)
		case 'step': {
			const step = trace.find((entry) => entry.id === operand.step)
			return step === undefined
				? refuseTabular('invalid_program', 'A step operand must name an earlier step.')
				: success({ operand, quantity: step.quantity })
		}
		case 'question': {
			const span = resolveTabularSpan(item.question, operand.quote)
			if (span === undefined) {
				return refuseTabular(
					'constant_not_in_question',
					'The quote is not one exact span of the question that holds one whole number.',
				)
			}
			if (matchesTabularYear(item, span)) {
				return refuseTabular('year_constant', 'A bare calendar year is not an amount.')
			}
			const { value, scale, currency } = span.number
			const units = collectTabularUnits(item)
			const named =
				currency === undefined
					? resolveTailUnit(span.tail, units)
					: resolveTabularCurrency(currency, units)
			const unit = matchesShareScale(scale) ? TABULAR_PURE_UNIT : (named ?? TABULAR_PURE_UNIT)
			return success({
				operand,
				quantity: buildTabularQuantity(value, unit, inferTabularForm(unit, scale), scale, []),
				start: span.start,
				end: span.end,
			})
		}
		case 'intrinsic': {
			const listed = TABULAR_INTRINSICS.some(
				(entry) => entry.value === operand.value && entry.purpose === operand.purpose,
			)
			return listed
				? success({
						operand,
						quantity: buildTabularQuantity(
							buildRational(BigInt(operand.value), 1n),
							TABULAR_PURE_UNIT,
							'ratio',
							'ones',
							[],
						),
					})
				: refuseTabular('invalid_program', 'An intrinsic value must match its purpose.')
		}
	}
}

/** Collects the operands of a step in declared role order. */
export function collectStepOperands(step: TabularStep): readonly TabularOperand[] {
	switch (step.op) {
		case 'minus':
		case 'percent_change':
			return [step.from, step.to]
		case 'divide':
			return [step.numerator, step.denominator]
		case 'lookup':
			return [step.value]
		default:
			return step.operands
	}
}

/** Checks whether an operand marks a ratio as percent or basis points. */
export function matchesScaleMarker(operand: TabularOperand): boolean {
	return (
		operand.source === 'intrinsic' &&
		(operand.purpose === 'percent_scale' || operand.purpose === 'basis_point_scale')
	)
}

/** Computes the shared magnitude scale of the amounts, else `ones`. */
export function computeAmountScale(quantities: readonly TabularQuantity[]): TabularScale {
	const scales = new Set(
		quantities.filter((entry) => entry.form === 'amount').map((entry) => entry.scale),
	)
	const [scale] = scales
	return scale !== undefined && scales.size === 1 ? scale : 'ones'
}

/** Computes the interval all quantities share. A constant has no period and does not take part. */
export function computeSharedInterval(
	quantities: readonly TabularQuantity[],
): TabularInterval | undefined {
	const dated = quantities.filter((entry) => entry.origins.length > 0)
	const interval = dated[0]?.interval
	return dated.every((entry) => matchesTabularInterval(entry.interval, interval))
		? interval
		: undefined
}

/** Computes the interval of a sum: the shared one, or the join of intervals that touch without overlap. */
export function computeJoinedInterval(
	quantities: readonly TabularQuantity[],
): TabularInterval | undefined {
	const shared = computeSharedInterval(quantities)
	if (shared !== undefined) return shared
	const dated = quantities.filter((entry) => entry.origins.length > 0)
	const intervals = dated
		.flatMap((entry) => (entry.interval === undefined ? [] : [entry.interval]))
		.toSorted((left, right) => computeEpochDay(left.startDate) - computeEpochDay(right.startDate))
	const first = intervals[0]
	const last = intervals.at(-1)
	const touching = intervals.every((entry, index) => {
		const prior = intervals[index - 1]
		return (
			entry.durationDays > 0 &&
			(prior === undefined ||
				computeEpochDay(entry.startDate) === computeEpochDay(prior.endDate) + 1)
		)
	})
	return first !== undefined && last !== undefined && touching && intervals.length === dated.length
		? buildTabularInterval(first.startDate, last.endDate)
		: undefined
}

/** Computes the interval of a change, from the earlier start to the later end. */
export function computeSpanInterval(
	quantities: readonly TabularQuantity[],
): TabularInterval | undefined {
	const dated = quantities.filter((entry) => entry.origins.length > 0)
	const intervals = dated.flatMap((entry) => (entry.interval === undefined ? [] : [entry.interval]))
	const start = intervals
		.map((entry) => entry.startDate)
		.toSorted((left, right) => computeEpochDay(left) - computeEpochDay(right))[0]
	const end = intervals
		.map((entry) => entry.endDate)
		.toSorted((left, right) => computeEpochDay(right) - computeEpochDay(left))[0]
	return start !== undefined && end !== undefined && intervals.length === dated.length
		? buildTabularInterval(start, end)
		: undefined
}

/**
 * Infers the form of a difference, or `undefined` when the forms do not subtract.
 *
 * @remarks
 * Two percents give percentage points. Two derived ratios give a `difference`. A ratio constant,
 * as in one minus a rate, leaves a ratio.
 */
export function inferDifferenceForm(
	from: TabularQuantity,
	to: TabularQuantity,
): TabularForm | undefined {
	const forms = new Set([from.form, to.form])
	const constant = [from, to].some((entry) => entry.form === 'ratio' && entry.origins.length === 0)
	if (forms.size === 1) {
		if (from.form === 'percent') return 'percentage_points'
		return from.form === 'ratio' && !constant ? 'difference' : from.form
	}
	if (forms.has('ratio') && forms.has('percent')) return constant ? 'ratio' : 'difference'
	return forms.has('difference') && forms.has('percentage_points') ? 'percentage_points' : undefined
}

/** Infers the form of a sum or mean, or `undefined` when the forms do not add. */
export function inferSumForm(quantities: readonly TabularQuantity[]): TabularForm | undefined {
	const forms = new Set(quantities.map((entry) => entry.form))
	const [form] = forms
	if (forms.size === 1) return form
	return forms.size === 2 && forms.has('ratio') && forms.has('percent') ? 'ratio' : undefined
}

/** Infers the form of a product or quotient from its unit and factors. */
export function inferProductForm(
	unit: string,
	quantities: readonly TabularQuantity[],
): TabularForm | undefined {
	if (unit !== TABULAR_PURE_UNIT) return 'amount'
	const points = quantities.filter((entry) => !['amount', 'ratio', 'percent'].includes(entry.form))
	const [point] = points
	if (quantities.length === 1) return quantities[0]?.form
	if (point === undefined) return 'ratio'
	return points.length === 1 &&
		quantities.every(
			(entry) => entry === point || (entry.form === 'ratio' && entry.origins.length === 0),
		)
		? point.form
		: undefined
}

/** Checks whether the question asks for a change that runs from one interval to another. */
export function matchesQuestionDirection(
	item: TabularItem,
	from: TabularInterval,
	to: TabularInterval,
): boolean {
	const starts = item.periods.filter((period) =>
		matchesTabularInterval(buildTabularInterval(period.startDate, period.endDate), from),
	)
	const ends = item.periods.filter((period) =>
		matchesTabularInterval(buildTabularInterval(period.startDate, period.endDate), to),
	)
	return starts.some((start) =>
		ends.some((end) =>
			new RegExp(
				`\\bfrom\\s+(?:[\\p{L}'’]+\\s+){0,3}${escapeRegExp(start.label)}\\s+(?:\\p{L}+\\s+){0,2}to\\s+(?:[\\p{L}'’]+\\s+){0,3}${escapeRegExp(end.label)}(?![\\p{L}\\p{N}])`,
				'iu',
			).test(item.question),
		),
	)
}

/** Checks whether two quantities trace to the same known measures. */
export function matchesTabularMeasures(left: TabularQuantity, right: TabularQuantity): boolean {
	const known = new Set(left.origins.map((origin) => origin.measure))
	const other = new Set(right.origins.map((origin) => origin.measure))
	return (
		known.size > 0 &&
		known.size === other.size &&
		!known.has(undefined) &&
		[...known].every((measure) => other.has(measure))
	)
}

/** Scans the roles of a change against the derived intervals. Returns `undefined` when they hold. */
export function scanChangeRoles(
	item: TabularItem,
	step: TabularChangeStep,
	from: TabularQuantity,
	to: TabularQuantity,
): Failure<TabularRefusal> | undefined {
	const dated = from.interval !== undefined && to.interval !== undefined
	if (step.relation === 'comparison') {
		return dated &&
			!matchesTabularInterval(from.interval, to.interval) &&
			matchesTabularMeasures(from, to)
			? refuseTabular(
					'comparison_mislabeled',
					'One measure at two periods is a temporal relation, not a comparison.',
				)
			: undefined
	}
	if (from.interval === undefined || to.interval === undefined) {
		return refuseTabular('role_period_missing', 'A temporal role has no derived period.')
	}
	if (
		Math.abs(from.interval.durationDays - to.interval.durationDays) > TABULAR_DURATION_TOLERANCE
	) {
		return refuseTabular('period_duration_mismatch', 'The two periods differ in length.')
	}
	const backward = step.relation === 'reverse_temporal'
	const ordered = backward
		? matchesEarlierInterval(to.interval, from.interval) &&
			matchesQuestionDirection(item, from.interval, to.interval)
		: matchesEarlierInterval(from.interval, to.interval) &&
			(!matchesQuestionDirection(item, to.interval, from.interval) ||
				matchesQuestionDirection(item, from.interval, to.interval))
	return ordered
		? undefined
		: refuseTabular('role_period_inverted', 'The roles do not run in the order the relation names.')
}

/** Executes `minus` or `percent_change` on two resolved roles. */
export function executeChange(
	item: TabularItem,
	step: TabularChangeStep,
	from: TabularQuantity,
	to: TabularQuantity,
): Result<TabularQuantity, TabularRefusal> {
	if (from.unit !== to.unit) return refuseTabular('unit_mismatch', 'The two roles differ in unit.')
	const form = inferDifferenceForm(from, to)
	if (form === undefined) {
		return refuseTabular('percent_kind_mismatch', 'The two roles differ in percent kind.')
	}
	const roles = scanChangeRoles(item, step, from, to)
	if (roles !== undefined) return roles
	const change = subtractRationals(to.value, from.value)
	const negated = { num: -change.num, den: change.den }
	const signed =
		step.intent === 'decrease' || (step.intent === 'magnitude' && change.num < 0n)
			? negated
			: change
	const quantities = [from, to]
	const origins = [...from.origins, ...to.origins]
	const interval = computeSpanInterval(quantities)
	if (step.op === 'minus') {
		const scale = computeAmountScale(quantities)
		return success(buildTabularQuantity(signed, from.unit, form, scale, origins, interval))
	}
	if (from.value.num === 0n) {
		return refuseTabular('undefined_operation', 'A relative change from zero is undefined.')
	}
	if (from.value.num < 0n) {
		return refuseTabular('negative_base', 'A relative change from a negative base is undefined.')
	}
	const ratio = divideRationals(signed, from.value)
	return success(buildTabularQuantity(ratio, TABULAR_PURE_UNIT, 'ratio', 'ones', origins, interval))
}

/** Collects the ids of every total above an id on one axis, nearest first. */
export function collectTotals(
	axis: ReadonlyArray<{ readonly id: string; readonly total?: string }>,
	id: string,
	visited: readonly string[] = [],
): readonly string[] {
	const total = axis.find((entry) => entry.id === id)?.total
	return total === undefined || visited.includes(total)
		? visited
		: collectTotals(axis, total, [...visited, total])
}

/** Resolves the one cell a quantity was computed from. */
export function resolveOriginCell(quantity: TabularQuantity): TabularCell | undefined {
	return quantity.origins.length === 1 ? quantity.origins[0]?.cell : undefined
}

/** Checks whether `whole` is a declared total of `part`. `aligned` also requires the other axis to be equal. */
export function matchesTabularTotal(
	item: TabularItem,
	part: TabularCell,
	whole: TabularCell,
	aligned: boolean,
): boolean {
	const table = item.tables.find((entry) => entry.id === part.table)
	return (
		table !== undefined &&
		whole.table === part.table &&
		((collectTotals(table.rows, part.row).includes(whole.row) &&
			(!aligned || whole.column === part.column)) ||
			(collectTotals(table.columns, part.column).includes(whole.column) &&
				(!aligned || whole.row === part.row)))
	)
}

/** Checks whether two quantities cover the same period, or trace to the same set of periods. */
export function matchesTabularCoverage(left: TabularQuantity, right: TabularQuantity): boolean {
	if (left.interval !== undefined || right.interval !== undefined) {
		return matchesTabularInterval(left.interval, right.interval)
	}
	const [known = '', other = ''] = [left, right].map((entry) =>
		[
			...new Set(
				entry.origins.map(({ interval }) =>
					interval === undefined ? '' : `${interval.startDate}/${interval.endDate}`,
				),
			),
		]
			.toSorted()
			.join(' '),
	)
	return known === other
}

/** Scans the roles of a quotient against units, totals, and values. Returns `undefined` when they hold. */
export function scanDivideRoles(
	item: TabularItem,
	step: TabularDivideStep,
	numerator: TabularQuantity,
	denominator: TabularQuantity,
): Failure<TabularRefusal> | undefined {
	if (step.relation !== 'part_of_whole' && TABULAR_PART_PATTERN.test(item.question)) {
		return refuseTabular('relation_mismatch', 'The question asks for a part of a whole.')
	}
	const part = resolveOriginCell(numerator)
	const whole = resolveOriginCell(denominator)
	if (part !== undefined && whole !== undefined && matchesTabularTotal(item, whole, part, false)) {
		return refuseTabular('part_exceeds_whole', 'A total is divided by its own component.')
	}
	const equal = numerator.unit === denominator.unit
	if (step.relation !== 'part_of_whole') {
		return equal === (step.relation === 'ratio')
			? undefined
			: refuseTabular('unit_mismatch', 'The relation does not fit the units of the two roles.')
	}
	const table = item.tables.find((entry) => entry.id === part?.table)
	const declared =
		part !== undefined &&
		table !== undefined &&
		(collectTotals(table.rows, part.row).length > 0 ||
			collectTotals(table.columns, part.column).length > 0)
	if (
		declared &&
		(whole === undefined || !matchesTabularTotal(item, part, whole, true)) &&
		compareRationals(numerator.value, denominator.value) <= 0n
	) {
		return refuseTabular('total_mismatch', 'The denominator is not the declared total of the part.')
	}
	return equal &&
		matchesTabularCoverage(numerator, denominator) &&
		numerator.value.num >= 0n &&
		denominator.value.num >= 0n &&
		compareRationals(numerator.value, denominator.value) <= 0n
		? undefined
		: refuseTabular(
				'part_exceeds_whole',
				'A part and its whole must share a unit and period, and the part must not exceed the whole.',
			)
}

/** Executes `divide` on two resolved roles. */
export function executeDivide(
	item: TabularItem,
	step: TabularDivideStep,
	numerator: TabularQuantity,
	denominator: TabularQuantity,
): Result<TabularQuantity, TabularRefusal> {
	const roles = scanDivideRoles(item, step, numerator, denominator)
	if (roles !== undefined) return roles
	if (denominator.value.num === 0n) {
		return refuseTabular('undefined_operation', 'Division by zero is undefined.')
	}
	const quantities = [numerator, denominator]
	const unit = combineTabularUnits([numerator.unit], [denominator.unit])
	const form = inferProductForm(unit, quantities) ?? 'ratio'
	return success(
		buildTabularQuantity(
			divideRationals(numerator.value, denominator.value),
			unit,
			form,
			computeAmountScale(quantities),
			[...numerator.origins, ...denominator.origins],
			computeSharedInterval(quantities),
		),
	)
}

/**
 * Executes `multiply`.
 *
 * @remarks
 * A percent or basis-point constant changes only the form of a ratio. Its stored value stays a ratio,
 * so the display factor applies one time.
 */
export function executeMultiply(
	step: TabularCommutativeStep,
	quantities: readonly TabularQuantity[],
): Result<TabularQuantity, TabularRefusal> {
	const markers = step.operands.filter(matchesScaleMarker)
	const factors = quantities.filter((_, index) => {
		const operand = step.operands[index]
		return operand === undefined || !matchesScaleMarker(operand)
	})
	const unit = combineTabularUnits(
		factors.map((entry) => entry.unit),
		[],
	)
	const form = inferProductForm(unit, factors)
	const [marker] = markers
	const basis = marker?.source === 'intrinsic' && marker.purpose === 'basis_point_scale'
	const marked =
		form === 'ratio'
			? basis
				? 'basis_points'
				: 'percent'
			: form === 'difference'
				? basis
					? 'basis_points'
					: 'percentage_points'
				: undefined
	const derived = marker === undefined ? form : marked
	if (markers.length > 1 || factors.length === 0 || derived === undefined) {
		return refuseTabular(
			'percent_kind_mismatch',
			'Only an unmarked ratio can take one scale marker.',
		)
	}
	const value = factors.reduce((product, entry) => multiplyRationals(product, entry.value), {
		num: 1n,
		den: 1n,
	})
	return success(
		buildTabularQuantity(
			value,
			unit,
			derived,
			computeAmountScale(factors),
			factors.flatMap((entry) => entry.origins),
			computeSharedInterval(factors),
		),
	)
}

/** Executes `add` or `average`. */
export function executeSum(
	step: TabularCommutativeStep,
	quantities: readonly TabularQuantity[],
): Result<TabularQuantity, TabularRefusal> {
	const units = new Set(quantities.map((entry) => entry.unit))
	const [unit] = units
	if (unit === undefined || units.size !== 1) {
		return refuseTabular('unit_mismatch', 'The operands differ in unit.')
	}
	const form = inferSumForm(quantities)
	if (form === undefined) {
		return refuseTabular('percent_kind_mismatch', 'The operands differ in percent kind.')
	}
	const total = quantities.reduce((sum, entry) => addRationals(sum, entry.value), {
		num: 0n,
		den: 1n,
	})
	const divisor = step.op === 'average' ? BigInt(quantities.length) : 1n
	return success(
		buildTabularQuantity(
			divideRationals(total, { num: divisor, den: 1n }),
			unit,
			form,
			computeAmountScale(quantities),
			quantities.flatMap((entry) => entry.origins),
			computeJoinedInterval(quantities),
		),
	)
}

/** Resolves the operands of one step, then executes it. */
export function executeTabularStep(
	item: TabularItem,
	step: TabularStep,
	trace: readonly TabularTrace[],
): Result<TabularTrace, TabularRefusal> {
	const declared = collectStepOperands(step)
	const resolved = declared.map((operand) => resolveTabularOperand(item, operand, trace))
	const refused = resolved.find((entry) => !entry.success)
	if (refused !== undefined && !refused.success) return refused
	const operands = resolved.flatMap((entry) => (entry.success ? [entry.value] : []))
	const quantities = operands.map((entry) => entry.quantity)
	const [first, second] = quantities
	if (step.op !== 'multiply' && declared.some(matchesScaleMarker)) {
		return refuseTabular('percent_kind_mismatch', 'A scale marker belongs in a multiply step.')
	}
	if (first === undefined) return refuseTabular('invalid_program', 'A step has no operand.')
	if (step.op === 'lookup') return success({ id: step.id, operands, quantity: first })
	if (second === undefined) return refuseTabular('invalid_program', 'A step has one operand.')
	switch (step.op) {
		case 'minus':
		case 'percent_change': {
			const outcome = executeChange(item, step, first, second)
			return outcome.success ? success({ id: step.id, operands, quantity: outcome.value }) : outcome
		}
		case 'divide': {
			const outcome = executeDivide(item, step, first, second)
			return outcome.success ? success({ id: step.id, operands, quantity: outcome.value }) : outcome
		}
		case 'multiply': {
			const outcome = executeMultiply(step, quantities)
			return outcome.success ? success({ id: step.id, operands, quantity: outcome.value }) : outcome
		}
		case 'add':
		case 'average': {
			const outcome = executeSum(step, quantities)
			return outcome.success ? success({ id: step.id, operands, quantity: outcome.value }) : outcome
		}
	}
}

/** Scans a program for repeated ids, forward or cyclic references, and unused steps. */
export function scanTabularGraph(program: TabularProgram): Failure<TabularRefusal> | undefined {
	if (program.status === 'abstain') return undefined
	const ids = program.steps.map((step) => step.id)
	const references = program.steps.map((step) =>
		collectStepOperands(step).flatMap((operand) =>
			operand.source === 'step' ? [operand.step] : [],
		),
	)
	const used = new Set([program.result, ...references.flat()])
	if (new Set(ids).size !== ids.length) {
		return refuseTabular('invalid_program', 'Two steps have the same id.')
	}
	if (
		!references.every((names, index) => names.every((name) => ids.slice(0, index).includes(name)))
	) {
		return refuseTabular('invalid_program', 'A step operand must name an earlier step.')
	}
	if (!ids.includes(program.result)) {
		return refuseTabular('invalid_program', 'The result must name a step.')
	}
	return ids.every((id) => used.has(id))
		? undefined
		: refuseTabular('invalid_program', 'Every step must lead to the result.')
}

/** Checks whether a value holds positional operands on an operator that requires roles. */
export function matchesPositionalOperands(value: unknown): boolean {
	if (!isRecord(value)) return false
	const steps = isArray(value['steps']) ? value['steps'] : [value]
	return steps.some(
		(step) =>
			isRecord(step) &&
			isString(step['op']) &&
			TABULAR_ASYMMETRIC_OPS.includes(step['op']) &&
			TABULAR_POSITIONAL_KEYS.some((key) => Object.hasOwn(step, key)),
	)
}

/** Admits a parsed value as a program, or returns why it was refused. */
export function admitTabularProgram(value: unknown): Result<TabularProgram, TabularRefusal> {
	if (matchesPositionalOperands(value)) {
		return refuseTabular(
			'positional_operands',
			'Name the roles of minus, divide, and percent_change. Positional operands are refused.',
		)
	}
	if (!isTabularStructure(value)) {
		return refuseTabular('invalid_program', `The value is not an ${TABULAR_SCHEMA} program.`)
	}
	return scanTabularGraph(value) ?? success(value)
}

/** Counts the member names of a JSON value at every depth. */
export function countMemberNames(value: unknown): number {
	if (isArray(value)) return value.reduce<number>((sum, entry) => sum + countMemberNames(entry), 0)
	if (!isRecord(value)) return 0
	const members = Object.values(value)
	return members.reduce<number>((sum, entry) => sum + countMemberNames(entry), members.length)
}

/**
 * Admits program text, or returns why it was refused.
 *
 * @remarks
 * A JSON parser keeps only the last of two equal keys. The text of a valid document names every key,
 * so a count above the count of the parsed value reveals a duplicate.
 */
export function admitTabularText(text: string): Result<TabularProgram, TabularRefusal> {
	const value = text.length > TABULAR_TEXT_LIMIT ? undefined : parseJSON(text)
	const admitted = admitTabularProgram(value)
	if (!admitted.success) return admitted
	const named = Array.from(text.matchAll(TABULAR_KEY_PATTERN)).filter(
		(match) => match[1] !== undefined,
	).length
	return named === countMemberNames(value)
		? admitted
		: refuseTabular('invalid_program', 'An object has two equal keys.')
}

/** Replaces the id and every operand of a step. */
export function replaceStepOperands(
	step: TabularStep,
	id: string,
	replace: (operand: TabularOperand) => TabularOperand,
): TabularStep {
	switch (step.op) {
		case 'minus':
		case 'percent_change':
			return { ...step, id, from: replace(step.from), to: replace(step.to) }
		case 'divide':
			return {
				...step,
				id,
				numerator: replace(step.numerator),
				denominator: replace(step.denominator),
			}
		case 'lookup':
			return { ...step, id }
		default:
			return { ...step, id, operands: step.operands.map(replace) }
	}
}

/**
 * Normalizes an answer for its digest: steps are numbered in order, and scale markers are removed.
 *
 * @remarks
 * A marker changes only how a ratio displays, and the answer scale already states that. A program that
 * marks the scale and one that only declares it therefore normalize to the same program.
 */
export function normalizeTabularAnswer(program: TabularAnswer): TabularAnswer {
	const log: Array<{
		readonly id: string
		readonly alias: TabularOperand
		readonly step?: TabularStep
	}> = []
	for (const step of program.steps) {
		const id = `s${log.filter((entry) => entry.step !== undefined).length + 1}`
		const renamed = replaceStepOperands(step, id, (operand) =>
			operand.source === 'step'
				? (log.find((entry) => entry.id === operand.step)?.alias ?? operand)
				: operand,
		)
		const operands = collectStepOperands(renamed)
		const factors = operands.filter((operand) => !matchesScaleMarker(operand))
		const [factor] = factors
		const marked = renamed.op === 'multiply' && factors.length === operands.length - 1
		if (
			marked &&
			factor !== undefined &&
			factors.length === 1 &&
			(factor.source === 'cell' || factor.source === 'prose' || factor.source === 'step')
		) {
			log.push({ id: step.id, alias: factor })
			continue
		}
		log.push({
			id: step.id,
			alias: { source: 'step', step: id },
			step: marked && factors.length > 1 ? { id, op: 'multiply', operands: factors } : renamed,
		})
	}
	const steps = log.flatMap((entry) => (entry.step === undefined ? [] : [entry.step]))
	const alias = log.find((entry) => entry.id === program.result)?.alias
	const id = `s${steps.length + 1}`
	if (alias?.source === 'cell' || alias?.source === 'prose') {
		return { ...program, steps: [...steps, { id, op: 'lookup', value: alias }], result: id }
	}
	return { ...program, steps, result: alias?.source === 'step' ? alias.step : program.result }
}

/**
 * Computes the canonical SHA-256 digest of an answer. Key order, step ids, and scale markers do not
 * change it.
 *
 * @throws {InferError} Thrown with code `FORMAT` when JSON cannot encode the program
 */
export function computeTabularDigest(program: TabularAnswer): string {
	const text = canonicalStringify({ schema: TABULAR_SCHEMA, ...normalizeTabularAnswer(program) })
	if (text === undefined) {
		throw new InferError('Cannot hash a program that JSON cannot encode.', { code: 'FORMAT' })
	}
	return computeStudyTextSHA256(text)
}

/**
 * Executes an admitted answer against an item with exact integer arithmetic.
 *
 * @remarks
 * A refusal is never corrected: reversed roles are reported, not swapped. The result rounds one time,
 * at display. `value` and `shown` hold `bigint` members, which JSON cannot encode; render them with
 * `renderFraction`.
 *
 * @throws {InferError} Thrown with code `ARGUMENT` when `item` is malformed
 */
export function executeTabularAnswer(
	item: TabularItem,
	program: TabularAnswer,
): Result<TabularExecution, TabularRefusal> {
	if (!isTabularItem(item)) {
		throw new InferError('Cannot execute a program against a malformed item.', { code: 'ARGUMENT' })
	}
	const admitted = admitTabularProgram(program)
	if (!admitted.success) return admitted
	const trace: TabularTrace[] = []
	for (const step of program.steps) {
		const outcome = executeTabularStep(item, step, trace)
		if (!outcome.success) return failure({ ...outcome.error, step: step.id })
		trace.push(outcome.value)
	}
	const quantity = trace.find((entry) => entry.id === program.result)?.quantity
	if (quantity === undefined) {
		return refuseTabular('invalid_program', 'The result must name a step.')
	}
	if (!TABULAR_FORM_SCALES[quantity.form].includes(program.scale)) {
		return refuseTabular('percent_kind_mismatch', 'The answer scale does not fit the result.')
	}
	if (normalizeTabularUnit(program.unit) !== quantity.unit) {
		return refuseTabular('unit_mismatch', 'The answer unit is not the unit of the result.')
	}
	const shown = divideRationals(quantity.value, TABULAR_SCALE_FACTORS[program.scale])
	return success({
		value: quantity.value,
		shown,
		decimal: renderRational(shown, item.precision.digits, item.precision.rounding),
		unit: quantity.unit,
		scale: program.scale,
		form: quantity.form,
		digest: computeTabularDigest(program),
		uses: {
			reversals: program.steps.filter(
				(step) => 'relation' in step && step.relation === 'reverse_temporal',
			).length,
			intrinsics: program.steps
				.flatMap(collectStepOperands)
				.filter((operand) => operand.source === 'intrinsic').length,
		},
		trace,
	})
}

/**
 * Executes one model output: admits its text, then executes an answer or passes on an abstention.
 *
 * @throws {InferError} Thrown with code `ARGUMENT` when `item` is malformed
 */
export function executeTabularText(item: TabularItem, text: string): TabularDisposition {
	const admitted = admitTabularText(text)
	if (!admitted.success) return { status: 'refused', refusal: admitted.error }
	const program = admitted.value
	if (program.status === 'abstain') return { status: 'abstain', program }
	const outcome = executeTabularAnswer(item, program)
	return outcome.success
		? { status: 'answer', program, execution: outcome.value }
		: { status: 'refused', refusal: outcome.error }
}

/** Executes the steps of the positional control format, or returns `undefined` when one cannot execute. */
export function executePositionalSteps(
	steps: readonly TabularPositionalStep[],
): TabularRational | undefined {
	const log: TabularRational[] = []
	for (const step of steps) {
		const values = step.operands.flatMap((operand) => {
			const value = operand.source === 'literal' ? operand.value : log[operand.step]
			return value === undefined ? [] : [value]
		})
		const result =
			values.length === step.operands.length
				? executePositionalOperator(step.op, values)
				: undefined
		if (result === undefined) return undefined
		log.push(result)
	}
	return log.at(-1)
}

/** Executes one positional operator, where `minus(a, b)` is `a - b` and `divide(a, b)` is `a / b`. */
export function executePositionalOperator(
	op: TabularPositionalStep['op'],
	values: readonly TabularRational[],
): TabularRational | undefined {
	const [first, second] = values
	if (first === undefined) return undefined
	switch (op) {
		case 'subtract':
		case 'minus':
			return second === undefined || values.length !== 2
				? undefined
				: subtractRationals(first, second)
		case 'divide':
			return second === undefined || values.length !== 2 || second.num === 0n
				? undefined
				: divideRationals(first, second)
		case 'multiply':
			return values.slice(1).reduce(multiplyRationals, first)
		case 'min':
			return values.reduce((best, value) => (compareRationals(value, best) < 0n ? value : best))
		case 'max':
			return values.reduce((best, value) => (compareRationals(value, best) > 0n ? value : best))
		case 'average':
			return divideRationals(values.slice(1).reduce(addRationals, first), {
				num: BigInt(values.length),
				den: 1n,
			})
		default:
			return values.slice(1).reduce(addRationals, first)
	}
}

/** Checks whether an outcome scores `Y = 1` in a paired test. */
export function matchesTabularCredit(outcome: TabularOutcome): boolean {
	return outcome === 'exact' || outcome === 'correct_abstain'
}

/**
 * Computes the rounded gold value of an answer label.
 *
 * @throws {InferError} Thrown with code `ARGUMENT` when the gold value is not a plain decimal
 */
export function computeGoldTicks(gold: TabularGoldAnswer, precision: TabularPrecision): bigint {
	const value = parseRational(gold.value)
	if (value === undefined) {
		throw new InferError('A gold value must be a plain decimal.', { code: 'ARGUMENT' })
	}
	return roundRational(value, precision.digits, precision.rounding)
}

/** Computes an executed value in the gold scale, rounded by the item precision. */
export function computeExecutionTicks(
	execution: TabularExecution,
	gold: TabularGoldAnswer,
	precision: TabularPrecision,
): bigint {
	const shown = divideRationals(execution.value, TABULAR_SCALE_FACTORS[gold.scale])
	return roundRational(shown, precision.digits, precision.rounding)
}

/** Checks whether an execution states the gold unit, without calling percentage points a percent. */
export function matchesGoldTypes(execution: TabularExecution, gold: TabularGoldAnswer): boolean {
	const scales = new Set([execution.scale, gold.scale])
	return (
		execution.unit === normalizeTabularUnit(gold.unit) &&
		!(scales.has('percent') && scales.has('percentage_points'))
	)
}

/** Checks whether an answer executes to the gold value and types. */
export function matchesGoldAnswer(
	item: TabularItem,
	gold: TabularGoldAnswer,
	program: TabularAnswer,
): boolean {
	const outcome = executeTabularAnswer(item, program)
	return (
		outcome.success &&
		matchesGoldTypes(outcome.value, gold) &&
		computeExecutionTicks(outcome.value, gold, item.precision) ===
			computeGoldTicks(gold, item.precision)
	)
}

/** Swaps the two roles of a step. A swapped part of a whole becomes a ratio, so it can execute. */
export function swapStepRoles(step: TabularStep): TabularStep {
	if (step.op === 'minus' || step.op === 'percent_change') {
		return { ...step, from: step.to, to: step.from }
	}
	if (step.op !== 'divide') return step
	return {
		...step,
		numerator: step.denominator,
		denominator: step.numerator,
		relation: step.relation === 'part_of_whole' ? 'ratio' : step.relation,
	}
}

/** Checks whether swapping the roles of one step reaches the gold answer. */
export function matchesReversedRoles(
	item: TabularItem,
	gold: TabularGoldAnswer,
	program: TabularAnswer,
): boolean {
	return program.steps.some((step, index) => {
		const swapped = swapStepRoles(step)
		const steps = program.steps.map((entry, position) => (position === index ? swapped : entry))
		return swapped !== step && matchesGoldAnswer(item, gold, { ...program, steps })
	})
}

/** Checks whether another intent on one step reaches the gold answer. */
export function matchesOtherIntent(
	item: TabularItem,
	gold: TabularGoldAnswer,
	program: TabularAnswer,
): boolean {
	return program.steps.some((step, index) => {
		if (step.op !== 'minus' && step.op !== 'percent_change') return false
		return TABULAR_INTENTS.some((intent: TabularIntent) => {
			const steps = program.steps.map((entry, position) =>
				position === index ? { ...step, intent } : entry,
			)
			return intent !== step.intent && matchesGoldAnswer(item, gold, { ...program, steps })
		})
	})
}

/** Collects the sorted unique sources of an answer. `dated` keeps the column or period of each source. */
export function collectTabularSources(
	item: TabularItem,
	program: TabularAnswer,
	dated: boolean,
): readonly string[] {
	const sources = program.steps.flatMap(collectStepOperands).flatMap((operand) => {
		if (operand.source === 'prose') {
			return [JSON.stringify([operand.passage, ...(dated ? [operand.quote] : [])])]
		}
		if (operand.source !== 'cell') return []
		const resolved = resolveTabularCell(item, operand.cell)
		if (!resolved.success) return []
		const { table, row, column } = resolved.value
		const cell = [table.id, row.id, column.id]
		return [JSON.stringify(dated ? cell : resolveCellMeasure(table, row, column))]
	})
	return [...new Set(sources)].toSorted()
}

/** Collects the sorted operators of an answer, without lookups and scale markers. */
export function collectTabularOperators(program: TabularAnswer): readonly string[] {
	return normalizeTabularAnswer(program)
		.steps.map((step) => step.op)
		.filter((op) => op !== 'lookup')
		.toSorted()
}

/** Classifies a wrong commit into its primary bucket, in the order the spec fixes. */
export function classifyTabularMiss(
	item: TabularItem,
	gold: TabularGoldAnswer,
	program: TabularAnswer,
	execution: TabularExecution,
): CardBucket {
	const target = gold.program
	if (target !== undefined) {
		const [cells, goldCells] = [program, target].map((entry) =>
			JSON.stringify(collectTabularSources(item, entry, true)),
		)
		const [measures, goldMeasures] = [program, target].map((entry) =>
			JSON.stringify(collectTabularSources(item, entry, false)),
		)
		if (measures !== goldMeasures) return 'wrong_cell'
		if (cells !== goldCells) return 'wrong_period'
	}
	if (!matchesGoldTypes(execution, gold)) return 'unit_or_scale'
	if (
		target !== undefined &&
		JSON.stringify(collectTabularOperators(program)) !==
			JSON.stringify(collectTabularOperators(target))
	) {
		return 'wrong_operator'
	}
	if (matchesReversedRoles(item, gold, program)) return 'reversed_operands'
	return matchesOtherIntent(item, gold, program) ? 'wrong_intent' : 'other'
}

/**
 * Grades one `orkestrel.tabular-program/v1` output.
 *
 * @remarks
 * A refusal is never credited, and it is never a correct abstention. `signFlip` marks a committed value
 * with the gold magnitude and the opposite sign.
 *
 * @throws {InferError} Thrown with code `ARGUMENT` when the item or gold value is malformed
 */
export function gradeTabularText(item: TabularItem, gold: TabularGold, text: string): TabularGrade {
	const disposition = executeTabularText(item, text)
	if (disposition.status === 'refused') {
		const { code } = disposition.refusal
		const undefinedBase = code === 'undefined_operation' || code === 'negative_base'
		return {
			outcome: code === 'invalid_program' ? 'invalid_output' : 'gated_refusal',
			signFlip: false,
			bucket:
				undefinedBase && gold.status === 'abstain'
					? 'missed_abstain'
					: TABULAR_REFUSAL_BUCKETS[code],
			refusal: code,
		}
	}
	if (disposition.status === 'abstain') {
		return gold.status === 'abstain'
			? { outcome: 'correct_abstain', signFlip: false }
			: { outcome: 'false_abstain', signFlip: false, bucket: 'false_abstain' }
	}
	const { program, execution } = disposition
	const { decimal } = execution
	if (gold.status === 'abstain') {
		return { outcome: 'missed_abstain', signFlip: false, bucket: 'missed_abstain', decimal }
	}
	const ticks = computeExecutionTicks(execution, gold, item.precision)
	const target = computeGoldTicks(gold, item.precision)
	if (ticks === target && matchesGoldTypes(execution, gold)) {
		return { outcome: 'exact', signFlip: false, decimal }
	}
	return {
		outcome: 'wrong_commit',
		signFlip: ticks !== 0n && ticks === -target,
		bucket: classifyTabularMiss(item, gold, program, execution),
		decimal,
	}
}

/**
 * Collects the rounded readings of a positional result in the gold scale.
 *
 * @remarks
 * The control format states no scale. Its result is read as displayed, and for a percent, point, or
 * basis-point gold also as an unscaled ratio.
 */
export function collectPositionalTicks(
	value: TabularRational,
	gold: TabularGoldAnswer,
	precision: TabularPrecision,
): readonly bigint[] {
	const readings = matchesShareScale(gold.scale)
		? [value, divideRationals(value, TABULAR_SCALE_FACTORS[gold.scale])]
		: [value]
	return readings.map((reading) => roundRational(reading, precision.digits, precision.rounding))
}

/** Checks whether swapping the operands of one positional step reaches the gold value. */
export function matchesReversedOperands(
	steps: readonly TabularPositionalStep[],
	gold: TabularGoldAnswer,
	precision: TabularPrecision,
): boolean {
	const target = computeGoldTicks(gold, precision)
	return steps.some((step, index) => {
		if (!['subtract', 'minus', 'divide'].includes(step.op)) return false
		const swapped = { ...step, operands: step.operands.toReversed() }
		const value = executePositionalSteps(
			steps.map((entry, position) => (position === index ? swapped : entry)),
		)
		return value !== undefined && collectPositionalTicks(value, gold, precision).includes(target)
	})
}

/** Collects the display figures of every cell, passage, and question number that is not a bare year. */
export function collectItemFigures(item: TabularItem): readonly TabularRational[] {
	const figures = [
		...item.tables.flatMap((table) =>
			table.rows.flatMap((row) => row.cells.map((text) => parseTabularCell(text))),
		),
		...[item.question, ...item.passages.map((passage) => passage.text)].flatMap((text) =>
			scanTabularNumbers(text).flatMap((token) => {
				const { number } = token
				if (number === undefined) return []
				const span = { start: token.start, end: token.end, number, tail: text.slice(token.end) }
				return matchesTabularYear(item, span) ? [] : [number]
			}),
		),
	]
	return figures.flatMap((number) =>
		number === undefined
			? []
			: [number.value, divideRationals(number.value, TABULAR_SCALE_FACTORS[number.scale])],
	)
}

/** Checks whether a figure is one of `figures`, without regard to its sign. */
export function matchesFigure(
	value: TabularRational,
	figures: readonly TabularRational[],
): boolean {
	const negated = { num: -value.num, den: value.den }
	return figures.some(
		(figure) => compareRationals(value, figure) === 0n || compareRationals(negated, figure) === 0n,
	)
}

/** Classifies a wrong positional commit into its primary bucket, in the order the spec fixes. */
export function classifyPositionalMiss(
	item: TabularItem,
	gold: TabularGoldAnswer,
	steps: readonly TabularPositionalStep[],
	ticks: readonly bigint[],
): CardBucket {
	const constants = TABULAR_INTRINSICS.map((entry) => buildRational(BigInt(entry.value), 1n))
	const literals = steps
		.flatMap((step) => step.operands)
		.flatMap((operand) => (operand.source === 'literal' ? [operand.value] : []))
		.filter((value) => !matchesFigure(value, constants))
	const figures = collectItemFigures(item)
	if (!literals.every((value) => matchesFigure(value, figures))) return 'ungrounded_constant'
	const target = gold.program
	if (target !== undefined) {
		const quotes = target.steps
			.flatMap(collectStepOperands)
			.flatMap((operand) => ('quote' in operand ? [operand.quote] : []))
		const named = quotes.flatMap((quote) => {
			const number = scanTabularNumbers(quote)[0]?.number
			const display = parseTabularDisplay(quote)
			return number === undefined || display === undefined ? [] : [number.value, display]
		})
		if (!literals.every((value) => matchesFigure(value, named))) return 'wrong_cell'
	}
	const value = executePositionalSteps(steps)
	const goldTicks = computeGoldTicks(gold, item.precision)
	const scaled =
		value !== undefined &&
		TABULAR_SCALES.some((scale) => {
			const factor = TABULAR_SCALE_FACTORS[scale]
			return [multiplyRationals(value, factor), divideRationals(value, factor)].some(
				(entry) =>
					roundRational(entry, item.precision.digits, item.precision.rounding) === goldTicks,
			)
		})
	if (scaled && goldTicks !== 0n && !ticks.includes(goldTicks)) return 'unit_or_scale'
	if (target !== undefined) {
		const operators = steps
			.map(({ op }) => (op === 'subtract' ? 'minus' : op === 'sum' ? 'add' : op))
			.toSorted()
		const expected = collectTabularOperators(target).flatMap((op) =>
			op === 'percent_change' ? ['minus', 'divide'] : [op],
		)
		if (JSON.stringify(operators) !== JSON.stringify(expected.toSorted())) return 'wrong_operator'
	}
	return matchesReversedOperands(steps, gold, item.precision) ? 'reversed_operands' : 'other'
}

/**
 * Grades one output of the positional control format, for the dev-only A/B control.
 *
 * @remarks
 * The control has no gate, so every program that executes is committed. `v3` and `G5` never accept it.
 *
 * @throws {InferError} Thrown with code `ARGUMENT` when the item or gold value is malformed
 */
export function gradePositionalText(
	item: TabularItem,
	gold: TabularGold,
	text: string,
): TabularGrade {
	if (!isTabularItem(item)) {
		throw new InferError('Cannot grade an output against a malformed item.', { code: 'ARGUMENT' })
	}
	const program = parsePositionalProgram(text)
	if (program === undefined) {
		return { outcome: 'invalid_output', signFlip: false, bucket: 'invalid_output' }
	}
	if (program.status === 'abstain') {
		return gold.status === 'abstain'
			? { outcome: 'correct_abstain', signFlip: false }
			: { outcome: 'false_abstain', signFlip: false, bucket: 'false_abstain' }
	}
	const value = executePositionalSteps(program.steps)
	if (value === undefined) {
		return { outcome: 'invalid_output', signFlip: false, bucket: 'invalid_output' }
	}
	const { digits, rounding } = item.precision
	const decimal = renderRational(value, digits, rounding)
	if (gold.status === 'abstain') {
		return { outcome: 'missed_abstain', signFlip: false, bucket: 'missed_abstain', decimal }
	}
	const ticks = collectPositionalTicks(value, gold, item.precision)
	const target = computeGoldTicks(gold, item.precision)
	if (ticks.includes(target)) return { outcome: 'exact', signFlip: false, decimal }
	return {
		outcome: 'wrong_commit',
		signFlip: target !== 0n && ticks.includes(-target),
		bucket: classifyPositionalMiss(item, gold, program.steps, ticks),
		decimal,
	}
}
