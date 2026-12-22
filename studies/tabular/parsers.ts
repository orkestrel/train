import type {
	TabularNumber,
	TabularPositional,
	TabularPositionalOperand,
	TabularPositionalStep,
	TabularProgram,
	TabularRational,
	TabularScale,
} from './types.ts'
import { isArray, isNumber, isRecord, isString, parseJSON } from '@orkestrel/contract'
import {
	TABULAR_CONSTANT_PATTERN,
	TABULAR_DECIMAL_PATTERN,
	TABULAR_FIGURE_PATTERN,
	TABULAR_LUMP_PATTERN,
	TABULAR_PHRASE_PATTERN,
	TABULAR_POSITIONAL_OPS,
	TABULAR_REFERENCE_PATTERN,
	TABULAR_SCALE_FACTORS,
	TABULAR_STEP_LIMIT,
	TABULAR_SUFFIX_PATTERN,
	TABULAR_SUFFIXES,
	TABULAR_TEXT_LIMIT,
	TABULAR_WORDS,
} from './constants.ts'
import {
	admitTabularText,
	buildRational,
	divideRationals,
	multiplyRationals,
	scanTabularNumbers,
} from './helpers.ts'

/** Parses a plain decimal such as `-60.3` or `1e-7` into its exact fraction. */
export function parseRational(text: string): TabularRational | undefined {
	const match = TABULAR_DECIMAL_PATTERN.exec(text)
	if (match === null) return undefined
	const fraction = match[3] ?? ''
	const digits = `${match[2] ?? ''}${fraction}`
	if (digits === '') return undefined
	const magnitude = BigInt(digits)
	const signed = match[1] === '-' ? -magnitude : magnitude
	const exponent = Number(match[4] ?? '0') - fraction.length
	return exponent >= 0
		? buildRational(signed * 10n ** BigInt(exponent), 1n)
		: buildRational(signed, 10n ** BigInt(-exponent))
}

/** Parses the suffixes of one number into its scale. More than one suffix is refused. */
export function parseTabularSuffix(text: string): TabularScale | undefined {
	const suffixes = text.match(TABULAR_SUFFIX_PATTERN) ?? []
	if (suffixes.length > 1) return undefined
	const suffix = suffixes[0]
	if (suffix === undefined) return 'ones'
	const name = suffix
		.toLowerCase()
		.replaceAll(/[\s-]+/gu, ' ')
		.trim()
		.replace(/s$/u, '')
	return TABULAR_SUFFIXES.get(name)
}

/**
 * Parses the text of one number in digits, such as `$(60.3) million` or `12.5%`.
 *
 * @remarks
 * Parentheses and a leading sign each mean negative, and a number that has both is refused.
 */
export function parseTabularFigure(text: string): TabularNumber | undefined {
	const lump = TABULAR_LUMP_PATTERN.exec(text)
	if (lump === null || !TABULAR_FIGURE_PATTERN.test(lump[0])) return undefined
	const magnitude = parseRational(lump[0].replaceAll(',', ''))
	const scale = parseTabularSuffix(text)
	if (magnitude === undefined || scale === undefined) return undefined
	const prefix = text.slice(0, lump.index)
	const signs = prefix.match(/[-−+(]/gu) ?? []
	const symbols = prefix.match(/[$€£¥]/gu) ?? []
	if (signs.length > 1 || symbols.length > 1) return undefined
	const negative = signs.length === 1 && signs[0] !== '+'
	const signed = negative ? { num: -magnitude.num, den: magnitude.den } : magnitude
	const currency = symbols[0]
	return {
		value: multiplyRationals(signed, TABULAR_SCALE_FACTORS[scale]),
		scale,
		...(currency === undefined ? {} : { currency }),
	}
}

/** Parses the text of one number in words, such as `three million`, by the closed phrase grammar. */
export function parseTabularPhrase(text: string): TabularNumber | undefined {
	const phrase = text
		.toLowerCase()
		.replaceAll(/[\s-]+/gu, ' ')
		.trim()
	const share = /(?: percentage points?| percent| per cent| basis points?| pps?| bps)$/u.exec(
		phrase,
	)
	const suffix = share === null ? 'ones' : parseTabularSuffix(share[0])
	const words = share === null ? phrase : phrase.slice(0, share.index)
	if (suffix === undefined || !TABULAR_PHRASE_PATTERN.test(words)) return undefined
	const names = words.split(' ').filter((word) => word !== 'and')
	const sums = names.reduce<{ readonly total: bigint; readonly group: bigint }>(
		(sum, word) => {
			const value = TABULAR_WORDS.get(word) ?? 0n
			if (value >= 1_000n) return { total: sum.total + sum.group * value, group: 0n }
			if (value === 100n) return { total: sum.total, group: sum.group * value }
			return { total: sum.total, group: sum.group + value }
		},
		{ total: 0n, group: 0n },
	)
	const magnitude = buildRational(sums.total + sums.group, 1n)
	const large = names.filter((word) => (TABULAR_WORDS.get(word) ?? 0n) >= 1_000n)
	const last = large.length === 1 && large[0] === names.at(-1) ? large[0] : undefined
	const scale = last === undefined ? 'ones' : (TABULAR_SUFFIXES.get(last) ?? 'ones')
	if (suffix === 'ones') return { value: magnitude, scale }
	return { value: multiplyRationals(magnitude, TABULAR_SCALE_FACTORS[suffix]), scale: suffix }
}

/** Parses the whole text of a table cell. A dash, a blank, and any other text are refused. */
export function parseTabularCell(text: string): TabularNumber | undefined {
	const trimmed = text.replaceAll(/\s+/gu, ' ').trim()
	const tokens = scanTabularNumbers(trimmed)
	const token = tokens[0]
	if (token === undefined || tokens.length !== 1 || token.end !== trimmed.length) return undefined
	return /^(?:[$€£¥] ?)?$/u.test(trimmed.slice(0, token.start)) ? token.number : undefined
}

/** Parses program text, or returns `undefined` when `admitTabularText` refuses it. */
export function parseTabularProgram(text: string): TabularProgram | undefined {
	const admitted = admitTabularText(text)
	return admitted.success ? admitted.value : undefined
}

/**
 * Parses one operand of the positional control format.
 *
 * @remarks
 * A JSON number is read back through its shortest decimal, so a literal of at most 15 significant
 * digits keeps its exact value. A percent text such as `12.5%` is stored as `125/1000`.
 */
export function parsePositionalOperand(value: unknown): TabularPositionalOperand | undefined {
	if (isNumber(value)) {
		const literal = parseRational(String(value))
		return literal === undefined ? undefined : { source: 'literal', value: literal }
	}
	if (!isString(value)) return undefined
	const text = value.trim()
	const reference = TABULAR_REFERENCE_PATTERN.exec(text)
	if (reference !== null) return { source: 'step', step: Number(reference[1]) }
	const constant = TABULAR_CONSTANT_PATTERN.exec(text)
	const literal =
		constant === null
			? parseTabularCell(text)?.value
			: parseRational(`${constant[1] === 'm' ? '-' : ''}${constant[2] ?? ''}`)
	return literal === undefined ? undefined : { source: 'literal', value: literal }
}

/** Parses one step of the positional control format. */
export function parsePositionalStep(value: unknown): TabularPositionalStep | undefined {
	if (!isRecord(value)) return undefined
	const op = TABULAR_POSITIONAL_OPS.find((name) => name === value['op'])
	const listed = value['operands'] ?? value['args']
	if (op === undefined || !isArray(listed) || listed.length === 0) return undefined
	const operands = listed
		.map(parsePositionalOperand)
		.filter((operand): operand is TabularPositionalOperand => operand !== undefined)
	return operands.length === listed.length ? { op, operands } : undefined
}

/**
 * Parses an output of the positional control format, for the dev-only A/B control.
 *
 * @remarks
 * Accepts one step (`{ op, operands }`) or `{ steps: [{ op, operands }] }` whose `#0` names the first
 * step. The program contract never accepts either form.
 */
export function parsePositionalProgram(text: string): TabularPositional | undefined {
	const value = text.length > TABULAR_TEXT_LIMIT ? undefined : parseJSON(text)
	if (!isRecord(value)) return undefined
	if (value['abstain'] === true || value['status'] === 'abstain') return { status: 'abstain' }
	const listed = isArray(value['steps']) ? value['steps'] : [value]
	if (listed.length === 0 || listed.length > TABULAR_STEP_LIMIT) return undefined
	const steps = listed
		.map(parsePositionalStep)
		.filter((step): step is TabularPositionalStep => step !== undefined)
	const ordered = steps.every((step, index) =>
		step.operands.every((operand) => operand.source === 'literal' || operand.step < index),
	)
	return steps.length === listed.length && ordered ? { status: 'answer', steps } : undefined
}

/** Parses the figure a text displays, without the factor of its scale. */
export function parseTabularDisplay(text: string): TabularRational | undefined {
	const number = scanTabularNumbers(text)[0]?.number
	return number === undefined
		? undefined
		: divideRationals(number.value, TABULAR_SCALE_FACTORS[number.scale])
}
