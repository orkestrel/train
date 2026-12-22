import type { SchemaArm, SchemaReading } from '../../studies/tabular/schemaAbCases.ts'
import type { TabularGrade, TabularItem } from '../../studies/tabular/index.ts'
import { describe, expect, it } from 'vitest'
import {
	buildSchemaCases,
	buildSchemaExamples,
	buildSchemaPrompts,
	compareSchemaPairs,
	compareSchemaReadings,
	computeSchemaProbability,
	deriveSchemaVerdict,
	pairSchemaReadings,
	scanSchemaSuite,
	SCHEMA_ARMS,
} from '../../studies/tabular/schemaAbCases.ts'

const EXACT: TabularGrade = { outcome: 'exact', signFlip: false }
const FLIP: TabularGrade = { outcome: 'wrong_commit', signFlip: true }
const WRONG: TabularGrade = { outcome: 'wrong_commit', signFlip: false }
const INVALID: TabularGrade = { outcome: 'invalid_output', signFlip: false }

// Two cases in two column orders give four readings for each arm.
function buildReadings(arm: SchemaArm, grades: readonly TabularGrade[]): readonly SchemaReading[] {
	return buildSchemaPrompts(buildSchemaCases().slice(0, 2), [])
		.filter((prompt) => prompt.arm === arm)
		.map((prompt, index) => ({
			prompt,
			text: '',
			tokens: 0,
			truncated: false,
			grade: grades[index] ?? EXACT,
		}))
}

function copyMarginCells(item: TabularItem): TabularItem {
	return {
		...item,
		tables: item.tables.map((table) => {
			const source = table.rows.find((row) => row.id === 'cloud_margin')
			return {
				...table,
				rows: table.rows.map((row) =>
					row.id === 'hardware_margin' && source !== undefined
						? { ...row, cells: source.cells }
						: row,
				),
			}
		}),
	}
}

describe('computeSchemaProbability', () => {
	it.each([
		[0, 0, 1n, 1n],
		[1, 1, 1n, 1n],
		[6, 0, 1n, 32n],
		[12, 6, 7_795n, 32_768n],
		[6, 12, 7_795n, 32_768n],
	])('returns the exact two-sided McNemar p of %i and %i', (fixed, broken, num, den) => {
		expect(computeSchemaProbability(fixed, broken)).toEqual({ num, den })
	})
})

describe('pairSchemaReadings', () => {
	it('pairs the arms by case and column order, in any reading order', () => {
		const pairs = pairSchemaReadings([
			...buildReadings('roles', []).toReversed(),
			...buildReadings('positional', []),
		])

		expect(pairs).toHaveLength(4)
		for (const { positional, roles } of pairs) {
			expect(roles.prompt.id).toBe(positional.prompt.id.replace('positional/', 'roles/'))
		}
	})

	it('refuses a missing reading and a reading without a partner', () => {
		const controls = buildReadings('positional', [])
		const roles = buildReadings('roles', [])

		expect(() => pairSchemaReadings([...controls, ...roles.slice(1)])).toThrow(
			/different numbers of readings/u,
		)
		expect(() => pairSchemaReadings([...controls.slice(0, 1), ...roles.slice(1, 2)])).toThrow(
			/has no partner reading/u,
		)
	})

	it('counts the fixed, broken, and unchanged pairs of one fault', () => {
		const pairs = pairSchemaReadings([
			...buildReadings('positional', [FLIP, FLIP, FLIP, FLIP]),
			...buildReadings('roles', []),
		])

		expect(compareSchemaPairs(pairs, (grade) => grade.signFlip)).toEqual({
			fixed: 4,
			broken: 0,
			unchanged: 0,
			p: 0.125,
			fraction: '1/8',
		})
	})
})

describe('deriveSchemaVerdict', () => {
	it('passes when sign flips fall and wrong commits do not rise', () => {
		const comparison = compareSchemaReadings([
			...buildReadings('positional', [FLIP]),
			...buildReadings('roles', []),
		])

		expect(deriveSchemaVerdict(comparison).passed).toBe(true)
	})

	it('fails when wrong commits rise', () => {
		const comparison = compareSchemaReadings([
			...buildReadings('positional', [FLIP]),
			...buildReadings('roles', [WRONG, WRONG]),
		])
		const verdict = deriveSchemaVerdict(comparison)

		expect(verdict.passed).toBe(false)
		expect(verdict.recommendation).toMatch(/^Fail: stop/u)
	})

	it('fails when the control made no sign flip', () => {
		const comparison = compareSchemaReadings([
			...buildReadings('positional', []),
			...buildReadings('roles', []),
		])
		const verdict = deriveSchemaVerdict(comparison)

		expect(verdict.passed).toBe(false)
		expect(verdict.recommendation).toMatch(/too easy/u)
	})

	// Known property of the gate: it reads only sign flips and wrong commits.
	it('passes vacuously when the role arm commits no answer, and states a caveat', () => {
		const comparison = compareSchemaReadings([
			...buildReadings('positional', [FLIP]),
			...buildReadings('roles', [INVALID, INVALID, INVALID, INVALID]),
		])
		const verdict = deriveSchemaVerdict(comparison)

		expect(comparison.arms.roles.exact).toBe(0)
		expect(verdict.passed).toBe(true)
		expect(verdict.caveats.join(' ')).toMatch(/fewer exact answers/u)
	})
})

describe('buildSchemaExamples', () => {
	it('asks each change and comparison with both signs and in both column orders', () => {
		const shown = buildSchemaExamples()
			.filter((example) => example.case.family !== 'divide')
			.map((example) => [example.case.family, example.order, example.case.gold.value])

		expect(shown).toEqual([
			['change', 'newest-first', '-24.50'],
			['change', 'oldest-first', '24.50'],
			['percent_change', 'oldest-first', '16.60'],
			['percent_change', 'newest-first', '-16.60'],
			['points', 'oldest-first', '4.30'],
			['points', 'newest-first', '-4.30'],
			['comparison', 'newest-first', '-78.90'],
			['comparison', 'oldest-first', '78.90'],
		])
	})

	it('names no row or period of a case', () => {
		const tables = buildSchemaCases().flatMap((entry) => entry.items['oldest-first'].tables)
		const used = new Set(
			tables.flatMap((table) => [...table.rows, ...table.columns].map((entry) => entry.id)),
		)
		const shared = buildSchemaExamples()
			.flatMap((example) => example.case.items[example.order].tables)
			.flatMap((table) => [...table.rows, ...table.columns].map((entry) => entry.id))
			.filter((id) => used.has(id))

		expect(shared).toEqual([])
	})
})

describe('buildSchemaPrompts', () => {
	it('gives both arms the same user turns', () => {
		const prompts = buildSchemaPrompts(buildSchemaCases().slice(0, 1), buildSchemaExamples())
		const [positional, roles] = SCHEMA_ARMS.map((arm) =>
			prompts
				.filter((prompt) => prompt.arm === arm)
				.map((prompt) =>
					prompt.messages.filter(({ role }) => role === 'user').map(({ content }) => content),
				),
		)

		expect(positional?.map((turns) => turns.length)).toEqual([11, 11])
		expect(roles).toEqual(positional)
	})
})

describe('scanSchemaSuite', () => {
	it('returns no fault for the built suite and its examples', () => {
		const examples = buildSchemaExamples().map((example) => example.case)

		expect(scanSchemaSuite([...buildSchemaCases(), ...examples])).toEqual([])
	})

	it('reports two cases that show the same text', () => {
		const cases = buildSchemaCases().slice(0, 1)

		expect(scanSchemaSuite([...cases, ...cases])).toContain('Two cases show the same text.')
	})

	it('reports a table that holds two equal cells in each prompt', () => {
		const cases = buildSchemaCases()
			.slice(0, 1)
			.map((entry) => ({
				...entry,
				items: {
					'newest-first': copyMarginCells(entry.items['newest-first']),
					'oldest-first': copyMarginCells(entry.items['oldest-first']),
				},
			}))

		expect(scanSchemaSuite(cases)).toEqual(
			['positional', 'roles'].flatMap((arm) =>
				['newest-first', 'oldest-first'].map(
					(order) => `${arm}/change-1/${order}: two cells are equal.`,
				),
			),
		)
	})
})
