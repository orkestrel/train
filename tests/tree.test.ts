import type { TLACase } from '@orkestrel/test'
import { join } from 'node:path'
import * as tla from 'tla'
import { renderTLAFindings } from '@orkestrel/test'
import { listTLASpecs, readTLASpec, scanTLA, scanTLACitations } from '@orkestrel/test/server'
import { describe, expect, it } from 'vitest'
import { TLA_CASES } from './setupServer.js'

const TLA_DIRECTORY = join(import.meta.dirname, 'fixtures', 'tla')
const PACKAGE_ROOT = join(import.meta.dirname, '..')

describe('TLA-ts concurrency models', () => {
	it('lists every tracked TLA-ts specification 1:1 with TLA_CASES', () => {
		const names = TLA_CASES.map((entry: TLACase) => entry.name)
		expect(listTLASpecs(TLA_DIRECTORY)).toStrictEqual(
			names.toSorted((left, right) => left.localeCompare(right, 'en')),
		)
	})

	it.for(TLA_CASES)(
		'verifies $name TLA-ts model and negative controls',
		{ timeout: 60_000 },
		async (entry) => {
			const source = readTLASpec(TLA_DIRECTORY, entry.name)
			expect(renderTLAFindings(scanTLACitations(PACKAGE_ROOT, entry, source))).toBe('')
			const result = await scanTLA(tla, entry, source)
			expect(renderTLAFindings(result.findings)).toBe('')
			expect(result.distinct).toBeGreaterThan(0)
		},
	)
})
