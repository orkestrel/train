import type { FinetuneRow, TrainerRow } from '@src/core'
import { isInferError } from '@orkestrel/infer'
import { captureError, captureProduction } from '@orkestrel/test'
import {
	checkRowLicence,
	createMinHashIndex,
	createOverlapIndex,
	MinHashIndex,
	OverlapIndex,
	streamProvenanceRows,
	streamTrainerCSV,
	streamTrainerRows,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import { extractCode, FINETUNE_LOCAL_PROVENANCE } from '../../setup.js'

describe('OverlapIndex', () => {
	it('indexes documents, scans shingle witnesses in sorted order, and clears state', () => {
		const index = createOverlapIndex({ window: 3 })
		expect(index).toBeInstanceOf(OverlapIndex)
		expect(index.window).toBe(3)
		expect(index.count).toBe(0)

		const firstId = index.add('the quick brown fox the quick brown fox')
		const secondId = index.add('alpha quick brown fox omega')
		expect(firstId).toBe(0)
		expect(secondId).toBe(1)
		expect(index.count).toBe(2)

		expect(index.scan('only two')).toStrictEqual([])

		const witnesses = index.scan('prefix the quick brown fox suffix')
		expect(witnesses.length).toBeGreaterThanOrEqual(3)
		expect(witnesses[0]).toStrictEqual({ index: 0, offset: 1, shingle: 'the quick brown' })
		expect(witnesses).toContainEqual({ index: 0, offset: 2, shingle: 'quick brown fox' })
		expect(witnesses).toContainEqual({ index: 1, offset: 2, shingle: 'quick brown fox' })
		const quickFoxCountInFirst = witnesses.filter(
			(w) => w.index === 0 && w.shingle === 'quick brown fox',
		).length
		expect(quickFoxCountInFirst).toBe(1)

		index.clear()
		expect(index.count).toBe(0)
		expect(index.scan('prefix the quick brown fox suffix')).toStrictEqual([])
	})

	it('refuses invalid window sizes', () => {
		const zero = captureError(() => createOverlapIndex({ window: 0 }))
		const nonInteger = captureError(() => createOverlapIndex({ window: 2.5 }))
		expect(isInferError(zero) && zero.code).toBe('ARGUMENT')
		expect(isInferError(nonInteger) && nonInteger.code).toBe('ARGUMENT')
	})
})

describe('MinHashIndex', () => {
	it('recalls near-duplicate documents above threshold in deterministic order and clears', () => {
		const index = createMinHashIndex({
			bands: 16,
			threshold: 0.4,
			signature: { permutations: 64, shingle: 3 },
		})
		expect(index).toBeInstanceOf(MinHashIndex)
		expect(index.count).toBe(0)

		const doc0 = index.add(
			'the enterprise warranty covers hardware defects for twenty four months from purchase',
		)
		const doc1 = index.add(
			'the enterprise warranty covers hardware defects for twenty four months after delivery',
		)
		const doc2 = index.add(
			'quantum lattice gauge simulation validates thermal noise across unrelated baselines',
		)
		expect(doc0).toBe(0)
		expect(doc1).toBe(1)
		expect(doc2).toBe(2)
		expect(index.count).toBe(3)

		const matches = index.query(
			'the enterprise warranty covers hardware defects for twenty four months from purchase',
		)
		expect(matches.length).toBeGreaterThanOrEqual(2)
		expect(matches[0]?.index).toBe(0)
		expect(matches[0]?.similarity).toBeCloseTo(1, 6)
		expect(matches.some((m) => m.index === 1 && m.similarity >= 0.4)).toBe(true)
		expect(matches.some((m) => m.index === 2)).toBe(false)
		expect(index.query('a b')).toStrictEqual([])

		index.clear()
		expect(index.count).toBe(0)
		expect(
			index.query(
				'the enterprise warranty covers hardware defects for twenty four months from purchase',
			),
		).toStrictEqual([])
	})

	it('refuses invalid band counts or thresholds', () => {
		const badBands = captureError(() => createMinHashIndex({ bands: 0 }))
		const badThreshold = captureError(() => createMinHashIndex({ threshold: 1.2 }))
		const negativeThreshold = captureError(() => createMinHashIndex({ threshold: -0.1 }))
		expect(isInferError(badBands) && badBands.code).toBe('ARGUMENT')
		expect(isInferError(badThreshold) && badThreshold.code).toBe('ARGUMENT')
		expect(isInferError(negativeThreshold) && negativeThreshold.code).toBe('ARGUMENT')
	})
})

describe('checkRowLicence', () => {
	it('accepts allowed licences case-insensitively and refuses disallowed or empty lists', () => {
		expect(() => checkRowLicence(FINETUNE_LOCAL_PROVENANCE, ['mit', 'Apache-2.0'])).not.toThrow()
		const disallowed = captureError(() =>
			checkRowLicence(FINETUNE_LOCAL_PROVENANCE, ['Apache-2.0']),
		)
		expect(isInferError(disallowed) && disallowed.code).toBe('ARGUMENT')
		const emptyAllowed = captureError(() => checkRowLicence(FINETUNE_LOCAL_PROVENANCE, []))
		expect(isInferError(emptyAllowed) && emptyAllowed.code).toBe('ARGUMENT')
	})
})

describe('streaming row helpers', () => {
	it('streams NDJSON trainer rows across split chunks including a trailing record and aborts cleanly', async () => {
		const collected: TrainerRow[] = []
		const chunks = [
			'{"state":"first","label":"ok"}\n{"state":"sec',
			'ond","label":"no","group":"g2"}\n{"state":"third","label":"ok"}',
		]
		for await (const row of streamTrainerRows(chunks)) {
			collected.push(row)
		}
		expect(collected).toStrictEqual([
			{ state: 'first', label: 'ok' },
			{ state: 'second', label: 'no', group: 'g2' },
			{ state: 'third', label: 'ok' },
		])

		const controller = new AbortController()
		controller.abort()
		const aborted = await captureProduction(async () => {
			for await (const row of streamTrainerRows(chunks, controller.signal)) {
				collected.push(row)
			}
		})
		expect(extractCode(aborted)).toBe('ABORT')
	})

	it('streams CSV trainer rows with custom column mappings and rejects invalid headers', async () => {
		const collected: TrainerRow[] = []
		const csvChunks = ['prompt_text,outcome,bucket\n"hi, world",pass,b1\n', '"bye",fail,']
		for await (const row of streamTrainerCSV(csvChunks, {
			columns: { state: 'prompt_text', label: 'outcome', group: 'bucket' },
		})) {
			collected.push(row)
		}
		expect(collected).toStrictEqual([
			{ state: 'hi, world', label: 'pass', group: 'b1' },
			{ state: 'bye', label: 'fail' },
		])

		const invalidHeader = await captureProduction(async () => {
			for await (const row of streamTrainerCSV(['wrong,header\na,b\n'])) {
				collected.push(row)
			}
		})
		expect(extractCode(invalidHeader)).toBe('FORMAT')
	})

	it('streams provenance rows, checks allowed licences, and aborts on signal', async () => {
		const row1: FinetuneRow = {
			prompt: 'P1',
			completion: 'C1',
			group: 'g1',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		}
		const row2: FinetuneRow = {
			prompt: 'P2',
			completion: 'C2',
			provenance: { ...FINETUNE_LOCAL_PROVENANCE, licence: 'Apache-2.0' },
		}
		const ndjsonChunks = [`${JSON.stringify(row1)}\n`, `${JSON.stringify(row2)}`]
		const collected: FinetuneRow[] = []
		for await (const row of streamProvenanceRows(ndjsonChunks, {
			licences: ['MIT', 'Apache-2.0'],
		})) {
			collected.push(row)
		}
		expect(collected).toStrictEqual([row1, row2])

		const disallowed = await captureProduction(async () => {
			for await (const row of streamProvenanceRows(ndjsonChunks, { licences: ['MIT'] })) {
				collected.push(row)
			}
		})
		expect(extractCode(disallowed)).toBe('ARGUMENT')

		const aborted = await captureProduction(async () => {
			for await (const row of streamProvenanceRows(ndjsonChunks, {}, AbortSignal.abort())) {
				collected.push(row)
			}
		})
		expect(extractCode(aborted)).toBe('ABORT')
	})
})
