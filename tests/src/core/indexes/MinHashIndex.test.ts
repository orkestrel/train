import { isInferError } from '@orkestrel/infer'
import { captureError } from '@orkestrel/test'
import { createMinHashIndex, MinHashIndex } from '@src/core'
import { describe, expect, it } from 'vitest'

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
