import { isInferError } from '@orkestrel/infer'
import { captureError } from '@orkestrel/test'
import { createOverlapIndex, OverlapIndex } from '@src/core'
import { describe, expect, it } from 'vitest'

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
