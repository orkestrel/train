import * as entry from '@src/server'
import { describe, expect, it } from 'vitest'

describe('src server entry', () => {
	it('exposes the row file reader and the head file writer, and nothing else', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual(['readRowFile', 'writeHeadFile'])
	})
})
