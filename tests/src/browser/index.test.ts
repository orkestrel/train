import * as entry from '@src/browser'
import { describe, expect, it } from 'vitest'

describe('src browser entry', () => {
	it('exposes the row stream readers and the head file builder, and nothing else', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual([
			'HEAD_FILE_TYPE',
			'buildHeadFile',
			'readRowStream',
			'readStreamText',
		])
	})
})
