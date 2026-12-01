import * as entry from '@src/browser'
import { describe, expect, it } from 'vitest'

describe('src browser entry', () => {
	it('exposes the row stream readers, head file builder, and IndexedDB checkpoint store, and nothing else', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual([
			'CHECKPOINT_DATABASE_NAME',
			'CHECKPOINT_FILE_TYPE',
			'CHECKPOINT_STORES',
			'CHECKPOINT_STORE_NAME',
			'HEAD_FILE_TYPE',
			'IndexedDBCheckpointStore',
			'buildCheckpointFile',
			'buildHeadFile',
			'createIndexedDBCheckpointStore',
			'readCheckpointStream',
			'readRowStream',
			'readStreamBytes',
			'readStreamText',
		])
	})
})
