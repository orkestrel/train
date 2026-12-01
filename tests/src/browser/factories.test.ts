import { createIndexedDBCheckpointStore, IndexedDBCheckpointStore } from '@src/browser'
import { describe, expect, it } from 'vitest'

describe('createIndexedDBCheckpointStore', () => {
	it('constructs an IndexedDBCheckpointStore against browser IndexedDB', async () => {
		const name = `train-factory-${crypto.randomUUID()}`
		const store = createIndexedDBCheckpointStore({ name })
		try {
			expect(store).toBeInstanceOf(IndexedDBCheckpointStore)
			expect(await store.list()).toStrictEqual([])
		} finally {
			await store.clear()
		}
	})
})
