import { createScratch } from '@orkestrel/test/server'
import { createFileCheckpointStore, FileCheckpointStore } from '@src/server'
import { describe, expect, it } from 'vitest'

describe('createFileCheckpointStore', () => {
	it('constructs a FileCheckpointStore bound to the configured directory', async () => {
		const scratch = createScratch()
		try {
			const store = createFileCheckpointStore({ directory: scratch.path })
			expect(store).toBeInstanceOf(FileCheckpointStore)
			expect(await store.list()).toStrictEqual([])
		} finally {
			scratch.destroy()
		}
	})
})
