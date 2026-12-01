import type { CheckpointStoreInterface } from '@src/core'
import type { IndexedDBCheckpointStoreOptions } from './types.js'
import { IndexedDBCheckpointStore } from './stores/IndexedDBCheckpointStore.js'

/**
 * Creates an IndexedDB-backed checkpoint store for browser persistence.
 *
 * @param options - Optional IndexedDB database name
 * @returns A {@link CheckpointStoreInterface} backed by `@orkestrel/indexeddb`
 *
 * @example
 * ```ts
 * const store = createIndexedDBCheckpointStore({ name: 'checkpoints' })
 * await store.list() // []
 * ```
 */
export function createIndexedDBCheckpointStore(
	options?: IndexedDBCheckpointStoreOptions,
): CheckpointStoreInterface {
	return new IndexedDBCheckpointStore(options)
}
