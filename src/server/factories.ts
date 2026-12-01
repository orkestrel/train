import type { CheckpointStoreInterface } from '@src/core'
import type { FileCheckpointStoreOptions } from './types.js'
import { FileCheckpointStore } from './stores/FileCheckpointStore.js'

/**
 * Creates a filesystem-backed checkpoint store over a local directory.
 *
 * @param options - The directory configuration
 * @returns A {@link CheckpointStoreInterface} backed by atomic GGUF files
 *
 * @example
 * ```ts
 * const store = createFileCheckpointStore({ directory: 'checkpoints' })
 * await store.list() // []
 * ```
 */
export function createFileCheckpointStore(
	options: FileCheckpointStoreOptions,
): CheckpointStoreInterface {
	return new FileCheckpointStore(options)
}
