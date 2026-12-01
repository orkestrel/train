/**
 * Configures an IndexedDB-backed checkpoint store.
 *
 * @example
 * ```ts
 * const options: IndexedDBCheckpointStoreOptions = { name: 'my-checkpoints' }
 * ```
 */
export interface IndexedDBCheckpointStoreOptions {
	/** Holds the IndexedDB database name. Default: `CHECKPOINT_DATABASE_NAME`. */
	readonly name?: string
}
