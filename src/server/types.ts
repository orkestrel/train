/**
 * Configures a filesystem-backed checkpoint store.
 *
 * @example
 * ```ts
 * const options: FileCheckpointStoreOptions = { directory: 'checkpoints' }
 * ```
 */
export interface FileCheckpointStoreOptions {
	/** Holds the directory where checkpoint files are stored. */
	readonly directory: string
}
