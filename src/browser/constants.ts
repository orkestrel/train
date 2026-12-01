/**
 * Holds the media type of a head file a page receives.
 *
 * @remarks
 * GGUF has no registered media type, so a head file is opaque bytes to the page.
 *
 * @example
 * ```ts
 * HEAD_FILE_TYPE // 'application/octet-stream'
 * ```
 */
export const HEAD_FILE_TYPE = 'application/octet-stream'

/**
 * Holds the media type of a checkpoint file a page receives.
 *
 * @remarks
 * GGUF has no registered media type, so a checkpoint file is opaque bytes to the page.
 *
 * @example
 * ```ts
 * CHECKPOINT_FILE_TYPE // 'application/octet-stream'
 * ```
 */
export const CHECKPOINT_FILE_TYPE = 'application/octet-stream'

/**
 * Holds the default IndexedDB database name used by `IndexedDBCheckpointStore`.
 *
 * @example
 * ```ts
 * CHECKPOINT_DATABASE_NAME // 'orkestrel-train-checkpoints'
 * ```
 */
export const CHECKPOINT_DATABASE_NAME = 'orkestrel-train-checkpoints'

/**
 * Holds the IndexedDB object store name holding checkpoint records.
 *
 * @example
 * ```ts
 * CHECKPOINT_STORE_NAME // 'checkpoints'
 * ```
 */
export const CHECKPOINT_STORE_NAME = 'checkpoints'

/**
 * Holds the `@orkestrel/indexeddb` store schema for browser checkpoint persistence.
 *
 * @example
 * ```ts
 * CHECKPOINT_STORES.checkpoints.path // 'id'
 * ```
 */
export const CHECKPOINT_STORES = Object.freeze({
	checkpoints: Object.freeze({ path: 'id' }),
})

/**
 * Holds the media type of a merged safetensors file a page receives.
 *
 * @remarks
 * Safetensors has no registered media type, so the file is opaque bytes to the page.
 *
 * @example
 * ```ts
 * SAFETENSORS_FILE_TYPE // 'application/octet-stream'
 * ```
 */
export const SAFETENSORS_FILE_TYPE = 'application/octet-stream'

/**
 * Holds the default file name assigned by `buildMergedSafetensorsFile` when no name is supplied.
 *
 * @example
 * ```ts
 * SAFETENSORS_FILE_NAME // 'model.safetensors'
 * ```
 */
export const SAFETENSORS_FILE_NAME = 'model.safetensors'
