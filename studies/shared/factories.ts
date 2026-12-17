import type { CheckpointStoreInterface } from '@orkestrel/train'
import type { StudyHTTPCheckpointStoreOptions } from './types.ts'
import { StudyHTTPCheckpointStore } from './stores/StudyHTTPCheckpointStore.ts'

/**
 * Creates an HTTP-backed {@link CheckpointStoreInterface} communicating with a study
 * `/scratch-checkpoint` persistence endpoint.
 *
 * @param options - Optional HTTP origin configuration (`undefined` targets same-origin requests)
 * @returns Asynchronous checkpoint store delegating persistence over HTTP
 *
 * @example
 * ```ts
 * import { createStudyHTTPCheckpointStore } from './factories.ts'
 *
 * const store = createStudyHTTPCheckpointStore({ origin: 'http://127.0.0.1:4173' })
 * ```
 */
export function createStudyHTTPCheckpointStore(
	options?: StudyHTTPCheckpointStoreOptions,
): CheckpointStoreInterface {
	return new StudyHTTPCheckpointStore(options)
}
