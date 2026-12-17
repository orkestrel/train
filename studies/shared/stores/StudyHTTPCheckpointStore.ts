import type { CheckpointEntry, CheckpointStoreInterface } from '@orkestrel/train'
import type { StudyHTTPCheckpointStoreOptions } from '../types.ts'
import {
	isArray,
	isRecord,
	isString,
	isUint8Array,
	optionalOption,
	parseJSON,
	resolveOptionFields,
} from '@orkestrel/contract'
import { checkSignal, InferError, isInferError } from '@orkestrel/infer'
import { isCheckpointId } from '@orkestrel/train'
import { STUDY_HTTP_CHECKPOINT_PREFIX } from '../constants.ts'

/**
 * Persists GGUF training checkpoints over HTTP against a `/scratch-checkpoint` study endpoint
 * as a {@link CheckpointStoreInterface}.
 *
 * @example
 * ```ts
 * import { StudyHTTPCheckpointStore } from './StudyHTTPCheckpointStore.ts'
 *
 * const store = new StudyHTTPCheckpointStore({ origin: 'http://127.0.0.1:4173' })
 * await store.list()
 * ```
 */
export class StudyHTTPCheckpointStore implements CheckpointStoreInterface {
	readonly #origin: string

	/** Creates an HTTP checkpoint store targeting the configured origin or same-origin root. */
	constructor(options?: StudyHTTPCheckpointStoreOptions) {
		const resolved =
			options === undefined
				? { origin: undefined }
				: resolveOptionFields(
						options,
						{ origin: optionalOption(isString) },
						{ door: 'StudyHTTPCheckpointStore' },
					)
		this.#origin = (resolved.origin ?? '').replace(/\/+$/u, '')
	}

	/** Uploads one serialized checkpoint entry through `PUT /scratch-checkpoint/:id`. */
	async save(entry: CheckpointEntry, signal?: AbortSignal): Promise<void> {
		checkSignal(signal, 'The checkpoint save')
		if (!isRecord(entry) || !isCheckpointId(entry.id) || !isUint8Array(entry.bytes)) {
			throw new InferError(
				'Checkpoint save requires an entry object with a valid id and Uint8Array bytes.',
				{ code: 'ARGUMENT' },
			)
		}
		const payload = this.#copyBytes(entry.bytes)
		const response = await this.#request(
			this.#itemURL(entry.id),
			{
				method: 'PUT',
				headers: { 'content-type': 'application/octet-stream' },
				body: payload,
			},
			'The checkpoint save',
			signal,
		)
		if (!response.ok) {
			await this.#discardBody(response)
			throw new InferError(`Failed to save checkpoint "${entry.id}" (${response.status}).`, {
				code: 'SOURCE',
				context: { id: entry.id, status: response.status },
			})
		}
		await this.#discardBody(response)
	}

	/** Downloads one checkpoint entry by id, returning `undefined` when absent (`404`). */
	async load(id: string, signal?: AbortSignal): Promise<CheckpointEntry | undefined> {
		checkSignal(signal, 'The checkpoint load')
		this.#assertCheckpointId(id, 'load')
		const response = await this.#request(
			this.#itemURL(id),
			{ method: 'GET' },
			'The checkpoint load',
			signal,
		)
		if (response.status === 404) {
			await this.#discardBody(response)
			return undefined
		}
		if (!response.ok) {
			await this.#discardBody(response)
			throw new InferError(`Failed to load checkpoint "${id}" (${response.status}).`, {
				code: 'SOURCE',
				context: { id, status: response.status },
			})
		}
		const bytes = await this.#readResponseBytes(response, id, signal)
		return { id, bytes }
	}

	/** Checks whether a checkpoint entry exists through `HEAD /scratch-checkpoint/:id`. */
	async has(id: string, signal?: AbortSignal): Promise<boolean> {
		checkSignal(signal, 'The checkpoint check')
		this.#assertCheckpointId(id, 'has')
		const response = await this.#request(
			this.#itemURL(id),
			{ method: 'HEAD' },
			'The checkpoint check',
			signal,
		)
		await this.#discardBody(response)
		if (response.status === 404) return false
		if (!response.ok) {
			throw new InferError(`Failed to check checkpoint "${id}" (${response.status}).`, {
				code: 'SOURCE',
				context: { id, status: response.status },
			})
		}
		return true
	}

	/** Lists stored checkpoint identifiers returned by `GET /scratch-checkpoint`. */
	async list(signal?: AbortSignal): Promise<readonly string[]> {
		checkSignal(signal, 'The checkpoint list')
		const response = await this.#request(
			this.#collectionURL(),
			{ method: 'GET' },
			'The checkpoint list',
			signal,
		)
		if (!response.ok) {
			await this.#discardBody(response)
			throw new InferError(`Failed to list checkpoints (${response.status}).`, {
				code: 'SOURCE',
				context: { status: response.status },
			})
		}
		const text = await this.#readResponseText(response, signal)
		const parsed = parseJSON(text)
		if (!isArray(parsed) || !parsed.every((item) => isCheckpointId(item))) {
			throw new InferError('Checkpoint list endpoint returned malformed identifiers.', {
				code: 'FORMAT',
			})
		}
		return parsed
	}

	/** Deletes one checkpoint entry (`204`/`404`), throwing on transport or server failure. */
	async remove(id: string, signal?: AbortSignal): Promise<void> {
		checkSignal(signal, 'The checkpoint remove')
		this.#assertCheckpointId(id, 'remove')
		const response = await this.#request(
			this.#itemURL(id),
			{ method: 'DELETE' },
			'The checkpoint remove',
			signal,
		)
		await this.#discardBody(response)
		if (response.status === 404 || response.ok) return
		throw new InferError(`Failed to remove checkpoint "${id}" (${response.status}).`, {
			code: 'SOURCE',
			context: { id, status: response.status },
		})
	}

	/** Clears all checkpoint entries through `DELETE /scratch-checkpoint`. */
	async clear(signal?: AbortSignal): Promise<void> {
		checkSignal(signal, 'The checkpoint clear')
		const response = await this.#request(
			this.#collectionURL(),
			{ method: 'DELETE' },
			'The checkpoint clear',
			signal,
		)
		await this.#discardBody(response)
		if (!response.ok) {
			throw new InferError(`Failed to clear checkpoints (${response.status}).`, {
				code: 'SOURCE',
				context: { status: response.status },
			})
		}
	}

	#collectionURL(): string {
		return `${this.#origin}${STUDY_HTTP_CHECKPOINT_PREFIX}`
	}

	#itemURL(id: string): string {
		return `${this.#collectionURL()}/${encodeURIComponent(id)}`
	}

	#assertCheckpointId(id: string, verb: string): void {
		if (!isCheckpointId(id)) {
			throw new InferError(`Invalid checkpoint identifier passed to ${verb}: ${id}.`, {
				code: 'ARGUMENT',
				context: { id },
			})
		}
	}

	#copyBytes(bytes: Uint8Array): Uint8Array<ArrayBuffer> {
		const out = new Uint8Array(new ArrayBuffer(bytes.byteLength))
		out.set(bytes)
		return out
	}

	async #discardBody(response: Response): Promise<void> {
		try {
			await response.body?.cancel()
		} catch {
			// Ignore stream cancellation failures on already-closed HTTP responses.
		}
	}

	async #request(
		url: string,
		init: RequestInit,
		subject: string,
		signal?: AbortSignal,
	): Promise<Response> {
		checkSignal(signal, subject)
		try {
			const response = await fetch(url, {
				...init,
				...(signal === undefined ? {} : { signal }),
			})
			checkSignal(signal, subject)
			return response
		} catch (error) {
			if (isInferError(error)) throw error
			checkSignal(signal, subject)
			throw new InferError(`${subject} request failed against ${url}.`, {
				code: 'SOURCE',
				cause: error,
				context: { url },
			})
		}
	}

	async #readResponseBytes(
		response: Response,
		id: string,
		signal?: AbortSignal,
	): Promise<Uint8Array<ArrayBuffer>> {
		try {
			const raw = new Uint8Array(await response.arrayBuffer())
			checkSignal(signal, 'The checkpoint load')
			return raw
		} catch (error) {
			if (isInferError(error)) throw error
			checkSignal(signal, 'The checkpoint load')
			throw new InferError(`Failed reading checkpoint "${id}" response bytes.`, {
				code: 'SOURCE',
				cause: error,
				context: { id },
			})
		}
	}

	async #readResponseText(response: Response, signal?: AbortSignal): Promise<string> {
		try {
			const text = await response.text()
			checkSignal(signal, 'The checkpoint list')
			return text
		} catch (error) {
			if (isInferError(error)) throw error
			checkSignal(signal, 'The checkpoint list')
			throw new InferError('Failed reading checkpoint list response text.', {
				code: 'SOURCE',
				cause: error,
			})
		}
	}
}
