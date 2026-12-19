import type {
	IndexedDBDatabaseInterface,
	IndexedDBTransactionStoreInterface,
} from '@orkestrel/indexeddb'
import type { CheckpointEntry, CheckpointStoreInterface } from '@src/core'
import type { IndexedDBCheckpointStoreOptions } from '../types.js'
import {
	defaultOption,
	isRecord,
	isString,
	isUint8Array,
	resolveOptionFields,
} from '@orkestrel/contract'
import { createIndexedDBDatabase, supportsIndexedDB } from '@orkestrel/indexeddb'
import {
	buildSourceError,
	checkSignal,
	isInferError,
	InferError,
	quoteFaultText,
} from '@orkestrel/infer'
import { checkCheckpointId, isCheckpointId } from '@src/core'
import { CHECKPOINT_DATABASE_NAME, CHECKPOINT_STORE_NAME, CHECKPOINT_STORES } from '../constants.js'

/**
 * Persists training checkpoints in browser IndexedDB through `@orkestrel/indexeddb`.
 *
 * @remarks
 * Refuses construction with the `HOST` code when the page provides no `indexedDB` capability.
 * Validates every checkpoint identifier against `CHECKPOINT_ID_PATTERN` before issuing database
 * requests, and surfaces IndexedDB faults as `InferError` (`SOURCE` code) or `ABORT` when
 * cancelled.
 *
 * @example
 * ```ts
 * import { createIndexedDBCheckpointStore } from '@orkestrel/train/browser'
 *
 * const store = createIndexedDBCheckpointStore({ name: 'checkpoints' })
 * await store.save({ id: 'step-10', bytes })
 * await store.has('step-10') // true
 * ```
 */
export class IndexedDBCheckpointStore implements CheckpointStoreInterface {
	readonly #database: IndexedDBDatabaseInterface<typeof CHECKPOINT_STORES>

	/**
	 * Creates an IndexedDB-backed checkpoint store over the named database.
	 *
	 * @param options - Optional IndexedDB database name
	 */
	constructor(options: IndexedDBCheckpointStoreOptions = {}) {
		const { name } = resolveOptionFields(
			options,
			{
				name: defaultOption(
					(value): value is string => isString(value) && value.trim().length > 0,
					CHECKPOINT_DATABASE_NAME,
				),
			},
			{
				door: 'IndexedDBCheckpointStore',
				refuse: (fault) =>
					new InferError(
						fault.reason === 'record'
							? 'The IndexedDB checkpoint store options must be a plain object.'
							: fault.reason === 'unknown'
								? `The IndexedDB checkpoint store option ${quoteFaultText(fault.key ?? '')} is not recognized.`
								: 'An IndexedDB checkpoint store requires a non-empty database name.',
						{ code: 'ARGUMENT' },
					),
			},
		)
		if (!supportsIndexedDB()) {
			throw new InferError('The page offers no IndexedDB, which a checkpoint store persists in.', {
				code: 'HOST',
				context: { capability: 'indexedDB' },
			})
		}
		this.#database = createIndexedDBDatabase({ name, stores: CHECKPOINT_STORES })
	}

	/**
	 * Writes a checkpoint entry into IndexedDB under its validated identifier.
	 *
	 * @param entry - The identifier and serialized GGUF v3 checkpoint bytes
	 * @param signal - Cancels the write before committing to IndexedDB
	 */
	async save(entry: CheckpointEntry, signal?: AbortSignal): Promise<void> {
		checkSignal(signal, 'The checkpoint save')
		if (!isRecord(entry) || !isUint8Array(entry['bytes'])) {
			throw new InferError('A checkpoint entry requires a valid id and Uint8Array bytes.', {
				code: 'ARGUMENT',
			})
		}
		checkCheckpointId(entry.id)
		await this.#write('save', signal, (store) =>
			store.set({ id: entry.id, bytes: new Uint8Array(entry.bytes) }),
		)
	}

	/**
	 * Loads a stored checkpoint entry by identifier, or `undefined` when absent.
	 *
	 * @param id - The validated checkpoint identifier
	 * @param signal - Cancels the read
	 * @returns The stored entry, or `undefined` when missing
	 */
	async load(id: string, signal?: AbortSignal): Promise<CheckpointEntry | undefined> {
		checkSignal(signal, 'The checkpoint load')
		checkCheckpointId(id)
		const record = await this.#database
			.store(CHECKPOINT_STORE_NAME)
			.get(id)
			.catch((cause: unknown) => {
				throw this.#fail(cause, 'load', signal)
			})
		checkSignal(signal, 'The checkpoint load')
		if (record === undefined) return undefined
		const bytes = record['bytes']
		if (!isUint8Array(bytes)) {
			throw new InferError(`The stored checkpoint ${quoteFaultText(id)} holds malformed bytes.`, {
				code: 'FORMAT',
				context: { id },
			})
		}
		return { id, bytes: new Uint8Array(bytes) }
	}

	/**
	 * Checks whether a checkpoint identifier is present in the store.
	 *
	 * @param id - The validated checkpoint identifier
	 * @param signal - Cancels the presence check
	 * @returns True if the checkpoint exists; false otherwise
	 */
	async has(id: string, signal?: AbortSignal): Promise<boolean> {
		checkSignal(signal, 'The checkpoint check')
		checkCheckpointId(id)
		const present = await this.#database
			.store(CHECKPOINT_STORE_NAME)
			.has(id)
			.catch((cause: unknown) => {
				throw this.#fail(cause, 'check', signal)
			})
		checkSignal(signal, 'The checkpoint check')
		return present
	}

	/**
	 * Lists the stored checkpoint identifiers in ascending order.
	 *
	 * @param signal - Cancels the key listing
	 * @returns The sorted checkpoint identifiers
	 */
	async list(signal?: AbortSignal): Promise<readonly string[]> {
		checkSignal(signal, 'The checkpoint list')
		const keys = await this.#database
			.store(CHECKPOINT_STORE_NAME)
			.keys()
			.catch((cause: unknown) => {
				throw this.#fail(cause, 'list', signal)
			})
		checkSignal(signal, 'The checkpoint list')
		return keys.filter(isCheckpointId).toSorted()
	}

	/**
	 * Deletes a stored checkpoint by identifier; a missing identifier is a no-op.
	 *
	 * @param id - The validated checkpoint identifier
	 * @param signal - Cancels the removal
	 */
	async remove(id: string, signal?: AbortSignal): Promise<void> {
		checkSignal(signal, 'The checkpoint removal')
		checkCheckpointId(id)
		await this.#write('removal', signal, (store) => store.remove(id))
	}

	/**
	 * Deletes every stored checkpoint from IndexedDB.
	 *
	 * @param signal - Cancels the clear operation
	 */
	async clear(signal?: AbortSignal): Promise<void> {
		checkSignal(signal, 'The checkpoint clear')
		await this.#write('clear', signal, (store) => store.clear())
	}

	// Executes one mutating IndexedDB operation inside a transaction that aborts when the signal fires before commit.
	async #write(
		step: string,
		signal: AbortSignal | undefined,
		action: (store: IndexedDBTransactionStoreInterface) => Promise<unknown>,
	): Promise<void> {
		await this.#database
			.write(CHECKPOINT_STORE_NAME, async (transaction) => {
				checkSignal(signal, `The checkpoint ${step}`)
				const listener = new AbortController()
				try {
					signal?.addEventListener(
						'abort',
						() => {
							if (transaction.active) {
								try {
									transaction.abort()
								} catch {
									// Transaction already settled before the abort listener ran.
								}
							}
						},
						{ once: true, signal: listener.signal },
					)
					await action(transaction.store(CHECKPOINT_STORE_NAME))
					checkSignal(signal, `The checkpoint ${step}`)
				} finally {
					listener.abort()
				}
			})
			.catch((cause: unknown) => {
				throw this.#fail(cause, step, signal)
			})
	}

	// Translates an IndexedDB failure into a typed InferError, preserving abort priority.
	#fail(cause: unknown, step: string, signal: AbortSignal | undefined): InferError {
		checkSignal(signal, `The checkpoint ${step}`)
		if (isInferError(cause)) return cause
		return buildSourceError(
			cause,
			`The IndexedDB checkpoint store failed to ${step}: ${cause instanceof Error ? cause.message : String(cause)}`,
			signal,
		)
	}
}
