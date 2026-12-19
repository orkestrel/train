import type { CheckpointEntry, CheckpointStoreInterface } from '@src/core'
import type { FileCheckpointStoreOptions } from '../types.js'
import {
	isCodedError,
	isRecord,
	isString,
	isUint8Array,
	requiredOption,
	resolveOptionFields,
} from '@orkestrel/contract'
import { checkSignal, InferError, quoteFaultText } from '@orkestrel/infer'
import { checkCheckpointId, CHECKPOINT_FILE_EXTENSION, isCheckpointId } from '@src/core'
import { randomUUID } from 'node:crypto'
import { mkdir, readdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

/**
 * Persists training checkpoints as atomic GGUF v3 files in a local directory.
 *
 * @remarks
 * Validates every checkpoint identifier against `CHECKPOINT_ID_PATTERN` before touching the
 * filesystem. Writes bytes to `<directory>/<id>.<uuid>.part` with exclusive creation (`flag: 'wx'`)
 * and atomically renames over `<directory>/<id>.gguf`, unlinking the temporary `.part` file on any
 * error or `AbortSignal`. Removing a missing identifier is a no-op, and loading one returns
 * `undefined`.
 *
 * @example
 * ```ts
 * import { createFileCheckpointStore } from '@orkestrel/train/server'
 *
 * const store = createFileCheckpointStore({ directory: 'checkpoints' })
 * await store.save({ id: 'step-10', bytes })
 * await store.has('step-10') // true
 * ```
 */
export class FileCheckpointStore implements CheckpointStoreInterface {
	readonly #directory: string
	readonly #pending = new Map<symbol, Promise<void>>()

	/**
	 * Creates a filesystem-backed checkpoint store rooted at `options.directory`.
	 *
	 * @param options - The directory configuration
	 */
	constructor(options: FileCheckpointStoreOptions) {
		const { directory } = resolveOptionFields(
			options,
			{
				directory: requiredOption(
					(value): value is string => isString(value) && value.trim().length > 0,
				),
			},
			{
				door: 'FileCheckpointStore',
				refuse: (fault) =>
					new InferError(
						fault.reason === 'unknown'
							? `The file checkpoint store option ${quoteFaultText(fault.key ?? '')} is not recognized.`
							: 'A file checkpoint store requires a non-empty directory path in options.directory.',
						{ code: 'ARGUMENT' },
					),
			},
		)
		this.#directory = directory
	}

	/**
	 * Writes a checkpoint entry atomically under its validated identifier.
	 *
	 * @param entry - The identifier and serialized GGUF v3 checkpoint bytes
	 * @param signal - Cancels the write and removes any temporary part file
	 */
	async save(entry: CheckpointEntry, signal?: AbortSignal): Promise<void> {
		checkSignal(signal, 'The checkpoint save')
		if (!isRecord(entry) || !isUint8Array(entry['bytes'])) {
			throw new InferError('A checkpoint entry requires a valid id and Uint8Array bytes.', {
				code: 'ARGUMENT',
			})
		}
		checkCheckpointId(entry.id)
		return this.#serialize('save', signal, () => this.#writeEntry(entry, signal))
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
		try {
			const bytes = await readFile(this.#path(id), { signal })
			checkSignal(signal, 'The checkpoint load')
			return { id, bytes: new Uint8Array(bytes) }
		} catch (error) {
			checkSignal(signal, 'The checkpoint load')
			if (isCodedError(error) && (error.code === 'ENOENT' || error.code === 'ENOTDIR')) {
				return undefined
			}
			throw error
		}
	}

	/**
	 * Checks whether a checkpoint identifier is present in the store.
	 *
	 * @param id - The validated checkpoint identifier
	 * @param signal - Cancels the presence check
	 * @returns True if the checkpoint file exists; false otherwise
	 */
	async has(id: string, signal?: AbortSignal): Promise<boolean> {
		checkSignal(signal, 'The checkpoint check')
		checkCheckpointId(id)
		try {
			const info = await stat(this.#path(id))
			checkSignal(signal, 'The checkpoint check')
			return info.isFile()
		} catch (error) {
			checkSignal(signal, 'The checkpoint check')
			if (isCodedError(error) && (error.code === 'ENOENT' || error.code === 'ENOTDIR')) {
				return false
			}
			throw error
		}
	}

	/**
	 * Lists the stored checkpoint identifiers in ascending order.
	 *
	 * @param signal - Cancels the directory listing
	 * @returns The sorted checkpoint identifiers
	 */
	async list(signal?: AbortSignal): Promise<readonly string[]> {
		checkSignal(signal, 'The checkpoint list')
		try {
			const entries = await readdir(this.#directory, { withFileTypes: true })
			checkSignal(signal, 'The checkpoint list')
			return entries
				.filter((entry) => entry.isFile() && entry.name.endsWith(CHECKPOINT_FILE_EXTENSION))
				.map((entry) => entry.name.slice(0, -CHECKPOINT_FILE_EXTENSION.length))
				.filter((id) => isCheckpointId(id))
				.toSorted()
		} catch (error) {
			checkSignal(signal, 'The checkpoint list')
			if (isCodedError(error) && error.code === 'ENOENT') return []
			throw error
		}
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
		return this.#serialize('removal', signal, () => this.#removeEntry(id))
	}

	/**
	 * Deletes every stored checkpoint in the store directory.
	 *
	 * @param signal - Cancels the clear operation
	 */
	async clear(signal?: AbortSignal): Promise<void> {
		checkSignal(signal, 'The checkpoint clear')
		return this.#serialize('clear', signal, () => this.#clearEntries(signal))
	}

	// Queues a mutating store operation behind all active mutations.
	#serialize(
		step: string,
		signal: AbortSignal | undefined,
		action: () => Promise<void>,
	): Promise<void> {
		const prior = [...this.#pending.values()]
		const token = Symbol('checkpoint')
		const task = this.#runSerialized(token, prior, step, signal, action)
		this.#pending.set(token, task)
		return task
	}

	// Waits for prior mutations to settle, rechecks abort state, runs the mutation, and releases its token.
	async #runSerialized(
		token: symbol,
		prior: ReadonlyArray<Promise<void>>,
		step: string,
		signal: AbortSignal | undefined,
		action: () => Promise<void>,
	): Promise<void> {
		try {
			await Promise.allSettled(prior)
			checkSignal(signal, `The checkpoint ${step}`)
			await action()
		} finally {
			this.#pending.delete(token)
		}
	}

	// Writes a validated checkpoint entry through a unique temporary part file and renames it into place.
	async #writeEntry(entry: CheckpointEntry, signal: AbortSignal | undefined): Promise<void> {
		await mkdir(this.#directory, { recursive: true })
		checkSignal(signal, 'The checkpoint save')
		const target = this.#path(entry.id)
		const part = this.#part(entry.id)
		try {
			await writeFile(part, entry.bytes, { flag: 'wx', signal })
			checkSignal(signal, 'The checkpoint save')
			await rename(part, target)
		} catch (error) {
			// Remove any partial or aborted temporary file beside committed checkpoints.
			await rm(part, { force: true, maxRetries: 3 }).catch(() => undefined)
			checkSignal(signal, 'The checkpoint save')
			throw error
		}
	}

	// Removes a validated checkpoint file when present.
	async #removeEntry(id: string): Promise<void> {
		await rm(this.#path(id), { force: true })
	}

	// Lists and removes every checkpoint file within one serialized critical section.
	async #clearEntries(signal: AbortSignal | undefined): Promise<void> {
		const ids = await this.list(signal)
		for (const id of ids) {
			checkSignal(signal, 'The checkpoint clear')
			await rm(this.#path(id), { force: true })
		}
	}

	// Resolves the committed GGUF file path for a validated checkpoint id.
	#path(id: string): string {
		return join(this.#directory, `${id}${CHECKPOINT_FILE_EXTENSION}`)
	}

	// Resolves a unique temporary part file path inside the store directory.
	#part(id: string): string {
		return `${join(this.#directory, id)}.${randomUUID()}.part`
	}
}
