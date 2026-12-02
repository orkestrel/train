import type { FileHandle } from 'node:fs/promises'
import type {
	ByteSinkInterface,
	MergeGGUFOptions,
	MergeSafetensorsOptions,
	TrainerRow,
} from '@src/core'
import { checkSignal } from '@orkestrel/infer'
import {
	computeHeadName,
	mergeGGUF,
	mergeSafetensors,
	readTrainerRows,
	writeByteSink,
} from '@src/core'
import { randomUUID } from 'node:crypto'
import { createReadStream } from 'node:fs'
import { open, rename, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

/**
 * Reads training rows from an NDJSON file, one row per line.
 *
 * @remarks
 * Streams the file as UTF-8 text into `readTrainerRows`, which reads it through `@orkestrel/ndjson` and
 * rejects as it states. Rejects with the file system's error when the file cannot be read; an early
 * rejection closes the file, and an aborted signal rejects before the file opens.
 *
 * @param path - The NDJSON file
 * @param signal - Cancels the read between chunks; it then rejects with the `ABORT` code
 * @returns The rows, in line order
 *
 * @example
 * ```ts
 * const rows = await readRowFile('rows/train.ndjson')
 * const result = await trainer.execute(rows)
 * ```
 */
export async function readRowFile(
	path: string | URL,
	signal?: AbortSignal,
): Promise<readonly TrainerRow[]> {
	checkSignal(signal, 'The row read')
	return readTrainerRows(createReadStream(path, { encoding: 'utf8' }), signal)
}

/**
 * Writes a head file into a directory under its content name, and returns its path.
 *
 * @remarks
 * The name is `computeHeadName` of the bytes, the digest `@orkestrel/infer`'s head reports, so writing the same
 * head twice leaves one file. The bytes go to a fresh temporary file beside it that is then renamed
 * over the name, so a reader never sees a partial head; on a failure the temporary file is removed and
 * the write's failure rethrown, never one from that removal. Rejects with the file system's error when
 * the directory is missing or refuses the write.
 *
 * @param directory - The directory to write into
 * @param bytes - The head file's bytes
 * @returns The written file's path
 *
 * @example
 * ```ts
 * const path = await writeHeadFile('heads', result.bytes) // 'heads/3f2a…9c.gguf'
 * ```
 */
export async function writeHeadFile(
	directory: string,
	bytes: Uint8Array<ArrayBuffer>,
): Promise<string> {
	const path = join(directory, await computeHeadName(bytes))
	const part = `${path}.${randomUUID()}.part`
	try {
		await writeFile(part, bytes, { flag: 'wx' })
		await rename(part, path)
	} catch (error) {
		// A path under a non-directory refuses the removal too; the write's failure is the one to report.
		await rm(part, { force: true, maxRetries: 3 }).catch(() => undefined)
		throw error
	}
	return path
}

/**
 * Wraps an open Node `FileHandle` as a `ByteSinkInterface` that writes each chunk sequentially and
 * closes the handle at most once on `close` or `abort`.
 *
 * @param handle - The open file handle to wrap
 * @returns The `ByteSinkInterface` backed by `handle`
 *
 * @example
 * ```ts
 * const sink = buildFileByteSink(handle)
 * ```
 */
export function buildFileByteSink(handle: FileHandle): ByteSinkInterface {
	const closed = new Set<FileHandle>()
	return {
		async write(chunk) {
			await handle.writeFile(chunk)
		},
		async close() {
			if (!closed.has(handle)) {
				closed.add(handle)
				await handle.close()
			}
		},
		async abort() {
			if (!closed.has(handle)) {
				closed.add(handle)
				await handle.close()
			}
		},
	}
}

/**
 * Streams an async iterable of byte chunks into an exclusive temporary `.part` file beside `path`,
 * atomically renames it over `path` on completion, and removes the `.part` file on error or abort.
 *
 * @remarks
 * Opens `<path>.<uuid>.part` with `flag: 'wx'` so concurrent writers never collide and readers
 * never observe partial output. Checks `signal` before opening and between chunks.
 *
 * @param path - The final destination file path
 * @param chunks - The async iterable of byte chunks to persist
 * @param signal - Cancels the write; rejects with the `ABORT` code and removes the `.part` file
 * @returns The written destination `path`
 *
 * @example
 * ```ts
 * await writeMergedFile('merged.gguf', mergeGGUF({ source, adapter }))
 * ```
 */
export async function writeMergedFile(
	path: string,
	chunks: AsyncIterable<Uint8Array>,
	signal?: AbortSignal,
): Promise<string> {
	checkSignal(signal, 'The merged file write')
	const part = `${path}.${randomUUID()}.part`
	const handle = await open(part, 'wx')
	const sink = buildFileByteSink(handle)
	try {
		await writeByteSink(chunks, sink, signal)
		await rename(part, path)
	} catch (error) {
		await sink.abort?.(error)
		await rm(part, { force: true, maxRetries: 3 }).catch(() => undefined)
		throw error
	}
	return path
}

/**
 * Streams an adapter- or section-merged safetensors file to `path` atomically through an exclusive
 * `.part` file.
 *
 * @remarks
 * Uses `mergeSafetensors` so untargeted tensors stream in bounded slices and targeted tensors merge
 * strip-by-strip without holding the base checkpoint in memory. Unlinks `<path>.<uuid>.part` on
 * error or `AbortSignal`.
 *
 * @param path - The destination safetensors file path
 * @param options - The streaming merge options
 * @returns The written destination `path`
 *
 * @example
 * ```ts
 * await writeMergedSafetensorsFile('model.safetensors', { source, adapter, architecture })
 * ```
 */
export async function writeMergedSafetensorsFile(
	path: string,
	options: MergeSafetensorsOptions,
): Promise<string> {
	return writeMergedFile(path, mergeSafetensors(options), options.signal)
}

/**
 * Streams an adapter- or section-merged GGUF v3 file to `path` atomically through an exclusive
 * `.part` file.
 *
 * @remarks
 * Uses `mergeGGUF` so base metadata copies verbatim, untargeted quantized tensors stream
 * byte-for-byte unchanged, and targeted tensors merge strip-by-strip into `F32`, `BF16`, `Q8_0`, or
 * `Q4_K`. Unlinks `<path>.<uuid>.part` on error or `AbortSignal`.
 *
 * @param path - The destination GGUF file path
 * @param options - The streaming merge options
 * @returns The written destination `path`
 *
 * @example
 * ```ts
 * await writeMergedGGUFFile('model.gguf', { source, adapter, format: 'F32' })
 * ```
 */
export async function writeMergedGGUFFile(
	path: string,
	options: MergeGGUFOptions,
): Promise<string> {
	return writeMergedFile(path, mergeGGUF(options), options.signal)
}
