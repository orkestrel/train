import type { TrainerRow } from '@src/core'
import { checkSignal } from '@orkestrel/learn'
import { computeHeadName, readTrainerRows } from '@src/core'
import { randomUUID } from 'node:crypto'
import { createReadStream } from 'node:fs'
import { rename, rm, writeFile } from 'node:fs/promises'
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
 * The name is `computeHeadName` of the bytes, the digest learn's head reports, so writing the same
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
