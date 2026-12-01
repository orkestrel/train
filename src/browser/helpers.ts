import type { Checkpoint, CheckpointReadOptions, TrainerRow } from '@src/core'
import { checkSignal, digestBytes, MemorySource } from '@orkestrel/learn'
import {
	checkCheckpointId,
	CHECKPOINT_FILE_EXTENSION,
	computeHeadName,
	readCheckpointGGUF,
	readTrainerRows,
} from '@src/core'
import { CHECKPOINT_FILE_TYPE, HEAD_FILE_TYPE } from './constants.js'

/**
 * Reads a byte stream to the end as UTF-8 text.
 *
 * @remarks
 * Decodes through a `Response`, which strips a byte order mark. With a signal, the stream is piped
 * through a pass-through transform under it, so an abort cancels the read mid-stream and rejects
 * with the `ABORT` code; a stream that fails otherwise rejects with its own error.
 *
 * @param stream - The bytes
 * @param signal - Cancels the read
 * @returns The text
 *
 * @example
 * ```ts
 * await readStreamText(new Blob(['{"state":"user: hi","label":"chatter"}\n']).stream())
 * ```
 */
export async function readStreamText(
	stream: ReadableStream<Uint8Array>,
	signal?: AbortSignal,
): Promise<string> {
	checkSignal(signal, 'The row read')
	const piped =
		signal === undefined
			? stream
			: stream.pipeThrough(new TransformStream<Uint8Array, Uint8Array>(), { signal })
	try {
		return await new Response(piped).text()
	} catch (error) {
		checkSignal(signal, 'The row read')
		throw error
	}
}

/**
 * Reads training rows from NDJSON bytes a page holds: a `Blob`, such as a `File` from an input, or a
 * byte stream, such as a fetch body.
 *
 * @remarks
 * Decodes the bytes with `readStreamText` and reads the text with `readTrainerRows`, rejecting as each
 * states.
 *
 * @param source - The NDJSON bytes
 * @param signal - Cancels the read; it then rejects with the `ABORT` code
 * @returns The rows, in line order
 *
 * @example
 * ```ts
 * const rows = await readRowStream(input.files[0])
 * const result = await trainer.execute(rows)
 * ```
 */
export async function readRowStream(
	source: Blob | ReadableStream<Uint8Array>,
	signal?: AbortSignal,
): Promise<readonly TrainerRow[]> {
	const stream = 'getReader' in source ? source : source.stream()
	return readTrainerRows([await readStreamText(stream, signal)], signal)
}

/**
 * Builds the `File` a page hands back for a head file, named by its content.
 *
 * @remarks
 * The name is `computeHeadName` of the bytes, the digest learn's head reports, and the type is
 * `HEAD_FILE_TYPE`. A page can store it or offer it for download through an object URL.
 *
 * @param bytes - The head file's bytes
 * @returns The file
 *
 * @example
 * ```ts
 * const file = await buildHeadFile(result.bytes)
 * file.name // '3f2a…9c.gguf'
 * ```
 */
export async function buildHeadFile(bytes: Uint8Array<ArrayBuffer>): Promise<File> {
	return new File([bytes], await computeHeadName(bytes), { type: HEAD_FILE_TYPE })
}

/**
 * Reads a byte stream to the end as raw bytes.
 *
 * @remarks
 * With a signal, pipes the stream through a pass-through transform under it so an abort cancels the
 * read mid-stream and rejects with the `ABORT` code.
 *
 * @param stream - The byte stream
 * @param signal - Cancels the read
 * @returns The collected bytes
 *
 * @example
 * ```ts
 * await readStreamBytes(new Blob([Uint8Array.of(1, 2)]).stream()) // Uint8Array [1, 2]
 * ```
 */
export async function readStreamBytes(
	stream: ReadableStream<Uint8Array>,
	signal?: AbortSignal,
): Promise<Uint8Array<ArrayBuffer>> {
	checkSignal(signal, 'The checkpoint read')
	const piped =
		signal === undefined
			? stream
			: stream.pipeThrough(new TransformStream<Uint8Array, Uint8Array>(), { signal })
	try {
		return new Uint8Array(await new Response(piped).arrayBuffer())
	} catch (error) {
		checkSignal(signal, 'The checkpoint read')
		throw error
	}
}

/**
 * Reads and validates a GGUF v3 training checkpoint from a browser `Blob`, `File`, or
 * `ReadableStream`.
 *
 * @remarks
 * Reads the stream bytes through `readStreamBytes` and parses them through `readCheckpointGGUF`,
 * enforcing format, tensor triple, finite value, and optional binding checks.
 *
 * @param source - The checkpoint `Blob`, `File`, or byte stream
 * @param options - Optional expected bindings and abort signal
 * @returns The decoded and validated checkpoint
 *
 * @example
 * ```ts
 * const checkpoint = await readCheckpointStream(file, { base: backbone.digest })
 * checkpoint.mode // 'adapter'
 * ```
 */
export async function readCheckpointStream(
	source: Blob | ReadableStream<Uint8Array>,
	options: CheckpointReadOptions = {},
): Promise<Checkpoint> {
	checkSignal(options.signal, 'The checkpoint read')
	const stream = 'getReader' in source ? source : source.stream()
	const bytes = await readStreamBytes(stream, options.signal)
	return readCheckpointGGUF(new MemorySource(bytes), options)
}

/**
 * Builds the `File` a page hands back for a checkpoint GGUF file, named by an explicit identifier
 * or its SHA-256 content digest.
 *
 * @remarks
 * When `id` is supplied, validates it against `CHECKPOINT_ID_PATTERN` and names the file
 * `<id>.gguf`; otherwise computes `<sha256>.gguf`. Uses `CHECKPOINT_FILE_TYPE`.
 *
 * @param bytes - The serialized GGUF v3 checkpoint bytes
 * @param id - Optional validated checkpoint identifier for the filename stem
 * @returns The browser `File`
 *
 * @example
 * ```ts
 * const file = await buildCheckpointFile(bytes, 'step-10')
 * file.name // 'step-10.gguf'
 * ```
 */
export async function buildCheckpointFile(
	bytes: Uint8Array<ArrayBuffer>,
	id?: string,
): Promise<File> {
	if (id !== undefined) checkCheckpointId(id)
	const stem = id ?? (await digestBytes(bytes))
	return new File([bytes], `${stem}${CHECKPOINT_FILE_EXTENSION}`, {
		type: CHECKPOINT_FILE_TYPE,
	})
}
