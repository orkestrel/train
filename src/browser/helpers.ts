import type {
	Checkpoint,
	CheckpointReadOptions,
	MergeGGUFOptions,
	MergeSafetensorsOptions,
	TrainerRow,
} from '@src/core'
import { checkSignal, digestBytes, InferError, MemorySource } from '@orkestrel/infer'
import { createNDJSONParser } from '@orkestrel/ndjson'
import {
	checkCheckpointId,
	CHECKPOINT_FILE_EXTENSION,
	computeHeadName,
	isTrainerRow,
	mergeGGUF,
	mergeSafetensors,
	readCheckpointGGUF,
	renderRowRefusal,
} from '@src/core'
import {
	CHECKPOINT_FILE_TYPE,
	HEAD_FILE_TYPE,
	SAFETENSORS_FILE_NAME,
	SAFETENSORS_FILE_TYPE,
} from './constants.js'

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
	checkSignal(signal, 'The row read')
	const stream = 'getReader' in source ? source : source.stream()
	const piped =
		signal === undefined
			? stream
			: stream.pipeThrough(new TransformStream<Uint8Array, Uint8Array>(), { signal })
	const decoder = new TextDecoder('utf-8', { fatal: false })
	const bomState = { checked: false }
	const textStream = piped.pipeThrough(
		new TransformStream<Uint8Array, string>({
			transform(chunk, controller) {
				const decoded = decoder.decode(chunk, { stream: true })
				if (decoded.length === 0) return
				const text = !bomState.checked && decoded.startsWith('\ufeff') ? decoded.slice(1) : decoded
				bomState.checked = true
				if (text.length > 0) controller.enqueue(text)
			},
			flush(controller) {
				const tail = decoder.decode()
				const text = !bomState.checked && tail.startsWith('\ufeff') ? tail.slice(1) : tail
				if (text.length > 0) controller.enqueue(text)
			},
		}),
	)
	const parser = createNDJSONParser()
	const reader = textStream.getReader()
	const rows: TrainerRow[] = []
	const counts = [0]
	try {
		for (;;) {
			checkSignal(signal, 'The row read')
			const step = await reader.read()
			if (step.done) break
			for (const record of parser.parse(step.value)) {
				counts[0] = (counts[0] ?? 0) + 1
				const recordIndex = counts[0] ?? 1
				if (!isTrainerRow(record)) {
					throw new InferError(renderRowRefusal(record, `Record ${recordIndex}`), {
						code: 'FORMAT',
						context: { record: recordIndex },
					})
				}
				rows.push(
					record.group === undefined
						? { state: record.state, label: record.label }
						: { state: record.state, label: record.label, group: record.group },
				)
			}
		}
		checkSignal(signal, 'The row read')
		for (const record of parser.parse('\n')) {
			counts[0] = (counts[0] ?? 0) + 1
			const recordIndex = counts[0] ?? 1
			if (!isTrainerRow(record)) {
				throw new InferError(renderRowRefusal(record, `Record ${recordIndex}`), {
					code: 'FORMAT',
					context: { record: recordIndex },
				})
			}
			rows.push(
				record.group === undefined
					? { state: record.state, label: record.label }
					: { state: record.state, label: record.label, group: record.group },
			)
		}
		return rows
	} catch (error) {
		checkSignal(signal, 'The row read')
		throw error
	} finally {
		reader.releaseLock()
	}
}

/**
 * Builds the `File` a page hands back for a head file, named by its content.
 *
 * @remarks
 * The name is `computeHeadName` of the bytes, the digest `@orkestrel/infer`'s head reports, and the type is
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

/**
 * Wraps an async iterable of byte chunks as a pull-driven browser `ReadableStream`.
 *
 * @remarks
 * Pulls one chunk at a time from the underlying async iterator so streaming merges remain bounded
 * in memory, and calls `iterator.return()` when the stream is cancelled.
 *
 * @param chunks - The async iterable of byte chunks
 * @returns A pull-driven `ReadableStream`
 *
 * @example
 * ```ts
 * const stream = buildByteStream(mergeGGUF({ source, adapter }))
 * ```
 */
export function buildByteStream(
	chunks: AsyncIterable<Uint8Array<ArrayBuffer>>,
): ReadableStream<Uint8Array<ArrayBuffer>> {
	const iterator = chunks[Symbol.asyncIterator]()
	return new ReadableStream<Uint8Array<ArrayBuffer>>({
		async pull(controller) {
			const step = await iterator.next()
			if (step.done === true) {
				controller.close()
				return
			}
			controller.enqueue(step.value)
		},
		async cancel() {
			await iterator.return?.()
		},
	})
}

/**
 * Streams an adapter- or section-merged safetensors file in the browser as a pull-driven
 * `ReadableStream`.
 *
 * @remarks
 * Delegates to `mergeSafetensors` and `buildByteStream`, pulling bounded slices without holding the
 * full base checkpoint in memory.
 *
 * @param options - The streaming safetensors merge options
 * @returns A `ReadableStream` yielding merged safetensors bytes
 *
 * @example
 * ```ts
 * const stream = streamMergedSafetensors({ source, adapter, architecture })
 * ```
 */
export function streamMergedSafetensors(
	options: MergeSafetensorsOptions,
): ReadableStream<Uint8Array<ArrayBuffer>> {
	return buildByteStream(mergeSafetensors(options))
}

/**
 * Streams an adapter- or section-merged GGUF v3 file in the browser as a pull-driven
 * `ReadableStream`.
 *
 * @remarks
 * Delegates to `mergeGGUF` and `buildByteStream`, pulling bounded slices without holding the full
 * base checkpoint in memory, supporting `F32`, `BF16`, `Q8_0`, and `Q4_K` targeted tensor formats.
 *
 * @param options - The streaming GGUF merge options
 * @returns A `ReadableStream` yielding merged GGUF v3 bytes
 *
 * @example
 * ```ts
 * const stream = streamMergedGGUF({ source, adapter, format: 'F32' })
 * ```
 */
export function streamMergedGGUF(
	options: MergeGGUFOptions,
): ReadableStream<Uint8Array<ArrayBuffer>> {
	return buildByteStream(mergeGGUF(options))
}

/**
 * Builds a browser `File` containing adapter- or section-merged safetensors bytes assembled from
 * `mergeSafetensors`.
 *
 * @remarks
 * Collects streamed chunks into a `File` with media type `SAFETENSORS_FILE_TYPE` and filename
 * `name` (defaulting to `SAFETENSORS_FILE_NAME`).
 *
 * @param options - The streaming safetensors merge options
 * @param name - Optional filename for the returned `File`. Default: `SAFETENSORS_FILE_NAME`
 * @returns The assembled browser `File`
 *
 * @example
 * ```ts
 * const file = await buildMergedSafetensorsFile({ source, adapter, architecture })
 * file.name // 'model.safetensors'
 * ```
 */
export async function buildMergedSafetensorsFile(
	options: MergeSafetensorsOptions,
	name: string = SAFETENSORS_FILE_NAME,
): Promise<File> {
	const chunks: Array<Uint8Array<ArrayBuffer>> = []
	for await (const chunk of mergeSafetensors(options)) {
		chunks.push(chunk)
	}
	return new File(chunks, name, { type: SAFETENSORS_FILE_TYPE })
}
