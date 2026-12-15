import {
	createBackbone,
	createSerialExecutor,
	digestBytes,
	isInferError,
	MemorySource,
	readSafetensors,
} from '@orkestrel/infer'
import { captureProduction, requireValue } from '@orkestrel/test'
import {
	buildByteStream,
	buildCheckpointFile,
	buildHeadFile,
	buildMergedSafetensorsFile,
	CHECKPOINT_FILE_TYPE,
	HEAD_FILE_TYPE,
	readCheckpointStream,
	readRowStream,
	readStreamBytes,
	readStreamText,
	SAFETENSORS_FILE_NAME,
	SAFETENSORS_FILE_TYPE,
	streamMergedGGUF,
	streamMergedSafetensors,
} from '@src/browser'
import { buildCheckpointGGUF, readTrainerCSV } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildQ80TinyBase,
	buildSampleAdapter,
	buildSampleSafetensorsBase,
	buildSampleSection,
	buildTinyBase,
	computeCosine,
	extractCode,
	iterateChunks,
	TINY_ARCHITECTURE,
	TINY_Q80_ARCHITECTURE,
} from '../../setup.js'

const text = '{"state":"user: hi","label":"chatter"}\n{"state":"user: no","label":"correction"}\n'
const expected = [
	{ state: 'user: hi', label: 'chatter' },
	{ state: 'user: no', label: 'correction' },
]

describe('readStreamText', () => {
	it('decodes UTF-8 split inside a character and strips a byte order mark', async () => {
		const bytes = new TextEncoder().encode(`${String.fromCodePoint(0xfeff)}café`)
		const stream = new ReadableStream<Uint8Array>({
			start(source) {
				source.enqueue(bytes.subarray(0, 7))
				source.enqueue(bytes.subarray(7))
				source.close()
			},
		})
		expect(await readStreamText(stream)).toBe('café')
	})

	it('rejects with the ABORT code when the signal aborts mid-stream', async () => {
		const controller = new AbortController()
		const stream = new ReadableStream<Uint8Array>({
			start(source) {
				source.enqueue(new TextEncoder().encode('{"state":'))
			},
		})
		const pending = readStreamText(stream, controller.signal).catch((caught: unknown) => caught)
		controller.abort()
		const error: unknown = await pending
		expect(isInferError(error) && error.code).toBe('ABORT')
	})
})

describe('readRowStream', () => {
	it('reads the rows of a Blob and of a byte stream', async () => {
		expect(await readRowStream(new Blob([text]))).toStrictEqual(expected)
		expect(await readRowStream(new Blob([text]).stream())).toStrictEqual(expected)
	})

	it('refuses a record that is not a row, and an aborted read', async () => {
		const wrong = new Blob(['{"state":"s","label":"l","id":1}\n'])
		const refused: unknown = await readRowStream(wrong).catch((caught: unknown) => caught)
		expect(isInferError(refused) && refused.code).toBe('FORMAT')
		const signal = AbortSignal.abort()
		const aborted: unknown = await readRowStream(new Blob([text]), signal).catch(
			(caught: unknown) => caught,
		)
		expect(isInferError(aborted) && aborted.code).toBe('ABORT')
	})

	it('reads CSV training rows uniformly in Chromium through readTrainerCSV', async () => {
		const csvBlob = new Blob([
			'state,label,group\n"user: hi, world",chatter,g1\n"user: no",refund,\n',
		])
		const rows = readTrainerCSV(await readStreamText(csvBlob.stream()))
		expect(rows).toStrictEqual([
			{ state: 'user: hi, world', label: 'chatter', group: 'g1' },
			{ state: 'user: no', label: 'refund' },
		])
	})

	it('decodes multi-byte UTF-8 characters split across ReadableStream chunks with leading BOM', async () => {
		const encoded = new TextEncoder().encode(
			'\uFEFF{"state":"café 🚀","label":"ok"}\n{"state":"next","label":"done"}\n',
		)
		const stream = new ReadableStream<Uint8Array>({
			start(source) {
				source.enqueue(encoded.slice(0, 2))
				source.enqueue(encoded.slice(2, 18))
				source.enqueue(encoded.slice(18, 22))
				source.enqueue(encoded.slice(22))
				source.close()
			},
		})
		const rows = await readRowStream(stream)
		expect(rows).toStrictEqual([
			{ state: 'café 🚀', label: 'ok' },
			{ state: 'next', label: 'done' },
		])
	})
})

describe('buildHeadFile', () => {
	it('names the file by its digest and carries its bytes', async () => {
		const bytes = Uint8Array.of(9, 8, 7)
		const file = await buildHeadFile(bytes)
		expect(file.name).toBe(`${await digestBytes(bytes)}.gguf`)
		expect(file.type).toBe(HEAD_FILE_TYPE)
		expect(new Uint8Array(await file.arrayBuffer())).toStrictEqual(bytes)
	})
})

describe('readStreamBytes', () => {
	it('reads all chunks of a byte stream and rejects with ABORT when cancelled', async () => {
		const stream = new ReadableStream<Uint8Array>({
			start(source) {
				source.enqueue(Uint8Array.of(1, 2))
				source.enqueue(Uint8Array.of(3, 4))
				source.close()
			},
		})
		expect(await readStreamBytes(stream)).toStrictEqual(Uint8Array.of(1, 2, 3, 4))

		const controller = new AbortController()
		const pendingStream = new ReadableStream<Uint8Array>({
			start(source) {
				source.enqueue(Uint8Array.of(1))
			},
		})
		const pending = captureProduction(() => readStreamBytes(pendingStream, controller.signal))
		controller.abort()
		expect(extractCode(await pending)).toBe('ABORT')
	})
})

describe('readCheckpointStream', () => {
	it('decodes and validates a GGUF checkpoint from a Blob or ReadableStream and refuses binding mismatches', async () => {
		const bytes = buildCheckpointGGUF({
			mode: 'adapter',
			base: 'a'.repeat(64),
			dataset: 'b'.repeat(64),
			step: 2,
			epoch: 0,
			cursor: 4,
			seed: 7,
			rng: 7,
			config: { rate: 0.01 },
			targets: [
				{
					name: 'blk.0.attn_q.lora_a',
					rows: 1,
					columns: 2,
					parameters: Float32Array.of(0.1, 0.2),
					first: Float32Array.of(0, 0),
					second: Float32Array.of(0, 0),
				},
			],
		})
		const fromBlob = await readCheckpointStream(new Blob([bytes]), {
			base: 'a'.repeat(64),
			dataset: 'b'.repeat(64),
		})
		const fromStream = await readCheckpointStream(new Blob([bytes]).stream())
		expect(fromBlob.step).toBe(2)
		expect(fromStream.targets[0]?.name).toBe('blk.0.attn_q.lora_a')
		expect(
			extractCode(
				await captureProduction(() =>
					readCheckpointStream(new Blob([bytes]), { base: 'c'.repeat(64) }),
				),
			),
		).toBe('BINDING')
	})
})

describe('buildCheckpointFile', () => {
	it('names the file by an explicit identifier or its SHA-256 digest and refuses invalid identifiers', async () => {
		const bytes = Uint8Array.of(4, 5, 6, 7)
		const named = await buildCheckpointFile(bytes, 'step-10')
		expect(named.name).toBe('step-10.gguf')
		expect(named.type).toBe(CHECKPOINT_FILE_TYPE)
		expect(new Uint8Array(await named.arrayBuffer())).toStrictEqual(bytes)

		const hashed = await buildCheckpointFile(bytes)
		expect(hashed.name).toBe(`${await digestBytes(bytes)}.gguf`)
		expect(hashed.type).toBe(CHECKPOINT_FILE_TYPE)

		expect(
			extractCode(await captureProduction(() => buildCheckpointFile(bytes, '../escape'))),
		).toBe('ARGUMENT')
	})
})

describe('buildByteStream', () => {
	it('streams async chunks in order and cancels cleanly', async () => {
		const stream = buildByteStream(iterateChunks([Uint8Array.of(1, 2), Uint8Array.of(3, 4)]))
		expect(await readStreamBytes(stream)).toStrictEqual(Uint8Array.of(1, 2, 3, 4))

		const cancellable = buildByteStream(iterateChunks([Uint8Array.of(5), Uint8Array.of(6)]))
		const reader = cancellable.getReader()
		const first = await reader.read()
		await reader.cancel('stop')
		expect(first.value).toStrictEqual(Uint8Array.of(5))
	})
})

describe('streamMergedSafetensors', () => {
	it('streams merged safetensors bytes matching scale=0 identity and adapted delta', async () => {
		const baseBytes = buildSampleSafetensorsBase(TINY_ARCHITECTURE, 'F32')
		const adapter = buildSampleAdapter(TINY_ARCHITECTURE, { rank: 2, alpha: 4 })
		const unchanged = await readStreamBytes(
			streamMergedSafetensors({
				source: new MemorySource(baseBytes),
				adapter,
				architecture: TINY_ARCHITECTURE,
				scale: 0,
				chunk: 32,
			}),
		)
		const merged = await readStreamBytes(
			streamMergedSafetensors({
				source: new MemorySource(baseBytes),
				adapter,
				architecture: TINY_ARCHITECTURE,
				scale: 1,
				chunk: 32,
				strip: 2,
			}),
		)
		expect(unchanged).toStrictEqual(baseBytes)
		expect(merged).not.toStrictEqual(baseBytes)
		expect(readSafetensors(merged)[0].length).toBe(readSafetensors(baseBytes)[0].length)
	})
})

describe('streamMergedGGUF', () => {
	it('streams a merged GGUF file in Chromium whose Backbone matches dynamic Adapter logits', async () => {
		const baseBytes = buildTinyBase(TINY_ARCHITECTURE)
		const adapter = buildSampleAdapter(TINY_ARCHITECTURE, { rank: 2, alpha: 4 })
		const mergedBytes = await readStreamBytes(
			streamMergedGGUF({
				source: new MemorySource(baseBytes),
				adapter,
				format: 'F32',
				chunk: 64,
				strip: 2,
			}),
		)
		const dynamicBackbone = await createBackbone(new MemorySource(baseBytes), {
			executor: createSerialExecutor(),
			strict: true,
			adapter,
		})
		const mergedBackbone = await createBackbone(new MemorySource(mergedBytes), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const tokens = dynamicBackbone.tokenizer.encode('hi')
			const dynamicLogits = await dynamicBackbone.predict(tokens)
			const mergedLogits = await mergedBackbone.predict(tokens)
			const maxDiff = Math.max(
				...Array.from(dynamicLogits, (value, index) =>
					Math.abs(value - (mergedLogits[index] ?? 0)),
				),
			)
			expect(maxDiff).toBeLessThan(1e-4)
		} finally {
			await dynamicBackbone.destroy()
			await mergedBackbone.destroy()
		}
	})

	it('streams a Q8_0 merged GGUF in Chromium preserving compact size and cosine at least 0.999', async () => {
		const baseBytes = buildQ80TinyBase(TINY_Q80_ARCHITECTURE)
		const adapter = buildSampleAdapter(TINY_Q80_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q', 'ffn_down'],
		})
		const mergedBytes = await readStreamBytes(
			streamMergedGGUF({
				source: new MemorySource(baseBytes),
				adapter,
				format: 'Q8_0',
				chunk: 64,
				strip: 8,
			}),
		)
		expect(mergedBytes.byteLength).toBe(baseBytes.byteLength)
		const dynamicBackbone = await createBackbone(new MemorySource(baseBytes), {
			executor: createSerialExecutor(),
			strict: true,
			adapter,
		})
		const mergedBackbone = await createBackbone(new MemorySource(mergedBytes), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const tokens = dynamicBackbone.tokenizer.encode('hi')
			const dynamicLogits = await dynamicBackbone.predict(tokens)
			const mergedLogits = await mergedBackbone.predict(tokens)
			expect(computeCosine(dynamicLogits, mergedLogits)).toBeGreaterThanOrEqual(0.999)
		} finally {
			await dynamicBackbone.destroy()
			await mergedBackbone.destroy()
		}
	})
})

describe('buildMergedSafetensorsFile', () => {
	it('builds a browser File with default or custom name carrying merged safetensors bytes', async () => {
		const baseBytes = buildSampleSafetensorsBase(TINY_ARCHITECTURE, 'BF16')
		const adapter = buildSampleAdapter(TINY_ARCHITECTURE, { rank: 2, alpha: 4 })
		const defaultFile = await buildMergedSafetensorsFile({
			source: new MemorySource(baseBytes),
			adapter,
			architecture: TINY_ARCHITECTURE,
		})
		const namedFile = await buildMergedSafetensorsFile(
			{ source: new MemorySource(baseBytes), adapter, architecture: TINY_ARCHITECTURE, scale: 0 },
			'custom.safetensors',
		)
		expect(defaultFile.name).toBe(SAFETENSORS_FILE_NAME)
		expect(defaultFile.type).toBe(SAFETENSORS_FILE_TYPE)
		expect(namedFile.name).toBe('custom.safetensors')
		expect(new Uint8Array(await namedFile.arrayBuffer())).toStrictEqual(baseBytes)
		expect(new Uint8Array(await defaultFile.arrayBuffer())).not.toStrictEqual(baseBytes)
	})

	it('streams section-merged and adapter+section-merged GGUF and safetensors in Chromium matching Backbone.section', async () => {
		const baseBytes = buildTinyBase(TINY_Q80_ARCHITECTURE)
		const baseDigest = await digestBytes(baseBytes)
		const section = buildSampleSection(TINY_Q80_ARCHITECTURE, {
			base: baseDigest,
			includeOutput: true,
		})
		const adapter = buildSampleAdapter(TINY_Q80_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			base: baseDigest,
			targets: ['attn_v', 'ffn_down'],
		})
		const mergedGGUF = await readStreamBytes(
			streamMergedGGUF({
				source: new MemorySource(baseBytes),
				adapter,
				section,
				format: 'F32',
			}),
		)
		const dynBackbone = await createBackbone(new MemorySource(baseBytes), {
			executor: createSerialExecutor(),
			strict: true,
		})
		const mergedBackbone = await createBackbone(new MemorySource(mergedGGUF), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			await requireValue(dynBackbone.section).call(dynBackbone, section)
			await requireValue(dynBackbone.adapt).call(dynBackbone, adapter)
			const tokens = dynBackbone.tokenizer.encode('hi')
			const dynLogits = await dynBackbone.predict(tokens)
			const mergedLogits = await mergedBackbone.predict(tokens)
			const maxDiff = Math.max(
				...Array.from(dynLogits, (value, index) => Math.abs(value - (mergedLogits[index] ?? 0))),
			)
			expect(maxDiff).toBeLessThanOrEqual(1e-5)
		} finally {
			await dynBackbone.destroy()
			await mergedBackbone.destroy()
		}

		const sfBase = buildSampleSafetensorsBase(TINY_ARCHITECTURE, 'F32')
		const sfSection = buildSampleSection(TINY_ARCHITECTURE, { includeNorms: false })
		const sfBytes = await readStreamBytes(
			streamMergedSafetensors({
				source: new MemorySource(sfBase),
				section: sfSection,
				architecture: TINY_ARCHITECTURE,
			}),
		)
		expect(sfBytes.byteLength).toBe(sfBase.byteLength)
		expect(sfBytes).not.toStrictEqual(sfBase)
	})
})
