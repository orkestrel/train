import { digestBytes, isLearnError } from '@orkestrel/learn'
import { captureProduction } from '@orkestrel/test'
import {
	buildCheckpointFile,
	buildHeadFile,
	CHECKPOINT_FILE_TYPE,
	HEAD_FILE_TYPE,
	readCheckpointStream,
	readRowStream,
	readStreamBytes,
	readStreamText,
} from '@src/browser'
import { buildCheckpointGGUF } from '@src/core'
import { describe, expect, it } from 'vitest'
import { extractCode } from '../../setup.js'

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
		expect(isLearnError(error) && error.code).toBe('ABORT')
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
		expect(isLearnError(refused) && refused.code).toBe('FORMAT')
		const signal = AbortSignal.abort()
		const aborted: unknown = await readRowStream(new Blob([text]), signal).catch(
			(caught: unknown) => caught,
		)
		expect(isLearnError(aborted) && aborted.code).toBe('ABORT')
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
