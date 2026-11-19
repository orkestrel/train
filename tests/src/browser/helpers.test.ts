import { digestBytes, isLearnError } from '@orkestrel/learn'
import { buildHeadFile, HEAD_FILE_TYPE, readRowStream, readStreamText } from '@src/browser'
import { describe, expect, it } from 'vitest'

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
