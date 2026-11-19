import { digestBytes, isLearnError } from '@orkestrel/learn'
import { createScratch } from '@orkestrel/test/server'
import { readRowFile, writeHeadFile } from '@src/server'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { describe, expect, it } from 'vitest'

const text = '{"state":"user: hi","label":"chatter"}\n{"state":"user: no","label":"correction"}\n'
const expected = [
	{ state: 'user: hi', label: 'chatter' },
	{ state: 'user: no', label: 'correction' },
]

describe('readRowFile', () => {
	it('reads the rows of an NDJSON file by path and by file URL', async () => {
		const scratch = createScratch()
		try {
			const path = scratch.write('rows.ndjson', text)
			expect(await readRowFile(path)).toStrictEqual(expected)
			expect(await readRowFile(pathToFileURL(path))).toStrictEqual(expected)
		} finally {
			scratch.destroy()
		}
	})

	it('reassembles rows split across the stream chunks of a large file', async () => {
		const scratch = createScratch()
		try {
			const lines = Array.from({ length: 3000 }, (_, index) =>
				JSON.stringify({ state: `user: row ${index}`, label: index % 7 === 0 ? 'rare' : 'common' }),
			)
			const path = scratch.write('large.ndjson', `${lines.join('\n')}\n`)
			const rows = await readRowFile(path)
			expect(rows.length).toBe(3000)
			expect(rows.at(-1)).toStrictEqual({ state: 'user: row 2999', label: 'common' })
			expect(rows.filter((row) => row.label === 'rare').length).toBe(429)
		} finally {
			scratch.destroy()
		}
	})

	it('refuses a record that is not a row, a missing file, and an aborted read', async () => {
		const scratch = createScratch()
		try {
			const path = scratch.write('wrong.ndjson', '{"state":"s","label":"l","id":1}\n')
			const wrong: unknown = await readRowFile(path).catch((caught: unknown) => caught)
			expect(isLearnError(wrong) && wrong.code).toBe('FORMAT')
			const absent = join(scratch.path, 'absent.ndjson')
			const missing: unknown = await readRowFile(absent).catch((caught: unknown) => caught)
			expect(missing).toMatchObject({ code: 'ENOENT' })
			const signal = AbortSignal.abort()
			const aborted: unknown = await readRowFile(path, signal).catch((caught: unknown) => caught)
			expect(isLearnError(aborted) && aborted.code).toBe('ABORT')
		} finally {
			scratch.destroy()
		}
	})
})

describe('writeHeadFile', () => {
	it('writes the bytes under their digest name once, leaving no temporary file', async () => {
		const scratch = createScratch()
		try {
			const bytes = Uint8Array.of(1, 2, 3, 4)
			const name = `${await digestBytes(bytes)}.gguf`
			const path = await writeHeadFile(scratch.path, bytes)
			expect(path).toBe(join(scratch.path, name))
			expect(new Uint8Array(await readFile(path))).toStrictEqual(bytes)
			expect(await writeHeadFile(scratch.path, bytes)).toBe(path)
			expect(scratch.names()).toStrictEqual([name])
		} finally {
			scratch.destroy()
		}
	})

	it('rejects a directory that cannot hold the file and leaves nothing behind', async () => {
		const scratch = createScratch()
		try {
			const plain = scratch.write('plain', 'x')
			const error: unknown = await writeHeadFile(plain, Uint8Array.of(1)).catch(
				(caught: unknown) => caught,
			)
			expect(error).toBeInstanceOf(Error)
			expect(scratch.names()).toStrictEqual(['plain'])
		} finally {
			scratch.destroy()
		}
	})
})
