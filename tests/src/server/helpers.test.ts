import {
	createBackbone,
	createSerialExecutor,
	digestBytes,
	isInferError,
	MemorySource,
	readSafetensors,
} from '@orkestrel/infer'
import { createFileSource } from '@orkestrel/infer/server'
import { captureProduction, requireValue } from '@orkestrel/test'
import { createScratch } from '@orkestrel/test/server'
import {
	buildFileByteSink,
	readRowFile,
	writeHeadFile,
	writeMergedFile,
	writeMergedGGUFFile,
	writeMergedSafetensorsFile,
} from '@src/server'
import { open, readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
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
			expect(isInferError(wrong) && wrong.code).toBe('FORMAT')
			const absent = join(scratch.path, 'absent.ndjson')
			const missing: unknown = await readRowFile(absent).catch((caught: unknown) => caught)
			expect(missing).toMatchObject({ code: 'ENOENT' })
			const signal = AbortSignal.abort()
			const aborted: unknown = await readRowFile(path, signal).catch((caught: unknown) => caught)
			expect(isInferError(aborted) && aborted.code).toBe('ABORT')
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

describe('buildFileByteSink', () => {
	it('writes sequential chunks to an open file handle and closes idempotently', async () => {
		const scratch = createScratch()
		try {
			const filePath = join(scratch.path, 'sink.bin')
			const handle = await open(filePath, 'wx')
			const sink = buildFileByteSink(handle)
			await sink.write(Uint8Array.of(1, 2))
			await sink.write(Uint8Array.of(3, 4))
			await sink.close()
			await sink.close()
			await sink.abort?.()
			expect(new Uint8Array(await readFile(filePath))).toStrictEqual(Uint8Array.of(1, 2, 3, 4))
		} finally {
			scratch.destroy()
		}
	})
})

describe('writeMergedFile', () => {
	it('writes chunks atomically through a part file and removes part files on error or abort', async () => {
		const scratch = createScratch()
		try {
			const destination = join(scratch.path, 'out.bin')
			const written = await writeMergedFile(
				destination,
				iterateChunks([Uint8Array.of(9, 8), Uint8Array.of(7)]),
			)
			expect(written).toBe(destination)
			expect(new Uint8Array(await readFile(destination))).toStrictEqual(Uint8Array.of(9, 8, 7))
			expect(scratch.names()).toStrictEqual(['out.bin'])

			const controller = new AbortController()
			const abortedDest = join(scratch.path, 'aborted.bin')
			const aborted = await captureProduction(() =>
				writeMergedFile(
					abortedDest,
					iterateChunks([Uint8Array.of(1), Uint8Array.of(2)], () => controller.abort()),
					controller.signal,
				),
			)
			expect(extractCode(aborted)).toBe('ABORT')
			expect(scratch.names()).toStrictEqual(['out.bin'])
		} finally {
			scratch.destroy()
		}
	})
})

describe('writeMergedSafetensorsFile', () => {
	it('streams merged safetensors atomically and removes part files on binding refusal', async () => {
		const scratch = createScratch()
		try {
			const baseBytes = buildSampleSafetensorsBase(TINY_ARCHITECTURE, 'F32')
			const adapter = buildSampleAdapter(TINY_ARCHITECTURE, {
				rank: 2,
				alpha: 4,
				base: 'a'.repeat(64),
			})
			const outPath = join(scratch.path, 'merged.safetensors')
			const result = await writeMergedSafetensorsFile(outPath, {
				source: new MemorySource(baseBytes),
				adapter,
				architecture: TINY_ARCHITECTURE,
				chunk: 32,
				strip: 2,
			})
			expect(result).toBe(outPath)
			expect(scratch.names()).toStrictEqual(['merged.safetensors'])
			const mergedBytes = new Uint8Array(await readFile(outPath))
			const [tensors] = readSafetensors(mergedBytes)
			expect(tensors.length).toBeGreaterThan(0)
			expect(mergedBytes).not.toStrictEqual(baseBytes)

			const badPath = join(scratch.path, 'bad.safetensors')
			const refused = await captureProduction(() =>
				writeMergedSafetensorsFile(badPath, {
					source: new MemorySource(baseBytes),
					adapter,
					architecture: TINY_ARCHITECTURE,
					base: 'f'.repeat(64),
				}),
			)
			expect(extractCode(refused)).toBe('BINDING')
			expect(scratch.names()).toStrictEqual(['merged.safetensors'])
		} finally {
			scratch.destroy()
		}
	})
})

describe('writeMergedGGUFFile', () => {
	it('writes a merged GGUF file whose loaded backbone matches dynamic Backbone + Adapter logits', async () => {
		const scratch = createScratch()
		try {
			const baseBytes = buildTinyBase(TINY_ARCHITECTURE)
			const adapter = buildSampleAdapter(TINY_ARCHITECTURE, { rank: 2, alpha: 4 })
			const outPath = join(scratch.path, 'merged.gguf')
			await writeMergedGGUFFile(outPath, {
				source: new MemorySource(baseBytes),
				adapter,
				format: 'F32',
				chunk: 64,
				strip: 2,
			})
			expect(scratch.names()).toStrictEqual(['merged.gguf'])

			const dynamicBackbone = await createBackbone(new MemorySource(baseBytes), {
				executor: createSerialExecutor(),
				strict: true,
				adapter,
			})
			const mergedBackbone = await createBackbone(await createFileSource(outPath), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const tokens = dynamicBackbone.tokenizer.encode('hello')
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
		} finally {
			scratch.destroy()
		}
	})

	it('propagates Q8_0 format through writeMergedGGUFFile with compact size and cosine at least 0.999', async () => {
		const scratch = createScratch()
		try {
			const baseBytes = buildQ80TinyBase(TINY_Q80_ARCHITECTURE)
			const adapter = buildSampleAdapter(TINY_Q80_ARCHITECTURE, {
				rank: 2,
				alpha: 4,
				targets: ['attn_q', 'ffn_down'],
			})
			const outPath = join(scratch.path, 'merged-q80.gguf')
			await writeMergedGGUFFile(outPath, {
				source: new MemorySource(baseBytes),
				adapter,
				format: 'Q8_0',
				chunk: 64,
				strip: 8,
			})
			const written = new Uint8Array(await readFile(outPath))
			expect(written.byteLength).toBe(baseBytes.byteLength)

			const dynamicBackbone = await createBackbone(new MemorySource(baseBytes), {
				executor: createSerialExecutor(),
				strict: true,
				adapter,
			})
			const mergedBackbone = await createBackbone(await createFileSource(outPath), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const tokens = dynamicBackbone.tokenizer.encode('hello')
				const dynamicLogits = await dynamicBackbone.predict(tokens)
				const mergedLogits = await mergedBackbone.predict(tokens)
				expect(computeCosine(dynamicLogits, mergedLogits)).toBeGreaterThanOrEqual(0.999)
			} finally {
				await dynamicBackbone.destroy()
				await mergedBackbone.destroy()
			}
		} finally {
			scratch.destroy()
		}
	})

	it('writes section-merged and adapter+section-merged GGUF and safetensors files matching Backbone.section and leaves zero .part files on abort', async () => {
		const scratch = createScratch()
		try {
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
			const ggufPath = join(scratch.path, 'section-merged.gguf')
			await writeMergedGGUFFile(ggufPath, {
				source: new MemorySource(baseBytes),
				adapter,
				section,
				format: 'F32',
			})

			const dynBackbone = await createBackbone(new MemorySource(baseBytes), {
				executor: createSerialExecutor(),
				strict: true,
			})
			const mergedBackbone = await createBackbone(await createFileSource(ggufPath), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				await requireValue(dynBackbone.section).call(dynBackbone, section)
				await requireValue(dynBackbone.adapt).call(dynBackbone, adapter)
				const tokens = dynBackbone.tokenizer.encode('hello')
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
			const sfPath = join(scratch.path, 'section-merged.safetensors')
			await writeMergedSafetensorsFile(sfPath, {
				source: new MemorySource(sfBase),
				section: sfSection,
				architecture: TINY_ARCHITECTURE,
			})
			const sfWritten = new Uint8Array(await readFile(sfPath))
			expect(sfWritten.byteLength).toBe(sfBase.byteLength)
			expect(sfWritten).not.toStrictEqual(sfBase)

			const abortedPath = join(scratch.path, 'aborted-section.gguf')
			const abortedOutcome = await captureProduction(() =>
				writeMergedGGUFFile(abortedPath, {
					source: new MemorySource(baseBytes),
					section,
					signal: AbortSignal.abort(),
				}),
			)
			expect(extractCode(abortedOutcome)).toBe('ABORT')
			expect(scratch.names().filter((name) => name.endsWith('.part'))).toStrictEqual([])
		} finally {
			scratch.destroy()
		}
	})
})
