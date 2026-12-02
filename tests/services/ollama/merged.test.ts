import { createBackbone, createSerialExecutor } from '@orkestrel/infer'
import { createFileSource } from '@orkestrel/infer/server'
import { createScratch } from '@orkestrel/test/server'
import { mergeGGUF, writeByteSink } from '@src/core'
import { buildFileByteSink, writeMergedGGUFFile } from '@src/server'
import { rmSync, statSync } from 'node:fs'
import { open } from 'node:fs/promises'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { computeCosine } from '../../setup.js'
import {
	buildModelFileAdapter,
	OLLAMA_QWEN35_PATH,
	OLLAMA_SMOLLM2_PATH,
	startIsolatedOllama,
} from '../../setupOllama.js'

const RSS_CEILING_BYTES = 512 * 1024 * 1024
const GGUF_RSS_DELTA_CEILING_BYTES = 150 * 1024 * 1024
const QWEN35_Q80_SIZE_CEILING_BYTES = 825 * 1024 * 1024

describe('Claim C8 live Ollama 0.40.19 merged GGUF serving', () => {
	const handles: Array<Awaited<ReturnType<typeof startIsolatedOllama>>> = []

	beforeAll(async () => {
		handles.push(await startIsolatedOllama())
	}, 60_000)

	afterAll(async () => {
		for (const handle of handles) {
			await handle.destroy()
		}
	}, 30_000)

	it('serves F32, Q8_0, and Q4_K merged Qwen3.5-0.8B within 1.02x Q8_0 size, under 150 MiB RSS delta and 512 MiB total RSS, matching learn dynamic Backbone + Adapter', async () => {
		const [daemon] = handles
		if (daemon === undefined) throw new Error('Isolated Ollama daemon was not started.')
		const scratch = createScratch()
		const f32Path = join(scratch.path, 'qwen35-f32.gguf')
		const q80Path = join(scratch.path, 'qwen35-q80.gguf')
		const q4kPath = join(scratch.path, 'qwen35-q4k.gguf')
		const basePath = join(scratch.path, 'qwen35-zero.gguf')
		try {
			const baseSize = statSync(OLLAMA_QWEN35_PATH).size
			const adapter = await buildModelFileAdapter(
				OLLAMA_QWEN35_PATH,
				['attn_qkv', 'ssm_out', 'ffn_down'],
				{ rank: 4, alpha: 16, amplitude: 0.25, seed: 9107 },
			)
			// Measure Q8_0 and F32 streaming merge peak RSS BEFORE loading any Backbone.
			const q80StartRss = process.memoryUsage().rss
			const q80Metrics = { peakRss: q80StartRss, writes: 0 }
			const q80Handle = await open(q80Path, 'wx')
			const q80FileSink = buildFileByteSink(q80Handle)
			await writeByteSink(
				mergeGGUF({
					source: await createFileSource(OLLAMA_QWEN35_PATH),
					adapter,
					format: 'Q8_0',
				}),
				{
					async write(chunk) {
						await q80FileSink.write(chunk)
						q80Metrics.writes += 1
						q80Metrics.peakRss = Math.max(q80Metrics.peakRss, process.memoryUsage().rss)
					},
					close: () => q80FileSink.close(),
					abort: (reason) => q80FileSink.abort?.(reason),
				},
			)
			const q80Size = statSync(q80Path).size
			expect(q80Metrics.writes).toBeGreaterThan(100)
			expect(q80Metrics.peakRss - q80StartRss).toBeLessThan(GGUF_RSS_DELTA_CEILING_BYTES)
			expect(q80Metrics.peakRss).toBeLessThan(RSS_CEILING_BYTES)
			expect(q80Size).toBeLessThanOrEqual(Math.ceil(baseSize * 1.02))
			expect(q80Size).toBeLessThanOrEqual(QWEN35_Q80_SIZE_CEILING_BYTES)

			const f32StartRss = process.memoryUsage().rss
			const f32Metrics = { peakRss: f32StartRss, writes: 0 }
			const f32Handle = await open(f32Path, 'wx')
			const f32FileSink = buildFileByteSink(f32Handle)
			await writeByteSink(
				mergeGGUF({
					source: await createFileSource(OLLAMA_QWEN35_PATH),
					adapter,
					format: 'F32',
				}),
				{
					async write(chunk) {
						await f32FileSink.write(chunk)
						f32Metrics.writes += 1
						f32Metrics.peakRss = Math.max(f32Metrics.peakRss, process.memoryUsage().rss)
					},
					close: () => f32FileSink.close(),
					abort: (reason) => f32FileSink.abort?.(reason),
				},
			)
			expect(f32Metrics.writes).toBeGreaterThan(100)
			expect(f32Metrics.peakRss - f32StartRss).toBeLessThan(GGUF_RSS_DELTA_CEILING_BYTES)
			expect(f32Metrics.peakRss).toBeLessThan(RSS_CEILING_BYTES)

			await writeMergedGGUFFile(q4kPath, {
				source: await createFileSource(OLLAMA_QWEN35_PATH),
				adapter,
				format: 'Q4_K',
			})
			const q4kSize = statSync(q4kPath).size
			expect(q4kSize).toBeLessThan(baseSize)

			// Write scale=0 control (dropped-delta negative control) and upload all to isolated Ollama.
			await writeMergedGGUFFile(basePath, {
				source: await createFileSource(OLLAMA_QWEN35_PATH),
				adapter,
				scale: 0,
			})
			const f32Digest = await daemon.uploadBlob(f32Path)
			await daemon.createModel('c8-qwen35-adapted:latest', f32Digest)
			rmSync(f32Path, { force: true })

			const baseDigest = await daemon.uploadBlob(basePath)
			await daemon.createModel('c8-qwen35-zero:latest', baseDigest)
			rmSync(basePath, { force: true })

			const q80Digest = await daemon.uploadBlob(q80Path)
			await daemon.createModel('s4c16-qwen35-q80:latest', q80Digest)

			const q4kDigest = await daemon.uploadBlob(q4kPath)
			await daemon.createModel('s4c16-qwen35-q4k:latest', q4kDigest)

			const prompt = 'The customer asked about'
			const ollamaF32 = await daemon.generate('c8-qwen35-adapted:latest', prompt, 1)
			const ollamaZero = await daemon.generate('c8-qwen35-zero:latest', prompt, 1)
			const ollamaQ80 = await daemon.generate('s4c16-qwen35-q80:latest', prompt, 1)
			const ollamaQ4K = await daemon.generate('s4c16-qwen35-q4k:latest', prompt, 1)
			expect(ollamaQ4K.length).toBeGreaterThan(0)

			// Compare against learn's dynamic Backbone + Adapter on the same base file.
			const dynamicBackbone = await createBackbone(await createFileSource(OLLAMA_QWEN35_PATH), {
				executor: createSerialExecutor(),
				strict: true,
			})
			const q80Backbone = await createBackbone(await createFileSource(q80Path), {
				executor: createSerialExecutor(),
				strict: true,
			})
			const q4kBackbone = await createBackbone(await createFileSource(q4kPath), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const tokens = dynamicBackbone.tokenizer.encode(prompt)
				const baseLogits = await dynamicBackbone.predict(tokens)
				const baseTop = baseLogits.reduce(
					(best, value, index) =>
						value > (baseLogits[best] ?? Number.NEGATIVE_INFINITY) ? index : best,
					0,
				)
				const learnBaseText = dynamicBackbone.tokenizer.decode([baseTop])

				if (dynamicBackbone.adapt === undefined) throw new Error('Backbone lacks adapt().')
				await dynamicBackbone.adapt(adapter)
				const adaptedLogits = await dynamicBackbone.predict(tokens)
				const adaptedTop = adaptedLogits.reduce(
					(best, value, index) =>
						value > (adaptedLogits[best] ?? Number.NEGATIVE_INFINITY) ? index : best,
					0,
				)
				const learnAdaptedText = dynamicBackbone.tokenizer.decode([adaptedTop])

				const q80Logits = await q80Backbone.predict(tokens)
				const q4kLogits = await q4kBackbone.predict(tokens)
				expect(computeCosine(adaptedLogits, q80Logits)).toBeGreaterThanOrEqual(0.999)
				expect(computeCosine(adaptedLogits, q4kLogits)).toBeGreaterThanOrEqual(0.98)
				expect(learnAdaptedText).not.toBe(learnBaseText)
				expect(ollamaZero).toBe(learnBaseText)
				expect(ollamaF32).toBe(learnAdaptedText)
				expect(ollamaQ80).toBe(learnAdaptedText)
				// Planted dropped-delta negative control: scale=0 fails to match the adapted output.
				expect(ollamaZero).not.toBe(learnAdaptedText)
			} finally {
				await dynamicBackbone.destroy()
				await q80Backbone.destroy()
				await q4kBackbone.destroy()
			}
			rmSync(q80Path, { force: true })
			rmSync(q4kPath, { force: true })
		} finally {
			scratch.destroy()
		}
	}, 240_000)

	it('serves F32 and Q8_0 merged SmolLM2-135M-Instruct within 1.02x Q8_0 size and cosine at least 0.999 matching learn dynamic Backbone + Adapter', async () => {
		const [daemon] = handles
		if (daemon === undefined) throw new Error('Isolated Ollama daemon was not started.')
		const scratch = createScratch()
		const f32Path = join(scratch.path, 'smollm2-adapted.gguf')
		const q80Path = join(scratch.path, 'smollm2-q80.gguf')
		const basePath = join(scratch.path, 'smollm2-zero.gguf')
		try {
			const baseSize = statSync(OLLAMA_SMOLLM2_PATH).size
			const adapter = await buildModelFileAdapter(
				OLLAMA_SMOLLM2_PATH,
				['attn_q', 'attn_output', 'ffn_down'],
				{ rank: 4, alpha: 16, amplitude: 0.35, seed: 9109 },
			)
			await writeMergedGGUFFile(f32Path, {
				source: await createFileSource(OLLAMA_SMOLLM2_PATH),
				adapter,
				format: 'F32',
			})
			await writeMergedGGUFFile(q80Path, {
				source: await createFileSource(OLLAMA_SMOLLM2_PATH),
				adapter,
				format: 'Q8_0',
			})
			await writeMergedGGUFFile(basePath, {
				source: await createFileSource(OLLAMA_SMOLLM2_PATH),
				adapter,
				scale: 0,
			})
			const q80Size = statSync(q80Path).size
			expect(q80Size).toBeLessThanOrEqual(Math.ceil(baseSize * 1.02))

			const f32Digest = await daemon.uploadBlob(f32Path)
			await daemon.createModel('c8-smollm2-adapted:latest', f32Digest)
			rmSync(f32Path, { force: true })

			const q80Digest = await daemon.uploadBlob(q80Path)
			await daemon.createModel('s4c16-smollm2-q80:latest', q80Digest)

			const baseDigest = await daemon.uploadBlob(basePath)
			await daemon.createModel('c8-smollm2-zero:latest', baseDigest)
			rmSync(basePath, { force: true })

			const prompt = 'The capital of France is'
			const ollamaF32 = await daemon.generate('c8-smollm2-adapted:latest', prompt, 1)
			const ollamaQ80 = await daemon.generate('s4c16-smollm2-q80:latest', prompt, 1)
			const ollamaZero = await daemon.generate('c8-smollm2-zero:latest', prompt, 1)

			const dynamicBackbone = await createBackbone(await createFileSource(OLLAMA_SMOLLM2_PATH), {
				executor: createSerialExecutor(),
				strict: true,
			})
			const q80Backbone = await createBackbone(await createFileSource(q80Path), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const tokens = dynamicBackbone.tokenizer.encode(prompt)
				const baseLogits = await dynamicBackbone.predict(tokens)
				const baseTop = baseLogits.reduce(
					(best, value, index) =>
						value > (baseLogits[best] ?? Number.NEGATIVE_INFINITY) ? index : best,
					0,
				)
				const learnBaseText = dynamicBackbone.tokenizer.decode([baseTop])

				if (dynamicBackbone.adapt === undefined) throw new Error('Backbone lacks adapt().')
				await dynamicBackbone.adapt(adapter)
				const adaptedLogits = await dynamicBackbone.predict(tokens)
				const adaptedTop = adaptedLogits.reduce(
					(best, value, index) =>
						value > (adaptedLogits[best] ?? Number.NEGATIVE_INFINITY) ? index : best,
					0,
				)
				const learnAdaptedText = dynamicBackbone.tokenizer.decode([adaptedTop])

				const q80Logits = await q80Backbone.predict(tokens)
				expect(computeCosine(adaptedLogits, q80Logits)).toBeGreaterThanOrEqual(0.999)
				expect(learnAdaptedText).not.toBe(learnBaseText)
				expect(ollamaZero).toBe(learnBaseText)
				expect(ollamaF32).toBe(learnAdaptedText)
				expect(ollamaQ80).toBe(learnAdaptedText)
				// Planted dropped-delta negative control: scale=0 fails to match the adapted output.
				expect(ollamaZero).not.toBe(learnAdaptedText)
			} finally {
				await dynamicBackbone.destroy()
				await q80Backbone.destroy()
			}
			rmSync(q80Path, { force: true })
		} finally {
			scratch.destroy()
		}
	}, 180_000)
})
