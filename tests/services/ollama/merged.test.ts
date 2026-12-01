import { createBackbone, createSerialExecutor } from '@orkestrel/learn'
import { createFileSource } from '@orkestrel/learn/server'
import { createScratch } from '@orkestrel/test/server'
import { mergeGGUF, writeByteSink } from '@src/core'
import { buildFileByteSink, writeMergedGGUFFile } from '@src/server'
import { rmSync } from 'node:fs'
import { open } from 'node:fs/promises'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	buildModelFileAdapter,
	OLLAMA_QWEN35_PATH,
	OLLAMA_SMOLLM2_PATH,
	startIsolatedOllama,
} from '../../setupOllama.js'

const RSS_CEILING_BYTES = 512 * 1024 * 1024
const GGUF_RSS_DELTA_CEILING_BYTES = 150 * 1024 * 1024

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

	it('serves merged Qwen3.5-0.8B (Q8_0 + F32 DeltaNet) under 150 MiB peak RSS delta and 512 MiB total RSS matching learn dynamic Backbone + Adapter', async () => {
		const [daemon] = handles
		if (daemon === undefined) throw new Error('Isolated Ollama daemon was not started.')
		const scratch = createScratch()
		const adaptedPath = join(scratch.path, 'qwen35-adapted.gguf')
		const basePath = join(scratch.path, 'qwen35-zero.gguf')
		try {
			// Measure 0.8B streaming merge peak RSS across every chunk write BEFORE loading any Backbone.
			const adapter = await buildModelFileAdapter(
				OLLAMA_QWEN35_PATH,
				['attn_qkv', 'ssm_out', 'ffn_down'],
				{ rank: 4, alpha: 16, amplitude: 0.45, seed: 9107 },
			)
			const startRss = process.memoryUsage().rss
			const metrics = { peakRss: startRss, writes: 0 }
			const handle = await open(adaptedPath, 'wx')
			const fileSink = buildFileByteSink(handle)
			await writeByteSink(
				mergeGGUF({
					source: await createFileSource(OLLAMA_QWEN35_PATH),
					adapter,
					format: 'F32',
				}),
				{
					async write(chunk) {
						await fileSink.write(chunk)
						metrics.writes += 1
						metrics.peakRss = Math.max(metrics.peakRss, process.memoryUsage().rss)
					},
					close: () => fileSink.close(),
					abort: (reason) => fileSink.abort?.(reason),
				},
			)
			const peakDelta = metrics.peakRss - startRss
			expect(metrics.writes).toBeGreaterThan(100)
			expect(peakDelta).toBeLessThan(GGUF_RSS_DELTA_CEILING_BYTES)
			expect(metrics.peakRss).toBeLessThan(RSS_CEILING_BYTES)

			// Write scale=0 control (dropped-delta negative control) and upload both to isolated Ollama.
			await writeMergedGGUFFile(basePath, {
				source: await createFileSource(OLLAMA_QWEN35_PATH),
				adapter,
				scale: 0,
			})
			const adaptedDigest = await daemon.uploadBlob(adaptedPath)
			await daemon.createModel('c8-qwen35-adapted:latest', adaptedDigest)
			rmSync(adaptedPath, { force: true })

			const baseDigest = await daemon.uploadBlob(basePath)
			await daemon.createModel('c8-qwen35-zero:latest', baseDigest)
			rmSync(basePath, { force: true })

			const prompt = 'The capital of France is'
			const ollamaAdapted = await daemon.generate('c8-qwen35-adapted:latest', prompt, 1)
			const ollamaZero = await daemon.generate('c8-qwen35-zero:latest', prompt, 1)

			// Compare against learn's dynamic Backbone + Adapter on the same base file.
			const backbone = await createBackbone(await createFileSource(OLLAMA_QWEN35_PATH), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const tokens = backbone.tokenizer.encode(prompt)
				const baseLogits = await backbone.predict(tokens)
				const baseTop = baseLogits.reduce(
					(best, value, index) =>
						value > (baseLogits[best] ?? Number.NEGATIVE_INFINITY) ? index : best,
					0,
				)
				const learnBaseText = backbone.tokenizer.decode([baseTop])

				if (backbone.adapt === undefined) throw new Error('Backbone lacks adapt().')
				await backbone.adapt(adapter)
				const adaptedLogits = await backbone.predict(tokens)
				const adaptedTop = adaptedLogits.reduce(
					(best, value, index) =>
						value > (adaptedLogits[best] ?? Number.NEGATIVE_INFINITY) ? index : best,
					0,
				)
				const learnAdaptedText = backbone.tokenizer.decode([adaptedTop])

				expect(learnAdaptedText).not.toBe(learnBaseText)
				expect(ollamaZero).toBe(learnBaseText)
				expect(ollamaAdapted).toBe(learnAdaptedText)
				// Planted dropped-delta negative control: scale=0 fails to match the adapted output.
				expect(ollamaZero).not.toBe(learnAdaptedText)
			} finally {
				await backbone.destroy()
			}
		} finally {
			scratch.destroy()
		}
	}, 120_000)

	it('serves merged SmolLM2-135M-Instruct (Q8_0 + F32) matching learn dynamic Backbone + Adapter and failing dropped-delta control', async () => {
		const [daemon] = handles
		if (daemon === undefined) throw new Error('Isolated Ollama daemon was not started.')
		const scratch = createScratch()
		const adaptedPath = join(scratch.path, 'smollm2-adapted.gguf')
		const basePath = join(scratch.path, 'smollm2-zero.gguf')
		try {
			const adapter = await buildModelFileAdapter(
				OLLAMA_SMOLLM2_PATH,
				['attn_q', 'attn_output', 'ffn_down'],
				{ rank: 4, alpha: 32, amplitude: 0.8, seed: 9109 },
			)
			await writeMergedGGUFFile(adaptedPath, {
				source: await createFileSource(OLLAMA_SMOLLM2_PATH),
				adapter,
				format: 'F32',
			})
			await writeMergedGGUFFile(basePath, {
				source: await createFileSource(OLLAMA_SMOLLM2_PATH),
				adapter,
				scale: 0,
			})

			const adaptedDigest = await daemon.uploadBlob(adaptedPath)
			await daemon.createModel('c8-smollm2-adapted:latest', adaptedDigest)
			rmSync(adaptedPath, { force: true })

			const baseDigest = await daemon.uploadBlob(basePath)
			await daemon.createModel('c8-smollm2-zero:latest', baseDigest)
			rmSync(basePath, { force: true })

			const prompt = 'The capital of France is'
			const ollamaAdapted = await daemon.generate('c8-smollm2-adapted:latest', prompt, 1)
			const ollamaZero = await daemon.generate('c8-smollm2-zero:latest', prompt, 1)

			const backbone = await createBackbone(await createFileSource(OLLAMA_SMOLLM2_PATH), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const tokens = backbone.tokenizer.encode(prompt)
				const baseLogits = await backbone.predict(tokens)
				const baseTop = baseLogits.reduce(
					(best, value, index) =>
						value > (baseLogits[best] ?? Number.NEGATIVE_INFINITY) ? index : best,
					0,
				)
				const learnBaseText = backbone.tokenizer.decode([baseTop])

				if (backbone.adapt === undefined) throw new Error('Backbone lacks adapt().')
				await backbone.adapt(adapter)
				const adaptedLogits = await backbone.predict(tokens)
				const adaptedTop = adaptedLogits.reduce(
					(best, value, index) =>
						value > (adaptedLogits[best] ?? Number.NEGATIVE_INFINITY) ? index : best,
					0,
				)
				const learnAdaptedText = backbone.tokenizer.decode([adaptedTop])

				expect(learnAdaptedText).not.toBe(learnBaseText)
				expect(ollamaZero).toBe(learnBaseText)
				expect(ollamaAdapted).toBe(learnAdaptedText)
				// Planted dropped-delta negative control: scale=0 fails to match the adapted output.
				expect(ollamaZero).not.toBe(learnAdaptedText)
			} finally {
				await backbone.destroy()
			}
		} finally {
			scratch.destroy()
		}
	}, 120_000)
})
