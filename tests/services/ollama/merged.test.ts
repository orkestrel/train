import { createBackbone, createSerialExecutor } from '@orkestrel/learn'
import { createFileSource } from '@orkestrel/learn/server'
import { createScratch } from '@orkestrel/test/server'
import { writeMergedGGUFFile } from '@src/server'
import { rmSync } from 'node:fs'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	buildModelFileAdapter,
	OLLAMA_QWEN35_PATH,
	OLLAMA_SMOLLM2_PATH,
	startIsolatedOllama,
} from '../../setupOllama.js'

const RSS_CEILING_BYTES = 512 * 1024 * 1024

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

	it('serves merged Qwen3.5-0.8B (Q8_0 + F32 DeltaNet) under 512 MiB merge RSS matching learn dynamic Backbone + Adapter', async () => {
		const [daemon] = handles
		if (daemon === undefined) throw new Error('Isolated Ollama daemon was not started.')
		const scratch = createScratch()
		const adaptedPath = join(scratch.path, 'qwen35-adapted.gguf')
		const basePath = join(scratch.path, 'qwen35-zero.gguf')
		try {
			// Measure 0.8B streaming merge RSS BEFORE loading any Backbone into memory.
			const adapter = await buildModelFileAdapter(
				OLLAMA_QWEN35_PATH,
				['attn_qkv', 'ssm_out', 'ffn_down'],
				{ rank: 4, alpha: 16, amplitude: 0.45, seed: 9107 },
			)
			const rssSamples: number[] = [process.memoryUsage().rss]
			await writeMergedGGUFFile(adaptedPath, {
				source: await createFileSource(OLLAMA_QWEN35_PATH),
				adapter,
				format: 'F32',
			})
			rssSamples.push(process.memoryUsage().rss)
			const peakMergeRss = Math.max(...rssSamples)
			expect(peakMergeRss).toBeLessThan(RSS_CEILING_BYTES)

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
