import { createBackbone, createSerialExecutor } from '@orkestrel/infer'
import { createFileSource } from '@orkestrel/infer/server'
import { createScratch } from '@orkestrel/test/server'
import { writeMergedGGUFFile } from '@src/server'
import { rmSync } from 'node:fs'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { buildModelFileAdapter, OLLAMA_QWEN35_PATH } from '../setupModels.js'
import { startIsolatedOllama } from '../setupStudy.js'

describe('live Ollama Qwen3.5 merged GGUF serving (opt-in study)', () => {
	const handles: Array<Awaited<ReturnType<typeof startIsolatedOllama>>> = []

	beforeAll(async () => {
		handles.push(await startIsolatedOllama())
	}, 60_000)

	afterAll(async () => {
		for (const handle of handles) {
			await handle.destroy()
		}
	}, 30_000)

	it('serves F32, Q8_0, Q4_K, and scale=0 control for Qwen3.5-0.8B matching dynamic Backbone + Adapter', async () => {
		const [daemon] = handles
		if (daemon === undefined) throw new Error('Isolated Ollama daemon was not started.')
		const scratch = createScratch()
		const f32Path = join(scratch.path, 'qwen35-f32.gguf')
		const q80Path = join(scratch.path, 'qwen35-q80.gguf')
		const q4kPath = join(scratch.path, 'qwen35-q4k.gguf')
		const basePath = join(scratch.path, 'qwen35-zero.gguf')
		try {
			const adapter = await buildModelFileAdapter(
				OLLAMA_QWEN35_PATH,
				['attn_qkv', 'ssm_out', 'ffn_down'],
				{ rank: 4, alpha: 16, amplitude: 0.25, seed: 9107 },
			)
			await writeMergedGGUFFile(f32Path, {
				source: await createFileSource(OLLAMA_QWEN35_PATH),
				adapter,
				format: 'F32',
			})
			await writeMergedGGUFFile(q80Path, {
				source: await createFileSource(OLLAMA_QWEN35_PATH),
				adapter,
				format: 'Q8_0',
			})
			await writeMergedGGUFFile(q4kPath, {
				source: await createFileSource(OLLAMA_QWEN35_PATH),
				adapter,
				format: 'Q4_K',
			})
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
			rmSync(q80Path, { force: true })

			const q4kDigest = await daemon.uploadBlob(q4kPath)
			await daemon.createModel('s4c16-qwen35-q4k:latest', q4kDigest)
			rmSync(q4kPath, { force: true })

			const prompt = 'The customer asked about'
			const ollamaF32 = await daemon.generate('c8-qwen35-adapted:latest', prompt, 1)
			const ollamaZero = await daemon.generate('c8-qwen35-zero:latest', prompt, 1)
			const ollamaQ80 = await daemon.generate('s4c16-qwen35-q80:latest', prompt, 1)
			const ollamaQ4K = await daemon.generate('s4c16-qwen35-q4k:latest', prompt, 1)
			expect(ollamaQ4K.length).toBeGreaterThan(0)

			const dynamicBackbone = await createBackbone(await createFileSource(OLLAMA_QWEN35_PATH), {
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

				expect(learnAdaptedText).not.toBe(learnBaseText)
				expect(ollamaZero).toBe(learnBaseText)
				expect(ollamaF32).toBe(learnAdaptedText)
				expect(ollamaQ80).toBe(learnAdaptedText)
				expect(ollamaZero).not.toBe(learnAdaptedText)
			} finally {
				await dynamicBackbone.destroy()
			}
		} finally {
			scratch.destroy()
		}
	}, 240_000)
})
