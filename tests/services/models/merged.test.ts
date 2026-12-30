import { createBackbone, createSerialExecutor } from '@orkestrel/infer'
import { createFileSource } from '@orkestrel/infer/server'
import { createScratch } from '@orkestrel/test/server'
import { writeMergedGGUFFile } from '@src/server'
import { rmSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { computeCosine } from '../../setup.js'
import {
	buildModelFileAdapter,
	measureMergeGGUFStream,
	OLLAMA_QWEN35_PATH,
	OLLAMA_SMOLLM2_PATH,
} from '../../setupModels.js'

const RSS_CEILING_BYTES = 512 * 1024 * 1024
const GGUF_RSS_DELTA_CEILING_BYTES = 150 * 1024 * 1024
const QWEN35_Q80_SIZE_CEILING_BYTES = 825 * 1024 * 1024

describe('Ollama-free streaming GGUF merges', () => {
	// Keep Qwen3.5 RSS test FIRST because the 512 MiB ceiling is absolute process RSS.
	it('streams F32, Q8_0, and Q4_K merged Qwen3.5-0.8B within RSS and size ceilings matching dynamic Backbone + Adapter', async () => {
		const scratch = createScratch()
		const f32Path = join(scratch.path, 'qwen35-f32.gguf')
		const q80Path = join(scratch.path, 'qwen35-q80.gguf')
		const q4kPath = join(scratch.path, 'qwen35-q4k.gguf')
		try {
			const baseSize = statSync(OLLAMA_QWEN35_PATH).size
			const adapter = await buildModelFileAdapter(
				OLLAMA_QWEN35_PATH,
				['attn_qkv', 'ssm_out', 'ffn_down'],
				{ rank: 4, alpha: 16, amplitude: 0.25, seed: 9107 },
			)
			const q80 = await measureMergeGGUFStream(OLLAMA_QWEN35_PATH, q80Path, {
				adapter,
				format: 'Q8_0',
			})
			expect(q80.writes).toBeGreaterThan(100)
			expect(q80.rssDelta).toBeLessThan(GGUF_RSS_DELTA_CEILING_BYTES)
			expect(q80.peakRss).toBeLessThan(RSS_CEILING_BYTES)
			expect(q80.bytes).toBeLessThanOrEqual(Math.ceil(baseSize * 1.02))
			expect(q80.bytes).toBeLessThanOrEqual(QWEN35_Q80_SIZE_CEILING_BYTES)

			const f32 = await measureMergeGGUFStream(OLLAMA_QWEN35_PATH, f32Path, {
				adapter,
				format: 'F32',
			})
			expect(f32.writes).toBeGreaterThan(100)
			expect(f32.rssDelta).toBeLessThan(GGUF_RSS_DELTA_CEILING_BYTES)
			expect(f32.peakRss).toBeLessThan(RSS_CEILING_BYTES)
			rmSync(f32Path, { force: true })

			await writeMergedGGUFFile(q4kPath, {
				source: await createFileSource(OLLAMA_QWEN35_PATH),
				adapter,
				format: 'Q4_K',
			})
			expect(statSync(q4kPath).size).toBeLessThan(baseSize)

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
				const prompt = 'The customer asked about'
				const tokens = dynamicBackbone.tokenizer.encode(prompt)
				const baseLogits = await dynamicBackbone.predict(tokens)
				const baseTop = baseLogits.reduce(
					(best, value, index) =>
						value > (baseLogits[best] ?? Number.NEGATIVE_INFINITY) ? index : best,
					0,
				)
				if (dynamicBackbone.adapt === undefined) throw new Error('Backbone lacks adapt().')
				await dynamicBackbone.adapt(adapter)
				const adaptedLogits = await dynamicBackbone.predict(tokens)
				const adaptedTop = adaptedLogits.reduce(
					(best, value, index) =>
						value > (adaptedLogits[best] ?? Number.NEGATIVE_INFINITY) ? index : best,
					0,
				)
				const q80Logits = await q80Backbone.predict(tokens)
				const q4kLogits = await q4kBackbone.predict(tokens)
				expect(computeCosine(adaptedLogits, q80Logits)).toBeGreaterThanOrEqual(0.999)
				expect(computeCosine(adaptedLogits, q4kLogits)).toBeGreaterThanOrEqual(0.98)
				expect(adaptedTop).not.toBe(baseTop)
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

	it('merges F32, Q8_0, and scale=0 control for SmolLM2-135M-Instruct matching dynamic Backbone logits', async () => {
		const scratch = createScratch()
		const f32Path = join(scratch.path, 'smollm2-adapted.gguf')
		const q80Path = join(scratch.path, 'smollm2-q80.gguf')
		const zeroPath = join(scratch.path, 'smollm2-zero.gguf')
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
			await writeMergedGGUFFile(zeroPath, {
				source: await createFileSource(OLLAMA_SMOLLM2_PATH),
				adapter,
				scale: 0,
			})
			expect(statSync(q80Path).size).toBeLessThanOrEqual(Math.ceil(baseSize * 1.02))

			const dynamicBackbone = await createBackbone(await createFileSource(OLLAMA_SMOLLM2_PATH), {
				executor: createSerialExecutor(),
				strict: true,
			})
			const f32Backbone = await createBackbone(await createFileSource(f32Path), {
				executor: createSerialExecutor(),
				strict: true,
			})
			const q80Backbone = await createBackbone(await createFileSource(q80Path), {
				executor: createSerialExecutor(),
				strict: true,
			})
			const zeroBackbone = await createBackbone(await createFileSource(zeroPath), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const prompt = 'The capital of France is'
				const tokens = dynamicBackbone.tokenizer.encode(prompt)
				const baseLogits = await dynamicBackbone.predict(tokens)
				const baseTop = baseLogits.reduce(
					(best, value, index) =>
						value > (baseLogits[best] ?? Number.NEGATIVE_INFINITY) ? index : best,
					0,
				)
				if (dynamicBackbone.adapt === undefined) throw new Error('Backbone lacks adapt().')
				await dynamicBackbone.adapt(adapter)
				const adaptedLogits = await dynamicBackbone.predict(tokens)
				const adaptedTop = adaptedLogits.reduce(
					(best, value, index) =>
						value > (adaptedLogits[best] ?? Number.NEGATIVE_INFINITY) ? index : best,
					0,
				)
				const f32Logits = await f32Backbone.predict(tokens)
				const q80Logits = await q80Backbone.predict(tokens)
				const zeroLogits = await zeroBackbone.predict(tokens)
				expect(computeCosine(adaptedLogits, f32Logits)).toBeGreaterThanOrEqual(0.999)
				expect(computeCosine(adaptedLogits, q80Logits)).toBeGreaterThanOrEqual(0.999)
				expect(computeCosine(baseLogits, zeroLogits)).toBeGreaterThanOrEqual(0.9999)
				expect(adaptedTop).not.toBe(baseTop)
				// Planted dropped-delta negative control: scale=0 matches base, not adapted.
				expect(
					zeroLogits.reduce(
						(best, value, index) =>
							value > (zeroLogits[best] ?? Number.NEGATIVE_INFINITY) ? index : best,
						0,
					),
				).toBe(baseTop)
			} finally {
				await dynamicBackbone.destroy()
				await f32Backbone.destroy()
				await q80Backbone.destroy()
				await zeroBackbone.destroy()
			}
			rmSync(f32Path, { force: true })
			rmSync(q80Path, { force: true })
			rmSync(zeroPath, { force: true })
		} finally {
			scratch.destroy()
		}
	}, 180_000)
})
