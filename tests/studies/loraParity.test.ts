import { createBackbone, createSerialExecutor } from '@orkestrel/infer'
import { createFileSource } from '@orkestrel/infer/server'
import { buildAdapterGGUF } from '@src/core'
import { describe, expect, it } from 'vitest'
import { buildModelFileAdapter, OLLAMA_QWEN35_PATH, OLLAMA_SMOLLM2_PATH } from '../setupModels.js'
import { verifyLlamaServerParity } from '../setupStudy.js'

describe('llama-server LoRA parity (opt-in study)', () => {
	it('verifies SmolLM2-135M synthetic adapter parity including 1 -> 0 -> 1 scale checks', async () => {
		const adapter = await buildModelFileAdapter(
			OLLAMA_SMOLLM2_PATH,
			['attn_q', 'attn_output', 'ffn_down'],
			{ rank: 4, alpha: 16, amplitude: 0.35, seed: 9109 },
		)
		const backbone = await createBackbone(await createFileSource(OLLAMA_SMOLLM2_PATH), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const loraBytes = buildAdapterGGUF(adapter)
			const parity = await verifyLlamaServerParity(
				backbone,
				adapter,
				OLLAMA_SMOLLM2_PATH,
				loraBytes,
				['The capital of France is', 'Water freezes at zero degrees'],
			)
			expect(parity.adaptedDiffersFromBase).toBe(true)
			expect(parity.scaleZeroMatchesBase).toBe(true)
			expect(parity.restoredScaleMatchesAdapted).toBe(true)
			expect(parity.agreement).toBeGreaterThanOrEqual(0.5)
		} finally {
			await backbone.destroy()
		}
	}, 180_000)

	it('verifies Qwen3.5-0.8B DeltaNet synthetic adapter parity including 1 -> 0 -> 1 scale checks', async () => {
		const adapter = await buildModelFileAdapter(
			OLLAMA_QWEN35_PATH,
			['attn_qkv', 'ssm_out', 'ffn_down'],
			{ rank: 4, alpha: 16, amplitude: 0.25, seed: 9107 },
		)
		const backbone = await createBackbone(await createFileSource(OLLAMA_QWEN35_PATH), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const loraBytes = buildAdapterGGUF(adapter)
			const parity = await verifyLlamaServerParity(
				backbone,
				adapter,
				OLLAMA_QWEN35_PATH,
				loraBytes,
				['The customer asked about', 'The shipment arrived on'],
			)
			expect(parity.adaptedDiffersFromBase).toBe(true)
			expect(parity.scaleZeroMatchesBase).toBe(true)
			expect(parity.restoredScaleMatchesAdapted).toBe(true)
			expect(parity.agreement).toBeGreaterThanOrEqual(0.5)
		} finally {
			await backbone.destroy()
		}
	}, 180_000)
})
