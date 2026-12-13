import type { Architecture, BackboneInterface } from '@orkestrel/infer'
import type { ScratchRung } from './types.ts'
import { InferError, LLAMA_THETA } from '@orkestrel/infer'
import { SCRATCH_EPSILON, SCRATCH_HEAD, SCRATCH_SPECIALS, SCRATCH_VOCABULARY } from './constants.ts'

/**
 * Builds the `tokenizer_config.json` text used alongside the scratch tokenizer definition.
 *
 * @returns The serialized `tokenizer_config.json` string
 *
 * @example
 * ```ts
 * JSON.parse(buildScratchTokenizerConfig()).bos_token // '<|bos|>'
 * ```
 */
export function buildScratchTokenizerConfig(): string {
	return JSON.stringify({
		tokenizer_class: 'PreTrainedTokenizerFast',
		bos_token: SCRATCH_SPECIALS.bos,
		eos_token: SCRATCH_SPECIALS.eos,
		pad_token: SCRATCH_SPECIALS.eos,
		add_bos_token: false,
	})
}

/**
 * Builds the tied `llama` `Architecture` descriptor for a ladder rung.
 *
 * @param rung - The ladder rung specification
 * @returns The matching `llama` architecture descriptor
 *
 * @example
 * ```ts
 * buildScratchArchitecture(SCRATCH_RUNGS[0]).dimension // 96
 * ```
 */
export function buildScratchArchitecture(rung: ScratchRung): Architecture {
	return {
		family: 'llama',
		dimension: rung.dimension,
		layers: rung.layers,
		queries: rung.queries,
		groups: rung.groups,
		width: rung.width,
		head: SCRATCH_HEAD,
		rotary: SCRATCH_HEAD,
		vocabulary: SCRATCH_VOCABULARY,
		theta: LLAMA_THETA,
		epsilon: SCRATCH_EPSILON,
	}
}

/**
 * Computes mean next-token cross-entropy loss in nats across `tokens` using `backbone.predict`.
 *
 * @param backbone - Loaded backbone instance
 * @param tokens - Token sequence of length at least 2
 * @returns Mean next-token cross-entropy loss in nats
 *
 * @example
 * ```ts
 * const loss = await computeScratchSequenceLoss(backbone, [1, 2, 3])
 * ```
 */
export async function computeScratchSequenceLoss(
	backbone: BackboneInterface,
	tokens: readonly number[],
): Promise<number> {
	if (tokens.length < 2) {
		throw new InferError(
			`Computing sequence loss requires at least 2 tokens, received ${tokens.length}.`,
			{ code: 'ARGUMENT', context: { length: tokens.length } },
		)
	}
	const steps = tokens.length - 1
	let totalLoss = 0
	for (let position = 0; position < steps; position += 1) {
		const logits = await backbone.predict(tokens.slice(0, position + 1))
		const target = tokens[position + 1]
		if (target === undefined || !Number.isSafeInteger(target) || target < 0) {
			throw new InferError(`Target token ${String(target)} is invalid.`, {
				code: 'ARGUMENT',
				context: { position: position + 1, target },
			})
		}
		const targetLogit = logits[target]
		if (targetLogit === undefined) {
			throw new InferError(`Target token ${target} is outside logits length ${logits.length}.`, {
				code: 'ARGUMENT',
				context: { position: position + 1, target, vocabulary: logits.length },
			})
		}
		let maxLogit = Number.NEGATIVE_INFINITY
		for (let index = 0; index < logits.length; index += 1) {
			const value = logits[index]
			if (value !== undefined && value > maxLogit) {
				maxLogit = value
			}
		}
		let sumExp = 0
		for (let index = 0; index < logits.length; index += 1) {
			const value = logits[index]
			if (value !== undefined) {
				sumExp += Math.exp(value - maxLogit)
			}
		}
		totalLoss += maxLogit + Math.log(sumExp) - targetLogit
	}
	return totalLoss / steps
}
