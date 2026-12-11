import type { SamplerInterface, SamplerOptions, SelectResult } from '@orkestrel/infer'
import type { RevisionDraw, RevisionSamplerInterface } from '../types.ts'
import { createSampler, InferError } from '@orkestrel/infer'
import { measureRevisionLogitStats } from '../helpers.ts'

/**
 * Wraps an `@orkestrel/infer` `SamplerInterface`, delegating `limit` and `select()` so free
 * `<think>` steps may select on device, while constrained generation routes full masked logits
 * through `sample()` and records exact free-draw margins and Shannon entropies without altering
 * any sampled token decision.
 */
export class RevisionSampler implements RevisionSamplerInterface {
	readonly #inner: SamplerInterface
	readonly #draws: RevisionDraw[] = []
	readonly #state = { index: 0 }

	/**
	 * Wraps an existing `SamplerInterface`, defaulting to greedy sampling (`temperature: 0`).
	 *
	 * @param inner - Underlying `@orkestrel/infer` sampler invoked on every draw
	 */
	constructor(inner: SamplerInterface = createSampler({ temperature: 0 })) {
		if (typeof inner !== 'object' || inner === null || typeof inner.sample !== 'function') {
			throw new InferError('RevisionSampler requires a valid SamplerInterface with sample().', {
				code: 'ARGUMENT',
			})
		}
		this.#inner = inner
	}

	/** Exposes the wrapped sampler seed. */
	get seed(): number {
		return this.#inner.seed
	}

	/** Exposes the wrapped sampler temperature (`0` for greedy sampling). */
	get temperature(): number | undefined {
		return this.#inner.temperature
	}

	/**
	 * Delegates the wrapped sampler's top-k candidate count only when it implements `select()`;
	 * otherwise `undefined` so `Backbone` routes full logits through `sample()`. Masked answer
	 * steps force full logits regardless, so recorded draws stay exact.
	 */
	get limit(): number | undefined {
		return typeof this.#inner.select === 'function' ? this.#inner.limit : undefined
	}

	/** Exposes wrapped sampler coordination options. */
	get options(): SamplerOptions | undefined {
		return this.#inner.options
	}

	/** Returns the frozen snapshot of free-draw telemetry (`width > 1`) recorded since `clear()`. */
	get draws(): readonly RevisionDraw[] {
		return Object.freeze([...this.#draws])
	}

	/**
	 * Records margin and Shannon entropy over finite masked logits (`width > 1`) and returns the
	 * inner sampler's exact chosen token id without advancing draw indices on failed calls.
	 *
	 * @param logits - Next-token logits after mask application
	 * @param tokens - Preceding context token ids forwarded to the inner sampler
	 * @returns Sampled token id from the wrapped sampler
	 */
	sample(logits: Float32Array, tokens?: readonly number[]): number {
		const stats = measureRevisionLogitStats(logits)
		const token = this.#inner.sample(logits, tokens)
		const stepIndex = this.#state.index
		this.#state.index += 1
		if (stats.width > 1 && stats.margin !== undefined && stats.rival !== undefined) {
			this.#draws.push(
				Object.freeze({
					index: stepIndex,
					token,
					rival: stats.rival,
					margin: stats.margin,
					entropy: stats.entropy,
					width: stats.width,
				}),
			)
		}
		return token
	}

	/**
	 * Draws one token from device-selected candidates through the wrapped sampler (or the top
	 * candidate when it has no `select()`), advancing the draw counter without recording telemetry
	 * and leaving it unchanged when validation or the inner `select()` throws.
	 *
	 * @param candidates - Top-k token ids and logits from device-side selection
	 * @returns Chosen token id
	 */
	select(candidates: SelectResult): number {
		const { ids, logits } = candidates
		if (ids.length === 0 || ids.length !== logits.length) {
			throw new InferError('A sampler selects from at least one candidate pair.', {
				code: 'ARGUMENT',
				context: { ids: ids.length, logits: logits.length },
			})
		}
		const token =
			typeof this.#inner.select === 'function' ? this.#inner.select(candidates) : (ids[0] ?? 0)
		this.#state.index += 1
		return token
	}

	/** Clears recorded free-draw entries and resets the draw counter to zero. */
	clear(): void {
		this.#draws.length = 0
		this.#state.index = 0
	}
}
