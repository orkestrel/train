import type { RowProvenance } from '@orkestrel/train'
import type { StudyLoRASpec } from '../shared/index.ts'
import type { CorrectionRecipe } from './types.ts'
import { STUDY_QWEN35_LORA_TARGETS } from '../shared/index.ts'

/** Holds the study date stamped in `studies/correction/results.json`. */
export const CORRECTION_STUDY_DATE = '2026-12-07'

/** Holds the deterministic seed governing `executeCheckedCorrection` sampling and wager ordering. */
export const CORRECTION_STUDY_SEED = 20261207

/** Holds the WebGPU sequence token ceiling for live self-correction rollouts and rank-8 LoRA fits. */
export const CORRECTION_SEQUENCE_LIMIT = 384

/** Holds the flip-wager significance level (`alpha`) enforced on the `permit` `N = 160` keep-set. */
export const CORRECTION_FLIP_WAGER_ALPHA = 0.05

/** Enforces zero tolerated negative flips on the `permit` keep-set. */
export const CORRECTION_KEEP_FLIP_LIMIT = 0

/** Enforces at least an `85%` real-anchor share across cumulative refit training rows. */
export const CORRECTION_ANCHOR_RATIO = 0.85

/** Holds the ordered deterministic recipe ladder evaluated per round inside `executeCheckedCorrection`. */
export const CORRECTION_RECIPES: readonly CorrectionRecipe[] = Object.freeze([
	Object.freeze({ rate: 1e-4, scale: 1 }),
	Object.freeze({ rate: 1e-4, scale: 0.75 }),
	Object.freeze({ rate: 1e-4, scale: 0.5 }),
	Object.freeze({ rate: 1e-4, scale: 0.25 }),
])

/** Holds the sampling temperatures and topK used for 1 greedy + 3 seeded rollouts per prompt. */
export const CORRECTION_ROLLOUT_MODES: ReadonlyArray<{
	readonly source: 'greedy' | 'sampled'
	readonly temperature: number
	readonly topK?: number
	readonly seedOffset: number | null
}> = Object.freeze([
	Object.freeze({ source: 'greedy', temperature: 0, seedOffset: null }),
	Object.freeze({ source: 'sampled', temperature: 0.7, topK: 20, seedOffset: 101 }),
	Object.freeze({ source: 'sampled', temperature: 0.7, topK: 20, seedOffset: 202 }),
	Object.freeze({ source: 'sampled', temperature: 0.7, topK: 20, seedOffset: 303 }),
])

/** Holds verified non-hosted local provenance attached to admitted self-correction completions. */
export const CORRECTION_DEFAULT_PROVENANCE: RowProvenance = Object.freeze({
	source: 'orkestrel-reason-interpret-shipment-checked',
	licence: 'MIT',
	generator: 'orkestrel-train-checked-correction-v1',
	date: CORRECTION_STUDY_DATE,
	digest: 'f'.repeat(64),
})

/** Holds the pinned-base rank-8 Qwen3.5 LoRA adapter configuration used for each refit round. */
export const CORRECTION_LORA_SPEC: StudyLoRASpec = Object.freeze({
	rank: 8,
	alpha: 16,
	targets: STUDY_QWEN35_LORA_TARGETS,
	optimizer: Object.freeze({
		rate: 1e-4,
		warmup: 4,
		schedule: 'cosine',
		clip: 1,
		decay: 0.01,
	}),
	loop: Object.freeze({
		epochs: 1,
		batch: 2,
		steps: 48,
		segment: 64,
		limit: CORRECTION_SEQUENCE_LIMIT,
		seed: CORRECTION_STUDY_SEED,
	}),
})
