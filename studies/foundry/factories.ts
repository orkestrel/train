import type { TokenizerInterface } from '@orkestrel/infer'
import type { FoundryScorerOptions } from './scorers.ts'
import type { FoundryInterface, FoundryOptions, FoundryScorerInterface } from './types.ts'
import { Foundry } from './foundry.ts'
import { HygieneScorer, TokenScorer } from './scorers.ts'

/** Creates a stateful {@link FoundryInterface} curation controller from options. */
export function createFoundry(options: FoundryOptions): FoundryInterface {
	return new Foundry(options)
}

/** Creates a deterministic {@link HygieneScorer} implementing {@link FoundryScorerInterface}. */
export function createHygieneScorer(options?: FoundryScorerOptions): FoundryScorerInterface {
	return new HygieneScorer(options)
}

/** Creates a tokenizer-backed {@link TokenScorer} implementing {@link FoundryScorerInterface}. */
export function createTokenScorer(
	tokenizer: TokenizerInterface,
	options?: FoundryScorerOptions,
): FoundryScorerInterface {
	return new TokenScorer(tokenizer, options)
}
