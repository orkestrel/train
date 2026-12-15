import type { TokenizerInterface } from '@orkestrel/infer'
import type {
	FoundryInterface,
	FoundryOptions,
	FoundryScorerInterface,
	FoundryScorerOptions,
} from './types.ts'
import { Foundry } from './Foundry.ts'
import { HygieneScorer } from './HygieneScorer.ts'
import { TokenScorer } from './TokenScorer.ts'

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
