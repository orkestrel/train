import type { Digest, TokenizerInterface } from '@orkestrel/infer'
import type {
	FoundryRecord,
	FoundryScore,
	FoundryScorerInterface,
	FoundryScorerOptions,
} from './types.ts'
import { FOUNDRY_TOKEN_CONFIG, FOUNDRY_TOKEN_VERSION } from './constants.ts'
import { FoundryError } from './errors.ts'
import { resolveFoundryScorerOptions } from './helpers.ts'
import { isFoundryTokenizer } from './validators.ts'

/** Encodes prompt and completion strings with an injected tokenizer to measure token budgets. */
export class TokenScorer implements FoundryScorerInterface {
	readonly name = 'token'
	readonly version: string
	readonly config: Digest
	readonly #tokenizer: TokenizerInterface

	constructor(tokenizer: TokenizerInterface, options?: FoundryScorerOptions) {
		if (!isFoundryTokenizer(tokenizer)) {
			throw new FoundryError('TokenScorer requires a valid TokenizerInterface instance.', {
				code: 'ARGUMENT',
			})
		}
		const resolved = resolveFoundryScorerOptions(
			options,
			FOUNDRY_TOKEN_VERSION,
			FOUNDRY_TOKEN_CONFIG,
		)
		this.#tokenizer = tokenizer
		this.version = resolved.version
		this.config = resolved.config
	}

	/** Encodes prompt and completion strings using the injected tokenizer and reports token counts. */
	score(record: FoundryRecord): FoundryScore {
		const promptTokens =
			record.prompt !== undefined ? this.#tokenizer.encode(record.prompt).length : 0
		const completionTokens = this.#tokenizer.encode(record.completion).length
		const metrics: Readonly<Record<string, number>> = Object.freeze({
			'tokens.prompt': promptTokens,
			'tokens.completion': completionTokens,
			'tokens.total': promptTokens + completionTokens,
		})
		return Object.freeze({ metrics, findings: Object.freeze([]) })
	}
}
