import type {
	MinHashIndexInterface,
	MinHashIndexOptions,
	MinHashMatch,
	MinHashOptions,
} from '../types.js'
import {
	defaultOption,
	groupOption,
	isFiniteNumber,
	isSafeInteger,
	resolveOptions,
	isString,
} from '@orkestrel/contract'
import { InferError, isSeed, quoteFaultText } from '@orkestrel/infer'
import {
	MINHASH_BANDS,
	MINHASH_PERMUTATIONS,
	MINHASH_SEED,
	MINHASH_SHINGLE,
	MINHASH_THRESHOLD,
} from '../constants.js'
import {
	buildWordShingleSet,
	computeMinHashSignature,
	computeShingleJaccard,
	extractNormalizedWords,
} from '../helpers.js'

/**
 * Indexes texts incrementally into locality-sensitive MinHash bands and queries verified
 * near-duplicates above a Jaccard threshold.
 *
 * @remarks
 * Validates `signature`, `bands`, and `threshold` at construction through `@orkestrel/contract`
 * `resolveOptions`, enforcing positive `bands` dividing `permutations` cleanly and `threshold` in
 * `(0, 1]`. Each `add(text)` stores normalized word-shingle sets and hashes each MinHash band into
 * LSH buckets; `query(text)` computes exact Jaccard similarity across bucket candidates and sorts
 * qualifying hits by descending similarity, then ascending insertion index.
 *
 * @example
 * ```ts
 * const index = new MinHashIndex({ threshold: 0.7 })
 * index.add('alpha beta gamma delta epsilon zeta') // 0
 * index.query('alpha beta gamma delta epsilon zeta') // [{ index: 0, similarity: 1 }]
 * ```
 */
export class MinHashIndex implements MinHashIndexInterface {
	readonly #signature: Required<MinHashOptions>
	readonly #bands: number
	readonly #rowsPerBand: number
	readonly #threshold: number
	readonly #buckets = new Map<string, number[]>()
	readonly #shingleSets: Array<ReadonlySet<string>> = []
	#count = 0

	/**
	 * Creates a new incremental MinHash/LSH near-duplicate index.
	 *
	 * @param options - Optional MinHash signature, LSH band count, and Jaccard threshold settings
	 */
	constructor(options?: MinHashIndexOptions) {
		const resolved = resolveOptions(
			options,
			{
				signature: groupOption({
					shingle: defaultOption(
						(value): value is number => isSafeInteger(value) && value >= 1,
						MINHASH_SHINGLE,
					),
					permutations: defaultOption(
						(value): value is number => isSafeInteger(value) && value >= 1,
						MINHASH_PERMUTATIONS,
					),
					seed: defaultOption(isSeed, MINHASH_SEED),
				}),
				bands: defaultOption(
					(value): value is number => isSafeInteger(value) && value >= 1,
					MINHASH_BANDS,
				),
				threshold: defaultOption(
					(value): value is number => isFiniteNumber(value) && value > 0 && value <= 1,
					MINHASH_THRESHOLD,
				),
			},
			{
				door: 'MinHashIndex',
				refuse: (fault) => {
					if (fault.path[0] === 'signature') {
						return new InferError(
							'The MinHash index signature options must hold positive integer shingle and permutations and an unsigned 32-bit seed.',
							{ code: 'ARGUMENT' },
						)
					}
					if (fault.reason === 'unknown') {
						return new InferError(
							`The MinHash index option ${quoteFaultText(fault.key ?? '')} is not recognized.`,
							{
								code: 'ARGUMENT',
								...(fault.key === undefined ? {} : { context: { key: fault.key } }),
							},
						)
					}
					if (fault.key === 'bands') {
						return new InferError('The LSH band count must be a positive integer.', {
							code: 'ARGUMENT',
						})
					}
					if (fault.key === 'threshold') {
						return new InferError(
							'The near-duplicate Jaccard threshold must be a finite number in (0, 1].',
							{ code: 'ARGUMENT' },
						)
					}
					return new InferError('The MinHash index options must be a plain object.', {
						code: 'ARGUMENT',
					})
				},
				check: (candidate) => {
					if (candidate.signature.permutations % candidate.bands !== 0) {
						throw new InferError(
							`The LSH band count must be a positive integer dividing permutations (${candidate.signature.permutations}).`,
							{ code: 'ARGUMENT', context: { permutations: candidate.signature.permutations } },
						)
					}
				},
			},
		)
		this.#signature = resolved.signature
		this.#bands = resolved.bands
		this.#rowsPerBand = resolved.signature.permutations / resolved.bands
		this.#threshold = resolved.threshold
	}

	/** Holds the count of indexed texts stored in insertion order. */
	get count(): number {
		return this.#count
	}

	/**
	 * Indexes `text` under its MinHash LSH bands and verified shingle set, returning its insertion
	 * index.
	 *
	 * @param text - Document text to add to the index
	 * @returns Zero-based index assigned to `text`
	 */
	add(text: string): number {
		if (!isString(text)) {
			throw new InferError('The indexed MinHash text must be a string.', { code: 'ARGUMENT' })
		}
		const index = this.#count
		this.#count += 1
		const shingles = buildWordShingleSet(extractNormalizedWords(text), this.#signature.shingle)
		this.#shingleSets.push(shingles)
		const signature = computeMinHashSignature(text, this.#signature)
		for (let band = 0; band < this.#bands; band += 1) {
			const start = band * this.#rowsPerBand
			const parts = Array.from({ length: this.#rowsPerBand }, (_, offset) =>
				String(signature[start + offset] ?? 0),
			)
			const key = `${band}:${parts.join(',')}`
			const bucket = this.#buckets.get(key)
			if (bucket === undefined) {
				this.#buckets.set(key, [index])
			} else {
				bucket.push(index)
			}
		}
		return index
	}

	/**
	 * Queries indexed texts sharing any LSH band bucket with `text` and returns verified matches at
	 * or above `threshold`.
	 *
	 * @param text - Candidate document text to query
	 * @returns Verified matches ordered by descending similarity, then ascending index
	 */
	query(text: string): readonly MinHashMatch[] {
		if (!isString(text)) {
			throw new InferError('The queried MinHash text must be a string.', { code: 'ARGUMENT' })
		}
		const queryShingles = buildWordShingleSet(extractNormalizedWords(text), this.#signature.shingle)
		if (queryShingles.size === 0) return Object.freeze([])
		const signature = computeMinHashSignature(text, this.#signature)
		const candidates = new Set<number>()
		for (let band = 0; band < this.#bands; band += 1) {
			const start = band * this.#rowsPerBand
			const parts = Array.from({ length: this.#rowsPerBand }, (_, offset) =>
				String(signature[start + offset] ?? 0),
			)
			const key = `${band}:${parts.join(',')}`
			const bucket = this.#buckets.get(key)
			if (bucket === undefined) continue
			for (const index of bucket) {
				candidates.add(index)
			}
		}
		const matches: MinHashMatch[] = []
		for (const index of candidates) {
			const targetShingles = this.#shingleSets[index]
			if (targetShingles === undefined) continue
			const similarity = computeShingleJaccard(queryShingles, targetShingles)
			if (similarity >= this.#threshold) {
				matches.push({ index, similarity })
			}
		}
		matches.sort((left, right) => right.similarity - left.similarity || left.index - right.index)
		return Object.freeze(matches)
	}

	/** Clears all indexed texts, LSH buckets, and shingles and resets `count` to zero. */
	clear(): void {
		this.#buckets.clear()
		this.#shingleSets.length = 0
		this.#count = 0
	}
}
