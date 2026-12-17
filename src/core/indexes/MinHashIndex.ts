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
	seededRandom,
	isString,
} from '@orkestrel/contract'
import { InferError, isSeed, quoteFaultText, UTF8_ENCODER } from '@orkestrel/infer'
import {
	MINHASH_BANDS,
	MINHASH_PERMUTATIONS,
	MINHASH_SEED,
	MINHASH_SHINGLE,
	MINHASH_THRESHOLD,
} from '../constants.js'
import { buildWordShingleSet, computeShingleJaccard, extractNormalizedWords } from '../helpers.js'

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
	readonly #salts: Uint32Array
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
		const random = seededRandom(resolved.signature.seed)
		const salts = new Uint32Array(resolved.signature.permutations * 4)
		for (let slot = 0; slot < salts.length; slot += 1) {
			const raw = Math.floor(random() * 0x1_0000_0000) >>> 0
			salts[slot] = (raw | 1) >>> 0
		}
		this.#salts = salts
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
		const isAscii = !/[^\u0020-\u007e\r\n\t]/.test(text)
		const words = extractNormalizedWords(text)
		const shingles = buildWordShingleSet(words, this.#signature.shingle)
		this.#shingleSets.push(shingles)
		const signature = this.#computeSignature(words, isAscii)
		for (let band = 0; band < this.#bands; band += 1) {
			const key = this.#bandKey(signature, band)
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
		const isAscii = !/[^\u0020-\u007e\r\n\t]/.test(text)
		const words = extractNormalizedWords(text)
		const queryShingles = buildWordShingleSet(words, this.#signature.shingle)
		if (queryShingles.size === 0) return Object.freeze([])
		const signature = this.#computeSignature(words, isAscii)
		const candidates = new Set<number>()
		for (let band = 0; band < this.#bands; band += 1) {
			const key = this.#bandKey(signature, band)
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

	#bandKey(signature: Uint32Array, band: number): string {
		const start = band * this.#rowsPerBand
		if (this.#rowsPerBand === 4) {
			return `${band}:${signature[start] ?? 0},${signature[start + 1] ?? 0},${signature[start + 2] ?? 0},${signature[start + 3] ?? 0}`
		}
		const parts: string[] = []
		for (let offset = 0; offset < this.#rowsPerBand; offset += 1) {
			parts.push(String(signature[start + offset] ?? 0))
		}
		return `${band}:${parts.join(',')}`
	}

	#computeSignature(words: readonly string[], isAscii: boolean): Uint32Array {
		const { shingle, permutations } = this.#signature
		if (words.length === 0) {
			const empty = new Uint32Array(permutations)
			empty.fill(0xffff_ffff)
			return empty
		}
		const salts = this.#salts
		const signature = new Uint32Array(permutations)
		if (words.length <= shingle) {
			const joined = words.join(' ')
			const pair = new Uint32Array(2)
			if (isAscii) {
				let first = 0x811c9dc5
				let second = 0x9e3779b1
				for (let pos = 0; pos < joined.length; pos += 1) {
					const byte = joined.charCodeAt(pos)
					first = Math.imul(first ^ byte, 0x01000193) >>> 0
					second = Math.imul(second ^ byte, 0x85ebca6b) >>> 0
				}
				pair[0] = first
				pair[1] = second
			} else {
				const bytes = UTF8_ENCODER.encode(joined)
				let first = 0x811c9dc5
				let second = 0x9e3779b1
				for (let pos = 0; pos < bytes.length; pos += 1) {
					const byte = bytes[pos] ?? 0
					first = Math.imul(first ^ byte, 0x01000193) >>> 0
					second = Math.imul(second ^ byte, 0x85ebca6b) >>> 0
				}
				pair[0] = first
				pair[1] = second
			}
			const first = pair[0] ?? 0
			const second = pair[1] ?? 0
			for (let permutation = 0; permutation < permutations; permutation += 1) {
				const base = permutation * 4
				const combined =
					(Math.imul(first ^ (salts[base] ?? 1), salts[base + 1] ?? 1) +
						Math.imul(second ^ (salts[base + 2] ?? 1), salts[base + 3] ?? 1)) >>>
					0
				const firstMix = Math.imul(combined ^ (combined >>> 16), 0x7feb352d) >>> 0
				const secondMix = Math.imul(firstMix ^ (firstMix >>> 15), 0x846ca68b) >>> 0
				signature[permutation] = (secondMix ^ (secondMix >>> 16)) >>> 0
			}
			return signature
		}
		const shingleCount = words.length - shingle + 1
		const joined = words.join(' ')
		const hashes = new Uint32Array(shingleCount * 2)
		const hashMeta = new Int32Array(1)
		if (isAscii) {
			const wordStarts = new Int32Array(words.length)
			const wordEnds = new Int32Array(words.length)
			let cursor = 0
			for (let index = 0; index < words.length; index += 1) {
				const length = (words[index] ?? '').length
				wordStarts[index] = cursor
				wordEnds[index] = cursor + length
				cursor += length + 1
			}
			let writePos = 0
			for (let start = 0; start < shingleCount; start += 1) {
				const from = wordStarts[start] ?? 0
				const until = wordEnds[start + shingle - 1] ?? joined.length
				let first = 0x811c9dc5
				let second = 0x9e3779b1
				for (let pos = from; pos < until; pos += 1) {
					const byte = joined.charCodeAt(pos)
					first = Math.imul(first ^ byte, 0x01000193) >>> 0
					second = Math.imul(second ^ byte, 0x85ebca6b) >>> 0
				}
				if (writePos === 0 || hashes[writePos - 2] !== first || hashes[writePos - 1] !== second) {
					hashes[writePos] = first
					hashes[writePos + 1] = second
					writePos += 2
				}
			}
			hashMeta[0] = writePos
		} else {
			const allBytes = UTF8_ENCODER.encode(joined)
			const byteStarts = new Int32Array(words.length)
			const byteEnds = new Int32Array(words.length)
			let wordIndex = 0
			for (let pos = 0; pos < allBytes.length; pos += 1) {
				if (allBytes[pos] === 0x20) {
					byteEnds[wordIndex] = pos
					wordIndex += 1
					byteStarts[wordIndex] = pos + 1
				}
			}
			byteEnds[wordIndex] = allBytes.length
			let writePos = 0
			for (let start = 0; start < shingleCount; start += 1) {
				const from = byteStarts[start] ?? 0
				const until = byteEnds[start + shingle - 1] ?? allBytes.length
				let first = 0x811c9dc5
				let second = 0x9e3779b1
				for (let pos = from; pos < until; pos += 1) {
					const byte = allBytes[pos] ?? 0
					first = Math.imul(first ^ byte, 0x01000193) >>> 0
					second = Math.imul(second ^ byte, 0x85ebca6b) >>> 0
				}
				if (writePos === 0 || hashes[writePos - 2] !== first || hashes[writePos - 1] !== second) {
					hashes[writePos] = first
					hashes[writePos + 1] = second
					writePos += 2
				}
			}
			hashMeta[0] = writePos
		}
		const writePos = hashMeta[0] ?? 0
		for (let permutation = 0; permutation < permutations; permutation += 1) {
			const base = permutation * 4
			const firstSalt = salts[base] ?? 1
			const secondSalt = salts[base + 1] ?? 1
			const thirdSalt = salts[base + 2] ?? 1
			const fourthSalt = salts[base + 3] ?? 1
			let minimum = 0xffff_ffff
			for (let pair = 0; pair < writePos; pair += 2) {
				const firstHash = hashes[pair] ?? 0
				const secondHash = hashes[pair + 1] ?? 0
				const combined =
					(Math.imul(firstHash ^ firstSalt, secondSalt) +
						Math.imul(secondHash ^ thirdSalt, fourthSalt)) >>>
					0
				const firstMix = Math.imul(combined ^ (combined >>> 16), 0x7feb352d) >>> 0
				const secondMix = Math.imul(firstMix ^ (firstMix >>> 15), 0x846ca68b) >>> 0
				const mixed = (secondMix ^ (secondMix >>> 16)) >>> 0
				if (mixed < minimum) minimum = mixed
			}
			signature[permutation] = minimum
		}
		return signature
	}
}
