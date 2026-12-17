import type { OverlapIndexInterface, OverlapIndexOptions, OverlapWitness } from '../types.js'
import { defaultOption, isSafeInteger, isString, resolveOptions } from '@orkestrel/contract'
import { InferError, quoteFaultText } from '@orkestrel/infer'
import { OVERLAP_WINDOW } from '../constants.js'
import { extractNormalizedWords } from '../helpers.js'

/**
 * Indexes sealed or reference texts incrementally by contiguous normalized word windows and
 * scans candidate texts for exact shingle overlaps.
 *
 * @remarks
 * Validates `window` at construction through `@orkestrel/contract` `resolveOptions` (defaulting to
 * `OVERLAP_WINDOW`). Each `add(text)` stores unique contiguous `window`-word shingles under an
 * ascending zero-based insertion index, and `scan(text)` yields structured `OverlapWitness` entries
 * in ascending `(offset, index)` order.
 *
 * @example
 * ```ts
 * const index = new OverlapIndex({ window: 3 })
 * index.add('alpha beta gamma delta') // 0
 * index.scan('alpha beta gamma') // [{ index: 0, offset: 0, shingle: 'alpha beta gamma' }]
 * ```
 */
export class OverlapIndex implements OverlapIndexInterface {
	readonly #window: number
	readonly #shingles = new Map<string, number[]>()
	#count = 0

	/**
	 * Creates a new incremental word-window overlap index.
	 *
	 * @param options - Optional overlap window width (`window`, default `OVERLAP_WINDOW`)
	 */
	constructor(options?: OverlapIndexOptions) {
		const resolved = resolveOptions(
			options,
			{
				window: defaultOption(
					(value): value is number => isSafeInteger(value) && value >= 1,
					OVERLAP_WINDOW,
				),
			},
			{
				door: 'OverlapIndex',
				refuse: (fault) => {
					if (fault.key === 'window') {
						return new InferError(
							`The overlap window ${String(fault.received)} must be a positive integer.`,
							{ code: 'ARGUMENT' },
						)
					}
					if (fault.reason === 'unknown') {
						return new InferError(
							`The overlap index option ${quoteFaultText(fault.key ?? '')} is not recognized.`,
							{
								code: 'ARGUMENT',
								...(fault.key === undefined ? {} : { context: { key: fault.key } }),
							},
						)
					}
					return new InferError('The overlap index options must be a plain object.', {
						code: 'ARGUMENT',
					})
				},
			},
		)
		this.#window = resolved.window
	}

	/** Holds the configured contiguous normalized word window length. */
	get window(): number {
		return this.#window
	}

	/** Holds the count of indexed texts stored in insertion order. */
	get count(): number {
		return this.#count
	}

	/**
	 * Indexes every `window`-word shingle of `text` under the next insertion index and returns that
	 * index.
	 *
	 * @param text - Reference text to add to the index
	 * @returns Zero-based index assigned to `text`
	 */
	add(text: string): number {
		if (!isString(text)) {
			throw new InferError('The indexed overlap text must be a string.', { code: 'ARGUMENT' })
		}
		const index = this.#count
		this.#count += 1
		const words = extractNormalizedWords(text)
		if (words.length < this.#window) return index
		const joined = words.join(' ')
		const wordStarts = new Int32Array(words.length)
		const wordEnds = new Int32Array(words.length)
		let cursor = 0
		for (let pos = 0; pos < words.length; pos += 1) {
			const length = (words[pos] ?? '').length
			wordStarts[pos] = cursor
			wordEnds[pos] = cursor + length
			cursor += length + 1
		}
		const seen = new Set<string>()
		for (let offset = 0; offset <= words.length - this.#window; offset += 1) {
			const shingle = joined.slice(
				wordStarts[offset] ?? 0,
				wordEnds[offset + this.#window - 1] ?? joined.length,
			)
			if (seen.has(shingle)) continue
			seen.add(shingle)
			const bucket = this.#shingles.get(shingle)
			if (bucket === undefined) {
				this.#shingles.set(shingle, [index])
			} else {
				bucket.push(index)
			}
		}
		return index
	}

	/**
	 * Scans `text` against indexed shingles and returns structured overlap witnesses.
	 *
	 * @param text - Candidate text to inspect
	 * @returns Matched witnesses in ascending `(offset, index)` order
	 */
	scan(text: string): readonly OverlapWitness[] {
		if (!isString(text)) {
			throw new InferError('The scanned overlap text must be a string.', { code: 'ARGUMENT' })
		}
		const words = extractNormalizedWords(text)
		if (words.length < this.#window) return Object.freeze([])
		const joined = words.join(' ')
		const wordStarts = new Int32Array(words.length)
		const wordEnds = new Int32Array(words.length)
		let cursor = 0
		for (let pos = 0; pos < words.length; pos += 1) {
			const length = (words[pos] ?? '').length
			wordStarts[pos] = cursor
			wordEnds[pos] = cursor + length
			cursor += length + 1
		}
		const witnesses: OverlapWitness[] = []
		for (let offset = 0; offset <= words.length - this.#window; offset += 1) {
			const shingle = joined.slice(
				wordStarts[offset] ?? 0,
				wordEnds[offset + this.#window - 1] ?? joined.length,
			)
			const matches = this.#shingles.get(shingle)
			if (matches === undefined) continue
			for (const index of matches) {
				witnesses.push({ index, offset, shingle })
			}
		}
		return Object.freeze(witnesses)
	}

	/** Clears all indexed texts and shingles and resets `count` to zero. */
	clear(): void {
		this.#shingles.clear()
		this.#count = 0
	}
}
