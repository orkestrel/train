import type { TokenizerInterface } from '@orkestrel/infer'
import type { FinetuneRow, ProvenanceRow, RowProvenance } from '@orkestrel/train'
import type {
	RevisionLayoutPairResult,
	RevisionLayoutPlan,
	RevisionPlanKind,
	RevisionPolarity,
	RevisionRecord,
} from '../revision/types.ts'
import type {
	ScratchFeedBuildResult,
	ScratchLeakageResult,
	ScratchLexiconAudit,
	ScratchSlice,
	ScratchSplit,
	ScratchTier1Example,
	ScratchTier1GenerationOptions,
	ScratchTier1GenerationResult,
	ScratchWindow,
	ScratchWindowSlice,
	ScratchWindowSliceOptions,
} from './types.ts'
import { isBoolean, isFiniteNumber, isString, seededRandom } from '@orkestrel/contract'
import { digestBytes, InferError, UTF8_ENCODER } from '@orkestrel/infer'
import { admitCorpus, checkRowProvenance, scanSealedOverlap } from '@orkestrel/train'
import { EXTRACTION_DOMAINS } from '../extraction/constants.ts'
import { REVISION_SCHEMA_HINTS } from '../revision/constants.ts'
import { formatRevisionDomainFields, renderRevisionWireJSON } from '../revision/helpers.ts'
import { buildRevisionFillerNarrator, buildRevisionLayoutPair } from '../revision/seeders.ts'
import {
	SCRATCH_EXPOSURE_LIMIT,
	SCRATCH_OVERLAP_WINDOWS,
	SCRATCH_RECORD_MARKER,
	SCRATCH_SPECIALS,
	SCRATCH_TIER1_DEV_UNSEEN_LAYOUTS,
	SCRATCH_TIER1_SEEDS,
	SCRATCH_TIER1_TRAIN_LAYOUTS,
	SCRATCH_VERDICT_MARKER,
} from './constants.ts'

const SCRATCH_WINDOW_BACKTRACK_LIMIT = 16
const SCRATCH_PROVENANCE_DATE = '2026-12-13'

function checkNonNegativeSafeInteger(value: number, label: string, minimum = 0): void {
	if (!Number.isSafeInteger(value) || value < minimum) {
		throw new InferError(`${label} must be an integer >= ${minimum}, received ${value}.`, {
			code: 'ARGUMENT',
			context: { label, value, minimum },
		})
	}
}

function resolveScratchEosId(tokenizer: TokenizerInterface): number {
	if (tokenizer.end !== undefined) {
		return tokenizer.end
	}
	const firstEnd = tokenizer.ends[0]
	if (firstEnd !== undefined) {
		return firstEnd
	}
	const prefixLength = tokenizer.encode('').length
	const encoded = tokenizer.encode(SCRATCH_SPECIALS.eos)
	const tail = encoded.slice(prefixLength)
	if (tail.length === 1 && tail[0] !== undefined) {
		return tail[0]
	}
	throw new InferError('Tokenizer must declare an end-of-sequence token id.', {
		code: 'ARGUMENT',
	})
}

function matchesTokenIds(left: readonly number[], right: readonly number[]): boolean {
	if (left.length !== right.length) {
		return false
	}
	for (let index = 0; index < left.length; index += 1) {
		if (left[index] !== right[index]) {
			return false
		}
	}
	return true
}

function isCleanLookahead(
	stream: readonly number[],
	start: number,
	tokenizer: TokenizerInterface,
): boolean {
	const remaining = stream.length - start
	if (remaining <= 0) {
		return true
	}
	const maxLook = Math.min(SCRATCH_WINDOW_BACKTRACK_LIMIT, remaining)
	const minLook = Math.min(4, remaining)
	for (let length = maxLook; length >= minLook; length -= 1) {
		const chunk = stream.slice(start, start + length)
		const decoded = tokenizer.decode(chunk)
		if (decoded.includes('\uFFFD')) {
			continue
		}
		if (matchesTokenIds(tokenizer.encode(decoded), chunk)) {
			return true
		}
	}
	return false
}

function selectWindowCutEnd(
	stream: readonly number[],
	offset: number,
	windowLimit: number,
	tokenizer: TokenizerInterface,
	strict: boolean,
): number {
	const maxEnd = Math.min(stream.length, offset + windowLimit)
	if (!strict) {
		return maxEnd
	}
	const maxBacktrack = Math.min(SCRATCH_WINDOW_BACKTRACK_LIMIT, maxEnd - offset - 1)
	for (let backtrack = 0; backtrack <= maxBacktrack; backtrack += 1) {
		const candidateEnd = maxEnd - backtrack
		const slice = stream.slice(offset, candidateEnd)
		const decoded = tokenizer.decode(slice)
		if (decoded.includes('\uFFFD')) {
			continue
		}
		if (!matchesTokenIds(tokenizer.encode(decoded), slice)) {
			continue
		}
		if (candidateEnd === stream.length || isCleanLookahead(stream, candidateEnd, tokenizer)) {
			return candidateEnd
		}
	}
	throw new InferError(
		`Unable to find a piece-aligned window cut within ${SCRATCH_WINDOW_BACKTRACK_LIMIT} tokens at offset ${offset}.`,
		{ code: 'FORMAT', context: { offset, windowLimit } },
	)
}

function buildPlanCell(
	split: ScratchSplit,
	globalIndex: number,
	isSeen: boolean,
	sliceSeq: number,
): RevisionLayoutPlan {
	const layouts = isSeen ? SCRATCH_TIER1_TRAIN_LAYOUTS : SCRATCH_TIER1_DEV_UNSEEN_LAYOUTS
	const cellsPerRound = layouts.length * EXTRACTION_DOMAINS.length
	const cell = sliceSeq % cellsPerRound
	const round = Math.floor(sliceSeq / cellsPerRound)
	const layoutIndex = Math.floor(cell / EXTRACTION_DOMAINS.length)
	const domainIndex = cell % EXTRACTION_DOMAINS.length
	const layout = layouts[layoutIndex]
	const domain = EXTRACTION_DOMAINS[domainIndex]
	if (layout === undefined || domain === undefined) {
		throw new InferError(`Invalid Tier-1 layout cell ${cell} for split ${split}.`, {
			code: 'ARGUMENT',
			context: { split, cell },
		})
	}
	const kind: RevisionPlanKind =
		(layoutIndex + domainIndex + round) % 2 === 0 ? 'commit' : 'abstain'
	const polarity: RevisionPolarity =
		(Math.floor(layoutIndex / 2) + domainIndex + Math.floor(round / 2)) % 2 === 0 ? 'met' : 'unmet'
	const baseOffset = split === 'train' ? 200_000 : 400_000
	return Object.freeze({
		split,
		layout,
		domain,
		kind,
		cell,
		tier: 'short',
		index: baseOffset + globalIndex,
		spin: globalIndex,
		polarity,
		span: 'adjacent',
	})
}

function normalizeScratchComparisonText(text: string): string {
	return text.normalize('NFKC').toLowerCase().trim().replace(/\s+/gu, ' ')
}

function extractScratchLeakageDocuments(texts: readonly string[]): readonly string[] {
	const extracted: string[] = []
	for (const text of texts) {
		const doc1Marker = '\nDocument 1: '
		const doc2Marker = '\nDocument 2: '
		const doc1Pos = text.indexOf(doc1Marker)
		const doc2Pos = doc1Pos >= 0 ? text.indexOf(doc2Marker, doc1Pos + doc1Marker.length) : -1
		const recordPos = text.lastIndexOf(SCRATCH_RECORD_MARKER)
		if (doc1Pos >= 0 && doc2Pos > doc1Pos && recordPos > doc2Pos) {
			extracted.push(
				text.slice(doc1Pos + doc1Marker.length, doc2Pos),
				text.slice(doc2Pos + doc2Marker.length, recordPos),
			)
		} else {
			extracted.push(text)
		}
	}
	return Object.freeze(extracted)
}

function countNormalizedExactCollisions(
	trainTexts: readonly string[],
	targetTexts: readonly string[],
): number {
	const trainSet = new Set(trainTexts.map((text) => normalizeScratchComparisonText(text)))
	const state = { count: 0 }
	for (const text of targetTexts) {
		if (trainSet.has(normalizeScratchComparisonText(text))) {
			state.count += 1
		}
	}
	return state.count
}

function collectResultSerials(results: readonly RevisionLayoutPairResult[]): ReadonlySet<number> {
	const serials = new Set<number>()
	for (const entry of results) {
		serials.add(entry.gold.first.serial)
		if (entry.gold.first.reference !== undefined) {
			serials.add(entry.gold.first.reference)
		}
		if (entry.gold.second !== undefined) {
			serials.add(entry.gold.second.serial)
			if (entry.gold.second.reference !== undefined) {
				serials.add(entry.gold.second.reference)
			}
		}
	}
	return serials
}

/**
 * Builds the canonical sorted `(domain, field values)` key used for seen-slice subject disjointness checks.
 *
 * @param entry - Generated layout pair and gold judgment
 * @returns Canonical string key representing the pair's domain and subject values
 */
export function buildScratchSubjectKey(entry: RevisionLayoutPairResult): string {
	const entries = Object.keys(entry.gold.subject)
		.sort()
		.map((key) => [key, entry.gold.subject[key]] as const)
	return `${entry.pair.domain}:${JSON.stringify(entries)}`
}

/**
 * Renders a deterministic closed-schema plain-text training example from a `buildRevisionLayoutPair` result.
 *
 * @param entry - Generated layout pair and gold judgment
 * @returns Plain-text example ending with `Record:` JSON and `Verdict:` lines
 */
export function renderScratchPairExample(entry: RevisionLayoutPairResult): string {
	const domain = entry.pair.domain
	const abstain = entry.gold.verdict === 'abstain' || entry.gold.relation === 'ambiguous'
	const values: Record<string, number | string | boolean> = {}
	for (const [key, value] of Object.entries(entry.gold.subject)) {
		if (isFiniteNumber(value) || isString(value) || isBoolean(value)) {
			values[key] = value
		}
	}
	const reference = entry.gold.second?.reference ?? entry.gold.first.reference
	const goldRecord: RevisionRecord | undefined = abstain
		? undefined
		: Object.freeze({
				serial: entry.gold.second?.serial ?? entry.gold.first.serial,
				...(reference === undefined ? {} : { reference }),
				values: Object.freeze(values),
			})
	const json = renderRevisionWireJSON(domain, goldRecord, abstain)
	const header = [
		`Schema: ${REVISION_SCHEMA_HINTS[domain]}`,
		`Fields: ${formatRevisionDomainFields(domain)}`,
		`Document 1: ${entry.pair.first.text}`,
		`Document 2: ${entry.pair.second.text}`,
	].join('\n')
	return `${header}${SCRATCH_RECORD_MARKER}${json}${SCRATCH_VERDICT_MARKER}${entry.gold.verdict}`
}

/**
 * Splits a rendered scratch example on `SCRATCH_RECORD_MARKER` into prompt and supervised completion strings.
 *
 * @param rendered - Rendered plain-text training example
 * @returns Tuple `[prompt, completion]` where `prompt` ends with `SCRATCH_RECORD_MARKER`
 */
export function splitScratchExamplePromptCompletion(
	rendered: string,
): readonly [prompt: string, completion: string] {
	const markerIndex = rendered.lastIndexOf(SCRATCH_RECORD_MARKER)
	if (markerIndex < 0) {
		throw new InferError('Rendered scratch example does not contain SCRATCH_RECORD_MARKER.', {
			code: 'FORMAT',
		})
	}
	const splitAt = markerIndex + SCRATCH_RECORD_MARKER.length
	const prompt = rendered.slice(0, splitAt)
	const completion = rendered.slice(splitAt)
	if (prompt.length === 0 || completion.length === 0) {
		throw new InferError('Rendered scratch example prompt and completion must both be non-empty.', {
			code: 'FORMAT',
		})
	}
	return Object.freeze([prompt, completion] as const)
}

/**
 * Checks that `tokenizer.encode(prompt)` is an exact strict token-id prefix of `tokenizer.encode(prompt + completion)`.
 *
 * @param rendered - Rendered plain-text training example
 * @param tokenizer - Tokenizer under evaluation
 * @returns `true` when the prompt token sequence prefixes the full example cleanly
 */
export function checkScratchPromptBoundary(
	rendered: string,
	tokenizer: TokenizerInterface,
): boolean {
	const [prompt, completion] = splitScratchExamplePromptCompletion(rendered)
	const promptIds = tokenizer.encode(prompt)
	const fullIds = tokenizer.encode(`${prompt}${completion}`)
	if (promptIds.length === 0 || fullIds.length <= promptIds.length) {
		return false
	}
	for (let index = 0; index < promptIds.length; index += 1) {
		if (fullIds[index] !== promptIds[index]) {
			return false
		}
	}
	return true
}

/**
 * Audits distinct alphanumeric words, total word occurrences, and type/token ratio across `texts`.
 *
 * @param texts - Non-empty list of corpus strings
 * @returns Distinct word count, total word count, and type/token ratio
 */
export function auditScratchLexicon(texts: readonly string[]): ScratchLexiconAudit {
	if (texts.length === 0) {
		throw new InferError('Auditing scratch lexicon requires at least one text.', {
			code: 'ARGUMENT',
			context: { length: texts.length },
		})
	}
	const unique = new Set<string>()
	const stats = { total: 0 }
	for (let index = 0; index < texts.length; index += 1) {
		const text = texts[index]
		if (text === undefined) continue
		const words = text.toLowerCase().match(/[a-z0-9]+/gu) ?? []
		for (const word of words) {
			unique.add(word)
			stats.total += 1
		}
	}
	return Object.freeze({
		words: unique.size,
		total: stats.total,
		ratio: stats.total === 0 ? 0 : unique.size / stats.total,
	})
}

/**
 * Plans deterministic Tier-1 `short` `adjacent` layout pairs covering all five `EXTRACTION_DOMAINS`.
 *
 * @param split - Target shard split (`'train'` or `'dev'`)
 * @param count - Number of pair plans to emit
 * @param offset - Non-negative zero-based plan offset for sequential batches and disjoint serial bands
 * @returns Ordered immutable list of `RevisionLayoutPlan` descriptors
 */
export function buildScratchTier1Plans(
	split: ScratchSplit,
	count: number,
	offset = 0,
): readonly RevisionLayoutPlan[] {
	checkNonNegativeSafeInteger(count, 'count', 0)
	checkNonNegativeSafeInteger(offset, 'offset', 0)
	if (count === 0) {
		return Object.freeze([])
	}
	const plans: RevisionLayoutPlan[] = []
	for (let localIndex = 0; localIndex < count; localIndex += 1) {
		const globalIndex = offset + localIndex
		const isSeen = split === 'train' ? true : globalIndex % 2 === 0
		const sliceSeq = split === 'train' ? globalIndex : Math.floor(globalIndex / 2)
		plans.push(buildPlanCell(split, globalIndex, isSeen, sliceSeq))
	}
	return Object.freeze(plans)
}

/**
 * Generates deterministic Tier-1 layout pairs sequentially on an isolated PRNG stream.
 *
 * @param options - Split, pair count, reasoner bundle, and optional seed and offset
 * @returns Rendered pair texts, document pairs, examples, provenance rows, plans, and pair results
 */
export async function generateScratchTier1Examples(
	options: ScratchTier1GenerationOptions,
): Promise<ScratchTier1GenerationResult> {
	checkNonNegativeSafeInteger(options.count, 'count', 1)
	const offset = options.offset ?? 0
	checkNonNegativeSafeInteger(offset, 'offset', 0)
	const seed = options.seed ?? SCRATCH_TIER1_SEEDS[options.split]
	const random = seededRandom(seed)
	const narrator = buildRevisionFillerNarrator()
	const plans = buildScratchTier1Plans(options.split, options.count, offset)
	const texts: string[] = []
	const documents: string[] = []
	const examples: ScratchTier1Example[] = []
	const rows: ProvenanceRow[] = []
	const results: RevisionLayoutPairResult[] = []
	for (const plan of plans) {
		const result = await buildRevisionLayoutPair(
			plan,
			options.bundle.reason,
			options.bundle.definitions,
			narrator,
			random,
		)
		const text = renderScratchPairExample(result)
		const digest = await digestBytes(UTF8_ENCODER.encode(text))
		const provenance: RowProvenance = Object.freeze({
			source: `orkestrel-scratch-tier1-${options.split}-${result.pair.domain}`,
			licence: 'MIT',
			generator: 'orkestrel-scratch-tier1',
			date: SCRATCH_PROVENANCE_DATE,
			digest,
		})
		checkRowProvenance(provenance)
		const pairDocuments = Object.freeze([result.pair.first.text, result.pair.second.text])
		examples.push(Object.freeze({ text, documents: pairDocuments, provenance }))
		rows.push(
			Object.freeze({
				prompt: SCRATCH_SPECIALS.bos,
				completion: text,
				group: result.pair.id,
				label: result.gold.verdict,
				provenance,
			}),
		)
		texts.push(text)
		documents.push(...pairDocuments)
		results.push(result)
	}
	return Object.freeze({
		split: options.split,
		texts: Object.freeze(texts),
		documents: Object.freeze(documents),
		examples: Object.freeze(examples),
		rows: Object.freeze(rows),
		plans,
		results: Object.freeze(results),
	})
}

/**
 * Slices a packed `<|eos|>`-delimited token stream into contiguous piece-aligned windows of at most `context - 1` tokens.
 *
 * @param options - Texts, shard digest, context length, tokenizer, and strict round-trip toggle
 * @returns Contiguous non-overlapping `ScratchWindowSlice` entries
 */
export function sliceScratchWindows(
	options: ScratchWindowSliceOptions,
): readonly ScratchWindowSlice[] {
	if (options.texts.length === 0) {
		throw new InferError('Slicing scratch windows requires at least one non-empty text.', {
			code: 'ARGUMENT',
		})
	}
	checkNonNegativeSafeInteger(options.context, 'context', 2)
	const eosId = resolveScratchEosId(options.tokenizer)
	const strict = options.strict ?? true
	const windowLimit = options.context - 1
	const stream: number[] = []
	for (let index = 0; index < options.texts.length; index += 1) {
		const text = options.texts[index]
		if (text === undefined || text.length === 0) {
			throw new InferError(`Window source text at index ${index} must be non-empty.`, {
				code: 'ARGUMENT',
				context: { index },
			})
		}
		const encoded = options.tokenizer.encode(text)
		if (encoded.length === 0) {
			throw new InferError(`Window source text at index ${index} encoded to zero tokens.`, {
				code: 'ARGUMENT',
				context: { index },
			})
		}
		for (const tokenId of encoded) {
			stream.push(tokenId)
		}
		stream.push(eosId)
	}
	if (stream.length === 0) {
		throw new InferError('Tokenizing input texts yielded an empty token stream.', {
			code: 'ARGUMENT',
		})
	}
	const slices: ScratchWindowSlice[] = []
	const cursor = { offset: 0 }
	while (cursor.offset < stream.length) {
		const end = selectWindowCutEnd(stream, cursor.offset, windowLimit, options.tokenizer, strict)
		const tokenSlice = stream.slice(cursor.offset, end)
		const decoded = options.tokenizer.decode(tokenSlice)
		const window: ScratchWindow = Object.freeze({
			shard: options.shard,
			offset: cursor.offset,
			length: tokenSlice.length,
		})
		slices.push(
			Object.freeze({
				window,
				text: decoded,
				tokens: tokenSlice.length,
			}),
		)
		cursor.offset = end
	}
	if (slices.length === 0) {
		throw new InferError('Slicing token stream yielded zero windows.', { code: 'ARGUMENT' })
	}
	return Object.freeze(slices)
}

/**
 * Builds synchronized JSONL feed lines and `FinetuneRow` records with `<|bos|>` prepended per window.
 *
 * @param slices - Piece-aligned `ScratchWindowSlice` list
 * @param tokenizer - Tokenizer used to verify sequence lengths fit within `context`
 * @param context - Context window budget in tokens
 * @param provenance - Optional local provenance override verified with `checkRowProvenance`
 * @returns Dual JSONL lines, `FinetuneRow` entries, window descriptors, and total feed token count
 */
export function buildScratchFeedLines(
	slices: readonly ScratchWindowSlice[],
	tokenizer: TokenizerInterface,
	context: number,
	provenance?: RowProvenance,
): ScratchFeedBuildResult {
	if (slices.length === 0) {
		throw new InferError('Building scratch feed lines requires at least one window slice.', {
			code: 'ARGUMENT',
		})
	}
	checkNonNegativeSafeInteger(context, 'context', 2)
	if (provenance !== undefined) {
		checkRowProvenance(provenance)
	}
	const promptIds = tokenizer.encode(SCRATCH_SPECIALS.bos)
	if (promptIds.length === 0) {
		throw new InferError('BOS special token encoded to zero tokens.', { code: 'ARGUMENT' })
	}
	const cachedByKey = new Map<string, { readonly line: string; readonly fullCount: number }>()
	const lines: string[] = []
	const rows: FinetuneRow[] = []
	const windows: ScratchWindow[] = []
	const feedStats = { totalTokens: 0 }
	for (let index = 0; index < slices.length; index += 1) {
		const slice = slices[index]
		if (slice === undefined) continue
		const rowProvenance: RowProvenance =
			provenance ??
			Object.freeze({
				source: 'orkestrel-scratch-tier1',
				licence: 'MIT',
				generator: 'orkestrel-scratch-feed',
				date: SCRATCH_PROVENANCE_DATE,
				digest: slice.window.shard,
			})
		checkRowProvenance(rowProvenance)
		const cacheKey = `${slice.window.shard}:${slice.window.offset}:${slice.window.length}`
		const cached = cachedByKey.get(cacheKey)
		if (cached !== undefined) {
			lines.push(cached.line)
			rows.push(
				Object.freeze({
					prompt: SCRATCH_SPECIALS.bos,
					completion: slice.text,
					provenance: rowProvenance,
				}),
			)
			windows.push(slice.window)
			feedStats.totalTokens += cached.fullCount
			continue
		}
		const completionIds = tokenizer.encode(slice.text)
		if (completionIds.length === 0) {
			throw new InferError(`Window slice at index ${index} encoded to zero completion tokens.`, {
				code: 'ARGUMENT',
				context: { index },
			})
		}
		const fullText = `${SCRATCH_SPECIALS.bos}${slice.text}`
		const fullIds = tokenizer.encode(fullText)
		if (
			fullIds.length > context ||
			promptIds.length + completionIds.length > context ||
			fullIds.length !== promptIds.length + completionIds.length
		) {
			throw new InferError(
				`Window slice at index ${index} encodes to ${fullIds.length} tokens, exceeding context ${context}.`,
				{
					code: 'ARGUMENT',
					context: { index, tokens: fullIds.length, context },
				},
			)
		}
		const line = JSON.stringify({ text: fullText })
		cachedByKey.set(cacheKey, { line, fullCount: fullIds.length })
		lines.push(line)
		rows.push(
			Object.freeze({
				prompt: SCRATCH_SPECIALS.bos,
				completion: slice.text,
				provenance: rowProvenance,
			}),
		)
		windows.push(slice.window)
		feedStats.totalTokens += fullIds.length
	}
	return Object.freeze({
		lines: Object.freeze(lines),
		rows: Object.freeze(rows),
		windows: Object.freeze(windows),
		tokens: feedStats.totalTokens,
	})
}

/**
 * Enforces the two-regime leakage gate (`'unseen'` gates `[8, 13]` and `exact === 0`; `'seen'` gates `exact === 0`, serials, and subjects while recording `[8, 13]`).
 *
 * @param trainTexts - Training texts (rendered pair texts or raw documents)
 * @param targetTexts - Held-out slice texts to admit against `trainTexts`
 * @param slice - Leakage regime (`'unseen'` or `'seen'`)
 * @param options - Optional explicit document arrays and pair results for serial/subject disjointness checks
 * @returns Measured leakage audit summary for `slice`
 */
export function checkScratchShardLeakage(
	trainTexts: readonly string[],
	targetTexts: readonly string[],
	slice: ScratchSlice,
	options?: {
		readonly trainDocuments?: readonly string[]
		readonly targetDocuments?: readonly string[]
		readonly trainResults?: readonly RevisionLayoutPairResult[]
		readonly targetResults?: readonly RevisionLayoutPairResult[]
	},
): ScratchLeakageResult {
	if (trainTexts.length === 0 || targetTexts.length === 0) {
		throw new InferError('Leakage admission requires non-empty train and target text lists.', {
			code: 'ARGUMENT',
			context: { train: trainTexts.length, target: targetTexts.length },
		})
	}
	const trainWindowDocs = options?.trainDocuments ?? extractScratchLeakageDocuments(trainTexts)
	const targetWindowDocs = options?.targetDocuments ?? extractScratchLeakageDocuments(targetTexts)
	const renderedExact = countNormalizedExactCollisions(trainTexts, targetTexts)
	const documentExact = countNormalizedExactCollisions(trainWindowDocs, targetWindowDocs)
	const exact = Math.max(renderedExact, documentExact)
	if (slice === 'unseen') {
		const admission = admitCorpus({
			rows: [],
			texts: trainWindowDocs,
			splits: [{ name: 'unseen', texts: targetWindowDocs }],
			windows: [...SCRATCH_OVERLAP_WINDOWS],
		})
		const overlapEntry = admission.overlaps[0]
		const overlap8 = overlapEntry?.windows[SCRATCH_OVERLAP_WINDOWS[0]] ?? 0
		const overlap13 = overlapEntry?.windows[SCRATCH_OVERLAP_WINDOWS[1]] ?? 0
		const totalExact = Math.max(exact, overlapEntry?.exact ?? 0)
		if (!admission.clean || totalExact > 0 || overlap8 > 0 || overlap13 > 0) {
			throw new InferError(
				`Unseen leakage gate failed (exact=${totalExact}, overlap8=${overlap8}, overlap13=${overlap13}).`,
				{
					code: 'ARGUMENT',
					context: { slice, exact: totalExact, overlap8, overlap13 },
				},
			)
		}
		return Object.freeze({
			slice: 'unseen',
			clean: true,
			exact: 0,
			overlap8: 0,
			overlap13: 0,
		})
	}
	if (exact > 0) {
		throw new InferError(`Seen leakage gate failed on exact text collisions (${exact}).`, {
			code: 'ARGUMENT',
			context: { slice, exact },
		})
	}
	if (options?.trainResults !== undefined && options?.targetResults !== undefined) {
		const trainSerials = collectResultSerials(options.trainResults)
		for (const candidate of options.targetResults) {
			const candidateSerials = collectResultSerials([candidate])
			for (const serial of candidateSerials) {
				if (trainSerials.has(serial)) {
					throw new InferError(
						`Seen leakage gate failed: serial ${serial} in pair "${candidate.pair.id}" collides with train.`,
						{ code: 'ARGUMENT', context: { slice, pair: candidate.pair.id, serial } },
					)
				}
			}
		}
		const trainSubjects = new Set(
			options.trainResults.map((entry) => buildScratchSubjectKey(entry)),
		)
		for (const candidate of options.targetResults) {
			const key = buildScratchSubjectKey(candidate)
			if (trainSubjects.has(key)) {
				throw new InferError(
					`Seen leakage gate failed: subject key ${key} in pair "${candidate.pair.id}" collides with train.`,
					{ code: 'ARGUMENT', context: { slice, pair: candidate.pair.id } },
				)
			}
		}
	}
	const overlap8 = scanSealedOverlap(targetWindowDocs, trainWindowDocs, SCRATCH_OVERLAP_WINDOWS[0])
		.matches.length
	const overlap13 = scanSealedOverlap(targetWindowDocs, trainWindowDocs, SCRATCH_OVERLAP_WINDOWS[1])
		.matches.length
	return Object.freeze({
		slice: 'seen',
		clean: true,
		exact: 0,
		overlap8,
		overlap13,
	})
}

/**
 * Computes maximum window exposure count (`Math.ceil(manifestTokens / shardTokens)`) and refuses values exceeding `SCRATCH_EXPOSURE_LIMIT`.
 *
 * @param manifestTokens - Total token budget scheduled in the manifest
 * @param shardTokens - Unique tokens available in the underlying shard
 * @returns Integer exposure ceiling `<= SCRATCH_EXPOSURE_LIMIT`
 */
export function computeScratchMaxExposures(manifestTokens: number, shardTokens: number): number {
	checkNonNegativeSafeInteger(manifestTokens, 'manifestTokens', 1)
	checkNonNegativeSafeInteger(shardTokens, 'shardTokens', 1)
	const exposures = Math.ceil(manifestTokens / shardTokens)
	if (exposures > SCRATCH_EXPOSURE_LIMIT) {
		throw new InferError(
			`Manifest exposure ${exposures} (${manifestTokens} / ${shardTokens}) exceeds SCRATCH_EXPOSURE_LIMIT (${SCRATCH_EXPOSURE_LIMIT}).`,
			{
				code: 'ARGUMENT',
				context: { manifestTokens, shardTokens, exposures, limit: SCRATCH_EXPOSURE_LIMIT },
			},
		)
	}
	return exposures
}
