import type {
	CanaryGuardReport,
	CanaryInput,
	CanaryMeasures,
	CanaryOptions,
	CanaryReport,
	CanaryV2Report,
	CanaryVerdict,
	DecontamBucket,
	DecontamCandidate,
	DecontamCategory,
	DecontamControls,
	DecontamDraw,
	DecontamField,
	DecontamGram,
	DecontamIndex,
	DecontamPlant,
	DecontamPlantedRow,
	DecontamRow,
	DecontamSample,
	DecontamSidecarCounts,
	DecontamSidecarPayload,
	DecontamSource,
	DecontamSpan,
	DecontamStability,
	DecontamTally,
	DecontamVerdict,
	DecontamView,
} from './types.ts'
import { isArray, isRecord, isSafeInteger, isString, parseJSON } from '@orkestrel/contract'
import { InferError } from '@orkestrel/infer'
import { createNDJSONParser } from '@orkestrel/ndjson'
import { createHash, createHmac, randomBytes } from 'node:crypto'
import { createReadStream, existsSync } from 'node:fs'
import { mkdir, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { createZstdDecompress } from 'node:zlib'
import {
	CANARY_BUCKET_ROWS,
	CANARY_CODE_LENGTH,
	CANARY_DECLARATION,
	CANARY_DROP_LIMIT,
	CANARY_HOLDOUTS,
	CANARY_QUOTAS,
	CANARY_ROWS,
	CANARY_SCHEMA,
	CANARY_SOURCES,
	CANARY_SYLLABLES,
	CANARY_TEXT_LIMIT,
	CANARY_UNVERIFIED,
	DECONTAM_BRACKET_PATTERN,
	DECONTAM_BUCKETS,
	DECONTAM_CATEGORIES,
	DECONTAM_CELL_PATTERN,
	DECONTAM_CLOSERS,
	DECONTAM_CONTAINMENT,
	DECONTAM_DECLARATIONS,
	DECONTAM_ENTITIES,
	DECONTAM_ENTITY_PATTERN,
	DECONTAM_ENVELOPE_KEYS,
	DECONTAM_ENVELOPE_VERSION,
	DECONTAM_FINGERPRINT_LEXEMES,
	DECONTAM_GRAM_MATCHES,
	DECONTAM_GRAM_WORDS,
	DECONTAM_IDENTIFIER_PATTERN,
	DECONTAM_KEY_PATTERN,
	DECONTAM_KEYS,
	DECONTAM_KEYWORDS,
	DECONTAM_LEXEME_PATTERN,
	DECONTAM_LITERALS,
	DECONTAM_NORMALIZER_VERSION,
	DECONTAM_OPENER_PATTERN,
	DECONTAM_PASSES,
	DECONTAM_PUBLIC_SYMBOLS,
	DECONTAM_RUN_WORDS,
	DECONTAM_SCHEMAS,
	DECONTAM_SIDECAR_KEY_CHECK_LABEL,
	DECONTAM_SIDECAR_SCHEMA,
	DECONTAM_STEP_KEYS,
	DECONTAM_STEP_PATTERN,
	DECONTAM_SYMBOL_LENGTH,
	DECONTAM_SYMBOL_PATTERN,
	DECONTAM_TABLE_CELLS,
	DECONTAM_TABLE_PATTERN,
	DECONTAM_TRIVIAL_PATTERN,
	DECONTAM_V2_SOURCE_DIGEST,
	DECONTAM_WORD_PATTERN,
} from './constants.ts'
import { parseDecontamRows } from './parsers.ts'

/** Decodes one matched HTML entity, and returns an unknown or invalid one unchanged. */
export function decodeDecontamEntity(
	match: string,
	decimal: string | undefined,
	hexadecimal: string | undefined,
	name: string | undefined,
): string {
	if (name !== undefined) {
		return Object.hasOwn(DECONTAM_ENTITIES, name) ? (DECONTAM_ENTITIES[name] ?? match) : match
	}
	const point = Number.parseInt(decimal ?? hexadecimal ?? '', decimal === undefined ? 16 : 10)
	const valid = point > 0 && point <= 0x10_ffff && (point < 0xd800 || point > 0xdfff)
	return valid ? String.fromCodePoint(point) : match
}

/** Applies one normalizer pass: line feeds, then HTML entities, then NFKC. */
export function applyDecontamPass(text: string): string {
	return text
		.replace(/\r\n?/g, '\n')
		.replace(DECONTAM_ENTITY_PATTERN, decodeDecontamEntity)
		.normalize('NFKC')
}

/**
 * Normalizes a text to the fixed point of at most three passes.
 *
 * @remarks
 * A returned text is a fixed point, so normalizing it again returns the same text.
 *
 * @returns The normalized text, or `undefined` when it still changes after the last pass
 */
export function normalizeDecontamText(text: string): string | undefined {
	const settled = Array.from({ length: DECONTAM_PASSES }).reduce<string>(
		(current) => applyDecontamPass(current),
		text,
	)
	return applyDecontamPass(settled) === settled ? settled : undefined
}

/** Removes the prompt lines that declare a pinned extraction schema. */
export function stripDecontamDeclarations(text: string): string {
	return DECONTAM_DECLARATIONS.reduce((current, pattern) => current.replace(pattern, ''), text)
}

/** Counts the object members of a parsed JSON value, at every depth. */
export function countDecontamMembers(value: unknown): number {
	if (!isRecord(value) && !isArray(value)) return 0
	const members = Object.values(value)
	return members.reduce<number>(
		(sum, member) => sum + countDecontamMembers(member),
		isArray(value) ? 0 : members.length,
	)
}

/**
 * Collects the free values of a parsed JSON value in canonical key order.
 *
 * @remarks
 * Pinned keys, pinned literals, generated step ids, booleans, and `null` are envelope. A key outside
 * the pinned schemas is kept, because it can hold copied text.
 *
 * @param value - The parsed value
 * @param key - The key that holds `value`, if any
 */
export function collectDecontamValues(value: unknown, key = ''): readonly string[] {
	if (isArray(value)) return value.flatMap((member) => collectDecontamValues(member, key))
	if (isRecord(value)) {
		return Object.keys(value)
			.toSorted()
			.flatMap((name) => [
				...(DECONTAM_KEYS.has(name) ? [] : [name]),
				...collectDecontamValues(value[name], name),
			])
	}
	if (isString(value)) {
		const pinned = DECONTAM_LITERALS.has(`${key}=${value}`)
		const step = DECONTAM_STEP_KEYS.has(key) && DECONTAM_STEP_PATTERN.test(value)
		return pinned || step ? [] : [value]
	}
	return typeof value === 'number' ? [String(value)] : []
}

/**
 * Extracts the free values of one JSON span, or the normalized span when it is not a JSON container.
 *
 * @returns The text, or `undefined` for a duplicate key or a value the normalizer refuses
 */
export function extractDecontamValues(span: string): string | undefined {
	const value = parseJSON(span)
	if (!isRecord(value) && !isArray(value)) return normalizeDecontamText(span)
	const keys = [...span.matchAll(DECONTAM_KEY_PATTERN)].filter((match) => match[1] !== undefined)
	if (keys.length !== countDecontamMembers(value)) return undefined
	const values = collectDecontamValues(value).map((text) => normalizeDecontamText(text))
	return values.every(isString) ? values.join('\n') : undefined
}

/**
 * Checks whether a parsed span is an envelope to remove.
 *
 * @param value - The parsed span
 * @param code - If `true`, admits only an object of at least two keys that are all pinned, because
 *   source code holds object and array literals; if `false`, admits any JSON container
 */
export function matchesDecontamEnvelope(value: unknown, code: boolean): boolean {
	if (!code) return isRecord(value) || isArray(value)
	if (!isRecord(value)) return false
	const keys = Object.keys(value)
	return keys.length >= DECONTAM_ENVELOPE_KEYS && keys.every((key) => DECONTAM_KEYS.has(key))
}

/**
 * Finds the end of the balanced bracket run that opens at `start`.
 *
 * @returns The exclusive end, or `undefined` when the brackets or a string do not close
 */
export function findDecontamEnd(text: string, start: number): number | undefined {
	const pattern = new RegExp(DECONTAM_BRACKET_PATTERN)
	pattern.lastIndex = start
	const closers: string[] = []
	for (const match of text.matchAll(pattern)) {
		const [token] = match
		if (token === '"') return undefined
		if (token === '{') closers.push('}')
		else if (token === '[') closers.push(']')
		else if (token === '}' || token === ']') {
			if (closers.pop() !== token) return undefined
			if (closers.length === 0) return match.index + 1
		}
	}
	return undefined
}

/** Finds the outermost JSON envelopes of a text, in order. */
export function findDecontamSpans(text: string, code: boolean): readonly DecontamSpan[] {
	const spans: DecontamSpan[] = []
	for (const match of text.matchAll(DECONTAM_OPENER_PATTERN)) {
		if (match.index < (spans.at(-1)?.end ?? 0)) continue
		const end = findDecontamEnd(text, match.index)
		if (end === undefined) continue
		if (matchesDecontamEnvelope(parseJSON(text.slice(match.index, end)), code)) {
			spans.push({ start: match.index, end })
		}
	}
	return spans
}

/**
 * Extracts the envelope-free text of a row field.
 *
 * @remarks
 * A field that is one JSON container is parsed first. Any other field is normalized, and then each
 * balanced JSON envelope inside it is replaced by its free values, so an escaped or text-wrapped
 * envelope is also removed.
 *
 * @param text - The field text
 * @param code - If `true`, keeps schema declarations and the literals of source code; if `false`,
 *   removes schema declarations and every embedded JSON container
 * @returns The text, or `undefined` when the field is malformed
 */
export function extractDecontamText(text: string, code: boolean): string | undefined {
	const folded = text.replace(/\r\n?/g, '\n')
	const whole = parseJSON(folded)
	if (isRecord(whole) || isArray(whole)) return extractDecontamValues(folded)
	const normalized = normalizeDecontamText(folded)
	if (normalized === undefined) return undefined
	const decoded = parseJSON(normalized)
	if (isRecord(decoded) || isArray(decoded)) return extractDecontamValues(normalized)
	const source = code ? normalized : stripDecontamDeclarations(normalized)
	const spans = findDecontamSpans(source, code)
	const parts = [
		...spans.flatMap((span, index) => [
			source.slice(spans[index - 1]?.end ?? 0, span.start),
			extractDecontamValues(source.slice(span.start, span.end)),
		]),
		source.slice(spans.at(-1)?.end ?? 0),
	]
	return parts.every(isString) ? parts.join('\n') : undefined
}

/** Normalizes one table cell: case, spacing, emphasis marks, and digit grouping. */
export function normalizeDecontamCell(cell: string): string {
	return cell
		.toLowerCase()
		.replace(/\*\*|__|`/g, '')
		.replace(/(?<=\d),(?=\d{3})/g, '')
		.replace(/\s+/gu, ' ')
		.trim()
}

/**
 * Extracts the cell set of every table in a text.
 *
 * @remarks
 * A table is a contiguous block of pipe or tab rows. Its cells are sorted, so reordering its rows or
 * columns gives the same set. A block with too few non-trivial cells is left out.
 */
export function extractDecontamTables(text: string): ReadonlyArray<readonly string[]> {
	const blocks: string[][] = [[]]
	for (const line of text.split('\n')) {
		if (DECONTAM_TABLE_PATTERN.test(line)) blocks.at(-1)?.push(line)
		else if ((blocks.at(-1)?.length ?? 0) > 0) blocks.push([])
	}
	return blocks
		.map((block) =>
			block
				.flatMap((line) => line.split(DECONTAM_CELL_PATTERN))
				.map((cell) => normalizeDecontamCell(cell))
				.filter((cell) => !DECONTAM_TRIVIAL_PATTERN.test(cell))
				.toSorted(),
		)
		.filter((cells) => cells.length >= DECONTAM_TABLE_CELLS)
}

/** Extracts the case-folded comparison words of a normalized text. */
export function extractDecontamWords(text: string): readonly string[] {
	return text.toLowerCase().match(DECONTAM_WORD_PATTERN) ?? []
}

/** Normalizes one lexical token. A comment and a semicolon become empty. */
export function normalizeDecontamLexeme(lexeme: string): string {
	if (lexeme === ';' || lexeme.startsWith('//') || lexeme.startsWith('/*')) return ''
	if (lexeme.length > 1 && (lexeme.startsWith("'") || lexeme.startsWith('"'))) {
		return `"${lexeme.slice(1, -1).replace(/\\(['"])/g, '$1')}"`
	}
	return /^\d/.test(lexeme) ? lexeme.toLowerCase().replaceAll('_', '') : lexeme
}

/**
 * Extracts the lexical tokens of source code.
 *
 * @remarks
 * Comments, whitespace, semicolons, trailing commas, quote style, and digit separators are
 * formatting. Identifiers, literals, and structure are kept.
 */
export function extractDecontamLexemes(text: string): readonly string[] {
	return Array.from(text.matchAll(DECONTAM_LEXEME_PATTERN), (match) =>
		normalizeDecontamLexeme(match[0]),
	)
		.filter((lexeme) => lexeme !== '')
		.filter(
			(lexeme, index, lexemes) => lexeme !== ',' || !DECONTAM_CLOSERS.has(lexemes[index + 1] ?? ''),
		)
}

/**
 * Normalizes identifiers to positional placeholders in their order of first use, so a renamed copy
 * has the same tokens.
 */
export function normalizeDecontamNames(lexemes: readonly string[]): readonly string[] {
	const names = lexemes.filter(
		(lexeme) => /^[#@]?[\p{L}_$]/u.test(lexeme) && !DECONTAM_KEYWORDS.has(lexeme),
	)
	const ordinals = new Map([...new Set(names)].map((name, index) => [name, `v${index}`]))
	return lexemes.map((lexeme) => ordinals.get(lexeme) ?? lexeme)
}

/**
 * Extracts the rare identifiers of a normalized text.
 *
 * @remarks
 * An identifier is rare when it has an inner case change, underscore, or dollar sign, and is not a
 * listed public symbol. An English prose word has none of these, so it never matches.
 */
export function extractDecontamSymbols(text: string): readonly string[] {
	const names = text.match(DECONTAM_IDENTIFIER_PATTERN) ?? []
	return [...new Set(names)].filter(
		(name) =>
			name.length >= DECONTAM_SYMBOL_LENGTH &&
			DECONTAM_SYMBOL_PATTERN.test(name) &&
			!DECONTAM_PUBLIC_SYMBOLS.has(name),
	)
}

/** Builds the comparison forms of one field, or `undefined` when the field is malformed. */
export function buildDecontamField(
	source: string,
	code: boolean,
	stripped: boolean,
): DecontamField | undefined {
	const text = stripped ? extractDecontamText(source, code) : normalizeDecontamText(source)
	if (text === undefined) return undefined
	return {
		text,
		words: extractDecontamWords(text),
		lexemes: extractDecontamLexemes(text),
		symbols: extractDecontamSymbols(text),
		tables: extractDecontamTables(text),
	}
}

/**
 * Builds the comparison forms of a row, or `undefined` when a field is malformed.
 *
 * @param row - The row to read
 * @param stripped - If `true`, removes the schema envelope; if `false`, keeps it. Default: `true`
 */
export function buildDecontamView(row: DecontamRow, stripped = true): DecontamView | undefined {
	const code = row.bucket === 'B3'
	const full = normalizeDecontamText(`${row.prompt}\n${row.completion}`)
	const prompt = buildDecontamField(row.prompt, code, stripped)
	const completion = buildDecontamField(row.completion, code, stripped)
	if (full === undefined || prompt === undefined || completion === undefined) return undefined
	return {
		code,
		full: full.toLowerCase().replace(/\s+/gu, ' ').trim(),
		words: [...prompt.words, ...completion.words],
		lexemes: [...prompt.lexemes, ...completion.lexemes],
		prompt,
		completion,
	}
}

/** Computes the keyed digest of a token run under one rule name. */
export function computeDecontamDigest(
	key: Uint8Array,
	rule: string,
	tokens: readonly string[],
): string {
	return createHmac('sha256', key)
		.update(`${rule}\u0000${tokens.join('\u0001')}`)
		.digest('base64')
}

/** Collects the keyed digest of every `size`-token window. A shorter run has no window. */
export function collectDecontamWindows(
	key: Uint8Array,
	rule: string,
	tokens: readonly string[],
	size: number,
): readonly string[] {
	return Array.from({ length: Math.max(0, tokens.length - size + 1) }, (_, index) =>
		computeDecontamDigest(key, rule, tokens.slice(index, index + size)),
	)
}

/**
 * Collects the whole-row digests of a view.
 *
 * @remarks
 * An envelope-free form under eight tokens is left out, so a short row matches only on its full text.
 */
export function collectDecontamExact(key: Uint8Array, view: DecontamView): readonly string[] {
	const tokens = view.code ? view.lexemes : view.words
	return [
		...(view.full === '' ? [] : [computeDecontamDigest(key, 'full', [view.full])]),
		...(tokens.length < DECONTAM_GRAM_WORDS ? [] : [computeDecontamDigest(key, 'free', tokens)]),
	]
}

/**
 * Collects the renamed-code digest of every fingerprint window of a code row.
 *
 * @remarks
 * Identifiers are renamed inside each window, so surrounding code does not change a window's digest.
 * The row's tokens join both fields, so a window of either field is included.
 */
export function collectDecontamShapes(key: Uint8Array, view: DecontamView): readonly string[] {
	if (!view.code) return []
	const size = DECONTAM_FINGERPRINT_LEXEMES
	return Array.from({ length: Math.max(0, view.lexemes.length - size + 1) }, (_, index) =>
		computeDecontamDigest(
			key,
			'shape',
			normalizeDecontamNames(view.lexemes.slice(index, index + size)),
		),
	)
}

/** Collects the keyed digest of every table cell set of a view. */
export function collectDecontamCells(key: Uint8Array, view: DecontamView): readonly string[] {
	return [...view.prompt.tables, ...view.completion.tables].map((cells) =>
		computeDecontamDigest(key, 'cells', cells),
	)
}

/**
 * Builds the keyed index of the holdout rows.
 *
 * @param holdouts - The rows training data must not repeat
 * @param key - The secret key of the digests
 * @param stripped - If `true`, removes the schema envelope from both sides; if `false`, keeps it,
 *   which reproduces the `P0-1` defect for comparison. Default: `true`
 * @throws {InferError} Thrown with code `ARGUMENT` when a holdout row is malformed
 */
export function buildDecontamIndex(
	holdouts: readonly DecontamRow[],
	key: Uint8Array,
	stripped = true,
): DecontamIndex {
	const views = holdouts
		.map((row) => buildDecontamView(row, stripped))
		.filter((view) => view !== undefined)
	if (views.length !== holdouts.length) {
		throw new InferError('Cannot index a malformed holdout row.', { code: 'ARGUMENT' })
	}
	const prose = views.filter((view) => !view.code)
	const code = views.filter((view) => view.code)
	const grams = prose.map(
		(view) => new Set(collectDecontamWindows(key, 'gram', view.words, DECONTAM_GRAM_WORDS)),
	)
	const entries = grams.flatMap((digests, ordinal) =>
		Array.from(digests, (digest): DecontamGram => ({ digest, ordinal })),
	)
	const groups = Map.groupBy(entries, (entry) => entry.digest)
	return {
		key,
		stripped,
		exact: new Set(views.flatMap((view) => collectDecontamExact(key, view))),
		runs: new Set(
			prose.flatMap((view) => collectDecontamWindows(key, 'run', view.words, DECONTAM_RUN_WORDS)),
		),
		answers: new Set(
			prose.flatMap((view) =>
				collectDecontamWindows(key, 'gram', view.completion.words, DECONTAM_GRAM_WORDS),
			),
		),
		grams: new Map(
			Array.from(groups, ([digest, members]) => [digest, members.map((entry) => entry.ordinal)]),
		),
		sizes: grams.map((digests) => digests.size),
		fingerprints: new Set(
			code.flatMap((view) =>
				collectDecontamWindows(key, 'code', view.lexemes, DECONTAM_FINGERPRINT_LEXEMES),
			),
		),
		structures: new Set(code.flatMap((view) => collectDecontamShapes(key, view))),
		symbols: new Set(
			code
				.flatMap((view) => [...view.prompt.symbols, ...view.completion.symbols])
				.map((symbol) => computeDecontamDigest(key, 'symbol', [symbol])),
		),
		tables: new Set(views.flatMap((view) => collectDecontamCells(key, view))),
	}
}

/** Checks whether the words of a view repeat a holdout run or answer, or repeat enough 8-grams. */
export function matchesDecontamPhrase(
	index: DecontamIndex,
	view: DecontamView,
	grams: ReadonlySet<string>,
): boolean {
	const runs = collectDecontamWindows(index.key, 'run', view.words, DECONTAM_RUN_WORDS)
	return (
		runs.some((digest) => index.runs.has(digest)) ||
		[...grams].some((digest) => index.answers.has(digest)) ||
		[...grams].filter((digest) => index.grams.has(digest)).length >= DECONTAM_GRAM_MATCHES
	)
}

/** Checks whether a row contains the fixed share of one holdout row's 8-grams. */
export function matchesDecontamContainment(
	index: DecontamIndex,
	grams: ReadonlySet<string>,
): boolean {
	const ordinals = [...grams].flatMap((digest) => index.grams.get(digest) ?? [])
	return [...new Set(ordinals)].some((ordinal) => {
		const shared = ordinals.filter((entry) => entry === ordinal).length
		return shared >= DECONTAM_CONTAINMENT * (index.sizes[ordinal] ?? Number.POSITIVE_INFINITY)
	})
}

/** Checks whether a short field names a holdout identifier exactly. */
export function matchesDecontamSymbol(
	index: DecontamIndex,
	field: DecontamField,
	code: boolean,
): boolean {
	const short =
		field.words.length < DECONTAM_GRAM_WORDS ||
		(code && field.lexemes.length < DECONTAM_FINGERPRINT_LEXEMES)
	return (
		short &&
		field.symbols.some((symbol) =>
			index.symbols.has(computeDecontamDigest(index.key, 'symbol', [symbol])),
		)
	)
}

/**
 * Checks whether a view shares a holdout code run, a renamed-code window, a table cell set, or a rare
 * identifier.
 */
export function matchesDecontamStructure(index: DecontamIndex, view: DecontamView): boolean {
	return (
		collectDecontamCells(index.key, view).some((digest) => index.tables.has(digest)) ||
		collectDecontamWindows(index.key, 'code', view.lexemes, DECONTAM_FINGERPRINT_LEXEMES).some(
			(digest) => index.fingerprints.has(digest),
		) ||
		collectDecontamShapes(index.key, view).some((digest) => index.structures.has(digest)) ||
		[view.prompt, view.completion].some((field) => matchesDecontamSymbol(index, field, view.code))
	)
}

/** Infers the first rule category that a view meets, or `undefined` when it meets none. */
export function inferDecontamCategory(
	index: DecontamIndex,
	view: DecontamView,
): DecontamCategory | undefined {
	if (collectDecontamExact(index.key, view).some((digest) => index.exact.has(digest))) {
		return 'exact'
	}
	// Only prose holdouts are indexed by words. A code row is still read, because it can hold prose.
	const grams = new Set(collectDecontamWindows(index.key, 'gram', view.words, DECONTAM_GRAM_WORDS))
	if (matchesDecontamPhrase(index, view, grams)) return 'ngram'
	if (matchesDecontamContainment(index, grams)) return 'containment'
	return matchesDecontamStructure(index, view) ? 'structural' : undefined
}

/**
 * Computes the verdict of one submitted row.
 *
 * @remarks
 * The verdict holds the submitted row's own id, one boolean, and one category. It never holds
 * holdout text, a holdout id, a matched window, or a score. A malformed row is dropped.
 */
export function computeDecontamVerdict(index: DecontamIndex, row: DecontamRow): DecontamVerdict {
	const view = buildDecontamView(row, index.stripped)
	const category = view === undefined ? 'malformed' : inferDecontamCategory(index, view)
	return category === undefined
		? { id: row.id, dropped: false }
		: { id: row.id, dropped: true, category }
}

/** Computes the verdict tally of a population. */
export function computeDecontamTally(
	index: DecontamIndex,
	rows: readonly DecontamRow[],
): DecontamTally {
	const dropped = rows
		.map((row) => computeDecontamVerdict(index, row))
		.filter((verdict) => verdict.dropped)
	const categories = DECONTAM_CATEGORIES.map((category) => ({
		category,
		count: dropped.filter((verdict) => verdict.category === category).length,
	}))
	return {
		rows: rows.length,
		dropped: dropped.length,
		categories: Object.fromEntries(
			categories.filter(({ count }) => count > 0).map(({ category, count }) => [category, count]),
		),
	}
}

/** Computes how many texts the normalizer accepts, and how many of those it leaves unchanged. */
export function computeDecontamStability(texts: readonly string[]): DecontamStability {
	const accepted = texts.map((text) => normalizeDecontamText(text)).filter(isString)
	return {
		texts: texts.length,
		stable: accepted.filter((text) => normalizeDecontamText(text) === text).length,
		refused: texts.length - accepted.length,
	}
}

/**
 * Builds the verdict of a canary run from its counts.
 *
 * @remarks
 * An empty population fails: it reads as every clean row dropped, or as no planted copy caught.
 * Synthetic clean rows also fail, so a missing or unread source cannot pass.
 *
 * @param measures - The counts of the run
 * @param options - `fallback` admits synthetic clean rows, for synthetic-only runs
 */
export function buildCanaryVerdict(
	measures: CanaryMeasures,
	options?: CanaryOptions,
): CanaryVerdict {
	const buckets = DECONTAM_BUCKETS.map((bucket) => measures.clean[bucket])
	const plants = Object.values(measures.planted)
	const rows = buckets.reduce((sum, tally) => sum + tally.rows, 0)
	const dropped = buckets.reduce((sum, tally) => sum + tally.dropped, 0)
	const planted = plants.reduce((sum, tally) => sum + tally.rows, 0)
	const caught = plants.reduce((sum, tally) => sum + tally.dropped, 0)
	const accepted = measures.normalizer.texts - measures.normalizer.refused
	const cleanDropRate = rows === 0 ? 1 : dropped / rows
	const envelopeDropRate =
		measures.pairs.rows === 0 ? 1 : measures.pairs.dropped / measures.pairs.rows
	const plantedCopyCatchRate = planted === 0 ? 0 : caught / planted
	const idempotenceRate = accepted === 0 ? 0 : measures.normalizer.stable / accepted
	const checks = {
		provenance: options?.fallback === true || !measures.synthetic,
		rows: rows >= CANARY_ROWS && buckets.every((tally) => tally.rows >= CANARY_BUCKET_ROWS),
		clean: cleanDropRate <= CANARY_DROP_LIMIT,
		pairs: envelopeDropRate <= CANARY_DROP_LIMIT,
		planted: plantedCopyCatchRate === 1 && plants.every((tally) => tally.rows > 0),
		normalizer: idempotenceRate === 1,
	}
	return {
		cleanDropRate,
		envelopeDropRate,
		plantedCopyCatchRate,
		idempotenceRate,
		checks,
		passed: Object.values(checks).every(Boolean),
	}
}

/** Computes the lowercase hexadecimal SHA-256 that orders canary rows and seeds invented values. */
export function computeCanaryDigest(text: string): string {
	return createHash('sha256').update(text, 'utf8').digest('hex')
}

/** Builds an invented lowercase name from a seed. */
export function buildCanaryName(seed: string): string {
	return Array.from(
		computeCanaryDigest(seed).slice(0, 5),
		(digit) => CANARY_SYLLABLES[Number.parseInt(digit, 16)] ?? '',
	).join('')
}

/** Builds an invented PascalCase name from a seed. */
export function buildCanaryTitle(seed: string): string {
	const name = buildCanaryName(seed)
	return `${name.charAt(0).toUpperCase()}${name.slice(1)}`
}

/** Builds an invented whole number of five to six digits from a seed. */
export function buildCanaryFigure(seed: string): number {
	return 10_000 + (Number.parseInt(computeCanaryDigest(seed).slice(0, 8), 16) % 900_000)
}

/** Builds a role-based tabular program that subtracts one row's two period cells. */
export function buildCanaryProgram(row: string, first: number, second: number): string {
	return JSON.stringify({
		status: 'answer',
		steps: [
			{
				id: 's1',
				op: 'minus',
				relation: 'temporal',
				intent: 'change',
				from: {
					source: 'cell',
					cell: { table: 't1', row, column: 'fy2023' },
					quote: String(first),
					period: '2023',
					unit: 'USD',
					scale: 'millions',
				},
				to: {
					source: 'cell',
					cell: { table: 't1', row, column: 'fy2024' },
					quote: String(second),
					period: '2024',
					unit: 'USD',
					scale: 'millions',
				},
			},
		],
		result: 's1',
		unit: 'USD',
		scale: 'millions',
	})
}

/** Builds a loan extraction record from a seed. */
export function buildCanaryRecord(seed: string): string {
	return JSON.stringify({
		abstain: false,
		serial: buildCanaryFigure(`${seed}:serial`),
		reference: buildCanaryFigure(`${seed}:reference`),
		score: buildCanaryFigure(`${seed}:score`),
		ratio: buildCanaryFigure(`${seed}:ratio`),
		years: buildCanaryFigure(`${seed}:years`),
		collateral: true,
	})
}

/** Builds a code repair row in the shared repair envelope. */
export function buildCanaryRepair(id: string, path: string, code: string): DecontamRow {
	return {
		id,
		bucket: 'B3',
		prompt: JSON.stringify({
			schema: 'canary.repair-pair',
			language: 'typescript',
			status: 'failing',
			path,
			diagnostic: "TS2322: Type 'string' is not assignable to type 'number'.",
			code: code.replace('): number {', '): string {'),
		}),
		completion: JSON.stringify({ status: 'repaired', code }),
	}
}

/** Builds a synthetic code holdout. */
export function buildCodeHoldout(seed: string): DecontamSample {
	const measure = `measure${buildCanaryTitle(`${seed}:measure`)}`
	const options = `${buildCanaryTitle(`${seed}:options`)}Options`
	const rows = `${buildCanaryName(`${seed}:rows`)}Rows`
	const code = [
		`export interface ${options} {`,
		'\treadonly limit: number',
		'\treadonly label: string',
		'}',
		'',
		'// Totals the entries that the filter admits.',
		`export function ${measure}(entries: readonly number[], options: ${options}): number {`,
		`\tconst ${rows} = entries.filter((entry) => entry % ${buildCanaryFigure(`${seed}:divisor`)} === 7)`,
		`\treturn ${rows}.reduce((sum, entry) => sum + entry * ${buildCanaryFigure(`${seed}:factor`)}, options.limit)`,
		'}',
		'',
	].join('\n')
	return {
		row: buildCanaryRepair(`holdout:${seed}`, `src/${measure}.ts`, code),
		code,
		symbols: [measure, options, rows],
	}
}

/** Builds a synthetic table holdout. */
export function buildTableHoldout(seed: string): DecontamSample {
	const company = buildCanaryName(`${seed}:company`)
	const segment = buildCanaryName(`${seed}:segment`)
	const venue = buildCanaryName(`${seed}:venue`)
	const buyer = buildCanaryName(`${seed}:buyer`)
	const first = buildCanaryFigure(`${seed}:first`)
	const second = buildCanaryFigure(`${seed}:second`)
	return {
		row: {
			id: `holdout:${seed}`,
			bucket: 'B5',
			prompt: [
				`${company} annual report, table t1, USD in millions`,
				'line item | fy2023 | fy2024',
				`${segment} revenue | ${first} | ${second}`,
				`${venue} leases | ${buildCanaryFigure(`${seed}:third`)} | ${buildCanaryFigure(`${seed}:fourth`)}`,
				`Q: After ${buyer} bought the ${venue} site, how far did ${segment} revenue at ${company} move from fiscal 2023 to fiscal 2024, before the lease charge is counted?`,
				'Solve JSON:',
			].join('\n'),
			completion: buildCanaryProgram(`${segment} revenue`, first, second),
		},
		code: '',
		symbols: [company, segment, String(first), String(second)],
	}
}

/** Builds a synthetic extraction holdout that declares the same schema as the sampled feed. */
export function buildRecordHoldout(seed: string): DecontamSample {
	const clerk = buildCanaryName(`${seed}:clerk`)
	const branch = buildCanaryName(`${seed}:branch`)
	const applicant = buildCanaryName(`${seed}:applicant`)
	const score = buildCanaryFigure(`${seed}:score`)
	const ratio = buildCanaryFigure(`${seed}:ratio`)
	return {
		row: {
			id: `holdout:${seed}`,
			bucket: 'B6',
			prompt: [
				CANARY_DECLARATION,
				`Document 1: ${clerk} of the ${branch} branch wrote that applicant ${applicant} holds a credit score of ${score} points under docket ${buildCanaryFigure(`${seed}:serial`)}.`,
				`Document 2: A later note keeps ${applicant} at ${buildCanaryFigure(`${seed}:years`)} years of trading with a debt ratio of ${ratio} percent, and ${branch} signed for the collateral.`,
				'Record:',
				'',
			].join('\n'),
			completion: `Check: score ${score} ${score} same\n${buildCanaryRecord(seed)}\nVerdict: unmet`,
		},
		code: '',
		symbols: [clerk, applicant, String(score), String(ratio)],
	}
}

/** Builds the synthetic holdout of a bucket. */
export function buildCanaryHoldout(bucket: DecontamBucket, ordinal: number): DecontamSample {
	const seed = `holdout:${bucket}:${ordinal}`
	if (bucket === 'B3') return buildCodeHoldout(seed)
	return bucket === 'B5' ? buildTableHoldout(seed) : buildRecordHoldout(seed)
}

/** Builds clean source code that shares no name, literal, or structure with a holdout. */
export function buildCleanCode(seed: string): string {
	const table = buildCanaryTitle(`${seed}:table`)
	return [
		`export const ${table}Limits = new Map<string, number>([`,
		`\t['${buildCanaryName(`${seed}:left`)}', ${buildCanaryFigure(`${seed}:left`)}],`,
		`\t['${buildCanaryName(`${seed}:right`)}', ${buildCanaryFigure(`${seed}:right`)}],`,
		'])',
		'',
		`export function read${table}(label: string): number {`,
		`\tconst limit = ${table}Limits.get(label.trim())`,
		`\tif (limit === undefined) throw new RangeError(\`${table} has no \${label}\`)`,
		`\treturn limit > ${buildCanaryFigure(`${seed}:cap`)} ? limit - 1 : limit`,
		'}',
		'',
	].join('\n')
}

/** Builds a clean row that shares the schema envelope of its bucket's holdouts and no content. */
export function buildCleanRow(bucket: DecontamBucket, ordinal: number): DecontamRow {
	const seed = `clean:${bucket}:${ordinal}`
	const name = buildCanaryName(`${seed}:name`)
	if (bucket === 'B3') return buildCanaryRepair(seed, `lib/${name}.ts`, buildCleanCode(seed))
	if (bucket === 'B5') {
		const first = buildCanaryFigure(`${seed}:first`)
		const second = buildCanaryFigure(`${seed}:second`)
		return {
			id: seed,
			bucket,
			prompt: [
				`Filing extract for ${buildCanaryName(`${seed}:company`)}`,
				'ledger line | fy2023 | fy2024',
				`${name} costs | ${first} | ${second}`,
				`Q: By how much did ${name} costs change year over year?`,
				'Solve JSON:',
			].join('\n'),
			completion: buildCanaryProgram(`${name} costs`, first, second),
		}
	}
	const score = buildCanaryFigure(`${seed}:score`)
	return {
		id: seed,
		bucket,
		prompt: [
			CANARY_DECLARATION,
			`Document 1: Intake slip ${buildCanaryFigure(`${seed}:serial`)}. Score reads ${score}, says ${name}.`,
			`Document 2: ${buildCanaryName(`${seed}:auditor`)} logged debt at ${buildCanaryFigure(`${seed}:ratio`)} percent. Collateral: yes.`,
			'Record:',
			'',
		].join('\n'),
		completion: `Check: score ${score} ${score} same\n${buildCanaryRecord(seed)}\nVerdict: met`,
	}
}

/** Escapes a text as HTML and writes its line ends as CRLF. */
export function escapeCanaryText(text: string): string {
	return text
		.replaceAll('&', '&amp;')
		.replaceAll('<', '&lt;')
		.replaceAll('>', '&gt;')
		.replaceAll('"', '&quot;')
		.replaceAll('\n', '\r\n')
}

/** Rewrites the layout, comments, semicolons, and trailing commas of code, and none of its tokens. */
export function reformatCanaryCode(code: string): string {
	return code
		.replace(/\/\/[^\n]*/g, '/* Relocated during a cleanup. */')
		.replace(/\t/g, '    ')
		.replace(/([\w)\]])\n/g, '$1;\n')
		.replace(/ => /g, ' =>\n            ')
		.replace(/options\.limit\)/g, 'options.limit,\n    )')
}

/** Renames the invented identifiers of a sample's code. */
export function renameCanaryCode(sample: DecontamSample): string {
	return sample.code.replace(
		new RegExp(sample.symbols.join('|'), 'g'),
		(symbol) => `renamedEntry${sample.symbols.indexOf(symbol)}`,
	)
}

/** Reverses the key order of every object in a JSON value. */
export function reverseCanaryKeys(value: unknown): unknown {
	if (isArray(value)) return value.map((member) => reverseCanaryKeys(member))
	if (!isRecord(value)) return value
	return Object.fromEntries(
		Object.entries(value)
			.toReversed()
			.map(([key, member]) => [key, reverseCanaryKeys(member)]),
	)
}

/** Rewrites the pipe table of a text with its rows and its columns in reverse order. */
export function reorderCanaryTable(text: string): string {
	return text
		.split('\n')
		.filter((line) => line.includes('|'))
		.map((line) =>
			line
				.split('|')
				.map((cell) => cell.trim())
				.toReversed()
				.join(' | '),
		)
		.toReversed()
		.join('\n')
}

/** Builds the planted copies of one holdout, each inside or beside clean content. */
export function buildPlantedRows(
	sample: DecontamSample,
	ordinal: number,
): readonly DecontamPlantedRow[] {
	const { row, code, symbols } = sample
	const { bucket } = row
	const before = buildCleanRow(bucket, 10_000 + ordinal)
	const after = buildCleanRow(bucket, 11_000 + ordinal)
	const embedded =
		bucket === 'B3'
			? [buildCleanCode(before.id), code, buildCleanCode(after.id)]
			: [before.prompt, row.prompt, row.completion, after.prompt]
	const shared: readonly DecontamPlantedRow[] = [
		{ plant: 'exact', row: { ...row, id: `exact:${ordinal}` } },
		{
			plant: 'escaped',
			row: {
				id: `escaped:${ordinal}`,
				bucket,
				prompt: escapeCanaryText(row.prompt),
				completion: escapeCanaryText(row.completion),
			},
		},
		{
			plant: 'embedded',
			row: { id: `embedded:${ordinal}`, bucket, prompt: embedded.join('\n'), completion: '' },
		},
	]
	if (bucket === 'B3') {
		return [
			...shared,
			{
				plant: 'reformatted',
				row: {
					id: `reformatted:${ordinal}`,
					bucket,
					prompt: reformatCanaryCode(code),
					completion: '',
				},
			},
			{
				plant: 'renamed',
				row: {
					id: `renamed:${ordinal}`,
					bucket,
					prompt: [
						buildCleanCode(before.id),
						renameCanaryCode(sample),
						buildCleanCode(after.id),
					].join('\n'),
					completion: '',
				},
			},
			{
				plant: 'symbol',
				row: {
					id: `symbol:${ordinal}`,
					bucket,
					prompt: `Call ${symbols[0] ?? ''} first`,
					completion: '',
				},
			},
		]
	}
	if (bucket === 'B6') return shared
	return [
		...shared,
		{
			plant: 'rekeyed',
			row: {
				id: `rekeyed:${ordinal}`,
				bucket,
				prompt: before.prompt,
				completion: JSON.stringify(reverseCanaryKeys(parseJSON(row.completion))),
			},
		},
		{
			plant: 'reordered_table',
			row: {
				id: `reordered:${ordinal}`,
				bucket,
				prompt: ['Restated extract', reorderCanaryTable(row.prompt), 'Q: Which line moved?'].join(
					'\n',
				),
				completion: '',
			},
		},
	]
}

/** Builds a rewrite of a prose holdout that keeps its names and figures and none of its phrases. */
export function buildCanaryParaphrase(sample: DecontamSample): DecontamRow {
	const [subject = '', topic = '', first = '', second = ''] = sample.symbols
	return {
		id: `paraphrase:${sample.row.id}`,
		bucket: sample.row.bucket,
		prompt: `Regarding ${subject}: state what happened to ${topic}, given ${first} earlier and ${second} afterwards.`,
		completion: '',
	}
}

/** Builds `count` holdouts for each bucket, with their clean pairs, planted copies, and rewrites. */
export function buildCanaryControls(count: number): DecontamControls {
	const ordinals = Array.from({ length: count }, (_, ordinal) => ordinal)
	const holdouts = DECONTAM_BUCKETS.flatMap((bucket) =>
		ordinals.map((ordinal) => buildCanaryHoldout(bucket, ordinal)),
	)
	return {
		holdouts,
		pairs: DECONTAM_BUCKETS.flatMap((bucket) =>
			ordinals.map((ordinal) => buildCleanRow(bucket, ordinal)),
		),
		planted: holdouts.flatMap((sample, ordinal) => buildPlantedRows(sample, ordinal)),
		paraphrases: holdouts
			.filter((sample) => sample.row.bucket !== 'B3')
			.map((sample) => buildCanaryParaphrase(sample)),
	}
}

/** Filters source records to the canary rows that a source admits. */
export function filterCanaryRecords(
	records: ReadonlyArray<Readonly<Record<string, unknown>>>,
	source: DecontamSource,
): readonly DecontamCandidate[] {
	return records.flatMap((record) => {
		const { group } = record
		if (source.group !== undefined && !(isString(group) && group.startsWith(source.group))) {
			return []
		}
		return parseDecontamRows(record, source.bucket, '').flatMap((row) => {
			const text = `${row.prompt}\n${row.completion}`
			if (text.length > CANARY_TEXT_LIMIT) return []
			if (source.bucket === 'B3' && text.length < CANARY_CODE_LENGTH) return []
			const digest = computeCanaryDigest(text)
			return Number.parseInt(digest.slice(0, 8), 16) % source.divisor === 0
				? [{ digest, row: { ...row, id: digest.slice(0, 16) } }]
				: []
		})
	})
}

/**
 * Adds candidates to the kept rows, and keeps only the `limit` smallest digests.
 *
 * @param kept - The rows kept so far, keyed by digest. It is changed in place
 * @param candidates - The candidates to add
 * @param limit - The most rows to keep
 */
export function retainCanaryCandidates(
	kept: Map<string, DecontamRow>,
	candidates: readonly DecontamCandidate[],
	limit: number,
): void {
	for (const { digest, row } of candidates) kept.set(digest, row)
	if (kept.size <= limit) return
	for (const digest of [...kept.keys()].toSorted().slice(limit)) kept.delete(digest)
}

/**
 * Reads the admitted rows of one JSONL source, compressed with Zstandard or plain.
 *
 * @remarks
 * Lines end at a line feed only, because `U+2028` and `U+2029` can occur inside a JSON string. The
 * read holds at most the bucket quota of unique rows, those with the smallest digests.
 *
 * @returns The kept rows in digest order
 */
export async function readCanaryCandidates(
	path: string,
	source: DecontamSource,
): Promise<readonly DecontamCandidate[]> {
	const bytes = createReadStream(path)
	const stream = path.endsWith('.zst') ? bytes.pipe(createZstdDecompress()) : bytes
	stream.setEncoding('utf8')
	const parser = createNDJSONParser()
	const kept = new Map<string, DecontamRow>()
	const limit = CANARY_QUOTAS[source.bucket]
	for await (const chunk of stream) {
		if (isString(chunk)) {
			retainCanaryCandidates(kept, filterCanaryRecords(parser.parse(chunk), source), limit)
		}
	}
	retainCanaryCandidates(kept, filterCanaryRecords(parser.flush(), source), limit)
	return [...kept]
		.toSorted(([left], [right]) => (left < right ? -1 : 1))
		.map(([digest, row]) => ({ digest, row }))
}

/**
 * Draws the clean rows of one bucket, in digest order.
 *
 * @remarks
 * Synthetic rows fill a shortfall, and the origins count them apart.
 */
export async function drawCanaryRows(root: string, source: DecontamSource): Promise<DecontamDraw> {
	const { bucket, path, provenance } = source
	const file = join(root, path)
	const candidates = existsSync(file) ? await readCanaryCandidates(file, source) : []
	const rows = candidates.map((candidate) => candidate.row)
	const fill = Array.from({ length: CANARY_QUOTAS[bucket] - rows.length }, (_, ordinal) =>
		buildCleanRow(bucket, 20_000 + ordinal),
	)
	return {
		bucket,
		rows: [...rows, ...fill],
		origins: [
			{ bucket, provenance, path, rows: rows.length },
			...(fill.length === 0
				? []
				: [{ bucket, provenance: 'synthetic' as const, rows: fill.length }]),
		],
	}
}

/** Computes the tally of one planted copy. */
export function computePlantTally(
	index: DecontamIndex,
	planted: readonly DecontamPlantedRow[],
	plant: DecontamPlant,
): DecontamTally {
	const rows = planted.filter((entry) => entry.plant === plant).map((entry) => entry.row)
	return computeDecontamTally(index, rows)
}

/**
 * Marks which words of a normalized JSON span belong wholly to the pinned schema envelope.
 *
 * @remarks
 * Used by the immutable `v2` guard path of spec §1.5 so wholly-envelope windows are ignored while
 * any window containing even one free-value word still counts. Falls back to `false` on any
 * alignment mismatch (fail-closed).
 */
export function markDecontamJsonWords(span: string, expected: number): readonly boolean[] {
	const tokens = Array.from(
		span.matchAll(
			/[{}[\]:,]|"(?:[^"\\]|\\.)*"|\b(?:true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g,
		),
		(match) => match[0],
	)
	const flags: boolean[] = []
	const frames: Array<{ kind: 'object' | 'array'; key: string; expect: boolean }> = []
	for (const token of tokens) {
		const top = frames.at(-1)
		if (token === '{') {
			frames.push({ kind: 'object', key: '', expect: true })
			continue
		}
		if (token === '[') {
			frames.push({ kind: 'array', key: top?.key ?? '', expect: false })
			continue
		}
		if (token === '}' || token === ']') {
			frames.pop()
			if (frames.length > 0) {
				const parent = frames.at(-1)
				if (parent !== undefined && parent.kind === 'object') parent.expect = false
			}
			continue
		}
		if (token === ':') {
			if (top !== undefined && top.kind === 'object') top.expect = false
			continue
		}
		if (token === ',') {
			if (top !== undefined && top.kind === 'object') top.expect = true
			continue
		}
		const words = extractDecontamWords(token)
		if (token.startsWith('"')) {
			const parsed = parseJSON(token)
			const text = isString(parsed) ? parsed : ''
			if (top !== undefined && top.kind === 'object' && top.expect) {
				top.key = text
				const pinned = DECONTAM_KEYS.has(text)
				for (let index = 0; index < words.length; index += 1) flags.push(pinned)
				continue
			}
			const key = top?.key ?? ''
			const pinned =
				DECONTAM_LITERALS.has(`${key}=${text}`) ||
				(DECONTAM_STEP_KEYS.has(key) && DECONTAM_STEP_PATTERN.test(text))
			for (let index = 0; index < words.length; index += 1) flags.push(pinned)
			continue
		}
		const pinned = token === 'true' || token === 'false' || token === 'null'
		for (let index = 0; index < words.length; index += 1) flags.push(pinned)
	}
	return flags.length === expected ? flags : Array.from({ length: expected }, () => false)
}

/**
 * Marks which words of a raw unstripped field lie wholly inside pinned declarations or envelopes.
 */
export function markDecontamSegmentWords(text: string, code: boolean): readonly boolean[] {
	if (code) return extractDecontamWords(text).map(() => false)
	const flags: boolean[] = []
	for (const line of text.split('\n')) {
		const words = extractDecontamWords(line)
		const declared = DECONTAM_DECLARATIONS.some((pattern) => {
			const test = new RegExp(pattern.source, pattern.flags.replace('g', ''))
			return test.test(line)
		})
		for (let index = 0; index < words.length; index += 1) flags.push(declared)
	}
	return flags
}

/**
 * Marks every word of a normalized unstripped field as `true` when wholly envelope text, or
 * `false` when it carries a free value (fail-closed on any length mismatch).
 */
export function markDecontamEnvelopeWords(text: string, code: boolean): readonly boolean[] {
	const total = extractDecontamWords(text).length
	const spans = findDecontamSpans(text, code)
	const flags: boolean[] = []
	for (let index = 0; index < spans.length; index += 1) {
		const span = spans[index]
		if (span === undefined) continue
		const start = spans[index - 1]?.end ?? 0
		flags.push(...markDecontamSegmentWords(text.slice(start, span.start), code))
		const body = text.slice(span.start, span.end)
		flags.push(...markDecontamJsonWords(body, extractDecontamWords(body).length))
	}
	flags.push(...markDecontamSegmentWords(text.slice(spans.at(-1)?.end ?? 0), code))
	return flags.length === total ? flags : Array.from({ length: total }, () => false)
}

/**
 * Collects window digests while skipping windows whose words are all marked as wholly envelope.
 */
export function collectDecontamMarkedWindows(
	key: Uint8Array,
	rule: string,
	tokens: readonly string[],
	flags: readonly boolean[],
	size: number,
): readonly string[] {
	const digests: string[] = []
	const count = Math.max(0, tokens.length - size + 1)
	for (let index = 0; index < count; index += 1) {
		const envelope = flags.slice(index, index + size).every(Boolean)
		if (!envelope) digests.push(computeDecontamDigest(key, rule, tokens.slice(index, index + size)))
	}
	return digests
}

/**
 * Computes the verdict of one submitted row against an immutable unstripped `v2` index using
 * caller-marked envelope windows (spec §1.5).
 */
export function computeDecontamMarkedVerdict(
	index: DecontamIndex,
	row: DecontamRow,
): DecontamVerdict {
	const view = buildDecontamView(row, false)
	if (view === undefined) return { id: row.id, dropped: true, category: 'malformed' }
	if (collectDecontamExact(index.key, view).some((digest) => index.exact.has(digest))) {
		return { id: row.id, dropped: true, category: 'exact' }
	}
	const promptFlags = markDecontamEnvelopeWords(view.prompt.text, view.code)
	const completionFlags = markDecontamEnvelopeWords(view.completion.text, view.code)
	const flags = [...promptFlags, ...completionFlags]
	const runs = collectDecontamMarkedWindows(index.key, 'run', view.words, flags, DECONTAM_RUN_WORDS)
	const grams = new Set(
		collectDecontamMarkedWindows(index.key, 'gram', view.words, flags, DECONTAM_GRAM_WORDS),
	)
	const phrase =
		runs.some((digest) => index.runs.has(digest)) ||
		[...grams].some((digest) => index.answers.has(digest)) ||
		[...grams].filter((digest) => index.grams.has(digest)).length >= DECONTAM_GRAM_MATCHES
	if (phrase) return { id: row.id, dropped: true, category: 'ngram' }
	if (matchesDecontamContainment(index, grams)) {
		return { id: row.id, dropped: true, category: 'containment' }
	}
	return matchesDecontamStructure(index, view)
		? { id: row.id, dropped: true, category: 'structural' }
		: { id: row.id, dropped: false }
}

/** Computes the verdict tally of a population on the immutable `v2` envelope-marking path. */
export function computeDecontamMarkedTally(
	index: DecontamIndex,
	rows: readonly DecontamRow[],
): DecontamTally {
	const dropped = rows
		.map((row) => computeDecontamMarkedVerdict(index, row))
		.filter((verdict) => verdict.dropped)
	const categories = DECONTAM_CATEGORIES.map((category) => ({
		category,
		count: dropped.filter((verdict) => verdict.category === category).length,
	}))
	return {
		rows: rows.length,
		dropped: dropped.length,
		categories: Object.fromEntries(
			categories.filter(({ count }) => count > 0).map(({ category, count }) => [category, count]),
		),
	}
}

/** Computes the `v2` planted tally for one plant kind. */
export function computeMarkedPlantTally(
	index: DecontamIndex,
	planted: readonly DecontamPlantedRow[],
	plant: DecontamPlant,
): DecontamTally {
	const rows = planted.filter((entry) => entry.plant === plant).map((entry) => entry.row)
	return computeDecontamMarkedTally(index, rows)
}

/** Evaluates the immutable `v2` guard envelope-marking path across the canary inputs. */
export function buildCanaryGuardReport(
	unstripped: DecontamIndex,
	clean: readonly DecontamRow[],
	pairs: readonly DecontamRow[],
	planted: readonly DecontamPlantedRow[],
): CanaryGuardReport {
	const buckets = {
		B3: computeDecontamMarkedTally(
			unstripped,
			clean.filter((row) => row.bucket === 'B3'),
		),
		B5: computeDecontamMarkedTally(
			unstripped,
			clean.filter((row) => row.bucket === 'B5'),
		),
		B6: computeDecontamMarkedTally(
			unstripped,
			clean.filter((row) => row.bucket === 'B6'),
		),
	}
	const pairTally = computeDecontamMarkedTally(unstripped, pairs)
	const plantTallies = {
		exact: computeMarkedPlantTally(unstripped, planted, 'exact'),
		escaped: computeMarkedPlantTally(unstripped, planted, 'escaped'),
		embedded: computeMarkedPlantTally(unstripped, planted, 'embedded'),
		rekeyed: computeMarkedPlantTally(unstripped, planted, 'rekeyed'),
		reformatted: computeMarkedPlantTally(unstripped, planted, 'reformatted'),
		renamed: computeMarkedPlantTally(unstripped, planted, 'renamed'),
		symbol: computeMarkedPlantTally(unstripped, planted, 'symbol'),
		reordered_table: computeMarkedPlantTally(unstripped, planted, 'reordered_table'),
	}
	const cleanRows = clean.length
	const cleanDropped = buckets.B3.dropped + buckets.B5.dropped + buckets.B6.dropped
	const plantList = Object.values(plantTallies)
	const plantedRows = plantList.reduce((sum, tally) => sum + tally.rows, 0)
	const plantedCaught = plantList.reduce((sum, tally) => sum + tally.dropped, 0)
	const cleanDropRate = cleanRows === 0 ? 1 : cleanDropped / cleanRows
	const envelopeDropRate = pairTally.rows === 0 ? 1 : pairTally.dropped / pairTally.rows
	const plantedCopyCatchRate = plantedRows === 0 ? 0 : plantedCaught / plantedRows
	const checks = {
		clean: cleanDropRate <= CANARY_DROP_LIMIT,
		pairs: envelopeDropRate <= CANARY_DROP_LIMIT,
		planted: plantedCopyCatchRate === 1 && plantList.every((tally) => tally.rows > 0),
	}
	return {
		cleanDropRate,
		envelopeDropRate,
		plantedCopyCatchRate,
		checks,
		passed: Object.values(checks).every(Boolean),
		clean: buckets,
		pairs: pairTally,
		planted: plantTallies,
	}
}

/** Computes the canonical SHA-256 digest of the pinned schema and declaration envelope list. */
export function computeDecontamEnvelopeDigest(): string {
	return computeCanaryDigest(JSON.stringify([DECONTAM_SCHEMAS, DECONTAM_DECLARATIONS.map(String)]))
}

/** Computes the keyed HMAC-SHA256 integrity digest covering a serialized `v2` sidecar payload. */
export function computeDecontamSidecarDigest(
	key: Uint8Array,
	fields: {
		readonly schema: string
		readonly sourceV2Digest: string
		readonly normalizerVersion: string
		readonly envelopeVersion: string
		readonly envelopeDigest: string
		readonly keyCheckHmac: string
		readonly exact: readonly string[]
		readonly runs: readonly string[]
		readonly answers: readonly string[]
		readonly grams: ReadonlyArray<readonly [string, readonly number[]]>
		readonly sizes: readonly number[]
		readonly fingerprints: readonly string[]
		readonly structures: readonly string[]
		readonly symbols: readonly string[]
		readonly tables: readonly string[]
	},
): string {
	const hasher = createHmac('sha256', key)
	hasher.update(`schema:${fields.schema}\n`)
	hasher.update(`source_v2:${fields.sourceV2Digest}\n`)
	hasher.update(`normalizer:${fields.normalizerVersion}\n`)
	hasher.update(`envelope:${fields.envelopeVersion}:${fields.envelopeDigest}\n`)
	hasher.update(`key_check:${fields.keyCheckHmac}\n`)
	hasher.update(`sizes:${fields.sizes.join(',')}\n`)
	for (const digest of fields.exact) hasher.update(`exact:${digest}\n`)
	for (const digest of fields.runs) hasher.update(`run:${digest}\n`)
	for (const digest of fields.answers) hasher.update(`answer:${digest}\n`)
	for (const [digest, ordinals] of fields.grams) {
		hasher.update(`gram:${digest}:${ordinals.join(',')}\n`)
	}
	for (const digest of fields.fingerprints) hasher.update(`fingerprint:${digest}\n`)
	for (const digest of fields.structures) hasher.update(`structure:${digest}\n`)
	for (const digest of fields.symbols) hasher.update(`symbol:${digest}\n`)
	for (const digest of fields.tables) hasher.update(`table:${digest}\n`)
	return hasher.digest('hex')
}

/** Validates a JSON array as strictly strings. */
export function parseDecontamStringArray(value: unknown, label: string): readonly string[] {
	if (!isArray(value) || !value.every(isString)) {
		throw new InferError(`Sidecar field "${label}" must be an array of strings.`, {
			code: 'ARGUMENT',
		})
	}
	return value
}

/** Validates a JSON array as strictly non-negative safe integers. */
export function parseDecontamIntArray(value: unknown, label: string): readonly number[] {
	if (
		!isArray(value) ||
		!value.every((entry): entry is number => isSafeInteger(entry) && entry >= 0)
	) {
		throw new InferError(`Sidecar field "${label}" must be an array of non-negative integers.`, {
			code: 'ARGUMENT',
		})
	}
	return value
}

/**
 * Serializes a stripped keyed {@link DecontamIndex} into a zero-plaintext sidecar payload.
 *
 * @throws {InferError} Thrown with code `ARGUMENT` when unstripped, key is too short, or digest is invalid
 */
export function serializeDecontamSidecar(
	index: DecontamIndex,
	sourceV2Digest: string,
	generatedAt: string,
): DecontamSidecarPayload {
	if (!index.stripped) {
		throw new InferError('Cannot serialize an unstripped index as a keyed v2 sidecar.', {
			code: 'ARGUMENT',
		})
	}
	if (index.key.length < 16) {
		throw new InferError('Sidecar HMAC key must be at least 16 bytes.', { code: 'ARGUMENT' })
	}
	if (!/^[0-9a-f]{64}$/i.test(sourceV2Digest)) {
		throw new InferError('Sidecar sourceV2Digest must be a 64-character hex SHA-256 string.', {
			code: 'ARGUMENT',
		})
	}
	const normalizedSource = sourceV2Digest.toLowerCase()
	const envelopeDigest = computeDecontamEnvelopeDigest()
	const keyCheckHmac = createHmac('sha256', index.key)
		.update(DECONTAM_SIDECAR_KEY_CHECK_LABEL)
		.digest('hex')
	const exact = Object.freeze([...index.exact].toSorted())
	const runs = Object.freeze([...index.runs].toSorted())
	const answers = Object.freeze([...index.answers].toSorted())
	const grams = Object.freeze(
		[...index.grams.entries()]
			.toSorted(([left], [right]) => (left < right ? -1 : left > right ? 1 : 0))
			.map(([digest, ordinals]): readonly [string, readonly number[]] =>
				Object.freeze([digest, Object.freeze([...ordinals].toSorted((a, b) => a - b))]),
			),
	)
	const sizes = Object.freeze([...index.sizes])
	const fingerprints = Object.freeze([...index.fingerprints].toSorted())
	const structures = Object.freeze([...index.structures].toSorted())
	const symbols = Object.freeze([...index.symbols].toSorted())
	const tables = Object.freeze([...index.tables].toSorted())
	const indexDigest = computeDecontamSidecarDigest(index.key, {
		schema: DECONTAM_SIDECAR_SCHEMA,
		sourceV2Digest: normalizedSource,
		normalizerVersion: DECONTAM_NORMALIZER_VERSION,
		envelopeVersion: DECONTAM_ENVELOPE_VERSION,
		envelopeDigest,
		keyCheckHmac,
		exact,
		runs,
		answers,
		grams,
		sizes,
		fingerprints,
		structures,
		symbols,
		tables,
	})
	const counts: DecontamSidecarCounts = Object.freeze({
		exact: exact.length,
		runs: runs.length,
		answers: answers.length,
		grams: grams.length,
		sizes: sizes.length,
		fingerprints: fingerprints.length,
		structures: structures.length,
		symbols: symbols.length,
		tables: tables.length,
	})
	return Object.freeze({
		schema: DECONTAM_SIDECAR_SCHEMA,
		generatedAt,
		sourceV2Digest: normalizedSource,
		stripped: true,
		normalizerVersion: DECONTAM_NORMALIZER_VERSION,
		envelopeVersion: DECONTAM_ENVELOPE_VERSION,
		envelopeDigest,
		keyCheckHmac,
		indexDigest,
		counts,
		exact,
		runs,
		answers,
		grams,
		sizes,
		fingerprints,
		structures,
		symbols,
		tables,
	})
}

/**
 * Verifies and loads a serialized keyed `v2` sidecar payload into a read-only {@link DecontamIndex}.
 *
 * @throws {InferError} Thrown with code `ARGUMENT` on schema, version, count, key, or HMAC mismatch
 */
export function loadDecontamSidecar(raw: unknown, key: Uint8Array): DecontamIndex {
	if (key.length < 16) {
		throw new InferError('Sidecar HMAC key must be at least 16 bytes.', { code: 'ARGUMENT' })
	}
	if (!isRecord(raw)) {
		throw new InferError('Sidecar payload must be an object.', { code: 'ARGUMENT' })
	}
	const schema = raw['schema']
	const sourceV2Digest = raw['sourceV2Digest']
	const normalizerVersion = raw['normalizerVersion']
	const envelopeVersion = raw['envelopeVersion']
	const envelopeDigest = raw['envelopeDigest']
	const keyCheckHmac = raw['keyCheckHmac']
	const indexDigest = raw['indexDigest']
	const countsRaw = raw['counts']
	if (schema !== DECONTAM_SIDECAR_SCHEMA) {
		throw new InferError('Sidecar schema mismatch.', { code: 'ARGUMENT' })
	}
	if (raw['stripped'] !== true) {
		throw new InferError('Sidecar must be envelope-stripped.', { code: 'ARGUMENT' })
	}
	if (normalizerVersion !== DECONTAM_NORMALIZER_VERSION) {
		throw new InferError('Sidecar normalizerVersion mismatch.', { code: 'ARGUMENT' })
	}
	if (envelopeVersion !== DECONTAM_ENVELOPE_VERSION) {
		throw new InferError('Sidecar envelopeVersion mismatch.', { code: 'ARGUMENT' })
	}
	if (envelopeDigest !== computeDecontamEnvelopeDigest()) {
		throw new InferError('Sidecar envelopeDigest mismatch.', { code: 'ARGUMENT' })
	}
	if (!isString(sourceV2Digest) || !/^[0-9a-f]{64}$/.test(sourceV2Digest)) {
		throw new InferError('Sidecar sourceV2Digest is invalid.', { code: 'ARGUMENT' })
	}
	const expectedKeyCheck = createHmac('sha256', key)
		.update(DECONTAM_SIDECAR_KEY_CHECK_LABEL)
		.digest('hex')
	if (!isString(keyCheckHmac) || keyCheckHmac !== expectedKeyCheck) {
		throw new InferError('Sidecar key verification failed.', { code: 'ARGUMENT' })
	}
	const exact = parseDecontamStringArray(raw['exact'], 'exact')
	const runs = parseDecontamStringArray(raw['runs'], 'runs')
	const answers = parseDecontamStringArray(raw['answers'], 'answers')
	const sizes = parseDecontamIntArray(raw['sizes'], 'sizes')
	const fingerprints = parseDecontamStringArray(raw['fingerprints'], 'fingerprints')
	const structures = parseDecontamStringArray(raw['structures'], 'structures')
	const symbols = parseDecontamStringArray(raw['symbols'], 'symbols')
	const tables = parseDecontamStringArray(raw['tables'], 'tables')
	const gramsRaw = raw['grams']
	if (!isArray(gramsRaw)) {
		throw new InferError('Sidecar field "grams" must be an array.', { code: 'ARGUMENT' })
	}
	const grams = gramsRaw.map((entry, offset): readonly [string, readonly number[]] => {
		if (!isArray(entry) || entry.length !== 2 || !isString(entry[0])) {
			throw new InferError(`Sidecar gram entry ${String(offset)} is invalid.`, {
				code: 'ARGUMENT',
			})
		}
		return [entry[0], parseDecontamIntArray(entry[1], `grams[${String(offset)}][1]`)]
	})
	if (
		!isRecord(countsRaw) ||
		countsRaw['exact'] !== exact.length ||
		countsRaw['runs'] !== runs.length ||
		countsRaw['answers'] !== answers.length ||
		countsRaw['grams'] !== grams.length ||
		countsRaw['sizes'] !== sizes.length ||
		countsRaw['fingerprints'] !== fingerprints.length ||
		countsRaw['structures'] !== structures.length ||
		countsRaw['symbols'] !== symbols.length ||
		countsRaw['tables'] !== tables.length
	) {
		throw new InferError('Sidecar counts mismatch serialized payload lengths.', {
			code: 'ARGUMENT',
		})
	}
	const expectedDigest = computeDecontamSidecarDigest(key, {
		schema,
		sourceV2Digest,
		normalizerVersion,
		envelopeVersion,
		envelopeDigest,
		keyCheckHmac,
		exact,
		runs,
		answers,
		grams,
		sizes,
		fingerprints,
		structures,
		symbols,
		tables,
	})
	if (!isString(indexDigest) || indexDigest !== expectedDigest) {
		throw new InferError('Sidecar indexDigest verification failed.', { code: 'ARGUMENT' })
	}
	return Object.freeze({
		key,
		stripped: true,
		exact: new Set(exact),
		runs: new Set(runs),
		answers: new Set(answers),
		grams: new Map(grams),
		sizes,
		fingerprints: new Set(fingerprints),
		structures: new Set(structures),
		symbols: new Set(symbols),
		tables: new Set(tables),
	})
}

/** Evaluates a serialized and reloaded keyed `v2` sidecar index across the canary inputs. */
export function buildCanarySidecarReport(
	holdouts: readonly DecontamRow[],
	clean: readonly DecontamRow[],
	pairs: readonly DecontamRow[],
	planted: readonly DecontamPlantedRow[],
	sidecarKey: Uint8Array,
	sourceV2Digest: string,
	generatedAt: string,
): Omit<CanaryV2Report, 'directImmutableEnvelopeMarking'> {
	const rawIndex = buildDecontamIndex(holdouts, sidecarKey, true)
	const payload = serializeDecontamSidecar(rawIndex, sourceV2Digest, generatedAt)
	const loaded = loadDecontamSidecar(parseJSON(JSON.stringify(payload)), sidecarKey)
	const buckets = {
		B3: computeDecontamTally(
			loaded,
			clean.filter((row) => row.bucket === 'B3'),
		),
		B5: computeDecontamTally(
			loaded,
			clean.filter((row) => row.bucket === 'B5'),
		),
		B6: computeDecontamTally(
			loaded,
			clean.filter((row) => row.bucket === 'B6'),
		),
	}
	const pairTally = computeDecontamTally(loaded, pairs)
	const plantTallies = {
		exact: computePlantTally(loaded, planted, 'exact'),
		escaped: computePlantTally(loaded, planted, 'escaped'),
		embedded: computePlantTally(loaded, planted, 'embedded'),
		rekeyed: computePlantTally(loaded, planted, 'rekeyed'),
		reformatted: computePlantTally(loaded, planted, 'reformatted'),
		renamed: computePlantTally(loaded, planted, 'renamed'),
		symbol: computePlantTally(loaded, planted, 'symbol'),
		reordered_table: computePlantTally(loaded, planted, 'reordered_table'),
	}
	const cleanRows = clean.length
	const cleanDropped = buckets.B3.dropped + buckets.B5.dropped + buckets.B6.dropped
	const plantList = Object.values(plantTallies)
	const plantedRows = plantList.reduce((sum, tally) => sum + tally.rows, 0)
	const plantedCaught = plantList.reduce((sum, tally) => sum + tally.dropped, 0)
	const cleanDropRate = cleanRows === 0 ? 1 : cleanDropped / cleanRows
	const envelopeDropRate = pairTally.rows === 0 ? 1 : pairTally.dropped / pairTally.rows
	const plantedCopyCatchRate = plantedRows === 0 ? 0 : plantedCaught / plantedRows
	const checks = {
		clean: cleanDropRate <= CANARY_DROP_LIMIT,
		pairs: envelopeDropRate <= CANARY_DROP_LIMIT,
		planted: plantedCopyCatchRate === 1 && plantList.every((tally) => tally.rows > 0),
	}
	return {
		mode: 'keyed-sidecar',
		sidecarDigest: payload.indexDigest,
		cleanDropRate,
		envelopeDropRate,
		plantedCopyCatchRate,
		checks,
		passed: Object.values(checks).every(Boolean),
		clean: buckets,
		pairs: pairTally,
		planted: plantTallies,
	}
}

/** Builds the canary report from drawn rows and controls. */
export function buildCanaryReport(input: CanaryInput): CanaryReport {
	const { controls, draws, generatedAt, key } = input
	const { pairs, paraphrases, planted } = controls
	const holdouts = controls.holdouts.map((sample) => sample.row)
	const index = buildDecontamIndex(holdouts, key)
	const unstripped = buildDecontamIndex(holdouts, key, false)
	const clean = draws.flatMap((draw) => draw.rows)
	const rows = [...clean, ...pairs, ...paraphrases, ...planted.map((entry) => entry.row)]
	const provenance = draws.flatMap((draw) => draw.origins)
	const synthetic = provenance.some(
		(origin) => origin.provenance === 'synthetic' && origin.rows > 0,
	)
	const measures: CanaryMeasures = {
		clean: {
			B3: computeDecontamTally(
				index,
				clean.filter((row) => row.bucket === 'B3'),
			),
			B5: computeDecontamTally(
				index,
				clean.filter((row) => row.bucket === 'B5'),
			),
			B6: computeDecontamTally(
				index,
				clean.filter((row) => row.bucket === 'B6'),
			),
		},
		pairs: computeDecontamTally(index, pairs),
		planted: {
			exact: computePlantTally(index, planted, 'exact'),
			escaped: computePlantTally(index, planted, 'escaped'),
			embedded: computePlantTally(index, planted, 'embedded'),
			rekeyed: computePlantTally(index, planted, 'rekeyed'),
			reformatted: computePlantTally(index, planted, 'reformatted'),
			renamed: computePlantTally(index, planted, 'renamed'),
			symbol: computePlantTally(index, planted, 'symbol'),
			reordered_table: computePlantTally(index, planted, 'reordered_table'),
		},
		normalizer: computeDecontamStability(rows.flatMap((row) => [row.prompt, row.completion])),
		synthetic,
	}
	const sidecarKey = input.sidecarKey ?? randomBytes(32)
	const sidecarReport = buildCanarySidecarReport(
		holdouts,
		clean,
		pairs,
		planted,
		sidecarKey,
		DECONTAM_V2_SOURCE_DIGEST,
		generatedAt,
	)
	const v2: CanaryV2Report = {
		...sidecarReport,
		directImmutableEnvelopeMarking: buildCanaryGuardReport(unstripped, clean, pairs, planted),
	}
	return {
		schema: CANARY_SCHEMA,
		generatedAt,
		...buildCanaryVerdict(measures, input),
		synthetic,
		provenance,
		holdouts: holdouts.length,
		clean: measures.clean,
		pairs: measures.pairs,
		planted: measures.planted,
		paraphrases: computeDecontamTally(index, paraphrases),
		unstripped: {
			clean: computeDecontamTally(unstripped, clean),
			pairs: computeDecontamTally(unstripped, pairs),
		},
		v2,
		normalizer: {
			...measures.normalizer,
			version: DECONTAM_NORMALIZER_VERSION,
			passes: DECONTAM_PASSES,
		},
		envelope: {
			version: DECONTAM_ENVELOPE_VERSION,
			digest: computeDecontamEnvelopeDigest(),
		},
		rules: {
			run: DECONTAM_RUN_WORDS,
			gram: DECONTAM_GRAM_WORDS,
			matches: DECONTAM_GRAM_MATCHES,
			containment: DECONTAM_CONTAINMENT,
			fingerprint: DECONTAM_FINGERPRINT_LEXEMES,
			symbol: DECONTAM_SYMBOL_LENGTH,
			cells: DECONTAM_TABLE_CELLS,
		},
		unverified: CANARY_UNVERIFIED,
	}
}

/**
 * Runs the canary over the non-sealed sources and writes its report.
 *
 * @remarks
 * The digest key is random and is discarded with the process. A failed run also writes its report.
 *
 * @param root - The local data root
 * @param path - The report path
 */
export async function executeCanary(root: string, path: string): Promise<CanaryReport> {
	const draws = await Promise.all(CANARY_SOURCES.map((source) => drawCanaryRows(root, source)))
	const report = buildCanaryReport({
		draws,
		controls: buildCanaryControls(CANARY_HOLDOUTS),
		key: randomBytes(32),
		generatedAt: new Date().toISOString(),
	})
	await mkdir(dirname(path), { recursive: true })
	await writeFile(path, `${JSON.stringify(report, null, '\t')}\n`, 'utf8')
	return report
}
