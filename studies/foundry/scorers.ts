import type { Digest, TokenizerInterface } from '@orkestrel/infer'
import type {
	FoundryFinding,
	FoundryHygiene,
	FoundryRecord,
	FoundryScore,
	FoundryScorerInterface,
} from './types.ts'
import { isRecord, isString } from '@orkestrel/contract'
import { FOUNDRY_DIGEST_PATTERN, FOUNDRY_HYGIENE } from './constants.ts'
import { FoundryError } from './errors.ts'

/** Configures optional version and digest metadata for a `Foundry` quality scorer. */
export interface FoundryScorerOptions {
	readonly version?: string
	readonly config?: Digest
}

const DEFAULT_HYGIENE_VERSION = '1.0.0'
const DEFAULT_HYGIENE_CONFIG: Digest =
	'2f3b5f8e69a1d7c4a0b8e2f6c1d3e5a790123456789abcdef0123456789abc01'
const DEFAULT_TOKEN_VERSION = '1.0.0'
const DEFAULT_TOKEN_CONFIG: Digest =
	'8c4a1d9e70b2f6c3b1d9e4f7a2c5d8b0123456789abcdef0123456789abc0202'

interface HygieneRule {
	readonly code: FoundryHygiene
	readonly pattern: RegExp
}

const HYGIENE_RULES: readonly HygieneRule[] = Object.freeze([
	{ code: 'mojibake', pattern: /\uFFFD|Ã[\u0080-\u00BF]/gu },
	{ code: 'markup', pattern: /<\/?[a-z][a-z0-9]*(?:\s[^>]*)?>/giu },
	{
		code: 'boilerplate',
		pattern:
			/\b(?:all rights reserved|confidential(?:ity)? notice|do not distribute|page \d+ of \d+|generated automatically)\b/giu,
	},
	{ code: 'repetition', pattern: /\b([A-Za-z0-9]{2,})(?:\s+\1){3,}\b/giu },
	{ code: 'truncation', pattern: /(?:\.\.\.|\[\.\.\.\]|\u2026)\s*$/gu },
	{ code: 'spacing', pattern: /[ \t]{3,}|\r\n|\n{3,}/gu },
	{
		code: 'foreign',
		pattern: /[\u0400-\u04FF\u0600-\u06FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]+/gu,
	},
	{ code: 'marker', pattern: /<\|(?:bos|eos|eot|im_start|im_end|pad)\|>/gu },
	{ code: 'leak', pattern: /\b(?:sealed-l\d+(?:-l\d+)?|looks\.json)\b/giu },
])

function isAsciiControlCode(code: number): boolean {
	if (code === 0x7f) return true
	if (code >= 0x00 && code <= 0x08) return true
	if (code === 0x0b || code === 0x0c) return true
	return code >= 0x0e && code <= 0x1f
}

function scanControlCharacters(text: string, findings: FoundryFinding[]): void {
	for (let index = 0; index < text.length; index += 1) {
		if (isAsciiControlCode(text.charCodeAt(index))) {
			findings.push(
				Object.freeze({ code: 'control', span: Object.freeze([index, index + 1] as const) }),
			)
		}
	}
}

function resolveScorerConfig(
	options: FoundryScorerOptions | undefined,
	fallbackVersion: string,
	fallbackConfig: Digest,
): {
	readonly version: string
	readonly config: Digest
} {
	if (options !== undefined && !isRecord(options)) {
		throw new FoundryError('Scorer options must be a plain object when provided.', {
			code: 'ARGUMENT',
		})
	}
	const version = options?.version ?? fallbackVersion
	if (!isString(version) || version.length === 0) {
		throw new FoundryError('Scorer version must be a non-empty string.', {
			code: 'ARGUMENT',
			context: { version },
		})
	}
	const config = options?.config ?? fallbackConfig
	if (!isString(config) || !FOUNDRY_DIGEST_PATTERN.test(config)) {
		throw new FoundryError('Scorer config must be a lowercase 64-hex SHA-256 digest.', {
			code: 'ARGUMENT',
			context: { config },
		})
	}
	return { version, config }
}

/**
 * Scans a candidate corpus string across every deterministic Foundry hygiene dimension and returns
 * ordered character-offset findings.
 */
export function scanHygiene(text: string): readonly FoundryFinding[] {
	if (!isString(text)) {
		throw new FoundryError('Hygiene scan input must be a string.', { code: 'ARGUMENT' })
	}
	const findings: FoundryFinding[] = []
	if (text.trim().length === 0) {
		findings.push(Object.freeze({ code: 'empty', span: Object.freeze([0, text.length] as const) }))
		return Object.freeze(findings)
	}
	scanControlCharacters(text, findings)
	for (const rule of HYGIENE_RULES) {
		rule.pattern.lastIndex = 0
		for (let match = rule.pattern.exec(text); match !== null; match = rule.pattern.exec(text)) {
			const start = match.index
			const matched = match[0] ?? ''
			const end = start + Math.max(1, matched.length)
			findings.push(Object.freeze({ code: rule.code, span: Object.freeze([start, end] as const) }))
			if (matched.length === 0) {
				rule.pattern.lastIndex = start + 1
			}
		}
	}
	findings.sort((left, right) => left.span[0] - right.span[0] || left.span[1] - right.span[1])
	return Object.freeze(findings)
}

/**
 * Aggregates scanned hygiene findings and basic length statistics for a `FoundryRecord`.
 */
export function computeHygieneMetrics(
	record: FoundryRecord,
	findings?: readonly FoundryFinding[],
): Readonly<Record<string, number>> {
	const text =
		record.prompt !== undefined && record.prompt.length > 0
			? `${record.prompt}\n${record.completion}`
			: record.completion
	const activeFindings = findings ?? scanHygiene(text)
	const counts = new Map<string, number>()
	for (const code of FOUNDRY_HYGIENE) {
		counts.set(code, 0)
	}
	for (const item of activeFindings) {
		counts.set(item.code, (counts.get(item.code) ?? 0) + 1)
	}
	const metrics: Record<string, number> = {}
	for (const code of FOUNDRY_HYGIENE) {
		metrics[`hygiene.${code}`] = counts.get(code) ?? 0
	}
	metrics['hygiene.total'] = activeFindings.length
	metrics['length.chars'] = text.length
	metrics['length.completion'] = record.completion.length
	return Object.freeze(metrics)
}

/**
 * Formats one {@link FoundryFinding} into a human-readable diagnostic summary without quoting raw text.
 */
export function describeFinding(finding: FoundryFinding): string {
	return `${finding.code}@[${finding.span[0]},${finding.span[1]})`
}

/** Scores empty, mojibake, control, markup, leak, and spacing hygiene defects deterministically. */
export class HygieneScorer implements FoundryScorerInterface {
	readonly name = 'hygiene'
	readonly version: string
	readonly config: Digest

	constructor(options?: FoundryScorerOptions) {
		const resolved = resolveScorerConfig(options, DEFAULT_HYGIENE_VERSION, DEFAULT_HYGIENE_CONFIG)
		this.version = resolved.version
		this.config = resolved.config
	}

	/** Scores prompt and completion hygiene dimensions on a single record. */
	score(record: FoundryRecord): FoundryScore {
		const text =
			record.prompt !== undefined && record.prompt.length > 0
				? `${record.prompt}\n${record.completion}`
				: record.completion
		const findings = scanHygiene(text)
		const metrics = computeHygieneMetrics(record, findings)
		return Object.freeze({ metrics, findings })
	}
}

/** Encodes prompt and completion strings with an injected tokenizer to measure token budgets. */
export class TokenScorer implements FoundryScorerInterface {
	readonly name = 'token'
	readonly version: string
	readonly config: Digest
	readonly #tokenizer: TokenizerInterface

	constructor(tokenizer: TokenizerInterface, options?: FoundryScorerOptions) {
		const resolved = resolveScorerConfig(options, DEFAULT_TOKEN_VERSION, DEFAULT_TOKEN_CONFIG)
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
