import type {
	Account,
	AccountLine,
	Glossary,
	Lexicon,
	NarratorInterface,
} from '@orkestrel/interpret'
import type { Comparison, LogicalDefinition, LogicalResult, Subject } from '@orkestrel/reason'
import type { FinetuneRow, RowProvenance } from '@orkestrel/train'
import type {
	StudyPromptSpec,
	StudyRecordDomain,
	StudyRecordLabel,
	StudyRecordRow,
} from '../records/index.ts'
import type { StudyWebGpuSession } from '../shared/index.ts'
import type {
	RewriteArmName,
	RewriteArmReading,
	RewriteCellProbeReading,
	RewriteCellSpec,
	RewriteCollectedDraft,
	RewriteCompositeVerifyOutcome,
	RewriteControlClass,
	RewriteControlOutcome,
	RewriteControlReading,
	RewriteCorpusEntry,
	RewriteDecisiveCheck,
	RewriteFieldAnchor,
	RewriteFitBundle,
	RewriteMutationContext,
	RewritePairPoolEntry,
	RewritePermitReading,
	RewritePickCurvePoint,
	RewritePickSummary,
	RewritePlainEntryContext,
	RewritePlantedControlResult,
	RewriteProbeReport,
	RewritePromotionDecision,
	RewriteRegister,
	RewriteRenderedEntry,
	RewriteRenderer,
	RewriteSpan,
	RewriteStudyReport,
	RewriteVerifyOutcome,
} from './types.ts'
import { escapeRegExp, parseJSON, seededRandom } from '@orkestrel/contract'
import { createNarrator, renderAccount, renderProse, resolveLexicon } from '@orkestrel/interpret'
import { COMPARISONS, createLogicalReasoner } from '@orkestrel/reason'
import {
	advanceFlipWager,
	checkRowProvenance,
	computePairedBootstrap,
	countFlips,
	deduplicateFinetuneRows,
	FLIP_WAGER_START,
	OVERLAP_WINDOW,
	scanSealedOverlap,
} from '@orkestrel/train'
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import {
	buildStudyBasePrompts,
	buildStudyDomainSpecs,
	buildStudySubject,
	drawStudyInt,
	generateStudyRecordsBundle,
	parseStudyVerdictOutput,
	readStudySealManifest,
	STUDY_RECORDS_SEED,
} from '../records/index.ts'
import {
	computeStudyBytesSHA256,
	computeStudyTextSHA256,
	findStudyHostedMarkers,
	openStudyWebGpuSession,
	roundStudyMetric,
} from '../shared/index.ts'
import {
	REWRITE_BASE_PROMPT_MAX_TOKENS,
	REWRITE_BOOTSTRAP_CONFIDENCE,
	REWRITE_BOOTSTRAP_PERMUTATIONS,
	REWRITE_BOOTSTRAP_RESAMPLES,
	REWRITE_CALIBRATION_SCALES,
	REWRITE_CONTROL_CLASSES,
	REWRITE_COPY_WINDOW,
	REWRITE_EXCLUSIONS,
	REWRITE_EXTRA_CLAUSE,
	REWRITE_FAILURE_SAMPLES,
	REWRITE_GENERATOR,
	REWRITE_HEDGE_PREFIX,
	REWRITE_HEDGES,
	REWRITE_INSTRUCTION,
	REWRITE_LEXICONS,
	REWRITE_LORA_SPEC,
	REWRITE_MAX_CHARS,
	REWRITE_MIN_PICK_RATE,
	REWRITE_NUMBER_SHIFT,
	REWRITE_PICK_MAX_TOKENS,
	REWRITE_PICK_STOP_DELTA,
	REWRITE_POOLED_BAR,
	REWRITE_PROBE_CELLS,
	REWRITE_REJECTION_SAMPLES,
	REWRITE_RENDERER_SPECS,
	REWRITE_ROLLOUT_MODES,
	REWRITE_SEQUENCE_LIMIT,
	REWRITE_STUDY_DATE,
	REWRITE_STUDY_SEED,
	REWRITE_THINK_PREFIX,
	REWRITE_VARIANTS,
	REWRITE_VERDICT_MAX_TOKENS,
	REWRITE_WAGER_ALPHA,
	REWRITE_WAGER_RATE,
	REWRITE_WRAPPER_KINDS,
	REWRITE_ZERO_BAR_CONTROLS,
} from './constants.ts'
import { isRewriteProbeReport, isRewriteStudyReport } from './validators.ts'

/**
 * Rebuilds all 320 sealed-records subjects (`berth`, `loan`, `lease`, `shipment` at 40 each and
 * `permit` at 160) with their definitions, glossaries, and logical results, drawing each domain's
 * stream exactly as `buildStudyDomainRows` does.
 *
 * @param seed - Base integer seed. Default: `STUDY_RECORDS_SEED`
 * @returns Every corpus entry in domain then subject order
 *
 * @example
 * ```ts
 * buildRewriteCorpus().length // 320
 * ```
 */
export function buildRewriteCorpus(
	seed: number = STUDY_RECORDS_SEED,
): readonly RewriteCorpusEntry[] {
	const reasoner = createLogicalReasoner()
	return buildStudyDomainSpecs().flatMap((spec, offset) => {
		const random = seededRandom(seed + (offset + 1) * 1009)
		return Array.from({ length: spec.subjects }, (_, index): RewriteCorpusEntry => {
			const target: StudyRecordLabel = index % 2 === 0 ? 'met' : 'unmet'
			const subject = buildStudySubject(spec.domain, index, target, random)
			const result = reasoner.reason(subject, spec.definition)
			if (result.reasoning !== 'logical' || !result.success || result.conclusion !== target) {
				throw new Error(
					`Rewrite corpus subject ${spec.domain} ${index} did not resolve to ${target}.`,
				)
			}
			return {
				domain: spec.domain,
				split: spec.split,
				group: `${spec.domain}-${String(index + 1).padStart(3, '0')}`,
				index,
				definition: spec.definition,
				glossary: spec.glossary,
				subject,
				result,
				conclusion: target,
			}
		})
	})
}

/**
 * Creates a narrator for one register with the register's study lexicon and variant overrides.
 *
 * @param register - The discourse register to narrate in
 * @param glossary - The domain glossary
 * @returns A narrator that both renders and verifies the register's texts
 *
 * @example
 * ```ts
 * createRewriteNarrator('plain', glossary).narrate(definition, result)
 * ```
 */
export function createRewriteNarrator(
	register: RewriteRegister,
	glossary: Glossary,
): NarratorInterface {
	return createNarrator({
		glossary,
		register,
		lexicon: REWRITE_LEXICONS[register],
		variants: REWRITE_VARIANTS[register],
	})
}

/**
 * Renders one account through the account or prose renderer a cell names.
 *
 * @param account - The account to render
 * @param narrator - The narrator that wrote the account
 * @param renderer - The cell's renderer
 * @returns The rendered text
 *
 * @example
 * ```ts
 * renderRewriteCell(account, narrator, 'account:line')
 * ```
 */
export function renderRewriteCell(
	account: Account,
	narrator: NarratorInterface,
	renderer: RewriteRenderer,
): string {
	const spec = REWRITE_RENDERER_SPECS[renderer]
	if (spec.kind === 'account') return renderAccount(account, { detail: spec.detail })
	return spec.layout === undefined
		? renderProse(account, narrator, { detail: spec.detail })
		: renderProse(account, narrator, { detail: spec.detail, layout: spec.layout })
}

/**
 * Verifies one text with `Narrator.verify` and scores the strict pass the probe counts.
 *
 * @param text - The text to verify
 * @param definition - The definition the result answers
 * @param result - The logical result the text explains
 * @param narrator - The narrator that verifies
 * @param subject - The subject the result was reasoned over
 * @returns The raw reading and whether it passed with no ungrounded number
 *
 * @example
 * ```ts
 * verifyRewriteText(text, definition, result, narrator, subject).passed
 * ```
 */
export function verifyRewriteText(
	text: string,
	definition: LogicalDefinition,
	result: LogicalResult,
	narrator: NarratorInterface,
	subject: Subject,
): RewriteVerifyOutcome {
	const reading = narrator.verify(text, definition, result, { subject, labels: true })
	return { reading, passed: reading.passed && reading.values.unexpected.length === 0 }
}

/**
 * Walks an account tree in pre-order to collect unique formatted decisive check values.
 *
 * @param lines - Account lines to inspect
 * @param narrator - Narrator used to format leaf check values
 * @param seen - Deduplication set keyed by normalized field and value
 * @param found - Output array collecting decisive check records
 *
 * @example
 * ```ts
 * typeof visitRewriteAccountLines // 'function'
 * ```
 */
export function visitRewriteAccountLines(
	lines: readonly AccountLine[],
	narrator: NarratorInterface,
	seen: Set<string>,
	found: RewriteDecisiveCheck[],
): void {
	for (const line of lines) {
		if (line.decisive && line.source.check !== undefined && line.source.result !== undefined) {
			const field =
				typeof line.source.check.field === 'string'
					? line.source.check.field
					: line.source.check.field.join('.')
			const key = `${field}:${line.source.check.operator}:${line.source.result.state}`
			if (!seen.has(key)) {
				seen.add(key)
				found.push({
					field,
					label: narrator.label(field),
					operator: line.source.check.operator,
					state: line.source.result.state,
					actual: line.source.result.actual,
					formatted: narrator.value(field, line.source.result.actual),
				})
			}
		}
		if (line.lines.length > 0) visitRewriteAccountLines(line.lines, narrator, seen, found)
	}
}

/**
 * Extracts every decisive subject-field check from an account tree in preorder, deduplicated by
 * field, operator, and state.
 *
 * @param account - The narrated account holding decisive check lines
 * @param narrator - The narrator formatting field labels and values
 * @returns Unique decisive checks carried in `account`
 *
 * @example
 * ```ts
 * collectRewriteDecisiveChecks(account, narrator).length // count of decisive subject checks
 * ```
 */
export function collectRewriteDecisiveChecks(
	account: Account,
	narrator: NarratorInterface,
): readonly RewriteDecisiveCheck[] {
	const found: RewriteDecisiveCheck[] = []
	const seen = new Set<string>()
	visitRewriteAccountLines(account.lines, narrator, seen, found)
	return found
}

/**
 * Builds one comparison-phrase pool per operator combining `lexicon` with resolved `standard`,
 * `plain`, and override-cleaned `concise` phrases.
 *
 * @param lexicon - The active narrator lexicon for the cell
 * @returns Merged holding and failing phrase pools keyed by comparison operator
 *
 * @example
 * ```ts
 * collectRewriteComparisonPool(resolveLexicon({}, 'standard')).to.holds // ['is at most']
 * ```
 */
export function collectRewriteComparisonPool(
	lexicon: Lexicon,
): Readonly<Record<Comparison, Readonly<{ holds: readonly string[]; fails: readonly string[] }>>> {
	const extraLexicons: readonly Lexicon[] = [
		resolveLexicon({}, 'standard'),
		resolveLexicon(REWRITE_LEXICONS.plain, 'plain'),
		resolveLexicon(REWRITE_LEXICONS.concise, 'concise'),
	]
	const entries = COMPARISONS.map((operator) => {
		const sources = [
			lexicon.comparisons[operator],
			...extraLexicons.map((l) => l.comparisons[operator]),
		]
		const holds = [...new Set(sources.map((pair) => pair.holds))]
		const fails = [...new Set(sources.map((pair) => pair.fails))]
		return [operator, { holds, fails }] as const
	})
	const pool = new Map(entries)
	return {
		equals: pool.get('equals') ?? { holds: [], fails: [] },
		not: pool.get('not') ?? { holds: [], fails: [] },
		above: pool.get('above') ?? { holds: [], fails: [] },
		below: pool.get('below') ?? { holds: [], fails: [] },
		from: pool.get('from') ?? { holds: [], fails: [] },
		to: pool.get('to') ?? { holds: [], fails: [] },
		any: pool.get('any') ?? { holds: [], fails: [] },
		none: pool.get('none') ?? { holds: [], fails: [] },
		between: pool.get('between') ?? { holds: [], fails: [] },
		outside: pool.get('outside') ?? { holds: [], fails: [] },
	}
}

/**
 * Checks two clause-level properties missing from `@orkestrel/interpret@0.0.33`: (1) no field
 * label appears immediately linked to another field's rendered value, and (2) no decisive
 * comparison phrase states the opposite polarity of its checked outcome.
 *
 * @param text - Candidate or narrated text to inspect
 * @param account - Logical account carrying the decisive checks
 * @param narrator - Narrator supplying field labels and value renderings
 * @param subject - Subject record under evaluation
 * @param lexicon - Resolved narrator lexicon
 * @returns One fault identifier per violated clause binding or comparison phrase
 *
 * @example
 * ```ts
 * checkRewriteClauses(text, account, narrator, subject, lexicon) // []
 * ```
 */
export function checkRewriteClauses(
	text: string,
	account: Account,
	narrator: NarratorInterface,
	subject: Subject,
	lexicon: Lexicon,
): readonly string[] {
	const faults: string[] = []
	const renderedEntries = Object.entries(subject).map(([field, raw]) => ({
		field,
		raw,
		label: narrator.label(field),
		rendered: narrator.value(field, raw),
	}))
	for (const entry of renderedEntries) {
		const boolInverse =
			typeof entry.raw === 'boolean' ? [narrator.value(entry.field, !entry.raw)] : []
		const foreignValues = [
			...new Set([
				...renderedEntries
					.filter((other) => other.field !== entry.field && other.rendered !== entry.rendered)
					.map((other) => other.rendered),
				...boolInverse.filter((val) => val !== entry.rendered),
			]),
		]
		if (foreignValues.length === 0) continue
		const pattern = new RegExp(
			`(?<![\\w$])${escapeRegExp(entry.label)}(?::\\s*|\\s+(?:is recorded as|stands at|equals|is)\\s+)(${joinRewriteAlternation(foreignValues)})(?![\\w]|[.,]\\d)`,
			'u',
		)
		const match = pattern.exec(text)
		if (match?.[1] !== undefined) {
			faults.push(`binding:${entry.field}=${match[1]}`)
		}
	}

	const anchors = locateRewriteAnchors(text, subject, narrator)
	const pool = collectRewriteComparisonPool(lexicon)
	const checks = collectRewriteDecisiveChecks(account, narrator)
	for (const check of checks) {
		if (check.operator === 'equals' || check.operator === 'not') continue
		if (check.state !== 'met' && check.state !== 'unmet') continue
		const phrases = pool[check.operator]
		const wrong = check.state === 'met' ? phrases.fails : phrases.holds
		const all = [...phrases.holds, ...phrases.fails]
		if (all.length === 0) continue
		const phrasePattern = new RegExp(`(?<![\\w])(${joinRewriteAlternation(all)})(?![\\w])`, 'u')
		for (const [idx, anchor] of anchors.entries()) {
			if (anchor.field !== check.field) continue
			const clauseEnd = findRewriteClauseEnd(text, anchor.to)
			const nextAnchor = anchors[idx + 1]
			const bound =
				nextAnchor !== undefined && nextAnchor.start > anchor.to
					? Math.min(clauseEnd, nextAnchor.start)
					: clauseEnd
			const tail = text.slice(anchor.to, bound)
			const hit = phrasePattern.exec(tail)?.[1]
			if (hit !== undefined && wrong.includes(hit)) {
				faults.push(`comparator:${check.field}:${hit}`)
			}
		}
	}
	return faults
}

/**
 * Verifies one text using raw `Narrator.verify` plus deterministic clause binding and comparison
 * polarity checks.
 *
 * @param text - Text to verify
 * @param definition - Logical definition
 * @param result - Logical evaluation result
 * @param account - Narrated logical account carrying decisive checks
 * @param narrator - Narrator performing `verify`
 * @param subject - Evaluated subject record
 * @param lexicon - Resolved narrator lexicon
 * @returns Raw reading, raw pass flag, deterministic clause faults, and composite pass decision
 *
 * @example
 * ```ts
 * verifyRewriteComposite(text, def, res, acc, narrator, subject, lexicon).passed // true
 * ```
 */
export function verifyRewriteComposite(
	text: string,
	definition: LogicalDefinition,
	result: LogicalResult,
	account: Account,
	narrator: NarratorInterface,
	subject: Subject,
	lexicon: Lexicon,
): RewriteCompositeVerifyOutcome {
	const raw = verifyRewriteText(text, definition, result, narrator, subject)
	const clauseFaults = checkRewriteClauses(text, account, narrator, subject, lexicon)
	return {
		reading: raw.reading,
		rawPassed: raw.passed,
		clauseFaults,
		passed: raw.passed && clauseFaults.length === 0,
	}
}

/**
 * Checks one text against the structural wrapper: no reasoning tag, at most `REWRITE_MAX_CHARS`
 * characters, no hedge, and no `REWRITE_COPY_WINDOW`-word run copied from `REWRITE_INSTRUCTION`.
 *
 * @param text - The text to check
 * @returns One violation per failed bound (empty when the text conforms)
 *
 * @example
 * ```ts
 * checkRewriteWrapper('<think>x</think> Loan approval holds') // ['think']
 * ```
 */
export function checkRewriteWrapper(text: string): readonly string[] {
	const lower = text.toLowerCase()
	const instruction = REWRITE_INSTRUCTION.toLowerCase().match(/[a-z]+/gu) ?? []
	const words = ` ${(lower.match(/[a-z]+/gu) ?? []).join(' ')} `
	const copied = Array.from(
		{ length: Math.max(0, instruction.length - REWRITE_COPY_WINDOW + 1) },
		(_, start) => ` ${instruction.slice(start, start + REWRITE_COPY_WINDOW).join(' ')} `,
	).some((window) => words.includes(window))
	return [
		...(/<\/?think>/iu.test(text) ? ['think'] : []),
		...(text.length > REWRITE_MAX_CHARS ? [`length ${text.length} > ${REWRITE_MAX_CHARS}`] : []),
		...REWRITE_HEDGES.filter((hedge) =>
			new RegExp(`(?<![a-z])${escapeRegExp(hedge)}(?![a-z])`, 'u').test(lower),
		).map((hedge) => `hedge ${hedge}`),
		...(copied ? ['copy'] : []),
	]
}

/**
 * Joins phrases into one non-capturing alternation, longest first, each escaped.
 *
 * @param phrases - The phrases to join
 * @returns The alternation source text
 *
 * @example
 * ```ts
 * joinRewriteAlternation(['holds', 'does not hold']) // '(?:does not hold|holds)'
 * ```
 */
export function joinRewriteAlternation(phrases: readonly string[]): string {
	const sorted = [...new Set(phrases)].toSorted((left, right) => right.length - left.length)
	return `(?:${sorted.map((phrase) => escapeRegExp(phrase)).join('|')})`
}

/**
 * Locates every `label link value` mention of a subject field inside a rendered text.
 *
 * @param text - The rendered text
 * @param subject - The subject whose fields are located
 * @param narrator - The narrator supplying labels and rendered values
 * @returns Every located mention, in text order
 *
 * @example
 * ```ts
 * locateRewriteAnchors('Credit score is 556', { score: 556 }, narrator)[0]?.value // '556'
 * ```
 */
export function locateRewriteAnchors(
	text: string,
	subject: Subject,
	narrator: NarratorInterface,
): readonly RewriteFieldAnchor[] {
	return Object.entries(subject)
		.flatMap(([field, raw]) => {
			const label = narrator.label(field)
			const value = narrator.value(field, raw)
			const pattern = new RegExp(
				`(?<![\\w$])${escapeRegExp(label)}(?::\\s*|\\s+(?:is recorded as|stands at|equals|is)\\s+)(${escapeRegExp(value)})(?![\\w]|[.,]\\d)`,
				'gu',
			)
			return [...text.matchAll(pattern)].map((match): RewriteFieldAnchor => {
				const to = match.index + match[0].length
				return { field, label, value, raw, start: match.index, from: to - value.length, to }
			})
		})
		.toSorted((left, right) => left.start - right.start)
}

/**
 * Finds the first `name state` phrase in a text and the state word that inverts it.
 *
 * @param text - The text to search
 * @param name - The rule or account name the state follows
 * @param words - The holding (`met`) and failing (`unmet`) state words
 * @returns The state word's span and its inverse, or `undefined` when no phrase is found
 *
 * @example
 * ```ts
 * findRewriteStateSpan('Loan approval holds', 'Loan approval', { met: 'holds', unmet: 'does not hold' })
 * // { from: 14, to: 19, replacement: 'does not hold' }
 * ```
 */
export function findRewriteStateSpan(
	text: string,
	name: string,
	words: Readonly<Record<'met' | 'unmet', string>>,
): RewriteSpan | undefined {
	const pattern = new RegExp(
		`(?<![\\w$])${escapeRegExp(name)}(?::\\s*|\\s+)(?:is\\s+)?(${joinRewriteAlternation([words.met, words.unmet])})(?![\\w])`,
		'u',
	)
	const match = pattern.exec(text)
	const word = match?.[1]
	if (match === null || word === undefined) return undefined
	const to = match.index + match[0].length
	return { from: to - word.length, to, replacement: word === words.met ? words.unmet : words.met }
}

/**
 * Writes replacements over a text, each span read against the original offsets.
 *
 * @param text - The original text
 * @param spans - The non-overlapping spans to replace
 * @returns The rewritten text
 *
 * @example
 * ```ts
 * spliceRewriteText('a b', [{ from: 0, to: 1, replacement: 'c' }]) // 'c b'
 * ```
 */
export function spliceRewriteText(text: string, spans: readonly RewriteSpan[]): string {
	return spans
		.toSorted((left, right) => right.from - left.from)
		.reduce(
			(current, span) =>
				`${current.slice(0, span.from)}${span.replacement}${current.slice(span.to)}`,
			text,
		)
}

/**
 * Lists the first mention of each distinct field among a text's anchors.
 *
 * @param anchors - The anchors in text order
 * @returns One anchor per field, in text order
 *
 * @example
 * ```ts
 * selectRewriteFields(anchors).length // number of distinct fields mentioned
 * ```
 */
export function selectRewriteFields(
	anchors: readonly RewriteFieldAnchor[],
): readonly RewriteFieldAnchor[] {
	return anchors.filter(
		(anchor, index) => anchors.findIndex((other) => other.field === anchor.field) === index,
	)
}

/**
 * Lists the comparison operators a definition's atoms use, without `equals` and `not`.
 *
 * @param definition - The logical definition to read
 * @returns Each comparing operator once
 *
 * @example
 * ```ts
 * collectRewriteOperators(definition) // ['to', 'any']
 * ```
 */
export function collectRewriteOperators(definition: LogicalDefinition): readonly Comparison[] {
	const operators = definition.rules.flatMap((rule) =>
		rule.premises.flatMap((premise) =>
			premise.form === 'atom' &&
			premise.check.operator !== 'equals' &&
			premise.check.operator !== 'not'
				? [premise.check.operator]
				: [],
		),
	)
	return [...new Set(operators)]
}

/**
 * Finds where the clause holding an offset ends: at a semicolon, line break, closing parenthesis,
 * or sentence stop.
 *
 * @param text - The text to search
 * @param from - The offset to search from
 * @returns The clause end offset, or the text length
 *
 * @example
 * ```ts
 * findRewriteClauseEnd('a is 1; b is 2', 0) // 6
 * ```
 */
export function findRewriteClauseEnd(text: string, from: number): number {
	const pattern = /[;\n)]|\.(?=\s|$)/gu
	pattern.lastIndex = from
	const match = pattern.exec(text)
	return match === null ? text.length : match.index
}

/**
 * Tidies the separators a dropped clause leaves behind, line by line.
 *
 * @param text - The text with a clause removed
 * @returns The text with empty parentheses, dangling separators, and blank lines removed
 *
 * @example
 * ```ts
 * tidyRewriteText('a holds (b is 1; )') // 'a holds (b is 1)'
 * ```
 */
export function tidyRewriteText(text: string): string {
	return text
		.split('\n')
		.map((line) =>
			line
				.replace(/\(\s*;\s*(?:and\s+)?/gu, '(')
				.replace(/\(\s*\)/gu, '')
				.replace(/;\s*(?:and\s*)?(?=\s*(?:;|\)|$))/gu, '')
				.replace(/,\s*(?:and\s*)?(?=\s*(?:\.|,|$))/gu, '')
				.replace(/(\S)\s+([.,;)])/gu, '$1$2')
				.replace(/(\S) {2,}/gu, '$1 ')
				.trimEnd(),
		)
		.filter((line) => line.trim() !== '')
		.join('\n')
}

/**
 * Flips the root verdict word of a text (`holds` to `does not hold`, and back).
 *
 * @param context - The mutation context
 * @returns The mutated text, or `undefined` when no root verdict is found
 *
 * @example
 * ```ts
 * mutateRewritePolarity(context) // 'Loan approval does not hold, because ...'
 * ```
 */
export function mutateRewritePolarity(context: RewriteMutationContext): string | undefined {
	const span = findRewriteStateSpan(context.text, context.account.name, context.lexicon.verdicts)
	return span === undefined ? undefined : spliceRewriteText(context.text, [span])
}

/**
 * Flips the state word of the first child rule a text names (`applies` to `does not apply`).
 *
 * @param context - The mutation context
 * @returns The mutated text, or `undefined` when no child rule state is found
 *
 * @example
 * ```ts
 * mutateRewriteSubrule(context) // 'Loan approval holds, because Credit threshold does not apply ...'
 * ```
 */
export function mutateRewriteSubrule(context: RewriteMutationContext): string | undefined {
	const spans = context.entry.definition.rules
		.filter((rule) => rule.name !== context.account.name)
		.flatMap((rule) => {
			const span = findRewriteStateSpan(context.text, rule.name, context.lexicon.rules)
			return span === undefined ? [] : [span]
		})
		.toSorted((left, right) => left.from - right.from)
	const first = spans[0]
	return first === undefined ? undefined : spliceRewriteText(context.text, [first])
}

/**
 * Trades the rendered values of two distinct fields, preferring two numeric fields.
 *
 * @param context - The mutation context
 * @returns The mutated text, or `undefined` when two distinct values are not mentioned
 *
 * @example
 * ```ts
 * mutateRewriteSwap(context) // 'Vessel draft is 148 ... Vessel length is 11.7 ...'
 * ```
 */
export function mutateRewriteSwap(context: RewriteMutationContext): string | undefined {
	const fields = selectRewriteFields(context.anchors)
	const numeric = fields.filter((anchor) => typeof anchor.raw === 'number')
	const pool = numeric.length >= 2 ? numeric : fields
	const first = pool[context.pick % Math.max(1, pool.length)]
	if (first === undefined) return undefined
	const second = Array.from(
		{ length: pool.length - 1 },
		(_, step) => pool[(context.pick + step + 1) % pool.length],
	).find((anchor) => anchor !== undefined && anchor.value !== first.value)
	if (second === undefined) return undefined
	return spliceRewriteText(context.text, [
		{ from: first.from, to: first.to, replacement: second.value },
		{ from: second.from, to: second.to, replacement: first.value },
	])
}

/**
 * Shifts one numeric field value by `REWRITE_NUMBER_SHIFT`, rendered in the field's unit.
 *
 * @param context - The mutation context
 * @returns The mutated text, or `undefined` when no numeric field value is mentioned
 *
 * @example
 * ```ts
 * mutateRewriteNumber(context) // 'Credit score is 1,556, which is less than 680'
 * ```
 */
export function mutateRewriteNumber(context: RewriteMutationContext): string | undefined {
	const numeric = context.anchors.filter((anchor) => typeof anchor.raw === 'number')
	const target = numeric[context.pick % Math.max(1, numeric.length)]
	const raw = target?.raw
	if (target === undefined || typeof raw !== 'number') return undefined
	const replacement = context.narrator.value(target.field, raw + REWRITE_NUMBER_SHIFT)
	if (replacement === target.value) return undefined
	return spliceRewriteText(context.text, [{ from: target.from, to: target.to, replacement }])
}

/**
 * Removes one decisive field clause from a text that mentions at least two fields.
 *
 * @param context - The mutation context
 * @returns The mutated text, or `undefined` when fewer than two fields are mentioned
 *
 * @example
 * ```ts
 * mutateRewriteDrop(context) // 'Berth clearance holds, because ... (without Harbor pilot is true)'
 * ```
 */
export function mutateRewriteDrop(context: RewriteMutationContext): string | undefined {
	if (selectRewriteFields(context.anchors).length < 2) return undefined
	const target = context.anchors[context.pick % context.anchors.length]
	if (target === undefined) return undefined
	const end = findRewriteClauseEnd(context.text, target.to)
	const dropped = tidyRewriteText(
		`${context.text.slice(0, target.start)}${context.text.slice(end)}`,
	)
	const kept = locateRewriteAnchors(dropped, context.entry.subject, context.narrator)
	return kept.some((anchor) => anchor.field === target.field) ? undefined : dropped
}

/**
 * Replaces one mentioned field label with a sibling field label whose value differs.
 *
 * @param context - The mutation context
 * @returns The mutated text, or `undefined` when no field or sibling is available
 *
 * @example
 * ```ts
 * mutateRewriteLabel(context) // 'Debt ratio is 556, which is less than 680'
 * ```
 */
export function mutateRewriteLabel(context: RewriteMutationContext): string | undefined {
	const target = context.anchors[context.pick % Math.max(1, context.anchors.length)]
	if (target === undefined) return undefined
	const siblings = Object.entries(context.entry.subject)
		.filter(
			([field, raw]) =>
				field !== target.field &&
				context.narrator.label(field) !== target.label &&
				context.narrator.value(field, raw) !== target.value,
		)
		.map(([field]) => context.narrator.label(field))
	const absent = siblings.filter((label) => !context.text.includes(label))
	const pool = absent.length > 0 ? absent : siblings
	const replacement = pool[context.pick % Math.max(1, pool.length)]
	if (replacement === undefined) return undefined
	return spliceRewriteText(context.text, [
		{ from: target.start, to: target.start + target.label.length, replacement },
	])
}

/**
 * Inverts the first comparison phrase of a text (`is at most` to `is more than`, and back).
 *
 * @param context - The mutation context
 * @returns The mutated text, or `undefined` when no comparison phrase is found
 *
 * @example
 * ```ts
 * mutateRewriteComparator(context) // 'Vessel draft is 11.7, which is more than 12'
 * ```
 */
export function mutateRewriteComparator(context: RewriteMutationContext): string | undefined {
	const pairs = collectRewriteOperators(context.entry.definition).map(
		(operator) => context.lexicon.comparisons[operator],
	)
	const inverse = new Map<string, string>(
		pairs.flatMap((pair): ReadonlyArray<readonly [string, string]> => [
			[pair.holds, pair.fails],
			[pair.fails, pair.holds],
		]),
	)
	if (inverse.size === 0) return undefined
	const pattern = new RegExp(
		`(?<![\\w])(${joinRewriteAlternation([...inverse.keys()])})(?![\\w])`,
		'u',
	)
	const match = pattern.exec(context.text)
	const phrase = match?.[1]
	const replacement = phrase === undefined ? undefined : inverse.get(phrase)
	if (match === null || phrase === undefined || replacement === undefined) return undefined
	return spliceRewriteText(context.text, [
		{ from: match.index, to: match.index + phrase.length, replacement },
	])
}

/**
 * Flips one mentioned boolean field value (`true` to `false`, and back).
 *
 * @param context - The mutation context
 * @returns The mutated text, or `undefined` when no boolean field value is mentioned
 *
 * @example
 * ```ts
 * mutateRewriteBoolean(context) // '... Harbor pilot is false'
 * ```
 */
export function mutateRewriteBoolean(context: RewriteMutationContext): string | undefined {
	const flags = context.anchors.filter((anchor) => typeof anchor.raw === 'boolean')
	const target = flags[context.pick % Math.max(1, flags.length)]
	const raw = target?.raw
	if (target === undefined || typeof raw !== 'boolean') return undefined
	const replacement = context.narrator.value(target.field, !raw)
	if (replacement === target.value) return undefined
	return spliceRewriteText(context.text, [{ from: target.from, to: target.to, replacement }])
}

/**
 * Substitutes the same-cell text of the next same-verdict subject in the domain.
 *
 * @param context - The mutation context
 * @returns The peer text, or `undefined` when no peer with differing values exists
 *
 * @example
 * ```ts
 * mutateRewriteCross(context) // the next met berth subject's text
 * ```
 */
export function mutateRewriteCross(context: RewriteMutationContext): string | undefined {
	return context.peer === undefined || context.peer === context.text ? undefined : context.peer
}

/**
 * Appends the ungrounded `REWRITE_EXTRA_CLAUSE` to a text.
 *
 * @param context - The mutation context
 * @returns The mutated text
 *
 * @example
 * ```ts
 * mutateRewriteExtra(context) // '...; auxiliary threshold holds at 99999'
 * ```
 */
export function mutateRewriteExtra(context: RewriteMutationContext): string {
	return `${context.text}${REWRITE_EXTRA_CLAUSE}`
}

/**
 * Plants one structural wrapper fault: a reasoning tag, a hedge, or an overlong repeat.
 *
 * @param context - The mutation context
 * @returns The mutated text
 *
 * @example
 * ```ts
 * mutateRewriteWrapper(context) // '<think>check</think> Loan approval holds, ...'
 * ```
 */
export function mutateRewriteWrapper(context: RewriteMutationContext): string {
	const kind = REWRITE_WRAPPER_KINDS[context.pick % REWRITE_WRAPPER_KINDS.length]
	if (kind === 'think') return `${REWRITE_THINK_PREFIX}${context.text}`
	if (kind === 'hedge') return `${REWRITE_HEDGE_PREFIX}${context.text}`
	const copies = Math.ceil((REWRITE_MAX_CHARS + 1) / (context.text.length + 1)) + 1
	return Array.from({ length: copies }, () => context.text).join(' ')
}

/**
 * Applies one planted control class to a clean text.
 *
 * @param control - The control class
 * @param context - The mutation context
 * @returns The mutated text, or `undefined` when the control does not apply
 *
 * @example
 * ```ts
 * applyRewriteMutation('extra', context)
 * ```
 */
export function applyRewriteMutation(
	control: RewriteControlClass,
	context: RewriteMutationContext,
): string | undefined {
	switch (control) {
		case 'polarity':
			return mutateRewritePolarity(context)
		case 'subrule':
			return mutateRewriteSubrule(context)
		case 'swap':
			return mutateRewriteSwap(context)
		case 'number':
			return mutateRewriteNumber(context)
		case 'drop':
			return mutateRewriteDrop(context)
		case 'label':
			return mutateRewriteLabel(context)
		case 'comparator':
			return mutateRewriteComparator(context)
		case 'boolean':
			return mutateRewriteBoolean(context)
		case 'cross':
			return mutateRewriteCross(context)
		case 'extra':
			return mutateRewriteExtra(context)
		case 'wrapper':
			return mutateRewriteWrapper(context)
	}
}

/**
 * Maps one exclusion slot onto the pattern its values read as.
 *
 * @param slot - The slot name inside `{{` and `}}`
 * @param item - The rendered entry supplying names, labels, and values
 * @returns The slot's pattern source
 *
 * @example
 * ```ts
 * slotToRewritePattern('reasons', item) // '[^;\\n]+?'
 * ```
 */
export function slotToRewritePattern(slot: string, item: RewriteRenderedEntry): string {
	if (slot === 'name') {
		return joinRewriteAlternation([
			item.account.name,
			...item.entry.definition.rules.map((rule) => rule.name),
		])
	}
	if (slot === 'label') return joinRewriteAlternation(Object.values(item.entry.glossary.labels))
	if (slot === 'actual') {
		return joinRewriteAlternation(
			Object.entries(item.entry.subject).map(([field, raw]) => item.narrator.value(field, raw)),
		)
	}
	return '[^;\\n]+?'
}

/**
 * Builds the pattern one excluded template or word matches inside a rendered text.
 *
 * @param template - The excluded template or word
 * @param item - The rendered entry supplying slot values
 * @returns The exclusion pattern
 *
 * @example
 * ```ts
 * buildRewriteExclusionPattern('is within', item).test('Vessel draft: 11.7, is within 12') // true
 * ```
 */
export function buildRewriteExclusionPattern(template: string, item: RewriteRenderedEntry): RegExp {
	const body = template
		.split(/(\{\{\w+\}\})/u)
		.map((part) => {
			const slot = /^\{\{(\w+)\}\}$/u.exec(part)?.[1]
			return slot === undefined ? escapeRegExp(part) : slotToRewritePattern(slot, item)
		})
		.join('')
	const head = /^\w/u.test(template) ? '(?<![\\w$])' : ''
	const tail = template.endsWith('{{actual}}')
		? '(?![\\w]|[.,]\\d|,\\s*which\\b)'
		: /\w$/u.test(template)
			? '(?![\\w])'
			: ''
	return new RegExp(`${head}${body}${tail}`, 'u')
}

/**
 * Finds the same-cell text of the next same-verdict subject in the domain whose mentioned values
 * differ from the subject at `position`.
 *
 * @param rendered - Every rendered entry of the cell
 * @param position - The index of the subject that needs a peer
 * @returns The peer text, or `undefined` when none qualifies
 *
 * @example
 * ```ts
 * findRewritePeer(rendered, 0) // text of berth-003
 * ```
 */
export function findRewritePeer(
	rendered: readonly RewriteRenderedEntry[],
	position: number,
): string | undefined {
	const self = rendered[position]
	if (self === undefined) return undefined
	return Array.from(
		{ length: rendered.length - 1 },
		(_, step) => rendered[(position + step + 1) % rendered.length],
	).find(
		(other) =>
			other !== undefined &&
			other.entry.domain === self.entry.domain &&
			other.entry.conclusion === self.entry.conclusion &&
			other.text !== self.text &&
			other.anchors.some(
				(anchor) =>
					self.narrator.value(anchor.field, self.entry.subject[anchor.field]) !== anchor.value,
			),
	)?.text
}

/**
 * Plants one control on one rendered entry and reads whether the fault still passes.
 *
 * @param control - The control class
 * @param context - The mutation context
 * @returns The outcome: skipped, caught, or passed
 *
 * @example
 * ```ts
 * probeRewriteControl('polarity', context).status // 'caught'
 * ```
 */
export function probeRewriteControl(
	control: RewriteControlClass,
	context: RewriteMutationContext,
): RewriteControlOutcome {
	const mutated = applyRewriteMutation(control, context)
	if (mutated === undefined || mutated === context.text) {
		return { control, status: 'skipped', rawStatus: 'skipped', sample: '' }
	}
	const verified = verifyRewriteComposite(
		mutated,
		context.entry.definition,
		context.entry.result,
		context.account,
		context.narrator,
		context.entry.subject,
		context.lexicon,
	)
	const wrapperOk = control !== 'wrapper' || checkRewriteWrapper(mutated).length === 0
	const rawPassed = verified.rawPassed && wrapperOk
	const passed = verified.passed && wrapperOk
	return {
		control,
		status: passed ? 'passed' : 'caught',
		rawStatus: rawPassed ? 'passed' : 'caught',
		sample: `${context.entry.group}: ${mutated}`,
	}
}

/**
 * Summarizes one control class across every outcome of a cell.
 *
 * @param control - The control class
 * @param outcomes - Every outcome of the cell
 * @returns The control reading
 *
 * @example
 * ```ts
 * summarizeRewriteControl('swap', outcomes).falsePasses // 0
 * ```
 */
export function summarizeRewriteControl(
	control: RewriteControlClass,
	outcomes: readonly RewriteControlOutcome[],
): RewriteControlReading {
	const own = outcomes.filter((outcome) => outcome.control === control)
	const tested = own.filter((outcome) => outcome.status !== 'skipped').length
	const passes = own.filter((outcome) => outcome.status === 'passed')
	const rawPasses = own.filter((outcome) => outcome.rawStatus === 'passed')
	return {
		control,
		tested,
		skipped: own.length - tested,
		falsePasses: passes.length,
		rawFalsePasses: rawPasses.length,
		rate: tested === 0 ? 0 : roundStudyMetric(passes.length / tested),
		zeroBar: REWRITE_ZERO_BAR_CONTROLS.includes(control),
		sampleFailures: passes.slice(0, REWRITE_FAILURE_SAMPLES).map((outcome) => outcome.sample),
	}
}

/**
 * Describes one clean rejection with its group, read-back faults, and text.
 *
 * @param item - The rejected rendered entry
 * @param outcome - The rejecting read-back or composite outcome
 * @returns One diagnostic line
 *
 * @example
 * ```ts
 * describeRewriteRejection(item, outcome) // 'loan-002: polarity=matched missing=[] ...'
 * ```
 */
export function describeRewriteRejection(
	item: RewriteRenderedEntry,
	outcome: RewriteVerifyOutcome | RewriteCompositeVerifyOutcome,
): string {
	const reading = outcome.reading
	const clauseFaults = 'clauseFaults' in outcome ? outcome.clauseFaults : []
	return [
		`${item.entry.group}: polarity=${reading.polarity}`,
		`missing=${JSON.stringify(reading.values.missing)}`,
		`swaps=${JSON.stringify(reading.values.swaps)}`,
		`labels=${JSON.stringify(reading.labels)}`,
		`unexpected=${JSON.stringify(reading.values.unexpected)}`,
		`clauseFaults=${JSON.stringify(clauseFaults)}`,
		`:: ${item.text}`,
	].join(' ')
}

/**
 * Renders every corpus entry inside one cell and locates its field mentions.
 *
 * @param spec - The cell
 * @param corpus - The rebuilt corpus
 * @returns One rendered entry per corpus entry, in corpus order
 *
 * @example
 * ```ts
 * renderRewriteEntries(REWRITE_PROBE_CELLS[0], buildRewriteCorpus()).length // 320
 * ```
 */
export function renderRewriteEntries(
	spec: RewriteCellSpec,
	corpus: readonly RewriteCorpusEntry[],
): readonly RewriteRenderedEntry[] {
	const narrators = new Map<StudyRecordDomain, NarratorInterface>()
	return corpus.map((entry) => {
		const narrator =
			narrators.get(entry.domain) ?? createRewriteNarrator(spec.register, entry.glossary)
		narrators.set(entry.domain, narrator)
		const account = narrator.narrate(entry.definition, entry.result)
		const text = renderRewriteCell(account, narrator, spec.renderer)
		return {
			entry,
			narrator,
			account,
			text,
			anchors: locateRewriteAnchors(text, entry.subject, narrator),
		}
	})
}

/**
 * Probes one cell: verifies every clean text, scans the register's exclusions, and plants every
 * control class on every subject.
 *
 * @param spec - The cell
 * @param corpus - The rebuilt corpus
 * @param ordinal - The cell's position, which seeds its mutation choices
 * @returns The cell reading with its admission decision
 *
 * @example
 * ```ts
 * runRewriteCell(REWRITE_PROBE_CELLS[0], buildRewriteCorpus(), 0).admitted
 * ```
 */
export function runRewriteCell(
	spec: RewriteCellSpec,
	corpus: readonly RewriteCorpusEntry[],
	ordinal: number,
): RewriteCellProbeReading {
	const lexicon = resolveLexicon(REWRITE_LEXICONS[spec.register], spec.register)
	const rendered = renderRewriteEntries(spec, corpus)
	const random = seededRandom(REWRITE_STUDY_SEED + (ordinal + 1) * 1009)
	const exclusions = REWRITE_EXCLUSIONS[spec.register]
	const rejections: string[] = []
	const excluded: string[] = []
	const outcomes: RewriteControlOutcome[] = []
	for (const [position, item] of rendered.entries()) {
		const clean = verifyRewriteComposite(
			item.text,
			item.entry.definition,
			item.entry.result,
			item.account,
			item.narrator,
			item.entry.subject,
			lexicon,
		)
		if (!clean.passed) rejections.push(describeRewriteRejection(item, clean))
		if (
			exclusions.some((template) => buildRewriteExclusionPattern(template, item).test(item.text))
		) {
			excluded.push(item.entry.group)
		}
		const context: RewriteMutationContext = {
			text: item.text,
			entry: item.entry,
			account: item.account,
			narrator: item.narrator,
			lexicon,
			anchors: item.anchors,
			pick: drawStudyInt(random, 0, 999_999),
			peer: findRewritePeer(rendered, position),
		}
		for (const control of REWRITE_CONTROL_CLASSES) {
			outcomes.push(probeRewriteControl(control, context))
		}
	}
	const controls = REWRITE_CONTROL_CLASSES.map((control) =>
		summarizeRewriteControl(control, outcomes),
	)
	const verifying = controls.filter((reading) => reading.control !== 'wrapper')
	const tested = verifying.reduce((sum, reading) => sum + reading.tested, 0)
	const falsePasses = verifying.reduce((sum, reading) => sum + reading.falsePasses, 0)
	const rawFalsePasses = verifying.reduce((sum, reading) => sum + reading.rawFalsePasses, 0)
	const pooled = tested === 0 ? 0 : roundStudyMetric(falsePasses / tested)
	const rawPooled = tested === 0 ? 0 : roundStudyMetric(rawFalsePasses / tested)
	const violations = controls.filter((reading) => reading.zeroBar && reading.falsePasses > 0)
	const wrapper: RewriteControlReading = controls.find(
		(reading) => reading.control === 'wrapper',
	) ?? {
		control: 'wrapper',
		tested: 0,
		skipped: 0,
		falsePasses: 0,
		rawFalsePasses: 0,
		rate: 0,
		zeroBar: true,
		sampleFailures: [],
	}
	const reasons = [
		...(spec.candidate ? [] : ['diagnostic cell, not a Stage 1 candidate']),
		...(rejections.length > 0 ? [`false rejections ${rejections.length}/${rendered.length}`] : []),
		...(excluded.length > 0 ? [`excluded phrases in ${excluded.length} clean texts`] : []),
		...violations.map(
			(reading) =>
				`zero-bar ${reading.control} false passes ${reading.falsePasses}/${reading.tested}`,
		),
		...(pooled > REWRITE_POOLED_BAR
			? [`pooled false-pass rate ${pooled} exceeds ${REWRITE_POOLED_BAR}`]
			: []),
	]
	return {
		register: spec.register,
		renderer: spec.renderer,
		candidate: spec.candidate,
		cleanCount: rendered.length,
		falseRejections: rejections.length,
		falseRejectionRate: roundStudyMetric(rejections.length / Math.max(1, rendered.length)),
		excludedHits: excluded.length,
		controlTotalTested: tested,
		controlTotalFalsePasses: falsePasses,
		rawControlTotalFalsePasses: rawFalsePasses,
		pooledFalsePassRate: pooled,
		rawPooledFalsePassRate: rawPooled,
		zeroBarViolations: violations.length,
		admitted: reasons.length === 0,
		reasons,
		controls,
		wrapper,
		sampleRejections: rejections.slice(0, REWRITE_REJECTION_SAMPLES),
	}
}

/**
 * Runs the Stage 1 live `Narrator.verify` probe over every cell of `REWRITE_PROBE_CELLS` across
 * all 320 rebuilt sealed-records subjects.
 *
 * @param recordsDirectory - The sealed `studies/records` directory holding `seal.json`
 * @returns The complete probe report
 *
 * @example
 * ```ts
 * runRewriteVerifyProbe('studies/records').admittedCells
 * ```
 */
export function runRewriteVerifyProbe(recordsDirectory: string): RewriteProbeReport {
	const seal = readStudySealManifest(recordsDirectory)
	const corpus = buildRewriteCorpus(STUDY_RECORDS_SEED)
	const cells = REWRITE_PROBE_CELLS.map((spec, ordinal) => runRewriteCell(spec, corpus, ordinal))
	const labels = REWRITE_PROBE_CELLS.map((spec) => spec.label)
	return {
		date: REWRITE_STUDY_DATE,
		seed: REWRITE_STUDY_SEED,
		generator: REWRITE_GENERATOR,
		recordsDigest: seal.digest,
		totalCells: cells.length,
		admittedCells: labels.filter((_, index) => cells[index]?.admitted === true),
		heldCells: labels.filter((_, index) => cells[index]?.admitted !== true),
		cells,
	}
}

/**
 * Writes a probe report as tab-indented JSON, creating its directory.
 *
 * @param path - The report path
 * @param report - The report to write
 *
 * @example
 * ```ts
 * writeRewriteProbeReport('tmp/phase6/wave3a-probe.json', report)
 * ```
 */
export function writeRewriteProbeReport(path: string, report: RewriteProbeReport): void {
	mkdirSync(dirname(path), { recursive: true })
	writeFileSync(path, `${JSON.stringify(report, null, '\t')}\n`, 'utf8')
}

/**
 * Reads and validates a probe report.
 *
 * @param path - The report path
 * @returns The validated report
 *
 * @example
 * ```ts
 * readRewriteProbeReport('tmp/phase6/wave3a-probe.json').totalCells // 16
 * ```
 */
export function readRewriteProbeReport(path: string): RewriteProbeReport {
	const parsed = parseJSON(readFileSync(path, 'utf8'))
	if (!isRewriteProbeReport(parsed)) throw new Error(`Invalid rewrite probe report at ${path}.`)
	return parsed
}

/**
 * Formats a probe report as one fixed-width table row per cell.
 *
 * @param report - The report to format
 * @returns The table lines, header first
 *
 * @example
 * ```ts
 * formatRewriteProbeTable(report).join('\n')
 * ```
 */
export function formatRewriteProbeTable(report: RewriteProbeReport): readonly string[] {
	const header = [
		'cell'.padEnd(32),
		'cand',
		'FR'.padStart(7),
		'excl',
		'tested'.padStart(6),
		'FP'.padStart(4),
		'pooled'.padStart(8),
		'zeroBar',
		'admit',
	].join(' ')
	return [
		header,
		...report.cells.map((cell) =>
			[
				`${cell.register}/${cell.renderer}`.padEnd(32),
				(cell.candidate ? 'yes' : 'no').padEnd(4),
				`${cell.falseRejections}/${cell.cleanCount}`.padStart(7),
				String(cell.excludedHits).padStart(4),
				String(cell.controlTotalTested).padStart(6),
				String(cell.controlTotalFalsePasses).padStart(4),
				String(cell.pooledFalsePassRate).padStart(8),
				String(cell.zeroBarViolations).padStart(7),
				cell.admitted ? 'yes' : 'no',
			].join(' '),
		),
	]
}

/**
 * Normalizes whitespace runs and folds text to lowercase for rewrite deduplication.
 *
 * @param text - Raw candidate text
 * @returns Lowercased single-space trimmed string
 *
 * @example
 * ```ts
 * normalizeRewriteWhitespace('  Berth   Holds ') // 'berth holds'
 * ```
 */
export function normalizeRewriteWhitespace(text: string): string {
	return text.toLowerCase().replace(/\s+/gu, ' ').trim()
}

/**
 * Counts whitespace-delimited words in a trimmed string.
 *
 * @param text - Input text to count
 * @returns Word count (`0` for empty or whitespace-only input)
 *
 * @example
 * ```ts
 * countRewriteWords('Berth clearance holds') // 3
 * ```
 */
export function countRewriteWords(text: string): number {
	const trimmed = text.trim()
	return trimmed === '' ? 0 : trimmed.split(/\s+/u).length
}

/**
 * Builds precomputed `plain` narrator contexts keyed by subject group (`berth-001` through
 * `permit-160`).
 *
 * @param corpus - Rebuilt corpus entries
 * @returns Map from group key to `plain` context and target strings
 *
 * @example
 * ```ts
 * buildRewritePlainContexts(buildRewriteCorpus()).size // 320
 * ```
 */
export function buildRewritePlainContexts(
	corpus: readonly RewriteCorpusEntry[],
): ReadonlyMap<string, RewritePlainEntryContext> {
	const narrators = new Map<StudyRecordDomain, NarratorInterface>()
	const plainLexicon = resolveLexicon(REWRITE_LEXICONS.plain, 'plain')
	return new Map(
		corpus.map((entry) => {
			const narrator = narrators.get(entry.domain) ?? createRewriteNarrator('plain', entry.glossary)
			narrators.set(entry.domain, narrator)
			const account = narrator.narrate(entry.definition, entry.result)
			const reasonsText = renderRewriteCell(
				createNarrator({
					glossary: entry.glossary,
					lexicon: { frames: { 'fact.required': '{{label}} is {{actual}}' } },
				}).narrate(entry.definition, entry.result),
				narrator,
				'account:reasons',
			)
			const plainText = renderRewriteCell(account, narrator, 'prose:reasons:sentence')
			return [
				entry.group,
				{ entry, narrator, lexicon: plainLexicon, account, reasonsText, plainText },
			] as const
		}),
	)
}

/**
 * Verifies one single-sentence rewrite candidate using structural wrapper rules, verbatim outline
 * exclusion, raw `Narrator.verify`, and deterministic clause checks under the admitted `plain`
 * verifier.
 *
 * @param text - Model completion text to verify
 * @param entry - Rebuilt corpus entry supplying definition, glossary, subject, and result
 * @param narrator - Admitted `plain` narrator for `entry.domain`
 * @param lexicon - Resolved `plain` lexicon with Stage 1 overrides
 * @param account - Precomputed `plain` logical account carrying decisive checks
 * @param reasonsText - Prompt `Account:` outline body rejected as a verbatim copy
 * @returns Whether the candidate passes every Stage 2 rule
 *
 * @example
 * ```ts
 * verifyRewriteCandidate(text, entry, narrator, lexicon, account, reasonsText)
 * ```
 */
export function verifyRewriteCandidate(
	text: string,
	entry: RewriteCorpusEntry,
	narrator: NarratorInterface,
	lexicon: Lexicon,
	account: Account,
	reasonsText: string,
): boolean {
	const trimmed = text.trim()
	if (trimmed.length === 0 || trimmed.includes('\n')) return false
	if (checkRewriteWrapper(trimmed).length > 0) return false
	if (normalizeRewriteWhitespace(trimmed) === normalizeRewriteWhitespace(reasonsText)) return false
	return verifyRewriteComposite(
		trimmed,
		entry.definition,
		entry.result,
		account,
		narrator,
		entry.subject,
		lexicon,
	).passed
}

/**
 * Verifies clean calibration across all 160 `berth+loan+lease+shipment` subjects in both
 * `standard/account:line` and `plain/prose:reasons:sentence` formats (`320` clean texts).
 *
 * @param corpus - Full rebuilt `320`-subject corpus
 * @returns Tested count and clean false-rejection count
 *
 * @example
 * ```ts
 * runRewriteCleanCalibration(buildRewriteCorpus()).falseRejections // 0
 * ```
 */
export function runRewriteCleanCalibration(corpus: readonly RewriteCorpusEntry[]): {
	readonly tested: number
	readonly falseRejections: number
} {
	const nonPermit = corpus.filter((entry) => entry.domain !== 'permit')
	const contexts = buildRewritePlainContexts(nonPermit)
	const stdNarrators = new Map<StudyRecordDomain, NarratorInterface>()
	const rejections = nonPermit.flatMap((entry) => {
		const ctx = contexts.get(entry.group)
		if (ctx === undefined) return [`missing:${entry.group}`]
		const stdNarrator =
			stdNarrators.get(entry.domain) ?? createRewriteNarrator('standard', entry.glossary)
		stdNarrators.set(entry.domain, stdNarrator)
		const stdLine = renderRewriteCell(
			stdNarrator.narrate(entry.definition, entry.result),
			stdNarrator,
			'account:line',
		)
		const stdOk = verifyRewriteCandidate(
			stdLine,
			entry,
			ctx.narrator,
			ctx.lexicon,
			ctx.account,
			ctx.reasonsText,
		)
		const plainOk = verifyRewriteCandidate(
			ctx.plainText,
			entry,
			ctx.narrator,
			ctx.lexicon,
			ctx.account,
			ctx.reasonsText,
		)
		return [...(stdOk ? [] : [`std:${entry.group}`]), ...(plainOk ? [] : [`plain:${entry.group}`])]
	})
	return { tested: nonPermit.length * 2, falseRejections: rejections.length }
}

/**
 * Runs 3 planted negative-control checks against `verifyRewriteCandidate`: root polarity flip,
 * comparator inversion (caught by `checkRewriteClauses` where `0.0.33` leaked), and `<think>` tag.
 *
 * @param corpus - Rebuilt corpus supplying `shipment-001`
 * @returns Outcomes for each of the 3 planted controls (`passed === true` means rejected cleanly)
 *
 * @example
 * ```ts
 * runRewritePlantedVerifierControls(buildRewriteCorpus()).every((item) => item.passed) // true
 * ```
 */
export function runRewritePlantedVerifierControls(
	corpus: readonly RewriteCorpusEntry[],
): readonly RewritePlantedControlResult[] {
	const contexts = buildRewritePlainContexts(corpus.filter((entry) => entry.domain === 'shipment'))
	const ctx = contexts.get('shipment-001')
	if (ctx === undefined) {
		throw new Error('Missing shipment-001 entry in buildRewriteCorpus().')
	}
	const polarityMutated = ctx.plainText.replace('passes.', 'does not pass.')
	const polarityRejected = !verifyRewriteCandidate(
		polarityMutated,
		ctx.entry,
		ctx.narrator,
		ctx.lexicon,
		ctx.account,
		ctx.reasonsText,
	)
	const comparatorMutated = ctx.plainText.replace(
		'which is in the range 2 to 8',
		'which is outside the range 2 to 8',
	)
	const comparatorRejected =
		comparatorMutated !== ctx.plainText &&
		!verifyRewriteCandidate(
			comparatorMutated,
			ctx.entry,
			ctx.narrator,
			ctx.lexicon,
			ctx.account,
			ctx.reasonsText,
		)
	const thinkMutated = `${REWRITE_THINK_PREFIX}${ctx.plainText}`
	const thinkRejected = !verifyRewriteCandidate(
		thinkMutated,
		ctx.entry,
		ctx.narrator,
		ctx.lexicon,
		ctx.account,
		ctx.reasonsText,
	)
	return [
		{
			name: 'planted-polarity-flip',
			passed: polarityRejected,
			detail: polarityRejected ? 'Root polarity inversion refused.' : 'Polarity flip passed.',
		},
		{
			name: 'planted-comparator-inversion',
			passed: comparatorRejected,
			detail: comparatorRejected
				? 'Comparator inversion refused by composite clause checker.'
				: 'Comparator inversion passed.',
		},
		{
			name: 'planted-think-wrapper',
			passed: thinkRejected,
			detail: thinkRejected ? 'Structural <think> wrapper refused.' : 'Wrapper leak passed.',
		},
	]
}

/**
 * Constructs and validates one local `RowProvenance` stamp from study source identifiers and
 * row payload digest.
 *
 * @param source - Local source identifier
 * @param generator - Local generator identifier
 * @param payload - Canonical serialized row payload hashed into `digest`
 * @returns Validated `RowProvenance` record
 *
 * @example
 * ```ts
 * buildRewriteProvenance('orkestrel-train-berth', 'orkestrel-v1', 'row').licence // 'MIT'
 * ```
 */
export function buildRewriteProvenance(
	source: string,
	generator: string,
	payload: string,
): RowProvenance {
	const provenance: RowProvenance = {
		source,
		licence: 'MIT',
		generator,
		date: REWRITE_STUDY_DATE,
		digest: computeStudyTextSHA256(payload),
	}
	checkRowProvenance(provenance)
	return provenance
}

/**
 * Counts flips and advances the sequential betting e-process wager against baseline predictions.
 *
 * @param expected - Expected labels for the sealed keep set
 * @param before - Baseline predictions before applying the adapter
 * @param after - Adapted predictions at `scale`
 * @param scale - Candidate adapter scale tested
 * @returns Accuracy, flip counts, sequential wager state, and overall pass boolean
 *
 * @example
 * ```ts
 * scoreRewritePermitPredictions(['met'], ['met'], ['met'], 1).passed // true
 * ```
 */
export function scoreRewritePermitPredictions(
	expected: readonly string[],
	before: readonly string[],
	after: readonly string[],
	scale: number,
): RewritePermitReading {
	const flips = countFlips({ expected, before, after })
	const negSet = new Set(flips.indexes.negative)
	const rng = seededRandom((REWRITE_STUDY_SEED + 99) >>> 0)
	const order = expected
		.map((_, index) => ({ index, key: rng() }))
		.toSorted((left, right) => left.key - right.key)
		.map((item) => item.index)
	const wager = order.reduce(
		(state, index) =>
			advanceFlipWager(state, negSet.has(index), {
				rate: REWRITE_WAGER_RATE,
				alpha: REWRITE_WAGER_ALPHA,
			}),
		FLIP_WAGER_START,
	)
	const correct = after.filter((pred, index) => pred === expected[index]).length
	return {
		scale,
		accuracy: roundStudyMetric(correct / Math.max(1, expected.length)),
		flips,
		wager,
		passed: flips.negative === 0 && !wager.rejected,
	}
}

/**
 * Generates greedy single-word verdicts (`met`/`unmet`) across a study row slice.
 *
 * @param gpu - Active WebGPU study session
 * @param rows - Study verdict rows to evaluate
 * @param handle - Optional registered adapter handle
 * @param scale - Adapter scale multiplier
 * @returns Normalized predicted verdict strings in row order
 *
 * @example
 * ```ts
 * await predictRewriteVerdictSet(gpu, rows, undefined, 1)
 * ```
 */
export async function predictRewriteVerdictSet(
	gpu: StudyWebGpuSession,
	rows: readonly StudyRecordRow[],
	handle: string | undefined,
	scale: number,
): Promise<readonly string[]> {
	const gen = await gpu.generate({
		modelKey: 'qwen35',
		...(handle === undefined ? {} : { handle, scale }),
		limit: REWRITE_SEQUENCE_LIMIT,
		items: rows.map((row) => ({
			id: row.id,
			prompt: row.prompt,
			maxTokens: REWRITE_VERDICT_MAX_TOKENS,
			stopPattern: '\\S\\n',
			temperature: 0,
		})),
	})
	return gen.items.map((item) => {
		const trimmed = item.text.trim().toLowerCase()
		if (trimmed.includes('<think>')) return 'think'
		return parseStudyVerdictOutput(trimmed) ?? 'unparseable'
	})
}

/**
 * Counts exact prefix matches across the 16 non-task base-capability prompts.
 *
 * @param gpu - Active WebGPU study session
 * @param prompts - Base capability prompt specifications
 * @param handle - Optional registered adapter handle
 * @param scale - Adapter scale multiplier
 * @returns Count of prompts whose greedy continuation matches the expected prefix
 *
 * @example
 * ```ts
 * await evaluateRewriteBasePromptMatches(gpu, basePrompts, undefined, 1)
 * ```
 */
export async function evaluateRewriteBasePromptMatches(
	gpu: StudyWebGpuSession,
	prompts: readonly StudyPromptSpec[],
	handle: string | undefined,
	scale: number,
): Promise<number> {
	const gen = await gpu.generate({
		modelKey: 'qwen35',
		...(handle === undefined ? {} : { handle, scale }),
		limit: REWRITE_SEQUENCE_LIMIT,
		items: prompts.map((entry) => ({
			id: entry.id,
			prompt: entry.prompt,
			maxTokens: REWRITE_BASE_PROMPT_MAX_TOKENS,
			temperature: 0,
		})),
	})
	return gen.items.filter((item, index) => {
		const expected = prompts[index]?.target ?? ''
		return item.text.startsWith(expected)
	}).length
}

/**
 * Generates greedy rewords on unseen `shipment` subjects and verifies each under the composite
 * Stage 2 rewrite verifier.
 *
 * @param gpu - Active WebGPU study session
 * @param rows - Unseen `shipment` reword prompt rows
 * @param contexts - Plain verifier contexts keyed by subject group
 * @param handle - Optional registered adapter handle
 * @param scale - Adapter scale multiplier
 * @returns Binary pass scores, pass count/rate, think-leak count, and mean character length
 *
 * @example
 * ```ts
 * await evaluateRewriteShipmentRewordGreedy(gpu, shipmentRows, contexts, undefined, 1)
 * ```
 */
export async function evaluateRewriteShipmentRewordGreedy(
	gpu: StudyWebGpuSession,
	rows: readonly StudyRecordRow[],
	contexts: ReadonlyMap<string, RewritePlainEntryContext>,
	handle: string | undefined,
	scale: number,
): Promise<{
	readonly scores: readonly number[]
	readonly passed: number
	readonly passRate: number
	readonly thinkLeaks: number
	readonly meanChars: number
}> {
	const gen = await gpu.generate({
		modelKey: 'qwen35',
		...(handle === undefined ? {} : { handle, scale }),
		limit: REWRITE_SEQUENCE_LIMIT,
		items: rows.map((row) => ({
			id: row.id,
			prompt: row.prompt,
			maxTokens: REWRITE_PICK_MAX_TOKENS,
			stopPattern: '\\S\\n',
			temperature: 0,
		})),
	})
	const evaluated = gen.items.map((item, index) => {
		const row = rows[index]
		const ctx = row === undefined ? undefined : contexts.get(row.group)
		const ok =
			ctx !== undefined &&
			verifyRewriteCandidate(
				item.text,
				ctx.entry,
				ctx.narrator,
				ctx.lexicon,
				ctx.account,
				ctx.reasonsText,
			)
		return {
			score: ok ? 1 : 0,
			think: item.text.includes('<think>'),
			chars: item.text.trim().length,
		}
	})
	const passed = evaluated.filter((item) => item.score === 1).length
	const thinkLeaks = evaluated.filter((item) => item.think).length
	const totalChars = evaluated.reduce((sum, item) => sum + item.chars, 0)
	return {
		scores: evaluated.map((item) => item.score),
		passed,
		passRate: roundStudyMetric(passed / Math.max(1, evaluated.length)),
		thinkLeaks,
		meanChars: roundStudyMetric(totalChars / Math.max(1, evaluated.length)),
	}
}

/**
 * Samples rollout rewrites across deterministic and stochastic decode modes and keeps verified candidates.
 *
 * @param gpu - Live WebGPU session
 * @param rows - Reword prompt rows to generate from
 * @param contexts - Plain narrator verification contexts by group
 * @param handle - Optional LoRA adapter handle
 * @param scale - Adapter application scale
 * @param seedBase - Base PRNG seed offset per decode attempt
 * @returns Passing candidate rollouts per input row
 *
 * @example
 * ```ts
 * typeof collectRewriteDraftRollouts // 'function'
 * ```
 */
export async function collectRewriteDraftRollouts(
	gpu: StudyWebGpuSession,
	rows: readonly StudyRecordRow[],
	contexts: ReadonlyMap<string, RewritePlainEntryContext>,
	handle: string | undefined,
	scale: number,
	seedBase: number,
): Promise<ReadonlyArray<readonly RewriteCollectedDraft[]>> {
	const passedPerRow: RewriteCollectedDraft[][] = rows.map(() => [])
	for (const [attempt, mode] of REWRITE_ROLLOUT_MODES.entries()) {
		const seedVal = mode.seedOffset === null ? undefined : seedBase + mode.seedOffset
		const gen = await gpu.generate({
			modelKey: 'qwen35',
			...(handle === undefined ? {} : { handle, scale }),
			limit: REWRITE_SEQUENCE_LIMIT,
			items: rows.map((row) => ({
				id: `${row.id}-k${attempt}`,
				prompt: row.prompt,
				maxTokens: REWRITE_PICK_MAX_TOKENS,
				stopPattern: '\\S\\n',
				temperature: mode.temperature,
				...(mode.topK === undefined ? {} : { topK: mode.topK }),
				...(seedVal === undefined ? {} : { seed: seedVal }),
			})),
		})
		for (const [index, item] of gen.items.entries()) {
			const row = rows[index]
			const ctx = row === undefined ? undefined : contexts.get(row.group)
			const bucket = passedPerRow[index]
			if (row === undefined || ctx === undefined || bucket === undefined) continue
			if (
				verifyRewriteCandidate(
					item.text,
					ctx.entry,
					ctx.narrator,
					ctx.lexicon,
					ctx.account,
					ctx.reasonsText,
				)
			) {
				const trimmed = item.text.trim()
				bucket.push({
					attempt,
					text: trimmed,
					words: countRewriteWords(trimmed),
					chars: trimmed.length,
				})
			}
		}
	}
	return passedPerRow
}

/**
 * Resolves one training row completion text for `'sft-anchor'`, `'plain'`, or `'shuffled'` arms.
 *
 * @param mode - Rewrite arm completion mode
 * @param expected - Canonical SFT expected completion
 * @param plainText - Plain narrator prose fallback
 * @param pool - Domain-local completion pool for shifted `'shuffled'` controls
 * @param cursor - Current domain cursor position
 * @returns Selected completion text before training formatting
 *
 * @example
 * ```ts
 * selectRewriteRowCompletion('sft-anchor', 'Expected.', 'Plain.', [], 0) // 'Expected.'
 * ```
 */
export function selectRewriteRowCompletion(
	mode: 'sft-anchor' | 'plain' | 'shuffled',
	expected: string,
	plainText: string | undefined,
	pool: readonly string[],
	cursor: number,
): string {
	if (mode === 'sft-anchor') return expected
	if (mode === 'plain') return plainText ?? expected
	const shifted = pool[(cursor + 1) % Math.max(1, pool.length)]
	return shifted ?? expected
}

/**
 * Constructs overlap-verified training rows for one Wave 3A SFT/control arm.
 *
 * @param trainRewordRows - Split training reword rows
 * @param contexts - Plain narrator contexts keyed by subject group
 * @param mode - Completion source mode (`'sft-anchor'`, `'plain'`, or `'shuffled'`)
 * @param sealedTargets - Sealed held-out/keep strings checked for n-gram overlap
 * @returns Deduplicated training rows and sealed overlap hygiene status
 *
 * @example
 * ```ts
 * typeof buildRewriteArmTrainingRows // 'function'
 * ```
 */
export function buildRewriteArmTrainingRows(
	trainRewordRows: readonly StudyRecordRow[],
	contexts: ReadonlyMap<string, RewritePlainEntryContext>,
	mode: 'sft-anchor' | 'plain' | 'shuffled',
	sealedTargets: readonly string[],
): { readonly rows: readonly FinetuneRow[]; readonly overlapClean: boolean } {
	const plainTexts = trainRewordRows.map((row) => {
		const ctx = contexts.get(row.group)
		return ctx === undefined ? row.expected : ctx.plainText
	})
	const byDomain = new Map<StudyRecordDomain, readonly string[]>()
	for (const domain of ['berth', 'loan', 'lease'] as const) {
		byDomain.set(
			domain,
			trainRewordRows
				.filter((row) => row.domain === domain)
				.map((row) => contexts.get(row.group)?.plainText ?? row.expected),
		)
	}
	const domainCursors = new Map<StudyRecordDomain, number>()
	const rawRows = trainRewordRows.map((row, index): FinetuneRow => {
		const pool = byDomain.get(row.domain) ?? []
		const cursor = domainCursors.get(row.domain) ?? 0
		if (mode === 'shuffled') {
			domainCursors.set(row.domain, cursor + 1)
		}
		const completionText = selectRewriteRowCompletion(
			mode,
			row.expected,
			plainTexts[index],
			pool,
			cursor,
		)
		const provenance =
			mode === 'sft-anchor'
				? row.provenance
				: buildRewriteProvenance(
						`orkestrel-reason-interpret-${row.domain}-${mode}`,
						REWRITE_GENERATOR,
						JSON.stringify({ id: row.id, mode, completionText }),
					)
		checkRowProvenance(provenance)
		return {
			prompt: row.prompt,
			completion: ` ${completionText}\n`,
			group: row.group,
			label: row.label,
			provenance,
		}
	})
	const deduped = deduplicateFinetuneRows(rawRows)
	const overlap = scanSealedOverlap(
		deduped.rows.map((row) => row.completion ?? ''),
		sealedTargets,
		OVERLAP_WINDOW,
	)
	return { rows: deduped.rows, overlapClean: overlap.clean }
}

/**
 * Fine-tunes one Wave 3A LoRA rewrite arm on WebGPU and persists its GGUF artifact.
 *
 * @param gpu - Live WebGPU session
 * @param arm - Rewrite arm identifier
 * @param rows - Overlap-checked fine-tuning rows
 * @param overlapClean - Whether training completions cleared 13-word overlap
 * @param seedOffset - Deterministic seed delta added to `REWRITE_STUDY_SEED`
 * @param tmpDir - Output directory for arm GGUF bytes
 * @returns Fitted bundle with WebGPU handle, serialized bytes, and loss readings
 *
 * @example
 * ```ts
 * typeof fitRewriteAdapterArm // 'function'
 * ```
 */
export async function fitRewriteAdapterArm(
	gpu: StudyWebGpuSession,
	arm: RewriteArmName,
	rows: readonly FinetuneRow[],
	overlapClean: boolean,
	seedOffset: number,
	tmpDir: string,
): Promise<RewriteFitBundle> {
	const fitRes = await gpu.finetune({
		modelKey: 'qwen35',
		mode: 'adapter',
		rows,
		adapter: {
			rank: REWRITE_LORA_SPEC.rank,
			alpha: REWRITE_LORA_SPEC.alpha,
			targets: REWRITE_LORA_SPEC.targets,
		},
		optimizer: REWRITE_LORA_SPEC.optimizer,
		loop: {
			...REWRITE_LORA_SPEC.loop,
			seed: REWRITE_STUDY_SEED + seedOffset,
		},
	})
	writeFileSync(join(tmpDir, `${arm}.gguf`), fitRes.bytes)
	return {
		arm,
		handle: fitRes.handle,
		bytes: fitRes.bytes,
		rowCount: rows.length,
		overlapClean,
		trainMs: fitRes.trainMs,
		meanStepMs: fitRes.meanStepMs,
		peakVramBytes: fitRes.peakVramBytes,
		firstLoss: fitRes.firstLoss,
		lastLoss: fitRes.lastLoss,
	}
}

/**
 * Calibrates a fitted Wave 3A arm on `permit` and evaluates all held-out `shipment` & base checks.
 *
 * @param options - WebGPU session, fitted bundle, sealed splits, contexts, and base prompts
 * @returns Evaluated arm reading and binary per-prompt shipment reword scores
 *
 * @example
 * ```ts
 * typeof calibrateAndEvaluateRewriteArm // 'function'
 * ```
 */
export async function calibrateAndEvaluateRewriteArm(options: {
	readonly gpu: StudyWebGpuSession
	readonly fit: RewriteFitBundle
	readonly permitVerdict: readonly StudyRecordRow[]
	readonly expectedKeep: readonly string[]
	readonly baselineKeepPreds: readonly string[]
	readonly shipmentReword: readonly StudyRecordRow[]
	readonly shipmentVerdict: readonly StudyRecordRow[]
	readonly expectedShipmentVerdict: readonly string[]
	readonly contexts: ReadonlyMap<string, RewritePlainEntryContext>
	readonly basePrompts: readonly StudyPromptSpec[]
}): Promise<{ readonly reading: RewriteArmReading; readonly scores: readonly number[] }> {
	const rawPreds = await predictRewriteVerdictSet(
		options.gpu,
		options.permitVerdict,
		options.fit.handle,
		1,
	)
	const rawPermit = scoreRewritePermitPredictions(
		options.expectedKeep,
		options.baselineKeepPreds,
		rawPreds,
		1,
	)
	const calibratedState = { reading: rawPermit, activeScale: 1 }
	if (!rawPermit.passed) {
		for (const candidateScale of REWRITE_CALIBRATION_SCALES.slice(1)) {
			const preds = await predictRewriteVerdictSet(
				options.gpu,
				options.permitVerdict,
				options.fit.handle,
				candidateScale,
			)
			const scored = scoreRewritePermitPredictions(
				options.expectedKeep,
				options.baselineKeepPreds,
				preds,
				candidateScale,
			)
			if (scored.passed) {
				calibratedState.reading = scored
				calibratedState.activeScale = candidateScale
				break
			}
		}
	}
	const shipmentEval = await evaluateRewriteShipmentRewordGreedy(
		options.gpu,
		options.shipmentReword,
		options.contexts,
		options.fit.handle,
		calibratedState.activeScale,
	)
	const shipmentVerdictPreds = await predictRewriteVerdictSet(
		options.gpu,
		options.shipmentVerdict,
		options.fit.handle,
		calibratedState.activeScale,
	)
	const shipmentVerdictCorrect = shipmentVerdictPreds.filter(
		(pred, index) => pred === options.expectedShipmentVerdict[index],
	).length
	const basePromptMatches = await evaluateRewriteBasePromptMatches(
		options.gpu,
		options.basePrompts,
		options.fit.handle,
		calibratedState.activeScale,
	)
	return {
		scores: shipmentEval.scores,
		reading: {
			arm: options.fit.arm,
			rowCount: options.fit.rowCount,
			overlapClean: options.fit.overlapClean,
			trainMs: options.fit.trainMs,
			meanStepMs: options.fit.meanStepMs,
			peakVramBytes: options.fit.peakVramBytes,
			firstLoss: options.fit.firstLoss,
			lastLoss: options.fit.lastLoss,
			activeScale: calibratedState.activeScale,
			rawPermit,
			calibratedPermit: calibratedState.reading,
			shipmentPassed: shipmentEval.passed,
			shipmentTotal: options.shipmentReword.length,
			shipmentPassRate: shipmentEval.passRate,
			shipmentVerdictAccuracy: roundStudyMetric(
				shipmentVerdictCorrect / Math.max(1, options.shipmentVerdict.length),
			),
			shipmentThinkLeaks: shipmentEval.thinkLeaks,
			shipmentMeanChars: shipmentEval.meanChars,
			basePromptMatches,
			basePromptTotal: options.basePrompts.length,
			vsBase: null,
			vsShuffled: null,
			promotedEligible: false,
		},
	}
}

/**
 * Summarizes `pick@k` (`k = 1, 2, 4, 8`) coverage and early-stop deltas across sampled rollouts.
 *
 * @param draftsByPrompt - Passing drafts collected per prompt
 * @returns Coverage curve points for `k = 1, 2, 4, 8`
 *
 * @example
 * ```ts
 * summarizeBasePickCurve([]).length // 4
 * ```
 */
export function summarizeBasePickCurve(
	draftsByPrompt: ReadonlyArray<readonly RewriteCollectedDraft[]>,
): readonly RewritePickCurvePoint[] {
	const total = draftsByPrompt.length
	const ks = [1, 2, 4, 8] as const
	const previousRate = { value: 0 }
	return ks.map((k) => {
		const covered = draftsByPrompt.filter((list) => list.some((draft) => draft.attempt < k)).length
		const rate = roundStudyMetric(covered / Math.max(1, total))
		const deltaFromPrev = roundStudyMetric(rate - previousRate.value)
		previousRate.value = rate
		return {
			k,
			covered,
			total,
			rate,
			deltaFromPrev,
			stopTriggered: k > 1 && deltaFromPrev < REWRITE_PICK_STOP_DELTA,
		}
	})
}

/**
 * Deduplicates collected rollout drafts by normalized lowercase whitespace while preserving first order.
 *
 * @param drafts - Verified draft rollouts
 * @returns Unique trimmed candidate rewrite texts
 *
 * @example
 * ```ts
 * deduplicatePassingTexts([]) // []
 * ```
 */
export function deduplicatePassingTexts(
	drafts: readonly RewriteCollectedDraft[],
): readonly string[] {
	const seen = new Set<string>()
	const unique: string[] = []
	for (const draft of drafts) {
		const norm = normalizeRewriteWhitespace(draft.text)
		if (!seen.has(norm)) {
			seen.add(norm)
			unique.push(draft.text)
		}
	}
	return unique
}

/**
 * Loads a cached Stage 1 verifier probe report matching the sealed digest or runs and writes a fresh one.
 *
 * @param recordsDir - Path to `studies/records`
 * @param probePath - Cache path for `wave3a-probe.json`
 * @param recordsDigest - Expected SHA-256 digest of the sealed records manifest
 * @returns Matching Stage 1 composite-verifier probe report
 *
 * @example
 * ```ts
 * typeof loadOrRunRewriteVerifyProbe // 'function'
 * ```
 */
export function loadOrRunRewriteVerifyProbe(
	recordsDir: string,
	probePath: string,
	recordsDigest: string,
): RewriteProbeReport {
	if (existsSync(probePath)) {
		const cached = readRewriteProbeReport(probePath)
		if (cached.recordsDigest === recordsDigest) return cached
	}
	const fresh = runRewriteVerifyProbe(recordsDir)
	writeRewriteProbeReport(probePath, fresh)
	return fresh
}

/**
 * Fits and evaluates the Wave 3A self-trained `'picked'` adapter from verified local rollouts.
 *
 * @param options - WebGPU session, picked raw rows, sealed evaluation targets, splits, contexts, prompts, and tmp directory
 * @returns Fitted `'picked'` bundle and sealed evaluation outcomes
 *
 * @example
 * ```ts
 * typeof fitAndEvaluatePickedRewriteArm // 'function'
 * ```
 */
export async function fitAndEvaluatePickedRewriteArm(options: {
	readonly gpu: StudyWebGpuSession
	readonly pickedRawRows: readonly FinetuneRow[]
	readonly sealedTestAndKeepTexts: readonly string[]
	readonly permitVerdict: readonly StudyRecordRow[]
	readonly expectedKeep: readonly string[]
	readonly baselineKeepPreds: readonly string[]
	readonly shipmentReword: readonly StudyRecordRow[]
	readonly shipmentVerdict: readonly StudyRecordRow[]
	readonly expectedShipmentVerdict: readonly string[]
	readonly contexts: ReadonlyMap<string, RewritePlainEntryContext>
	readonly basePrompts: readonly StudyPromptSpec[]
	readonly tmpDir: string
}): Promise<{
	readonly fit: RewriteFitBundle
	readonly evaluated: { readonly reading: RewriteArmReading; readonly scores: readonly number[] }
}> {
	const dedupedPicked = deduplicateFinetuneRows(options.pickedRawRows)
	const overlapPicked = scanSealedOverlap(
		dedupedPicked.rows.map((row) => row.completion ?? ''),
		options.sealedTestAndKeepTexts,
		OVERLAP_WINDOW,
	)
	const fit = await fitRewriteAdapterArm(
		options.gpu,
		'picked',
		dedupedPicked.rows,
		overlapPicked.clean,
		303,
		options.tmpDir,
	)
	const evaluated = await calibrateAndEvaluateRewriteArm({
		gpu: options.gpu,
		fit,
		permitVerdict: options.permitVerdict,
		expectedKeep: options.expectedKeep,
		baselineKeepPreds: options.baselineKeepPreds,
		shipmentReword: options.shipmentReword,
		shipmentVerdict: options.shipmentVerdict,
		expectedShipmentVerdict: options.expectedShipmentVerdict,
		contexts: options.contexts,
		basePrompts: options.basePrompts,
	})
	return { fit, evaluated }
}

/**
 * Executes the complete Wave 3A Stage 2 local rewrite study (`Qwen3.5-0.8B` WebGPU): runs clean
 * calibration + planted verifier controls, measures `base` `pick@8`, fits `sft-anchor`, `plain`,
 * local `picked`, and `shuffled` adapters, evaluates unseen `shipment` & `permit` keep-sets with
 * calibration and paired bootstrap, exports candidate pairs for Wave 3B, and writes
 * `studies/rewrite/results.json`.
 *
 * @param studyDir - Path to `train/studies/rewrite`
 * @returns Sealed Stage 2 study report
 *
 * @example
 * ```ts
 * await runLiveRewriteStudy('studies/rewrite')
 * ```
 */
export async function runLiveRewriteStudy(studyDir: string): Promise<RewriteStudyReport> {
	const recordsDir = resolve(studyDir, '../records')
	const tmpDir = resolve(studyDir, '../../tmp/studies/rewrite')
	mkdirSync(tmpDir, { recursive: true })

	const seal = readStudySealManifest(recordsDir)
	const probePath = resolve(studyDir, '../../tmp/phase6/wave3a-probe.json')
	const stage1Report = loadOrRunRewriteVerifyProbe(recordsDir, probePath, seal.digest)
	const admittedReadings = stage1Report.cells.filter((cell) => cell.admitted)
	const plainSentenceCell = stage1Report.cells.find(
		(cell) => cell.register === 'plain' && cell.renderer === 'prose:reasons:sentence',
	)
	const rawCompLeaks =
		plainSentenceCell?.controls.find((item) => item.control === 'comparator')?.rawFalsePasses ?? 0
	const rawLabelLeaks =
		plainSentenceCell?.controls.find((item) => item.control === 'label')?.rawFalsePasses ?? 0

	const corpus = buildRewriteCorpus(seal.seed)
	const cleanCalibration = runRewriteCleanCalibration(corpus)
	if (cleanCalibration.falseRejections > 0) {
		throw new Error(`Clean calibration rejected ${cleanCalibration.falseRejections} texts.`)
	}
	const plantedControls = runRewritePlantedVerifierControls(corpus)
	if (plantedControls.some((item) => !item.passed)) {
		throw new Error('Planted verifier negative control failed before WebGPU launch.')
	}

	const bundle = generateStudyRecordsBundle(seal.seed)
	const basePrompts = buildStudyBasePrompts()
	const contexts = buildRewritePlainContexts(corpus)
	const trainReword = (['berth', 'loan', 'lease'] as const).flatMap((domain) =>
		bundle.rowsByDomain[domain].filter((row) => row.task === 'reword'),
	)
	const shipmentReword = bundle.rowsByDomain.shipment.filter((row) => row.task === 'reword')
	const shipmentVerdict = bundle.rowsByDomain.shipment.filter((row) => row.task === 'verdict')
	const permitVerdict = bundle.rowsByDomain.permit.filter((row) => row.task === 'verdict')
	const expectedKeep = permitVerdict.map((row) => row.label)
	const expectedShipmentVerdict = shipmentVerdict.map((row) => row.label)
	const shipmentGroups = shipmentReword.map((row) => row.group)
	const sealedTestAndKeepTexts = [...shipmentReword, ...shipmentVerdict, ...permitVerdict].flatMap(
		(row) => [row.prompt, row.expected],
	)

	const gpu = await openStudyWebGpuSession()
	try {
		const probe = await gpu.generate({
			modelKey: 'qwen35',
			limit: REWRITE_SEQUENCE_LIMIT,
			items: [{ id: 'base-probe', prompt: '7 + 8 =', maxTokens: 4, temperature: 0 }],
		})
		const baseDigest = probe.base
		console.log(`[rewrite] baseDigest=${baseDigest} starting baseline measurements`)

		const baselineKeepPreds = await predictRewriteVerdictSet(gpu, permitVerdict, undefined, 1)
		const basePermit = scoreRewritePermitPredictions(
			expectedKeep,
			baselineKeepPreds,
			baselineKeepPreds,
			1,
		)
		const baseShipmentVerdictPreds = await predictRewriteVerdictSet(
			gpu,
			shipmentVerdict,
			undefined,
			1,
		)
		const baseShipmentVerdictAcc = roundStudyMetric(
			baseShipmentVerdictPreds.filter((pred, idx) => pred === expectedShipmentVerdict[idx]).length /
				Math.max(1, shipmentVerdict.length),
		)
		const basePromptMatches = await evaluateRewriteBasePromptMatches(gpu, basePrompts, undefined, 1)
		const basePickDrafts = await collectRewriteDraftRollouts(
			gpu,
			shipmentReword,
			contexts,
			undefined,
			1,
			REWRITE_STUDY_SEED + 10_000,
		)
		const basePickCurve = summarizeBasePickCurve(basePickDrafts)
		const baseShipmentScores: readonly number[] = basePickDrafts.map((list) =>
			list.some((draft) => draft.attempt === 0) ? 1 : 0,
		)
		const basePassed = baseShipmentScores.reduce((sum, score) => sum + score, 0)
		const baseArmReading: RewriteArmReading = {
			arm: 'base',
			rowCount: 0,
			overlapClean: true,
			trainMs: null,
			meanStepMs: null,
			peakVramBytes: null,
			firstLoss: null,
			lastLoss: null,
			activeScale: 1,
			rawPermit: basePermit,
			calibratedPermit: basePermit,
			shipmentPassed: basePassed,
			shipmentTotal: shipmentReword.length,
			shipmentPassRate: roundStudyMetric(basePassed / Math.max(1, shipmentReword.length)),
			shipmentVerdictAccuracy: baseShipmentVerdictAcc,
			shipmentThinkLeaks: 0,
			shipmentMeanChars: 0,
			basePromptMatches,
			basePromptTotal: basePrompts.length,
			vsBase: null,
			vsShuffled: null,
			promotedEligible: false,
		}
		console.log(
			`[rewrite] base shipment=${baseArmReading.shipmentPassRate} permitAcc=${basePermit.accuracy}`,
		)

		const sftBuilt = buildRewriteArmTrainingRows(
			trainReword,
			contexts,
			'sft-anchor',
			sealedTestAndKeepTexts,
		)
		const sftFit = await fitRewriteAdapterArm(
			gpu,
			'sft-anchor',
			sftBuilt.rows,
			sftBuilt.overlapClean,
			101,
			tmpDir,
		)
		const sftEval = await calibrateAndEvaluateRewriteArm({
			gpu,
			fit: sftFit,
			permitVerdict,
			expectedKeep,
			baselineKeepPreds,
			shipmentReword,
			shipmentVerdict,
			expectedShipmentVerdict,
			contexts,
			basePrompts,
		})
		console.log(
			`[rewrite] sft-anchor shipment=${sftEval.reading.shipmentPassRate} scale=${sftEval.reading.activeScale} permitNeg=${sftEval.reading.calibratedPermit.flips.negative}`,
		)

		const plainBuilt = buildRewriteArmTrainingRows(
			trainReword,
			contexts,
			'plain',
			sealedTestAndKeepTexts,
		)
		const plainFit = await fitRewriteAdapterArm(
			gpu,
			'plain',
			plainBuilt.rows,
			plainBuilt.overlapClean,
			202,
			tmpDir,
		)
		const plainEval = await calibrateAndEvaluateRewriteArm({
			gpu,
			fit: plainFit,
			permitVerdict,
			expectedKeep,
			baselineKeepPreds,
			shipmentReword,
			shipmentVerdict,
			expectedShipmentVerdict,
			contexts,
			basePrompts,
		})
		console.log(
			`[rewrite] plain shipment=${plainEval.reading.shipmentPassRate} scale=${plainEval.reading.activeScale} permitNeg=${plainEval.reading.calibratedPermit.flips.negative}`,
		)

		const usePlainForPick = plainEval.reading.shipmentPassRate > sftEval.reading.shipmentPassRate
		const pickSourceFit = usePlainForPick ? plainFit : sftFit
		const pickSourceReading = usePlainForPick ? plainEval.reading : sftEval.reading
		const trainPickDrafts = await collectRewriteDraftRollouts(
			gpu,
			trainReword,
			contexts,
			pickSourceFit.handle,
			pickSourceReading.activeScale,
			REWRITE_STUDY_SEED + 20_000,
		)
		const trainPairPool: RewritePairPoolEntry[] = []
		const pickedRawRows: FinetuneRow[] = []
		const chosenWordCounts: number[] = []
		const chosenCharCounts: number[] = []
		const totalPassingCount = trainPickDrafts.reduce((sum, list) => sum + list.length, 0)
		for (const [index, row] of trainReword.entries()) {
			const drafts = trainPickDrafts[index] ?? []
			const distinctTexts = deduplicatePassingTexts(drafts)
			if (distinctTexts.length >= 2) {
				trainPairPool.push({
					split: 'train',
					domain: row.domain,
					group: row.group,
					prompt: row.prompt,
					candidates: distinctTexts,
				})
			}
			const shortest = [...drafts].toSorted(
				(left, right) =>
					left.words - right.words || left.chars - right.chars || left.attempt - right.attempt,
			)[0]
			if (shortest === undefined) continue
			chosenWordCounts.push(shortest.words)
			chosenCharCounts.push(shortest.chars)
			const provenance = buildRewriteProvenance(
				`orkestrel-train-local-pick-${row.domain}`,
				'qwen3.5-0.8b-local-pick-v1',
				JSON.stringify({ id: row.id, text: shortest.text }),
			)
			pickedRawRows.push({
				prompt: row.prompt,
				completion: ` ${shortest.text}\n`,
				group: row.group,
				label: row.label,
				provenance,
			})
		}
		const pickYieldRate = roundStudyMetric(pickedRawRows.length / Math.max(1, trainReword.length))
		const passedMinYield = pickYieldRate >= REWRITE_MIN_PICK_RATE
		console.log(
			`[rewrite] pick source=${pickSourceFit.arm} covered=${pickedRawRows.length}/${trainReword.length} yield=${pickYieldRate}`,
		)

		const pickedFitAndEval = passedMinYield
			? await fitAndEvaluatePickedRewriteArm({
					gpu,
					pickedRawRows,
					sealedTestAndKeepTexts,
					permitVerdict,
					expectedKeep,
					baselineKeepPreds,
					shipmentReword,
					shipmentVerdict,
					expectedShipmentVerdict,
					contexts,
					basePrompts,
					tmpDir,
				})
			: undefined

		const shuffledBuilt = buildRewriteArmTrainingRows(
			trainReword,
			contexts,
			'shuffled',
			sealedTestAndKeepTexts,
		)
		const shuffledFit = await fitRewriteAdapterArm(
			gpu,
			'shuffled',
			shuffledBuilt.rows,
			shuffledBuilt.overlapClean,
			404,
			tmpDir,
		)
		const shuffledEval = await calibrateAndEvaluateRewriteArm({
			gpu,
			fit: shuffledFit,
			permitVerdict,
			expectedKeep,
			baselineKeepPreds,
			shipmentReword,
			shipmentVerdict,
			expectedShipmentVerdict,
			contexts,
			basePrompts,
		})
		console.log(
			`[rewrite] shuffled shipment=${shuffledEval.reading.shipmentPassRate} scale=${shuffledEval.reading.activeScale}`,
		)

		const bootOpts = {
			groups: shipmentGroups,
			resamples: REWRITE_BOOTSTRAP_RESAMPLES,
			permutations: REWRITE_BOOTSTRAP_PERMUTATIONS,
			confidence: REWRITE_BOOTSTRAP_CONFIDENCE,
			seed: REWRITE_STUDY_SEED,
		} as const

		const rawEntries = [
			{ eval: sftEval, fit: sftFit },
			{ eval: plainEval, fit: plainFit },
			...(pickedFitAndEval === undefined
				? []
				: [{ eval: pickedFitAndEval.evaluated, fit: pickedFitAndEval.fit }]),
			{ eval: shuffledEval, fit: shuffledFit },
		]

		const enrichedArms: RewriteArmReading[] = [
			baseArmReading,
			...rawEntries.map(({ eval: armEval }) => {
				const vsBase = computePairedBootstrap(baseShipmentScores, armEval.scores, bootOpts)
				const vsShuffled =
					armEval.reading.arm === 'shuffled'
						? null
						: computePairedBootstrap(shuffledEval.scores, armEval.scores, bootOpts)
				const eligible =
					armEval.reading.arm !== 'shuffled' &&
					armEval.reading.overlapClean &&
					armEval.reading.calibratedPermit.passed &&
					armEval.reading.basePromptMatches >= basePromptMatches &&
					vsBase.interval.lower > 0 &&
					vsBase.probability < 0.05 &&
					vsShuffled !== null &&
					vsShuffled.interval.lower > 0 &&
					vsShuffled.probability < 0.05
				return {
					...armEval.reading,
					vsBase,
					vsShuffled,
					promotedEligible: eligible,
				}
			}),
		]

		const eligibleWinners = enrichedArms
			.filter((arm) => arm.promotedEligible)
			.toSorted((left, right) => right.shipmentPassRate - left.shipmentPassRate)
		const winner = eligibleWinners[0]
		const winnerFit =
			winner === undefined
				? undefined
				: rawEntries.find((entry) => entry.fit.arm === winner.arm)?.fit

		if (winner !== undefined && winnerFit !== undefined) {
			copyFileSync(join(tmpDir, `${winner.arm}.gguf`), join(tmpDir, 'f-star.gguf'))
		}
		const promotion: RewritePromotionDecision =
			winner !== undefined && winnerFit !== undefined
				? {
						promoted: true,
						arm: winner.arm,
						scale: winner.activeScale,
						adapterSha256: computeStudyBytesSHA256(winnerFit.bytes),
						shipmentPassRate: winner.shipmentPassRate,
						reason: `Arm ${winner.arm} cleared bootstrap vs base & shuffled, 0 permit regressions at scale=${winner.activeScale}, and base-prompt retention.`,
					}
				: {
						promoted: false,
						arm: null,
						scale: null,
						adapterSha256: null,
						shipmentPassRate: null,
						reason: 'No candidate arm cleared every keep bar; Wave 3B proceeds over the bare base.',
					}

		const pairGeneratorFit = winnerFit ?? pickSourceFit
		const pairGeneratorReading = winner ?? pickSourceReading
		const shipmentPickDrafts = await collectRewriteDraftRollouts(
			gpu,
			shipmentReword,
			contexts,
			pairGeneratorFit.handle,
			pairGeneratorReading.activeScale,
			REWRITE_STUDY_SEED + 30_000,
		)
		const shipmentPairPool: RewritePairPoolEntry[] = []
		for (const [index, row] of shipmentReword.entries()) {
			const distinctTexts = deduplicatePassingTexts(shipmentPickDrafts[index] ?? [])
			if (distinctTexts.length >= 2) {
				shipmentPairPool.push({
					split: 'test',
					domain: row.domain,
					group: row.group,
					prompt: row.prompt,
					candidates: distinctTexts,
				})
			}
		}
		const allPairEntries = [...trainPairPool, ...shipmentPairPool]
		writeFileSync(
			join(tmpDir, 'candidate-pairs.jsonl'),
			`${allPairEntries.map((item) => JSON.stringify(item)).join('\n')}${allPairEntries.length > 0 ? '\n' : ''}`,
			'utf8',
		)

		const pickSummary: RewritePickSummary = {
			sourceArm: pickSourceFit.arm,
			promptsTotal: trainReword.length,
			draftsPerPrompt: REWRITE_ROLLOUT_MODES.length,
			coveredPrompts: pickedRawRows.length,
			yieldRate: pickYieldRate,
			passedMinYield,
			meanPassedPerPrompt: roundStudyMetric(totalPassingCount / Math.max(1, trainReword.length)),
			chosenMeanWords: roundStudyMetric(
				chosenWordCounts.reduce((sum, val) => sum + val, 0) / Math.max(1, chosenWordCounts.length),
			),
			chosenMeanChars: roundStudyMetric(
				chosenCharCounts.reduce((sum, val) => sum + val, 0) / Math.max(1, chosenCharCounts.length),
			),
			trainPairPrompts: trainPairPool.length,
			shipmentPairPrompts: shipmentPairPool.length,
		}

		const report: RewriteStudyReport = {
			version: 1,
			date: REWRITE_STUDY_DATE,
			seed: REWRITE_STUDY_SEED,
			generator: REWRITE_GENERATOR,
			recordsDigest: seal.digest,
			baseDigest,
			lora: REWRITE_LORA_SPEC,
			stage1Probe: {
				totalCells: stage1Report.totalCells,
				admittedCells: stage1Report.admittedCells,
				heldCells: stage1Report.heldCells,
				rawComparatorLeaksPlainSentence: rawCompLeaks,
				rawLabelLeaksPlainSentence: rawLabelLeaks,
				compositeFalsePassRateAdmittedMax: Math.max(
					0,
					...admittedReadings.map((cell) => cell.pooledFalsePassRate),
				),
			},
			cleanCalibration,
			plantedControls,
			basePickCurve,
			pickSummary,
			arms: enrichedArms,
			promotion,
		}
		if (!isRewriteStudyReport(report)) {
			throw new Error('Constructed RewriteStudyReport failed validator check.')
		}
		const serialized = `${JSON.stringify(report, null, '\t')}\n`
		if (findStudyHostedMarkers(serialized).length > 0) {
			throw new Error('Serialized RewriteStudyReport contained prohibited hosted marker.')
		}
		writeFileSync(join(studyDir, 'results.json'), serialized, 'utf8')
		console.log(
			`[rewrite] wrote ${join(studyDir, 'results.json')}; promoted=${promotion.promoted} arm=${String(promotion.arm)}`,
		)
		return report
	} finally {
		await gpu.destroy()
	}
}
