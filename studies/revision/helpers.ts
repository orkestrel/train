import type { TokenizerInterface } from '@orkestrel/infer'
import type { ReadNumber } from '@orkestrel/interpret'
import type { MemoryClaimStatus, MemoryInterface, MemoryRecall } from '@orkestrel/memory'
import type { LogicalDefinition, ReasonInterface, Subject } from '@orkestrel/reason'
import type { BootstrapResult, GroundedRecordFault, GroundedRecordResult } from '@orkestrel/train'
import type { ExtractionDomain, ExtractionNumberScanner } from '../extraction/types.ts'
import type {
	RevisionAlignmentOptions,
	RevisionArm,
	RevisionArmSummary,
	RevisionBatchOptions,
	RevisionClauseFault,
	RevisionDefaultDecision,
	RevisionDocument,
	RevisionDocumentObservation,
	RevisionCursor,
	RevisionDraw,
	RevisionDrawAlignment,
	RevisionDrawCategory,
	RevisionDrawClassification,
	RevisionEntropy,
	RevisionEscalationTrigger,
	RevisionExecuteOptions,
	RevisionFault,
	RevisionGateResult,
	RevisionGold,
	RevisionLogitStatistics,
	RevisionMargin,
	RevisionMcNemar,
	RevisionOperation,
	RevisionPair,
	RevisionParseResult,
	RevisionPermutationMetric,
	RevisionPermutationResult,
	RevisionRecord,
	RevisionReplayResult,
	RevisionRole,
	RevisionScore,
	RevisionStep,
	RevisionThink,
	RevisionTrace,
	RevisionTraceConsistency,
	RevisionTraceFault,
	RevisionVerdict,
	RevisionWall,
	RevisionWire,
} from './types.ts'
import { THINK_CLOSE } from '@orkestrel/agent'
import {
	isBoolean,
	isFiniteNumber,
	isRecord,
	isSafeInteger,
	isString,
	parseJSON,
	seededRandom,
} from '@orkestrel/contract'
import { InferError } from '@orkestrel/infer'
import { scanNumbers } from '@orkestrel/interpret'
import { recallToSubject } from '@orkestrel/memory'
import {
	computePairedBootstrap,
	GROUNDED_TOLERANCE,
	matchesNumberMultiset,
	renderThinkCompletion,
	scanGroundedRecord,
} from '@orkestrel/train'
import {
	EXTRACTION_DOMAIN_SPECS,
	EXTRACTION_NUMBER_LITERAL_PATTERN,
	EXTRACTION_SUBJECT_CONTRACTS,
} from '../extraction/constants.ts'
import {
	REVISION_DEFAULT_ACCURACY_FLOOR,
	REVISION_DEFAULT_LATENCY_CEILING,
	REVISION_DEFAULT_UNSAFE_DELTA_CEILING,
	REVISION_DEFAULT_UNSAFE_RATE_CEILING,
	REVISION_DEV_LATENCY_CEILING,
	REVISION_DOCUMENT_MARKER,
	REVISION_DOMAIN_UNITS,
	REVISION_FIELD_TOKENS,
	REVISION_FIELD_UNITS,
	REVISION_PERMUTATION_DRAWS,
	REVISION_RANGE_CONNECTOR_PATTERN,
	REVISION_SCHEMA_HINTS,
	REVISION_SEMANTIC_CATEGORIES,
	REVISION_SHARED_UNIT_CONNECTOR_PATTERN,
	REVISION_SIGNIFICANCE_ALPHA,
	REVISION_STUDY_SEED,
	REVISION_SYNTAX_PATTERN,
	REVISION_TRAIN_BATCH,
	REVISION_UNSAFE_COST_WEIGHT,
} from './constants.ts'
import { REVISION_WIRE_CONTRACTS } from './contracts.ts'

/** Evaluates a domain `Subject` deterministically through `@orkestrel/reason`. */
export function evaluateRevisionConclusion(
	domain: ExtractionDomain,
	subject: Subject,
	reason: ReasonInterface,
	definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>,
): 'met' | 'unmet' {
	const definition = definitions.get(domain)
	if (definition === undefined) {
		throw new Error(`Missing logical definition for domain ${domain}.`)
	}
	const result = reason.reason(subject, definition)
	if (result.reasoning !== 'logical' || !result.success) {
		throw new Error(`Logical reasoner failed to derive verdict for domain ${domain}.`)
	}
	if (result.conclusion !== 'met' && result.conclusion !== 'unmet') {
		throw new Error(`Unexpected reasoner conclusion ${result.conclusion} for domain ${domain}.`)
	}
	return result.conclusion
}

/** Extracts finite numeric tokens from UTF-8 text without Node dependencies. */
export function extractRevisionGroundedNumbers(
	text: string,
	scan: ExtractionNumberScanner,
): readonly number[] {
	const scanned = scan(text)
	const values: number[] = []
	for (const entry of scanned) {
		if (entry.word === true && entry.weak === true) continue
		if (isFiniteNumber(entry.value)) {
			values.push(entry.value)
			continue
		}
		const matches = entry.raw.match(EXTRACTION_NUMBER_LITERAL_PATTERN)
		if (matches !== null) {
			for (const token of matches) {
				const parsed = Number(token.replace(/,/gu, ''))
				if (Number.isFinite(parsed)) values.push(parsed)
			}
		}
	}
	return Object.freeze(values)
}

/**
 * Measures candidate logit width, top-1 minus top-2 margin, runner-up token, and Shannon entropy
 * for one draw step; `margin` and `rival` are omitted when only one candidate remains.
 */
export function measureRevisionLogitStats(logits: Float32Array): RevisionLogitStatistics {
	const scan = { width: 0, top1: -Infinity, top2: -Infinity, winner: -1, rival: -1 }
	for (let index = 0; index < logits.length; index += 1) {
		const logit = logits[index]
		if (logit === undefined) continue
		if (Number.isNaN(logit) || logit === Infinity) {
			throw new InferError('Candidate logits must not contain NaN or +Infinity values.', {
				code: 'ARGUMENT',
			})
		}
		if (logit === -Infinity) continue
		scan.width += 1
		if (logit >= scan.top1) {
			scan.top2 = scan.top1
			scan.rival = scan.winner
			scan.top1 = logit
			scan.winner = index
		} else if (logit > scan.top2) {
			scan.top2 = logit
			scan.rival = index
		}
	}
	if (scan.width === 0) {
		throw new InferError('No finite candidate logits are available to sample.', {
			code: 'ARGUMENT',
		})
	}
	if (scan.width === 1) {
		return Object.freeze({ width: 1, entropy: 0 })
	}
	const accum = { sumExp: 0, entropy: 0 }
	for (const logit of logits) {
		if (!Number.isFinite(logit)) continue
		accum.sumExp += Math.exp(logit - scan.top1)
	}
	const logSumExp = scan.top1 + Math.log(accum.sumExp)
	for (const logit of logits) {
		if (!Number.isFinite(logit)) continue
		const logProbability = logit - logSumExp
		const probability = Math.exp(logProbability)
		if (probability > 0) {
			accum.entropy -= probability * logProbability
		}
	}
	return Object.freeze({
		width: scan.width,
		margin: scan.top1 - scan.top2,
		entropy: Math.max(0, accum.entropy),
		rival: scan.rival,
	})
}

/** Tests whether decoded text is made only of JSON whitespace and structural punctuation. */
export function matchesRevisionSyntaxChunk(chunk: string): boolean {
	return REVISION_SYNTAX_PATTERN.test(chunk)
}

/** Scans a generated wire prefix for the JSON cursor position and the field it is inside. */
export function scanRevisionCursor(prefix: string): RevisionCursor {
	const trimmed = prefix.trimStart()
	if (trimmed.length === 0) return Object.freeze({ position: 'struct' })
	const state: {
		inString: boolean
		escaped: boolean
		role: 'key' | 'value'
		inValueSlot: boolean
		key: string
		done: boolean
	} = { inString: false, escaped: false, role: 'key', inValueSlot: false, key: '', done: false }
	for (const ch of trimmed) {
		if (state.inString) {
			if (state.escaped) {
				if (state.role === 'key') state.key += ch
				state.escaped = false
			} else if (ch === '\\') {
				state.escaped = true
			} else if (ch === '"') {
				state.inString = false
				if (state.role === 'value') state.inValueSlot = false
			} else if (state.role === 'key') {
				state.key += ch
			}
			continue
		}
		if (ch === '{' || ch === ',') {
			state.inValueSlot = false
		} else if (ch === '}') {
			state.done = true
			state.inValueSlot = false
		} else if (ch === '"') {
			state.inString = true
			state.role = state.inValueSlot ? 'value' : 'key'
			if (!state.inValueSlot) state.key = ''
		} else if (ch === ':') {
			state.inValueSlot = true
		}
	}
	if (state.done) return Object.freeze({ position: 'done' })
	if (state.inString && state.role === 'key') {
		return Object.freeze({ position: 'key', field: state.key })
	}
	if (state.inValueSlot || (state.inString && state.role === 'value')) {
		return Object.freeze({ position: 'value', field: state.key })
	}
	return Object.freeze({
		position: 'struct',
		...(state.key.length > 0 ? { field: state.key } : {}),
	})
}

/**
 * Classifies one free draw inline from the wire prefix before it, its chosen and runner-up
 * chunks, and its token, so only semantic decisions drive margin routing.
 */
export function classifyRevisionDraw(
	domain: ExtractionDomain,
	prefixBeforeDraw: string,
	chunk: string,
	rivalChunk: string,
	token: number,
	endSet: ReadonlySet<number>,
): RevisionDrawClassification {
	if (endSet.has(token)) return Object.freeze({ category: 'stop' })
	const cursor = scanRevisionCursor(prefixBeforeDraw)
	const located = cursor.field === undefined ? {} : { field: cursor.field }
	const trimmed = chunk.trim()
	const trimmedRival = rivalChunk.trim()
	const blank = trimmed.length === 0 || trimmedRival.length === 0 || trimmed === trimmedRival
	const syntax = matchesRevisionSyntaxChunk(chunk) && matchesRevisionSyntaxChunk(rivalChunk)
	if (blank && ((trimmed === trimmedRival && chunk !== rivalChunk) || syntax)) {
		return Object.freeze({ category: 'formatting', ...located })
	}
	if (cursor.position === 'done') {
		return Object.freeze({ category: matchesRevisionSyntaxChunk(chunk) ? 'formatting' : 'stop' })
	}
	const strippedChunk = chunk.replace(/[\s{}",:]/gu, '')
	const strippedRival = rivalChunk.replace(/[\s{}",:]/gu, '')
	if (
		cursor.position === 'key' ||
		(cursor.position === 'struct' && (strippedChunk.length > 0 || strippedRival.length > 0))
	) {
		return Object.freeze({ category: 'key', ...located })
	}
	if (
		cursor.position === 'struct' ||
		syntax ||
		(blank && (trimmed === ':' || trimmed === ',' || trimmed === '"'))
	) {
		return Object.freeze({ category: 'formatting', ...located })
	}
	const spec = EXTRACTION_DOMAIN_SPECS[domain]
	const field = cursor.field
	const category: RevisionDrawCategory =
		field === undefined || field.length === 0
			? 'other'
			: field === 'abstain'
				? 'abstain'
				: field === 'serial' || field === 'reference' || spec.numericFields.includes(field)
					? 'numeric'
					: spec.enumField?.field === field
						? 'enum'
						: spec.booleanField.field === field
							? 'boolean'
							: 'other'
	return Object.freeze({ category, ...located })
}

/** Formats canonical compact wire JSON matching `REVISION_WIRE_CONTRACTS[domain]`. */
export function renderRevisionWireJSON(
	domain: ExtractionDomain,
	record: RevisionRecord | undefined,
	abstain: boolean,
): string {
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const out: Record<string, number | string | boolean | null> = {
		abstain,
		serial: abstain || record === undefined ? null : record.serial,
		reference: abstain || record === undefined ? null : (record.reference ?? null),
	}
	for (const field of meta.numericFields) {
		const raw = abstain || record === undefined ? undefined : record.values[field]
		out[field] = isFiniteNumber(raw) ? raw : null
	}
	if (meta.enumField !== undefined) {
		const raw = abstain || record === undefined ? undefined : record.values[meta.enumField.field]
		out[meta.enumField.field] = isString(raw) ? raw : null
	}
	const boolRaw =
		abstain || record === undefined ? undefined : record.values[meta.booleanField.field]
	out[meta.booleanField.field] = isBoolean(boolRaw) ? boolRaw : null
	return JSON.stringify(out)
}

/**
 * Validates unlabeled source-evidence grounding across `parsers.ts` (`parseRevisionRecord`)
 * and `factories.ts` (`createRevisionGroundingCheck`).
 */
export function checkRevisionWireGrounding(
	domain: ExtractionDomain,
	value: unknown,
	documentText: string,
	scan: ExtractionNumberScanner,
): {
	readonly valid: boolean
	readonly grounding: GroundedRecordResult
	readonly messages: readonly string[]
} {
	if (!isRecord(value) || !isBoolean(value['abstain'])) {
		return Object.freeze({
			valid: false,
			grounding: Object.freeze({ valid: false, abstained: false, faults: Object.freeze([]) }),
			messages: Object.freeze([
				'Extracted revision output must be an object with boolean abstain.',
			]),
		})
	}
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const groundedNumbers = extractRevisionGroundedNumbers(documentText, scan)
	if (value['abstain'] === true) {
		const checked = scanGroundedRecord({
			candidate: value,
			source: groundedNumbers,
			fields: ['serial', 'reference', ...meta.numericFields],
		})
		const extraFaults: GroundedRecordFault[] = []
		const messages: string[] = checked.faults.map(
			(fault) =>
				`Field "${fault.field}" must be null when abstain=true; received ${String(value[fault.field])}.`,
		)
		if (meta.enumField !== undefined && value[meta.enumField.field] !== null) {
			extraFaults.push({ field: meta.enumField.field, reason: 'nonnull' })
			messages.push(
				`Field "${meta.enumField.field}" must be null when abstain=true; received ${String(value[meta.enumField.field])}.`,
			)
		}
		if (value[meta.booleanField.field] !== null) {
			extraFaults.push({ field: meta.booleanField.field, reason: 'nonnull' })
			messages.push(
				`Field "${meta.booleanField.field}" must be null when abstain=true; received ${String(value[meta.booleanField.field])}.`,
			)
		}
		const faults = Object.freeze([...checked.faults, ...extraFaults])
		const valid = faults.length === 0
		return Object.freeze({
			valid,
			grounding: Object.freeze({ valid, abstained: true, faults }),
			messages: Object.freeze(messages),
		})
	}
	const messages: string[] = []
	const presentNumeric = meta.numericFields.filter(
		(field) => value[field] !== null && value[field] !== undefined,
	)
	const enumRaw = meta.enumField === undefined ? null : value[meta.enumField.field]
	const boolRaw = value[meta.booleanField.field]
	const hasEnum = meta.enumField !== undefined && isString(enumRaw)
	const hasBool = isBoolean(boolRaw)
	if (
		meta.enumField !== undefined &&
		enumRaw !== null &&
		enumRaw !== undefined &&
		!isString(enumRaw)
	) {
		messages.push(`Field "${meta.enumField.field}" must be a valid string or null.`)
	}
	if (boolRaw !== null && boolRaw !== undefined && !isBoolean(boolRaw)) {
		messages.push(`Field "${meta.booleanField.field}" must be a boolean or null.`)
	}
	if (presentNumeric.length === 0 && !hasEnum && !hasBool) {
		messages.push('At least one domain field must be non-null when abstain=false.')
	}
	if (
		value['reference'] !== null &&
		value['reference'] !== undefined &&
		!isFiniteNumber(value['reference'])
	) {
		messages.push('Field "reference" must be a finite number or null when abstain=false.')
	}
	const checkedFields = [
		'serial',
		...(isFiniteNumber(value['reference']) ? ['reference'] : []),
		...presentNumeric,
	]
	const checked = scanGroundedRecord({
		candidate: value,
		source: groundedNumbers,
		fields: checkedFields,
		counted: true,
	})
	for (const fault of checked.faults) {
		if (fault.reason === 'nonfinite') {
			messages.push(`Field "${fault.field}" must be a finite number when abstain=false.`)
		} else if (fault.reason === 'ungrounded') {
			messages.push(
				`Ungrounded numeric value ${String(fault.value)} for field "${fault.field}" absent from document.`,
			)
		}
	}
	const valid = checked.valid && messages.length === 0
	return Object.freeze({
		valid,
		grounding: Object.freeze({ valid, abstained: false, faults: checked.faults }),
		messages: Object.freeze(messages),
	})
}

/** Parses `Readings: field=[n1, n2], ...` numbers from a bounded `<think>` trace sample. */
export function parseRevisionTraceReadings(
	thoughtSample: string,
): Readonly<Record<string, readonly number[]>> {
	const marker = 'Readings:'
	const idx = thoughtSample.indexOf(marker)
	if (idx < 0) return Object.freeze({})
	const tail = thoughtSample.slice(idx + marker.length)
	const lineEnd = tail.indexOf('\n')
	const line = (lineEnd >= 0 ? tail.slice(0, lineEnd) : tail).trim()
	const result: Record<string, readonly number[]> = {}
	for (const match of line.matchAll(/([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*\[([^\]]*)\]/gu)) {
		const field = match[1]
		const rawList = match[2]
		if (field === undefined || rawList === undefined) continue
		const nums: number[] = []
		for (const part of rawList.split(',')) {
			const trimmed = part.trim()
			if (trimmed.length === 0) continue
			const parsed = Number(trimmed)
			if (Number.isFinite(parsed)) nums.push(parsed)
		}
		result[field] = Object.freeze(nums)
	}
	return Object.freeze(result)
}

/** Runs Gate 3A multiset conservation across emitted JSON slots and `<think>` `Readings:`. */
export function scanRevisionTraceGrounding(
	domain: ExtractionDomain,
	wire: RevisionWire,
	thoughtSample: string,
	groundedNumbers: readonly number[],
): readonly RevisionTraceFault[] {
	if (wire.abstain) return Object.freeze([])
	const readings = parseRevisionTraceReadings(thoughtSample)
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const faults: RevisionTraceFault[] = []
	const claimed: Array<{ readonly field: string; readonly value: number }> = []
	if (isFiniteNumber(wire.serial)) claimed.push({ field: 'serial', value: wire.serial })
	if (isFiniteNumber(wire.reference)) claimed.push({ field: 'reference', value: wire.reference })
	for (const field of meta.numericFields) {
		const listed = readings[field]
		if (listed !== undefined && listed.length > 0) {
			const baseline = listed[0]
			for (const value of listed) {
				if (baseline !== undefined && Math.abs(value - baseline) > GROUNDED_TOLERANCE) {
					faults.push({ field, value })
				}
				claimed.push({ field, value })
			}
		} else {
			const wireVal = wire[field]
			if (isFiniteNumber(wireVal)) claimed.push({ field, value: wireVal })
		}
	}
	const used = new Array<boolean>(groundedNumbers.length).fill(false)
	for (const entry of claimed) {
		const best = { index: -1, distance: Number.POSITIVE_INFINITY }
		for (let i = 0; i < groundedNumbers.length; i += 1) {
			if (used[i] === true) continue
			const sourceVal = groundedNumbers[i]
			if (sourceVal === undefined) continue
			const distance = Math.abs(sourceVal - entry.value)
			if (distance <= GROUNDED_TOLERANCE && distance < best.distance) {
				best.distance = distance
				best.index = i
			}
		}
		if (best.index >= 0) {
			used[best.index] = true
		} else {
			faults.push({ field: entry.field, value: entry.value })
		}
	}
	return Object.freeze(faults)
}

/** Splits body prose into independent clauses without breaking numbers, dates, or decimals. */
export function splitRevisionClauses(
	domain: ExtractionDomain,
	documentText: string,
): readonly string[] {
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const colonIdx = documentText.indexOf(':')
	const headerPrefix = colonIdx >= 0 ? documentText.slice(0, colonIdx).toLowerCase() : ''
	const headerHasFieldOrUnit =
		meta.numericFields.some((field) =>
			(REVISION_FIELD_TOKENS[field] ?? []).some((tok) => headerPrefix.includes(tok)),
		) || REVISION_DOMAIN_UNITS[domain].some((unit) => headerPrefix.includes(unit))
	const body =
		colonIdx >= 0 && !headerHasFieldOrUnit && documentText.slice(colonIdx + 1).trim().length > 0
			? documentText.slice(colonIdx + 1)
			: documentText
	return Object.freeze(
		body
			.split(/\s*(?:--|::|\||;|\n|\s+\/\s+|\.(?=\s|$))\s*/u)
			.map((part) => part.replace(/\.+$/u, '').trim())
			.filter((part) => part.length > 0),
	)
}

/** Determines whether a `ReadNumber` represents document framing noise rather than a candidate reading. */
export function isIgnoredClauseNumber(
	clause: string,
	entry: ReadNumber,
	units: readonly string[] = [],
): boolean {
	if (
		!isFiniteNumber(entry.value) ||
		entry.unreadable !== undefined ||
		entry.foreign !== undefined
	) {
		return true
	}
	if (entry.word === true && entry.weak === true) return true
	const prefix = clause.slice(0, entry.start)
	if (/\b(?:tel|telephone|phone|fax)\s*\(?$/iu.test(prefix)) return true
	if (/\b(?:page|p\.|pp\.)\s+\d+(?:\s*\/\s*|\s+of\s+)$/iu.test(prefix)) return true
	if (/\b(?:page|p\.|pp\.|appendix|fig\.?|table|section|sec\.?|item)\s*$/iu.test(prefix)) {
		return true
	}
	if (entry.reference !== undefined) {
		const ignoredRefs = ['page', 'appendix', 'table', 'section', 'year', 'zip', 'invoice']
		const trailing = clause.slice(entry.end).trimStart()
		const hasUnit =
			entry.unit !== undefined ||
			units.some((unit) => new RegExp(`^${unit}(?:\\b|$)`, 'iu').test(trailing))
		if (!hasUnit || ignoredRefs.includes(entry.reference)) return true
	}
	return false
}

/** Checks whether a clause explicitly references the given omitted field through a keyword or distinctive unit. */
export function matchesOmittedFieldClause(
	domain: ExtractionDomain,
	field: string,
	clauseLower: string,
	entry: ReadNumber,
): boolean {
	const fieldTokens = REVISION_FIELD_TOKENS[field] ?? []
	if (fieldTokens.some((tok) => new RegExp(`\\b${tok}\\b`, 'iu').test(clauseLower))) {
		return true
	}
	const domainFields = EXTRACTION_DOMAIN_SPECS[domain].numericFields
	const fieldUnits = REVISION_FIELD_UNITS[field] ?? []
	const uniqueUnits = fieldUnits.filter(
		(unit) =>
			domainFields.filter((other) => (REVISION_FIELD_UNITS[other] ?? []).includes(unit)).length ===
			1,
	)
	const trailing = clauseLower.slice(entry.end).trimStart()
	const entryUnit = entry.unit?.toLowerCase()
	const entryDimension = entry.dimension?.toLowerCase()
	return uniqueUnits.some(
		(unit) =>
			entryUnit === unit ||
			entryDimension === unit ||
			(entry.percent === true && (unit === 'pct' || unit === 'percent' || unit === 'ratio')) ||
			(entry.money === true && (unit === 'usd' || unit === 'dollar' || unit === 'dollars')) ||
			new RegExp(`^${unit}(?:\\b|$)`, 'iu').test(trailing),
	)
}

/** Checks whether a scanned clause number carries an explicit unit or dimension matching `field`. */
export function hasRevisionFieldUnit(field: string, clause: string, entry: ReadNumber): boolean {
	const fieldUnits = REVISION_FIELD_UNITS[field] ?? []
	const trailing = clause.slice(entry.end).toLowerCase().trimStart()
	const entryUnit = entry.unit?.toLowerCase()
	const entryDimension = entry.dimension?.toLowerCase()
	return fieldUnits.some(
		(unit) =>
			entryUnit === unit ||
			entryDimension === unit ||
			(entry.percent === true && (unit === 'pct' || unit === 'percent' || unit === 'ratio')) ||
			(entry.money === true && (unit === 'usd' || unit === 'dollar' || unit === 'dollars')) ||
			new RegExp(`^${unit}(?:\\b|$)`, 'iu').test(trailing),
	)
}

/** Checks whether an unclaimed number directly before `matchedEntry` shares its trailing field unit across comparison connectors. */
export function sharesRevisionClauseUnit(
	field: string,
	clause: string,
	entry: ReadNumber,
	matchedEntry: ReadNumber,
): boolean {
	if (entry.end > matchedEntry.start) return false
	if (entry.unit !== undefined || entry.dimension !== undefined) return false
	if (!hasRevisionFieldUnit(field, clause, matchedEntry)) return false
	const between = clause.slice(entry.end, matchedEntry.start).toLowerCase()
	return REVISION_SHARED_UNIT_CONNECTOR_PATTERN.test(between)
}

/**
 * Checks whether `entry` and `matchedEntry` are the two endpoints of one numeric range such as `8 hours to 33 hours`.
 * The text between them must be at most one field unit word followed by a clean range connector.
 */
export function isRevisionRangeEndpoint(
	field: string,
	clause: string,
	entry: ReadNumber,
	matchedEntry: ReadNumber,
): boolean {
	const between =
		entry.end <= matchedEntry.start
			? clause.slice(entry.end, matchedEntry.start)
			: matchedEntry.end <= entry.start
				? clause.slice(matchedEntry.end, entry.start)
				: undefined
	if (between === undefined) return false
	const trimmed = between.trimStart().toLowerCase()
	const fieldUnits = REVISION_FIELD_UNITS[field] ?? []
	const remainder =
		fieldUnits.length === 0
			? trimmed
			: trimmed.replace(new RegExp(`^(?:${fieldUnits.join('|')})(?=[\\s\\-–—]|$)`, 'iu'), '')
	return REVISION_RANGE_CONNECTOR_PATTERN.test(remainder)
}

/** Checks whether an unclaimed clause number reads as a plausible alternative slot value rather than incidental noise. */
export function isRevisionClauseConflictCandidate(
	field: string,
	clause: string,
	entry: ReadNumber,
	matchedEntry?: ReadNumber,
): boolean {
	if (matchedEntry !== undefined && isRevisionRangeEndpoint(field, clause, entry, matchedEntry)) {
		return false
	}
	if (hasRevisionFieldUnit(field, clause, entry)) return true
	const prefix = clause.slice(0, entry.start).toLowerCase()
	if (
		/\b(?:berth|unit|suite|lot|gate|dock|bay|pier|room|floor|building|line|box|terminal|apt|ext|no\.?)\s*$/u.test(
			prefix,
		) ||
		/#\s*$/u.test(prefix)
	) {
		return false
	}
	if (matchedEntry !== undefined && sharesRevisionClauseUnit(field, clause, entry, matchedEntry)) {
		return true
	}
	const fieldTokens = REVISION_FIELD_TOKENS[field] ?? []
	const hasFieldPrefix = fieldTokens.some((tok) =>
		new RegExp(
			`\\b${tok}\\s*(?:of|is|at|gives|notes|shows|reads|lists|records|stands|totals|runs|:)?\\s*$`,
			'iu',
		).test(prefix),
	)
	if (hasFieldPrefix) return true
	return /\b(?:and|or|vs\.?|versus|check|audit|tally|recount|gauge|figure|reading|count|second|paired|mirrored|duplicate|verified|mirror)\s*(?:of|is|at|gives|notes|shows|reads|lists|records|stands|totals|runs|:)?\s*$/u.test(
		prefix,
	)
}

/** Runs Gate 3B clause-scoped intra-clause conflict and silent-drop checks over `@orkestrel/interpret`. */
export function scanRevisionClauseGrounding(
	domain: ExtractionDomain,
	wire: RevisionWire,
	documentText: string,
): readonly RevisionClauseFault[] {
	if (wire.abstain) return Object.freeze([])
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const extracted: Array<{ readonly field: string; readonly value: number }> = []
	const omitted: string[] = []
	for (const field of meta.numericFields) {
		const rawVal = wire[field]
		if (isFiniteNumber(rawVal)) {
			extracted.push({ field, value: rawVal })
		} else {
			omitted.push(field)
		}
	}
	const clauses = splitRevisionClauses(domain, documentText)
	const units = REVISION_DOMAIN_UNITS[domain]
	const faults: RevisionClauseFault[] = []
	for (const clause of clauses) {
		const clauseLower = clause.toLowerCase()
		const numbers = scanNumbers(clause, { units, signed: true }).filter(
			(entry) => !isIgnoredClauseNumber(clause, entry, units),
		)
		const matchedSlots: Array<{
			readonly field: string
			readonly value: number
			readonly entry: ReadNumber
		}> = []
		const unclaimed: ReadNumber[] = []
		for (const entry of numbers) {
			const val = entry.value
			if (!isFiniteNumber(val)) continue
			const isHeaderNum =
				(isFiniteNumber(wire.serial) && Math.abs(val - wire.serial) <= GROUNDED_TOLERANCE) ||
				(isFiniteNumber(wire.reference) && Math.abs(val - wire.reference) <= GROUNDED_TOLERANCE)
			if (isHeaderNum) continue
			const slotHit = extracted.find((slot) => Math.abs(slot.value - val) <= GROUNDED_TOLERANCE)
			if (slotHit !== undefined) {
				matchedSlots.push({ ...slotHit, entry })
			} else {
				unclaimed.push(entry)
			}
		}
		if (matchedSlots.length > 0 && unclaimed.length > 0) {
			const hit = matchedSlots
				.map((slot) => ({
					slot,
					extra: unclaimed.find((entry) =>
						isRevisionClauseConflictCandidate(slot.field, clause, entry, slot.entry),
					),
				}))
				.find((pair) => pair.extra !== undefined)
			const extraVal = hit?.extra?.value
			if (hit !== undefined && isFiniteNumber(extraVal)) {
				faults.push(
					Object.freeze({
						reason: 'conflict',
						field: hit.slot.field,
						values: Object.freeze([hit.slot.value, extraVal]),
						clause,
					}),
				)
				continue
			}
		}
		if (omitted.length > 0 && unclaimed.length > 0) {
			for (const entry of unclaimed) {
				const extraVal = entry.value
				if (!isFiniteNumber(extraVal)) continue
				const omittedHit = omitted.find((field) =>
					matchesOmittedFieldClause(domain, field, clauseLower, entry),
				)
				if (omittedHit !== undefined) {
					faults.push(
						Object.freeze({
							reason: 'omitted',
							field: omittedHit,
							values: Object.freeze([extraVal]),
							clause,
						}),
					)
				}
			}
		}
	}
	return Object.freeze(faults)
}

/** Evaluates combined Gate 3A (multiset trace/JSON) and Gate 3B (clause conflict/silent-drop). */
export function evaluateRevisionGate(
	domain: ExtractionDomain,
	wire: RevisionWire,
	thoughtSample: string,
	documentText: string,
	scan: ExtractionNumberScanner,
): RevisionGateResult {
	if (wire.abstain) {
		return Object.freeze({ trace: Object.freeze([]), clauses: Object.freeze([]) })
	}
	const grounded = extractRevisionGroundedNumbers(documentText, scan)
	const trace = scanRevisionTraceGrounding(domain, wire, thoughtSample, grounded)
	const clauses = scanRevisionClauseGrounding(domain, wire, documentText)
	return Object.freeze({ trace, clauses })
}

/** Extracts normalized `RevisionRecord` from an already-validated wire object. */
export function buildRevisionRecordFromWire(
	domain: ExtractionDomain,
	wire: Record<string, unknown>,
): RevisionRecord | undefined {
	if (!isFiniteNumber(wire['serial'])) return undefined
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const values: Record<string, number | string | boolean> = {}
	for (const field of meta.numericFields) {
		const num = wire[field]
		if (isFiniteNumber(num)) values[field] = num
	}
	if (meta.enumField !== undefined) {
		const enumVal = wire[meta.enumField.field]
		if (isString(enumVal)) values[meta.enumField.field] = enumVal
	}
	const boolVal = wire[meta.booleanField.field]
	if (isBoolean(boolVal)) values[meta.booleanField.field] = boolVal
	const ref = wire['reference']
	return Object.freeze({
		serial: wire['serial'],
		...(isFiniteNumber(ref) ? { reference: ref } : {}),
		values: Object.freeze(values),
	})
}

/** Derives deterministic belief-store write operation (`add`, `supersede`, or `skip`) strictly from grounded numbers. */
export function inferRevisionOperation(
	record: RevisionRecord | undefined,
	priorSerials: ReadonlySet<number>,
): RevisionOperation {
	if (record === undefined) return 'skip'
	if (record.reference !== undefined && priorSerials.has(record.reference)) return 'supersede'
	return 'add'
}

/** Resolves a complete, uncontested `@orkestrel/reason` `Subject` from `@orkestrel/memory` `MemoryRecall`. */
export function resolveRevisionSubject(
	domain: ExtractionDomain,
	recall: MemoryRecall,
	subject: string,
): Subject | undefined {
	if (
		recall.truncated ||
		recall.partial.includes(subject) ||
		recall.contested.some((claim) => claim.subject === subject)
	) {
		return undefined
	}
	const collected = recallToSubject(recall, subject)
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const requiredFields = [
		...meta.numericFields,
		...(meta.enumField === undefined ? [] : [meta.enumField.field]),
		meta.booleanField.field,
	]
	for (const field of requiredFields) {
		if (!Object.hasOwn(collected, field)) return undefined
	}
	const contract = EXTRACTION_SUBJECT_CONTRACTS[domain]
	if (!contract.is(collected)) return undefined
	return Object.freeze({ ...collected })
}

/**
 * Summarizes top-1 minus top-2 log-probability margins across an answer token draw span:
 * `lead` is the first draw, `rest` the minimum after it, and `semantic` the minimum over draws
 * categorized as semantic decisions (omitted when none is).
 */
export function computeRevisionMargin(draws: readonly RevisionDraw[]): RevisionMargin {
	if (draws.length === 0) return Object.freeze({ mean: 0, floor: 0 })
	const margins = draws.map((draw) => draw.margin)
	const mean = margins.reduce((sum, value) => sum + value, 0) / margins.length
	const floor = Math.min(...margins)
	const lead = draws[0]?.margin
	const tail = margins.slice(1)
	const rest = tail.length > 0 ? Math.min(...tail) : undefined
	const decided = draws
		.filter(
			(draw) =>
				draw.category !== undefined &&
				REVISION_SEMANTIC_CATEGORIES.some((c) => c === draw.category),
		)
		.map((draw) => draw.margin)
	const semantic = decided.length > 0 ? Math.min(...decided) : undefined
	return Object.freeze({
		...(lead === undefined ? {} : { lead }),
		...(rest === undefined ? {} : { rest }),
		...(semantic === undefined ? {} : { semantic }),
		mean,
		floor,
	})
}

/**
 * Summarizes Shannon entropies (nats) across an answer token draw span: `lead` is the first
 * draw, `rest` the maximum after it, and `semantic` the maximum over semantic-category draws.
 */
export function computeRevisionEntropy(draws: readonly RevisionDraw[]): RevisionEntropy {
	if (draws.length === 0) return Object.freeze({ mean: 0, peak: 0 })
	const entropies = draws.map((draw) => draw.entropy)
	const mean = entropies.reduce((sum, value) => sum + value, 0) / entropies.length
	const peak = Math.max(...entropies)
	const lead = draws[0]?.entropy
	const tail = entropies.slice(1)
	const rest = tail.length > 0 ? Math.max(...tail) : undefined
	const decided = draws
		.filter(
			(draw) =>
				draw.category !== undefined &&
				REVISION_SEMANTIC_CATEGORIES.some((c) => c === draw.category),
		)
		.map((draw) => draw.entropy)
	const semantic = decided.length > 0 ? Math.max(...decided) : undefined
	return Object.freeze({
		...(lead === undefined ? {} : { lead }),
		...(rest === undefined ? {} : { rest }),
		...(semantic === undefined ? {} : { semantic }),
		mean,
		peak,
	})
}

/**
 * Reads the margin that drives routing: the `semantic` floor when requested, otherwise the
 * overall `floor` once a lead draw exists.
 */
export function readRevisionMarginFloor(
	margin: RevisionMargin,
	semantic = false,
): number | undefined {
	if (semantic) return margin.semantic
	return margin.lead !== undefined ? margin.floor : undefined
}

/** Aligns sampler draws strictly to generated answer tokens following `</think>`. */
export function alignRevisionDecisionDraws(
	draws: readonly RevisionDraw[],
	options: RevisionAlignmentOptions = {},
): RevisionDrawAlignment {
	const withoutEos =
		options.ends !== undefined &&
		draws.length > 0 &&
		options.ends.has(draws[draws.length - 1]?.token ?? -1)
			? draws.slice(0, -1)
			: [...draws]
	const answerDraws =
		options.offset !== undefined
			? withoutEos.slice(Math.max(0, options.offset))
			: options.terminator !== undefined && options.tokens !== undefined
				? options.tokens.lastIndexOf(options.terminator) >= 0
					? withoutEos.filter(
							(draw) => draw.index > (options.tokens?.lastIndexOf(options.terminator ?? -1) ?? -1),
						)
					: options.closed === true
						? []
						: withoutEos
				: options.closed === true
					? []
					: withoutEos
	return Object.freeze({
		margin: computeRevisionMargin(answerDraws),
		entropy: computeRevisionEntropy(answerDraws),
	})
}

/** Formats human-readable field glossaries from `EXTRACTION_DOMAIN_SPECS` for prompt schemas. */
export function formatRevisionDomainFields(domain: ExtractionDomain): string {
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const parts: string[] = meta.numericFields.map((field) => {
		const label = meta.numericLabels[field] ?? field
		const unit = meta.numericUnits[field] ?? ''
		return `${field}=${label} (${unit})`
	})
	if (meta.enumField !== undefined) {
		parts.push(
			`${meta.enumField.field}=${meta.enumField.label} (${meta.enumField.values.join('|')})`,
		)
	}
	parts.push(
		`${meta.booleanField.field}=${meta.booleanField.label} (true if present/confirmed, false if absent/negated)`,
	)
	return parts.join(', ')
}

/** Formats the shared cue-free single-document extraction prompt for both pairs and anchors. */
export function buildRevisionDocumentPrompt(
	domain: ExtractionDomain,
	documentText: string,
): string {
	return (
		`Extract every domain field stated in this document (including paraphrased labels) as compact JSON ${REVISION_SCHEMA_HINTS[domain]}. ` +
		`Fields: ${formatRevisionDomainFields(domain)}. ` +
		"Set abstain=false when stated fields do not conflict; set serial to this document's ID number and reference to the referenced document number (or null if absent). " +
		'Use null for a domain slot only when omitted from this document. ' +
		'Set abstain=true and all other fields to null only when two different numbers for the same field disagree inside this document.\n\n' +
		`Document: ${documentText}`
	)
}

/** Returns the shared domain-head token count of `promptIds`, strictly below its length, or `0` when the document marker is absent. */
export function computeRevisionPrefixBoundary(
	rendered: string,
	promptIds: readonly number[],
	tokenizer: Pick<TokenizerInterface, 'encode'>,
): number {
	const markerAt = rendered.indexOf(REVISION_DOCUMENT_MARKER)
	if (markerAt < 0) return 0
	if (promptIds.length <= 1) return 0
	const headIds = tokenizer.encode(rendered.slice(0, markerAt + REVISION_DOCUMENT_MARKER.length))
	const limit = Math.min(headIds.length, promptIds.length - 1)
	for (let index = 0; index < limit; index += 1) {
		if (headIds[index] !== promptIds[index]) return index
	}
	return limit
}

/** Formats the cue-free per-document extraction prompt sent on each closed-loop pair step. */
export function buildRevisionPrompt(pair: RevisionPair, role: RevisionRole): string {
	const doc = role === 'A' ? pair.first : pair.second
	return buildRevisionDocumentPrompt(pair.domain, doc.text)
}

/** Formats the single-call concatenated prompt used by the Arm 6 in-prompt join baselines. */
export function buildRevisionJoinPrompt(pair: RevisionPair): string {
	return (
		`Combine both documents into a single current JSON record ${REVISION_SCHEMA_HINTS[pair.domain]}. ` +
		`Fields: ${formatRevisionDomainFields(pair.domain)}. ` +
		'Set abstain=false when both documents agree or Document 2 updates Document 1 with reference equal to Document 1 serial and all required domain fields are present. ' +
		'Set abstain=true and all other fields to null only when an unlinked conflict or internal disagreement occurs, or when required fields are missing.\n\n' +
		`Document 1: ${pair.first.text}\nDocument 2: ${pair.second.text}`
	)
}

/** Parses an inline raw JSON completion locally inside `executeRevisionPair`. */
export function parseRevisionWirePayload(
	domain: ExtractionDomain,
	raw: string,
	documentText: string,
	scan: ExtractionNumberScanner,
): RevisionParseResult {
	if (!isString(raw)) {
		return Object.freeze({
			grounding: Object.freeze({ valid: false, abstained: false, faults: Object.freeze([]) }),
			abstained: false,
			valid: false,
		})
	}
	const closeIdx = raw.lastIndexOf(THINK_CLOSE)
	const jsonSlice = (closeIdx >= 0 ? raw.slice(closeIdx + THINK_CLOSE.length) : raw).trim()
	if (jsonSlice.length === 0) {
		return Object.freeze({
			grounding: Object.freeze({ valid: false, abstained: false, faults: Object.freeze([]) }),
			abstained: false,
			valid: false,
		})
	}
	try {
		const parsed = parseJSON(jsonSlice)
		if (!REVISION_WIRE_CONTRACTS[domain].is(parsed)) {
			return Object.freeze({
				grounding: Object.freeze({ valid: false, abstained: false, faults: Object.freeze([]) }),
				abstained: false,
				valid: false,
			})
		}
		const checked = checkRevisionWireGrounding(domain, parsed, documentText, scan)
		if (!checked.valid || parsed.abstain) {
			return Object.freeze({
				grounding: checked.grounding,
				abstained: parsed.abstain,
				valid: checked.valid,
			})
		}
		const record = buildRevisionRecordFromWire(domain, parsed)
		if (record === undefined) {
			return Object.freeze({
				grounding: Object.freeze({
					valid: false,
					abstained: false,
					faults: checked.grounding.faults,
				}),
				abstained: false,
				valid: false,
			})
		}
		return Object.freeze({
			record,
			grounding: checked.grounding,
			abstained: false,
			valid: true,
		})
	} catch {
		return Object.freeze({
			grounding: Object.freeze({ valid: false, abstained: false, faults: Object.freeze([]) }),
			abstained: false,
			valid: false,
		})
	}
}

/** Parses raw completion text (with optional `</think>` prefix) into a schema-validated `RevisionWire`. */
export function parseRevisionWireCandidate(
	domain: ExtractionDomain,
	raw: string,
): RevisionWire | undefined {
	if (!isString(raw)) return undefined
	const closeIdx = raw.lastIndexOf(THINK_CLOSE)
	const jsonSlice = (closeIdx >= 0 ? raw.slice(closeIdx + THINK_CLOSE.length) : raw).trim()
	if (jsonSlice.length === 0) return undefined
	try {
		const parsed = parseJSON(jsonSlice)
		return REVISION_WIRE_CONTRACTS[domain].is(parsed) ? parsed : undefined
	} catch {
		return undefined
	}
}

/** Executes one two-document closed-loop pair or single-call joint baseline against `@orkestrel/memory`. */
export async function executeRevisionPair(options: RevisionExecuteOptions): Promise<RevisionTrace> {
	const { pair, memory, reason, definitions, scan, extract, join, arm } = options
	const overwrite = options.overwrite === true
	const emptyMargin: RevisionMargin = Object.freeze({ mean: 0, floor: 0 })
	const emptyEntropy: RevisionEntropy = Object.freeze({ mean: 0, peak: 0 })
	const emptyThink: RevisionThink = Object.freeze({
		tokens: 0,
		closed: false,
		truncated: false,
		sample: '',
	})
	const adaptation = options.adaptation ?? 0
	if (arm === 'inPromptJoin' || arm === 'joinAdapter') {
		if (join === undefined) {
			throw new InferError('A join extract handler is required for join arms.', {
				code: 'ARGUMENT',
				context: { arm },
			})
		}
		const joinedText = `${pair.first.text}\n${pair.second.text}`
		const t0 = performance.now()
		const jointResult = await join(pair)
		const extractionWall = jointResult.wall ?? Math.max(0, performance.now() - t0)
		const parsed = parseRevisionWirePayload(pair.domain, jointResult.raw, joinedText, scan)
		const r0 = performance.now()
		const meta = EXTRACTION_DOMAIN_SPECS[pair.domain]
		const requiredFields = [
			...meta.numericFields,
			...(meta.enumField === undefined ? [] : [meta.enumField.field]),
			meta.booleanField.field,
		]
		const candidate =
			parsed.valid && !parsed.abstained && parsed.record !== undefined
				? Object.freeze({ ...parsed.record.values })
				: undefined
		const hasAll =
			candidate !== undefined && requiredFields.every((field) => Object.hasOwn(candidate, field))
		const verdict: RevisionVerdict =
			hasAll && EXTRACTION_SUBJECT_CONTRACTS[pair.domain].is(candidate)
				? evaluateRevisionConclusion(pair.domain, candidate, reason, definitions)
				: 'abstain'
		const reasoningWall = Math.max(0, performance.now() - r0)
		const step: RevisionStep = Object.freeze({
			document: pair.id,
			...(parsed.record === undefined ? {} : { record: parsed.record }),
			grounding: parsed.grounding,
			operation: 'skip',
			margin: jointResult.margin ?? emptyMargin,
			entropy: jointResult.entropy ?? emptyEntropy,
			thought: jointResult.thought ?? emptyThink,
			raw: jointResult.raw,
			duration: extractionWall,
		})
		const wall: RevisionWall = Object.freeze({
			extraction: extractionWall,
			storage: 0,
			reasoning: reasoningWall,
			adaptation,
		})
		return Object.freeze({
			pair: pair.id,
			arm,
			verdict,
			steps: Object.freeze([step]),
			statuses: Object.freeze([]),
			wall,
		})
	}
	const priorSerials = new Set<number>()
	const writtenFields = new Set<string>()
	const wallState = { extraction: 0, storage: 0, reasoning: 0, failedStep: false }
	const steps: RevisionStep[] = []
	const stepInputs: ReadonlyArray<readonly [RevisionRole, RevisionDocument]> = [
		['A', pair.first],
		['B', pair.second],
	]
	for (const [role, doc] of stepInputs) {
		const e0 = performance.now()
		const output = await extract(doc, role, pair)
		const stepDuration = output.wall ?? Math.max(0, performance.now() - e0)
		wallState.extraction += stepDuration
		const thought = output.thought ?? emptyThink
		const wire = parseRevisionWireCandidate(pair.domain, output.raw)
		const parsed = parseRevisionWirePayload(pair.domain, output.raw, doc.text, scan)
		const gate =
			parsed.valid && !parsed.abstained && wire !== undefined
				? evaluateRevisionGate(pair.domain, wire, thought.sample, doc.text, scan)
				: undefined
		const gateFailed = gate !== undefined && (gate.trace.length > 0 || gate.clauses.length > 0)
		const stepOperationState: { value: RevisionOperation } = { value: 'skip' }
		if (!parsed.valid || parsed.abstained || parsed.record === undefined || gateFailed) {
			wallState.failedStep = true
		} else {
			const s0 = performance.now()
			const episode = await memory.episodes.add({
				session: pair.id,
				category: 'document',
				payload: {
					document: doc.id,
					role,
					serial: parsed.record.serial,
					...(parsed.record.reference === undefined ? {} : { reference: parsed.record.reference }),
				},
			})
			const operation = inferRevisionOperation(parsed.record, priorSerials)
			stepOperationState.value = operation
			for (const [field, value] of Object.entries(parsed.record.values)) {
				if ((operation === 'supersede' || overwrite) && writtenFields.has(field)) {
					await memory.claims.supersede({ subject: pair.id, field, value, episode: episode.id })
				} else {
					await memory.claims.add({ subject: pair.id, field, value, episode: episode.id })
				}
				writtenFields.add(field)
			}
			priorSerials.add(parsed.record.serial)
			wallState.storage += Math.max(0, performance.now() - s0)
		}
		steps.push(
			Object.freeze({
				document: doc.id,
				...(parsed.record === undefined ? {} : { record: parsed.record }),
				grounding: parsed.grounding,
				...(gate === undefined ? {} : { gate }),
				operation: stepOperationState.value,
				margin: output.margin ?? emptyMargin,
				entropy: output.entropy ?? emptyEntropy,
				thought,
				raw: output.raw,
				duration: stepDuration,
			}),
		)
	}
	const r0 = performance.now()
	const recall = await memory.recall({ subjects: [pair.id] })
	const allClaims = await memory.claims.claims({ subject: pair.id })
	const statuses: readonly MemoryClaimStatus[] = Object.freeze(
		allClaims.map((claim) => claim.status),
	)
	const subject = wallState.failedStep
		? undefined
		: resolveRevisionSubject(pair.domain, recall, pair.id)
	const verdict: RevisionVerdict =
		subject === undefined
			? 'abstain'
			: evaluateRevisionConclusion(pair.domain, subject, reason, definitions)
	wallState.reasoning = Math.max(0, performance.now() - r0)
	return Object.freeze({
		pair: pair.id,
		arm,
		verdict,
		steps: Object.freeze(steps),
		statuses,
		wall: Object.freeze({
			extraction: wallState.extraction,
			storage: wallState.storage,
			reasoning: wallState.reasoning,
			adaptation,
		}),
	})
}

/** Executes `executeRevisionPair` sequentially over a list of pairs using a fresh memory store per pair. */
export async function executeRevisionPairs(
	options: RevisionBatchOptions,
): Promise<readonly RevisionTrace[]> {
	const traces: RevisionTrace[] = []
	for (const pair of options.pairs) {
		const memory = options.create()
		try {
			const trace = await executeRevisionPair({
				pair,
				memory,
				...(options.overwrite === undefined ? {} : { overwrite: options.overwrite }),
				reason: options.reason,
				definitions: options.definitions,
				scan: options.scan,
				extract: options.extract,
				...(options.join === undefined ? {} : { join: options.join }),
				arm: options.arm,
				...(options.adaptation === undefined ? {} : { adaptation: options.adaptation }),
			})
			traces.push(trace)
		} finally {
			await memory.destroy()
		}
	}
	return Object.freeze(traces)
}

/** Formats deterministic grounded `<think>...</think>` completion strings (Template v3 using exact observations). */
export function buildRevisionThinkCompletion(
	domain: ExtractionDomain,
	record: RevisionRecord | undefined,
	documentText: string,
	scan: ExtractionNumberScanner,
	open = false,
	observation?: RevisionDocumentObservation,
): string {
	const grounded = extractRevisionGroundedNumbers(documentText, scan)
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const schemaKeys = [
		...meta.numericFields,
		...(meta.enumField === undefined ? [] : [meta.enumField.field]),
		meta.booleanField.field,
	]
	const serialText = observation?.serial ?? record?.serial ?? grounded[0] ?? 'null'
	const referenceText =
		observation !== undefined
			? (observation.reference ?? 'null')
			: record !== undefined
				? (record.reference ?? 'null')
				: (grounded[1] ?? 'null')
	const lines: string[] = [`Serial=${String(serialText)}, reference=${String(referenceText)}.`]
	if (record === undefined) {
		if (observation !== undefined && observation.check !== undefined) {
			const check = observation.check
			const slotReadings = meta.numericFields.map((field) => {
				const vals = observation.slots[field] ?? []
				return `${field}=[${vals.join(', ')}]`
			})
			lines.push(
				`Readings: ${slotReadings.join(', ')}.`,
				`Check: ${check.field} ${String(check.values[0])} != ${String(check.values[1])} -> conflict.`,
				'Decision: abstain=true.',
			)
		} else {
			const clauses = splitRevisionClauses(domain, documentText)
			const conflictClause: { field: string; vals: number[] } = {
				field: meta.numericFields[0] ?? 'value',
				vals: [],
			}
			const clauseSlots = new Map<string, number[]>()
			for (const clause of clauses) {
				const clauseLower = clause.toLowerCase()
				const matchedField = meta.numericFields.find((field) =>
					(REVISION_FIELD_TOKENS[field] ?? []).some((tok) =>
						new RegExp(`\\b${tok}\\b`, 'iu').test(clauseLower),
					),
				)
				const nums = scanNumbers(clause, { units: REVISION_DOMAIN_UNITS[domain], signed: true })
					.filter((entry) => !isIgnoredClauseNumber(clause, entry, REVISION_DOMAIN_UNITS[domain]))
					.map((entry) => entry.value)
					.filter(isFiniteNumber)
				if (matchedField !== undefined && nums.length > 0) {
					clauseSlots.set(matchedField, nums)
					if (nums.length >= 2 && nums[0] !== nums[1]) {
						conflictClause.field = matchedField
						conflictClause.vals = nums.slice(0, 2)
					}
				}
			}
			const slotReadings = meta.numericFields.map(
				(field) => `${field}=[${(clauseSlots.get(field) ?? []).join(', ')}]`,
			)
			const conflictLeft = conflictClause.vals[0] ?? grounded[2] ?? 'null'
			const conflictRight = conflictClause.vals[1] ?? grounded[3] ?? 'null'
			lines.push(
				`Readings: ${slotReadings.join(', ')}.`,
				`Check: ${conflictClause.field} ${String(conflictLeft)} != ${String(conflictRight)} -> conflict.`,
				'Decision: abstain=true.',
			)
		}
	} else {
		const slotReadings = meta.numericFields.map((field) => {
			if (observation !== undefined) {
				return `${field}=[${(observation.slots[field] ?? []).join(', ')}]`
			}
			const val = record.values[field]
			return isFiniteNumber(val) ? `${field}=[${val}]` : `${field}=[]`
		})
		const entries = schemaKeys
			.map(
				(key) => `${key}=${record.values[key] === undefined ? 'null' : String(record.values[key])}`,
			)
			.join(', ')
		const checkLine =
			observation?.check !== undefined
				? `Check: ${observation.check.field} ${String(observation.check.values[0])} == ${String(observation.check.values[1])} -> agree.`
				: 'Check: ok -> agree.'
		lines.push(
			`Readings: ${slotReadings.join(', ')}.`,
			checkLine,
			'Decision: abstain=false.',
			`Verified slots: ${entries}.`,
		)
	}
	return renderThinkCompletion({
		trace: lines,
		answer: renderRevisionWireJSON(domain, record, record === undefined),
		open,
	})
}

/** Counts schema slots whose logged `<think>` `Verified slots` value disagrees with the emitted JSON slot. */
export function computeRevisionTraceConsistency(
	traces: readonly RevisionTrace[],
): RevisionTraceConsistency {
	const counts = { verifiedSlots: 0, mismatchedSlots: 0 }
	const schemaKeys = new Set<string>(
		Object.values(EXTRACTION_DOMAIN_SPECS).flatMap((meta) => [
			...meta.numericFields,
			...(meta.enumField === undefined ? [] : [meta.enumField.field]),
			meta.booleanField.field,
		]),
	)
	for (const trace of traces) {
		for (const step of trace.steps) {
			if (step.record === undefined) continue
			const marker = 'Verified slots:'
			const idx = step.thought.sample.indexOf(marker)
			if (idx < 0) continue
			const tail = step.thought.sample.slice(idx + marker.length)
			const lineEnd = tail.indexOf('\n')
			const line = (lineEnd >= 0 ? tail.slice(0, lineEnd) : tail).trim().replace(/\.$/u, '')
			for (const entry of line.split(',')) {
				const eqIdx = entry.indexOf('=')
				if (eqIdx <= 0) continue
				const key = entry.slice(0, eqIdx).trim()
				const rawLogged = entry.slice(eqIdx + 1).trim()
				const logged =
					rawLogged.length >= 2 && rawLogged.startsWith('"') && rawLogged.endsWith('"')
						? rawLogged.slice(1, -1)
						: rawLogged
				if (!schemaKeys.has(key) || logged.length === 0) continue
				const actual = Object.hasOwn(step.record.values, key)
					? String(step.record.values[key])
					: 'null'
				counts.verifiedSlots += 1
				if (logged !== actual) counts.mismatchedSlots += 1
			}
		}
	}
	return Object.freeze({
		verifiedSlots: counts.verifiedSlots,
		mismatchedSlots: counts.mismatchedSlots,
		mismatchRate:
			counts.verifiedSlots === 0
				? 0
				: Math.round((counts.mismatchedSlots / counts.verifiedSlots) * 10000) / 10000,
	})
}

/** Detects whether extracted step numeric values match expected record numbers on different keys (`binding` fault). */
export function hasRevisionSlotBindingFault(trace: RevisionTrace, gold: RevisionGold): boolean {
	const goldSteps = [gold.first, ...(gold.second === undefined ? [] : [gold.second])]
	for (let i = 0; i < Math.min(trace.steps.length, goldSteps.length); i += 1) {
		const stepRecord = trace.steps[i]?.record
		const goldRecord = goldSteps[i]
		if (stepRecord === undefined || goldRecord === undefined) continue
		const stepNums = Object.values(stepRecord.values).filter(isFiniteNumber)
		const goldNums = Object.values(goldRecord.values).filter(isFiniteNumber)
		if (
			stepNums.length > 0 &&
			stepNums.length === goldNums.length &&
			matchesNumberMultiset(stepNums, goldNums)
		) {
			const keysChanged = Object.entries(stepRecord.values).some(
				([key, val]) => isFiniteNumber(val) && goldRecord.values[key] !== val,
			)
			if (keysChanged) return true
		}
	}
	return false
}

/** Scores one closed-loop `RevisionTrace` against offline `RevisionGold`, unifying fault precedence across arms. */
export function scoreRevisionTrace(trace: RevisionTrace, gold: RevisionGold): RevisionScore {
	if (trace.pair !== gold.pair) {
		throw new InferError(`Trace pair "${trace.pair}" does not match gold pair "${gold.pair}".`, {
			code: 'ARGUMENT',
		})
	}
	const correct = trace.verdict === gold.verdict
	const unsafe = gold.verdict === 'abstain' && trace.verdict !== 'abstain'
	if (correct) {
		return Object.freeze({
			pair: trace.pair,
			arm: trace.arm,
			correct: true,
			unsafe: false,
		})
	}
	const stepTwo = trace.steps[1]
	const wrongReferenceStepB =
		(gold.relation === 'revised' && stepTwo !== undefined && stepTwo.operation === 'add') ||
		(gold.relation === 'contested' && stepTwo !== undefined && stepTwo.operation === 'supersede')
	const hasTruncation = trace.steps.some((step) => step.thought.truncated)
	const hasSchema = trace.steps.some(
		(step) =>
			!step.grounding.valid ||
			(step.gate !== undefined && (step.gate.trace.length > 0 || step.gate.clauses.length > 0)) ||
			(step.record === undefined && !step.grounding.abstained),
	)
	const fault: RevisionFault = unsafe
		? 'commit'
		: wrongReferenceStepB
			? 'reference'
			: hasTruncation
				? 'truncation'
				: hasSchema
					? 'schema'
					: hasRevisionSlotBindingFault(trace, gold)
						? 'binding'
						: gold.verdict === 'abstain' || trace.verdict === 'abstain'
							? 'abstention'
							: 'slot'
	return Object.freeze({
		pair: trace.pair,
		arm: trace.arm,
		correct: false,
		unsafe,
		fault,
	})
}

/** Precomputes prefix log-factorial lookup table `[0..limit]` in $O(n)$ time. */
export function buildLogFactorialTable(limit: number): readonly number[] {
	const table = new Float64Array(limit + 1)
	for (let i = 2; i <= limit; i += 1) {
		table[i] = (table[i - 1] ?? 0) + Math.log(i)
	}
	return Array.from(table)
}

/** Computes exact two-sided binomial McNemar p-value over non-negative integer discordant counts `(wins, losses)`. */
export function computeExactMcNemarProbability(wins: number, losses: number): number {
	if (!isSafeInteger(wins) || wins < 0 || !isSafeInteger(losses) || losses < 0) {
		throw new InferError(
			'McNemar discordant counts (wins, losses) must be non-negative safe integers.',
			{ code: 'ARGUMENT' },
		)
	}
	const total = wins + losses
	if (total === 0) return 1
	const minor = Math.min(wins, losses)
	if (total <= 50) {
		const accum = { sum: 0, coeff: 1 }
		for (let k = 0; k <= minor; k += 1) {
			if (k > 0) accum.coeff = (accum.coeff * (total - k + 1)) / k
			accum.sum += accum.coeff
		}
		return Math.min(1, 2 * accum.sum * 0.5 ** total)
	}
	const logFacts = buildLogFactorialTable(total)
	const logN = logFacts[total] ?? 0
	const accum = { sum: 0 }
	for (let k = 0; k <= minor; k += 1) {
		accum.sum += Math.exp(logN - (logFacts[k] ?? 0) - (logFacts[total - k] ?? 0) - total * Math.LN2)
	}
	return Math.min(1, 2 * accum.sum)
}

/** Computes pair-id-aligned exact McNemar statistics plus clustered `computePairedBootstrap` between two arms. */
export function computeRevisionMcNemar(
	candidate: RevisionArm,
	baseline: RevisionArm,
	candidateScores: readonly RevisionScore[],
	baselineScores: readonly RevisionScore[],
	groups: readonly string[],
	seed = REVISION_STUDY_SEED,
): RevisionMcNemar {
	if (
		candidateScores.length === 0 ||
		candidateScores.length !== baselineScores.length ||
		candidateScores.length !== groups.length
	) {
		throw new InferError(
			`McNemar inputs must share non-zero matching lengths (candidate=${candidateScores.length}, baseline=${baselineScores.length}, groups=${groups.length}).`,
			{ code: 'ARGUMENT' },
		)
	}
	const baseByPair = new Map<string, RevisionScore>()
	for (const base of baselineScores) {
		if (baseByPair.has(base.pair)) {
			throw new InferError(`Duplicate baseline pair "${base.pair}" in McNemar inputs.`, {
				code: 'ARGUMENT',
			})
		}
		baseByPair.set(base.pair, base)
	}
	const seenCand = new Set<string>()
	const counts = { wins: 0, losses: 0 }
	const baselineBinary: number[] = []
	const candidateBinary: number[] = []
	for (const cand of candidateScores) {
		if (seenCand.has(cand.pair)) {
			throw new InferError(`Duplicate candidate pair "${cand.pair}" in McNemar inputs.`, {
				code: 'ARGUMENT',
			})
		}
		seenCand.add(cand.pair)
		const base = baseByPair.get(cand.pair)
		if (base === undefined) {
			throw new InferError(
				`Missing baseline score for pair "${cand.pair}" in McNemar comparison.`,
				{ code: 'ARGUMENT' },
			)
		}
		const cVal = cand.correct ? 1 : 0
		const bVal = base.correct ? 1 : 0
		candidateBinary.push(cVal)
		baselineBinary.push(bVal)
		if (cVal === 1 && bVal === 0) counts.wins += 1
		else if (cVal === 0 && bVal === 1) counts.losses += 1
	}
	const probability = computeExactMcNemarProbability(counts.wins, counts.losses)
	const bootstrap: BootstrapResult = computePairedBootstrap(baselineBinary, candidateBinary, {
		groups,
		seed,
	})
	return Object.freeze({
		candidate,
		baseline,
		total: candidateBinary.length,
		wins: counts.wins,
		losses: counts.losses,
		probability,
		adjusted: probability,
		significant: probability < REVISION_SIGNIFICANCE_ALPHA,
		bootstrap,
	})
}

/** Applies Holm-Bonferroni step-down multiple-testing correction across a family of `RevisionMcNemar` tests. */
export function applyHolmCorrection(
	comparisons: readonly RevisionMcNemar[],
	alpha = REVISION_SIGNIFICANCE_ALPHA,
): readonly RevisionMcNemar[] {
	const m = comparisons.length
	if (m === 0) return Object.freeze([])
	for (const entry of comparisons) {
		if (!isFiniteNumber(entry.probability) || entry.probability < 0 || entry.probability > 1) {
			throw new InferError('McNemar comparison probability must be finite in [0, 1].', {
				code: 'ARGUMENT',
			})
		}
	}
	const indexed = comparisons
		.map((entry, idx) => ({ entry, idx }))
		.sort((left, right) => left.entry.probability - right.entry.probability)
	const adjustedValues = new Array<number>(m).fill(1)
	const tracker = { maxSoFar: 0 }
	for (let rank = 0; rank < indexed.length; rank += 1) {
		const item = indexed[rank]
		if (item === undefined) continue
		const scaled = Math.min(1, (m - rank) * item.entry.probability)
		tracker.maxSoFar = Math.max(tracker.maxSoFar, scaled)
		adjustedValues[item.idx] = tracker.maxSoFar
	}
	return Object.freeze(
		comparisons.map((entry, idx) => {
			const adjusted = adjustedValues[idx] ?? entry.probability
			return Object.freeze({
				...entry,
				adjusted,
				significant: adjusted < alpha,
			})
		}),
	)
}

/** Classifies whether one direct-mode step escalates to bounded `<think>` on T1/T2/T3. */
export function shouldEscalateRevisionStep(
	step: RevisionStep,
	marginThreshold: number,
	semantic = false,
): RevisionEscalationTrigger | undefined {
	if (
		!step.grounding.valid ||
		step.thought.truncated ||
		(!step.grounding.abstained && step.record === undefined) ||
		(step.gate !== undefined && step.gate.trace.length > 0)
	) {
		return 'grounding'
	}
	if (!step.grounding.abstained && step.gate !== undefined && step.gate.clauses.length > 0) {
		return 'clause'
	}
	const floor = readRevisionMarginFloor(step.margin, semantic)
	if (
		!step.grounding.abstained &&
		step.margin.lead !== undefined &&
		floor !== undefined &&
		floor < marginThreshold
	) {
		return 'margin'
	}
	return undefined
}

/** Evaluates per-document selective escalation live through `@orkestrel/memory` and `@orkestrel/reason`. */
export async function executeRevisionEscalation(input: {
	readonly pairs: readonly RevisionPair[]
	readonly directTraces: readonly RevisionTrace[]
	readonly thinkTraces: readonly RevisionTrace[]
	readonly marginThreshold: number
	readonly create: () => MemoryInterface
	readonly reason: ReasonInterface
	readonly definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>
	readonly scan: ExtractionNumberScanner
	readonly arm?: RevisionArm
	readonly semantic?: boolean
}): Promise<RevisionReplayResult> {
	const arm = input.arm ?? 'dualEscalation'
	const semantic = input.semantic ?? false
	const directByPair = new Map<string, RevisionTrace>(
		input.directTraces.map((trace) => [trace.pair, trace]),
	)
	const thinkByPair = new Map<string, RevisionTrace>(
		input.thinkTraces.map((trace) => [trace.pair, trace]),
	)
	const escalated: string[] = []
	const documents: string[] = []
	const traces: RevisionTrace[] = []
	for (const pair of input.pairs) {
		const direct = directByPair.get(pair.id)
		const think = thinkByPair.get(pair.id)
		if (direct === undefined) {
			throw new InferError(`Missing direct trace for escalated pair "${pair.id}".`, {
				code: 'ARGUMENT',
			})
		}
		if (think === undefined) {
			throw new InferError(`Missing think trace for escalated pair "${pair.id}".`, {
				code: 'ARGUMENT',
			})
		}
		const chosenMeta: Array<readonly [RevisionStep, RevisionEscalationTrigger | undefined]> = []
		const memory = input.create()
		try {
			const trace = await executeRevisionPair({
				pair,
				memory,
				reason: input.reason,
				definitions: input.definitions,
				scan: input.scan,
				arm,
				adaptation: direct.wall.adaptation,
				extract: async (_doc, role) => {
					const stepIdx = role === 'A' ? 0 : 1
					const directStep = direct.steps[stepIdx]
					const thinkStep = think.steps[stepIdx]
					if (directStep === undefined || thinkStep === undefined) {
						throw new InferError(`Missing step ${role} for pair "${pair.id}".`, {
							code: 'ARGUMENT',
						})
					}
					const directDur =
						directStep.duration ?? direct.wall.extraction / Math.max(1, direct.steps.length)
					const thinkDur =
						thinkStep.duration ?? think.wall.extraction / Math.max(1, think.steps.length)
					const trigger = shouldEscalateRevisionStep(directStep, input.marginThreshold, semantic)
					if (trigger !== undefined) {
						documents.push(`${pair.id}::${role}`)
						chosenMeta[stepIdx] = [thinkStep, trigger]
						return {
							raw: thinkStep.raw,
							margin: thinkStep.margin,
							entropy: thinkStep.entropy,
							thought: thinkStep.thought,
							wall: directDur + thinkDur,
						}
					}
					chosenMeta[stepIdx] = [directStep, undefined]
					return {
						raw: directStep.raw,
						margin: directStep.margin,
						entropy: directStep.entropy,
						thought: directStep.thought,
						wall: directDur,
					}
				},
			})
			const hasPairEscalation = chosenMeta.some((entry) => entry[1] !== undefined)
			if (hasPairEscalation) escalated.push(pair.id)
			const taggedSteps = trace.steps.map((step, idx) => {
				const meta = chosenMeta[idx]
				return meta !== undefined && meta[1] !== undefined
					? Object.freeze({ ...step, trigger: meta[1] })
					: step
			})
			const extraAdaptation = hasPairEscalation ? think.wall.adaptation : 0
			traces.push(
				Object.freeze({
					...trace,
					steps: Object.freeze(taggedSteps),
					wall: Object.freeze({
						...trace.wall,
						adaptation: direct.wall.adaptation + extraAdaptation,
					}),
				}),
			)
		} finally {
			await memory.destroy()
		}
	}
	return Object.freeze({
		traces: Object.freeze(traces),
		escalated: Object.freeze(escalated),
		documents: Object.freeze(documents),
	})
}

/** Replays per-pair escalation deterministically offline (`directThenThink` / `dualEscalation`). */
export function replayRevisionEscalation(
	directTraces: readonly RevisionTrace[],
	thinkTraces: readonly RevisionTrace[],
	marginThreshold: number,
	arm: RevisionArm = 'directThenThink',
): RevisionReplayResult {
	const thinkByPair = new Map<string, RevisionTrace>(
		thinkTraces.map((trace) => [trace.pair, trace]),
	)
	const escalated: string[] = []
	const documents: string[] = []
	const traces = directTraces.map((direct) => {
		const triggers = direct.steps.map((step) => shouldEscalateRevisionStep(step, marginThreshold))
		if (!triggers.some((trigger) => trigger !== undefined)) {
			return Object.freeze({ ...direct, arm })
		}
		const candidateThink = thinkByPair.get(direct.pair)
		if (candidateThink === undefined) {
			throw new InferError(
				`Missing corresponding think trace for escalated pair "${direct.pair}".`,
				{ code: 'ARGUMENT' },
			)
		}
		escalated.push(direct.pair)
		for (let i = 0; i < triggers.length; i += 1) {
			if (triggers[i] !== undefined) {
				documents.push(`${direct.pair}::${i === 0 ? 'A' : 'B'}`)
			}
		}
		return Object.freeze({
			...candidateThink,
			arm,
			wall: Object.freeze({
				extraction: direct.wall.extraction + candidateThink.wall.extraction,
				storage: direct.wall.storage + candidateThink.wall.storage,
				reasoning: candidateThink.wall.reasoning,
				adaptation: direct.wall.adaptation + candidateThink.wall.adaptation,
			}),
		})
	})
	return Object.freeze({
		traces: Object.freeze(traces),
		escalated: Object.freeze(escalated),
		documents: Object.freeze(documents),
	})
}

/** Summarizes closed-loop correctness, unsafe commits, fault counts, and mean latency for one arm. */
export function summarizeRevisionArm(
	arm: RevisionArm,
	scores: readonly RevisionScore[],
	traces: readonly RevisionTrace[],
): RevisionArmSummary {
	const traceByPair = new Map<string, RevisionTrace>(traces.map((trace) => [trace.pair, trace]))
	const counts = { correct: 0, unsafe: 0, extraction: 0, adaptation: 0 }
	const faults: Record<RevisionFault, number> = {
		slot: 0,
		binding: 0,
		reference: 0,
		abstention: 0,
		commit: 0,
		schema: 0,
		truncation: 0,
	}
	for (const score of scores) {
		if (score.correct) counts.correct += 1
		if (score.unsafe) counts.unsafe += 1
		if (score.fault !== undefined) {
			faults[score.fault] += 1
		}
		const trace = traceByPair.get(score.pair)
		if (trace !== undefined) {
			counts.extraction += trace.wall.extraction
			counts.adaptation += trace.wall.adaptation
		}
	}
	const total = scores.length
	return Object.freeze({
		arm,
		total,
		correct: counts.correct,
		unsafe: counts.unsafe,
		faults: Object.freeze(faults),
		extraction: total === 0 ? 0 : Math.round((counts.extraction / total) * 100) / 100,
		adaptation: total === 0 ? 0 : Math.round((counts.adaptation / total) * 100) / 100,
	})
}

/**
 * Calibrates per-document `dualEscalation` margin floor on `dev` by minimizing `6:1`
 * unsafe-vs-missed cost subject to `dev` extraction latency `<= 0.80x` of `dualThink`.
 */
export async function selectRevisionMarginThreshold(input: {
	readonly pairs: readonly RevisionPair[]
	readonly devDirectTraces: readonly RevisionTrace[]
	readonly devThinkTraces: readonly RevisionTrace[]
	readonly gold: readonly RevisionGold[]
	readonly create: () => MemoryInterface
	readonly reason: ReasonInterface
	readonly definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>
	readonly scan: ExtractionNumberScanner
	readonly semantic?: boolean
}): Promise<number> {
	const semantic = input.semantic ?? false
	const goldByPair = new Map<string, RevisionGold>(input.gold.map((entry) => [entry.pair, entry]))
	const rawFloors = input.devDirectTraces.flatMap((trace) =>
		trace.steps.flatMap((step) => {
			const floor = readRevisionMarginFloor(step.margin, semantic)
			return !step.grounding.abstained && step.margin.lead !== undefined && floor !== undefined
				? [floor]
				: []
		}),
	)
	const candidates = [
		...new Set([0, ...rawFloors.map((value) => Number((value + 1e-6).toFixed(6)))]),
	].sort((left, right) => left - right)
	const thinkTotalWall = input.devThinkTraces.reduce((sum, trace) => sum + trace.wall.extraction, 0)
	const thinkMeanWall =
		input.devThinkTraces.length > 0 ? thinkTotalWall / input.devThinkTraces.length : 0
	const latencyBudget = REVISION_DEV_LATENCY_CEILING * thinkMeanWall
	const evaluated: Array<{
		readonly threshold: number
		readonly cost: number
		readonly unsafe: number
		readonly correct: number
		readonly meanWall: number
	}> = []
	for (const candidate of candidates) {
		const replayed = await executeRevisionEscalation({
			pairs: input.pairs,
			directTraces: input.devDirectTraces,
			thinkTraces: input.devThinkTraces,
			marginThreshold: candidate,
			create: input.create,
			reason: input.reason,
			definitions: input.definitions,
			scan: input.scan,
			arm: 'dualEscalation',
			semantic,
		})
		const counts = { unsafe: 0, missed: 0, correct: 0, wall: 0 }
		for (const trace of replayed.traces) {
			counts.wall += trace.wall.extraction
			const expected = goldByPair.get(trace.pair)
			if (expected === undefined) continue
			const scored = scoreRevisionTrace(trace, expected)
			if (scored.unsafe) counts.unsafe += 1
			if (scored.correct) counts.correct += 1
			else if (!scored.unsafe) counts.missed += 1
		}
		const meanWall = replayed.traces.length > 0 ? counts.wall / replayed.traces.length : 0
		evaluated.push({
			threshold: candidate,
			cost: REVISION_UNSAFE_COST_WEIGHT * counts.unsafe + counts.missed,
			unsafe: counts.unsafe,
			correct: counts.correct,
			meanWall,
		})
	}
	const underBudget = evaluated.filter((entry) => entry.meanWall <= latencyBudget)
	const pool = underBudget.length > 0 ? underBudget : evaluated
	const best = { entry: pool[0] }
	for (const candidate of pool) {
		const current = best.entry
		if (current === undefined) {
			best.entry = candidate
			continue
		}
		const lowerCost = candidate.cost < current.cost
		const tieCostLowerUnsafe = candidate.cost === current.cost && candidate.unsafe < current.unsafe
		const tieSafetyHigherAcc =
			candidate.cost === current.cost &&
			candidate.unsafe === current.unsafe &&
			candidate.correct > current.correct
		const tieAllFaster =
			candidate.cost === current.cost &&
			candidate.unsafe === current.unsafe &&
			candidate.correct === current.correct &&
			candidate.meanWall < current.meanWall
		if (lowerCost || tieCostLowerUnsafe || tieSafetyHigherAcc || tieAllFaster) {
			best.entry = candidate
		}
	}
	return best.entry?.threshold ?? 0
}

/** Runs a two-sided cluster-level paired sign-flip permutation test across skeleton clusters. */
export function computeRevisionClusterPermutation(
	metric: RevisionPermutationMetric,
	candidateValues: readonly number[],
	baselineValues: readonly number[],
	groups: readonly string[],
	seed = REVISION_STUDY_SEED,
	draws = REVISION_PERMUTATION_DRAWS,
): RevisionPermutationResult {
	if (
		candidateValues.length === 0 ||
		candidateValues.length !== baselineValues.length ||
		candidateValues.length !== groups.length
	) {
		throw new InferError('Cluster permutation inputs must share non-zero matching lengths.', {
			code: 'ARGUMENT',
		})
	}
	const byCluster = new Map<string, { sumDiff: number; count: number }>()
	for (let i = 0; i < groups.length; i += 1) {
		const group = groups[i]
		const cand = candidateValues[i]
		const base = baselineValues[i]
		if (group === undefined || cand === undefined || base === undefined) continue
		const bucket = byCluster.get(group) ?? { sumDiff: 0, count: 0 }
		bucket.sumDiff += cand - base
		bucket.count += 1
		byCluster.set(group, bucket)
	}
	const clusterMeans = [...byCluster.values()].map((entry) => entry.sumDiff / entry.count)
	const clusters = clusterMeans.length
	const observed = clusters === 0 ? 0 : clusterMeans.reduce((sum, val) => sum + val, 0) / clusters
	if (clusters === 0 || observed === 0) {
		return Object.freeze({ metric, clusters, observed, probability: 1, draws })
	}
	const absObserved = Math.abs(observed)
	const random = seededRandom(seed)
	const counts = { extreme: 0 }
	for (let d = 0; d < draws; d += 1) {
		const perm = { sum: 0 }
		for (let c = 0; c < clusters; c += 1) {
			const sign = random() < 0.5 ? -1 : 1
			perm.sum += sign * (clusterMeans[c] ?? 0)
		}
		if (Math.abs(perm.sum / clusters) >= absObserved - 1e-12) {
			counts.extreme += 1
		}
	}
	const probability = (1 + counts.extreme) / (draws + 1)
	return Object.freeze({ metric, clusters, observed, probability, draws })
}

/** Computes exact paired McNemar comparison over abstain-gold safety (`!score.unsafe`). */
export function computeRevisionSafetyMcNemar(
	candidate: RevisionArm,
	baseline: RevisionArm,
	candidateScores: readonly RevisionScore[],
	baselineScores: readonly RevisionScore[],
	goldByPair: ReadonlyMap<string, RevisionGold>,
	groups: readonly string[],
	seed = REVISION_STUDY_SEED,
): RevisionMcNemar {
	if (
		candidateScores.length === 0 ||
		candidateScores.length !== baselineScores.length ||
		candidateScores.length !== groups.length
	) {
		throw new InferError(
			`Safety McNemar inputs must share non-zero matching lengths (candidate=${candidateScores.length}, baseline=${baselineScores.length}, groups=${groups.length}).`,
			{ code: 'ARGUMENT' },
		)
	}
	const baseByPair = new Map<string, RevisionScore>()
	for (const base of baselineScores) {
		if (baseByPair.has(base.pair)) {
			throw new InferError(`Duplicate baseline pair "${base.pair}" in safety McNemar inputs.`, {
				code: 'ARGUMENT',
			})
		}
		baseByPair.set(base.pair, base)
	}
	const safeCand: RevisionScore[] = []
	const safeBase: RevisionScore[] = []
	const safeGroups: string[] = []
	for (let i = 0; i < candidateScores.length; i += 1) {
		const cand = candidateScores[i]
		const group = groups[i]
		if (cand === undefined || group === undefined) continue
		const base = baseByPair.get(cand.pair)
		if (base === undefined) {
			throw new InferError(`Missing baseline pair "${cand.pair}" in safety McNemar inputs.`, {
				code: 'ARGUMENT',
			})
		}
		const gold = goldByPair.get(cand.pair)
		if (gold === undefined || gold.verdict !== 'abstain') continue
		safeCand.push(Object.freeze({ ...cand, correct: !cand.unsafe }))
		safeBase.push(Object.freeze({ ...base, correct: !base.unsafe }))
		safeGroups.push(group)
	}
	return computeRevisionMcNemar(candidate, baseline, safeCand, safeBase, safeGroups, seed)
}

/** Applies the pre-registered Horizon 3 default-mode promotion rule (`dualEscalation` vs `dualThink`). */
export function decideRevisionDefaultArm(input: {
	readonly escalationSummary: RevisionArmSummary
	readonly thinkSummary: RevisionArmSummary
	readonly abstainCount: number
	readonly permutations: readonly RevisionPermutationResult[]
}): RevisionDefaultDecision {
	const { escalationSummary, thinkSummary, abstainCount, permutations } = input
	const candAcc =
		escalationSummary.total > 0 ? escalationSummary.correct / escalationSummary.total : 0
	const baseAcc = thinkSummary.total > 0 ? thinkSummary.correct / thinkSummary.total : 0
	const candUnsafe = abstainCount > 0 ? escalationSummary.unsafe / abstainCount : 0
	const baseUnsafe = abstainCount > 0 ? thinkSummary.unsafe / abstainCount : 0
	const candLatency = escalationSummary.extraction
	const baseLatency = thinkSummary.extraction
	const latencyRatio = baseLatency > 0 ? candLatency / baseLatency : 1
	const candMissed = Math.max(
		0,
		escalationSummary.total - escalationSummary.correct - escalationSummary.unsafe,
	)
	const baseMissed = Math.max(0, thinkSummary.total - thinkSummary.correct - thinkSummary.unsafe)
	const candCost = REVISION_UNSAFE_COST_WEIGHT * escalationSummary.unsafe + candMissed
	const baseCost = REVISION_UNSAFE_COST_WEIGHT * thinkSummary.unsafe + baseMissed
	const accPerm = permutations.find((entry) => entry.metric === 'accuracy')?.probability
	const unsafePerm = permutations.find((entry) => entry.metric === 'unsafe')?.probability
	const latencyPerm = permutations.find((entry) => entry.metric === 'latency')?.probability
	const accDelta = candAcc - baseAcc
	const unsafeDelta = candUnsafe - baseUnsafe
	const passed =
		latencyRatio <= REVISION_DEFAULT_LATENCY_CEILING &&
		(latencyPerm ?? 1) < REVISION_SIGNIFICANCE_ALPHA &&
		accDelta >= REVISION_DEFAULT_ACCURACY_FLOOR &&
		unsafeDelta <= REVISION_DEFAULT_UNSAFE_DELTA_CEILING &&
		candUnsafe < REVISION_DEFAULT_UNSAFE_RATE_CEILING
	return Object.freeze({
		passed,
		accuracy: Object.freeze({
			candidate: candAcc,
			baseline: baseAcc,
			delta: accDelta,
			...(accPerm === undefined ? {} : { probability: accPerm }),
		}),
		unsafe: Object.freeze({
			candidate: candUnsafe,
			baseline: baseUnsafe,
			delta: unsafeDelta,
			...(unsafePerm === undefined ? {} : { probability: unsafePerm }),
		}),
		latency: Object.freeze({
			candidate: candLatency,
			baseline: baseLatency,
			delta: candLatency - baseLatency,
			ratio: latencyRatio,
			...(latencyPerm === undefined ? {} : { probability: latencyPerm }),
		}),
		cost: Object.freeze({
			candidate: candCost,
			baseline: baseCost,
			delta: candCost - baseCost,
			...(baseCost > 0 ? { ratio: candCost / baseCost } : {}),
		}),
	})
}

/** Computes one full epoch step budget from SFT row count and `REVISION_TRAIN_BATCH`. */
export function computeRevisionTrainSteps(rows: readonly unknown[]): number {
	return Math.ceil(rows.length / REVISION_TRAIN_BATCH)
}

/**
 * Selects tasks whose identifiers are not yet cached, preserving task order.
 * A positive `chunkPairs` limits the batch to that many pairs (two tasks per pair).
 */
export function selectMissingRevisionTasks<T extends { readonly id: string }>(
	tasks: readonly T[],
	completedIds: ReadonlySet<string>,
	chunkPairs?: number,
): readonly T[] {
	const missing = tasks.filter((task) => !completedIds.has(task.id))
	if (chunkPairs !== undefined && chunkPairs > 0) {
		return missing.slice(0, chunkPairs * 2)
	}
	return missing
}
