import type { TokenizerInterface } from '@orkestrel/infer'
import type { ReadNumber } from '@orkestrel/interpret'
import type { MemoryClaimStatus, MemoryRecall } from '@orkestrel/memory'
import type { LogicalDefinition, ReasonInterface, Subject } from '@orkestrel/reason'
import type { BootstrapResult, GroundedRecordFault, GroundedRecordResult } from '@orkestrel/train'
import type { ExtractionDomain, ExtractionNumberScanner } from '../extraction/types.ts'
import type {
	RevisionAbstentionRoute,
	RevisionAlignmentOptions,
	RevisionArm,
	RevisionArmSummary,
	RevisionBatchOptions,
	RevisionClauseFault,
	RevisionClusterMode,
	RevisionDeclaration,
	RevisionDefaultDecision,
	RevisionDefaultMatchup,
	RevisionDocumentObservation,
	RevisionCursor,
	RevisionDistractor,
	RevisionDocument,
	RevisionDraw,
	RevisionDrawAlignment,
	RevisionDrawCategory,
	RevisionDrawClassification,
	RevisionDuplicateFault,
	RevisionEntropy,
	RevisionEscalationOptions,
	RevisionEscalationTrigger,
	RevisionExecuteOptions,
	RevisionFault,
	RevisionGateResult,
	RevisionGold,
	RevisionLayout,
	RevisionLayoutContent,
	RevisionLayoutFact,
	RevisionLogitStatistics,
	RevisionMargin,
	RevisionMcNemar,
	RevisionMetricDelta,
	RevisionOperation,
	RevisionPair,
	RevisionParseResult,
	RevisionPDFBlock,
	RevisionPDFExtractResult,
	RevisionPDFFont,
	RevisionPDFPage,
	RevisionPDFRow,
	RevisionPermutationMetric,
	RevisionPermutationResult,
	RevisionPolarity,
	RevisionRecord,
	RevisionReplayOptions,
	RevisionReplayResult,
	RevisionRole,
	RevisionScore,
	RevisionStep,
	RevisionStepEscalationOptions,
	RevisionThink,
	RevisionThinkSplit,
	RevisionThresholdOptions,
	RevisionTier,
	RevisionTrace,
	RevisionTraceConsistency,
	RevisionTraceFault,
	RevisionVerdict,
	RevisionWall,
	RevisionWire,
	RevisionDecisionOptions,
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
import { scanDeclarations, scanNumbers } from '@orkestrel/interpret'
import { recallToSubject } from '@orkestrel/memory'
import {
	createPDFDocument,
	createPDFInMemorySource,
	createPDFPageAnalyzer,
	PDF_DEFAULT_TEXT_LAYOUT,
	PDF_HELVETICA_WIDTHS,
	renderPDFText,
} from '@orkestrel/pdf'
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
	REVISION_BETWEEN_CONNECTOR_PATTERN,
	REVISION_BETWEEN_OPENER_PATTERN,
	REVISION_CLAUSE_VERB_SOURCE,
	REVISION_CONFLICT_CUE_PATTERN,
	REVISION_CONTEXT_LIMIT,
	REVISION_DATE_SPAN_PATTERN,
	REVISION_DEFAULT_ESCALATION_TRIGGERS,
	REVISION_DEFAULT_SAFETY_UPPER_CEILING,
	REVISION_DEFAULT_UNSAFE_RATE_CEILING,
	REVISION_DEV_LATENCY_CEILING,
	REVISION_DOCUMENT_MARKER,
	REVISION_DOMAIN_UNITS,
	REVISION_FIELD_TOKENS,
	REVISION_FIELD_UNITS,
	REVISION_HEADER_LABEL_EXCLUSIONS,
	REVISION_HEADER_LABEL_PREFIXES,
	REVISION_HEADER_NUMBER_PATTERN,
	REVISION_IDENTIFIER_SPAN_PATTERN,
	REVISION_IGNORED_REFERENCE_KINDS,
	REVISION_LAYOUT_TITLES,
	REVISION_PAGE_SPAN_PATTERN,
	REVISION_PDF_BODY_WIDTH,
	REVISION_PDF_LEADING_FACTOR,
	REVISION_PDF_PAGE,
	REVISION_PERMUTATION_DRAWS,
	REVISION_RANGE_CONNECTOR_PATTERN,
	REVISION_SCHEMA_HINTS,
	REVISION_SEMANTIC_CATEGORIES,
	REVISION_SHARED_UNIT_CONNECTOR_PATTERN,
	REVISION_SIGNIFICANCE_ALPHA,
	REVISION_STACKED_COLUMN_HEADERS,
	REVISION_STUDY_SEED,
	REVISION_SYNTAX_PATTERN,
	REVISION_TIER_CONTEXT_LIMITS,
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
): RevisionPolarity {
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

/** Replaces calendar date, page marker, and printed identifier spans with spaces of equal length so offsets survive. */
export function maskRevisionSpans(text: string): string {
	return [
		REVISION_DATE_SPAN_PATTERN,
		REVISION_PAGE_SPAN_PATTERN,
		REVISION_IDENTIFIER_SPAN_PATTERN,
	].reduce((masked, pattern) => masked.replaceAll(pattern, (span) => ' '.repeat(span.length)), text)
}

/** Extracts finite numeric tokens after masking date, page, and identifier spans and excluding leading list markers so framing numbers never ground a slot. */
export function extractRevisionSlotGroundedNumbers(
	documentText: string,
	scan: ExtractionNumberScanner,
): readonly number[] {
	return extractRevisionGroundedNumbers(maskRevisionSpans(documentText), (input) =>
		scan(input).filter((entry) => entry.foreign !== 'list'),
	)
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
	const slotChecked = scanGroundedRecord({
		candidate: value,
		source: extractRevisionSlotGroundedNumbers(documentText, scan),
		fields: presentNumeric,
		counted: false,
	})
	const slotFaults = slotChecked.faults.filter(
		(fault) =>
			fault.reason === 'ungrounded' && !checked.faults.some((prior) => prior.field === fault.field),
	)
	messages.push(
		...slotFaults.map(
			(fault) =>
				`Numeric value ${String(fault.value)} for field "${fault.field}" is grounded only in a date, page, or identifier span.`,
		),
	)
	const faults = Object.freeze([...checked.faults, ...slotFaults])
	const valid = checked.valid && messages.length === 0
	return Object.freeze({
		valid,
		grounding: Object.freeze({ valid, abstained: false, faults }),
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

/** Checks whether a `ReadNumber` represents document framing noise rather than a candidate reading. */
export function matchesIgnoredClauseNumber(
	clause: string,
	entry: ReadNumber,
	units: readonly string[] = [],
): boolean {
	if (
		!isFiniteNumber(entry.value) ||
		entry.unreadable !== undefined ||
		entry.foreign !== undefined ||
		entry.bound?.relation === 'between'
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
		const trailing = clause.slice(entry.end).trimStart()
		const hasUnit = entry.unit !== undefined || matchesRevisionUnitPrefix(units, trailing)
		if (!hasUnit || REVISION_IGNORED_REFERENCE_KINDS.includes(entry.reference)) return true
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
	return matchesRevisionUnitList(uniqueUnits, clauseLower.slice(entry.end).trimStart(), entry)
}

/** Checks whether trailing text begins with any unit label in `units`. */
export function matchesRevisionUnitPrefix(units: readonly string[], trailing: string): boolean {
	const trimmed = trailing.trimStart()
	return units.some((unit) => new RegExp(`^${unit}(?:\\b|$)`, 'iu').test(trimmed))
}

/** Checks whether a scanned number carries one of `units` through its parsed unit, dimension, percent or money flag, or the lowercase text trailing it. */
export function matchesRevisionUnitList(
	units: readonly string[],
	trailingLower: string,
	entry: ReadNumber,
): boolean {
	const entryUnit = entry.unit?.toLowerCase()
	const entryDimension = entry.dimension?.toLowerCase()
	return (
		units.some(
			(unit) =>
				entryUnit === unit ||
				entryDimension === unit ||
				(entry.percent === true && (unit === 'pct' || unit === 'percent' || unit === 'ratio')) ||
				(entry.money === true && (unit === 'usd' || unit === 'dollar' || unit === 'dollars')),
		) || matchesRevisionUnitPrefix(units, trailingLower)
	)
}

/** Checks whether a scanned clause number carries an explicit unit or dimension matching `field`. */
export function hasRevisionFieldUnit(field: string, clause: string, entry: ReadNumber): boolean {
	return matchesRevisionUnitList(
		REVISION_FIELD_UNITS[field] ?? [],
		clause.slice(entry.end).toLowerCase().trimStart(),
		entry,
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
 * Checks whether `entry` and `matchedEntry` are the two endpoints of one numeric range such as `8 hours to 33 hours`
 * or `between 8 hours and 33 hours`. `@orkestrel/interpret` marks bare `6.5 to 11.2 meters` with `bound.relation: 'between'`,
 * whereas unit-repeated ranges (`8 hours to 33 hours`) scan as ordinary numbers, so this guard strips the leading field unit.
 */
export function matchesRevisionRangeEndpoint(
	field: string,
	clause: string,
	entry: ReadNumber,
	matchedEntry: ReadNumber,
): boolean {
	const earlier =
		entry.end <= matchedEntry.start
			? entry
			: matchedEntry.end <= entry.start
				? matchedEntry
				: undefined
	if (earlier === undefined) return false
	const later = earlier === entry ? matchedEntry : entry
	const trimmed = clause.slice(earlier.end, later.start).trimStart().toLowerCase()
	const fieldUnits = REVISION_FIELD_UNITS[field] ?? []
	const remainder =
		fieldUnits.length === 0
			? trimmed
			: trimmed.replace(new RegExp(`^(?:${fieldUnits.join('|')})(?=[\\s\\-–—]|$)`, 'iu'), '')
	return (
		REVISION_RANGE_CONNECTOR_PATTERN.test(remainder) ||
		(REVISION_BETWEEN_OPENER_PATTERN.test(clause.slice(0, earlier.start)) &&
			REVISION_BETWEEN_CONNECTOR_PATTERN.test(remainder))
	)
}

/** Checks whether an unclaimed clause number reads as a plausible alternative slot value rather than incidental noise. */
export function matchesRevisionClauseConflictCandidate(
	field: string,
	clause: string,
	entry: ReadNumber,
	matchedEntry?: ReadNumber,
): boolean {
	if (
		matchedEntry !== undefined &&
		matchesRevisionRangeEndpoint(field, clause, entry, matchedEntry)
	) {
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
		new RegExp(`\\b${tok}\\s*(?:${REVISION_CLAUSE_VERB_SOURCE}|:)?\\s*$`, 'iu').test(prefix),
	)
	if (hasFieldPrefix) return true
	return REVISION_CONFLICT_CUE_PATTERN.test(prefix)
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
		const rawNumbers = scanNumbers(clause, { units, signed: true })
		const numbers = rawNumbers.filter((entry) => !matchesIgnoredClauseNumber(clause, entry, units))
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
		if (unclaimed.length > 0) {
			for (const entry of rawNumbers) {
				if (entry.bound?.relation !== 'between') continue
				for (const endpoint of [entry.bound.minimum, entry.bound.maximum]) {
					if (!isFiniteNumber(endpoint)) continue
					const slotHit = extracted.find(
						(slot) => Math.abs(slot.value - endpoint) <= GROUNDED_TOLERANCE,
					)
					if (
						slotHit === undefined ||
						matchedSlots.some(
							(existing) =>
								existing.field === slotHit.field &&
								Math.abs(existing.value - slotHit.value) <= GROUNDED_TOLERANCE,
						)
					) {
						continue
					}
					const endpointEntry =
						rawNumbers.find((item) => {
							const parsed = Number(item.raw.replace(/,/gu, ''))
							return Number.isFinite(parsed) && Math.abs(parsed - endpoint) <= GROUNDED_TOLERANCE
						}) ?? entry
					matchedSlots.push({ ...slotHit, entry: endpointEntry })
				}
			}
		}
		if (matchedSlots.length > 0 && unclaimed.length > 0) {
			const hit = matchedSlots
				.map((slot) => ({
					slot,
					extra: unclaimed.find((entry) =>
						matchesRevisionClauseConflictCandidate(slot.field, clause, entry, slot.entry),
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

/** Normalizes a printed label to its Gate 3C key: lowercase, collapsed whitespace, no leading bullet or index marker, no trailing colon, period, or dash. */
export function normalizeRevisionLabel(label: string): string {
	return label
		.toLowerCase()
		.replace(/\s+/gu, ' ')
		.trim()
		.replace(/^(?:[-*•]\s+|\(?[a-z0-9]{1,2}[).]\s+|\[[a-z0-9]{1,2}\]\s*)/u, '')
		.replace(/[\s:.–—-]+$/u, '')
		.trim()
}

/** Checks whether a normalized label is a header, identifier, or date label that Gate 3C never groups. */
export function matchesRevisionHeaderLabel(key: string): boolean {
	return (
		key.length === 0 ||
		key.split(' ').length > 8 ||
		REVISION_HEADER_LABEL_EXCLUSIONS.includes(key) ||
		REVISION_HEADER_LABEL_PREFIXES.some((prefix) => key === prefix || key.startsWith(`${prefix} `))
	)
}

/** Infers the domain numeric field of a declaration from its label keywords, then from the unit text trailing its number. */
export function inferRevisionDeclarationField(
	domain: ExtractionDomain,
	label: string,
	trailing: string,
): string | undefined {
	const fields = EXTRACTION_DOMAIN_SPECS[domain].numericFields
	const byToken = fields.find((field) =>
		(REVISION_FIELD_TOKENS[field] ?? []).some((token) =>
			new RegExp(`\\b${token}\\b`, 'iu').test(label),
		),
	)
	if (byToken !== undefined) return byToken
	return fields.find((field) =>
		matchesRevisionUnitPrefix(REVISION_FIELD_UNITS[field] ?? [], trailing),
	)
}

/** Matches a stacked value line that opens with one plain number optionally followed by unit words, capturing the number and the unit text. */
export function matchRevisionNumberLine(line: string): RegExpExecArray | undefined {
	return /^([+-]?\d[\d,]*(?:\.\d+)?)(?:\s+([A-Za-z%$][A-Za-z%.\s/-]*))?$/u.exec(line) ?? undefined
}

/** Checks whether a stacked line reads as a short field label rather than a number, sentence, or value. */
export function matchesRevisionLabelLine(line: string): boolean {
	const trimmed = line.trim()
	const normalized = normalizeRevisionLabel(trimmed)
	return (
		matchRevisionNumberLine(trimmed) === undefined &&
		!trimmed.endsWith('.') &&
		/^[a-z][a-z '/&()-]{0,60}$/u.test(normalized) &&
		normalized.split(' ').length <= 6
	)
}

/** Returns the longest contiguous label run inside a stacked header segment, skipping surrounding prose notes. */
export function selectRevisionStackedLabels<
	T extends { readonly line: string; readonly index: number },
>(entries: readonly T[]): readonly T[] {
	const state: { best: readonly T[]; current: T[] } = { best: [], current: [] }
	for (const entry of entries) {
		if (matchesRevisionLabelLine(entry.line) && entry.index !== 0) {
			state.current.push(entry)
			if (state.current.length > state.best.length) state.best = state.current
		} else {
			state.current = []
		}
	}
	return state.best.length >= 2 ? state.best : []
}

/** Scans the stacked table or form shape (a run of label lines followed by an equal run of value lines) for label-bound numeric declarations. */
export function scanRevisionStackedDeclarations(
	domain: ExtractionDomain,
	documentText: string,
): ReadonlyArray<Omit<RevisionDeclaration, 'index'>> {
	const lines = documentText
		.split(/\r?\n/u)
		.map((line) => line.trim())
		.filter((line) => line.length > 0)
	const entries = lines.map((line, index) => ({
		line,
		index,
		header:
			REVISION_STACKED_COLUMN_HEADERS.includes(line.toLowerCase()) ||
			/^RF-[A-Z0-9]+$/iu.test(line) ||
			REVISION_HEADER_NUMBER_PATTERN.test(line) ||
			Object.values(REVISION_LAYOUT_TITLES).some((title) => line.endsWith(` - ${title}`)) ||
			(line.toLowerCase() === 'reference' && /^RF-/iu.test(lines[index + 1] ?? '')),
	}))
	const grouped = entries.map((entry, position) => ({
		...entry,
		group: entries.slice(0, position).filter((prior) => prior.header).length,
	}))
	const segments = [...new Set(grouped.map((entry) => entry.group))]
		.map((group) => grouped.filter((entry) => entry.group === group && !entry.header))
		.filter((segment) => segment.length > 0)
	return segments.flatMap((segment, position) => {
		const firstNumeric = segment.findIndex(
			(entry) => matchRevisionNumberLine(entry.line) !== undefined,
		)
		if (firstNumeric < 0) return []
		const before = segment.slice(0, firstNumeric)
		const inSegment = selectRevisionStackedLabels(before)
		const allLabels = before.filter(
			(entry) => matchesRevisionLabelLine(entry.line) && entry.index !== 0,
		)
		const previous = segments[position - 1]
		const values = segment.slice(firstNumeric)
		const labels =
			inSegment.length < values.length && allLabels.length === values.length
				? allLabels
				: inSegment.length >= 2
					? inSegment
					: firstNumeric === 0 && previous !== undefined
						? selectRevisionStackedLabels(previous)
						: []
		const count = Math.min(labels.length, values.length)
		return labels.slice(labels.length - count).flatMap((labelEntry, offset) => {
			const valueEntry = values[offset]
			const match = valueEntry === undefined ? undefined : matchRevisionNumberLine(valueEntry.line)
			const key = normalizeRevisionLabel(labelEntry.line)
			const value = Number((match?.[1] ?? '').replace(/,/gu, ''))
			if (valueEntry === undefined || match === undefined || !Number.isFinite(value)) return []
			if (matchesRevisionHeaderLabel(key)) return []
			const field = inferRevisionDeclarationField(domain, key, match[2] ?? '')
			return [
				Object.freeze({
					...(field === undefined ? {} : { field }),
					label: key,
					value,
				}),
			]
		})
	})
}

/** Scans inline `label: number`, `label is number`, and rotated `number unit -- label` shapes for label-bound numeric declarations. */
export function scanRevisionInlineDeclarations(
	domain: ExtractionDomain,
	documentText: string,
): ReadonlyArray<Omit<RevisionDeclaration, 'index'>> {
	const units = REVISION_DOMAIN_UNITS[domain]
	const fields = EXTRACTION_DOMAIN_SPECS[domain].numericFields
	const lines = maskRevisionSpans(documentText).split(/\r?\n/u)
	const rotatedMatches = lines.map((line) =>
		/^\s*([+-]?\d[\d,]*(?:\.\d+)?)((?:\s+[A-Za-z%]+){0,2})\s+--\s+([A-Za-z][A-Za-z0-9' ]*?)\s*[.;]?\s*$/u.exec(
			line,
		),
	)
	const rotated = rotatedMatches.flatMap((match) => {
		const value = Number((match?.[1] ?? '').replace(/,/gu, ''))
		const key = normalizeRevisionLabel(match?.[3] ?? '')
		if (match === null || !Number.isFinite(value) || matchesRevisionHeaderLabel(key)) return []
		const field = inferRevisionDeclarationField(domain, key, match[2] ?? '')
		return [
			Object.freeze({
				...(field === undefined ? {} : { field }),
				label: key,
				value,
			}),
		]
	})
	const unwrapped = lines
		.map((line, index) => {
			if (rotatedMatches[index] !== null) return ''
			const previous = lines[index - 1]?.trim() ?? ''
			const next = lines[index + 1]?.trim() ?? ''
			const afterNext = lines[index + 2]?.trim() ?? ''
			const trimmed = line.trimEnd()
			const isCardLabel =
				previous === '' &&
				afterNext === '' &&
				next !== '' &&
				!next.includes('--') &&
				matchRevisionNumberLine(next) !== undefined &&
				!/[:=]$/.test(trimmed) &&
				matchesRevisionLabelLine(trimmed)
			return isCardLabel ? `${trimmed}:` : line
		})
		.join('\n')
		.replace(/([A-Za-z])-\r?\n([a-z])/gu, '$1$2')
		.replace(/([:=])[ \t]*\r?\n[ \t]*([+-]?\d)/gu, '$1 $2')
		.replace(/([^\n.!?:;])\r?\n\s*([a-z0-9+-])/gu, '$1 $2')
		.split(/\r?\n/u)
	const clauses = unwrapped
		.flatMap((line) => line.split(/\s*(?:;|\s\/\s|\|)\s*|\.(?=\s|$)/u))
		.map((clause) => clause.trim())
		.filter((clause) => clause.length > 0)
	const inline = clauses.flatMap((clause) => {
		const entries = scanNumbers(clause, { units, signed: true }).filter(
			(entry) => !matchesIgnoredClauseNumber(clause, entry, units),
		)
		return entries.flatMap((entry) => {
			if (!isFiniteNumber(entry.value)) return []
			const ranged = fields.some((field) =>
				entries.some(
					(other) => other !== entry && matchesRevisionRangeEndpoint(field, clause, entry, other),
				),
			)
			if (ranged) return []
			const prefix = clause.slice(0, entry.start)
			const trailing = clause.slice(entry.end)
			const punctuated =
				/((?:[A-Za-z][A-Za-z0-9']*[ ]){0,5}[A-Za-z][A-Za-z0-9']*)(?:\s*(?::|=|\s[-–—]\s)\s*|[ \t]{2,})$/u.exec(
					prefix,
				)
			const worded =
				/((?:[A-Za-z][A-Za-z0-9']*\s+){0,7}?[A-Za-z][A-Za-z0-9']*)\s+(?:stands at|stand at|registers at|registered at|came to|comes to|(?:(?:is|are|was|were)\s+)?(?:recorded|entered|listed|shown|noted|filed|logged)\s+as|(?:(?:is|are|was|were)\s+)?(?:measured|reported|set)\s+at|is|are|was|were|reads|read|totals|totaled|reached|equals|at|of)\s+$/iu.exec(
					prefix,
				)
			const raw = punctuated?.[1] ?? worded?.[1]
			if (raw === undefined) return []
			const key = normalizeRevisionLabel(raw)
			const field = inferRevisionDeclarationField(domain, key, trailing)
			const keyworded =
				field !== undefined &&
				fields.includes(field) &&
				inferRevisionDeclarationField(domain, key, '') === field
			if (matchesRevisionHeaderLabel(key) || (punctuated === null && !keyworded)) return []
			return [
				Object.freeze({
					...(field === undefined ? {} : { field }),
					label: key,
					value: entry.value,
				}),
			]
		})
	})
	return Object.freeze([...rotated, ...inline])
}

/** Scans a document for every label-bound numeric declaration across stacked and inline shapes, numbered in scan order. */
export function scanRevisionDeclarations(
	domain: ExtractionDomain,
	documentText: string,
): readonly RevisionDeclaration[] {
	const units = REVISION_DOMAIN_UNITS[domain]
	const masked = maskRevisionSpans(documentText)
	const declarations = scanDeclarations(masked, {
		units,
		signed: true,
		interrupted: true,
	})
	return Object.freeze(
		declarations
			.flatMap((entry) => {
				const key = normalizeRevisionLabel(entry.label)
				if (matchesRevisionHeaderLabel(key)) return []
				const field = inferRevisionDeclarationField(domain, key, entry.unit ?? '')
				return [
					Object.freeze({
						...(field === undefined ? {} : { field }),
						label: key,
						value: entry.value,
					}),
				]
			})
			.map((declaration, index) => Object.freeze({ ...declaration, index })),
	)
}

/** Scans a document for Gate 3C same-label conflicts: one identical normalized label declared with distinct numbers. */
export function scanRevisionDuplicateLabels(
	domain: ExtractionDomain,
	documentText: string,
): readonly RevisionDuplicateFault[] {
	const declarations = scanRevisionDeclarations(domain, documentText)
	return Object.freeze(
		[...new Set(declarations.map((declaration) => declaration.label))].flatMap((label) => {
			const group = declarations.filter((declaration) => declaration.label === label)
			const first = group[0]
			if (first === undefined) return []
			const values = group.map((declaration) => declaration.value)
			const distinct = values.some((value) => Math.abs(value - first.value) > GROUNDED_TOLERANCE)
			return distinct
				? [
						Object.freeze({
							...(first.field === undefined ? {} : { field: first.field }),
							label,
							values: Object.freeze(values),
						}),
					]
				: []
		}),
	)
}

/** Checks whether a document witnesses a genuine conflict: a same-label duplicate, or one clause holding two distinct non-range readings for one domain field. */
export function hasRevisionConflictWitness(
	domain: ExtractionDomain,
	documentText: string,
): boolean {
	if (scanRevisionDuplicateLabels(domain, documentText).length > 0) return true
	const units = REVISION_DOMAIN_UNITS[domain]
	const fields = EXTRACTION_DOMAIN_SPECS[domain].numericFields
	return splitRevisionClauses(domain, maskRevisionSpans(documentText)).some((clause) => {
		const clauseLower = clause.toLowerCase()
		const entries = scanNumbers(clause, { units, signed: true }).filter(
			(entry) => !matchesIgnoredClauseNumber(clause, entry, units),
		)
		return fields.some((field) => {
			const values = entries
				.filter(
					(entry) =>
						isFiniteNumber(entry.value) &&
						matchesOmittedFieldClause(domain, field, clauseLower, entry) &&
						hasRevisionFieldUnit(field, clause, entry) &&
						!entries.some(
							(other) =>
								other !== entry && matchesRevisionRangeEndpoint(field, clause, entry, other),
						),
				)
				.map((entry) => entry.value)
				.filter(isFiniteNumber)
			const first = values[0]
			return (
				first !== undefined && values.some((value) => Math.abs(value - first) > GROUNDED_TOLERANCE)
			)
		})
	})
}

/** Evaluates combined Gate 3A (multiset trace/JSON), Gate 3B (clause conflict/silent-drop), and Gate 3C (same-label duplicates). */
export function evaluateRevisionGate(
	domain: ExtractionDomain,
	wire: RevisionWire,
	thoughtSample: string,
	documentText: string,
	scan: ExtractionNumberScanner,
): RevisionGateResult {
	if (wire.abstain) {
		return Object.freeze({
			trace: Object.freeze([]),
			clauses: Object.freeze([]),
			duplicates: Object.freeze([]),
		})
	}
	const grounded = extractRevisionGroundedNumbers(documentText, scan)
	const trace = scanRevisionTraceGrounding(domain, wire, thoughtSample, grounded)
	const clauses = scanRevisionClauseGrounding(domain, wire, documentText)
	const duplicates = scanRevisionDuplicateLabels(domain, documentText)
	return Object.freeze({ trace, clauses, duplicates })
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
		draws: Object.freeze(answerDraws),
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

/** Splits a completion into its optional `<think>` body and trimmed answer suffix using the last closing tag. */
export function splitRevisionThinkCompletion(raw: string): RevisionThinkSplit {
	const closeIdx = raw.lastIndexOf(THINK_CLOSE)
	if (closeIdx < 0) return Object.freeze({ answer: raw.trim() })
	return Object.freeze({
		think: raw.slice(0, closeIdx).trim(),
		answer: raw.slice(closeIdx + THINK_CLOSE.length).trim(),
	})
}

/**
 * Validates one parsed JSON value against `REVISION_WIRE_CONTRACTS[domain]` and source grounding,
 * returning the schema-valid wire (even when abstained or ungrounded) beside its `RevisionParseResult`.
 */
export function evaluateRevisionWire(
	domain: ExtractionDomain,
	parsed: unknown,
	documentText: string,
	scan: ExtractionNumberScanner,
): { readonly wire?: RevisionWire; readonly result: RevisionParseResult } {
	if (!REVISION_WIRE_CONTRACTS[domain].is(parsed)) {
		return Object.freeze({
			result: Object.freeze({
				grounding: Object.freeze({ valid: false, abstained: false, faults: Object.freeze([]) }),
				abstained: false,
				valid: false,
			}),
		})
	}
	const checked = checkRevisionWireGrounding(domain, parsed, documentText, scan)
	if (!checked.valid || parsed.abstain) {
		return Object.freeze({
			wire: parsed,
			result: Object.freeze({
				grounding: checked.grounding,
				abstained: parsed.abstain,
				valid: checked.valid,
			}),
		})
	}
	const record = buildRevisionRecordFromWire(domain, parsed)
	if (record === undefined) {
		return Object.freeze({
			wire: parsed,
			result: Object.freeze({
				grounding: Object.freeze({
					valid: false,
					abstained: false,
					faults: checked.grounding.faults,
				}),
				abstained: false,
				valid: false,
			}),
		})
	}
	return Object.freeze({
		wire: parsed,
		result: Object.freeze({
			record,
			grounding: checked.grounding,
			abstained: false,
			valid: true,
		}),
	})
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
		const parsed = evaluateRevisionWire(
			pair.domain,
			parseJSON(splitRevisionThinkCompletion(jointResult.raw).answer),
			joinedText,
			scan,
		).result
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
		const { wire, result: parsed } = evaluateRevisionWire(
			pair.domain,
			parseJSON(splitRevisionThinkCompletion(output.raw).answer),
			doc.text,
			scan,
		)
		const gate =
			parsed.valid && !parsed.abstained && wire !== undefined
				? evaluateRevisionGate(pair.domain, wire, thought.sample, doc.text, scan)
				: undefined
		const gateFailed =
			gate !== undefined &&
			(gate.trace.length > 0 || gate.clauses.length > 0 || (gate.duplicates?.length ?? 0) > 0)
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
				...(output.draws === undefined ? {} : { draws: output.draws }),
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

/** Formats ignored distractor observations grouped by category for the bounded Template v4 trace line. */
export function formatRevisionIgnoredLine(items: readonly RevisionDistractor[]): string {
	if (items.length === 0) return 'Ignored: none.'
	const categories = [...new Set(items.map((item) => item.category))]
	const grouped = categories.map((category) => {
		const values = items
			.filter((item) => item.category === category)
			.map((item) => String(item.value))
			.join(', ')
		return `${values} (${category})`
	})
	return `Ignored: ${grouped.join('; ')}.`
}

/** Formats deterministic grounded `<think>...</think>` completion strings (Template v4 using exact observations). */
export function buildRevisionThinkCompletion(
	domain: ExtractionDomain,
	record: RevisionRecord | undefined,
	open = false,
	observation?: RevisionDocumentObservation,
): string {
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const schemaKeys = [
		...meta.numericFields,
		...(meta.enumField === undefined ? [] : [meta.enumField.field]),
		meta.booleanField.field,
	]
	const serialText = observation?.serial ?? record?.serial ?? 'null'
	const referenceText =
		observation !== undefined
			? (observation.reference ?? 'null')
			: record !== undefined
				? (record.reference ?? 'null')
				: 'null'
	const ignoredLine = formatRevisionIgnoredLine(observation?.ignored ?? [])
	const lines: string[] = [
		`Serial=${String(serialText)}, reference=${String(referenceText)}.`,
		ignoredLine,
	]
	if (record === undefined) {
		const check = observation?.check
		if (observation === undefined || check === undefined) {
			throw new InferError('Abstain Template v4 completion requires explicit observation check.', {
				code: 'ARGUMENT',
			})
		}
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
		verified: counts.verifiedSlots,
		mismatched: counts.mismatchedSlots,
		rate:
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
			(step.gate !== undefined &&
				(step.gate.trace.length > 0 ||
					step.gate.clauses.length > 0 ||
					(step.gate.duplicates?.length ?? 0) > 0)) ||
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

/**
 * Classifies whether one direct-mode step escalates to bounded `<think>`. A commit with a Gate 3C
 * same-label duplicate is a terminal abstain and never escalates. The `abstention` trigger fails
 * closed when `domain` or `documentText` is absent, and honors the selected `abstention` route
 * (`always` or secondary `margin`). Default triggers: `grounding`, `clause`, `margin`.
 */
export function shouldEscalateRevisionStep(
	step: RevisionStep,
	threshold: number,
	options: RevisionStepEscalationOptions = {},
): RevisionEscalationTrigger | undefined {
	if ((step.gate?.duplicates?.length ?? 0) > 0) return undefined
	const semantic = options.semantic ?? false
	const abstention: RevisionAbstentionRoute = options.abstention ?? 'always'
	const enabled: readonly RevisionEscalationTrigger[] =
		options.triggers ?? REVISION_DEFAULT_ESCALATION_TRIGGERS
	if (
		enabled.includes('grounding') &&
		(!step.grounding.valid ||
			step.thought.truncated ||
			(!step.grounding.abstained && step.record === undefined) ||
			(step.gate !== undefined && step.gate.trace.length > 0))
	) {
		return 'grounding'
	}
	if (
		enabled.includes('clause') &&
		!step.grounding.abstained &&
		step.gate !== undefined &&
		step.gate.clauses.length > 0
	) {
		return 'clause'
	}
	if (enabled.includes('abstention') && step.grounding.abstained) {
		if (options.domain === undefined || options.documentText === undefined) {
			throw new InferError('Abstention escalation routing requires both domain and documentText.', {
				code: 'ARGUMENT',
			})
		}
		if (abstention === 'margin') {
			return shouldEscalateRevisionAbstentionByMargin(step, threshold, {
				semantic,
				domain: options.domain,
				documentText: options.documentText,
			})
		}
		return hasRevisionConflictWitness(options.domain, options.documentText)
			? undefined
			: 'abstention'
	}
	const floor = readRevisionMarginFloor(step.margin, semantic)
	if (
		enabled.includes('margin') &&
		!step.grounding.abstained &&
		step.margin.lead !== undefined &&
		floor !== undefined &&
		floor < threshold
	) {
		return 'margin'
	}
	return undefined
}

/** Classifies the registered secondary abstention route: an abstained step with no conflict witness whose margin floor sits below `threshold`; fails closed without `domain` or `documentText`. */
export function shouldEscalateRevisionAbstentionByMargin(
	step: RevisionStep,
	threshold: number,
	options: RevisionStepEscalationOptions = {},
): RevisionEscalationTrigger | undefined {
	if ((step.gate?.duplicates?.length ?? 0) > 0 || !step.grounding.abstained) return undefined
	if (options.domain === undefined || options.documentText === undefined) {
		throw new InferError('Abstention escalation routing requires both domain and documentText.', {
			code: 'ARGUMENT',
		})
	}
	if (hasRevisionConflictWitness(options.domain, options.documentText)) {
		return undefined
	}
	const floor = readRevisionMarginFloor(step.margin, options.semantic ?? false)
	return step.margin.lead !== undefined && floor !== undefined && floor < threshold
		? 'abstention'
		: undefined
}

/** Evaluates per-document selective escalation live through `@orkestrel/memory` and `@orkestrel/reason`. */
export async function executeRevisionEscalation(
	options: RevisionEscalationOptions,
): Promise<RevisionReplayResult> {
	const arm = options.arm ?? 'dualEscalation'
	const semantic = options.semantic ?? false
	const directByPair = new Map<string, RevisionTrace>(
		options.traces.direct.map((trace) => [trace.pair, trace]),
	)
	const thinkByPair = new Map<string, RevisionTrace>(
		options.traces.think.map((trace) => [trace.pair, trace]),
	)
	const escalated: string[] = []
	const documents: string[] = []
	const traces: RevisionTrace[] = []
	for (const pair of options.pairs) {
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
		const memory = options.create()
		try {
			const trace = await executeRevisionPair({
				pair,
				memory,
				reason: options.reason,
				definitions: options.definitions,
				scan: options.scan,
				arm,
				adaptation: direct.wall.adaptation,
				extract: async (document, role) => {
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
					const trigger = shouldEscalateRevisionStep(directStep, options.threshold, {
						semantic,
						...(options.triggers === undefined ? {} : { triggers: options.triggers }),
						...(options.abstention === undefined ? {} : { abstention: options.abstention }),
						documentText: document.text,
						domain: pair.domain,
					})
					if (trigger !== undefined) {
						documents.push(`${pair.id}::${role}`)
						chosenMeta[stepIdx] = [thinkStep, trigger]
						return {
							raw: thinkStep.raw,
							margin: thinkStep.margin,
							entropy: thinkStep.entropy,
							thought: thinkStep.thought,
							wall: directDur + thinkDur,
							...(thinkStep.draws === undefined ? {} : { draws: thinkStep.draws }),
						}
					}
					chosenMeta[stepIdx] = [directStep, undefined]
					return {
						raw: directStep.raw,
						margin: directStep.margin,
						entropy: directStep.entropy,
						thought: directStep.thought,
						wall: directDur,
						...(directStep.draws === undefined ? {} : { draws: directStep.draws }),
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

/**
 * Replays per-pair escalation deterministically offline (`directThenThink` / `dualEscalation`),
 * forwarding `semantic`, `triggers`, and `abstention`. Fails closed when `'abstention'` is enabled
 * without matching evaluation pairs.
 */
export function replayRevisionEscalation(options: RevisionReplayOptions): RevisionReplayResult {
	const arm = options.arm ?? 'directThenThink'
	const semantic = options.semantic ?? false
	const needsPairs = options.triggers?.includes('abstention') === true
	if (needsPairs && options.pairs === undefined) {
		throw new InferError('Abstention escalation replay requires evaluation pairs.', {
			code: 'ARGUMENT',
		})
	}
	const pairById = new Map<string, RevisionPair>(
		(options.pairs ?? []).map((pair) => [pair.id, pair]),
	)
	const thinkByPair = new Map<string, RevisionTrace>(
		options.traces.think.map((trace) => [trace.pair, trace]),
	)
	const escalated: string[] = []
	const documents: string[] = []
	const traces = options.traces.direct.map((direct) => {
		const pair = pairById.get(direct.pair)
		const fired = direct.steps.map((step, index) =>
			shouldEscalateRevisionStep(step, options.threshold, {
				semantic,
				...(options.triggers === undefined ? {} : { triggers: options.triggers }),
				...(options.abstention === undefined ? {} : { abstention: options.abstention }),
				...(pair === undefined
					? {}
					: {
							documentText: index === 0 ? pair.first.text : pair.second.text,
							domain: pair.domain,
						}),
			}),
		)
		if (!fired.some((trigger) => trigger !== undefined)) {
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
		for (let i = 0; i < fired.length; i += 1) {
			if (fired[i] !== undefined) {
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
export async function selectRevisionMarginThreshold(
	options: RevisionThresholdOptions,
): Promise<number> {
	const semantic = options.semantic ?? false
	const abstention: RevisionAbstentionRoute = options.abstention ?? 'always'
	const pairById = new Map<string, RevisionPair>(options.pairs.map((pair) => [pair.id, pair]))
	const goldByPair = new Map<string, RevisionGold>(options.gold.map((entry) => [entry.pair, entry]))
	const rawFloors = options.traces.direct.flatMap((trace) => {
		const pair = pairById.get(trace.pair)
		return trace.steps.flatMap((step, index) => {
			const floor = readRevisionMarginFloor(step.margin, semantic)
			if (step.margin.lead === undefined || floor === undefined) return []
			if (!step.grounding.abstained) return [floor]
			if (abstention !== 'margin' || pair === undefined) return []
			const documentText = index === 0 ? pair.first.text : pair.second.text
			return hasRevisionConflictWitness(pair.domain, documentText) ? [] : [floor]
		})
	})
	const candidates = [
		...new Set([0, ...rawFloors.map((value) => Number((value + 1e-6).toFixed(6)))]),
	].sort((left, right) => left - right)
	const thinkTotalWall = options.traces.think.reduce((sum, trace) => sum + trace.wall.extraction, 0)
	const thinkMeanWall =
		options.traces.think.length > 0 ? thinkTotalWall / options.traces.think.length : 0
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
			pairs: options.pairs,
			traces: options.traces,
			threshold: candidate,
			create: options.create,
			reason: options.reason,
			definitions: options.definitions,
			scan: options.scan,
			arm: 'dualEscalation',
			semantic,
			...(options.triggers === undefined ? {} : { triggers: options.triggers }),
			...(options.abstention === undefined ? {} : { abstention: options.abstention }),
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
	candidate: RevisionArm,
	baseline: RevisionArm,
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
		return Object.freeze({ candidate, baseline, metric, clusters, observed, probability: 1, draws })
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
	return Object.freeze({ candidate, baseline, metric, clusters, observed, probability, draws })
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

/** Computes the exact binomial cumulative probability `P(X <= successes)` for `trials` draws at `probability`. */
export function computeRevisionBinomialCumulative(
	successes: number,
	trials: number,
	probability: number,
	logFactorials: readonly number[],
): number {
	if (probability <= 0) return 1
	if (probability >= 1) return successes >= trials ? 1 : 0
	return Array.from({ length: successes + 1 }, (_, count) =>
		Math.exp(
			(logFactorials[trials] ?? 0) -
				(logFactorials[count] ?? 0) -
				(logFactorials[trials - count] ?? 0) +
				count * Math.log(probability) +
				(trials - count) * Math.log(1 - probability),
		),
	).reduce((sum, term) => sum + term, 0)
}

/** Bisects `[low, high]` for the probability whose binomial cumulative equals `target`, halving `depth` times. */
export function bisectRevisionUpperBound(
	successes: number,
	trials: number,
	target: number,
	logFactorials: readonly number[],
	low: number,
	high: number,
	depth: number,
): number {
	const middle = (low + high) / 2
	if (depth <= 0) return middle
	return computeRevisionBinomialCumulative(successes, trials, middle, logFactorials) > target
		? bisectRevisionUpperBound(successes, trials, target, logFactorials, middle, high, depth - 1)
		: bisectRevisionUpperBound(successes, trials, target, logFactorials, low, middle, depth - 1)
}

/**
 * Computes the exact Clopper-Pearson upper confidence bound on a binomial rate at coverage
 * `1 - alpha` (two-sided, `alpha / 2` per tail) by monotonic bisection; returns `1` when
 * `trials` is `0` or `successes >= trials`.
 */
export function computeClopperPearsonUpper(
	successes: number,
	trials: number,
	alpha = REVISION_SIGNIFICANCE_ALPHA,
): number {
	if (trials <= 0 || successes >= trials) return 1
	return bisectRevisionUpperBound(
		successes,
		trials,
		alpha / 2,
		buildLogFactorialTable(trials),
		0,
		1,
		60,
	)
}

/** Finds the permutation probability recorded for `metric` between two arms in either orientation. */
export function findRevisionPermutationProbability(
	permutations: readonly RevisionPermutationResult[],
	metric: RevisionPermutationMetric,
	left: RevisionArm,
	right: RevisionArm,
): number | undefined {
	return permutations.find(
		(entry) =>
			entry.metric === metric &&
			((entry.candidate === left && entry.baseline === right) ||
				(entry.candidate === right && entry.baseline === left)),
	)?.probability
}

/** Builds one paired metric comparison, attaching `ratio` when requested and the baseline is positive. */
export function buildRevisionMetricDelta(
	candidate: number,
	baseline: number,
	probability?: number,
	ratio = false,
): RevisionMetricDelta {
	return Object.freeze({
		candidate,
		baseline,
		delta: candidate - baseline,
		...(ratio && baseline > 0 ? { ratio: candidate / baseline } : {}),
		...(probability === undefined ? {} : { probability }),
	})
}

/**
 * Applies the pre-registered three-way default-mode rule: filter arms on the unsafe rate and its
 * Clopper-Pearson upper bound, rank by `6 x unsafe + missed`, and let a statistical tie between
 * the top two fall to the faster arm.
 */
export function decideRevisionDefaultArm(
	options: RevisionDecisionOptions,
): RevisionDefaultDecision {
	const ranked = Object.values(options.arms).flatMap((summary) => {
		if (summary === undefined) return []
		const upper = computeClopperPearsonUpper(
			summary.unsafe,
			options.abstentions,
			REVISION_SIGNIFICANCE_ALPHA,
		)
		const unsafeRate = options.abstentions > 0 ? summary.unsafe / options.abstentions : 0
		const missed = Math.max(0, summary.total - summary.correct - summary.unsafe)
		return [
			{
				summary,
				unsafeRate,
				safe:
					unsafeRate < REVISION_DEFAULT_UNSAFE_RATE_CEILING &&
					upper <= REVISION_DEFAULT_SAFETY_UPPER_CEILING,
				cost: REVISION_UNSAFE_COST_WEIGHT * summary.unsafe + missed,
			},
		]
	})
	const safe = ranked
		.filter((entry) => entry.safe)
		.sort(
			(left, right) =>
				left.cost - right.cost ||
				left.summary.unsafe - right.summary.unsafe ||
				right.summary.correct - left.summary.correct ||
				left.summary.extraction - right.summary.extraction,
		)
	const fallback = [...ranked].sort(
		(left, right) =>
			left.cost - right.cost ||
			left.summary.unsafe - right.summary.unsafe ||
			left.summary.extraction - right.summary.extraction,
	)
	const pool = safe.length > 0 ? safe : fallback
	const first = pool[0]
	if (first === undefined) {
		throw new InferError('Default decision requires at least one arm summary.', {
			code: 'ARGUMENT',
		})
	}
	const second = pool[1]
	const separated =
		second !== undefined &&
		options.permutations.some(
			(entry) =>
				(entry.metric === 'accuracy' || entry.metric === 'unsafe') &&
				entry.probability < REVISION_SIGNIFICANCE_ALPHA &&
				((entry.candidate === first.summary.arm && entry.baseline === second.summary.arm) ||
					(entry.candidate === second.summary.arm && entry.baseline === first.summary.arm)),
		)
	const chosen =
		safe.length > 0 &&
		second !== undefined &&
		!separated &&
		second.summary.extraction < first.summary.extraction
			? second
			: first
	const chosenAccuracy =
		chosen.summary.total > 0 ? chosen.summary.correct / chosen.summary.total : 0
	const matchups: Partial<Record<RevisionArm, RevisionDefaultMatchup>> = Object.fromEntries(
		ranked
			.filter((entry) => entry.summary.arm !== chosen.summary.arm)
			.map((other) => {
				const arm = other.summary.arm
				const otherAccuracy =
					other.summary.total > 0 ? other.summary.correct / other.summary.total : 0
				const matchup: RevisionDefaultMatchup = Object.freeze({
					accuracy: buildRevisionMetricDelta(
						chosenAccuracy,
						otherAccuracy,
						findRevisionPermutationProbability(
							options.permutations,
							'accuracy',
							chosen.summary.arm,
							arm,
						),
					),
					unsafe: buildRevisionMetricDelta(
						chosen.unsafeRate,
						other.unsafeRate,
						findRevisionPermutationProbability(
							options.permutations,
							'unsafe',
							chosen.summary.arm,
							arm,
						),
					),
					latency: buildRevisionMetricDelta(
						chosen.summary.extraction,
						other.summary.extraction,
						findRevisionPermutationProbability(
							options.permutations,
							'latency',
							chosen.summary.arm,
							arm,
						),
						true,
					),
					cost: buildRevisionMetricDelta(chosen.cost, other.cost, undefined, true),
				})
				return [arm, matchup] as const
			}),
	)
	return Object.freeze({
		passed: safe.length > 0,
		selected: chosen.summary.arm,
		matchups: Object.freeze(matchups),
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

/** Maps typographic dashes, quotes, ellipses, and no-break spaces to ASCII and refuses any character outside codes 32 to 126. */
export function normalizeRevisionPDFText(text: string): string {
	const mapped = text
		.replace(/[‐-―−]/gu, '-')
		.replace(/[‘’‚‛]/gu, "'")
		.replace(/[“”„‟]/gu, '"')
		.replace(/…/gu, '...')
		.replace(/[   ]/gu, ' ')
	const bad = [...mapped].find((char) => char.charCodeAt(0) < 32 || char.charCodeAt(0) > 126)
	if (bad !== undefined) {
		throw new InferError(
			`PDF text holds an unmapped character (code ${bad.charCodeAt(0)}) in "${mapped}".`,
			{ code: 'ARGUMENT' },
		)
	}
	return mapped
}

/** Escapes backslashes and parentheses so text can sit inside a PDF literal string. */
export function escapeRevisionPDFText(text: string): string {
	return text.replace(/\\/gu, '\\\\').replace(/\(/gu, '\\(').replace(/\)/gu, '\\)')
}

/** Measures Helvetica text width in points at `size` using `PDF_HELVETICA_WIDTHS`. */
export function measureRevisionPDFText(text: string, size: number): number {
	const total = [...text].reduce(
		(sum, char) => sum + (PDF_HELVETICA_WIDTHS[char.charCodeAt(0)] ?? REVISION_PDF_PAGE.font.glyph),
		0,
	)
	return (total * size) / 1000
}

/** Turns each non-breaking spacer marker back into a space. */
export function unbindRevisionPDFText(text: string): string {
	return text.replaceAll(REVISION_PDF_PAGE.spacer, ' ')
}

/** Finds the longest hyphen cut of `word` (at least three letters either side) whose line still fits `width`, or `-1`. */
export function findRevisionPDFHyphen(
	prefix: string,
	word: string,
	size: number,
	width: number,
): number {
	return (
		Array.from(
			{ length: Math.max(0, word.length - 5) },
			(_, offset) => word.length - 3 - offset,
		).find((cut) => measureRevisionPDFText(`${prefix}${word.slice(0, cut)}-`, size) <= width) ?? -1
	)
}

/** Folds one space-separated token into the running wrapped lines, hyphenating long words when allowed. */
export function foldRevisionPDFToken(
	state: { readonly lines: readonly string[]; readonly line: string },
	token: string,
	size: number,
	width: number,
	hyphenate: boolean,
): { readonly lines: readonly string[]; readonly line: string } {
	if (token === '') return state
	const word = unbindRevisionPDFText(token)
	const candidate = state.line === '' ? word : `${state.line} ${word}`
	if (measureRevisionPDFText(candidate, size) <= width) {
		return { lines: state.lines, line: candidate }
	}
	if (hyphenate && state.line !== '' && /^[A-Za-z]{8,}$/u.test(word)) {
		const prefix = `${state.line} `
		const cut = findRevisionPDFHyphen(prefix, word, size, width)
		if (cut > 0) {
			return { lines: [...state.lines, `${prefix}${word.slice(0, cut)}-`], line: word.slice(cut) }
		}
	}
	return { lines: state.line === '' ? state.lines : [...state.lines, state.line], line: word }
}

/** Wraps text into lines no wider than `width` points; `hyphenate` allows breaking long words. */
export function wrapRevisionPDFText(
	text: string,
	size: number,
	width: number,
	hyphenate: boolean,
): readonly string[] {
	const folded = text
		.split(' ')
		.reduce<{ readonly lines: readonly string[]; readonly line: string }>(
			(state, token) => foldRevisionPDFToken(state, token, size, width, hyphenate),
			{ lines: [], line: '' },
		)
	return folded.line === '' ? folded.lines : [...folded.lines, folded.line]
}

/** Formats a PDF coordinate to at most two decimals. */
export function formatRevisionPDFNumber(value: number): string {
	return String(Number(value.toFixed(2)))
}

/** Renders one text block as PDF content-stream operators. */
export function renderRevisionPDFBlock(block: RevisionPDFBlock): string {
	if (block.lines.length === 0) return ''
	const ops = [
		'BT',
		`/${block.font} ${formatRevisionPDFNumber(block.size)} Tf`,
		`${formatRevisionPDFNumber(block.x)} ${formatRevisionPDFNumber(block.y)} Td`,
		...block.lines.flatMap((line, index) => [
			...(index > 0 ? [`0 ${formatRevisionPDFNumber(-block.leading)} Td`] : []),
			`(${escapeRevisionPDFText(normalizeRevisionPDFText(unbindRevisionPDFText(line)))}) Tj`,
		]),
		'ET',
	]
	return `${ops.join('\n')}\n`
}

/** Builds a PDF 1.4 byte stream with Helvetica `F1` and Helvetica-Bold `F2` over the given pages. */
export function buildRevisionPDF(pages: readonly RevisionPDFPage[]): Uint8Array {
	if (pages.length === 0) {
		throw new InferError('A PDF needs at least one page.', { code: 'ARGUMENT' })
	}
	const { width, height } = REVISION_PDF_PAGE.page
	const objects = [
		'<< /Type /Catalog /Pages 2 0 R >>',
		`<< /Type /Pages /Kids [${pages.map((_, index) => `${5 + index * 2} 0 R`).join(' ')}] /Count ${pages.length} >>`,
		'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>',
		'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>',
		...pages.flatMap((page, index) => {
			const content = page.blocks.map(renderRevisionPDFBlock).join('')
			return [
				`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${width} ${height}] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents ${6 + index * 2} 0 R >>`,
				`<< /Length ${content.length} >>\nstream\n${content}endstream`,
			]
		}),
	]
	const header = '%PDF-1.4\n'
	const bodies = objects.map((object, index) => `${index + 1} 0 obj\n${object}\nendobj\n`)
	const offsets = bodies.map(
		(_, index) =>
			header.length + bodies.slice(0, index).reduce((sum, body) => sum + body.length, 0),
	)
	const prefix = `${header}${bodies.join('')}`
	const table = offsets.map((offset) => `${String(offset).padStart(10, '0')} 00000 n \n`).join('')
	const output = `${prefix}xref\n0 ${objects.length + 1}\n0000000000 65535 f \n${table}trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${prefix.length}\n%%EOF\n`
	return new TextEncoder().encode(output)
}

/** Builds one wrapped body-text row `[font, size, lines, gap]` for `stackRevisionPDFRows`. */
export function buildRevisionPDFRow(
	size: number,
	text: string,
	width: number,
	gap: number,
	hyphenate = false,
): RevisionPDFRow {
	return ['F1', size, wrapRevisionPDFText(text, size, width, hyphenate), gap]
}

/** Builds one unwrapped row `[font, size, lines, gap]` from lines supplied as they print. */
export function buildRevisionPDFLines(
	size: number,
	lines: readonly string[],
	gap: number,
	font: RevisionPDFFont = 'F1',
): RevisionPDFRow {
	return [font, size, lines, gap]
}

/** Builds one bold title row `[font, size, lines, gap]`. */
export function buildRevisionPDFHeading(
	text: string,
	gap: number,
	size: number = REVISION_PDF_PAGE.font.title,
): RevisionPDFRow {
	return ['F2', size, [text], gap]
}

/** Computes the cursor height left after stacking `rows` downward from `top` at standard leading. */
export function computeRevisionPDFBottom(top: number, rows: readonly RevisionPDFRow[]): number {
	return rows.reduce(
		(y, [, size, lines, gap]) => y - (size * REVISION_PDF_LEADING_FACTOR * lines.length + gap),
		top,
	)
}

/** Stacks rows downward from `top` into positioned blocks at column `x`. */
export function stackRevisionPDFRows(
	x: number,
	top: number,
	rows: readonly RevisionPDFRow[],
): readonly RevisionPDFBlock[] {
	return rows.map(([font, size, lines], index) => ({
		x,
		y: computeRevisionPDFBottom(top, rows.slice(0, index)),
		size,
		font,
		leading: size * REVISION_PDF_LEADING_FACTOR,
		lines,
	}))
}

/** Renders one fact's value and unit; `bound` joins them with the non-breaking spacer. */
export function renderRevisionFactValue(fact: RevisionLayoutFact, bound: boolean): string {
	const joiner = bound ? REVISION_PDF_PAGE.spacer : ' '
	return `${fact.value}${fact.unit === '' ? '' : `${joiner}${fact.unit.replaceAll(' ', joiner)}`}`
}

/** Renders one fact as `label: value unit`; `bound` joins value and unit with the non-breaking spacer. */
export function renderRevisionFact(fact: RevisionLayoutFact, bound: boolean): string {
	return `${fact.label}: ${renderRevisionFactValue(fact, bound)}`
}

/** Renders the `Serial N / Reference M` identity line. */
export function renderRevisionIdentity(content: RevisionLayoutContent): string {
	return `Serial ${content.serial} / Reference ${content.reference}`
}

/** Finds the first integer from `start` stepping by `step` that is not in `taken`. */
export function findRevisionFreeNumber(
	start: number,
	step: number,
	taken: ReadonlySet<number>,
): number {
	return (
		Array.from({ length: 200 }, (_, attempt) => start + attempt * step).find(
			(candidate) => !taken.has(candidate),
		) ?? start
	)
}

/** Picks a distractor number near `base`, salted by the content and disjoint from every taken value. */
export function pickRevisionFreeNumber(
	base: number,
	content: RevisionLayoutContent,
	step: number,
): number {
	return findRevisionFreeNumber(base + (content.salt % 9) * step, step, new Set(content.taken))
}

/** Picks a historic prose range around a numeric fact that shares no endpoint with a taken value. */
export function readRevisionRange(
	content: RevisionLayoutContent,
	fact: RevisionLayoutFact,
): { readonly low: number; readonly high: number } {
	const value = Number(fact.value)
	const taken = new Set(content.taken)
	const low = findRevisionFreeNumber(Math.max(1, Math.floor(value * 0.5)), -1, taken)
	const high = findRevisionFreeNumber(Math.ceil(value * 2) + 3, 1, taken)
	return { low: Math.max(low, 0), high }
}

/** Draws the running header and footer frame of `L03` onto one page. */
export function buildRevisionPDFFrame(
	content: RevisionLayoutContent,
	pageNumber: number,
	pageCount: number,
): readonly RevisionPDFBlock[] {
	const left = REVISION_PDF_PAGE.margins.left
	return [
		{
			x: left,
			y: 764,
			size: 8,
			font: 'F2',
			leading: 11,
			lines: [`Document ${content.serial} | Reference ${content.reference}`],
		},
		{
			x: left,
			y: 36,
			size: 8,
			font: 'F1',
			leading: 11,
			lines: [`Issued ${REVISION_PDF_PAGE.issued}`],
		},
		{
			x: 470,
			y: 36,
			size: 8,
			font: 'F1',
			leading: 11,
			lines: [`Page ${pageNumber} of ${pageCount}`],
		},
	]
}

/** Renders `L01`: a two-column bulletin. */
export function layoutRevisionTwoColumn(
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const body = REVISION_PDF_PAGE.font.body
	const head = [
		buildRevisionPDFHeading(`${content.title} - harbor bulletin`, 6),
		buildRevisionPDFLines(body, [renderRevisionIdentity(content)], 30),
	]
	const start = computeRevisionPDFBottom(top, head)
	const half = Math.ceil(content.facts.length / 2)
	const leftRows = content.facts
		.slice(0, half)
		.map((fact) => buildRevisionPDFRow(body, `${renderRevisionFact(fact, true)}.`, 220, 10))
	const rightRows = content.facts
		.slice(half)
		.map((fact) => buildRevisionPDFRow(body, `${renderRevisionFact(fact, true)}.`, 216, 10))
	return [
		{
			blocks: [
				...stackRevisionPDFRows(left, top, head),
				...stackRevisionPDFRows(left, start, leftRows),
				...stackRevisionPDFRows(342, start, rightRows),
			],
		},
	]
}

/** Renders `L02`: an itemized table with reference codes, field labels, values, and units. */
export function layoutRevisionTable(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const body = REVISION_PDF_PAGE.font.body
	const head = [
		buildRevisionPDFHeading(`${content.title} - itemized statement`, 6),
		buildRevisionPDFLines(body, [renderRevisionIdentity(content)], 24),
	]
	const headY = computeRevisionPDFBottom(top, head)
	const columns = [left, 130, 360, 450]
	const headers = ['Reference', 'Field label', 'Value', 'Unit']
	const codes = 'ABCDEFGHIJKL'
	const headerBlocks = columns.map((x, column) => ({
		x,
		y: headY,
		size: body,
		font: 'F2' as const,
		leading: 14,
		lines: [headers[column] ?? ''],
	}))
	const rowBlocks = content.facts.flatMap((fact, row) =>
		[`RF-${codes.charAt(row)}`, fact.label, fact.value, fact.unit].flatMap((cell, column) =>
			cell === ''
				? []
				: [
						{
							x: columns[column] ?? left,
							y: headY - 22 - row * 20,
							size: body,
							font: 'F1' as const,
							leading: 14,
							lines: [cell],
						},
					],
		),
	)
	return [{ blocks: [...stackRevisionPDFRows(left, top, head), ...headerBlocks, ...rowBlocks] }]
}

/** Renders `L03`: a two-page notice with a running header and footer. */
export function layoutRevisionRunningFrame(
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	const { left } = REVISION_PDF_PAGE.margins
	const half = Math.ceil(content.facts.length / 2)
	const firstRows = [
		buildRevisionPDFHeading(`${content.title} - dock notice`, 12),
		...content.facts
			.slice(0, half)
			.map((fact) =>
				buildRevisionPDFRow(11, `${renderRevisionFact(fact, true)}.`, REVISION_PDF_BODY_WIDTH, 12),
			),
	]
	const secondRows = [
		buildRevisionPDFRow(
			11,
			'Continued readings for this notice follow.',
			REVISION_PDF_BODY_WIDTH,
			12,
		),
		...content.facts
			.slice(half)
			.map((fact) =>
				buildRevisionPDFRow(11, `${renderRevisionFact(fact, true)}.`, REVISION_PDF_BODY_WIDTH, 12),
			),
	]
	return [
		{
			blocks: [
				...stackRevisionPDFRows(left, 720, firstRows),
				...buildRevisionPDFFrame(content, 1, 2),
			],
		},
		{
			blocks: [
				...stackRevisionPDFRows(left, 720, secondRows),
				...buildRevisionPDFFrame(content, 2, 2),
			],
		},
	]
}

/** Renders `L04`: soft-wrapped prose. */
export function layoutRevisionSoftWrapped(
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const intro = `This written record carries ${renderRevisionIdentity(content).toLowerCase()} and sets out the readings entered for the file.`
	const sentences = content.facts.map(
		(fact) => `The ${fact.label.toLowerCase()} entered is ${renderRevisionFactValue(fact, true)}.`,
	)
	return [
		{
			blocks: stackRevisionPDFRows(left, top, [
				buildRevisionPDFHeading(`${content.title} - written record`, 10),
				buildRevisionPDFRow(11, intro, 380, 14),
				buildRevisionPDFRow(11, sentences.join(' '), 380, 14),
			]),
		},
	]
}

/** Renders `L05`: a notice whose last reading sits in a footnote. */
export function layoutRevisionFootnote(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const main = content.facts.slice(0, -1).map((fact) => `${renderRevisionFact(fact, true)}.`)
	const note = content.facts.at(-1)
	const noteRows = [
		...(note === undefined
			? []
			: [
					buildRevisionPDFRow(
						8,
						`(a) Supplementary reading: ${renderRevisionFact(note, true)}.`,
						440,
						6,
					),
				]),
		buildRevisionPDFRow(8, `(b) Entered by the dock desk on ${REVISION_PDF_PAGE.issued}.`, 440, 6),
	]
	return [
		{
			blocks: [
				...stackRevisionPDFRows(left, top, [
					buildRevisionPDFHeading(`${content.title} - notice with notes`, 6),
					buildRevisionPDFLines(REVISION_PDF_PAGE.font.body, [renderRevisionIdentity(content)], 20),
					buildRevisionPDFRow(11, main.join(' '), 440, 12),
					buildRevisionPDFRow(11, 'The remaining reading is carried in note (a).', 440, 12),
				]),
				...stackRevisionPDFRows(left, 150, noteRows),
			],
		},
	]
}

/** Renders `L06`: a field sheet that mixes dates, page markers, identifiers, and ambient readings among the facts. */
export function layoutRevisionMixedValues(
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const body = REVISION_PDF_PAGE.font.body
	return [
		{
			blocks: stackRevisionPDFRows(left, top, [
				buildRevisionPDFHeading(`${content.title} - field sheet`, 6),
				buildRevisionPDFLines(
					body,
					[
						`Date issued ${REVISION_PDF_PAGE.issued}   Page 1`,
						`${renderRevisionIdentity(content)} / Sheet ID FS-${pickRevisionFreeNumber(300, content, 1)}`,
						`Ambient temperature on site: ${pickRevisionFreeNumber(11, content, 1)} celsius`,
						`Staff on duty: ${pickRevisionFreeNumber(6, content, 1)} persons`,
					],
					16,
				),
				buildRevisionPDFLines(
					11,
					content.facts.map((fact) => renderRevisionFact(fact, false)),
					16,
				),
				buildRevisionPDFLines(
					body,
					[`Gate transits logged today: ${pickRevisionFreeNumber(21, content, 1)}`],
					10,
				),
			]),
		},
	]
}

/** Renders `L07`: a bulleted inspection schedule. */
export function layoutRevisionBullets(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const head = [
		buildRevisionPDFHeading(`${content.title} - inspection schedule`, 6),
		buildRevisionPDFLines(REVISION_PDF_PAGE.font.body, [renderRevisionIdentity(content)], 18),
	]
	const bullets = [
		`- Crew assigned to this schedule: ${pickRevisionFreeNumber(4, content, 1)} staff`,
		...content.facts.map((fact) => `- ${renderRevisionFact(fact, false)}`),
	]
	return [
		{
			blocks: [
				...stackRevisionPDFRows(left, top, head),
				...stackRevisionPDFRows(left + 12, computeRevisionPDFBottom(top, head), [
					buildRevisionPDFLines(11, bullets, 12),
				]),
			],
		},
	]
}

/** Renders `L08`: a notice with a sidebar callout. */
export function layoutRevisionSidebar(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const head = [buildRevisionPDFHeading(`${content.title} - notice`, 20)]
	const start = computeRevisionPDFBottom(top, head)
	const mainRows = content.facts.map((fact) =>
		buildRevisionPDFRow(11, `${renderRevisionFact(fact, true)}.`, 320, 12),
	)
	const sideRows = [
		buildRevisionPDFHeading('Callout', 8, REVISION_PDF_PAGE.font.body),
		buildRevisionPDFRow(9, `Serial ${content.serial}`, 130, 6),
		buildRevisionPDFRow(9, `Reference ${content.reference}`, 130, 6),
		buildRevisionPDFRow(9, `Issued ${REVISION_PDF_PAGE.issued}`, 130, 6),
	]
	return [
		{
			blocks: [
				...stackRevisionPDFRows(left, top, head),
				...stackRevisionPDFRows(left, start, mainRows),
				...stackRevisionPDFRows(424, start, sideRows),
			],
		},
	]
}

/** Renders `L09`: a key-value form grid with bold labels and values in a second column. */
export function layoutRevisionFormGrid(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const body = REVISION_PDF_PAGE.font.body
	const head = [buildRevisionPDFHeading(`${content.title} - application form`, 22)]
	const start = computeRevisionPDFBottom(top, head)
	const entries = [
		['Serial', String(content.serial)],
		['Reference', String(content.reference)],
		...content.facts.map((fact) => [
			fact.label,
			fact.unit === '' ? fact.value : `${fact.value} ${fact.unit}`,
		]),
	]
	return [
		{
			blocks: [
				...stackRevisionPDFRows(left, top, head),
				...entries.flatMap(([label, value], row) => [
					{
						x: left,
						y: start - row * 26,
						size: body,
						font: 'F2' as const,
						leading: 14,
						lines: [label ?? ''],
					},
					{
						x: 300,
						y: start - row * 26,
						size: body,
						font: 'F1' as const,
						leading: 14,
						lines: [value ?? ''],
					},
				]),
			],
		},
	]
}

/** Renders `L10`: hyphenated prose in a narrow column. */
export function layoutRevisionHyphenated(
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const sentences = content.facts.map(
		(fact) =>
			`Inspectors determined and documented that the ${fact.label.toLowerCase()} stands at ${renderRevisionFactValue(fact, true)}.`,
	)
	return [
		{
			blocks: stackRevisionPDFRows(left, top, [
				buildRevisionPDFHeading(`${content.title} - narrow column record`, 10),
				buildRevisionPDFLines(REVISION_PDF_PAGE.font.body, [renderRevisionIdentity(content)], 14),
				buildRevisionPDFRow(11, sentences.join(' '), 210, 14, true),
			]),
		},
	]
}

/** Renders `L11`: a memo that quotes a prose range before the recorded facts. */
export function layoutRevisionMemo(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const first = content.facts.find((fact) => fact.numeric)
	const range = first === undefined ? undefined : readRevisionRange(content, first)
	const context =
		first === undefined || range === undefined
			? []
			: [
					buildRevisionPDFRow(
						11,
						`For background, filed ${first.label.toLowerCase()} readings have ranged from ${range.low} to ${range.high}${first.unit === '' ? '' : `${REVISION_PDF_PAGE.spacer}${first.unit.replaceAll(' ', REVISION_PDF_PAGE.spacer)}`}.`,
						460,
						12,
					),
				]
	const clauses = content.facts.map(
		(fact) => `Recorded for this memo - ${renderRevisionFact(fact, true)}.`,
	)
	return [
		{
			blocks: stackRevisionPDFRows(left, top, [
				buildRevisionPDFHeading('Memorandum', 8),
				buildRevisionPDFLines(
					REVISION_PDF_PAGE.font.body,
					['To: Records desk', `Subject: ${content.title}`, renderRevisionIdentity(content)],
					16,
				),
				...context,
				buildRevisionPDFRow(11, clauses.join(' '), 460, 12),
			]),
		},
	]
}

/** Renders `L12`: a three-page record whose facts sit on page two. */
export function layoutRevisionThreePages(
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	return [
		{
			blocks: stackRevisionPDFRows(left, 640, [
				buildRevisionPDFHeading(content.title, 18, 20),
				buildRevisionPDFRow(
					11,
					'Cover sheet for the filed record. This page lists the distribution only.',
					460,
					12,
				),
				buildRevisionPDFRow(
					11,
					'Distribution: records desk, operations desk, and the duty officer.',
					460,
					12,
				),
				buildRevisionPDFRow(11, 'Handling: internal use, retain with the filed record.', 460, 12),
			]),
		},
		{
			blocks: stackRevisionPDFRows(left, top, [
				buildRevisionPDFHeading('Findings', 10),
				buildRevisionPDFLines(REVISION_PDF_PAGE.font.body, [renderRevisionIdentity(content)], 14),
				...content.facts.map((fact) =>
					buildRevisionPDFRow(11, `${renderRevisionFact(fact, true)}.`, 460, 10),
				),
			]),
		},
		{
			blocks: stackRevisionPDFRows(left, 640, [
				buildRevisionPDFHeading('Administrative record', 14),
				buildRevisionPDFRow(
					11,
					`Filed ${REVISION_PDF_PAGE.issued} by the records desk after review.`,
					460,
					12,
				),
				buildRevisionPDFRow(
					11,
					`Copies distributed: ${pickRevisionFreeNumber(2, content, 1)}.`,
					460,
					12,
				),
				buildRevisionPDFRow(
					11,
					'Approval signature and stamp are held on the paper original.',
					460,
					12,
				),
			]),
		},
	]
}

/** Renders `L13`: a three-column roster. */
export function layoutRevisionRoster(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const head = [
		buildRevisionPDFHeading(`${content.title} - ${REVISION_LAYOUT_TITLES.L13}`, 6),
		buildRevisionPDFLines(REVISION_PDF_PAGE.font.body, [renderRevisionIdentity(content)], 26),
	]
	const start = computeRevisionPDFBottom(top, head)
	return [
		{
			blocks: [
				...stackRevisionPDFRows(left, top, head),
				...[left, 230, 406].flatMap((x, column) =>
					stackRevisionPDFRows(
						x,
						start,
						content.facts
							.filter((_, index) => index % 3 === column)
							.map((fact) =>
								buildRevisionPDFRow(
									REVISION_PDF_PAGE.font.body,
									`${renderRevisionFact(fact, true)}.`,
									150,
									12,
								),
							),
					),
				),
			],
		},
	]
}

/** Renders `L14`: a ruled statement with an underscore rule under each reading. */
export function layoutRevisionRuled(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	return [
		{
			blocks: stackRevisionPDFRows(left, top, [
				buildRevisionPDFHeading(`${content.title} - ${REVISION_LAYOUT_TITLES.L14}`, 6),
				buildRevisionPDFLines(REVISION_PDF_PAGE.font.body, [renderRevisionIdentity(content)], 18),
				...content.facts.flatMap((fact) => [
					buildRevisionPDFRow(11, `${renderRevisionFact(fact, true)}.`, 460, 2),
					buildRevisionPDFLines(8, ['_'.repeat(96)], 8),
				]),
			]),
		},
	]
}

/** Renders `L15`: a letterhead notice. */
export function layoutRevisionLetterhead(
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const sentences = content.facts.map(
		(fact) => `The ${fact.label.toLowerCase()} is ${renderRevisionFactValue(fact, true)}.`,
	)
	return [
		{
			blocks: stackRevisionPDFRows(left, top, [
				buildRevisionPDFHeading('Harbor Records Office', 4, 16),
				buildRevisionPDFLines(8, ['Official correspondence of the records desk'], 24),
				buildRevisionPDFHeading(`${content.title} - ${REVISION_LAYOUT_TITLES.L15}`, 8),
				buildRevisionPDFLines(REVISION_PDF_PAGE.font.body, [renderRevisionIdentity(content)], 14),
				buildRevisionPDFRow(11, `Please note the following. ${sentences.join(' ')}`, 440, 12),
			]),
		},
	]
}

/** Renders `L16`: prose set in a medium column. */
export function layoutRevisionJustified(
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const sentences = content.facts.map(
		(fact) =>
			`For the record, the ${fact.label.toLowerCase()} stands at ${renderRevisionFactValue(fact, true)}.`,
	)
	return [
		{
			blocks: stackRevisionPDFRows(left, top, [
				buildRevisionPDFHeading(`${content.title} - ${REVISION_LAYOUT_TITLES.L16}`, 8),
				buildRevisionPDFLines(REVISION_PDF_PAGE.font.body, [renderRevisionIdentity(content)], 14),
				buildRevisionPDFRow(11, sentences.join(' '), 300, 14),
			]),
		},
	]
}

/** Renders `L17`: a notice whose readings are listed as lettered endnotes. */
export function layoutRevisionEndnotes(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	return [
		{
			blocks: [
				...stackRevisionPDFRows(left, top, [
					buildRevisionPDFHeading(`${content.title} - ${REVISION_LAYOUT_TITLES.L17}`, 6),
					buildRevisionPDFLines(REVISION_PDF_PAGE.font.body, [renderRevisionIdentity(content)], 20),
					buildRevisionPDFRow(
						11,
						'The readings for this notice are listed in the endnotes.',
						440,
						12,
					),
				]),
				...stackRevisionPDFRows(
					left,
					240,
					content.facts.map((fact, index) =>
						buildRevisionPDFRow(
							9,
							`[${String.fromCharCode(97 + index)}] ${renderRevisionFact(fact, true)}.`,
							440,
							6,
						),
					),
				),
			],
		},
	]
}

/** Renders `L18`: a stamped receipt that prints each value before its label. */
export function layoutRevisionReceipt(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	return [
		{
			blocks: stackRevisionPDFRows(left, top, [
				buildRevisionPDFHeading(`${content.title} - ${REVISION_LAYOUT_TITLES.L18}`, 6),
				buildRevisionPDFLines(REVISION_PDF_PAGE.font.body, [renderRevisionIdentity(content)], 18),
				buildRevisionPDFLines(
					11,
					content.facts.map((fact) => `${renderRevisionFactValue(fact, false)} -- ${fact.label}`),
					12,
				),
			]),
		},
	]
}

/** Renders `L19`: a numbered schedule. */
export function layoutRevisionNumbered(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	return [
		{
			blocks: stackRevisionPDFRows(left, top, [
				buildRevisionPDFHeading(`${content.title} - ${REVISION_LAYOUT_TITLES.L19}`, 6),
				buildRevisionPDFLines(REVISION_PDF_PAGE.font.body, [renderRevisionIdentity(content)], 18),
				...content.facts.map((fact, index) =>
					buildRevisionPDFRow(
						11,
						`Item ${index + 1} - ${renderRevisionFact(fact, true)}.`,
						REVISION_PDF_BODY_WIDTH,
						10,
					),
				),
			]),
		},
	]
}

/** Renders `L20`: a banner with an indented callout of readings. */
export function layoutRevisionBanner(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const head = [
		buildRevisionPDFHeading('NOTICE BOARD', 14, 20),
		buildRevisionPDFHeading(`${content.title} - ${REVISION_LAYOUT_TITLES.L20}`, 6),
		buildRevisionPDFLines(REVISION_PDF_PAGE.font.body, [renderRevisionIdentity(content)], 20),
	]
	return [
		{
			blocks: [
				...stackRevisionPDFRows(left, top, head),
				...stackRevisionPDFRows(120, computeRevisionPDFBottom(top, head), [
					...content.facts.map((fact) =>
						buildRevisionPDFRow(12, `${renderRevisionFact(fact, true)}.`, 380, 12),
					),
					buildRevisionPDFLines(9, [`Issued ${REVISION_PDF_PAGE.issued}`], 0),
				]),
			],
		},
	]
}

/** Renders `L21`: a label-value card where each bold label sits above its value. */
export function layoutRevisionCard(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	return [
		{
			blocks: stackRevisionPDFRows(left, top, [
				buildRevisionPDFHeading(`${content.title} - ${REVISION_LAYOUT_TITLES.L21}`, 6),
				buildRevisionPDFLines(REVISION_PDF_PAGE.font.body, [renderRevisionIdentity(content)], 18),
				...content.facts.flatMap((fact) => [
					buildRevisionPDFHeading(fact.label, 2, REVISION_PDF_PAGE.font.body),
					buildRevisionPDFLines(11, [renderRevisionFactValue(fact, false)], 12),
				]),
			]),
		},
	]
}

/** Renders `L22`: prose broken across a very narrow column. */
export function layoutRevisionBroken(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const sentences = content.facts.map(
		(fact) =>
			`Records staff confirmed in writing that the ${fact.label.toLowerCase()} registers at ${renderRevisionFactValue(fact, true)}.`,
	)
	return [
		{
			blocks: stackRevisionPDFRows(left, top, [
				buildRevisionPDFHeading(`${content.title} - ${REVISION_LAYOUT_TITLES.L22}`, 8),
				buildRevisionPDFLines(REVISION_PDF_PAGE.font.body, [renderRevisionIdentity(content)], 14),
				buildRevisionPDFRow(11, sentences.join(' '), 190, 14, true),
			]),
		},
	]
}

/** Renders `L23`: a cover letter that quotes a `between X and Y` prose range before the readings. */
export function layoutRevisionLetter(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const first = content.facts.find((fact) => fact.numeric)
	const range = first === undefined ? undefined : readRevisionRange(content, first)
	const context =
		first === undefined || range === undefined
			? []
			: [
					buildRevisionPDFRow(
						11,
						`Earlier correspondence mentioned ${first.label.toLowerCase()} readings between ${range.low} and ${range.high}${first.unit === '' ? '' : `${REVISION_PDF_PAGE.spacer}${first.unit.replaceAll(' ', REVISION_PDF_PAGE.spacer)}`}.`,
						460,
						12,
					),
				]
	return [
		{
			blocks: stackRevisionPDFRows(left, top, [
				buildRevisionPDFHeading(`${content.title} - ${REVISION_LAYOUT_TITLES.L23}`, 8),
				buildRevisionPDFLines(
					REVISION_PDF_PAGE.font.body,
					['Dear records desk,', renderRevisionIdentity(content)],
					14,
				),
				...context,
				buildRevisionPDFRow(
					11,
					content.facts.map((fact) => `Enclosed - ${renderRevisionFact(fact, true)}.`).join(' '),
					460,
					12,
				),
				buildRevisionPDFLines(11, ['Yours sincerely, records desk'], 0),
			]),
		},
	]
}

/** Renders `L24`: a four-page record whose facts sit on page three. */
export function layoutRevisionFourPages(
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	return [
		{
			blocks: stackRevisionPDFRows(left, 640, [
				buildRevisionPDFHeading(content.title, 18, 20),
				buildRevisionPDFRow(
					11,
					'Cover sheet for the sealed file. This page names the file only.',
					460,
					12,
				),
			]),
		},
		{
			blocks: stackRevisionPDFRows(left, 640, [
				buildRevisionPDFHeading('Contents', 14),
				buildRevisionPDFRow(
					11,
					'Cover, contents, findings, and the closing administrative page follow in that order.',
					460,
					12,
				),
			]),
		},
		{
			blocks: stackRevisionPDFRows(left, top, [
				buildRevisionPDFHeading('Findings', 10),
				buildRevisionPDFLines(REVISION_PDF_PAGE.font.body, [renderRevisionIdentity(content)], 14),
				...content.facts.map((fact) =>
					buildRevisionPDFRow(11, `${renderRevisionFact(fact, true)}.`, 460, 10),
				),
			]),
		},
		{
			blocks: stackRevisionPDFRows(left, 640, [
				buildRevisionPDFHeading('Closing page', 14),
				buildRevisionPDFRow(
					11,
					`Sealed ${REVISION_PDF_PAGE.issued} by the registry after review.`,
					460,
					12,
				),
			]),
		},
	]
}

/** Renders `T01`: a stacked ledger table of field labels, values, and units without reference codes. */
export function layoutRevisionLedger(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const body = REVISION_PDF_PAGE.font.body
	const head = [
		buildRevisionPDFHeading(`${content.title} - ${REVISION_LAYOUT_TITLES.T01}`, 6),
		buildRevisionPDFLines(body, [renderRevisionIdentity(content)], 24),
	]
	const headY = computeRevisionPDFBottom(top, head)
	const columns = [left, 330, 430]
	const headers = ['Field label', 'Value', 'Unit']
	return [
		{
			blocks: [
				...stackRevisionPDFRows(left, top, head),
				...columns.map((x, column) => ({
					x,
					y: headY,
					size: body,
					font: 'F2' as const,
					leading: 14,
					lines: [headers[column] ?? ''],
				})),
				...content.facts.flatMap((fact, row) =>
					[fact.label, fact.value, fact.unit].flatMap((cell, column) =>
						cell === ''
							? []
							: [
									{
										x: columns[column] ?? left,
										y: headY - 22 - row * 20,
										size: body,
										font: 'F1' as const,
										leading: 14,
										lines: [cell],
									},
								],
					),
				),
			],
		},
	]
}

/** Renders `T02`: a two-column worksheet with parenthesized letter indexes on its labels. */
export function layoutRevisionWorksheet(
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const body = REVISION_PDF_PAGE.font.body
	const head = [buildRevisionPDFHeading(`${content.title} - ${REVISION_LAYOUT_TITLES.T02}`, 22)]
	const start = computeRevisionPDFBottom(top, head)
	const entries = [
		['Serial', String(content.serial)],
		['Reference', String(content.reference)],
		...content.facts.map((fact, index) => [
			`(${String.fromCharCode(97 + index)}) ${fact.label}`,
			renderRevisionFactValue(fact, false),
		]),
	]
	return [
		{
			blocks: [
				...stackRevisionPDFRows(left, top, head),
				...entries.flatMap(([label, value], row) => [
					{
						x: left,
						y: start - row * 26,
						size: body,
						font: 'F2' as const,
						leading: 14,
						lines: [label ?? ''],
					},
					{
						x: 330,
						y: start - row * 26,
						size: body,
						font: 'F1' as const,
						leading: 14,
						lines: [value ?? ''],
					},
				]),
			],
		},
	]
}

/** Renders `T03`: a memo with a margin caption beside an indented bulleted record. */
export function layoutRevisionMarginMemo(
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const head = [
		buildRevisionPDFHeading(`${content.title} - ${REVISION_LAYOUT_TITLES.T03}`, 6),
		buildRevisionPDFLines(REVISION_PDF_PAGE.font.body, [renderRevisionIdentity(content)], 18),
	]
	const start = computeRevisionPDFBottom(top, head)
	return [
		{
			blocks: [
				...stackRevisionPDFRows(left, top, head),
				...stackRevisionPDFRows(left, start, [buildRevisionPDFHeading('Margin', 4, 8)]),
				...stackRevisionPDFRows(left + 40, start, [
					buildRevisionPDFLines(
						11,
						content.facts.map((fact) => `* ${renderRevisionFact(fact, false)}`),
						12,
					),
				]),
			],
		},
	]
}

/** Renders `T04`: a plain paragraph register with each reading run into one sentence. */
export function layoutRevisionRegister(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const { left, top } = REVISION_PDF_PAGE.margins
	const entries = content.facts.map(
		(fact) => `${fact.label.toLowerCase()} recorded as ${renderRevisionFactValue(fact, true)}`,
	)
	return [
		{
			blocks: stackRevisionPDFRows(left, top, [
				buildRevisionPDFHeading(`${content.title} - ${REVISION_LAYOUT_TITLES.T04}`, 8),
				buildRevisionPDFRow(
					11,
					`Register entry for ${renderRevisionIdentity(content).toLowerCase()}: ${entries.join('; ')}.`,
					460,
					12,
				),
			]),
		},
	]
}

/** Paginates plain filler lines into body PDF pages matching page height margins. */
export function paginateRevisionPDFLines(lines: readonly string[]): readonly RevisionPDFPage[] {
	if (lines.length === 0) return []
	const { left, top, bottom } = REVISION_PDF_PAGE.margins
	const size = REVISION_PDF_PAGE.font.body + 1
	const leading = size * REVISION_PDF_LEADING_FACTOR
	const font: RevisionPDFFont = 'F1'
	const capacity = Math.floor((top - bottom) / leading) + 1
	return Array.from({ length: Math.ceil(lines.length / capacity) }, (_, page) => ({
		blocks: [
			{
				x: left,
				y: top,
				size,
				font,
				leading,
				lines: lines.slice(page * capacity, (page + 1) * capacity),
			},
		],
	}))
}

/** Places paginated filler pages around `layoutPages` according to `content.position` without altering the layout pages. */
export function placeRevisionPDFFillerPages(
	layoutPages: readonly RevisionPDFPage[],
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	const filler = content.filler ?? []
	if (filler.length === 0) return layoutPages
	const size = REVISION_PDF_PAGE.font.body + 1
	const lines = filler.flatMap((entry) =>
		wrapRevisionPDFText(entry, size, REVISION_PDF_BODY_WIDTH, false),
	)
	if (content.position === 'head') {
		return [...layoutPages, ...paginateRevisionPDFLines(lines)]
	}
	if (content.position === 'tail') {
		return [...paginateRevisionPDFLines(lines), ...layoutPages]
	}
	const mid = Math.floor(lines.length / 2)
	return [
		...paginateRevisionPDFLines(lines.slice(0, mid)),
		...layoutPages,
		...paginateRevisionPDFLines(lines.slice(mid)),
	]
}

/** Renders a long ladder document: heading, identity, and filler prose with the facts placed at the head, middle, or tail. */
export function layoutRevisionLadder(
	tier: RevisionTier,
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	const size = REVISION_PDF_PAGE.font.body + 1
	const fillerTexts = [
		...(content.filler ?? []),
		...(content.distractors ?? []).map((entry) => entry.text),
	]
	const filler = fillerTexts.flatMap((entry) =>
		wrapRevisionPDFText(entry, size, REVISION_PDF_BODY_WIDTH, false),
	)
	const facts = content.facts.map((fact) => `${renderRevisionFact(fact, false)}.`)
	const split = content.span === 'cross' ? Math.ceil(facts.length / 2) : facts.length
	const near = facts.slice(0, split)
	const far = facts.slice(split)
	const anchor =
		content.position === 'head'
			? 0
			: content.position === 'tail'
				? filler.length
				: Math.floor(filler.length / 2)
	const farAnchor = anchor === filler.length ? 0 : filler.length
	const lines = [
		`${content.title} - length ladder (${tier})`,
		renderRevisionIdentity(content),
		...filler.flatMap((line, index) => [
			...(index === anchor ? near : []),
			...(index === farAnchor ? far : []),
			line,
		]),
		...(anchor === filler.length ? near : []),
		...(farAnchor === filler.length ? far : []),
	]
	return paginateRevisionPDFLines(lines)
}

/** Appends the distractor sentences as a small note block at the foot of the last page; returns `pages` unchanged when none are supplied. */
export function appendRevisionPDFDistractors(
	pages: readonly RevisionPDFPage[],
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	const distractors = content.distractors ?? []
	const last = pages.at(-1)
	if (distractors.length === 0 || last === undefined) return pages
	const note = stackRevisionPDFRows(REVISION_PDF_PAGE.margins.left, 100, [
		buildRevisionPDFRow(
			9,
			distractors.map((entry) => entry.text).join(' '),
			REVISION_PDF_BODY_WIDTH,
			0,
		),
	])
	return [...pages.slice(0, -1), { blocks: [...last.blocks, ...note] }]
}

/** Selects the unpadded pages of one named layout (`T01`-`T04`, `L01`-`L24`) without distractors or filler. */
export function selectRevisionPDFLayoutPages(
	layout: RevisionLayout,
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	switch (layout) {
		case 'T01':
			return layoutRevisionLedger(content)
		case 'T02':
			return layoutRevisionWorksheet(content)
		case 'T03':
			return layoutRevisionMarginMemo(content)
		case 'T04':
			return layoutRevisionRegister(content)
		case 'L01':
			return layoutRevisionTwoColumn(content)
		case 'L02':
			return layoutRevisionTable(content)
		case 'L03':
			return layoutRevisionRunningFrame(content)
		case 'L04':
			return layoutRevisionSoftWrapped(content)
		case 'L05':
			return layoutRevisionFootnote(content)
		case 'L06':
			return layoutRevisionMixedValues(content)
		case 'L07':
			return layoutRevisionBullets(content)
		case 'L08':
			return layoutRevisionSidebar(content)
		case 'L09':
			return layoutRevisionFormGrid(content)
		case 'L10':
			return layoutRevisionHyphenated(content)
		case 'L11':
			return layoutRevisionMemo(content)
		case 'L12':
			return layoutRevisionThreePages(content)
		case 'L13':
			return layoutRevisionRoster(content)
		case 'L14':
			return layoutRevisionRuled(content)
		case 'L15':
			return layoutRevisionLetterhead(content)
		case 'L16':
			return layoutRevisionJustified(content)
		case 'L17':
			return layoutRevisionEndnotes(content)
		case 'L18':
			return layoutRevisionReceipt(content)
		case 'L19':
			return layoutRevisionNumbered(content)
		case 'L20':
			return layoutRevisionBanner(content)
		case 'L21':
			return layoutRevisionCard(content)
		case 'L22':
			return layoutRevisionBroken(content)
		case 'L23':
			return layoutRevisionLetter(content)
		case 'L24':
			return layoutRevisionFourPages(content)
	}
}

/** Renders the pages of one named layout (`T01`-`T04`, `L01`-`L24`), wrapping with positioned filler pages when `content.filler` is present. */
export function renderRevisionPDFLayout(
	layout: RevisionLayout,
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	return placeRevisionPDFFillerPages(
		appendRevisionPDFDistractors(selectRevisionPDFLayoutPages(layout, content), content),
		content,
	)
}

/** Extracts linearized text, page count, unmapped glyph count, and empty-page count from PDF bytes through `@orkestrel/pdf`. */
export async function extractRevisionPDFText(bytes: Uint8Array): Promise<RevisionPDFExtractResult> {
	const document = await createPDFDocument(createPDFInMemorySource(bytes))
	const log: Array<{ readonly text: string; readonly unmapped: number }> = []
	for (const index of Array.from({ length: document.count }, (_, page) => page)) {
		const page = await document.page(index)
		const analyzer = createPDFPageAnalyzer(page, { layout: PDF_DEFAULT_TEXT_LAYOUT })
		const textPage = await analyzer.text()
		const profile = await analyzer.profile()
		log.push({
			text: renderPDFText(textPage),
			unmapped: profile.unmapped + textPage.unmapped,
		})
	}
	return Object.freeze({
		text: log.map((entry) => entry.text).join('\n'),
		pages: document.count,
		unmapped: log.reduce((sum, entry) => sum + entry.unmapped, 0),
		empty: log.filter((entry) => entry.text.trim() === '').length,
	})
}

/**
 * Builds deduplicated bounded windows around candidate measurements for symbolic map-reduce
 * extraction. Header lines carrying a serial or reference stay on every window; tiles of
 * `windowWords` words overlap by `overlapWords` so a measurement keeps its neighboring label.
 */
export function buildRevisionChunkedMapReduceWindows(
	documentText: string,
	scan: ExtractionNumberScanner,
	windowWords = 120,
	overlapWords = 24,
): readonly string[] {
	const lines = documentText
		.split(/\r?\n/u)
		.map((line) => line.trim())
		.filter((line) => line.length > 0)
	const headers = lines.filter((line) => REVISION_HEADER_NUMBER_PATTERN.test(line))
	const body = lines.filter((line) => !headers.includes(line)).join('\n')
	const tokens = [...body.matchAll(/\S+/gu)].map((match) => ({
		text: match[0] ?? '',
		start: match.index ?? 0,
	}))
	if (tokens.length <= windowWords) return Object.freeze([documentText])
	const stride = Math.max(1, windowWords - overlapWords)
	const tiles = [
		...new Set(
			scan(body)
				.filter(
					(entry) => isFiniteNumber(entry.value) && !(entry.word === true && entry.weak === true),
				)
				.map((entry) => {
					const center = tokens.filter((token) => token.start <= entry.start).length - 1
					return Math.max(0, Math.floor((center - Math.floor(overlapWords / 2)) / stride))
				}),
		),
	].sort((left, right) => left - right)
	return Object.freeze(
		tiles.map((tile) =>
			[
				...headers,
				tokens
					.slice(tile * stride, tile * stride + windowWords)
					.map((token) => token.text)
					.join(' '),
			].join('\n'),
		),
	)
}

/** Resolves one pair's cluster key: `pair.layout` for `layout` clustering, else `domain:skeleton`. */
export function resolveRevisionCluster(pair: RevisionPair, cluster: RevisionClusterMode): string {
	if (cluster === 'skeleton') return `${pair.domain}:${pair.skeleton}`
	if (pair.layout === undefined) {
		throw new InferError(
			`Layout clustering requires "layout" on every pair; pair "${pair.id}" has none.`,
			{ code: 'ARGUMENT' },
		)
	}
	return pair.layout
}

/** Computes the KV-context budget needed for one batch of pairs and rejects unallocated `deep` tiers. */
export function computeRevisionBatchContext(pairs: readonly RevisionPair[]): number {
	if (pairs.some((pair) => pair.tier === 'deep')) {
		throw new InferError(
			`The deep tier is unallocated: REVISION_TIER_CONTEXT_LIMITS.deep (${REVISION_TIER_CONTEXT_LIMITS.deep}) needs the decoupled KV cache before running inference.`,
			{ code: 'ARGUMENT' },
		)
	}
	return Math.max(
		REVISION_CONTEXT_LIMIT,
		...pairs.map((pair) =>
			pair.tier === undefined ? REVISION_CONTEXT_LIMIT : REVISION_TIER_CONTEXT_LIMITS[pair.tier],
		),
	)
}
