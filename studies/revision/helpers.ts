import type { FieldPath, JSONValue } from '@orkestrel/contract'
import type { LogicalDefinition, ReasonInterface, Subject } from '@orkestrel/reason'
import type { BootstrapResult, GroundedRecordFault, GroundedRecordResult } from '@orkestrel/train'
import type { ExtractionDomain, ExtractionNumberScanner } from '../extraction/types.ts'
import type {
	RevisionAlignmentOptions,
	RevisionArm,
	RevisionArmSummary,
	RevisionBatchOptions,
	RevisionClaim,
	RevisionDocument,
	RevisionDraw,
	RevisionDrawAlignment,
	RevisionEntropy,
	RevisionEpisode,
	RevisionExecuteOptions,
	RevisionFault,
	RevisionGold,
	RevisionLogitStatistics,
	RevisionMargin,
	RevisionMcNemar,
	RevisionOperation,
	RevisionPair,
	RevisionParseResult,
	RevisionRecord,
	RevisionReplayResult,
	RevisionRole,
	RevisionScore,
	RevisionStep,
	RevisionThink,
	RevisionTrace,
	RevisionTraceConsistency,
	RevisionVerdict,
	RevisionWall,
} from './types.ts'
import { THINK_CLOSE } from '@orkestrel/agent'
import {
	canonicalStringify,
	cloneJSONValue,
	isArray,
	isBoolean,
	isFiniteNumber,
	isNonEmptyString,
	isRecord,
	isSafeInteger,
	isString,
	parseJSON,
} from '@orkestrel/contract'
import { InferError } from '@orkestrel/infer'
import {
	computePairedBootstrap,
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
	REVISION_SCHEMA_HINTS,
	REVISION_SIGNIFICANCE_ALPHA,
	REVISION_STUDY_SEED,
	REVISION_TRAIN_BATCH,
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

/** Validates and normalizes a non-empty `FieldPath` into a collision-free canonical key. */
export function formatRevisionFieldKey(field: unknown): string {
	if (isNonEmptyString(field)) return JSON.stringify([field])
	if (isArray(field) && field.length > 0 && field.every(isNonEmptyString)) {
		return JSON.stringify(field)
	}
	throw new InferError('The claim field path must be a non-empty string or segment array.', {
		code: 'ARGUMENT',
	})
}

/** Validates and copies a non-empty `FieldPath` for immutable claim storage. */
export function normalizeRevisionFieldPath(field: unknown): FieldPath {
	if (isNonEmptyString(field)) return field
	if (isArray(field) && field.length > 0 && field.every(isNonEmptyString)) {
		return Object.freeze([...field])
	}
	throw new InferError('The claim field path must be a non-empty string or segment array.', {
		code: 'ARGUMENT',
	})
}

/** Validates optional confidence values within `[0, 1]`, defaulting to `1`. */
export function resolveRevisionConfidence(confidence: unknown): number {
	if (confidence === undefined) return 1
	if (!isFiniteNumber(confidence) || confidence < 0 || confidence > 1) {
		throw new InferError('The claim confidence must be a finite number in [0, 1].', {
			code: 'ARGUMENT',
		})
	}
	return confidence
}

/** Clones any JSON-compatible value or throws `InferError('ARGUMENT')` on invalid input. */
export function cloneRevisionJSON(value: unknown, label: string): JSONValue {
	try {
		return cloneJSONValue(value)
	} catch (error) {
		throw new InferError(`The ${label} must be valid JSON-compatible data.`, {
			code: 'ARGUMENT',
			cause: error,
		})
	}
}

/** Computes key-order-independent canonical JSON equality across stored claim values. */
export function equalsRevisionJSON(left: JSONValue, right: JSONValue): boolean {
	return canonicalStringify(left) === canonicalStringify(right)
}

/** Returns an owned frozen snapshot of a stored claim with its current status. */
export function cloneRevisionClaim(claim: RevisionClaim, status = claim.status): RevisionClaim {
	const copiedField = isArray(claim.field) ? Object.freeze([...claim.field]) : claim.field
	return Object.freeze({
		id: claim.id,
		subject: claim.subject,
		field: copiedField,
		value: cloneJSONValue(claim.value),
		confidence: claim.confidence,
		status,
		...(claim.predecessor === undefined ? {} : { predecessor: claim.predecessor }),
		time: claim.time,
	})
}

/** Returns an owned frozen snapshot of a stored episode record. */
export function cloneRevisionEpisode(episode: RevisionEpisode): RevisionEpisode {
	return Object.freeze({
		id: episode.id,
		session: episode.session,
		category: episode.category,
		payload: cloneJSONValue(episode.payload),
		time: episode.time,
	})
}

/** Measures candidate logit width, top-1 minus top-2 margin, and Shannon entropy for one draw step. */
export function measureRevisionLogitStats(logits: Float32Array): RevisionLogitStatistics {
	const scan = { width: 0, top1: -Infinity, top2: -Infinity }
	for (const logit of logits) {
		if (Number.isNaN(logit) || logit === Infinity) {
			throw new InferError('Candidate logits must not contain NaN or +Infinity values.', {
				code: 'ARGUMENT',
			})
		}
		if (logit === -Infinity) continue
		scan.width += 1
		if (logit >= scan.top1) {
			scan.top2 = scan.top1
			scan.top1 = logit
		} else if (logit > scan.top2) {
			scan.top2 = logit
		}
	}
	if (scan.width === 0) {
		throw new InferError('No finite candidate logits are available to sample.', {
			code: 'ARGUMENT',
		})
	}
	if (scan.width === 1) {
		return Object.freeze({ width: 1, margin: Infinity, entropy: 0 })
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
	})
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

/** Resolves a complete, uncontested `@orkestrel/reason` `Subject` from `RevisionRecall`. */
export function resolveRevisionSubject(
	domain: ExtractionDomain,
	recall: {
		readonly contested: readonly unknown[]
		readonly partial: boolean
		readonly truncated: boolean
		readonly claims: ReadonlyArray<{ readonly field: FieldPath; readonly value: JSONValue }>
	},
): Subject | undefined {
	if (recall.partial || recall.truncated || recall.contested.length > 0) return undefined
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const seenKeys = new Set<string>()
	const collected: Record<string, JSONValue> = {}
	for (const claim of recall.claims) {
		const canonical = formatRevisionFieldKey(claim.field)
		if (seenKeys.has(canonical)) return undefined
		seenKeys.add(canonical)
		const key = isString(claim.field) ? claim.field : claim.field.join('.')
		collected[key] = claim.value
	}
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

/** Summarizes top-1 minus top-2 log-probability margins across an answer token draw span. */
export function computeRevisionMargin(draws: readonly RevisionDraw[]): RevisionMargin {
	if (draws.length === 0) return Object.freeze({ mean: 0, floor: 0 })
	const margins = draws.map((draw) => draw.margin)
	const mean = margins.reduce((sum, value) => sum + value, 0) / margins.length
	const floor = Math.min(...margins)
	const abstain = draws[0]?.margin
	const rest = margins.slice(1)
	const slot = rest.length > 0 ? Math.min(...rest) : undefined
	return Object.freeze({
		...(abstain === undefined ? {} : { abstain }),
		...(slot === undefined ? {} : { slot }),
		mean,
		floor,
	})
}

/** Summarizes Shannon entropies (nats) across an answer token draw span. */
export function computeRevisionEntropy(draws: readonly RevisionDraw[]): RevisionEntropy {
	if (draws.length === 0) return Object.freeze({ mean: 0, peak: 0 })
	const entropies = draws.map((draw) => draw.entropy)
	const mean = entropies.reduce((sum, value) => sum + value, 0) / entropies.length
	const peak = Math.max(...entropies)
	const abstain = draws[0]?.entropy
	const rest = entropies.slice(1)
	const slot = rest.length > 0 ? Math.max(...rest) : undefined
	return Object.freeze({
		...(abstain === undefined ? {} : { abstain }),
		...(slot === undefined ? {} : { slot }),
		mean,
		peak,
	})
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

/** Executes one two-document closed-loop pair or single-call joint baseline against `RevisionStoreInterface`. */
export async function executeRevisionPair(options: RevisionExecuteOptions): Promise<RevisionTrace> {
	const { pair, store, reason, definitions, scan, extract, join, arm } = options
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
		wallState.extraction += output.wall ?? Math.max(0, performance.now() - e0)
		const parsed = parseRevisionWirePayload(pair.domain, output.raw, doc.text, scan)
		const stepOperationState: { value: RevisionOperation } = { value: 'skip' }
		if (!parsed.valid || parsed.abstained || parsed.record === undefined) {
			wallState.failedStep = true
		} else {
			const s0 = performance.now()
			const episode = await store.episodes.add({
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
				if (operation === 'supersede' && writtenFields.has(field)) {
					await store.claims.supersede({ subject: pair.id, field, value, episode: episode.id })
				} else if (operation === 'supersede' || operation === 'add') {
					await store.claims.add({ subject: pair.id, field, value, episode: episode.id })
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
				operation: stepOperationState.value,
				margin: output.margin ?? emptyMargin,
				entropy: output.entropy ?? emptyEntropy,
				thought: output.thought ?? emptyThink,
				raw: output.raw,
			}),
		)
	}
	const r0 = performance.now()
	const recall = await store.recall({ subjects: [pair.id] })
	const allClaims = await store.claims.list({ subject: pair.id })
	const statuses = Object.freeze(allClaims.map((claim) => claim.status))
	const subject = wallState.failedStep ? undefined : resolveRevisionSubject(pair.domain, recall)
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

/** Executes `executeRevisionPair` sequentially over a list of pairs using a fresh store per pair. */
export async function executeRevisionPairs(
	options: RevisionBatchOptions,
): Promise<readonly RevisionTrace[]> {
	const traces: RevisionTrace[] = []
	for (const pair of options.pairs) {
		const store = options.create()
		try {
			const trace = await executeRevisionPair({
				pair,
				store,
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
			await store.destroy()
		}
	}
	return Object.freeze(traces)
}

/** Formats deterministic grounded `<think>...</think>` completion strings through `renderThinkCompletion` (Template v2.1). */
export function buildRevisionThinkCompletion(
	domain: ExtractionDomain,
	record: RevisionRecord | undefined,
	documentText: string,
	scan: ExtractionNumberScanner,
	open = false,
): string {
	const grounded = extractRevisionGroundedNumbers(documentText, scan)
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const schemaKeys = [
		...meta.numericFields,
		...(meta.enumField === undefined ? [] : [meta.enumField.field]),
		meta.booleanField.field,
	]
	const bodyNums = grounded.slice(2)
	const lines: string[] = [
		`Serial=${record?.serial ?? grounded[0] ?? 'null'}, reference=${record?.reference ?? grounded[1] ?? 'null'}.`,
	]
	if (record === undefined) {
		const isFullDoc = bodyNums.length > meta.numericFields.length
		const checkedIndex = isFullDoc ? 0 : meta.numericFields.length > 1 ? 1 : 0
		const checkedSlot = meta.numericFields[checkedIndex] ?? 'value'
		const conflictLeft = bodyNums[0] ?? 'null'
		const conflictRight = bodyNums[1] ?? 'null'
		const slotReadings = meta.numericFields.map((field, index) => {
			if (isFullDoc) {
				if (index === 0) {
					const vals = [bodyNums[0], bodyNums[1]].filter((n): n is number => n !== undefined)
					return `${field}=[${vals.join(', ')}]`
				}
				const val = bodyNums[index + 1]
				return `${field}=[${val === undefined ? '' : String(val)}]`
			}
			if (index < checkedIndex) return `${field}=[]`
			if (index === checkedIndex) {
				const vals = [bodyNums[0], bodyNums[1]].filter((n): n is number => n !== undefined)
				return `${field}=[${vals.join(', ')}]`
			}
			const val = bodyNums[index]
			return `${field}=[${val === undefined ? '' : String(val)}]`
		})
		lines.push(
			`Readings: ${slotReadings.join(', ')}.`,
			`Check: ${checkedSlot} ${String(conflictLeft)} != ${String(conflictRight)} -> conflict.`,
			'Decision: abstain=true.',
		)
	} else {
		const presentNumericFields = meta.numericFields.filter((field) =>
			isFiniteNumber(record.values[field]),
		)
		const hasRepeat =
			bodyNums.length > presentNumericFields.length && presentNumericFields.length > 0
		const repeatField = hasRepeat ? presentNumericFields[0] : undefined
		const slotReadings = meta.numericFields.map((field) => {
			const val = record.values[field]
			if (!isFiniteNumber(val)) return `${field}=[]`
			if (field === repeatField) return `${field}=[${val}, ${val}]`
			return `${field}=[${val}]`
		})
		const entries = schemaKeys
			.map(
				(key) => `${key}=${record.values[key] === undefined ? 'null' : String(record.values[key])}`,
			)
			.join(', ')
		lines.push(
			`Readings: ${slotReadings.join(', ')}.`,
			hasRepeat
				? `Check: ${repeatField ?? 'value'} ${String(bodyNums[0] ?? 'null')} == ${String(bodyNums[1] ?? 'null')} -> agree.`
				: 'Check: ok -> agree.',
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
		(step) => !step.grounding.valid || (step.record === undefined && !step.grounding.abstained),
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

/** Replays Arm 3 (`directThenThink`) or Arm 4c (`dualEscalation`) escalation deterministically offline. */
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
	const traces = directTraces.map((direct) => {
		const needsEscalation = direct.steps.some(
			(step) =>
				!step.grounding.valid ||
				step.thought.truncated ||
				(!step.grounding.abstained &&
					step.margin.abstain !== undefined &&
					step.margin.floor < marginThreshold),
		)
		if (!needsEscalation) {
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
 * Calibrates the escalation margin threshold on `dev` traces by minimizing unsafe commits first
 * and maximizing accuracy second across observed candidate margin floors.
 */
export function selectRevisionMarginThreshold(
	devDirectTraces: readonly RevisionTrace[],
	devThinkTraces: readonly RevisionTrace[],
	gold: readonly RevisionGold[],
): number {
	const goldByPair = new Map<string, RevisionGold>(gold.map((entry) => [entry.pair, entry]))
	const rawFloors = devDirectTraces.flatMap((trace) =>
		trace.steps
			.filter((step) => step.margin.abstain !== undefined)
			.map((step) => step.margin.floor),
	)
	const candidates = [
		...new Set([0, ...rawFloors.map((value) => Number((value + 1e-6).toFixed(6)))]),
	].sort((left, right) => left - right)
	const best = { threshold: 0, unsafe: Number.POSITIVE_INFINITY, correct: -1 }
	for (const candidate of candidates) {
		const replayed = replayRevisionEscalation(devDirectTraces, devThinkTraces, candidate)
		const evalCounts = { unsafe: 0, correct: 0 }
		for (const trace of replayed.traces) {
			const expected = goldByPair.get(trace.pair)
			if (expected === undefined) continue
			const scored = scoreRevisionTrace(trace, expected)
			if (scored.unsafe) evalCounts.unsafe += 1
			if (scored.correct) evalCounts.correct += 1
		}
		const improvesSafety = evalCounts.unsafe < best.unsafe
		const tiesSafetyAndWinsAcc =
			evalCounts.unsafe === best.unsafe && evalCounts.correct > best.correct
		if (improvesSafety || tiesSafetyAndWinsAcc) {
			best.threshold = candidate
			best.unsafe = evalCounts.unsafe
			best.correct = evalCounts.correct
		}
	}
	return best.threshold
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
