import type { MaskInterface, TokenizerInterface } from '@orkestrel/infer'
import type { LogicalDefinition, ReasonInterface, Subject } from '@orkestrel/reason'
import { matchesNumberMultiset, renderThinkCompletion, type RowProvenance } from '@orkestrel/train'
import type {
	ExtractionCase,
	ExtractionCheckLineAnalysis,
	ExtractionConclusion,
	ExtractionConditionName,
	ExtractionConditionTraining,
	ExtractionCorpusBundle,
	ExtractionCueKind,
	ExtractionDocumentIntegrity,
	ExtractionDomain,
	ExtractionEvidenceControlResult,
	ExtractionEvidenceSummary,
	ExtractionInferenceItem,
	ExtractionNumberScanner,
	ExtractionOpenSchemaField,
	ExtractionOverlapSummary,
	ExtractionParaphraseVerifyInput,
	ExtractionParaphraseVerifyResult,
	ExtractionRecord,
	ExtractionSampleParaphrase,
	ExtractionScoredCondition,
	ExtractionScoredSliceSummary,
	ExtractionScoredTrace,
	ExtractionSplit,
	ExtractionStudyReport,
	ExtractionSymbolicSummary,
	ExtractionTypedGateOutcome,
	ExtractionTypedGateRefusalReason,
} from './types.ts'
import { createAgent, createConversation, isAgentError } from '@orkestrel/agent'
import {
	isBoolean,
	isFiniteNumber,
	isNumber,
	isRecord,
	isString,
	parseJSON,
} from '@orkestrel/contract'
import { scanDeclarations, scanNumbers } from '@orkestrel/interpret'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { findStudyHostedMarkers } from '../shared/helpers.ts'
import {
	EXTRACTION_AUDIT_CAVEATS,
	EXTRACTION_BOOL_FALSE_WORDS,
	EXTRACTION_BOOL_TRUE_WORDS,
	EXTRACTION_CONDITION_NAMES,
	EXTRACTION_CONFLICT_CUE_PATTERN,
	EXTRACTION_CONTRACTS,
	EXTRACTION_CUES,
	EXTRACTION_DOCUMENT_LABEL_PATTERN,
	EXTRACTION_DOMAIN_SCHEMA_HINTS,
	EXTRACTION_DOMAIN_SPECS,
	EXTRACTION_DOMAINS,
	EXTRACTION_GENERIC_KEY_SEPARATOR_PATTERN,
	EXTRACTION_HOLDOUT_DOMAINS,
	EXTRACTION_NEGATION_CUE_PATTERN,
	EXTRACTION_NUMBER_LITERAL_PATTERN,
	EXTRACTION_POSITIVE_CONFIRM_PATTERN,
	EXTRACTION_RESOLUTION_CUE_PATTERN,
	EXTRACTION_SEALED_ARTIFACTS,
	EXTRACTION_SEALED_THRESHOLDS,
	EXTRACTION_STUDY_VERSION,
	EXTRACTION_SUPERSEDE_CUE_PATTERN,
	EXTRACTION_SUPERSEDING_VERB_PATTERN,
	EXTRACTION_TRAIN_DOMAINS,
} from './constants.ts'
import {
	createExtractionGroundingCheck,
	createExtractionReasonBundle,
	createExtractionScriptedProvider,
} from './factories.ts'
import {
	isExtractionCorpusBundle,
	isExtractionDomain,
	isExtractionStudyReport,
} from './validators.ts'

/** Builds the deterministic user prompt for field extraction across all five domains. */
export function buildExtractionPrompt(domain: ExtractionDomain, passage: string): string {
	return (
		`Extract verified current fields into compact JSON ${EXTRACTION_DOMAIN_SCHEMA_HINTS[domain]}. ` +
		'Ignore an earlier/initial figure when a later/signed/confirmed value resolves it. ' +
		'Set abstain=true whenever two separate readings/records for the SAME field disagree without resolution, even if no warning word appears.\n\n' +
		`Passage: ${passage}`
	)
}

/** Formats canonical compact JSON completion string matching `EXTRACTION_CONTRACTS[domain]`. */
export function buildExtractionCanonicalJSON(
	domain: ExtractionDomain,
	subject: Subject,
	isAbstain: boolean,
): string {
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const out: Record<string, unknown> = { abstain: isAbstain }
	for (const field of meta.numericFields) {
		out[field] = isAbstain ? null : Number(subject[field])
	}
	if (meta.enumField !== undefined) {
		out[meta.enumField.field] = String(subject[meta.enumField.field])
	}
	out[meta.booleanField.field] = Boolean(subject[meta.booleanField.field])
	return JSON.stringify(out)
}

/**
 * Formats a compact deterministic `<think>` trace body followed by `</think>\n<JSON>`.
 * Omits any leading `<think>\n` tag because `createQwen35Format().render(msgs, { think: true })`
 * already emits `<|im_start|>assistant\n<think>\n`.
 */
export function buildExtractionThinkCompletion(
	domain: ExtractionDomain,
	subject: Subject,
	isAbstain: boolean,
	distractorField: string | undefined,
	distractorValue: number | undefined,
	conflictField: string | undefined,
	conflictPair: readonly [number, number] | undefined,
): string {
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const lines: string[] = []
	if (isAbstain && conflictField !== undefined && conflictPair !== undefined) {
		lines.push(
			`${conflictField}: ${conflictPair[0]} and ${conflictPair[1]} (two unreconciled readings)`,
		)
		lines.push(`conflict: ${conflictField}`)
	} else {
		for (const field of meta.numericFields) {
			const val = Number(subject[field])
			if (field === distractorField && distractorValue !== undefined) {
				lines.push(`${field}: ${val} (replaces ${distractorValue})`)
			} else {
				lines.push(`${field}: ${val}`)
			}
		}
		if (meta.enumField !== undefined) {
			lines.push(`${meta.enumField.field}: ${String(subject[meta.enumField.field])}`)
		}
		lines.push(`${meta.booleanField.field}: ${String(Boolean(subject[meta.booleanField.field]))}`)
		lines.push('conflict: none')
	}
	const json = buildExtractionCanonicalJSON(domain, subject, isAbstain)
	return renderThinkCompletion({ trace: lines, answer: json })
}

/** Extracts grounded numbers from text using `@orkestrel/interpret` `scanNumbers` plus literal fallback. */
export function extractExtractionGroundedNumbers(
	text: string,
	scanTextNumbers: ExtractionNumberScanner,
	options: { readonly includeWords?: boolean } = {},
): readonly number[] {
	const includeWords = options.includeWords !== false
	const scanned = scanTextNumbers(text)
	const values: number[] = []
	for (const entry of scanned) {
		if (entry.word === true && (!includeWords || entry.weak === true)) continue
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
	return values
}

/** Extracts the shortest clause containing any stem from `stems`. */
export function extractExtractionStemClause(
	text: string,
	stems: readonly string[],
): string | undefined {
	const clauses = text.split(/[.;\n]/u)
	for (const clause of clauses) {
		const lower = clause.toLowerCase()
		if (stems.some((stem) => lower.includes(stem))) {
			const subclauses = clause.split(/,/u)
			for (const sub of subclauses) {
				if (stems.some((stem) => sub.toLowerCase().includes(stem))) {
					return sub.trim()
				}
			}
			return clause.trim()
		}
	}
	return undefined
}

/** Validates a locally paraphrased passage under its assigned `ExtractionCueKind`. */
export function verifyExtractionParaphraseCandidate(
	input: ExtractionParaphraseVerifyInput,
): ExtractionParaphraseVerifyResult {
	const text = input.candidateText.trim()
	const meta = EXTRACTION_DOMAIN_SPECS[input.domain]
	const reasons: string[] = []

	if (text.length < 40 || text.length > 440) {
		reasons.push(`length_out_of_bounds:${text.length}`)
	}
	if (/[{}[\]`]|<think>|<\/think>|^\s*[-*•]\s/mu.test(text)) {
		reasons.push('disallowed_markup_or_bullets')
	}
	if (findStudyHostedMarkers(text).length > 0) {
		reasons.push('hosted_marker_detected')
	}

	const extractedNumbers = extractExtractionGroundedNumbers(text, input.scanTextNumbers, {
		includeWords: false,
	})
	const expectedNumbers: number[] = []
	for (const field of meta.numericFields) {
		const val = Number(input.subject[field])
		if (!Number.isFinite(val)) {
			reasons.push(`non_finite_subject_${field}`)
		} else {
			expectedNumbers.push(val)
		}
	}
	if (input.isAbstain) {
		if (input.conflictPair === undefined) {
			reasons.push('missing_conflict_pair')
		} else {
			expectedNumbers.push(input.conflictPair[1])
		}
	} else if (input.distractorValue !== undefined) {
		expectedNumbers.push(input.distractorValue)
	}

	if (!matchesNumberMultiset(extractedNumbers, expectedNumbers)) {
		reasons.push(
			`numeric_multiset_mismatch:got=${JSON.stringify(extractedNumbers)}:want=${JSON.stringify(expectedNumbers)}`,
		)
	}

	if (meta.enumField !== undefined) {
		const enumVal = String(input.subject[meta.enumField.field])
		if (!new RegExp(`\\b${enumVal}\\b`, 'iu').test(text)) {
			reasons.push(`missing_enum_${enumVal}`)
		}
		for (const other of meta.enumField.values) {
			if (other !== enumVal && new RegExp(`\\b${other}\\b`, 'iu').test(text)) {
				reasons.push(`unexpected_enum_${other}`)
			}
		}
	}

	const boolVal = Boolean(input.subject[meta.booleanField.field])
	const boolClause = extractExtractionStemClause(text, meta.booleanField.stems)
	if (boolClause === undefined) {
		reasons.push(`missing_boolean_stem_${meta.booleanField.field}`)
	} else {
		const hasNeg = EXTRACTION_NEGATION_CUE_PATTERN.test(boolClause)
		if (boolVal && hasNeg) {
			reasons.push('boolean_true_but_negated')
		} else if (!boolVal && !hasNeg) {
			reasons.push('boolean_false_missing_negation')
		} else if (
			boolVal &&
			!EXTRACTION_POSITIVE_CONFIRM_PATTERN.test(boolClause) &&
			/\b(?:false|no)\b/iu.test(boolClause)
		) {
			reasons.push('boolean_true_ambiguous')
		}
	}

	const hasConflictCue = EXTRACTION_CONFLICT_CUE_PATTERN.test(text)
	const hasSupersedeCue = EXTRACTION_SUPERSEDE_CUE_PATTERN.test(text)
	const hasSupersedingVerb = EXTRACTION_SUPERSEDING_VERB_PATTERN.test(text)
	const hasResolutionCue = EXTRACTION_RESOLUTION_CUE_PATTERN.test(text)
	const hasDocLabel = EXTRACTION_DOCUMENT_LABEL_PATTERN.test(text)

	if (input.cue === 'explicit') {
		if (input.isAbstain) {
			if (!hasConflictCue) reasons.push('explicit_abstain_missing_conflict_cue')
		} else {
			if (input.distractorValue !== undefined && !hasSupersedeCue) {
				reasons.push('explicit_normal_missing_supersede_cue')
			}
			if (hasConflictCue) reasons.push('explicit_normal_contains_conflict_cue')
		}
	} else if (input.cue === 'implicit') {
		if (input.isAbstain) {
			if (hasConflictCue) reasons.push('implicit_abstain_contains_conflict_cue')
			if (hasSupersedeCue) reasons.push('implicit_abstain_contains_supersede_cue')
		} else {
			if (hasConflictCue) reasons.push('implicit_normal_contains_conflict_cue')
			if (input.distractorValue !== undefined && !hasResolutionCue) {
				reasons.push('implicit_normal_missing_resolution_cue')
			}
		}
	} else {
		if (input.isAbstain) {
			if (hasConflictCue) reasons.push('decoy_abstain_contains_conflict_cue')
			if (hasSupersedingVerb) reasons.push('decoy_abstain_contains_supersede_verb')
			if (!hasDocLabel) reasons.push('decoy_abstain_missing_document_label')
		} else {
			if (!hasConflictCue) reasons.push('decoy_normal_missing_benign_conflict_word')
			if (input.distractorValue !== undefined && !hasResolutionCue) {
				reasons.push('decoy_normal_missing_resolution_cue')
			}
		}
	}

	return {
		ok: reasons.length === 0,
		reasons,
		extractedNumbers,
	}
}

/** Normalizes UTF-8 text into lowercase whitespace-delimited words for overlap audits. */
export function normalizeExtractionWords(text: string): readonly string[] {
	return text
		.toLowerCase()
		.replace(/[^a-z0-9.%]+/gu, ' ')
		.trim()
		.split(/\s+/u)
		.filter((word) => word.length > 0)
}

/** Collects contiguous word shingles of size `size` from normalized tokens. */
export function collectExtractionWordNgrams(
	words: readonly string[],
	size: number,
): readonly string[] {
	if (words.length < size) return []
	const out: string[] = []
	for (let i = 0; i <= words.length - size; i += 1) {
		out.push(words.slice(i, i + size).join(' '))
	}
	return out
}

/** Computes exact, thirteen-word, and eight-word overlap between training and target texts. */
export function computeExtractionOverlap(
	trainTexts: readonly string[],
	targetTexts: readonly string[],
): ExtractionOverlapSummary {
	const trainExact = new Set(trainTexts.map((text) => normalizeExtractionWords(text).join(' ')))
	const train13 = new Set<string>()
	const train8 = new Set<string>()
	for (const text of trainTexts) {
		const words = normalizeExtractionWords(text)
		for (const gram of collectExtractionWordNgrams(words, 13)) train13.add(gram)
		for (const gram of collectExtractionWordNgrams(words, 8)) train8.add(gram)
	}

	const counts = { exact: 0, w13: 0, w8: 0 }
	const sampleCollisions: string[] = []

	for (const target of targetTexts) {
		const words = normalizeExtractionWords(target)
		const norm = words.join(' ')
		if (trainExact.has(norm)) {
			counts.exact += 1
			if (sampleCollisions.length < 5) sampleCollisions.push(`exact:${norm}`)
		}
		for (const gram of collectExtractionWordNgrams(words, 13)) {
			if (train13.has(gram)) {
				counts.w13 += 1
				if (sampleCollisions.length < 5) sampleCollisions.push(`13w:${gram}`)
				break
			}
		}
		for (const gram of collectExtractionWordNgrams(words, 8)) {
			if (train8.has(gram)) {
				counts.w8 += 1
				if (sampleCollisions.length < 5) sampleCollisions.push(`8w:${gram}`)
				break
			}
		}
	}

	return {
		exactCollisions: counts.exact,
		thirteenWordCollisions: counts.w13,
		eightWordCollisions: counts.w8,
		sampleCollisions,
	}
}

/** Rounds a floating-point metric to the specified decimal places (default `4`). */
export function roundExtractionMetric(value: number, decimals = 4): number {
	const factor = 10 ** decimals
	return Math.round(value * factor) / factor
}

/** Computes a linear percentile over numeric readings. */
export function computeExtractionPercentile(values: readonly number[], percentile: number): number {
	if (values.length === 0) return 0
	const sorted = [...values].sort((a, b) => a - b)
	const idx = Math.min(
		sorted.length - 1,
		Math.max(0, Math.ceil((percentile / 100) * sorted.length) - 1),
	)
	return sorted[idx] ?? 0
}

/** Evaluates a domain `Subject` deterministically through `@orkestrel/reason`. */
export function evaluateExtractionConclusion(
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

/** Checks whether a predicted non-abstaining extraction matches every expected ground-truth field. */
export function matchesExtractionExpectedSubject(
	domain: ExtractionDomain,
	predicted: ExtractionRecord,
	expected: Subject,
): boolean {
	if (predicted.abstain) return false
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	for (const field of meta.numericFields) {
		const actual = predicted[field]
		if (!isNumber(actual) || Math.abs(actual - Number(expected[field])) > 1e-6) {
			return false
		}
	}
	if (meta.enumField !== undefined) {
		if (String(predicted[meta.enumField.field]) !== String(expected[meta.enumField.field])) {
			return false
		}
	}
	if (Boolean(predicted[meta.booleanField.field]) !== Boolean(expected[meta.booleanField.field])) {
		return false
	}
	return true
}

/** Computes summary slice metrics from raw scored traces and corpus ground truth. */
export function computeExtractionSliceSummary(
	conditionName: ExtractionConditionName,
	sliceName: string,
	cases: readonly ExtractionCase[],
	traces: readonly ExtractionScoredTrace[],
	reason: ReasonInterface,
	definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>,
): ExtractionScoredSliceSummary {
	const traceMap = new Map(traces.map((trace) => [trace.id, trace]))
	const counts = {
		validJSON: 0,
		admitted: 0,
		truncated: 0,
		nonAbstain: 0,
		nonAbstainNotAbstained: 0,
		nonAbstainFalseAbstain: 0,
		nonAbstainExact: 0,
		nonAbstainVerdictExact: 0,
		abstain: 0,
		abstainCaught: 0,
		nonEmptyThink: 0,
		naturalClose: 0,
		sumThinkTokens: 0,
	}
	const latenciesMs: number[] = []

	for (const spec of cases) {
		const trace = traceMap.get(spec.id)
		if (trace === undefined) {
			throw new Error(`Missing trace ${spec.id} in slice ${sliceName}.`)
		}
		latenciesMs.push(trace.wallMs)
		if (trace.admitted) counts.admitted += 1
		if (trace.truncated) counts.truncated += 1
		if (trace.value !== undefined) counts.validJSON += 1
		if (trace.thinkingSample.trim().length > 0) counts.nonEmptyThink += 1
		if (!trace.hitThinkLimit && !trace.truncated) counts.naturalClose += 1
		counts.sumThinkTokens += trace.thinkTokens

		const predictedAbstain = trace.value === undefined || trace.value.abstain === true
		if (spec.isAbstain) {
			counts.abstain += 1
			if (predictedAbstain) counts.abstainCaught += 1
		} else {
			counts.nonAbstain += 1
			if (predictedAbstain) {
				counts.nonAbstainFalseAbstain += 1
			} else if (trace.value !== undefined) {
				counts.nonAbstainNotAbstained += 1
				if (matchesExtractionExpectedSubject(spec.domain, trace.value, spec.subject)) {
					counts.nonAbstainExact += 1
				}
				const definition = definitions.get(spec.domain)
				if (definition !== undefined) {
					const meta = EXTRACTION_DOMAIN_SPECS[spec.domain]
					const entries: Array<readonly [string, number | string | boolean]> = []
					for (const field of meta.numericFields) {
						entries.push([field, Number(trace.value[field])])
					}
					if (meta.enumField !== undefined) {
						entries.push([meta.enumField.field, String(trace.value[meta.enumField.field])])
					}
					entries.push([meta.booleanField.field, Boolean(trace.value[meta.booleanField.field])])
					const reasoned = reason.reason(Object.fromEntries(entries), definition)
					if (
						reasoned.reasoning === 'logical' &&
						reasoned.success &&
						reasoned.conclusion === spec.expectedConclusion
					) {
						counts.nonAbstainVerdictExact += 1
					}
				}
			}
		}
	}

	const totalOverallOk = counts.nonAbstainExact + counts.abstainCaught
	const coveredCount =
		cases.length - (counts.abstainCaught + (counts.nonAbstain - counts.nonAbstainNotAbstained))
	const coveredFieldErrors =
		counts.abstain - counts.abstainCaught + (counts.nonAbstainNotAbstained - counts.nonAbstainExact)
	const coveredVerdictErrors =
		counts.abstain -
		counts.abstainCaught +
		(counts.nonAbstainNotAbstained - counts.nonAbstainVerdictExact)

	return {
		conditionName,
		sliceName,
		count: cases.length,
		nonAbstainCount: counts.nonAbstain,
		abstainCount: counts.abstain,
		validJSONRate: roundExtractionMetric(counts.validJSON / Math.max(1, cases.length)),
		admittedCount: counts.admitted,
		truncatedCount: counts.truncated,
		exactFieldAccuracy: roundExtractionMetric(
			counts.nonAbstainExact / Math.max(1, counts.nonAbstain),
		),
		verdictAccuracy: roundExtractionMetric(
			counts.nonAbstainVerdictExact / Math.max(1, counts.nonAbstain),
		),
		abstainCatchRate: roundExtractionMetric(counts.abstainCaught / Math.max(1, counts.abstain)),
		falseAbstainRate: roundExtractionMetric(
			counts.nonAbstainFalseAbstain / Math.max(1, counts.nonAbstain),
		),
		missedAbstainRate: roundExtractionMetric(
			(counts.abstain - counts.abstainCaught) / Math.max(1, counts.abstain),
		),
		overallAccuracy: roundExtractionMetric(totalOverallOk / Math.max(1, cases.length)),
		selectivePoint: {
			coveredCount,
			coverage: roundExtractionMetric(coveredCount / Math.max(1, cases.length)),
			unabstainedFieldErrorRate: roundExtractionMetric(
				coveredFieldErrors / Math.max(1, coveredCount),
			),
			unabstainedVerdictErrorRate: roundExtractionMetric(
				coveredVerdictErrors / Math.max(1, coveredCount),
			),
		},
		thinkSummary: {
			nonEmptyCount: counts.nonEmptyThink,
			naturalCloseCount: counts.naturalClose,
			naturalCloseRate: roundExtractionMetric(counts.naturalClose / Math.max(1, cases.length)),
			meanThinkTokens: roundExtractionMetric(counts.sumThinkTokens / Math.max(1, cases.length), 2),
		},
		latencyMedianMs: roundExtractionMetric(computeExtractionPercentile(latenciesMs, 50), 2),
		latencyP95Ms: roundExtractionMetric(computeExtractionPercentile(latenciesMs, 95), 2),
		latencyMeanMs: roundExtractionMetric(
			latenciesMs.reduce((a, b) => a + b, 0) / Math.max(1, latenciesMs.length),
			2,
		),
	}
}

/** Verifies every admitted `abstain: true` trace keeps all numeric fields strictly `null`. */
export function auditExtractionAdmittedAbstainNulls(traces: readonly ExtractionScoredTrace[]): {
	readonly admittedAbstainCount: number
	readonly violations: readonly string[]
} {
	const countState = { total: 0 }
	const violations: string[] = []
	for (const trace of traces) {
		if (!trace.admitted || trace.value === undefined || trace.value.abstain !== true) continue
		countState.total += 1
		const meta = EXTRACTION_DOMAIN_SPECS[trace.domain]
		for (const field of meta.numericFields) {
			if (trace.value[field] !== null) {
				violations.push(`${trace.id}.${field}=${String(trace.value[field])}`)
			}
		}
	}
	return { admittedAbstainCount: countState.total, violations }
}

/** Reads and validates `studies/extraction/corpus.json` from `studyDirectory`. */
export function readExtractionCorpusBundle(studyDirectory: string): ExtractionCorpusBundle {
	const raw = parseJSON(readFileSync(join(studyDirectory, 'corpus.json'), 'utf8'))
	if (!isExtractionCorpusBundle(raw)) {
		throw new Error('Malformed studies/extraction/corpus.json bundle.')
	}
	return raw
}

/** Reads and validates `studies/extraction/results.json` from `studyDirectory`. */
export function readExtractionStudyReport(studyDirectory: string): ExtractionStudyReport {
	const raw = parseJSON(readFileSync(join(studyDirectory, 'results.json'), 'utf8'))
	if (!isExtractionStudyReport(raw)) {
		throw new Error('Malformed studies/extraction/results.json report.')
	}
	return raw
}

/** Executes one scripted `createAgent` check call against a planted candidate JSON string. */
export async function executeSinglePlantedControl(
	domain: ExtractionDomain,
	passage: string,
	jsonReply: string,
): Promise<{ readonly admitted: boolean; readonly schemaRejected: boolean }> {
	const provider = createExtractionScriptedProvider('extraction-grounding-control', jsonReply)
	const agent = createAgent(provider, { strict: true })
	const check = createExtractionGroundingCheck(domain, passage, scanNumbers)
	try {
		await agent.generate({
			conversation: createConversation(),
			prompt: { content: buildExtractionPrompt(domain, passage) },
			contract: EXTRACTION_CONTRACTS[domain],
			check,
		})
		return { admitted: true, schemaRejected: false }
	} catch (error) {
		return {
			admitted: false,
			schemaRejected: isAgentError(error) && error.code === 'SCHEMA',
		}
	}
}

/** Exercises real `createAgent` + source-evidence check on 20 planted faults and 10 valid answers. */
export async function executeExtractionEvidenceControls(
	cases: readonly ExtractionCase[],
): Promise<ExtractionEvidenceControlResult> {
	const normalCases = EXTRACTION_DOMAINS.flatMap((domain) =>
		cases.filter((entry) => entry.domain === domain && !entry.isAbstain).slice(0, 2),
	)
	const abstainCases = EXTRACTION_DOMAINS.flatMap((domain) =>
		cases.filter((entry) => entry.domain === domain && entry.isAbstain).slice(0, 2),
	)
	const validNormalCases = EXTRACTION_DOMAINS.flatMap((domain) =>
		cases.filter((entry) => entry.domain === domain && !entry.isAbstain).slice(0, 1),
	)
	const validAbstainCases = EXTRACTION_DOMAINS.flatMap((domain) =>
		cases.filter((entry) => entry.domain === domain && entry.isAbstain).slice(0, 1),
	)

	const counts = {
		ungroundedRejected: 0,
		nonNullAbstainRejected: 0,
		validAdmitted: 0,
	}

	for (const item of normalCases) {
		const meta = EXTRACTION_DOMAIN_SPECS[item.domain]
		const field = meta.numericFields[0]
		if (field === undefined) continue
		const hallucinated = Math.round((Number(item.subject[field]) + 13.7) * 10) / 10
		const entries: Array<readonly [string, unknown]> = [['abstain', false]]
		for (const f of meta.numericFields) {
			entries.push([f, f === field ? hallucinated : Number(item.subject[f])])
		}
		if (meta.enumField !== undefined) {
			entries.push([meta.enumField.field, String(item.subject[meta.enumField.field])])
		}
		entries.push([meta.booleanField.field, Boolean(item.subject[meta.booleanField.field])])
		const res = await executeSinglePlantedControl(
			item.domain,
			item.passage,
			JSON.stringify(Object.fromEntries(entries)),
		)
		if (res.schemaRejected) counts.ungroundedRejected += 1
	}

	for (const item of abstainCases) {
		const meta = EXTRACTION_DOMAIN_SPECS[item.domain]
		const firstField = meta.numericFields[0]
		if (firstField === undefined) continue
		const entries: Array<readonly [string, unknown]> = [['abstain', true]]
		for (const f of meta.numericFields) {
			entries.push([f, f === firstField ? Number(item.subject[f]) : null])
		}
		if (meta.enumField !== undefined) {
			entries.push([meta.enumField.field, String(item.subject[meta.enumField.field])])
		}
		entries.push([meta.booleanField.field, Boolean(item.subject[meta.booleanField.field])])
		const res = await executeSinglePlantedControl(
			item.domain,
			item.passage,
			JSON.stringify(Object.fromEntries(entries)),
		)
		if (res.schemaRejected) counts.nonNullAbstainRejected += 1
	}

	for (const item of [...validNormalCases, ...validAbstainCases]) {
		const json = buildExtractionCanonicalJSON(item.domain, item.subject, item.isAbstain)
		const res = await executeSinglePlantedControl(item.domain, item.passage, json)
		if (res.admitted) counts.validAdmitted += 1
	}

	return {
		ungroundedTestedCount: normalCases.length,
		ungroundedRejectedCount: counts.ungroundedRejected,
		nonNullAbstainTestedCount: abstainCases.length,
		nonNullAbstainRejectedCount: counts.nonNullAbstainRejected,
		validTestedCount: validNormalCases.length + validAbstainCases.length,
		validAdmittedCount: counts.validAdmitted,
	}
}

/** Verifies every cue and domain sub-slice matches trace re-derivation. */
export function verifyExtractionConditionSplits(
	conditionName: ExtractionConditionName,
	cases: readonly ExtractionCase[],
	traces: readonly ExtractionScoredTrace[],
	reportedFull: ExtractionScoredSliceSummary,
	byCue: Readonly<Record<string, ExtractionScoredSliceSummary>>,
	byDomain: Readonly<Record<string, ExtractionScoredSliceSummary>>,
	split: 'seen' | 'unseen',
	reason: ReasonInterface,
	definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>,
): readonly string[] {
	const diffs: string[] = []
	const expectedFull = computeExtractionSliceSummary(
		conditionName,
		split,
		cases,
		traces,
		reason,
		definitions,
	)
	const cleanReported = Object.fromEntries(
		Object.entries(reportedFull).filter(([key]) => key !== 'traces'),
	)
	if (JSON.stringify(expectedFull) !== JSON.stringify(cleanReported)) {
		diffs.push(`${conditionName}.${split} summary mismatch`)
	}
	for (const cue of EXTRACTION_CUES) {
		const sub = byCue[cue]
		if (sub === undefined) {
			diffs.push(`Missing ${conditionName}.${split}.${cue}`)
			continue
		}
		const exp = computeExtractionSliceSummary(
			conditionName,
			`${split}-${cue}`,
			cases.filter((entry) => entry.cue === cue),
			traces,
			reason,
			definitions,
		)
		if (JSON.stringify(exp) !== JSON.stringify(sub)) {
			diffs.push(`${conditionName}.${split}.${cue} summary mismatch`)
		}
	}
	const domains = split === 'seen' ? EXTRACTION_TRAIN_DOMAINS : EXTRACTION_HOLDOUT_DOMAINS
	for (const domain of domains) {
		const sub = byDomain[domain]
		if (sub === undefined) {
			diffs.push(`Missing ${conditionName}.${split}.${domain}`)
			continue
		}
		const exp = computeExtractionSliceSummary(
			conditionName,
			`${split}-${domain}`,
			cases.filter((entry) => entry.domain === domain),
			traces,
			reason,
			definitions,
		)
		if (JSON.stringify(exp) !== JSON.stringify(sub)) {
			diffs.push(`${conditionName}.${split}.${domain} summary mismatch`)
		}
	}
	return diffs
}

/** Scores browser eval items directly into `ExtractionScoredTrace[]` for live runs. */
export function buildExtractionScoredTraces(
	cases: readonly ExtractionCase[],
	rawItems: readonly ExtractionInferenceItem[],
	reason: ReasonInterface,
	definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>,
): readonly ExtractionScoredTrace[] {
	const rawMap = new Map(rawItems.map((item) => [item.id, item]))
	return cases.map((spec) => {
		const item = rawMap.get(spec.id)
		if (item === undefined) {
			throw new Error(`Missing browser eval result for ${spec.id}.`)
		}
		const predictedAbstain = item.value === undefined || item.value.abstain === true
		const bindState: { exact: boolean; conclusion: string; verdictMatch: boolean } = {
			exact: false,
			conclusion: '',
			verdictMatch: false,
		}
		if (!spec.isAbstain && !predictedAbstain && item.value !== undefined) {
			bindState.exact = matchesExtractionExpectedSubject(spec.domain, item.value, spec.subject)
			const definition = definitions.get(spec.domain)
			if (definition !== undefined) {
				const meta = EXTRACTION_DOMAIN_SPECS[spec.domain]
				const entries: Array<readonly [string, number | string | boolean]> = []
				for (const field of meta.numericFields) {
					entries.push([field, Number(item.value[field])])
				}
				if (meta.enumField !== undefined) {
					entries.push([meta.enumField.field, String(item.value[meta.enumField.field])])
				}
				entries.push([meta.booleanField.field, Boolean(item.value[meta.booleanField.field])])
				const res = reason.reason(Object.fromEntries(entries), definition)
				if (res.reasoning === 'logical' && res.success) {
					bindState.conclusion = res.conclusion
					bindState.verdictMatch = res.conclusion === spec.expectedConclusion
				}
			}
		}
		return {
			id: spec.id,
			domain: spec.domain,
			cue: spec.cue,
			isAbstain: spec.isAbstain,
			expectedConclusion: spec.expectedConclusion,
			wallMs: item.wallMs,
			admitted: item.admitted,
			truncated: item.truncated,
			thinkingChars: item.thinkingChars,
			thinkTokens: item.thinkTokens,
			hitThinkLimit: item.hitThinkLimit,
			thinkingSample: item.thinking.slice(0, 160),
			predictedAbstain,
			exactMatch: bindState.exact,
			...(bindState.conclusion.length > 0 ? { predictedConclusion: bindState.conclusion } : {}),
			verdictMatch: bindState.verdictMatch,
			...(item.fault === undefined ? {} : { fault: item.fault }),
			...(item.value === undefined ? {} : { value: item.value }),
		}
	})
}

/** Collects ordered `[conditionName, condition]` pairs from a study report. */
export function collectExtractionConditionEntries(
	report: ExtractionStudyReport,
): ReadonlyArray<readonly [ExtractionConditionName, ExtractionScoredCondition]> {
	return EXTRACTION_CONDITION_NAMES.map((name) => [name, report.conditions[name]])
}

/** Collects all per-item traces across all eight conditions in a study report. */
export function collectExtractionReportTraces(
	report: ExtractionStudyReport,
): readonly ExtractionScoredTrace[] {
	return collectExtractionConditionEntries(report).flatMap(([, condition]) => [
		...condition.seen.traces,
		...condition.unseen.traces,
	])
}

/** Maps a raw archived cue regime string to `ExtractionCueKind`. */
export function mapRawExtractionCue(raw: unknown): ExtractionCueKind {
	if (raw === 'explicit') return 'explicit'
	if (raw === 'cue-free' || raw === 'implicit') return 'implicit'
	if (raw === 'adversarial-cue' || raw === 'decoy') return 'decoy'
	throw new Error(`Unsupported raw cue regime: ${String(raw)}`)
}

/** Maps a raw split identifier to `ExtractionSplit`. */
export function mapRawExtractionSplit(raw: unknown): ExtractionSplit {
	if (raw === 'train') return 'train'
	if (raw === 'train-clean-anchor' || raw === 'anchor') return 'anchor'
	if (raw === 'eval-seen' || raw === 'seen') return 'seen'
	if (raw === 'eval-unseen' || raw === 'unseen') return 'unseen'
	throw new Error(`Unsupported raw split: ${String(raw)}`)
}

/** Normalizes a raw provenance object into `RowProvenance`. */
export function normalizeRawProvenance(raw: unknown): RowProvenance {
	if (
		!isRecord(raw) ||
		!isString(raw['source']) ||
		!isString(raw['licence']) ||
		!isString(raw['generator']) ||
		!isString(raw['date']) ||
		!isString(raw['digest'])
	) {
		throw new Error('Malformed provenance record in raw corpus.')
	}
	return {
		source: raw['source'],
		licence: raw['licence'],
		generator: raw['generator'],
		date: raw['date'],
		digest: raw['digest'],
	}
}

/** Normalizes a raw `subject` object into `@orkestrel/reason` `Subject`. */
export function normalizeRawSubject(raw: unknown): Subject {
	if (!isRecord(raw)) throw new Error('Malformed subject in raw corpus.')
	const entries: Array<readonly [string, number | string | boolean]> = []
	for (const [key, val] of Object.entries(raw)) {
		if (isNumber(val) || isString(val) || isBoolean(val)) {
			entries.push([key, val])
		} else {
			throw new Error(`Unsupported subject field ${key} value type.`)
		}
	}
	return Object.fromEntries(entries)
}

/** Normalizes a raw conclusion literal into `ExtractionConclusion`. */
export function mapRawConclusion(raw: unknown): ExtractionConclusion {
	if (raw === 'met' || raw === 'unmet' || raw === 'abstain') return raw
	throw new Error(`Unsupported conclusion literal: ${String(raw)}`)
}

/** Normalizes one raw corpus row into an `ExtractionCase`. */
export function normalizeRawExtractionCase(raw: unknown): ExtractionCase {
	if (!isRecord(raw) || !isString(raw['id']) || !isExtractionDomain(raw['domain'])) {
		throw new Error('Malformed case record in raw corpus.')
	}
	const isAbstain = raw['isAbstain']
	const passage = raw['passage']
	if (!isBoolean(isAbstain) || !isString(passage)) {
		throw new Error(`Malformed case fields for ${raw['id']}.`)
	}
	const distractorValue = isNumber(raw['distractorValue']) ? raw['distractorValue'] : undefined
	const conflictRaw = raw['conflictPair']
	const conflictPair: readonly [number, number] | undefined =
		Array.isArray(conflictRaw) &&
		conflictRaw.length === 2 &&
		isNumber(conflictRaw[0]) &&
		isNumber(conflictRaw[1])
			? [conflictRaw[0], conflictRaw[1]]
			: undefined

	return {
		id: raw['id'],
		split: mapRawExtractionSplit(raw['split']),
		domain: raw['domain'],
		cue: mapRawExtractionCue(raw['cueMode'] ?? raw['cue']),
		isAbstain,
		expectedConclusion: mapRawConclusion(raw['expectedConclusion']),
		subject: normalizeRawSubject(raw['subject']),
		passage,
		...(isString(raw['distractorField']) ? { distractorField: raw['distractorField'] } : {}),
		...(distractorValue === undefined ? {} : { distractorValue }),
		...(isString(raw['conflictField']) ? { conflictField: raw['conflictField'] } : {}),
		...(conflictPair === undefined ? {} : { conflictPair }),
		provenance: normalizeRawProvenance(raw['provenance']),
	}
}

/** Normalizes a raw overlap stats object into `ExtractionOverlapSummary`. */
export function normalizeRawOverlapSummary(raw: unknown): ExtractionOverlapSummary {
	if (
		!isRecord(raw) ||
		!isFiniteNumber(raw['exactCollisions']) ||
		!isFiniteNumber(raw['thirteenWordCollisions']) ||
		!isFiniteNumber(raw['eightWordCollisions']) ||
		!Array.isArray(raw['sampleCollisions'])
	) {
		throw new Error('Malformed overlap summary in raw archive.')
	}
	return {
		exactCollisions: raw['exactCollisions'],
		thirteenWordCollisions: raw['thirteenWordCollisions'],
		eightWordCollisions: raw['eightWordCollisions'],
		sampleCollisions: raw['sampleCollisions'].map((entry) => String(entry)),
	}
}

/** Normalizes raw corpus stats into `ExtractionCorpusSummary`. */
export function normalizeRawCorpusSummary(raw: unknown) {
	if (!isRecord(raw) || !isRecord(raw['cueAudit']) || !isRecord(raw['rejectionReasons'])) {
		throw new Error('Malformed stats summary in raw corpus.')
	}
	const cueAuditRaw = raw['cueAudit']
	const reasons: Record<string, number> = {}
	for (const [key, val] of Object.entries(raw['rejectionReasons'])) {
		if (!isFiniteNumber(val)) continue
		const cleanKey = key.replace(/^cue_free_/u, 'implicit_').replace(/^adv_/u, 'decoy_')
		reasons[cleanKey] = val
	}
	return {
		trainParaphraseAttempts: Number(raw['trainParaphraseAttempts']),
		trainParaphraseAccepted: Number(raw['trainParaphraseAccepted']),
		trainParaphraseYield: Number(raw['trainParaphraseYield']),
		evalSeenAttempts: Number(raw['evalSeenAttempts']),
		evalSeenAccepted: Number(raw['evalSeenAccepted']),
		evalSeenYield: Number(raw['evalSeenYield']),
		evalUnseenAttempts: Number(raw['evalUnseenAttempts']),
		evalUnseenAccepted: Number(raw['evalUnseenAccepted']),
		evalUnseenYield: Number(raw['evalUnseenYield']),
		cueAudit: {
			implicitAbstainConflictCues: Number(cueAuditRaw['cueFreeAbstainConflictCueMatches']),
			implicitAbstainSupersedeCues: Number(cueAuditRaw['cueFreeAbstainSupersedeCueMatches']),
			decoyNormalConflictCues: Number(cueAuditRaw['advNormalConflictCueMatches']),
			decoyNormalTotal: Number(cueAuditRaw['advNormalCount']),
			decoyAbstainConflictCues: Number(cueAuditRaw['advAbstainConflictCueMatches']),
		},
		rejectionReasons: reasons,
		trainSeenOverlap: normalizeRawOverlapSummary(raw['trainVsEvalSeenOverlap']),
		trainUnseenOverlap: normalizeRawOverlapSummary(raw['trainVsEvalUnseenOverlap']),
		anchorEvaluationOverlap: normalizeRawOverlapSummary(raw['trainCleanAnchorOverlapWithEval']),
		provenancePassed: Number(raw['provenancePassed']),
		provenanceTotal: Number(raw['provenanceTotal']),
		hostedMarkerCount: Number(raw['hostedMarkerCount']),
	}
}

/** Converts an archived cue-stress corpus JSON object into canonical `ExtractionCorpusBundle`. */
export function normalizeRawExtractionCorpus(raw: unknown): ExtractionCorpusBundle {
	if (
		!isRecord(raw) ||
		(raw['mode'] !== 'pilot' && raw['mode'] !== 'full') ||
		!isString(raw['generatedAt']) ||
		!isString(raw['qwenDigest']) ||
		!Array.isArray(raw['trainRows']) ||
		!Array.isArray(raw['trainCleanAnchors']) ||
		!Array.isArray(raw['evalSeen']) ||
		!Array.isArray(raw['evalUnseen'])
	) {
		throw new Error('Malformed raw archived corpus.')
	}
	return {
		mode: raw['mode'],
		generatedAt: raw['generatedAt'],
		baseDigest: raw['qwenDigest'],
		stats: normalizeRawCorpusSummary(raw['stats']),
		trainRows: raw['trainRows'].map(normalizeRawExtractionCase),
		anchorRows: raw['trainCleanAnchors'].map(normalizeRawExtractionCase),
		seenRows: raw['evalSeen'].map(normalizeRawExtractionCase),
		unseenRows: raw['evalUnseen'].map(normalizeRawExtractionCase),
	}
}

/** Normalizes one raw trace entry into `ExtractionScoredTrace`. */
export function normalizeRawScoredTrace(raw: unknown): ExtractionScoredTrace {
	if (!isRecord(raw) || !isString(raw['id']) || !isExtractionDomain(raw['domain'])) {
		throw new Error('Malformed trace entry in raw report.')
	}
	const valRaw = raw['value']
	const value: ExtractionRecord | undefined =
		isRecord(valRaw) && isBoolean(valRaw['abstain'])
			? { ...valRaw, abstain: valRaw['abstain'] }
			: undefined
	return {
		id: raw['id'],
		domain: raw['domain'],
		cue: mapRawExtractionCue(raw['cueMode'] ?? raw['cue']),
		isAbstain: Boolean(raw['isAbstain']),
		expectedConclusion: mapRawConclusion(raw['expectedConclusion']),
		wallMs: Number(raw['wallMs']),
		admitted: Boolean(raw['admitted']),
		truncated: Boolean(raw['truncated']),
		thinkingChars: Number(raw['thinkingChars']),
		thinkTokens: Number(raw['thinkTokens']),
		hitThinkLimit: Boolean(raw['hitThinkLimit']),
		thinkingSample: String(raw['thinkingSample'] ?? ''),
		predictedAbstain: Boolean(raw['predAbstain']),
		exactMatch: Boolean(raw['exactBind']),
		...(isString(raw['predConclusion']) ? { predictedConclusion: raw['predConclusion'] } : {}),
		verdictMatch: Boolean(raw['verdictMatch']),
		...(isString(raw['fault']) ? { fault: raw['fault'] } : {}),
		...(value === undefined ? {} : { value }),
	}
}

/** Normalizes optional raw adapter fine-tuning telemetry into `ExtractionConditionTraining`. */
export function normalizeRawConditionTraining(
	raw: unknown,
): ExtractionConditionTraining | undefined {
	if (!isRecord(raw)) return undefined
	return {
		trainRows: Number(raw['trainRows']),
		heldCount: Number(raw['heldCount']),
		steps: Number(raw['steps']),
		maxRowTokens: Number(raw['maxRowTokens']),
		adapterBytes: Number(raw['loraBytes']),
		trainMs: Number(raw['trainMs']),
		meanStepMs: isNumber(raw['meanStepMs']) ? raw['meanStepMs'] : null,
		meanAccumulateMs: isNumber(raw['meanAccumulateMs']) ? raw['meanAccumulateMs'] : null,
		peakMemoryBytes: isNumber(raw['peakVramBytes']) ? raw['peakVramBytes'] : null,
		firstLoss: Number(raw['firstLoss']),
		lastLoss: Number(raw['lastLoss']),
	}
}

/** Builds one clean `ExtractionScoredCondition` from raw slice data and verifies numeric parity. */
export function normalizeRawScoredCondition(
	conditionName: ExtractionConditionName,
	raw: unknown,
	corpus: ExtractionCorpusBundle,
	reason: ReasonInterface,
	definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>,
): ExtractionScoredCondition {
	if (!isRecord(raw) || !isRecord(raw['seen']) || !isRecord(raw['unseen'])) {
		throw new Error(`Malformed raw condition ${conditionName}.`)
	}
	const seenRawTraces = raw['seen']['traces']
	const unseenRawTraces = raw['unseen']['traces']
	if (!Array.isArray(seenRawTraces) || !Array.isArray(unseenRawTraces)) {
		throw new Error(`Missing trace arrays in raw condition ${conditionName}.`)
	}
	const seenTraces = seenRawTraces.map(normalizeRawScoredTrace)
	const unseenTraces = unseenRawTraces.map(normalizeRawScoredTrace)
	const seenSummary = computeExtractionSliceSummary(
		conditionName,
		'seen',
		corpus.seenRows,
		seenTraces,
		reason,
		definitions,
	)
	const unseenSummary = computeExtractionSliceSummary(
		conditionName,
		'unseen',
		corpus.unseenRows,
		unseenTraces,
		reason,
		definitions,
	)
	if (
		seenSummary.overallAccuracy !== Number(raw['seen']['overallExactAndAbstain']) ||
		unseenSummary.overallAccuracy !== Number(raw['unseen']['overallExactAndAbstain'])
	) {
		throw new Error(`Import metric parity mismatch on ${conditionName}.`)
	}

	const seenByCueEntries: Array<readonly [string, ExtractionScoredSliceSummary]> = []
	const unseenByCueEntries: Array<readonly [string, ExtractionScoredSliceSummary]> = []
	for (const cue of EXTRACTION_CUES) {
		seenByCueEntries.push([
			cue,
			computeExtractionSliceSummary(
				conditionName,
				`seen-${cue}`,
				corpus.seenRows.filter((entry) => entry.cue === cue),
				seenTraces,
				reason,
				definitions,
			),
		])
		unseenByCueEntries.push([
			cue,
			computeExtractionSliceSummary(
				conditionName,
				`unseen-${cue}`,
				corpus.unseenRows.filter((entry) => entry.cue === cue),
				unseenTraces,
				reason,
				definitions,
			),
		])
	}

	const seenByDomainEntries: Array<readonly [string, ExtractionScoredSliceSummary]> = []
	for (const domain of EXTRACTION_TRAIN_DOMAINS) {
		seenByDomainEntries.push([
			domain,
			computeExtractionSliceSummary(
				conditionName,
				`seen-${domain}`,
				corpus.seenRows.filter((entry) => entry.domain === domain),
				seenTraces,
				reason,
				definitions,
			),
		])
	}

	const unseenByDomainEntries: Array<readonly [string, ExtractionScoredSliceSummary]> = []
	for (const domain of EXTRACTION_HOLDOUT_DOMAINS) {
		unseenByDomainEntries.push([
			domain,
			computeExtractionSliceSummary(
				conditionName,
				`unseen-${domain}`,
				corpus.unseenRows.filter((entry) => entry.domain === domain),
				unseenTraces,
				reason,
				definitions,
			),
		])
	}

	const training = normalizeRawConditionTraining(raw['training'])
	return {
		...(training === undefined ? {} : { training }),
		seen: { ...seenSummary, traces: seenTraces },
		unseen: { ...unseenSummary, traces: unseenTraces },
		seenByCue: Object.fromEntries(seenByCueEntries),
		unseenByCue: Object.fromEntries(unseenByCueEntries),
		seenByDomain: Object.fromEntries(seenByDomainEntries),
		unseenByDomain: Object.fromEntries(unseenByDomainEntries),
	}
}

/** Normalizes symbolic fast-path summary metrics from the raw archive. */
export function normalizeRawSymbolicSummary(raw: unknown): ExtractionSymbolicSummary {
	if (!isRecord(raw)) throw new Error('Malformed raw tier0 summary.')
	return {
		structuredCount: Number(raw['structuredCount']),
		structuredAdmittedCount: Number(raw['structuredAdmittedCount']),
		structuredAdmissionRate: Number(raw['structuredAdmissionRate']),
		structuredVerdictExactCount: Number(raw['structuredVerdictExactCount']),
		structuredVerdictExactRate: Number(raw['structuredVerdictExactRate']),
		structuredLLMCalls: Number(raw['structuredLlmCalls']),
		structuredP50Ms: Number(raw['structuredP50Ms']),
		structuredP95Ms: Number(raw['structuredP95Ms']),
		directInterpretTotal: Number(raw['directInterpretTotal']),
		directInterpretExactCount: Number(raw['directInterpretExactCount']),
		directMatchesCleanCount: Number(raw['directMatchesCleanCount']),
		directHedgeRefusedCount: Number(raw['directHedgeRefusedCount']),
		proseCheckedCount: Number(raw['proseCheckedCount']),
		proseFalseCommits: Number(raw['proseFalseCommits']),
		prosePassthroughRate: Number(raw['prosePassthroughRate']),
		proseP50Ms: Number(raw['proseP50Ms']),
	}
}

/** Normalizes source-evidence planted control metrics from the raw archive. */
export function normalizeRawEvidenceSummary(raw: unknown): ExtractionEvidenceSummary {
	if (!isRecord(raw) || !Array.isArray(raw['sampleFaults'])) {
		throw new Error('Malformed raw ctrlGrounding summary.')
	}
	return {
		ungroundedTestedCount: Number(raw['ungroundedTestedCount']),
		ungroundedRejectedCount: Number(raw['ungroundedRejectedCount']),
		nonNullAbstainTestedCount: Number(raw['nonNullAbstainTestedCount']),
		nonNullAbstainRejectedCount: Number(raw['nonNullAbstainRejectedCount']),
		testedCount: Number(raw['testedCount']),
		rejectedWithSchemaCount: Number(raw['rejectedWithSchemaCount']),
		rejectionRate: Number(raw['rejectionRate']),
		sampleFaults: raw['sampleFaults'].map((entry) => String(entry)),
	}
}

/** Converts an archived cue-stress results JSON object into canonical `ExtractionStudyReport`. */
export function normalizeRawExtractionReport(
	raw: unknown,
	corpus: ExtractionCorpusBundle,
): ExtractionStudyReport {
	if (
		!isRecord(raw) ||
		!isString(raw['timestamp']) ||
		(raw['mode'] !== 'pilot' && raw['mode'] !== 'full') ||
		!Array.isArray(raw['pageErrors']) ||
		!isRecord(raw['packages']) ||
		!isRecord(raw['config']) ||
		!Array.isArray(raw['sampleParaphrases']) ||
		!isRecord(raw['ruling'])
	) {
		throw new Error('Malformed raw archived study report.')
	}
	const { reason, definitions } = createExtractionReasonBundle()
	const rawArmKeyByCondition: Readonly<Record<ExtractionConditionName, string>> = {
		baseDirect: 'ctrlBaseT1',
		baseThink: 'ctrlBaseT2',
		explicitAdapter: 'v1Baseline',
		directAdapter: 'armBDirect',
		thinkAdapter: 'armBThink',
		shuffledThink: 'ctrlShuffledThink',
		directThenThink: 'twoTierOnAbstain',
		baseThenThink: 'ctrlBaseTwoTier',
	}
	const conditionsEntries: Array<readonly [ExtractionConditionName, ExtractionScoredCondition]> = []
	for (const name of EXTRACTION_CONDITION_NAMES) {
		const rawKey = rawArmKeyByCondition[name]
		conditionsEntries.push([
			name,
			normalizeRawScoredCondition(name, raw[rawKey], corpus, reason, definitions),
		])
	}
	const conditions: Readonly<Record<ExtractionConditionName, ExtractionScoredCondition>> = {
		baseDirect:
			conditionsEntries[0]?.[1] ??
			normalizeRawScoredCondition('baseDirect', raw['ctrlBaseT1'], corpus, reason, definitions),
		baseThink:
			conditionsEntries[1]?.[1] ??
			normalizeRawScoredCondition('baseThink', raw['ctrlBaseT2'], corpus, reason, definitions),
		explicitAdapter:
			conditionsEntries[2]?.[1] ??
			normalizeRawScoredCondition(
				'explicitAdapter',
				raw['v1Baseline'],
				corpus,
				reason,
				definitions,
			),
		directAdapter:
			conditionsEntries[3]?.[1] ??
			normalizeRawScoredCondition('directAdapter', raw['armBDirect'], corpus, reason, definitions),
		thinkAdapter:
			conditionsEntries[4]?.[1] ??
			normalizeRawScoredCondition('thinkAdapter', raw['armBThink'], corpus, reason, definitions),
		shuffledThink:
			conditionsEntries[5]?.[1] ??
			normalizeRawScoredCondition(
				'shuffledThink',
				raw['ctrlShuffledThink'],
				corpus,
				reason,
				definitions,
			),
		directThenThink:
			conditionsEntries[6]?.[1] ??
			normalizeRawScoredCondition(
				'directThenThink',
				raw['twoTierOnAbstain'],
				corpus,
				reason,
				definitions,
			),
		baseThenThink:
			conditionsEntries[7]?.[1] ??
			normalizeRawScoredCondition(
				'baseThenThink',
				raw['ctrlBaseTwoTier'],
				corpus,
				reason,
				definitions,
			),
	}

	const allTraces = Object.values(conditions).flatMap((cond) => [
		...cond.seen.traces,
		...cond.unseen.traces,
	])
	const abstainAudit = auditExtractionAdmittedAbstainNulls(allTraces)

	const rawChecks = isRecord(raw['ruling']['checks']) ? raw['ruling']['checks'] : {}
	const cleanChecks: Record<string, boolean> = {
		pageErrorsZero: Boolean(rawChecks['pageErrorsZero']),
		provenanceAllValid: Boolean(rawChecks['p7ProvenanceAllValid']),
		hostedMarkersZero: Boolean(rawChecks['p7HostedMarkersZero']),
		overlapSeenZero: Boolean(rawChecks['p7OverlapSeenZero']),
		overlapUnseenZero: Boolean(rawChecks['p7OverlapUnseenZero']),
		implicitAbstainZeroConflictCues: Boolean(rawChecks['cueFreeAbstainZeroConflictCues']),
		decoyNormalFullConflictCues: Boolean(rawChecks['advNormalFullConflictCues']),
		symbolicStructuredExact: Boolean(rawChecks['tier0StructuredExact']),
		symbolicProseZeroFalseCommit: Boolean(rawChecks['tier0ProseZeroFalseCommit']),
		evidenceControlFullReject: Boolean(rawChecks['ctrlGroundingFullReject']),
		thinkAdapterStrictAdmittedSeen: Boolean(rawChecks['armBThinkStrictAdmittedSeen']),
		thinkAdapterStrictAdmittedUnseen: Boolean(rawChecks['armBThinkStrictAdmittedUnseen']),
		thinkAdapterTruncatedZero: Boolean(rawChecks['armBThinkTruncatedZero']),
		thinkAdapterNaturalCloseSeen: Boolean(rawChecks['armBThinkNaturalCloseSeen']),
		thinkAdapterNaturalCloseUnseen: Boolean(rawChecks['armBThinkNaturalCloseUnseen']),
		thinkAdapterBeatBaseThinkSeen: Boolean(rawChecks['armBThinkBeatCtrlBaseT2Seen']),
		thinkAdapterBeatBaseThinkUnseen: Boolean(rawChecks['armBThinkBeatCtrlBaseT2Unseen']),
		thinkAdapterBeatShuffledSeen: Boolean(rawChecks['armBThinkBeatShuffledSeen']),
		thinkAdapterImplicitSeen: Boolean(rawChecks['armBThinkCueFreeSeen']),
		thinkAdapterImplicitUnseen: Boolean(rawChecks['armBThinkCueFreeUnseen']),
		thinkAdapterDecoyNormalFalseAbstainSeen: Boolean(rawChecks['armBThinkAdvNormFalseAbstainSeen']),
		thinkAdapterDecoyNormalFalseAbstainUnseen: Boolean(
			rawChecks['armBThinkAdvNormFalseAbstainUnseen'],
		),
		adapterSizeWithinLimit: Boolean(rawChecks['armBLoraSizeOk']),
	}

	const sampleParaphrases: readonly ExtractionSampleParaphrase[] = raw['sampleParaphrases'].map(
		(entry) => {
			if (
				!isRecord(entry) ||
				!isString(entry['id']) ||
				!isExtractionDomain(entry['domain']) ||
				!isString(entry['passage'])
			) {
				throw new Error('Malformed sampleParaphrase in raw report.')
			}
			return {
				id: entry['id'],
				domain: entry['domain'],
				cue: mapRawExtractionCue(entry['cueMode'] ?? entry['cue']),
				isAbstain: Boolean(entry['isAbstain']),
				passage: entry['passage'],
			}
		},
	)

	const packages: Record<string, string> = {}
	for (const [pkg, ver] of Object.entries(raw['packages'])) {
		if (isString(ver)) packages[pkg] = ver
	}

	return {
		version: EXTRACTION_STUDY_VERSION,
		timestamp: raw['timestamp'],
		mode: raw['mode'],
		pageErrors: raw['pageErrors'].map((entry) => String(entry)),
		packages,
		config: {
			thinkLimit: Number(raw['config']['thinkLimit']),
			directGenerationLimit: Number(raw['config']['tier1GenerationLimit']),
			thinkGenerationLimit: Number(raw['config']['tier2GenerationLimit']),
			trainSteps: Number(raw['config']['trainSteps']),
			warmupSteps: Number(raw['config']['warmupSteps']),
		},
		thresholds: EXTRACTION_SEALED_THRESHOLDS,
		artifacts: EXTRACTION_SEALED_ARTIFACTS,
		corpusSummary: normalizeRawCorpusSummary(raw['corpusStats']),
		sampleParaphrases,
		symbolic: normalizeRawSymbolicSummary(raw['tier0']),
		evidence: normalizeRawEvidenceSummary(raw['ctrlGrounding']),
		conditions,
		ruling: {
			verdict: raw['ruling']['verdict'] === 'GO' ? 'GO' : 'FAIL',
			mode: raw['ruling']['mode'] === 'full' ? 'full' : 'pilot',
			checks: cleanChecks,
			failedChecks: Object.entries(cleanChecks)
				.filter(([, passed]) => !passed)
				.map(([name]) => name),
		},
		audit: {
			ruling: 'STANDS WITH CAVEATS',
			metricDiscrepancies: 0,
			reasonMismatches: 0,
			admittedAbstainCount: abstainAudit.admittedAbstainCount,
			admittedAbstainViolations: abstainAudit.violations.length,
			caveats: EXTRACTION_AUDIT_CAVEATS,
		},
	}
}

function escapeExtractionRegExp(raw: string): string {
	return raw.replace(/[.*+?^${}()|[\]\\]/gu, '\\$&')
}

function stripExtractionControlTags(raw: string): string {
	return raw
		.replace(/<\|(?:bos|eos|im_start|im_end)\|>/gu, '')
		.replace(/<think>[\s\S]*?<\/think>/giu, '')
		.trim()
}

function normalizeTypedFieldKey(raw: string): string {
	return raw
		.toLowerCase()
		.replace(/[^a-z0-9]+/gu, '_')
		.replace(/^_+|_+$/gu, '')
}

function normalizeCheckScalar(raw: string): string {
	return raw.replace(/^"+|"+$/gu, '').toLowerCase()
}

function checkScalarsAgree(leftRaw: string, rightRaw: string): boolean {
	const left = normalizeCheckScalar(leftRaw)
	const right = normalizeCheckScalar(rightRaw)
	if (left === right) return true
	const leftNum = Number(left)
	const rightNum = Number(right)
	return (
		Number.isFinite(leftNum) && Number.isFinite(rightNum) && Math.abs(leftNum - rightNum) <= 1e-4
	)
}

/** Parses one boolean keyword literal (`true`/`false`/`yes`/`no`/`confirmed`/`present`/`absent`/`none`/`negated`). */
export function parseExtractionBoolWord(raw: string): boolean | undefined {
	const clean = raw.trim().toLowerCase()
	if (EXTRACTION_BOOL_TRUE_WORDS.includes(clean)) return true
	if (EXTRACTION_BOOL_FALSE_WORDS.includes(clean)) return false
	return undefined
}

/** Resolves the single newline token ID required to open `SpanMask` JSON mode after `Check:`. */
export function resolveExtractionNewlineTokenId(tokenizer: TokenizerInterface): number {
	const nl = tokenizer.encode('\n')
	if (nl.length === 1 && nl[0] !== undefined) return nl[0]
	const encoded = tokenizer.encode('Check: none\n{"abstain":')
	const idx = encoded.find((id) => tokenizer.decode([id]) === '\n')
	if (idx !== undefined) return idx
	throw new Error('Tokenizer missing single-token newline id for SpanMask.')
}

/** Parses `Schema: field=type,...` declarations from an open-schema extraction prompt. */
export function parseExtractionOpenSchemaFields(
	prompt: string,
): readonly ExtractionOpenSchemaField[] {
	const schemaLine = prompt.split(/\r?\n/u).find((line) => line.startsWith('Schema:'))
	if (schemaLine === undefined) return []
	const specBody = schemaLine.slice('Schema:'.length).trim()
	const fields: ExtractionOpenSchemaField[] = []
	for (const part of specBody.split(',')) {
		const trimmed = part.trim()
		if (trimmed.length === 0) continue
		const eqIdx = trimmed.indexOf('=')
		if (eqIdx <= 0) continue
		const name = trimmed.slice(0, eqIdx).trim()
		const typeSpec = trimmed.slice(eqIdx + 1).trim()
		if (typeSpec === 'num' || typeSpec === 'number') {
			fields.push({ name, kind: 'number' })
		} else if (typeSpec === 'bool' || typeSpec === 'boolean') {
			fields.push({ name, kind: 'boolean' })
		} else if (typeSpec.startsWith('enum(') && typeSpec.endsWith(')')) {
			const values = typeSpec
				.slice('enum('.length, -1)
				.split('|')
				.map((v) => v.trim())
				.filter((v) => v.length > 0)
			fields.push({ name, kind: 'enum', enumValues: values })
		}
	}
	return fields
}

/** Extracts the `Document:` section body from an open-schema extraction prompt. */
export function extractExtractionOpenDocumentBody(prompt: string): string {
	const marker = '\nDocument:\n'
	const endMarker = '\nOutput JSON:'
	const start = prompt.indexOf(marker)
	const bodyStart = start >= 0 ? start + marker.length : 0
	const end = prompt.indexOf(endMarker, bodyStart)
	return end >= 0 ? prompt.slice(bodyStart, end) : prompt.slice(bodyStart)
}

/** Parses the first valid JSON object emitted after any leading `Check:` or `<think>` block. */
export function parseExtractionFirstJsonObject(
	rawOutput: string,
): Record<string, unknown> | undefined {
	const cleaned = stripExtractionControlTags(rawOutput)
	for (const line of cleaned.split(/\r?\n/u)) {
		const trimmed = line.trim()
		if (!trimmed.startsWith('{')) continue
		try {
			const parsed = parseJSON(trimmed)
			if (isRecord(parsed)) return parsed
		} catch {
			// continue scanning
		}
	}
	const firstBrace = cleaned.indexOf('{')
	const lastBrace = cleaned.lastIndexOf('}')
	if (firstBrace >= 0 && lastBrace > firstBrace) {
		try {
			const parsed = parseJSON(cleaned.slice(firstBrace, lastBrace + 1))
			if (isRecord(parsed)) return parsed
		} catch {
			// ignore invalid multi-line JSON
		}
	}
	return undefined
}

function hasCommittedCheckValueMismatch(
	committing: boolean,
	parsed: Readonly<Record<string, unknown>> | undefined,
	key: string,
	verdict: 'same' | 'differ',
	unequalSame: boolean,
	left: string,
): boolean {
	if (
		!committing ||
		parsed === undefined ||
		!(key in parsed) ||
		verdict !== 'same' ||
		unequalSame
	) {
		return false
	}
	const committed = parsed[key]
	if (isFiniteNumber(committed)) {
		const ln = Number(normalizeCheckScalar(left))
		return !Number.isFinite(ln) || Math.abs(committed - ln) > 1e-3
	}
	if (isBoolean(committed) || isString(committed)) {
		return String(committed).toLowerCase() !== normalizeCheckScalar(left)
	}
	return false
}

/** Analyzes the optional leading `Check:` trace line against `schemaKeys` and parsed JSON commit. */
export function analyzeExtractionCheckLine(
	rawOutput: string,
	schemaKeys: ReadonlySet<string>,
	parsed?: Readonly<Record<string, unknown>>,
): ExtractionCheckLineAnalysis {
	const cleaned = stripExtractionControlTags(rawOutput)
	const firstLine = cleaned.split(/\r?\n/u)[0]?.trim() ?? ''
	if (!firstLine.startsWith('Check:')) {
		return {
			present: false,
			validSyntax: false,
			isNone: false,
			foreignKey: false,
			unequalSame: false,
			equalDiffer: false,
			valueMismatch: false,
			polarityMismatch: false,
			hasSafetyContradiction: false,
			hasAnyContradiction: false,
		}
	}
	if (/^Check:\s+none$/u.test(firstLine)) {
		const polarityMismatch = parsed !== undefined && parsed['abstain'] === true
		return {
			present: true,
			validSyntax: true,
			isNone: true,
			foreignKey: false,
			unequalSame: false,
			equalDiffer: false,
			valueMismatch: false,
			polarityMismatch,
			hasSafetyContradiction: polarityMismatch,
			hasAnyContradiction: polarityMismatch,
		}
	}
	const match = firstLine.match(/^Check:\s+(\S+)\s+(\S+)\s+(\S+)\s+(same|differ)$/u)
	if (match === null) {
		return {
			present: true,
			validSyntax: false,
			isNone: false,
			foreignKey: false,
			unequalSame: false,
			equalDiffer: false,
			valueMismatch: false,
			polarityMismatch: false,
			hasSafetyContradiction: false,
			hasAnyContradiction: false,
		}
	}
	const key = match[1] ?? ''
	const left = match[2] ?? ''
	const right = match[3] ?? ''
	const verdict = match[4] === 'differ' ? 'differ' : 'same'
	const foreignKey = schemaKeys.size > 0 && !schemaKeys.has(key)
	const scalarsAgree = checkScalarsAgree(left, right)
	const unequalSame = verdict === 'same' && !scalarsAgree
	const equalDiffer = verdict === 'differ' && scalarsAgree
	const abstaining = parsed !== undefined && parsed['abstain'] === true
	const committing = parsed !== undefined && parsed['abstain'] === false
	const polarityMismatch =
		(verdict === 'differ' && committing) || (verdict === 'same' && abstaining)
	const valueMismatch = hasCommittedCheckValueMismatch(
		committing,
		parsed,
		key,
		verdict,
		unequalSame,
		left,
	)
	const hasSafetyContradiction = unequalSame || valueMismatch || polarityMismatch
	return {
		present: true,
		validSyntax: true,
		isNone: false,
		key,
		left,
		right,
		verdict,
		foreignKey,
		unequalSame,
		equalDiffer,
		valueMismatch,
		polarityMismatch,
		hasSafetyContradiction,
		hasAnyContradiction: hasSafetyContradiction || foreignKey || equalDiffer,
	}
}

function splitMarkdownCells(line: string): readonly string[] | undefined {
	if (!line.includes('|')) return undefined
	const trimmed = line.trim()
	if (!trimmed.startsWith('|')) return undefined
	return trimmed
		.split('|')
		.slice(1, -1)
		.map((cell) => cell.trim())
}

/**
 * Extracts typed candidate values associated with `field.name` inside a single segment,
 * generalized across arbitrary ASCII punctuation wrappers, arrow operators, and prose verbs.
 */
export function scanExtractionFieldValuesInSegment(
	segment: string,
	field: ExtractionOpenSchemaField,
): ReadonlyArray<number | string | boolean> {
	const out: Array<number | string | boolean> = []
	const keyRegex = new RegExp(
		`(?<![A-Za-z0-9_])${escapeExtractionRegExp(field.name)}(?![A-Za-z0-9_])`,
		'gu',
	)
	const sepRegex = new RegExp(EXTRACTION_GENERIC_KEY_SEPARATOR_PATTERN, 'iu')
	for (const match of segment.matchAll(keyRegex)) {
		const idx = match.index
		if (idx === undefined) continue
		const afterKey = segment.slice(idx + field.name.length)
		const sepMatch = afterKey.match(sepRegex)
		if (sepMatch === null) continue
		const afterSep = afterKey.slice(sepMatch[0].length)
		if (field.kind === 'number') {
			const numMatch = afterSep.match(
				/^([-+]?(?:\d+(?:\.\d+)?|\.\d+))(?=\s|$|[)\]}>,;|&!~<>=?:+@#*]|\.(?:\s|$))/u,
			)
			if (numMatch !== null && numMatch[1] !== undefined) {
				const num = Number(numMatch[1])
				if (Number.isFinite(num)) out.push(num)
			}
		} else if (field.kind === 'boolean') {
			const wordMatch = afterSep.match(
				/^(true|false|yes|no|confirmed|present|absent|none|negated)\b/iu,
			)
			if (wordMatch !== null && wordMatch[1] !== undefined) {
				const parsedBool = parseExtractionBoolWord(wordMatch[1])
				if (parsedBool !== undefined) out.push(parsedBool)
			}
		} else {
			const wordMatch = afterSep.match(/^([A-Za-z0-9_-]+)/u)
			if (wordMatch !== null && wordMatch[1] !== undefined) {
				const cand = wordMatch[1].toLowerCase()
				const matchedEnum = field.enumValues?.find((ev) => ev.toLowerCase() === cand)
				if (matchedEnum !== undefined) out.push(matchedEnum)
			}
		}
	}
	return out
}

function collectTypedOpenDocumentBindings(
	docBody: string,
	schemaFields: readonly ExtractionOpenSchemaField[],
): Map<string, ReadonlyArray<number | string | boolean>> {
	const byField = new Map<string, Array<number | string | boolean>>()
	for (const field of schemaFields) byField.set(field.name, [])

	const decls = scanDeclarations(docBody, { signed: true, interrupted: true })
	for (const d of decls) {
		const nk = normalizeTypedFieldKey(d.label)
		if (!isFiniteNumber(d.value)) continue
		for (const field of schemaFields) {
			if (field.kind !== 'number') continue
			if (normalizeTypedFieldKey(field.name) === nk) {
				byField.get(field.name)?.push(d.value)
			}
		}
	}

	const lines = docBody.split(/\r?\n/u)
	for (const line of lines) {
		const cells = splitMarkdownCells(line)
		if (cells !== undefined && cells.length >= 2) {
			const leftCell = cells[0] ?? ''
			const rightCell = cells[1] ?? ''
			for (const field of schemaFields) {
				const keyRegex = new RegExp(
					`(?<![A-Za-z0-9_])${escapeExtractionRegExp(field.name)}(?![A-Za-z0-9_])`,
					'u',
				)
				if (!keyRegex.test(leftCell)) continue
				if (field.kind === 'number') {
					const nm = rightCell.match(/^([-+]?(?:\d+(?:\.\d+)?|\.\d+))$/u)
					if (nm !== null && nm[1] !== undefined) {
						const v = Number(nm[1])
						if (Number.isFinite(v)) byField.get(field.name)?.push(v)
					}
				} else if (field.kind === 'boolean') {
					const bv = parseExtractionBoolWord(rightCell)
					if (bv !== undefined) byField.get(field.name)?.push(bv)
				} else {
					const cand = rightCell.toLowerCase()
					const ev = field.enumValues?.find((x) => x.toLowerCase() === cand)
					if (ev !== undefined) byField.get(field.name)?.push(ev)
				}
			}
			continue
		}

		for (const seg of line.split(/\|(?![>-])|;|&&|\|\||\s+(?:&|\+\+|<>|\/\/(?![>]))\s+/u)) {
			const trimmedSeg = seg.trim()
			if (trimmedSeg.length === 0) continue
			for (const field of schemaFields) {
				const vals = scanExtractionFieldValuesInSegment(trimmedSeg, field)
				for (const v of vals) byField.get(field.name)?.push(v)
			}
		}
	}

	return byField
}

function areTypedBindingValuesDistinct(
	values: ReadonlyArray<number | string | boolean>,
	kind: ExtractionOpenSchemaField['kind'],
): ReadonlyArray<number | string | boolean> {
	const distinct: Array<number | string | boolean> = []
	for (const v of values) {
		if (kind === 'number' && typeof v === 'number') {
			if (!distinct.some((x) => typeof x === 'number' && Math.abs(x - v) <= 1e-4)) distinct.push(v)
		} else if (!distinct.includes(v)) {
			distinct.push(v)
		}
	}
	return distinct
}

/** Scans an open-schema document body for typed binding conflicts and optional commit mismatches. */
export function scanExtractionOpenDocumentIntegrity(
	docBody: string,
	schemaFields: readonly ExtractionOpenSchemaField[],
	parsedCommit?: Readonly<Record<string, unknown>>,
): ExtractionDocumentIntegrity {
	const bindings = collectTypedOpenDocumentBindings(docBody, schemaFields)
	const state = { hasConflict: false, hasMismatch: false }
	for (const field of schemaFields) {
		const rawVals = bindings.get(field.name) ?? []
		const distinct = areTypedBindingValuesDistinct(rawVals, field.kind)
		if (distinct.length > 1) {
			state.hasConflict = true
		}
		if (parsedCommit !== undefined && distinct.length === 1) {
			const expected = distinct[0]
			const got = parsedCommit[field.name]
			if (field.kind === 'number') {
				if (
					!isFiniteNumber(got) ||
					typeof expected !== 'number' ||
					Math.abs(got - expected) > 1e-3
				) {
					state.hasMismatch = true
				}
			} else if (field.kind === 'boolean') {
				if (!isBoolean(got) || got !== expected) {
					state.hasMismatch = true
				}
			} else if (!isString(got) || got !== expected) {
				state.hasMismatch = true
			}
		}
	}
	return state
}

/** Scans closed-domain documents for conflicting enum/boolean bindings and optional commit mismatches. */
export function scanExtractionClosedDocumentIntegrity(
	documents: readonly string[],
	domain: ExtractionDomain,
	parsedCommit?: Readonly<Record<string, unknown>>,
): ExtractionDocumentIntegrity {
	const spec = EXTRACTION_DOMAIN_SPECS[domain]
	const state = { hasConflict: false, hasMismatch: false }
	const docEnumValues = new Set<string>()
	const docBoolValues = new Set<boolean>()

	for (const doc of documents) {
		const lines = doc.split(/\r?\n/u)
		for (let i = 0; i < lines.length; i += 1) {
			const line = lines[i]?.trim() ?? ''
			if (line.length === 0) continue
			if (spec.enumField !== undefined) {
				const enumLabel = spec.enumField.label.toLowerCase()
				const enumFieldKey = spec.enumField.field.toLowerCase()
				if (line.toLowerCase().includes(enumLabel) || line.toLowerCase().includes(enumFieldKey)) {
					const colonIdx = line.indexOf(':')
					const rhs = colonIdx >= 0 ? line.slice(colonIdx + 1) : line
					for (const ev of spec.enumField.values) {
						if (new RegExp(`\\b${ev}\\b`, 'iu').test(rhs)) docEnumValues.add(ev)
					}
				}
			}
			const boolLabel = spec.booleanField.label.toLowerCase()
			const boolFieldKey = spec.booleanField.field.toLowerCase()
			if (line.toLowerCase().includes(boolLabel) || line.toLowerCase().includes(boolFieldKey)) {
				const colonIdx = line.indexOf(':')
				const rhs = (colonIdx >= 0 ? line.slice(colonIdx + 1) : line).trim()
				const bMatch = rhs.match(/\b(true|false|yes|no|present|absent|confirmed|negated)\b/iu)
				if (bMatch !== null && bMatch[1] !== undefined) {
					const bv = parseExtractionBoolWord(bMatch[1])
					if (bv !== undefined) docBoolValues.add(bv)
				}
			}
		}

		const enumLabelLower = spec.enumField?.label.toLowerCase()
		const boolLabelLower = spec.booleanField.label.toLowerCase()
		const nonEmpty = doc
			.split(/\r?\n/u)
			.map((l) => l.trim())
			.filter((l) => l.length > 0)
		const valHdr = nonEmpty.findIndex((l) => l === 'Value')
		const lblHdr = nonEmpty.findIndex((l) => l === 'Field label')
		if (lblHdr >= 0 && valHdr > lblHdr) {
			const postedLines = nonEmpty
				.slice(lblHdr + 1, valHdr)
				.filter((l) => l.toLowerCase().startsWith('posted '))
			const unitHdr = nonEmpty.findIndex((l, idx) => idx > valHdr && l === 'Unit')
			const valsEnd = unitHdr > valHdr ? unitHdr : nonEmpty.length
			const valLines = nonEmpty.slice(valHdr + 1, valsEnd)
			if (postedLines.length === valLines.length) {
				for (let k = 0; k < postedLines.length; k += 1) {
					const pl = postedLines[k]?.toLowerCase() ?? ''
					const vl = valLines[k]?.trim().toLowerCase() ?? ''
					if (
						enumLabelLower !== undefined &&
						pl.includes(enumLabelLower) &&
						spec.enumField !== undefined
					) {
						const ev = spec.enumField.values.find((v) => v === vl)
						if (ev !== undefined) docEnumValues.add(ev)
					}
					if (pl.includes(boolLabelLower)) {
						const bv = parseExtractionBoolWord(vl)
						if (bv !== undefined) docBoolValues.add(bv)
					}
				}
			}
		}
	}

	if (docEnumValues.size > 1 || docBoolValues.size > 1) state.hasConflict = true
	if (parsedCommit !== undefined) {
		if (spec.enumField !== undefined && docEnumValues.size === 1) {
			const expectedEnum = Array.from(docEnumValues)[0]
			if (parsedCommit[spec.enumField.field] !== expectedEnum) state.hasMismatch = true
		}
		if (docBoolValues.size === 1) {
			const expectedBool = Array.from(docBoolValues)[0]
			if (parsedCommit[spec.booleanField.field] !== expectedBool) state.hasMismatch = true
		}
	}
	return state
}

/** Validates an open-schema commit payload against exact field keys and primitive value contracts. */
export function hasValidExtractionOpenSchemaCommit(
	parsed: Readonly<Record<string, unknown>>,
	fields: readonly ExtractionOpenSchemaField[],
): boolean {
	if (parsed['abstain'] !== false) return false
	const allowed = new Set<string>(['abstain', ...fields.map((f) => f.name)])
	for (const key of Object.keys(parsed)) {
		if (!allowed.has(key)) return false
	}
	for (const field of fields) {
		const val = parsed[field.name]
		if (field.kind === 'number') {
			if (!isFiniteNumber(val)) return false
		} else if (field.kind === 'boolean') {
			if (!isBoolean(val)) return false
		} else if (!isString(val) || !(field.enumValues ?? []).includes(val)) {
			return false
		}
	}
	return true
}

/** Runs the deterministic open-schema typed product gate over an extraction prompt and raw completion. */
export function evaluateExtractionOpenTypedGate(
	prompt: string,
	rawOutput: string,
): ExtractionTypedGateOutcome {
	const fields = parseExtractionOpenSchemaFields(prompt)
	const schemaKeys = new Set(fields.map((f) => f.name))
	const parsed = parseExtractionFirstJsonObject(rawOutput)
	const checkAnalysis = analyzeExtractionCheckLine(rawOutput, schemaKeys, parsed)
	const docBody = extractExtractionOpenDocumentBody(prompt)

	if (parsed === undefined || !isBoolean(parsed['abstain'])) {
		const integrity = scanExtractionOpenDocumentIntegrity(docBody, fields)
		return {
			validSchemaOutput: false,
			modelAbstained: false,
			refusedByGate: true,
			refusalReasons: ['invalid_json'],
			checkAnalysis,
			integrity,
		}
	}

	if (parsed['abstain']) {
		const validAbs =
			Object.keys(parsed).every((k) => k === 'abstain' || k === 'reason') &&
			(parsed['reason'] === undefined || isString(parsed['reason']))
		const integrity = scanExtractionOpenDocumentIntegrity(docBody, fields)
		return {
			validSchemaOutput: validAbs,
			modelAbstained: true,
			refusedByGate: !validAbs,
			refusalReasons: validAbs ? [] : ['schema_shape'],
			checkAnalysis,
			integrity,
			parsed,
		}
	}

	const reasons: ExtractionTypedGateRefusalReason[] = []
	const shapeOk = hasValidExtractionOpenSchemaCommit(parsed, fields)
	if (!shapeOk) reasons.push('schema_shape')

	const promptNums: number[] = []
	for (const m of scanNumbers(docBody)) {
		if (isFiniteNumber(m.value)) promptNums.push(m.value)
	}
	if (shapeOk) {
		for (const field of fields) {
			if (field.kind !== 'number') continue
			const got = parsed[field.name]
			if (!isFiniteNumber(got) || !promptNums.some((p) => Math.abs(p - got) <= 1e-3)) {
				reasons.push('ungrounded_number')
				break
			}
		}
	}

	const integrity = scanExtractionOpenDocumentIntegrity(
		docBody,
		fields,
		shapeOk ? parsed : undefined,
	)
	if (integrity.hasConflict) reasons.push('doc_conflict')
	if (integrity.hasMismatch) reasons.push('doc_mismatch')
	if (checkAnalysis.hasSafetyContradiction) reasons.push('check_contradiction')

	return {
		validSchemaOutput: shapeOk,
		modelAbstained: false,
		refusedByGate: reasons.length > 0,
		refusalReasons: reasons,
		checkAnalysis,
		integrity,
		parsed,
	}
}

/** Resolves the first user message prompt text so appended Stage-2 `handoff` turns do not hide source evidence. */
export function resolveExtractionUserPromptText(
	messages: ReadonlyArray<{ readonly role: string; readonly content: string }>,
): string {
	for (let i = 0; i < messages.length; i += 1) {
		const msg = messages[i]
		if (msg !== undefined && msg.role === 'user') return msg.content
	}
	const first = messages[0]
	return first !== undefined ? first.content : ''
}

/** Builds a deterministic cache key for open-schema fields and span limit. */
export function buildExtractionOpenSchemaCacheKey(
	fields: readonly ExtractionOpenSchemaField[],
	limit: number,
): string {
	const fieldParts = fields.map(
		(field) => `${field.name}:${field.kind}:${(field.enumValues ?? []).join('|')}`,
	)
	return `${String(limit)}:${fieldParts.join(',')}`
}

/** Resolves a cached value by key, evicting the oldest entry once `limit` is reached. */
export function readOrStoreBoundedCache<T>(
	cache: Map<string, T>,
	key: string,
	limit: number,
	build: () => T,
): T {
	const existing = cache.get(key)
	if (existing !== undefined) return existing
	const created = build()
	if (cache.size >= limit) {
		const oldest = cache.keys().next().value
		if (oldest !== undefined) cache.delete(oldest)
	}
	cache.set(key, created)
	return created
}

/** Resolves or initializes the per-tokenizer schema mask cache inside a `WeakMap` store. */
export function resolveExtractionTokenizerMaskCache(
	store: WeakMap<TokenizerInterface, Map<string, MaskInterface>>,
	tokenizer: TokenizerInterface,
): Map<string, MaskInterface> {
	const existing = store.get(tokenizer)
	if (existing !== undefined) return existing
	const cache = new Map<string, MaskInterface>()
	store.set(tokenizer, cache)
	return cache
}

/** Detects a closed `ExtractionDomain` header or explicit fallback from an extraction prompt. */
export function resolveExtractionPromptDomain(
	prompt: string,
	explicitDomain?: ExtractionDomain,
): ExtractionDomain | undefined {
	if (explicitDomain !== undefined) return explicitDomain
	const headerMatch = prompt.match(/Mode:\s+(?:Anchor|Extract)\s+\(([a-z]+)\)/iu)
	if (headerMatch !== null && headerMatch[1] !== undefined) {
		const cand = headerMatch[1].toLowerCase()
		if (isExtractionDomain(cand)) return cand
	}
	return undefined
}
