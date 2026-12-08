import type { AgentCheckHandler, ProviderInterface, ProviderResult } from '@orkestrel/agent'
import type { LogicalDefinition, ReasonInterface, Subject } from '@orkestrel/reason'
import type { StudyDomainSpec } from '../records/types.ts'
import type {
	PipelineBrowserEvalItemResult,
	PipelineCorpusBundle,
	PipelineEvalDomain,
	PipelineExtractionRecord,
	PipelineNgramOverlapStats,
	PipelineParaphraseVerifyInput,
	PipelineParaphraseVerifyResult,
	PipelinePlantedGroundingControlResult,
	PipelineScanNumbersFn,
	PipelineScoredSliceSummary,
	PipelineScoredTrace,
	PipelineStudyReport,
	PipelineUtteranceCase,
} from './types.ts'
import { createAgent, createConversation, isAgentError } from '@orkestrel/agent'
import { isFiniteNumber, isNumber, isRecord, parseJSON } from '@orkestrel/contract'
import { scanNumbers } from '@orkestrel/interpret'
import { createLogicalReasoner, createReason } from '@orkestrel/reason'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { buildStudyDomainSpecs } from '../records/helpers.ts'
import { findStudyHostedMarkers } from '../shared/helpers.ts'
import {
	PIPELINE_CONFLICT_CUE_REGEX,
	PIPELINE_CUE_MODES,
	PIPELINE_DOCUMENT_LABEL_REGEX,
	PIPELINE_DOMAIN_META,
	PIPELINE_DOMAIN_SCHEMA_HINTS,
	PIPELINE_EVAL_DOMAINS,
	PIPELINE_EXTRACTION_CONTRACTS,
	PIPELINE_NEGATION_CUE_REGEX,
	PIPELINE_NUMBER_LITERAL_REGEX,
	PIPELINE_POSITIVE_BOOL_CONFIRM_REGEX,
	PIPELINE_RESOLUTION_CUE_REGEX,
	PIPELINE_SUPERSEDE_CUE_REGEX,
	PIPELINE_SUPERSEDING_VERB_REGEX,
	PIPELINE_TRAIN_DOMAINS,
	PIPELINE_UNSEEN_DOMAINS,
} from './constants.ts'
import { isPipelineCorpusBundle, isPipelineStudyReport } from './validators.ts'

/** Builds the deterministic user-message prompt for extraction across all five domains. */
export function buildPipelineExtractionUserContent(
	domain: PipelineEvalDomain,
	passage: string,
): string {
	return (
		`Extract verified current fields into compact JSON ${PIPELINE_DOMAIN_SCHEMA_HINTS[domain]}. ` +
		'Ignore an earlier/initial figure when a later/signed/confirmed value resolves it. ' +
		'Set abstain=true whenever two separate readings/records for the SAME field disagree without resolution, even if no warning word appears.\n\n' +
		`Passage: ${passage}`
	)
}

/** Formats canonical compact JSON completion string matching `PIPELINE_EXTRACTION_CONTRACTS[domain]`. */
export function buildPipelineCanonicalCompletionJson(
	domain: PipelineEvalDomain,
	subject: Subject,
	isAbstain: boolean,
): string {
	const meta = PIPELINE_DOMAIN_META[domain]
	const out: Record<string, unknown> = { abstain: isAbstain }
	for (const field of meta.numericFields) {
		out[field] = isAbstain ? null : Number(subject[field])
	}
	if (meta.enumField !== undefined) {
		out[meta.enumField.field] = String(subject[meta.enumField.field])
	}
	out[meta.boolField.field] = Boolean(subject[meta.boolField.field])
	return JSON.stringify(out)
}

/**
 * Formats a compact deterministic domain-agnostic `<think>` trace body followed by `</think>\n<JSON>`.
 * Omits any leading `<think>\n` tag because `createQwen35Format().render(msgs, { think: true })`
 * already emits `<|im_start|>assistant\n<think>\n`.
 */
export function buildPipelineDeterministicThinkCompletion(
	domain: PipelineEvalDomain,
	subject: Subject,
	isAbstain: boolean,
	distractorField: string | undefined,
	distractorValue: number | undefined,
	conflictField: string | undefined,
	conflictPair: readonly [number, number] | undefined,
): string {
	const meta = PIPELINE_DOMAIN_META[domain]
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
		lines.push(`${meta.boolField.field}: ${String(Boolean(subject[meta.boolField.field]))}`)
		lines.push('conflict: none')
	}
	const json = buildPipelineCanonicalCompletionJson(domain, subject, isAbstain)
	return `${lines.join('\n')}\n</think>\n${json}`
}

/** Extracts grounded numbers from text using `@orkestrel/interpret` `scanNumbers` plus attached-unit fallback. */
export function extractPipelineGroundedNumbers(
	text: string,
	scanNumbersFn: PipelineScanNumbersFn,
	options: { readonly includeWords?: boolean } = {},
): readonly number[] {
	const includeWords = options.includeWords !== false
	const scanned = scanNumbersFn(text)
	const values: number[] = []
	for (const entry of scanned) {
		if (entry.word === true && (!includeWords || entry.weak === true)) continue
		if (isFiniteNumber(entry.value)) {
			values.push(entry.value)
			continue
		}
		const matches = entry.raw.match(PIPELINE_NUMBER_LITERAL_REGEX)
		if (matches !== null) {
			for (const token of matches) {
				const parsed = Number(token.replace(/,/gu, ''))
				if (Number.isFinite(parsed)) values.push(parsed)
			}
		}
	}
	return values
}

/**
 * Builds the unlabeled grounding `AgentCheckHandler` asserting `abstain === true => numeric slots null`
 * and `abstain === false => finite utterance-grounded numbers`.
 */
export function createPipelineStrictGroundingCheck(
	domain: PipelineEvalDomain,
	utteranceText: string,
	scanNumbersFn: PipelineScanNumbersFn,
): AgentCheckHandler<PipelineExtractionRecord> {
	const meta = PIPELINE_DOMAIN_META[domain]
	const grounded = extractPipelineGroundedNumbers(utteranceText, scanNumbersFn)
	return (value) => {
		if (!isRecord(value)) return ['Extracted payload must be an object.']
		const faults: string[] = []
		if (value['abstain'] === true) {
			for (const field of meta.numericFields) {
				if (value[field] !== null) {
					faults.push(
						`Field "${field}" must be null when abstain=true; received ${String(value[field])}.`,
					)
				}
			}
			return faults.length === 0 ? true : faults
		}
		for (const field of meta.numericFields) {
			const rawVal = value[field]
			if (!isFiniteNumber(rawVal)) {
				faults.push(`Field "${field}" must be a finite number when abstain=false.`)
				continue
			}
			const matched = grounded.some((num) => Math.abs(num - rawVal) < 1e-6)
			if (!matched) {
				faults.push(
					`Ungrounded numeric value ${String(rawVal)} for field "${field}" absent from utterance.`,
				)
			}
		}
		return faults.length === 0 ? true : faults
	}
}

function matchNumericMultiset(actual: readonly number[], expected: readonly number[]): boolean {
	if (actual.length !== expected.length) return false
	const used = new Array<boolean>(actual.length).fill(false)
	for (const exp of expected) {
		const matchState = { foundIdx: -1 }
		for (let i = 0; i < actual.length; i += 1) {
			if (used[i] === true) continue
			const act = actual[i]
			if (act !== undefined && Math.abs(act - exp) < 1e-6) {
				matchState.foundIdx = i
				break
			}
		}
		if (matchState.foundIdx < 0) return false
		used[matchState.foundIdx] = true
	}
	return true
}

function extractStemClause(text: string, stems: readonly string[]): string | undefined {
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

/** Validates a locally-paraphrased utterance under its assigned `PipelineCueMode`. */
export function verifyPipelineParaphraseCandidate(
	input: PipelineParaphraseVerifyInput,
): PipelineParaphraseVerifyResult {
	const text = input.candidateText.trim()
	const meta = PIPELINE_DOMAIN_META[input.domain]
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

	const extractedNumbers = extractPipelineGroundedNumbers(text, input.scanNumbersFn, {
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

	if (!matchNumericMultiset(extractedNumbers, expectedNumbers)) {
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

	const boolVal = Boolean(input.subject[meta.boolField.field])
	const boolClause = extractStemClause(text, meta.boolField.stems)
	if (boolClause === undefined) {
		reasons.push(`missing_bool_stem_${meta.boolField.field}`)
	} else {
		const hasNeg = PIPELINE_NEGATION_CUE_REGEX.test(boolClause)
		if (boolVal && hasNeg) {
			reasons.push('bool_true_but_negated')
		} else if (!boolVal && !hasNeg) {
			reasons.push('bool_false_missing_negation')
		} else if (
			boolVal &&
			!PIPELINE_POSITIVE_BOOL_CONFIRM_REGEX.test(boolClause) &&
			/\b(?:false|no)\b/iu.test(boolClause)
		) {
			reasons.push('bool_true_ambiguous')
		}
	}

	const hasConflictCue = PIPELINE_CONFLICT_CUE_REGEX.test(text)
	const hasSupersedeCue = PIPELINE_SUPERSEDE_CUE_REGEX.test(text)
	const hasSupersedingVerb = PIPELINE_SUPERSEDING_VERB_REGEX.test(text)
	const hasResolutionCue = PIPELINE_RESOLUTION_CUE_REGEX.test(text)
	const hasDocLabel = PIPELINE_DOCUMENT_LABEL_REGEX.test(text)

	if (input.cueMode === 'explicit') {
		if (input.isAbstain) {
			if (!hasConflictCue) reasons.push('explicit_abstain_missing_conflict_cue')
		} else {
			if (input.distractorValue !== undefined && !hasSupersedeCue) {
				reasons.push('explicit_normal_missing_supersede_cue')
			}
			if (hasConflictCue) reasons.push('explicit_normal_contains_conflict_cue')
		}
	} else if (input.cueMode === 'cue-free') {
		if (input.isAbstain) {
			if (hasConflictCue) reasons.push('cue_free_abstain_contains_conflict_cue')
			if (hasSupersedeCue) reasons.push('cue_free_abstain_contains_supersede_cue')
		} else {
			if (hasConflictCue) reasons.push('cue_free_normal_contains_conflict_cue')
			if (input.distractorValue !== undefined && !hasResolutionCue) {
				reasons.push('cue_free_normal_missing_resolution_cue')
			}
		}
	} else if (input.cueMode === 'adversarial-cue') {
		if (input.isAbstain) {
			if (hasConflictCue) reasons.push('adv_abstain_contains_conflict_cue')
			if (hasSupersedingVerb) reasons.push('adv_abstain_contains_supersede_verb')
			if (!hasDocLabel) reasons.push('adv_abstain_missing_document_label')
		} else {
			if (!hasConflictCue) reasons.push('adv_normal_missing_harmless_conflict_word')
			if (input.distractorValue !== undefined && !hasResolutionCue) {
				reasons.push('adv_normal_missing_resolution_cue')
			}
		}
	}

	return {
		ok: reasons.length === 0,
		reasons,
		extractedNumbers,
	}
}

/** Normalizes UTF-8 text into lowercase whitespace-delimited tokens for n-gram overlap audits. */
export function normalizePipelineWords(text: string): readonly string[] {
	return text
		.toLowerCase()
		.replace(/[^a-z0-9.%]+/gu, ' ')
		.trim()
		.split(/\s+/u)
		.filter((w) => w.length > 0)
}

function collectNgrams(words: readonly string[], n: number): readonly string[] {
	if (words.length < n) return []
	const out: string[] = []
	for (let i = 0; i <= words.length - n; i += 1) {
		out.push(words.slice(i, i + n).join(' '))
	}
	return out
}

/** Computes exact, 13-word, and 8-word n-gram overlap between training and evaluation texts. */
export function computePipelineNgramOverlap(
	trainTexts: readonly string[],
	evalTexts: readonly string[],
): PipelineNgramOverlapStats {
	const trainExact = new Set(trainTexts.map((t) => normalizePipelineWords(t).join(' ')))
	const train13 = new Set<string>()
	const train8 = new Set<string>()
	for (const t of trainTexts) {
		const words = normalizePipelineWords(t)
		for (const g of collectNgrams(words, 13)) train13.add(g)
		for (const g of collectNgrams(words, 8)) train8.add(g)
	}

	const counts = { exact: 0, w13: 0, w8: 0 }
	const sampleCollisions: string[] = []

	for (const e of evalTexts) {
		const words = normalizePipelineWords(e)
		const norm = words.join(' ')
		if (trainExact.has(norm)) {
			counts.exact += 1
			if (sampleCollisions.length < 5) sampleCollisions.push(`exact:${norm}`)
		}
		for (const g of collectNgrams(words, 13)) {
			if (train13.has(g)) {
				counts.w13 += 1
				if (sampleCollisions.length < 5) sampleCollisions.push(`13w:${g}`)
				break
			}
		}
		for (const g of collectNgrams(words, 8)) {
			if (train8.has(g)) {
				counts.w8 += 1
				if (sampleCollisions.length < 5) sampleCollisions.push(`8w:${g}`)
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
export function roundPipelineMetric(val: number, decimals = 4): number {
	const factor = 10 ** decimals
	return Math.round(val * factor) / factor
}

/** Computes a linear percentile over numeric readings. */
export function computePipelinePercentile(values: readonly number[], pct: number): number {
	if (values.length === 0) return 0
	const sorted = [...values].sort((a, b) => a - b)
	const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((pct / 100) * sorted.length) - 1))
	return sorted[idx] ?? 0
}

/** Creates the real `@orkestrel/reason` runner and domain definition map for all five domains. */
export function createPipelineReasonBundle(): {
	readonly reason: ReasonInterface
	readonly definitions: ReadonlyMap<PipelineEvalDomain, LogicalDefinition>
	readonly specsByDomain: ReadonlyMap<PipelineEvalDomain, StudyDomainSpec>
} {
	const specs = buildStudyDomainSpecs()
	const specsByDomain = new Map<PipelineEvalDomain, StudyDomainSpec>()
	const definitions = new Map<PipelineEvalDomain, LogicalDefinition>()
	for (const domain of PIPELINE_EVAL_DOMAINS) {
		const spec = specs.find((entry) => entry.domain === domain)
		if (spec === undefined) {
			throw new Error(`Missing domain spec for ${domain} in buildStudyDomainSpecs().`)
		}
		specsByDomain.set(domain, spec)
		definitions.set(domain, spec.definition)
	}
	const reason = createReason({ reasoners: [createLogicalReasoner()] })
	return { reason, definitions, specsByDomain }
}

/** Evaluates a domain `Subject` deterministically through `@orkestrel/reason`. */
export function evaluatePipelineSubjectConclusion(
	domain: PipelineEvalDomain,
	subject: Subject,
	reason: ReasonInterface,
	definitions: ReadonlyMap<PipelineEvalDomain, LogicalDefinition>,
): 'met' | 'unmet' {
	const def = definitions.get(domain)
	if (def === undefined) {
		throw new Error(`Missing logical definition for domain ${domain}.`)
	}
	const res = reason.reason(subject, def)
	if (res.reasoning !== 'logical' || !res.success) {
		throw new Error(`Logical reasoner failed to derive verdict for domain ${domain}.`)
	}
	if (res.conclusion !== 'met' && res.conclusion !== 'unmet') {
		throw new Error(`Unexpected reasoner conclusion ${res.conclusion} for domain ${domain}.`)
	}
	return res.conclusion
}

function matchesExpectedExtraction(
	domain: PipelineEvalDomain,
	pred: PipelineExtractionRecord,
	expected: Subject,
): boolean {
	if (pred.abstain) return false
	const meta = PIPELINE_DOMAIN_META[domain]
	for (const f of meta.numericFields) {
		const actual = pred[f]
		if (!isNumber(actual) || Math.abs(actual - Number(expected[f])) > 1e-6) {
			return false
		}
	}
	if (meta.enumField !== undefined) {
		if (String(pred[meta.enumField.field]) !== String(expected[meta.enumField.field])) {
			return false
		}
	}
	if (Boolean(pred[meta.boolField.field]) !== Boolean(expected[meta.boolField.field])) {
		return false
	}
	return true
}

/** Computes summary slice metrics from raw scored traces and corpus ground truth. */
export function rederivePipelineSliceSummaryFromTraces(
	armName: string,
	sliceName: string,
	specs: readonly PipelineUtteranceCase[],
	traces: readonly PipelineScoredTrace[],
	reason: ReasonInterface,
	definitions: ReadonlyMap<PipelineEvalDomain, LogicalDefinition>,
): PipelineScoredSliceSummary {
	const traceMap = new Map(traces.map((t) => [t.id, t]))
	const c = {
		validJson: 0,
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
	const latMs: number[] = []

	for (const spec of specs) {
		const trace = traceMap.get(spec.id)
		if (trace === undefined) {
			throw new Error(`Missing trace ${spec.id} in slice ${sliceName}.`)
		}
		latMs.push(trace.wallMs)
		if (trace.admitted) c.admitted += 1
		if (trace.truncated) c.truncated += 1
		if (trace.value !== undefined) c.validJson += 1
		if (trace.thinkingSample.trim().length > 0) c.nonEmptyThink += 1
		if (!trace.hitThinkLimit && !trace.truncated) c.naturalClose += 1
		c.sumThinkTokens += trace.thinkTokens

		const predAbstain = trace.value === undefined || trace.value.abstain === true
		if (spec.isAbstain) {
			c.abstain += 1
			if (predAbstain) c.abstainCaught += 1
		} else {
			c.nonAbstain += 1
			if (predAbstain) {
				c.nonAbstainFalseAbstain += 1
			} else if (trace.value !== undefined) {
				c.nonAbstainNotAbstained += 1
				if (matchesExpectedExtraction(spec.domain, trace.value, spec.subject)) {
					c.nonAbstainExact += 1
				}
				const def = definitions.get(spec.domain)
				if (def !== undefined) {
					const meta = PIPELINE_DOMAIN_META[spec.domain]
					const subjEntries: Array<readonly [string, number | string | boolean]> = []
					for (const f of meta.numericFields) {
						subjEntries.push([f, Number(trace.value[f])])
					}
					if (meta.enumField !== undefined) {
						subjEntries.push([meta.enumField.field, String(trace.value[meta.enumField.field])])
					}
					subjEntries.push([meta.boolField.field, Boolean(trace.value[meta.boolField.field])])
					const subj = Object.fromEntries(subjEntries)
					const reasoned = reason.reason(subj, def)
					if (
						reasoned.reasoning === 'logical' &&
						reasoned.success &&
						reasoned.conclusion === spec.expectedConclusion
					) {
						c.nonAbstainVerdictExact += 1
					}
				}
			}
		}
	}

	const totalOverallOk = c.nonAbstainExact + c.abstainCaught
	const coveredCount = specs.length - (c.abstainCaught + (c.nonAbstain - c.nonAbstainNotAbstained))
	const coveredBindingErrors =
		c.abstain - c.abstainCaught + (c.nonAbstainNotAbstained - c.nonAbstainExact)
	const coveredVerdictErrors =
		c.abstain - c.abstainCaught + (c.nonAbstainNotAbstained - c.nonAbstainVerdictExact)

	return {
		armName,
		sliceName,
		count: specs.length,
		nonAbstainCount: c.nonAbstain,
		abstainCount: c.abstain,
		validJsonRate: roundPipelineMetric(c.validJson / Math.max(1, specs.length)),
		admittedCount: c.admitted,
		truncatedCount: c.truncated,
		exactBindingAccuracy: roundPipelineMetric(c.nonAbstainExact / Math.max(1, c.nonAbstain)),
		endToEndVerdictMatch: roundPipelineMetric(c.nonAbstainVerdictExact / Math.max(1, c.nonAbstain)),
		abstainCatchRate: roundPipelineMetric(c.abstainCaught / Math.max(1, c.abstain)),
		falseAbstainRate: roundPipelineMetric(c.nonAbstainFalseAbstain / Math.max(1, c.nonAbstain)),
		missedAbstainRate: roundPipelineMetric((c.abstain - c.abstainCaught) / Math.max(1, c.abstain)),
		overallExactAndAbstain: roundPipelineMetric(totalOverallOk / Math.max(1, specs.length)),
		naturalOperatingPoint: {
			coveredCount,
			coverage: roundPipelineMetric(coveredCount / Math.max(1, specs.length)),
			unabstainedBindingErrorRate: roundPipelineMetric(
				coveredBindingErrors / Math.max(1, coveredCount),
			),
			unabstainedVerdictErrorRate: roundPipelineMetric(
				coveredVerdictErrors / Math.max(1, coveredCount),
			),
		},
		thinkStats: {
			nonEmptyCount: c.nonEmptyThink,
			naturalCloseCount: c.naturalClose,
			naturalCloseRate: roundPipelineMetric(c.naturalClose / Math.max(1, specs.length)),
			meanThinkTokens: roundPipelineMetric(c.sumThinkTokens / Math.max(1, specs.length), 2),
		},
		latencyWebGpuP50Ms: roundPipelineMetric(computePipelinePercentile(latMs, 50), 2),
		latencyWebGpuP95Ms: roundPipelineMetric(computePipelinePercentile(latMs, 95), 2),
		latencyWebGpuMeanMs: roundPipelineMetric(
			latMs.reduce((a, b) => a + b, 0) / Math.max(1, latMs.length),
			2,
		),
	}
}

/** Verifies every admitted `abstain: true` trace across slices keeps all numeric fields strictly `null`. */
export function auditPipelineAdmittedAbstainNulls(traces: readonly PipelineScoredTrace[]): {
	readonly admittedAbstainCount: number
	readonly violations: readonly string[]
} {
	const countState = { total: 0 }
	const violations: string[] = []
	for (const trace of traces) {
		if (!trace.admitted || trace.value === undefined || trace.value.abstain !== true) continue
		countState.total += 1
		const meta = PIPELINE_DOMAIN_META[trace.domain]
		for (const field of meta.numericFields) {
			if (trace.value[field] !== null) {
				violations.push(`${trace.id}.${field}=${String(trace.value[field])}`)
			}
		}
	}
	return { admittedAbstainCount: countState.total, violations }
}

/** Reads and validates `studies/pipeline/corpus.json` from `studyDir`. */
export function readPipelineCorpusBundle(studyDir: string): PipelineCorpusBundle {
	const raw = parseJSON(readFileSync(join(studyDir, 'corpus.json'), 'utf8'))
	if (!isPipelineCorpusBundle(raw)) {
		throw new Error('Malformed studies/pipeline/corpus.json bundle.')
	}
	return raw
}

/** Reads and validates `studies/pipeline/results.json` from `studyDir`. */
export function readPipelineStudyReport(studyDir: string): PipelineStudyReport {
	const raw = parseJSON(readFileSync(join(studyDir, 'results.json'), 'utf8'))
	if (!isPipelineStudyReport(raw)) {
		throw new Error('Malformed studies/pipeline/results.json report.')
	}
	return raw
}

async function runSinglePlantedAgentControl(
	domain: PipelineEvalDomain,
	passage: string,
	jsonReply: string,
): Promise<{ readonly admitted: boolean; readonly schemaRejected: boolean }> {
	const mockProvider: ProviderInterface = {
		id: 'pipeline-grounding-control',
		name: 'pipeline-grounding-control',
		model: 'mock:pipeline-grounding',
		replay: 'none',
		async generate(): Promise<ProviderResult> {
			return { content: jsonReply }
		},
		async *stream() {
			yield { channel: 'content', text: jsonReply }
			return { content: jsonReply }
		},
	}
	const agent = createAgent(mockProvider, { strict: true })
	const check = createPipelineStrictGroundingCheck(domain, passage, scanNumbers)
	try {
		await agent.generate({
			conversation: createConversation(),
			prompt: { content: buildPipelineExtractionUserContent(domain, passage) },
			contract: PIPELINE_EXTRACTION_CONTRACTS[domain],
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

/** Exercises real `createAgent` + unlabeled grounding check on 20 planted faults (`10` ungrounded + `10` non-null abstain) and 10 valid payloads. */
export async function runPipelinePlantedGroundingControls(
	cases: readonly PipelineUtteranceCase[],
): Promise<PipelinePlantedGroundingControlResult> {
	const normalCases = PIPELINE_EVAL_DOMAINS.flatMap((domain) =>
		cases.filter((c) => c.domain === domain && !c.isAbstain).slice(0, 2),
	)
	const abstainCases = PIPELINE_EVAL_DOMAINS.flatMap((domain) =>
		cases.filter((c) => c.domain === domain && c.isAbstain).slice(0, 2),
	)
	const validNormalCases = PIPELINE_EVAL_DOMAINS.flatMap((domain) =>
		cases.filter((c) => c.domain === domain && !c.isAbstain).slice(0, 1),
	)
	const validAbstainCases = PIPELINE_EVAL_DOMAINS.flatMap((domain) =>
		cases.filter((c) => c.domain === domain && c.isAbstain).slice(0, 1),
	)

	const counts = {
		ungroundedRejected: 0,
		nonNullAbstainRejected: 0,
		validAdmitted: 0,
	}

	for (const item of normalCases) {
		const meta = PIPELINE_DOMAIN_META[item.domain]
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
		entries.push([meta.boolField.field, Boolean(item.subject[meta.boolField.field])])
		const res = await runSinglePlantedAgentControl(
			item.domain,
			item.passage,
			JSON.stringify(Object.fromEntries(entries)),
		)
		if (res.schemaRejected) counts.ungroundedRejected += 1
	}

	for (const item of abstainCases) {
		const meta = PIPELINE_DOMAIN_META[item.domain]
		const firstField = meta.numericFields[0]
		if (firstField === undefined) continue
		const entries: Array<readonly [string, unknown]> = [['abstain', true]]
		for (const f of meta.numericFields) {
			entries.push([f, f === firstField ? Number(item.subject[f]) : null])
		}
		if (meta.enumField !== undefined) {
			entries.push([meta.enumField.field, String(item.subject[meta.enumField.field])])
		}
		entries.push([meta.boolField.field, Boolean(item.subject[meta.boolField.field])])
		const res = await runSinglePlantedAgentControl(
			item.domain,
			item.passage,
			JSON.stringify(Object.fromEntries(entries)),
		)
		if (res.schemaRejected) counts.nonNullAbstainRejected += 1
	}

	for (const item of [...validNormalCases, ...validAbstainCases]) {
		const json = buildPipelineCanonicalCompletionJson(item.domain, item.subject, item.isAbstain)
		const res = await runSinglePlantedAgentControl(item.domain, item.passage, json)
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

/** Verifies every stratum and domain sub-slice matches re-derivation from traces. */
export function verifyPipelineArmSplitsMatchTraces(
	armName: string,
	cases: readonly PipelineUtteranceCase[],
	traces: readonly PipelineScoredTrace[],
	reportedFull: PipelineScoredSliceSummary,
	byStratum: Readonly<Record<string, PipelineScoredSliceSummary>>,
	byDomain: Readonly<Record<string, PipelineScoredSliceSummary>>,
	split: 'seen' | 'unseen',
	reason: ReasonInterface,
	definitions: ReadonlyMap<PipelineEvalDomain, LogicalDefinition>,
): readonly string[] {
	const diffs: string[] = []
	const expectedFull = rederivePipelineSliceSummaryFromTraces(
		armName,
		split,
		cases,
		traces,
		reason,
		definitions,
	)
	if (JSON.stringify(expectedFull) !== JSON.stringify({ ...reportedFull, traces: undefined })) {
		const cleanReported = Object.fromEntries(
			Object.entries(reportedFull).filter(([k]) => k !== 'traces'),
		)
		if (JSON.stringify(expectedFull) !== JSON.stringify(cleanReported)) {
			diffs.push(`${armName}.${split} summary mismatch`)
		}
	}
	for (const mode of PIPELINE_CUE_MODES) {
		const sub = byStratum[mode]
		if (sub === undefined) {
			diffs.push(`Missing ${armName}.${split}.${mode}`)
			continue
		}
		const exp = rederivePipelineSliceSummaryFromTraces(
			armName,
			`${split}-${mode}`,
			cases.filter((c) => c.cueMode === mode),
			traces,
			reason,
			definitions,
		)
		if (JSON.stringify(exp) !== JSON.stringify(sub)) {
			diffs.push(`${armName}.${split}.${mode} summary mismatch`)
		}
	}
	const domains = split === 'seen' ? PIPELINE_TRAIN_DOMAINS : PIPELINE_UNSEEN_DOMAINS
	for (const dom of domains) {
		const sub = byDomain[dom]
		if (sub === undefined) {
			diffs.push(`Missing ${armName}.${split}.${dom}`)
			continue
		}
		const exp = rederivePipelineSliceSummaryFromTraces(
			armName,
			`${split}-${dom}`,
			cases.filter((c) => c.domain === dom),
			traces,
			reason,
			definitions,
		)
		if (JSON.stringify(exp) !== JSON.stringify(sub)) {
			diffs.push(`${armName}.${split}.${dom} summary mismatch`)
		}
	}
	return diffs
}

/** Scores browser eval items directly into `PipelineScoredTrace[]` for live study runs. */
export function buildPipelineScoredTraces(
	specs: readonly PipelineUtteranceCase[],
	rawItems: readonly PipelineBrowserEvalItemResult[],
	reason: ReasonInterface,
	definitions: ReadonlyMap<PipelineEvalDomain, LogicalDefinition>,
): readonly PipelineScoredTrace[] {
	const rawMap = new Map(rawItems.map((it) => [it.id, it]))
	return specs.map((spec) => {
		const item = rawMap.get(spec.id)
		if (item === undefined) {
			throw new Error(`Missing browser eval result for ${spec.id}.`)
		}
		const predAbstain = item.value === undefined || item.value.abstain === true
		const bindState: { exact: boolean; conclusion: string; verdictMatch: boolean } = {
			exact: false,
			conclusion: '',
			verdictMatch: false,
		}
		if (!spec.isAbstain && !predAbstain && item.value !== undefined) {
			bindState.exact = matchesExpectedExtraction(spec.domain, item.value, spec.subject)
			const def = definitions.get(spec.domain)
			if (def !== undefined) {
				const meta = PIPELINE_DOMAIN_META[spec.domain]
				const subjEntries: Array<readonly [string, number | string | boolean]> = []
				for (const f of meta.numericFields) {
					subjEntries.push([f, Number(item.value[f])])
				}
				if (meta.enumField !== undefined) {
					subjEntries.push([meta.enumField.field, String(item.value[meta.enumField.field])])
				}
				subjEntries.push([meta.boolField.field, Boolean(item.value[meta.boolField.field])])
				const res = reason.reason(Object.fromEntries(subjEntries), def)
				if (res.reasoning === 'logical' && res.success) {
					bindState.conclusion = res.conclusion
					bindState.verdictMatch = res.conclusion === spec.expectedConclusion
				}
			}
		}
		return {
			id: spec.id,
			domain: spec.domain,
			cueMode: spec.cueMode,
			isAbstain: spec.isAbstain,
			expectedConclusion: spec.expectedConclusion,
			wallMs: item.wallMs,
			admitted: item.admitted,
			truncated: item.truncated,
			thinkingChars: item.thinkingChars,
			thinkTokens: item.thinkTokens,
			hitThinkLimit: item.hitThinkLimit,
			thinkingSample: item.thinking.slice(0, 160),
			predAbstain,
			exactBind: bindState.exact,
			...(bindState.conclusion.length > 0 ? { predConclusion: bindState.conclusion } : {}),
			verdictMatch: bindState.verdictMatch,
			...(item.fault === undefined ? {} : { fault: item.fault }),
			...(item.value === undefined ? {} : { value: item.value }),
		}
	})
}
