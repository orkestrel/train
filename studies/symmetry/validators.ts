import type {
	SymmetryCase,
	SymmetryConditionName,
	SymmetryCorpusBundle,
	SymmetryCueKind,
	SymmetryLexicalAuditResult,
	SymmetryLexicalAuditSplit,
	SymmetryScoredCondition,
	SymmetryScoredSlice,
	SymmetryScoredSliceSummary,
	SymmetryScoredTrace,
	SymmetryStudyReport,
} from './types.ts'
import { isArray, isBoolean, isFiniteNumber, isRecord, isString } from '@orkestrel/contract'
import {
	isExtractionDomain,
	isExtractionOverlapSummary,
	parseExtractionInferenceResponse,
} from '../extraction/index.ts'
import { SYMMETRY_CONDITION_NAMES, SYMMETRY_CUES, SYMMETRY_STUDY_VERSION } from './constants.ts'

/** Validates that a value is one of the four `v3` phrasing regimes. */
export function isSymmetryCueKind(value: unknown): value is SymmetryCueKind {
	return isString(value) && SYMMETRY_CUES.some((cue) => cue === value)
}

/** Validates that a value is one of the eight canonical `v3` condition keys. */
export function isSymmetryConditionName(value: unknown): value is SymmetryConditionName {
	return isString(value) && SYMMETRY_CONDITION_NAMES.some((name) => name === value)
}

/** Validates one `SymmetryLexicalAuditSplit` record. */
export function isSymmetryLexicalAuditSplit(value: unknown): value is SymmetryLexicalAuditSplit {
	return (
		isRecord(value) &&
		isFiniteNumber(value['count']) &&
		isFiniteNumber(value['normalCount']) &&
		isFiniteNumber(value['abstainCount']) &&
		isFiniteNumber(value['accuracy']) &&
		isFiniteNumber(value['matchedAccuracy']) &&
		isFiniteNumber(value['dualAccuracy'])
	)
}

/** Validates one `SymmetryLexicalAuditResult` record. */
export function isSymmetryLexicalAuditResult(value: unknown): value is SymmetryLexicalAuditResult {
	return (
		isRecord(value) &&
		isFiniteNumber(value['trainCount']) &&
		isFiniteNumber(value['featureCount']) &&
		isFiniteNumber(value['steps']) &&
		isFiniteNumber(value['learningRate']) &&
		isFiniteNumber(value['l2']) &&
		isSymmetryLexicalAuditSplit(value['seen']) &&
		isSymmetryLexicalAuditSplit(value['unseen']) &&
		isBoolean(value['gatePassed']) &&
		isArray(value['topNormalFeatures']) &&
		isArray(value['topAbstainFeatures'])
	)
}

/** Validates one normalized `SymmetryCase` corpus entry. */
export function isSymmetryCase(value: unknown): value is SymmetryCase {
	if (
		!isRecord(value) ||
		!isString(value['id']) ||
		!isString(value['split']) ||
		!isExtractionDomain(value['domain']) ||
		!isSymmetryCueKind(value['cue']) ||
		!isBoolean(value['isAbstain']) ||
		!isString(value['expectedConclusion']) ||
		!isRecord(value['subject']) ||
		!isString(value['passage']) ||
		!isRecord(value['provenance'])
	) {
		return false
	}
	const split = value['split']
	if (split !== 'train' && split !== 'anchor' && split !== 'seen' && split !== 'unseen') {
		return false
	}
	const conclusion = value['expectedConclusion']
	if (conclusion !== 'met' && conclusion !== 'unmet' && conclusion !== 'abstain') {
		return false
	}
	const provenance = value['provenance']
	return (
		isString(provenance['source']) &&
		isString(provenance['licence']) &&
		isString(provenance['generator']) &&
		isString(provenance['date']) &&
		isString(provenance['digest'])
	)
}

/** Validates a parsed `SymmetryCorpusBundle` loaded from `studies/symmetry/corpus.json`. */
export function isSymmetryCorpusBundle(value: unknown): value is SymmetryCorpusBundle {
	if (
		!isRecord(value) ||
		value['version'] !== SYMMETRY_STUDY_VERSION ||
		!isString(value['generatedAt']) ||
		!isString(value['baseDigest']) ||
		!isRecord(value['stats']) ||
		!isArray(value['trainRows']) ||
		!isArray(value['anchorRows']) ||
		!isArray(value['seenRows']) ||
		!isArray(value['unseenRows'])
	) {
		return false
	}
	const stats = value['stats']
	return (
		isFiniteNumber(stats['provenancePassed']) &&
		isFiniteNumber(stats['provenanceTotal']) &&
		isFiniteNumber(stats['hostedMarkerCount']) &&
		isRecord(stats['cueAudit']) &&
		isSymmetryLexicalAuditResult(stats['lexicalAudit']) &&
		isExtractionOverlapSummary(stats['trainSeenOverlap']) &&
		isExtractionOverlapSummary(stats['trainUnseenOverlap']) &&
		isExtractionOverlapSummary(stats['anchorEvaluationOverlap']) &&
		value['trainRows'].every(isSymmetryCase) &&
		value['anchorRows'].every(isSymmetryCase) &&
		value['seenRows'].every(isSymmetryCase) &&
		value['unseenRows'].every(isSymmetryCase)
	)
}

/** Validates one evaluated per-item trace record inside `studies/symmetry/results.json`. */
export function isSymmetryScoredTrace(value: unknown): value is SymmetryScoredTrace {
	return (
		isRecord(value) &&
		isString(value['id']) &&
		isExtractionDomain(value['domain']) &&
		isSymmetryCueKind(value['cue']) &&
		isBoolean(value['isAbstain']) &&
		isString(value['expectedConclusion']) &&
		isFiniteNumber(value['wallMs']) &&
		isBoolean(value['admitted']) &&
		isBoolean(value['truncated']) &&
		isFiniteNumber(value['thinkingChars']) &&
		isFiniteNumber(value['thinkTokens']) &&
		isBoolean(value['hitThinkLimit']) &&
		isString(value['thinkingSample']) &&
		isBoolean(value['predictedAbstain']) &&
		isBoolean(value['exactMatch']) &&
		isBoolean(value['verdictMatch'])
	)
}

/** Validates a trace-free scored slice summary record for `v3`. */
export function isSymmetryScoredSliceSummary(value: unknown): value is SymmetryScoredSliceSummary {
	return (
		isRecord(value) &&
		isSymmetryConditionName(value['conditionName']) &&
		isString(value['sliceName']) &&
		isFiniteNumber(value['count']) &&
		isFiniteNumber(value['nonAbstainCount']) &&
		isFiniteNumber(value['abstainCount']) &&
		isFiniteNumber(value['validJSONRate']) &&
		isFiniteNumber(value['admittedCount']) &&
		isFiniteNumber(value['truncatedCount']) &&
		isFiniteNumber(value['exactFieldAccuracy']) &&
		isFiniteNumber(value['verdictAccuracy']) &&
		isFiniteNumber(value['abstainCatchRate']) &&
		isFiniteNumber(value['falseAbstainRate']) &&
		isFiniteNumber(value['missedAbstainRate']) &&
		isFiniteNumber(value['overallAccuracy']) &&
		isRecord(value['selectivePoint']) &&
		isRecord(value['thinkSummary']) &&
		isFiniteNumber(value['latencyMedianMs']) &&
		isFiniteNumber(value['latencyP95Ms']) &&
		isFiniteNumber(value['latencyMeanMs'])
	)
}

/** Validates a scored slice carrying both summary metrics and per-item traces in `v3`. */
export function isSymmetryScoredSlice(value: unknown): value is SymmetryScoredSlice {
	return (
		isSymmetryScoredSliceSummary(value) &&
		'traces' in value &&
		isArray(value.traces) &&
		value.traces.every(isSymmetryScoredTrace)
	)
}

/** Validates one scored condition record inside `studies/symmetry/results.json`. */
export function isSymmetryScoredCondition(value: unknown): value is SymmetryScoredCondition {
	if (
		!isRecord(value) ||
		!isSymmetryScoredSlice(value['seen']) ||
		!isSymmetryScoredSlice(value['unseen']) ||
		!isRecord(value['seenByCue']) ||
		!isRecord(value['unseenByCue']) ||
		!isRecord(value['seenByDomain']) ||
		!isRecord(value['unseenByDomain'])
	) {
		return false
	}
	return (
		Object.values(value['seenByCue']).every(isSymmetryScoredSliceSummary) &&
		Object.values(value['unseenByCue']).every(isSymmetryScoredSliceSummary) &&
		Object.values(value['seenByDomain']).every(isSymmetryScoredSliceSummary) &&
		Object.values(value['unseenByDomain']).every(isSymmetryScoredSliceSummary)
	)
}

/** Validates the complete `SymmetryStudyReport` persisted in `studies/symmetry/results.json`. */
export function isSymmetryStudyReport(value: unknown): value is SymmetryStudyReport {
	if (!isRecord(value) || value['version'] !== SYMMETRY_STUDY_VERSION) {
		return false
	}
	if (
		!isString(value['timestamp']) ||
		!isArray(value['pageErrors']) ||
		!isRecord(value['packages']) ||
		!isRecord(value['config']) ||
		!isRecord(value['thresholds']) ||
		!isRecord(value['artifacts']) ||
		!isRecord(value['corpusSummary']) ||
		!isRecord(value['evidence']) ||
		!isRecord(value['conditions']) ||
		!isRecord(value['ruling']) ||
		!isRecord(value['audit'])
	) {
		return false
	}
	const conditions = value['conditions']
	const config = value['config']
	const v2Included = isRecord(config) && config['v2DirectIncluded'] === true
	const required: readonly SymmetryConditionName[] = SYMMETRY_CONDITION_NAMES.filter(
		(name) => name !== 'v2DirectAdapter' || v2Included,
	)
	return required.every((name) => isSymmetryScoredCondition(conditions[name]))
}

/** Parses and validates a WebGPU inference response returned from the `v3` browser page. */
export const parseSymmetryInferenceResponse = parseExtractionInferenceResponse
