import type {
	ExtractionConditionName,
	ExtractionCorpusBundle,
	ExtractionCueKind,
	ExtractionDomain,
	ExtractionInferenceItem,
	ExtractionInferenceResponse,
	ExtractionOverlapSummary,
	ExtractionScoredCondition,
	ExtractionScoredSlice,
	ExtractionScoredSliceSummary,
	ExtractionScoredTrace,
	ExtractionStudyReport,
	ExtractionCase,
} from './types.ts'
import {
	isArray,
	isBoolean,
	isFiniteNumber,
	isNumber,
	isRecord,
	isString,
} from '@orkestrel/contract'
import {
	EXTRACTION_CONDITION_NAMES,
	EXTRACTION_CUES,
	EXTRACTION_DOMAINS,
	EXTRACTION_STUDY_VERSION,
} from './constants.ts'

/** Validates that a value is one of the five extraction domains. */
export function isExtractionDomain(value: unknown): value is ExtractionDomain {
	return isString(value) && EXTRACTION_DOMAINS.some((domain) => domain === value)
}

/** Validates that a value is one of the three phrasing regimes (`explicit`, `implicit`, `decoy`). */
export function isExtractionCueKind(value: unknown): value is ExtractionCueKind {
	return isString(value) && EXTRACTION_CUES.some((cue) => cue === value)
}

/** Validates that a value is one of the eight canonical condition keys. */
export function isExtractionConditionName(value: unknown): value is ExtractionConditionName {
	return isString(value) && EXTRACTION_CONDITION_NAMES.some((name) => name === value)
}

/** Validates one `ExtractionOverlapSummary` summary record. */
export function isExtractionOverlapSummary(value: unknown): value is ExtractionOverlapSummary {
	return (
		isRecord(value) &&
		isFiniteNumber(value['exactCollisions']) &&
		isFiniteNumber(value['thirteenWordCollisions']) &&
		isFiniteNumber(value['eightWordCollisions']) &&
		isArray(value['sampleCollisions']) &&
		value['sampleCollisions'].every(isString)
	)
}

/** Validates one normalized `ExtractionCase` corpus entry. */
export function isExtractionCase(value: unknown): value is ExtractionCase {
	if (
		!isRecord(value) ||
		!isString(value['id']) ||
		!isString(value['split']) ||
		!isExtractionDomain(value['domain']) ||
		!isExtractionCueKind(value['cue']) ||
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

/** Validates a parsed `ExtractionCorpusBundle` loaded from `studies/extraction/corpus.json`. */
export function isExtractionCorpusBundle(value: unknown): value is ExtractionCorpusBundle {
	if (
		!isRecord(value) ||
		(value['mode'] !== 'pilot' && value['mode'] !== 'full') ||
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
		isExtractionOverlapSummary(stats['trainSeenOverlap']) &&
		isExtractionOverlapSummary(stats['trainUnseenOverlap']) &&
		isExtractionOverlapSummary(stats['anchorEvaluationOverlap']) &&
		value['trainRows'].every(isExtractionCase) &&
		value['anchorRows'].every(isExtractionCase) &&
		value['seenRows'].every(isExtractionCase) &&
		value['unseenRows'].every(isExtractionCase)
	)
}

/** Validates one evaluated per-item trace record inside `studies/extraction/results.json`. */
export function isExtractionScoredTrace(value: unknown): value is ExtractionScoredTrace {
	return (
		isRecord(value) &&
		isString(value['id']) &&
		isExtractionDomain(value['domain']) &&
		isExtractionCueKind(value['cue']) &&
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

/** Validates a trace-free scored slice summary record. */
export function isExtractionScoredSliceSummary(
	value: unknown,
): value is ExtractionScoredSliceSummary {
	return (
		isRecord(value) &&
		isExtractionConditionName(value['conditionName']) &&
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

/** Validates a scored slice carrying both summary metrics and per-item traces. */
export function isExtractionScoredSlice(value: unknown): value is ExtractionScoredSlice {
	return (
		isExtractionScoredSliceSummary(value) &&
		'traces' in value &&
		isArray(value.traces) &&
		value.traces.every(isExtractionScoredTrace)
	)
}

/** Validates one scored condition record inside `studies/extraction/results.json`. */
export function isExtractionScoredCondition(value: unknown): value is ExtractionScoredCondition {
	if (
		!isRecord(value) ||
		!isExtractionScoredSlice(value['seen']) ||
		!isExtractionScoredSlice(value['unseen']) ||
		!isRecord(value['seenByCue']) ||
		!isRecord(value['unseenByCue']) ||
		!isRecord(value['seenByDomain']) ||
		!isRecord(value['unseenByDomain'])
	) {
		return false
	}
	return (
		Object.values(value['seenByCue']).every(isExtractionScoredSliceSummary) &&
		Object.values(value['unseenByCue']).every(isExtractionScoredSliceSummary) &&
		Object.values(value['seenByDomain']).every(isExtractionScoredSliceSummary) &&
		Object.values(value['unseenByDomain']).every(isExtractionScoredSliceSummary)
	)
}

/** Validates the complete `ExtractionStudyReport` persisted in `studies/extraction/results.json`. */
export function isExtractionStudyReport(value: unknown): value is ExtractionStudyReport {
	if (!isRecord(value) || value['version'] !== EXTRACTION_STUDY_VERSION) {
		return false
	}
	if (
		!isString(value['timestamp']) ||
		(value['mode'] !== 'pilot' && value['mode'] !== 'full') ||
		!isArray(value['pageErrors']) ||
		!isRecord(value['packages']) ||
		!isRecord(value['config']) ||
		!isRecord(value['thresholds']) ||
		!isRecord(value['artifacts']) ||
		!isRecord(value['corpusSummary']) ||
		!isRecord(value['symbolic']) ||
		!isRecord(value['evidence']) ||
		!isRecord(value['conditions']) ||
		!isRecord(value['ruling']) ||
		!isRecord(value['audit'])
	) {
		return false
	}
	const conditions = value['conditions']
	return EXTRACTION_CONDITION_NAMES.every((name) => isExtractionScoredCondition(conditions[name]))
}

/** Parses and validates a WebGPU `ExtractionInferenceResponse` returned from the browser page. */
export function parseExtractionInferenceResponse(raw: unknown): ExtractionInferenceResponse {
	if (!isRecord(raw) || !isString(raw['base']) || !isArray(raw['items'])) {
		throw new Error('Malformed ExtractionInferenceResponse.')
	}
	const items: ExtractionInferenceItem[] = raw['items'].map((entry) => {
		if (
			!isRecord(entry) ||
			!isString(entry['id']) ||
			!isExtractionDomain(entry['domain']) ||
			!isNumber(entry['wallMs']) ||
			!isString(entry['thinking']) ||
			!isNumber(entry['thinkingChars']) ||
			!isNumber(entry['thinkTokens']) ||
			!isBoolean(entry['hitThinkLimit']) ||
			!isString(entry['content']) ||
			!isBoolean(entry['truncated']) ||
			!isBoolean(entry['admitted'])
		) {
			throw new Error('Malformed ExtractionInferenceItem.')
		}
		const valRaw = entry['value']
		const value =
			isRecord(valRaw) && isBoolean(valRaw['abstain'])
				? { ...valRaw, abstain: valRaw['abstain'] }
				: undefined
		return {
			id: entry['id'],
			domain: entry['domain'],
			wallMs: entry['wallMs'],
			thinking: entry['thinking'],
			thinkingChars: entry['thinkingChars'],
			thinkTokens: entry['thinkTokens'],
			hitThinkLimit: entry['hitThinkLimit'],
			content: entry['content'],
			truncated: entry['truncated'],
			admitted: entry['admitted'],
			...(value === undefined ? {} : { value }),
			...(isString(entry['fault']) ? { fault: entry['fault'] } : {}),
		}
	})
	return { base: raw['base'], items }
}
