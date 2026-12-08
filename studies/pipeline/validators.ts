import type {
	PipelineCorpusBundle,
	PipelineCueMode,
	PipelineEvalDomain,
	PipelineNgramOverlapStats,
	PipelineScoredArm,
	PipelineScoredSlice,
	PipelineScoredSliceSummary,
	PipelineScoredTrace,
	PipelineStudyReport,
	PipelineUtteranceCase,
} from './types.ts'
import { isArray, isBoolean, isFiniteNumber, isRecord, isString } from '@orkestrel/contract'
import { PIPELINE_CUE_MODES, PIPELINE_EVAL_DOMAINS, PIPELINE_STUDY_VERSION } from './constants.ts'

/** Validates that a value is one of the five evaluated pipeline domains. */
export function isPipelineEvalDomain(value: unknown): value is PipelineEvalDomain {
	return isString(value) && PIPELINE_EVAL_DOMAINS.some((domain) => domain === value)
}

/** Validates that a value is one of the three cue regimes (`explicit`, `cue-free`, `adversarial-cue`). */
export function isPipelineCueMode(value: unknown): value is PipelineCueMode {
	return isString(value) && PIPELINE_CUE_MODES.some((mode) => mode === value)
}

/** Validates one `PipelineNgramOverlapStats` summary record. */
export function isPipelineNgramOverlapStats(value: unknown): value is PipelineNgramOverlapStats {
	return (
		isRecord(value) &&
		isFiniteNumber(value['exactCollisions']) &&
		isFiniteNumber(value['thirteenWordCollisions']) &&
		isFiniteNumber(value['eightWordCollisions']) &&
		isArray(value['sampleCollisions']) &&
		value['sampleCollisions'].every(isString)
	)
}

/** Validates one normalized `PipelineUtteranceCase` corpus entry. */
export function isPipelineUtteranceCase(value: unknown): value is PipelineUtteranceCase {
	if (
		!isRecord(value) ||
		!isString(value['id']) ||
		!isString(value['split']) ||
		!isPipelineEvalDomain(value['domain']) ||
		!isPipelineCueMode(value['cueMode']) ||
		!isBoolean(value['isAbstain']) ||
		!isString(value['expectedConclusion']) ||
		!isRecord(value['subject']) ||
		!isString(value['passage']) ||
		!isRecord(value['provenance'])
	) {
		return false
	}
	const split = value['split']
	if (
		split !== 'train' &&
		split !== 'eval-seen' &&
		split !== 'eval-unseen' &&
		split !== 'train-clean-anchor'
	) {
		return false
	}
	const conclusion = value['expectedConclusion']
	if (conclusion !== 'met' && conclusion !== 'unmet' && conclusion !== 'abstain') {
		return false
	}
	const prov = value['provenance']
	return (
		isString(prov['source']) &&
		isString(prov['licence']) &&
		isString(prov['generator']) &&
		isString(prov['date']) &&
		isString(prov['digest'])
	)
}

/** Validates a parsed `PipelineCorpusBundle` loaded from `studies/pipeline/corpus.json`. */
export function isPipelineCorpusBundle(value: unknown): value is PipelineCorpusBundle {
	if (
		!isRecord(value) ||
		(value['mode'] !== 'pilot' && value['mode'] !== 'full') ||
		!isString(value['generatedAt']) ||
		!isString(value['qwenDigest']) ||
		!isRecord(value['stats']) ||
		!isArray(value['trainRows']) ||
		!isArray(value['trainCleanAnchors']) ||
		!isArray(value['evalSeen']) ||
		!isArray(value['evalUnseen'])
	) {
		return false
	}
	const stats = value['stats']
	return (
		isFiniteNumber(stats['provenancePassed']) &&
		isFiniteNumber(stats['provenanceTotal']) &&
		isFiniteNumber(stats['hostedMarkerCount']) &&
		isRecord(stats['cueAudit']) &&
		isPipelineNgramOverlapStats(stats['trainVsEvalSeenOverlap']) &&
		isPipelineNgramOverlapStats(stats['trainVsEvalUnseenOverlap']) &&
		isPipelineNgramOverlapStats(stats['trainCleanAnchorOverlapWithEval']) &&
		value['trainRows'].every(isPipelineUtteranceCase) &&
		value['trainCleanAnchors'].every(isPipelineUtteranceCase) &&
		value['evalSeen'].every(isPipelineUtteranceCase) &&
		value['evalUnseen'].every(isPipelineUtteranceCase)
	)
}

/** Validates one evaluated per-item trace record inside `studies/pipeline/results.json`. */
export function isPipelineScoredTrace(value: unknown): value is PipelineScoredTrace {
	return (
		isRecord(value) &&
		isString(value['id']) &&
		isPipelineEvalDomain(value['domain']) &&
		isPipelineCueMode(value['cueMode']) &&
		isBoolean(value['isAbstain']) &&
		isString(value['expectedConclusion']) &&
		isFiniteNumber(value['wallMs']) &&
		isBoolean(value['admitted']) &&
		isBoolean(value['truncated']) &&
		isFiniteNumber(value['thinkingChars']) &&
		isFiniteNumber(value['thinkTokens']) &&
		isBoolean(value['hitThinkLimit']) &&
		isString(value['thinkingSample']) &&
		isBoolean(value['predAbstain']) &&
		isBoolean(value['exactBind']) &&
		isBoolean(value['verdictMatch'])
	)
}

/** Validates a trace-free scored slice summary record. */
export function isPipelineScoredSliceSummary(value: unknown): value is PipelineScoredSliceSummary {
	return (
		isRecord(value) &&
		isString(value['armName']) &&
		isString(value['sliceName']) &&
		isFiniteNumber(value['count']) &&
		isFiniteNumber(value['nonAbstainCount']) &&
		isFiniteNumber(value['abstainCount']) &&
		isFiniteNumber(value['validJsonRate']) &&
		isFiniteNumber(value['admittedCount']) &&
		isFiniteNumber(value['truncatedCount']) &&
		isFiniteNumber(value['exactBindingAccuracy']) &&
		isFiniteNumber(value['endToEndVerdictMatch']) &&
		isFiniteNumber(value['abstainCatchRate']) &&
		isFiniteNumber(value['falseAbstainRate']) &&
		isFiniteNumber(value['missedAbstainRate']) &&
		isFiniteNumber(value['overallExactAndAbstain']) &&
		isRecord(value['naturalOperatingPoint']) &&
		isRecord(value['thinkStats']) &&
		isFiniteNumber(value['latencyWebGpuP50Ms']) &&
		isFiniteNumber(value['latencyWebGpuP95Ms']) &&
		isFiniteNumber(value['latencyWebGpuMeanMs'])
	)
}

/** Validates a scored slice carrying both summary metrics and per-item traces. */
export function isPipelineScoredSlice(value: unknown): value is PipelineScoredSlice {
	return (
		isPipelineScoredSliceSummary(value) &&
		'traces' in value &&
		isArray(value.traces) &&
		value.traces.every(isPipelineScoredTrace)
	)
}

/** Validates one scored condition record inside `studies/pipeline/results.json`. */
export function isPipelineScoredArm(value: unknown): value is PipelineScoredArm {
	if (
		!isRecord(value) ||
		!isPipelineScoredSlice(value['seen']) ||
		!isPipelineScoredSlice(value['unseen']) ||
		!isRecord(value['seenByStratum']) ||
		!isRecord(value['unseenByStratum']) ||
		!isRecord(value['seenByDomain']) ||
		!isRecord(value['unseenByDomain'])
	) {
		return false
	}
	return (
		Object.values(value['seenByStratum']).every(isPipelineScoredSliceSummary) &&
		Object.values(value['unseenByStratum']).every(isPipelineScoredSliceSummary) &&
		Object.values(value['seenByDomain']).every(isPipelineScoredSliceSummary) &&
		Object.values(value['unseenByDomain']).every(isPipelineScoredSliceSummary)
	)
}

/** Validates the complete `PipelineStudyReport` persisted in `studies/pipeline/results.json`. */
export function isPipelineStudyReport(value: unknown): value is PipelineStudyReport {
	if (!isRecord(value) || value['version'] !== PIPELINE_STUDY_VERSION) {
		return false
	}
	return (
		isString(value['timestamp']) &&
		(value['mode'] === 'pilot' || value['mode'] === 'full') &&
		isArray(value['pageErrors']) &&
		isRecord(value['packages']) &&
		isRecord(value['config']) &&
		isRecord(value['sealedBars']) &&
		isRecord(value['artifacts']) &&
		isRecord(value['corpusStats']) &&
		isRecord(value['deterministic']) &&
		isRecord(value['groundingControl']) &&
		isPipelineScoredArm(value['baseDirect']) &&
		isPipelineScoredArm(value['baseThink']) &&
		isPipelineScoredArm(value['explicitOnlyLora']) &&
		isPipelineScoredArm(value['directLora']) &&
		isPipelineScoredArm(value['thinkLora']) &&
		isPipelineScoredArm(value['shuffledThinkControl']) &&
		isPipelineScoredArm(value['directThenThink']) &&
		isPipelineScoredArm(value['baseThenThink']) &&
		isRecord(value['ruling']) &&
		isRecord(value['audit'])
	)
}
