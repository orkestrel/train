import type { LedgerCategory } from '@orkestrel/agent'
import type {
	DecisionEvalAArmMetrics,
	DecisionEvalAReport,
	DecisionEvalBArmMetrics,
	DecisionEvalBReport,
	DecisionEvalCArmMetrics,
	DecisionEvalCReport,
	DecisionHardNegativeArchetype,
	DecisionRecalibrationModelReport,
	DecisionRecalibrationReport,
	DecisionRecalibrationSplitMetrics,
	DecisionRegisterDomain,
	DecisionRegisterRow,
	DecisionRegisterSealManifest,
	DecisionsEvalSuiteReport,
} from './types.ts'
import { LEDGER_CATEGORIES } from '@orkestrel/agent'
import { isArray, isBoolean, isFiniteNumber, isRecord, isString } from '@orkestrel/contract'
import {
	isStudyBootstrapResult,
	isStudyCalibrationStats,
	isStudyCalibrationValue,
	isStudySha256,
	isStudyTrainerLabelArray,
} from '../shared/index.ts'
import {
	DECISION_ALL_ARCHETYPES,
	DECISION_ALL_REGISTER_DOMAINS,
	DECISION_EVAL_B_ARM_NAMES,
	DECISION_EVAL_C_ARM_KEYS,
} from './constants.ts'

/** Checks whether a string is a valid register operational domain. */
export function isDecisionRegisterDomain(value: unknown): value is DecisionRegisterDomain {
	return isString(value) && DECISION_ALL_REGISTER_DOMAINS.some((domain) => domain === value)
}

/** Checks whether a string is a shipped `@orkestrel/agent` `LedgerCategory`. */
export function isDecisionLedgerCategory(value: unknown): value is LedgerCategory {
	return isString(value) && LEDGER_CATEGORIES.some((cat) => cat === value)
}

/** Checks whether a string is a valid register hard-negative archetype. */
export function isDecisionHardNegativeArchetype(
	value: unknown,
): value is DecisionHardNegativeArchetype {
	return isString(value) && DECISION_ALL_ARCHETYPES.some((item) => item === value)
}

/** Validates a parsed JSON object against `DecisionRegisterRow`. */
export function isDecisionRegisterRow(value: unknown): value is DecisionRegisterRow {
	if (!isRecord(value)) return false
	return (
		isString(value['id']) &&
		(value['split'] === 'train' || value['split'] === 'sealed') &&
		isDecisionRegisterDomain(value['domain']) &&
		isString(value['group']) &&
		isDecisionLedgerCategory(value['category']) &&
		isBoolean(value['isCorrection']) &&
		isBoolean(value['hardNegative']) &&
		isDecisionHardNegativeArchetype(value['archetype']) &&
		isString(value['state']) &&
		isRecord(value['provenance'])
	)
}

/** Validates a parsed JSON object against `DecisionRegisterSealManifest`. */
export function isDecisionRegisterSealManifest(
	value: unknown,
): value is DecisionRegisterSealManifest {
	if (!isRecord(value) || value['version'] !== 1 || !isFiniteNumber(value['seed'])) {
		return false
	}
	return (
		isString(value['date']) &&
		isString(value['licence']) &&
		isString(value['generator']) &&
		isRecord(value['domains']) &&
		isRecord(value['counts']) &&
		isRecord(value['artifacts']) &&
		isStudySha256(value['digest'])
	)
}

/** Validates one `DecisionEvalAArmMetrics` report entry. */
export function isDecisionEvalAArmMetrics(value: unknown): value is DecisionEvalAArmMetrics {
	if (!isRecord(value)) return false
	const modelOk =
		value['model'] === 'smollm2:135m-instruct-q8_0' || value['model'] === 'qwen3.5:0.8b'
	return (
		modelOk &&
		isString(value['modelDigest']) &&
		isFiniteNumber(value['selectedDepth']) &&
		isArray(value['cvScan']) &&
		isFiniteNumber(value['trainMs']) &&
		isFiniteNumber(value['accuracy']) &&
		isFiniteNumber(value['auc']) &&
		isStudyCalibrationStats(value['calibration']) &&
		isStudyTrainerLabelArray(value['headLabels']) &&
		isFiniteNumber(value['webgpuLatencyP50Ms']) &&
		isFiniteNumber(value['cpu15LatencyP50Ms']) &&
		isFiniteNumber(value['cpu15LatencyMeanMs']) &&
		isArray(value['correctFlags']) &&
		isArray(value['metProbs'])
	)
}

/** Validates one `DecisionEvalBArmMetrics` cache or report entry. */
export function isDecisionEvalBArmMetrics(value: unknown): value is DecisionEvalBArmMetrics {
	if (!isRecord(value)) return false
	const armOk = DECISION_EVAL_B_ARM_NAMES.some((name) => name === value['arm'])
	const depthOk = value['selectedDepth'] === null || isFiniteNumber(value['selectedDepth'])
	const trainMsOk = value['trainMs'] === null || isFiniteNumber(value['trainMs'])
	return (
		armOk &&
		depthOk &&
		trainMsOk &&
		isFiniteNumber(value['accuracy']) &&
		isFiniteNumber(value['recall']) &&
		isFiniteNumber(value['precision']) &&
		isFiniteNumber(value['f1']) &&
		isFiniteNumber(value['falsePositiveRate']) &&
		isFiniteNumber(value['hardNegativeFpr']) &&
		isFiniteNumber(value['hardNegativeTotal']) &&
		isFiniteNumber(value['hardNegativeFalsePositives']) &&
		isFiniteNumber(value['auc']) &&
		isStudyCalibrationStats(value['calibration']) &&
		isFiniteNumber(value['latencyP50Ms']) &&
		isFiniteNumber(value['meanLatencyMs']) &&
		isArray(value['correctFlags']) &&
		isArray(value['predictedCorrectionFlags']) &&
		isArray(value['correctionProbs'])
	)
}

/** Validates one populated `DecisionEvalAReport` section. */
export function isDecisionEvalAReport(value: unknown): value is DecisionEvalAReport {
	return (
		isRecord(value) &&
		isStudySha256(value['sealRecordsDigest']) &&
		isFiniteNumber(value['sealedRowCount']) &&
		isDecisionEvalAArmMetrics(value['smollm2']) &&
		isDecisionEvalAArmMetrics(value['qwen35']) &&
		isStudyBootstrapResult(value['qwenVsSmollm2'])
	)
}

/** Validates one populated `DecisionEvalBReport` section across all seven arms. */
export function isDecisionEvalBReport(value: unknown): value is DecisionEvalBReport {
	if (
		!isRecord(value) ||
		!isStudySha256(value['registerSealDigest']) ||
		!isFiniteNumber(value['sealedRowCount']) ||
		!isFiniteNumber(value['correctionCount']) ||
		!isFiniteNumber(value['hardNegativeCount']) ||
		!isRecord(value['arms']) ||
		!isRecord(value['comparisons'])
	) {
		return false
	}
	const arms = value['arms']
	const comparisons = value['comparisons']
	return (
		DECISION_EVAL_B_ARM_NAMES.every((name) => isDecisionEvalBArmMetrics(arms[name])) &&
		isStudyBootstrapResult(comparisons['smollm2HeadVsTev1']) &&
		isStudyBootstrapResult(comparisons['qwen35HeadVsTev1']) &&
		isStudyBootstrapResult(comparisons['qwen35LoraHeadVsTev1']) &&
		isStudyBootstrapResult(comparisons['qwen35LoraReadoutVsTev1']) &&
		isStudyBootstrapResult(comparisons['qwen35HeadVsKeyword']) &&
		isStudyBootstrapResult(comparisons['qwen35LoraHeadVsKeyword']) &&
		isStudyBootstrapResult(comparisons['qwen35LoraHeadVsShuffled'])
	)
}

/** Validates one populated `DecisionEvalCReport` section across all five arms. */
export function isDecisionEvalCReport(value: unknown): value is DecisionEvalCReport {
	if (
		!isRecord(value) ||
		!isStudySha256(value['finqaSealDigest']) ||
		!isFiniteNumber(value['sealedRowCount']) ||
		!isRecord(value['arms']) ||
		!isRecord(value['comparisons'])
	) {
		return false
	}
	const arms = value['arms']
	const comparisons = value['comparisons']
	return (
		DECISION_EVAL_C_ARM_KEYS.every((key) => isDecisionEvalCArmMetrics(arms[key])) &&
		isStudyBootstrapResult(comparisons['cleanVsTev1']) &&
		isStudyBootstrapResult(comparisons['tev1VsBase']) &&
		isStudyBootstrapResult(comparisons['cleanVsBase']) &&
		isStudyBootstrapResult(comparisons['cleanVsRaw']) &&
		isStudyBootstrapResult(comparisons['cleanVsShuffled'])
	)
}

/** Validates one `DecisionRecalibrationSplitMetrics` entry. */
export function isDecisionRecalibrationSplitMetrics(
	value: unknown,
): value is DecisionRecalibrationSplitMetrics {
	return (
		isRecord(value) &&
		(value['domain'] === 'permit' || value['domain'] === 'audit') &&
		isFiniteNumber(value['calibrationRows']) &&
		isFiniteNumber(value['evalRows']) &&
		isStudyCalibrationValue(value['beforeCalibration']) &&
		isStudyCalibrationValue(value['afterCalibration']) &&
		isFiniteNumber(value['beforeAccuracy']) &&
		isFiniteNumber(value['afterAccuracy']) &&
		isFiniteNumber(value['beforeEce']) &&
		isFiniteNumber(value['afterEce']) &&
		isFiniteNumber(value['beforeBrier']) &&
		isFiniteNumber(value['afterBrier']) &&
		isFiniteNumber(value['aucBefore']) &&
		isFiniteNumber(value['aucAfter']) &&
		isFiniteNumber(value['shuffledAccuracy']) &&
		isFiniteNumber(value['shuffledEce']) &&
		isBoolean(value['weightsPreserved']) &&
		isFiniteNumber(value['calibrateMs'])
	)
}

/** Validates one `DecisionRecalibrationModelReport` entry. */
export function isDecisionRecalibrationModelReport(
	value: unknown,
): value is DecisionRecalibrationModelReport {
	if (!isRecord(value)) return false
	const modelOk =
		value['model'] === 'smollm2:135m-instruct-q8_0' || value['model'] === 'qwen3.5:0.8b'
	return (
		modelOk &&
		isFiniteNumber(value['depth']) &&
		isDecisionRecalibrationSplitMetrics(value['permit']) &&
		isDecisionRecalibrationSplitMetrics(value['audit'])
	)
}

/** Validates a populated `DecisionRecalibrationReport` entry. */
export function isDecisionRecalibrationReport(
	value: unknown,
): value is DecisionRecalibrationReport {
	return (
		isRecord(value) &&
		isString(value['date']) &&
		isStudySha256(value['sealRecordsDigest']) &&
		isStudySha256(value['sealHoldoutDigest']) &&
		isDecisionRecalibrationModelReport(value['smollm2']) &&
		isDecisionRecalibrationModelReport(value['qwen35'])
	)
}

/** Validates a parsed `DecisionsEvalSuiteReport` saved to `studies/decisions/results.json`. */
export function isDecisionsEvalSuiteReport(value: unknown): value is DecisionsEvalSuiteReport {
	if (!isRecord(value) || value['version'] !== 1 || !isString(value['date'])) return false
	const evalAOk = value['evalA'] === null || isDecisionEvalAReport(value['evalA'])
	const evalBOk = value['evalB'] === null || isDecisionEvalBReport(value['evalB'])
	const evalCOk = value['evalC'] === null || isDecisionEvalCReport(value['evalC'])
	const recalOk =
		value['recalibration'] === undefined || isDecisionRecalibrationReport(value['recalibration'])
	return evalAOk && evalBOk && evalCOk && recalOk
}

/** Validates one `DecisionEvalCArmMetrics` entry (used for typed cache loading). */
export function isDecisionEvalCArmMetrics(value: unknown): value is DecisionEvalCArmMetrics {
	if (!isRecord(value)) return false
	const latencyOk = value['latencyP50Ms'] === null || isFiniteNumber(value['latencyP50Ms'])
	return (
		(value['arm'] === 'tev1:0.8b' ||
			value['arm'] === 'qwen35-base' ||
			value['arm'] === 'qwen35-raw' ||
			value['arm'] === 'qwen35-clean' ||
			value['arm'] === 'qwen35-shuffled') &&
		isFiniteNumber(value['verifyAccuracy']) &&
		isFiniteNumber(value['verifyAuc']) &&
		isStudyCalibrationStats(value['calibration']) &&
		latencyOk &&
		isFiniteNumber(value['meanLatencyMs']) &&
		isArray(value['verifyCorrectFlags']) &&
		isArray(value['verifyConsistentProbs'])
	)
}

/** Validates that `evalA`, `evalB`, and `evalC` are all populated with expected arrays. */
export function isCompleteDecisionsEvalSuite(
	report: DecisionsEvalSuiteReport,
): report is DecisionsEvalSuiteReport & {
	readonly evalA: DecisionEvalAReport
	readonly evalB: DecisionEvalBReport
	readonly evalC: DecisionEvalCReport
} {
	return (
		report.evalA !== null &&
		report.evalB !== null &&
		report.evalC !== null &&
		isArray(report.evalA.qwen35.correctFlags) &&
		isArray(report.evalC.arms.clean.verifyCorrectFlags)
	)
}
