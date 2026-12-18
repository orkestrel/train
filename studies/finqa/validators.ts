import type {
	FinQAArmMetrics,
	FinQAEvalReport,
	FinQARefusalKind,
	FinQASchemaMode,
	FinQASealManifest,
	FinQAVerifyRow,
} from './types.ts'
import { isArray, isFiniteNumber, isRecord, isString } from '@orkestrel/contract'
import { isStudyBootstrapResult, isStudyCalibrationStats, isStudySha256 } from '../shared/index.ts'
import { FINQA_ALL_ARM_NAMES } from './constants.ts'

/** Checks whether a parsed JSON value is a valid `FinQAVerifyRow`. */
export function isFinQAVerifyRow(value: unknown): value is FinQAVerifyRow {
	if (!isRecord(value)) return false
	const corruption = value['corruption']
	const validCorruption =
		corruption === 'none' ||
		corruption === 'sign' ||
		corruption === 'swap' ||
		corruption === 'scale100' ||
		corruption === 'wrongCell'
	const expected = value['expectedValue']
	return (
		isString(value['id']) &&
		isString(value['group']) &&
		isString(value['ticker']) &&
		isString(value['state']) &&
		(value['label'] === 'consistent' || value['label'] === 'discrepant') &&
		validCorruption &&
		isString(value['calcPrompt']) &&
		isString(value['calcExpected']) &&
		(isFiniteNumber(expected) || isString(expected))
	)
}

/** Checks whether a parsed JSON value is a valid FinQA readout calibration row. */
export function isFinQACalibrationRow(
	value: unknown,
): value is Pick<FinQAVerifyRow, 'id' | 'group' | 'state' | 'label'> {
	return (
		isRecord(value) &&
		isString(value['id']) &&
		isString(value['group']) &&
		isString(value['state']) &&
		(value['label'] === 'consistent' || value['label'] === 'discrepant')
	)
}

/** Checks whether a parsed JSON value is a valid `FinQASealManifest`. */
export function isFinQASealManifest(value: unknown): value is FinQASealManifest {
	if (!isRecord(value)) return false
	if (value['version'] !== 1 || !isFiniteNumber(value['seed'])) return false
	if (!isString(value['date']) || !isString(value['licence']) || !isString(value['generator'])) {
		return false
	}
	if (!isStudySha256(value['digest'])) return false
	const question = value['question']
	const tokenBudget = value['tokenBudget']
	if (
		!isRecord(question) ||
		!isString(question['form']) ||
		!isString(question['instructions']) ||
		!isRecord(question['criteria'])
	) {
		return false
	}
	if (
		!isRecord(tokenBudget) ||
		!isFiniteNumber(tokenBudget['limit']) ||
		!isFiniteNumber(tokenBudget['withinLimit']) ||
		!isFiniteNumber(tokenBudget['totalScanned']) ||
		!isFiniteNumber(tokenBudget['maxTokensSeen'])
	) {
		return false
	}
	if (!isArray(value['sources']) || !isRecord(value['stages']) || !isRecord(value['tickers'])) {
		return false
	}
	const stages = value['stages']
	const tickers = value['tickers']
	const artifacts = value['artifacts']
	if (!isRecord(artifacts) || !isRecord(artifacts['cal-verify.jsonl'])) return false
	return (
		isFiniteNumber(stages['rawTotal']) &&
		isFiniteNumber(stages['mappedReasonConfirmed']) &&
		isFiniteNumber(stages['trainCompanies']) &&
		isFiniteNumber(stages['calCompanies']) &&
		isFiniteNumber(stages['sealedCompanies']) &&
		isFiniteNumber(stages['cleanTrainRows']) &&
		isFiniteNumber(stages['rawTrainRows']) &&
		isFiniteNumber(stages['calVerifyRows']) &&
		isFiniteNumber(stages['sealedVerifyRows']) &&
		isArray(tickers['train']) &&
		isArray(tickers['cal']) &&
		isArray(tickers['sealed'])
	)
}

/** Checks whether a parsed JSON value is a valid `FinQAArmMetrics` entry. */
export function isFinQAArmMetrics(value: unknown): value is FinQAArmMetrics {
	if (!isRecord(value)) return false
	const armOk = FINQA_ALL_ARM_NAMES.some((arm) => arm === value['arm'])
	const trainMsOk = value['trainMs'] === null || isFiniteNumber(value['trainMs'])
	const stepOk = value['meanStepMs'] === null || isFiniteNumber(value['meanStepMs'])
	const accOk = value['meanAccumulateMs'] === null || isFiniteNumber(value['meanAccumulateMs'])
	const peakVramOk = value['peakVramBytes'] === null || isFiniteNumber(value['peakVramBytes'])
	const lastLossOk = value['lastLoss'] === null || isFiniteNumber(value['lastLoss'])
	const falseConsistent = value['falseConsistentByKind']
	const flags = value['verifyCorrectFlags']
	const probs = value['verifyConsistentProbs']
	return (
		armOk &&
		trainMsOk &&
		stepOk &&
		accOk &&
		peakVramOk &&
		lastLossOk &&
		isFiniteNumber(value['verifyAccuracy']) &&
		isFiniteNumber(value['uncalibratedVerifyAccuracy']) &&
		isFiniteNumber(value['verifyAuc']) &&
		isStudyCalibrationStats(value['verifyCalibration']) &&
		isRecord(falseConsistent) &&
		isFiniteNumber(falseConsistent['sign']) &&
		isFiniteNumber(falseConsistent['swap']) &&
		isFiniteNumber(falseConsistent['scale100']) &&
		isFiniteNumber(falseConsistent['wrongCell']) &&
		isFiniteNumber(value['calcParseableRate']) &&
		isFiniteNumber(value['calcExactRate']) &&
		isFiniteNumber(value['thinkLeakRate']) &&
		isFiniteNumber(value['meanEvalMs']) &&
		isArray(flags) &&
		flags.every((item) => isFiniteNumber(item)) &&
		isArray(probs) &&
		probs.every((item) => isFiniteNumber(item))
	)
}

/** Checks whether a parsed JSON value is a valid `FinQAEvalReport`. */
export function isFinQAEvalReport(value: unknown): value is FinQAEvalReport {
	if (!isRecord(value)) return false
	if (value['version'] !== 1 || !isStudySha256(value['seal'])) return false
	if (!isString(value['date']) || !isString(value['baseDigest']) || !isRecord(value['lora'])) {
		return false
	}
	const arms = value['arms']
	const comparisons = value['comparisons']
	if (!isRecord(arms) || !isRecord(comparisons)) return false
	const hasArms =
		isFinQAArmMetrics(arms['base']) &&
		isFinQAArmMetrics(arms['raw']) &&
		isFinQAArmMetrics(arms['clean']) &&
		isFinQAArmMetrics(arms['shuffled'])
	if (!hasArms) return false
	return (
		isStudyBootstrapResult(comparisons['cleanVsBase']) &&
		isStudyBootstrapResult(comparisons['cleanVsRaw']) &&
		isStudyBootstrapResult(comparisons['cleanVsShuffled'])
	)
}

/** Checks whether a value names a supported constrained-decoding schema mode for L2 FinQA. */
export function isFinQASchemaMode(value: unknown): value is FinQASchemaMode {
	return value === 'abstain-first' || value === 'program-first'
}

/** Checks whether a value names a canonical FinQA false-abstention classification category. */
export function isFinQARefusalKind(value: unknown): value is FinQARefusalKind {
	return (
		value === 'trueOverRefusal' ||
		value === 'arithmeticSlipRefusal' ||
		value === 'dataDefectRefusal' ||
		value === 'conflictCaughtWrongProgram' ||
		value === 'uncuedWrongProgram'
	)
}
