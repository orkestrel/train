import type {
	RewriteArmName,
	RewriteArmReading,
	RewriteCellProbeReading,
	RewriteControlClass,
	RewriteControlReading,
	RewritePermitReading,
	RewritePickCurvePoint,
	RewritePickSummary,
	RewritePlantedControlResult,
	RewriteProbeReport,
	RewritePromotionDecision,
	RewriteRegister,
	RewriteRenderer,
	RewriteStage1Summary,
	RewriteStudyReport,
} from './types.ts'
import { isArray, isBoolean, isFiniteNumber, isRecord, isString } from '@orkestrel/contract'
import { REWRITE_CONTROL_CLASSES, REWRITE_LEXICONS, REWRITE_RENDERER_SPECS } from './constants.ts'

/**
 * Reports whether a value names one of the four probed discourse registers.
 *
 * @param value - The value to check
 * @returns True if `value` is `standard`, `plain`, `concise`, or `clause`
 *
 * @example
 * ```ts
 * isRewriteRegister('plain') // true
 * ```
 */
export function isRewriteRegister(value: unknown): value is RewriteRegister {
	return isString(value) && Object.hasOwn(REWRITE_LEXICONS, value)
}

/**
 * Reports whether a value names one of the six probed renderers.
 *
 * @param value - The value to check
 * @returns True if `value` is a key of `REWRITE_RENDERER_SPECS`
 *
 * @example
 * ```ts
 * isRewriteRenderer('account:line') // true
 * ```
 */
export function isRewriteRenderer(value: unknown): value is RewriteRenderer {
	return isString(value) && Object.hasOwn(REWRITE_RENDERER_SPECS, value)
}

/**
 * Reports whether a value names one of the eleven planted control classes.
 *
 * @param value - The value to check
 * @returns True if `value` is listed in `REWRITE_CONTROL_CLASSES`
 *
 * @example
 * ```ts
 * isRewriteControlClass('swap') // true
 * ```
 */
export function isRewriteControlClass(value: unknown): value is RewriteControlClass {
	return REWRITE_CONTROL_CLASSES.some((control) => control === value)
}

/**
 * Reports whether a value is a list of strings.
 *
 * @param value - The value to check
 * @returns True if `value` is an array holding only strings
 *
 * @example
 * ```ts
 * isRewriteTextList(['a', 'b']) // true
 * ```
 */
export function isRewriteTextList(value: unknown): value is readonly string[] {
	return isArray(value) && value.every((item) => isString(item))
}

/**
 * Reports whether a value is one well-formed control class reading.
 *
 * @param value - The value to check
 * @returns True if `value` carries every `RewriteControlReading` field with its type
 *
 * @example
 * ```ts
 * isRewriteControlReading({ control: 'swap', tested: 1, skipped: 0, falsePasses: 0, rate: 0, zeroBar: true, sampleFailures: [] }) // true
 * ```
 */
export function isRewriteControlReading(value: unknown): value is RewriteControlReading {
	if (!isRecord(value)) return false
	return (
		isRewriteControlClass(value['control']) &&
		isFiniteNumber(value['tested']) &&
		isFiniteNumber(value['skipped']) &&
		isFiniteNumber(value['falsePasses']) &&
		isFiniteNumber(value['rawFalsePasses']) &&
		isFiniteNumber(value['rate']) &&
		isBoolean(value['zeroBar']) &&
		isRewriteTextList(value['sampleFailures'])
	)
}

/**
 * Reports whether a value is one well-formed cell reading.
 *
 * @param value - The value to check
 * @returns True if `value` carries every `RewriteCellProbeReading` field with its type
 *
 * @example
 * ```ts
 * isRewriteCellProbeReading({}) // false
 * ```
 */
export function isRewriteCellProbeReading(value: unknown): value is RewriteCellProbeReading {
	if (!isRecord(value)) return false
	return (
		isRewriteRegister(value['register']) &&
		isRewriteRenderer(value['renderer']) &&
		isBoolean(value['candidate']) &&
		isFiniteNumber(value['cleanCount']) &&
		isFiniteNumber(value['falseRejections']) &&
		isFiniteNumber(value['falseRejectionRate']) &&
		isFiniteNumber(value['excludedHits']) &&
		isFiniteNumber(value['controlTotalTested']) &&
		isFiniteNumber(value['controlTotalFalsePasses']) &&
		isFiniteNumber(value['rawControlTotalFalsePasses']) &&
		isFiniteNumber(value['pooledFalsePassRate']) &&
		isFiniteNumber(value['rawPooledFalsePassRate']) &&
		isFiniteNumber(value['zeroBarViolations']) &&
		isBoolean(value['admitted']) &&
		isRewriteTextList(value['reasons']) &&
		isArray(value['controls']) &&
		value['controls'].every((item) => isRewriteControlReading(item)) &&
		isRewriteControlReading(value['wrapper']) &&
		isRewriteTextList(value['sampleRejections'])
	)
}

/**
 * Reports whether a value is a well-formed Stage 1 probe report.
 *
 * @param value - The value to check, typically parsed from `tmp/phase6/wave3a-probe.json`
 * @returns True if `value` carries every `RewriteProbeReport` field with its type
 *
 * @example
 * ```ts
 * isRewriteProbeReport(parseJSON(text)) // true for a report the probe wrote
 * ```
 */
export function isRewriteProbeReport(value: unknown): value is RewriteProbeReport {
	if (!isRecord(value)) return false
	return (
		isString(value['date']) &&
		isFiniteNumber(value['seed']) &&
		isString(value['generator']) &&
		isString(value['recordsDigest']) &&
		isFiniteNumber(value['totalCells']) &&
		isRewriteTextList(value['admittedCells']) &&
		isRewriteTextList(value['heldCells']) &&
		isArray(value['cells']) &&
		value['cells'].every((item) => isRewriteCellProbeReading(item))
	)
}

/**
 * Reports whether a value names one of the five Stage 2 study arms.
 *
 * @param value - The value to check
 * @returns True if `value` is `base`, `sft-anchor`, `plain`, `picked`, or `shuffled`
 *
 * @example
 * ```ts
 * isRewriteArmName('plain') // true
 * ```
 */
export function isRewriteArmName(value: unknown): value is RewriteArmName {
	return (
		value === 'base' ||
		value === 'sft-anchor' ||
		value === 'plain' ||
		value === 'picked' ||
		value === 'shuffled'
	)
}

/**
 * Reports whether a value is a well-formed Stage 1 summary inside `RewriteStudyReport`.
 *
 * @param value - The value to check
 * @returns True if all required Stage 1 summary fields match their expected types
 *
 * @example
 * ```ts
 * isRewriteStage1Summary({}) // false
 * ```
 */
export function isRewriteStage1Summary(value: unknown): value is RewriteStage1Summary {
	if (!isRecord(value)) return false
	return (
		isFiniteNumber(value['totalCells']) &&
		isRewriteTextList(value['admittedCells']) &&
		isRewriteTextList(value['heldCells']) &&
		isFiniteNumber(value['rawComparatorLeaksPlainSentence']) &&
		isFiniteNumber(value['rawLabelLeaksPlainSentence']) &&
		isFiniteNumber(value['compositeFalsePassRateAdmittedMax'])
	)
}

/**
 * Reports whether a value is a well-formed planted verifier control result.
 *
 * @param value - The value to check
 * @returns True if `name`, `passed`, and `detail` have expected types
 *
 * @example
 * ```ts
 * isRewritePlantedControlResult({ name: 'think', passed: true, detail: 'rejected' }) // true
 * ```
 */
export function isRewritePlantedControlResult(
	value: unknown,
): value is RewritePlantedControlResult {
	if (!isRecord(value)) return false
	return isString(value['name']) && isBoolean(value['passed']) && isString(value['detail'])
}

/**
 * Reports whether a value is a well-formed `pick@K` curve point.
 *
 * @param value - The value to check
 * @returns True if every numeric and boolean field matches its type
 *
 * @example
 * ```ts
 * isRewritePickCurvePoint({}) // false
 * ```
 */
export function isRewritePickCurvePoint(value: unknown): value is RewritePickCurvePoint {
	if (!isRecord(value)) return false
	return (
		isFiniteNumber(value['k']) &&
		isFiniteNumber(value['covered']) &&
		isFiniteNumber(value['total']) &&
		isFiniteNumber(value['rate']) &&
		isFiniteNumber(value['deltaFromPrev']) &&
		isBoolean(value['stopTriggered'])
	)
}

/**
 * Reports whether a value is a well-formed Stage 2 `pick` summary.
 *
 * @param value - The value to check
 * @returns True if every `RewritePickSummary` field matches its type
 *
 * @example
 * ```ts
 * isRewritePickSummary({}) // false
 * ```
 */
export function isRewritePickSummary(value: unknown): value is RewritePickSummary {
	if (!isRecord(value)) return false
	return (
		isRewriteArmName(value['sourceArm']) &&
		isFiniteNumber(value['promptsTotal']) &&
		isFiniteNumber(value['draftsPerPrompt']) &&
		isFiniteNumber(value['coveredPrompts']) &&
		isFiniteNumber(value['yieldRate']) &&
		isBoolean(value['passedMinYield']) &&
		isFiniteNumber(value['meanPassedPerPrompt']) &&
		isFiniteNumber(value['chosenMeanWords']) &&
		isFiniteNumber(value['chosenMeanChars']) &&
		isFiniteNumber(value['trainPairPrompts']) &&
		isFiniteNumber(value['shipmentPairPrompts'])
	)
}

/**
 * Reports whether a value is a well-formed `permit` keep-set verdict reading.
 *
 * @param value - The value to check
 * @returns True if `scale`, `accuracy`, `flips`, `wager`, and `passed` are valid
 *
 * @example
 * ```ts
 * isRewritePermitReading({}) // false
 * ```
 */
export function isRewritePermitReading(value: unknown): value is RewritePermitReading {
	if (!isRecord(value)) return false
	return (
		isFiniteNumber(value['scale']) &&
		isFiniteNumber(value['accuracy']) &&
		isRecord(value['flips']) &&
		isFiniteNumber(value['flips']['negative']) &&
		isRecord(value['wager']) &&
		isBoolean(value['wager']['rejected']) &&
		isBoolean(value['passed'])
	)
}

/**
 * Reports whether a value is a well-formed Stage 2 arm reading.
 *
 * @param value - The value to check
 * @returns True if all required arm metrics match expected types
 *
 * @example
 * ```ts
 * isRewriteArmReading({}) // false
 * ```
 */
export function isRewriteArmReading(value: unknown): value is RewriteArmReading {
	if (!isRecord(value)) return false
	return (
		isRewriteArmName(value['arm']) &&
		isFiniteNumber(value['rowCount']) &&
		isBoolean(value['overlapClean']) &&
		isFiniteNumber(value['activeScale']) &&
		isRewritePermitReading(value['rawPermit']) &&
		isRewritePermitReading(value['calibratedPermit']) &&
		isFiniteNumber(value['shipmentPassed']) &&
		isFiniteNumber(value['shipmentTotal']) &&
		isFiniteNumber(value['shipmentPassRate']) &&
		isFiniteNumber(value['shipmentVerdictAccuracy']) &&
		isFiniteNumber(value['shipmentThinkLeaks']) &&
		isFiniteNumber(value['shipmentMeanChars']) &&
		isFiniteNumber(value['basePromptMatches']) &&
		isFiniteNumber(value['basePromptTotal']) &&
		isBoolean(value['promotedEligible'])
	)
}

/**
 * Reports whether a value is a well-formed `F*` promotion decision.
 *
 * @param value - The value to check
 * @returns True if every promotion field matches its expected type
 *
 * @example
 * ```ts
 * isRewritePromotionDecision({}) // false
 * ```
 */
export function isRewritePromotionDecision(value: unknown): value is RewritePromotionDecision {
	if (!isRecord(value)) return false
	const armOk = value['arm'] === null || isRewriteArmName(value['arm'])
	const scaleOk = value['scale'] === null || isFiniteNumber(value['scale'])
	const shaOk = value['adapterSha256'] === null || isString(value['adapterSha256'])
	const passOk = value['shipmentPassRate'] === null || isFiniteNumber(value['shipmentPassRate'])
	return (
		isBoolean(value['promoted']) && armOk && scaleOk && shaOk && passOk && isString(value['reason'])
	)
}

/**
 * Reports whether a value is a well-formed Stage 2 study report read from `studies/rewrite/results.json`.
 *
 * @param value - The parsed JSON value to validate
 * @returns True if `value` conforms to `RewriteStudyReport`
 *
 * @example
 * ```ts
 * isRewriteStudyReport(parseJSON(raw)) // true for a sealed study report
 * ```
 */
export function isRewriteStudyReport(value: unknown): value is RewriteStudyReport {
	if (!isRecord(value)) return false
	const cal = value['cleanCalibration']
	return (
		isFiniteNumber(value['version']) &&
		isString(value['date']) &&
		isFiniteNumber(value['seed']) &&
		isString(value['generator']) &&
		isString(value['recordsDigest']) &&
		isString(value['baseDigest']) &&
		isRecord(value['lora']) &&
		isRewriteStage1Summary(value['stage1Probe']) &&
		isRecord(cal) &&
		isFiniteNumber(cal['tested']) &&
		isFiniteNumber(cal['falseRejections']) &&
		isArray(value['plantedControls']) &&
		value['plantedControls'].every((item) => isRewritePlantedControlResult(item)) &&
		isArray(value['basePickCurve']) &&
		value['basePickCurve'].every((item) => isRewritePickCurvePoint(item)) &&
		isRewritePickSummary(value['pickSummary']) &&
		isArray(value['arms']) &&
		value['arms'].every((item) => isRewriteArmReading(item)) &&
		isRewritePromotionDecision(value['promotion'])
	)
}
