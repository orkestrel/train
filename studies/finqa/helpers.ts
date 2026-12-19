import type { Message } from '@orkestrel/agent'
import type { Digest, TokenizerInterface } from '@orkestrel/infer'
import type { SymbolicExpression } from '@orkestrel/reason'
import type { FinetuneRow, ProvenanceEntry, ProvenanceRow, RowProvenance } from '@orkestrel/train'
import type {
	CachedFinQAArm,
	FinQAArmMetrics,
	FinQAArmName,
	FinQACorruptionKind,
	FinQAEvalReport,
	FinQAOperandOrigin,
	FinQANumberScanner,
	FinQAPipelineBundle,
	FinQAPromotionGateInput,
	FinQAPromotionGateSummary,
	FinQAPromotionGates1B,
	FinQAPromotionGatesLegacy1A,
	FinQAPromotionGatesV2,
	FinQARawRecord,
	FinQARawStep,
	FinQARefusalClassificationInput,
	FinQARefusalEntry,
	FinQARefusalKind,
	FinQASealManifest,
	FinQASegmentedPrompt,
	FinQASourceGroundingResult,
	FinQASourceNumberMatchOptions,
	FinQASourceNumberToken,
	FinQASourceOnlyOptions,
	FinQASourceOnlyResult,
	FinQASourcePin,
	FinQASystemReconciliationInput,
	FinQASystemReconciliationResult,
	FinQAVerifiedRecord,
	FinQAVerifyRow,
	MappedFinQAReason,
} from './types.ts'
import {
	admitValue,
	describeFaults,
	isArray,
	isBoolean,
	isFiniteNumber,
	isRecord,
	isString,
	parseJSON,
	seededRandom,
} from '@orkestrel/contract'
import { createTokenizer, readGGUF } from '@orkestrel/infer'
import { createFileSource } from '@orkestrel/infer/server'
import { createNarrator, renderAccount, scanNumbers } from '@orkestrel/interpret'
import {
	createAggregator,
	createAtom,
	createConstant,
	createEquation,
	createLogicalDefinition,
	createLogicalReasoner,
	createOperation,
	createRule,
	createSymbolicDefinition,
	createSymbolicReasoner,
	createVariable,
} from '@orkestrel/reason'
import {
	admitProvenanceRows,
	computeAUC,
	computeDistributions,
	computePairedBootstrap,
	deduplicateFinetuneRows,
	fitCalibration,
	isFinetuneRow,
	scanSealedOverlap,
} from '@orkestrel/train'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { resolveOllamaQwen35Path } from '../../tests/setupOllama.ts'
import {
	computeStudyBytesSHA256,
	computeStudyCalibrationStats,
	computeStudyTextSHA256,
	findStudyHostedMarkers,
	openStudyWebGpuSession,
	roundStudyMetric,
} from '../shared/index.ts'
import {
	FINQA_AGGREGATION_OPS,
	FINQA_ALL_ARM_NAMES,
	FINQA_ALLOWED_SYMBOLIC_OPS,
	FINQA_ANSWER_ABS_TOL,
	FINQA_ANSWER_REL_TOL,
	FINQA_ARITHMETIC_SLIP_ABS_TOL,
	FINQA_ARITHMETIC_SLIP_REL_TOL,
	FINQA_CAL_COMPANY_SHARE,
	FINQA_CAL_TARGET_ROWS,
	FINQA_CORRUPTION_ORDER,
	FINQA_CURRENCY_NON_2014_PATTERN,
	FINQA_DATE,
	FINQA_EXTERNAL_CUE_LINE_PATTERN,
	FINQA_GENERATOR,
	FINQA_HEADER_LINE_PATTERN,
	FINQA_HOLD_COMPANY_SHARE,
	FINQA_LICENCE,
	FINQA_LICENCE_ALLOWLIST,
	FINQA_LORA_SPEC,
	FINQA_NON_PERCENT_LARGE_SCALE_THRESHOLD,
	FINQA_NUMERIC_ABS_TOL,
	FINQA_NUMERIC_REL_TOL,
	FINQA_OCR_2014_BARE_CELL_PATTERN,
	FINQA_OCR_EMDASH_2014_CELL_PATTERN,
	FINQA_OCR_YEAR_HEADER_PATTERN,
	FINQA_PERCENT_SOURCE_SCALES,
	FINQA_PROMOTION_THRESHOLDS,
	FINQA_PROMPT_DIRECTIVE_LINE_PATTERN,
	FINQA_RAW_DATASET_FILES,
	FINQA_SEAL_SEED,
	FINQA_SEALED_CALC_ROWS,
	FINQA_SEALED_TARGET_ROWS,
	FINQA_SEQUENCE_LIMIT,
	FINQA_SIGNED_UNDECLARED_PATTERN,
	FINQA_SOURCE_CONSTANTS,
	FINQA_STRUCTURAL_COLON_CUE_PATTERN,
	FINQA_WORD_2014_PATTERN,
	FINQA_WORD_2014_TEST_PATTERN,
	FINQA_SOURCE_NAME,
	FINQA_SOURCE_SCALES,
	FINQA_SOURCE_URLS,
	FINQA_TRAIN_CALC_ROWS,
	FINQA_TRAIN_CAP_ROWS,
	FINQA_UNIT_CONTEXT_PATTERN,
	FINQA_VERIFY_QUESTION,
} from './constants.ts'
import { finqaRawRecordContract } from './contracts.ts'
import {
	isFinQAArmMetrics,
	isFinQACalibrationRow,
	isFinQASealManifest,
	isFinQAVerifyRow,
} from './validators.ts'

/** Admits a candidate value as a strictly typed `FinQARawRecord`, or returns its refusal message. */
export function admitFinQARawRecord(
	value: unknown,
):
	| { readonly ok: true; readonly value: FinQARawRecord }
	| { readonly ok: false; readonly message: string } {
	const result = admitValue(finqaRawRecordContract, value)
	if (result.success) {
		return { ok: true, value: result.value }
	}
	return {
		ok: false,
		message: describeFaults(result.error.faults) || 'Contract refusal',
	}
}

/** Parses strict `sealed-verify.jsonl` lines validated through `isFinQAVerifyRow`. */
export function parseFinQAVerifyJsonl(text: string): readonly FinQAVerifyRow[] {
	return text
		.split('\n')
		.filter((line) => line.trim().length > 0)
		.map((line, idx) => {
			const parsed = parseJSON(line)
			if (!isFinQAVerifyRow(parsed)) {
				throw new Error(`Malformed FinQAVerifyRow at line ${idx + 1}.`)
			}
			return parsed
		})
}

/** Parses strict `cal-verify.jsonl` lines validated through `isFinQACalibrationRow`. */
export function parseFinQACalibrationJsonl(
	text: string,
): ReadonlyArray<Pick<FinQAVerifyRow, 'id' | 'group' | 'state' | 'label'>> {
	return text
		.split('\n')
		.filter((line) => line.trim().length > 0)
		.map((line, idx) => {
			const parsed = parseJSON(line)
			if (!isFinQACalibrationRow(parsed)) {
				throw new Error(`Malformed FinQA calibration row at line ${idx + 1}.`)
			}
			return parsed
		})
}

/** Formats a finite float cleanly to six decimals without `-0`. */
export function formatFinQARoundedNumber(value: number): string {
	const rounded = Math.round(value * 1_000_000) / 1_000_000
	return Object.is(rounded, -0) ? '0' : String(rounded)
}

/** Normalizes a FinQA step operator string to its base operation token. */
export function normalizeFinQAStepBaseOp(op: string): string {
	return op
		.trim()
		.toLowerCase()
		.replace(/\d+-\d+$/u, '')
		.replace(/^table_/u, '')
}

/** Parses one FinQA step operand (`const_*`, `#i`, or literal string with `%`/`$`/commas). */
export function parseFinQALiteralOperand(
	raw: string,
): { readonly ok: true; readonly value: number } | { readonly ok: false } {
	const trimmed = raw.trim()
	if (trimmed.length === 0 || trimmed.toLowerCase() === 'none') return { ok: false }
	if (trimmed === 'const_m1') return { ok: true, value: -1 }
	if (trimmed.startsWith('const_')) {
		const num = Number(trimmed.slice(6))
		return Number.isFinite(num) ? { ok: true, value: num } : { ok: false }
	}
	const isPercent = trimmed.endsWith('%')
	const cleaned = trimmed.replace(/[$,%\s]/gu, '').replace(/^\((.+)\)$/u, '-$1')
	if (cleaned.length === 0 || !/^-?\d+(?:\.\d+)?$/u.test(cleaned)) return { ok: false }
	const parsed = Number(cleaned)
	if (!Number.isFinite(parsed)) return { ok: false }
	return { ok: true, value: isPercent ? parsed / 100 : parsed }
}

/** Parses a leading numeric token from a FinQA table cell. */
export function parseFinQATableCellNumber(cell: string): number | undefined {
	const head = cell.trim().split(/\s*\(/u)[0]?.trim() ?? ''
	const parsed = parseFinQALiteralOperand(head)
	return parsed.ok ? parsed.value : undefined
}

/** Extracts numeric values from the table row matching `label`. */
export function extractFinQATableRowValues(
	table: ReadonlyArray<readonly string[]>,
	label: string,
): readonly number[] | undefined {
	const target = label.trim().toLowerCase()
	const matchedRow = table.find((row) => (row[0] ?? '').trim().toLowerCase() === target)
	if (matchedRow === undefined) return undefined
	const values = matchedRow
		.slice(1)
		.map((cell) => parseFinQATableCellNumber(cell))
		.filter((val): val is number => val !== undefined)
	return values.length > 0 ? values : undefined
}

/** Finds an off-target numeric distractor cell in a FinQA evidence table. */
export function extractFinQADistractorNumber(
	table: ReadonlyArray<readonly string[]>,
	answer: number,
): number | undefined {
	for (const row of table.slice(1)) {
		for (const cell of row.slice(1)) {
			const val = parseFinQATableCellNumber(cell)
			if (val !== undefined && Math.abs(val - answer) > Math.max(0.5, 0.05 * Math.abs(answer))) {
				return val
			}
		}
	}
	return undefined
}

/** Extracts compact deterministic evidence text from `qa.gold_inds` or leading table rows. */
export function buildFinQAEvidenceText(record: FinQARawRecord): string {
	const entries = record.qa.gold_inds === undefined ? [] : Object.entries(record.qa.gold_inds)
	if (entries.length > 0) {
		return entries
			.toSorted(([a], [b]) => a.localeCompare(b))
			.map(([key, text]) => `- ${key}: ${text.trim()}`)
			.join('\n')
	}
	return record.table
		.slice(0, 4)
		.map((row) => row.join(' | '))
		.join('\n')
}

/** Checks relative and absolute agreement between two numbers, refusing (`false`) when either is `NaN` or infinite. */
export function finqaNumbersAgree(a: number, b: number, relTol: number, absTol: number): boolean {
	return (
		isFiniteNumber(a) &&
		isFiniteNumber(b) &&
		Math.abs(a - b) <= Math.max(absTol, relTol * Math.max(Math.abs(a), Math.abs(b)))
	)
}

/**
 * Downloads (if absent on disk) and pins FinQA `train.json` and `dev.json`, enforcing the consumer
 * attribution-compatible licence allowlist and returning SHA-256 source pins plus parsed arrays.
 */
export async function absorbFinQASources(
	cacheDir: string,
	options: { readonly offline?: boolean } = {},
): Promise<{
	readonly pins: readonly FinQASourcePin[]
	readonly records: ReadonlyArray<{
		readonly source: 'train.json' | 'dev.json'
		readonly index: number
		readonly raw: unknown
	}>
}> {
	if (!FINQA_LICENCE_ALLOWLIST.includes(FINQA_LICENCE)) {
		throw new Error(`Refused licence ${FINQA_LICENCE}: absent from FINQA_LICENCE_ALLOWLIST.`)
	}
	mkdirSync(cacheDir, { recursive: true })
	const pins: FinQASourcePin[] = []
	const records: Array<{
		readonly source: 'train.json' | 'dev.json'
		readonly index: number
		readonly raw: unknown
	}> = []

	for (const name of FINQA_RAW_DATASET_FILES) {
		const url = FINQA_SOURCE_URLS[name]
		const filePath = join(cacheDir, name)
		if (!existsSync(filePath)) {
			if (options.offline === true) {
				throw new Error(`Missing cached FinQA file ${filePath} in offline mode.`)
			}
			const response = await fetch(url, { signal: AbortSignal.timeout(90_000) })
			if (!response.ok) {
				throw new Error(`FinQA download failed for ${url}: HTTP ${response.status}.`)
			}
			const downloaded = Buffer.from(await response.arrayBuffer())
			writeFileSync(filePath, downloaded)
		}
		const bytes = readFileSync(filePath)
		const sha256 = computeStudyBytesSHA256(bytes)
		const parsed = parseJSON(bytes.toString('utf8'))
		if (!Array.isArray(parsed)) {
			throw new Error(`Expected JSON array inside ${filePath}.`)
		}
		pins.push({
			name,
			url,
			licence: FINQA_LICENCE,
			bytes: bytes.byteLength,
			rows: parsed.length,
			sha256,
		})
		for (const [index, raw] of parsed.entries()) {
			records.push({ source: name, index, raw })
		}
	}

	return { pins, records }
}

/** Admits raw records through `@orkestrel/contract` in Stage 2 (`Distill`) and records every drop. */
export function distillFinQARecords(
	rawItems: ReadonlyArray<{ readonly index: number; readonly raw: unknown }>,
): {
	readonly admitted: ReadonlyArray<{ readonly index: number; readonly record: FinQARawRecord }>
	readonly refusals: readonly FinQARefusalEntry[]
} {
	const admitted: Array<{ readonly index: number; readonly record: FinQARawRecord }> = []
	const refusals: FinQARefusalEntry[] = []

	for (const item of rawItems) {
		const check = admitFinQARawRecord(item.raw)
		if (!check.ok) {
			const fallbackId =
				isRecord(item.raw) && typeof item.raw['id'] === 'string'
					? item.raw['id']
					: `row-${item.index}`
			refusals.push({
				index: item.index,
				id: fallbackId,
				stage: 'distill',
				reason: 'invalid-contract',
				detail: check.message,
			})
			continue
		}
		const markers = findStudyHostedMarkers(JSON.stringify(check.value.qa))
		if (markers.length > 0) {
			refusals.push({
				index: item.index,
				id: check.value.id,
				stage: 'distill',
				reason: 'hosted-marker',
				detail: `Hosted marker match: ${markers.join(', ')}`,
			})
			continue
		}
		admitted.push({ index: item.index, record: check.value })
	}

	return { admitted, refusals }
}

/** Builds one `@orkestrel/reason` symbolic operand node alongside optional subject, glossary, and numeric entries. */
export function buildFinQAStepOperandExpression(
	arg: string,
	idx: number,
	side: 'left' | 'right',
):
	| {
			readonly expression: SymbolicExpression
			readonly subjectEntry?: readonly [string, number]
			readonly glossaryEntry?: readonly [string, string]
			readonly operand?: number
	  }
	| undefined {
	const trimmed = arg.trim()
	if (trimmed.startsWith('#')) {
		const refIdx = Number(trimmed.slice(1))
		if (!Number.isInteger(refIdx) || refIdx < 0 || refIdx >= idx) return undefined
		return { expression: createVariable(`step_${refIdx}`) }
	}
	const lit = parseFinQALiteralOperand(trimmed)
	if (!lit.ok) return undefined
	const varName = `input_${idx}_${side}`
	return {
		expression: trimmed.startsWith('const_') ? createConstant(lit.value) : createVariable(varName),
		subjectEntry: [varName, lit.value],
		glossaryEntry: [
			varName,
			side === 'left' ? `First input (${idx + 1})` : `Second input (${idx + 1})`,
		],
		operand: lit.value,
	}
}

/**
 * Recomputes one FinQA record's `qa.steps` strictly through `@orkestrel/reason` (`SymbolicReasoner`,
 * `Aggregator`, `LogicalReasoner`) in Stage 3 (`Map`), rejecting missing ops and value discrepancies.
 */
export function mapFinQARecordToReason(
	record: FinQARawRecord,
	index: number,
):
	| { readonly ok: true; readonly mapped: MappedFinQAReason }
	| { readonly ok: false; readonly refusal: FinQARefusalEntry } {
	const steps: readonly FinQARawStep[] = record.qa.steps ?? []
	if (steps.length === 0) {
		return {
			ok: false,
			refusal: {
				index,
				id: record.id,
				stage: 'map',
				reason: 'empty-steps',
				detail: 'Record carries empty qa.steps array.',
			},
		}
	}

	const subjectEntries: Array<readonly [string, number]> = []
	const glossaryEntries: Array<readonly [string, string]> = []
	const equations = []
	const primaryOperands: number[] = []
	const aggregator = createAggregator()
	const formulaParts: string[] = []
	const comparisonEntries: Array<{ readonly leftExpr: string; readonly rightExpr: string }> = []

	for (const [stepIndex, step] of steps.entries()) {
		const baseOp = normalizeFinQAStepBaseOp(step.op)
		if (FINQA_AGGREGATION_OPS.includes(baseOp)) {
			const values = extractFinQATableRowValues(record.table, step.arg1)
			if (values === undefined) {
				return {
					ok: false,
					refusal: {
						index,
						id: record.id,
						stage: 'map',
						reason: 'table-lookup-miss',
						detail: `Could not locate numeric table row ${JSON.stringify(step.arg1)}.`,
					},
				}
			}
			const aggKind =
				baseOp === 'min'
					? 'minimum'
					: baseOp === 'max'
						? 'maximum'
						: baseOp === 'sum'
							? 'sum'
							: 'average'
			const aggValue = aggregator.aggregate(values, aggKind)
			const varName = `agg_${stepIndex}`
			const targetName = stepIndex === steps.length - 1 ? 'result' : `step_${stepIndex}`
			subjectEntries.push([varName, aggValue])
			glossaryEntries.push(
				[varName, `Table ${aggKind}`],
				[
					targetName,
					stepIndex === steps.length - 1 ? 'Calculated figure' : `Step ${stepIndex + 1}`,
				],
			)
			equations.push(
				createEquation(
					`eq_${stepIndex}`,
					createVariable(targetName),
					createVariable(varName),
					targetName,
					{ name: `Table ${aggKind}` },
				),
			)
			primaryOperands.push(...values.slice(0, 2))
			formulaParts.push(`${baseOp}(${values.slice(0, 4).map(formatFinQARoundedNumber).join(', ')})`)
			continue
		}

		if (baseOp === 'compare_larger' && stepIndex === steps.length - 1) {
			const leftRef = step.arg1.trim()
			const rightRef = step.arg2.trim()
			const leftOperand = buildFinQAStepOperandExpression(leftRef, stepIndex, 'left')
			const rightOperand = buildFinQAStepOperandExpression(rightRef, stepIndex, 'right')
			if (leftOperand === undefined || rightOperand === undefined) {
				return {
					ok: false,
					refusal: {
						index,
						id: record.id,
						stage: 'map',
						reason: 'invalid-operand',
						detail: `Invalid comparison operand (${step.arg1}, ${step.arg2}).`,
					},
				}
			}
			for (const built of [leftOperand, rightOperand]) {
				if (built.subjectEntry !== undefined) subjectEntries.push(built.subjectEntry)
				if (built.glossaryEntry !== undefined) glossaryEntries.push(built.glossaryEntry)
				if (built.operand !== undefined) primaryOperands.push(built.operand)
			}
			comparisonEntries.push({
				leftExpr: leftRef.startsWith('#') ? `step_${leftRef.slice(1)}` : `input_${stepIndex}_left`,
				rightExpr: rightRef.startsWith('#')
					? `step_${rightRef.slice(1)}`
					: `input_${stepIndex}_right`,
			})
			formulaParts.push(`greater(${step.arg1}, ${step.arg2})`)
			continue
		}

		if (!FINQA_ALLOWED_SYMBOLIC_OPS.includes(baseOp)) {
			return {
				ok: false,
				refusal: {
					index,
					id: record.id,
					stage: 'map',
					reason: 'unsupported-op',
					detail: `Unsupported FinQA step op ${JSON.stringify(step.op)}.`,
				},
			}
		}

		const leftOperand = buildFinQAStepOperandExpression(step.arg1, stepIndex, 'left')
		const rightOperand = buildFinQAStepOperandExpression(step.arg2, stepIndex, 'right')
		if (leftOperand === undefined || rightOperand === undefined) {
			return {
				ok: false,
				refusal: {
					index,
					id: record.id,
					stage: 'map',
					reason: 'invalid-operand',
					detail: `Invalid arithmetic operand in ${step.op}(${step.arg1}, ${step.arg2}).`,
				},
			}
		}
		for (const built of [leftOperand, rightOperand]) {
			if (built.subjectEntry !== undefined) subjectEntries.push(built.subjectEntry)
			if (built.glossaryEntry !== undefined) glossaryEntries.push(built.glossaryEntry)
			if (built.operand !== undefined) primaryOperands.push(built.operand)
		}
		const mappedOp =
			baseOp === 'minus'
				? 'subtract'
				: baseOp === 'exp'
					? 'power'
					: baseOp === 'add'
						? 'add'
						: baseOp === 'multiply'
							? 'multiply'
							: baseOp === 'divide'
								? 'divide'
								: 'subtract'
		const targetName = stepIndex === steps.length - 1 ? 'result' : `step_${stepIndex}`
		glossaryEntries.push([
			targetName,
			stepIndex === steps.length - 1 ? 'Calculated figure' : `Step ${stepIndex + 1}`,
		])
		equations.push(
			createEquation(
				`eq_${stepIndex}`,
				createVariable(targetName),
				createOperation(mappedOp, leftOperand.expression, rightOperand.expression),
				targetName,
				{ name: `Step ${stepIndex + 1}` },
			),
		)
		formulaParts.push(`${mappedOp}(${step.arg1}, ${step.arg2})`)
	}

	const subject: Readonly<Record<string, number>> = Object.fromEntries(subjectEntries)
	const glossaryLabels: Readonly<Record<string, string>> = Object.fromEntries(glossaryEntries)

	const symDef = createSymbolicDefinition(record.id, 'Financial calculation', equations)
	const symReasoner = createSymbolicReasoner()
	if (equations.length > 0 && !symReasoner.validate(symDef).valid) {
		return {
			ok: false,
			refusal: {
				index,
				id: record.id,
				stage: 'map',
				reason: 'reason-failure',
				detail: 'SymbolicDefinition failed validator.',
			},
		}
	}

	const symResult = equations.length > 0 ? symReasoner.reason(subject, symDef) : undefined
	if (symResult !== undefined && (symResult.reasoning !== 'symbolic' || !symResult.success)) {
		return {
			ok: false,
			refusal: {
				index,
				id: record.id,
				stage: 'map',
				reason: 'reason-failure',
				detail: 'SymbolicReasoner failed to compute solutions.',
			},
		}
	}

	const comparisonFinal = comparisonEntries[0]
	if (comparisonFinal !== undefined) {
		const mergedSubject: Record<string, number> = {
			...subject,
			...(symResult?.reasoning === 'symbolic' ? symResult.solutions : {}),
		}
		const leftVal = mergedSubject[comparisonFinal.leftExpr]
		const rightVal = mergedSubject[comparisonFinal.rightExpr]
		if (
			leftVal === undefined ||
			rightVal === undefined ||
			!Number.isFinite(leftVal) ||
			!Number.isFinite(rightVal)
		) {
			return {
				ok: false,
				refusal: {
					index,
					id: record.id,
					stage: 'map',
					reason: 'reason-failure',
					detail: 'Missing finite value for comparison rule.',
				},
			}
		}
		const logicDef = createLogicalDefinition(record.id, 'Financial comparison', [
			createRule(
				'larger',
				[createAtom('lhs', 'above', rightVal)],
				createAtom('larger', 'equals', true),
				{ name: 'Comparison' },
			),
		])
		const logicRes = createLogicalReasoner().reason({ lhs: leftVal, rhs: rightVal }, logicDef)
		const concluded =
			logicRes.reasoning === 'logical' && logicRes.conclusion === 'met' ? 'yes' : 'no'
		if (String(record.qa.exe_ans).trim().toLowerCase() !== concluded) {
			return {
				ok: false,
				refusal: {
					index,
					id: record.id,
					stage: 'map',
					reason: 'reason-value-mismatch',
					detail: `Comparison computed ${concluded} vs dataset exe_ans ${String(record.qa.exe_ans)}.`,
				},
			}
		}
		return {
			ok: true,
			mapped: {
				kind: 'logical',
				definition: logicDef,
				subject: { lhs: leftVal, rhs: rightVal },
				glossaryLabels: {
					lhs: 'First amount',
					rhs: 'Reference amount',
					larger: 'Exceeds threshold',
				},
				result: logicRes,
				value: concluded,
				formula: `${formulaParts.join(', ')} -> ${concluded}`,
				primaryOperands: [leftVal, rightVal],
			},
		}
	}

	const computed = symResult?.reasoning === 'symbolic' ? symResult.solutions['result'] : undefined
	if (symResult === undefined || computed === undefined || !Number.isFinite(computed)) {
		return {
			ok: false,
			refusal: {
				index,
				id: record.id,
				stage: 'map',
				reason: 'reason-failure',
				detail: 'Missing finite symbolic solution.',
			},
		}
	}
	if (typeof record.qa.exe_ans !== 'number' || !Number.isFinite(record.qa.exe_ans)) {
		return {
			ok: false,
			refusal: {
				index,
				id: record.id,
				stage: 'map',
				reason: 'non-numeric-answer',
				detail: `Expected numeric exe_ans, got ${String(record.qa.exe_ans)}.`,
			},
		}
	}
	if (
		!finqaNumbersAgree(computed, record.qa.exe_ans, FINQA_NUMERIC_REL_TOL, FINQA_NUMERIC_ABS_TOL)
	) {
		return {
			ok: false,
			refusal: {
				index,
				id: record.id,
				stage: 'map',
				reason: 'reason-value-mismatch',
				detail: `Reason computed ${computed} vs dataset exe_ans ${record.qa.exe_ans}.`,
			},
		}
	}

	const rawAnswer = parseFinQALiteralOperand(record.qa.answer)
	if (rawAnswer.ok && !finqaNumbersAgree(computed, rawAnswer.value, 0.05, 1e-2)) {
		return {
			ok: false,
			refusal: {
				index,
				id: record.id,
				stage: 'map',
				reason: 'reason-value-mismatch',
				detail: `Reason computed ${computed} vs surface qa.answer ${record.qa.answer} (parsed ${rawAnswer.value}).`,
			},
		}
	}

	return {
		ok: true,
		mapped: {
			kind: 'symbolic',
			definition: symDef,
			subject,
			glossaryLabels,
			result: symResult,
			value: computed,
			formula: `${formulaParts.join(', ')} -> ${formatFinQARoundedNumber(computed)}`,
			primaryOperands,
		},
	}
}

/**
 * Runs Stage 4 (`Improve`): narrates `@orkestrel/reason`'s verified answer through `@orkestrel/interpret`
 * with a gap-free glossary and checks it back through `Narrator.verify`.
 */
export function improveFinQARecord(
	record: FinQARawRecord,
	mapped: MappedFinQAReason,
	index: number,
):
	| { readonly ok: true; readonly verified: FinQAVerifiedRecord }
	| { readonly ok: false; readonly refusal: FinQARefusalEntry } {
	const narrator = createNarrator({ glossary: { labels: mapped.glossaryLabels } })
	const gaps = narrator.audit([mapped.definition])
	if (gaps.length > 0) {
		return {
			ok: false,
			refusal: {
				index,
				id: record.id,
				stage: 'improve',
				reason: 'improve-verify-fail',
				detail: `Glossary gaps: ${gaps.map((g) => g.word).join(', ')}`,
			},
		}
	}
	const account = narrator.narrate(mapped.definition, mapped.result)
	const line = renderAccount(account, { detail: 'line' })
	const check = narrator.verify(line, mapped.definition, mapped.result, {
		subject: mapped.subject,
		labels: true,
	})
	if (!check.passed) {
		return {
			ok: false,
			refusal: {
				index,
				id: record.id,
				stage: 'improve',
				reason: 'improve-verify-fail',
				detail: `Narrator.verify polarity=${check.polarity} missing=${check.values.missing.length} swaps=${check.values.swaps.length}`,
			},
		}
	}
	const parts = record.filename.split('/')
	const ticker = (parts[0] ?? 'UNK').trim()
	const year = (parts[1] ?? '0000').trim()
	const group = `${ticker}/${year}`
	const statement = formatFinQANeutralClaim(mapped.value)
	const distractor =
		typeof mapped.value === 'number'
			? extractFinQADistractorNumber(record.table, mapped.value)
			: undefined
	return {
		ok: true,
		verified: {
			id: record.id,
			group,
			ticker,
			evidence: buildFinQAEvidenceText(record),
			question: record.qa.question.trim(),
			reasonValue: mapped.value,
			normalizedFormula: mapped.formula,
			verifiedStatement: statement,
			...(distractor === undefined ? {} : { tableDistractor: distractor }),
		},
	}
}

/** Formats a neutral claim sentence from a numeric or categorical answer value. */
export function formatFinQANeutralClaim(value: number | string): string {
	return typeof value === 'number'
		? `Reported answer is ${formatFinQARoundedNumber(value)}.`
		: `Reported answer is ${value}.`
}

/** Synthesizes a clearly discrepant numeric value under `sign`, `scale100`, or `wrongCell` mutation. */
export function computeFinQADiscrepantNumericValue(
	value: number,
	kind: FinQACorruptionKind,
	distractor?: number,
): number {
	const candidate =
		kind === 'sign'
			? value === 0
				? 10
				: -value
			: kind === 'scale100'
				? Math.abs(value) < 5 && value !== 0
					? value * 100
					: value / 100
				: kind === 'wrongCell' && distractor !== undefined
					? distractor
					: Math.abs(value) > 1e-6 && Math.abs(value) < 100
						? 1 / value
						: value * 1.37 + 12.5
	if (!finqaNumbersAgree(candidate, value, 1e-2, 1e-3)) {
		return candidate
	}
	const fallback = value === 0 ? 12.5 : value * 1.37 + (value >= 0 ? 12.5 : -12.5)
	return !finqaNumbersAgree(fallback, value, 1e-2, 1e-3) ? fallback : value + 25
}

/** Builds a discrepant verification claim sentence for a verified FinQA record. */
export function buildFinQADiscrepantClaim(
	verified: FinQAVerifiedRecord,
	kind: FinQACorruptionKind,
): string {
	if (typeof verified.reasonValue !== 'number') {
		const normalized = verified.reasonValue.trim().toLowerCase()
		const flipped = normalized === 'yes' ? 'no' : 'yes'
		return formatFinQANeutralClaim(flipped)
	}
	return formatFinQANeutralClaim(
		computeFinQADiscrepantNumericValue(verified.reasonValue, kind, verified.tableDistractor),
	)
}

/** Formats a verification state prompt aligned verbatim with `InferJudge.#planReadout`. */
export function buildFinQAVerifyPromptState(
	group: string,
	evidence: string,
	question: string,
	claim: string,
): string {
	return [
		`Filing: ${group}`,
		'Evidence:',
		evidence,
		`Question: ${question}`,
		`Claim: ${claim}`,
	].join('\n')
}

/** Formats the supervised binary verification training prompt for FinQA LoRA rows. */
export function buildFinQAJudgeTrainingPrompt(state: string): string {
	return `${state}\n${FINQA_VERIFY_QUESTION.instructions}\nAnswer:`
}

/** Formats the generative formula-and-answer prompt for `finqa-calc` rows. */
export function buildFinQACalcPrompt(group: string, evidence: string, question: string): string {
	return [
		`Filing: ${group}`,
		'Evidence:',
		evidence,
		`Question: ${question}`,
		'Compute normalized formula and answer:',
	].join('\n')
}

/** Shuffles `items` deterministically using `seededRandom(seed)`. */
export function shuffleFinQADeterministic<T>(items: readonly T[], seed: number): readonly T[] {
	const random = seededRandom(seed)
	return items
		.map((item) => ({ item, key: random() }))
		.toSorted((a, b) => a.key - b.key)
		.map((entry) => entry.item)
}

/** Builds one clean balanced `FinQAVerifyRow` from a verified FinQA record. */
export function buildFinQAVerifyRowFromVerified(
	verified: FinQAVerifiedRecord,
	index: number,
): FinQAVerifyRow {
	const isConsistent = index % 2 === 0
	const corruption: FinQACorruptionKind | 'none' = isConsistent
		? 'none'
		: (FINQA_CORRUPTION_ORDER[Math.floor(index / 2) % FINQA_CORRUPTION_ORDER.length] ?? 'sign')
	const claim = isConsistent
		? verified.verifiedStatement
		: buildFinQADiscrepantClaim(verified, corruption === 'none' ? 'sign' : corruption)
	return {
		id: `${verified.id}-verify`,
		group: verified.group,
		ticker: verified.ticker,
		state: buildFinQAVerifyPromptState(verified.group, verified.evidence, verified.question, claim),
		label: isConsistent ? 'consistent' : 'discrepant',
		corruption,
		calcPrompt: buildFinQACalcPrompt(verified.group, verified.evidence, verified.question),
		calcExpected: ` ${verified.normalizedFormula}\n`,
		expectedValue: verified.reasonValue,
	}
}

/** Builds one uncleaned control `FinQAVerifyRow` directly from raw FinQA fields. */
export function buildFinQAVerifyRowFromRaw(record: FinQARawRecord, index: number): FinQAVerifyRow {
	const parts = record.filename.split('/')
	const ticker = (parts[0] ?? 'UNK').trim()
	const year = (parts[1] ?? '0000').trim()
	const group = `${ticker}/${year}`
	const evidence = buildFinQAEvidenceText(record)
	const answerText = record.qa.answer.trim() || String(record.qa.exe_ans)
	const isConsistent = index % 2 === 0
	const corruption: FinQACorruptionKind | 'none' = isConsistent
		? 'none'
		: (FINQA_CORRUPTION_ORDER[Math.floor(index / 2) % FINQA_CORRUPTION_ORDER.length] ?? 'sign')
	const parsedRaw = parseFinQALiteralOperand(answerText)
	const discrepantText = parsedRaw.ok
		? formatFinQANeutralClaim(
				computeFinQADiscrepantNumericValue(
					parsedRaw.value,
					corruption === 'none' ? 'sign' : corruption,
					extractFinQADistractorNumber(record.table, parsedRaw.value),
				),
			)
		: formatFinQANeutralClaim(answerText.toLowerCase() === 'yes' ? 'no' : 'yes')
	const claim = isConsistent ? formatFinQANeutralClaim(answerText) : discrepantText
	return {
		id: `${record.id}-raw`,
		group,
		ticker,
		state: buildFinQAVerifyPromptState(group, evidence, record.qa.question.trim(), claim),
		label: isConsistent ? 'consistent' : 'discrepant',
		corruption,
		calcPrompt: buildFinQACalcPrompt(group, evidence, record.qa.question.trim()),
		calcExpected: ` ${record.qa.program} -> ${answerText}\n`,
		expectedValue: record.qa.exe_ans,
	}
}

/** Builds one FinQA `ProvenanceEntry` stamped with SHA-256 content digest. */
export function buildFinQAProvenanceEntry(index: number, canonicalText: string): ProvenanceEntry {
	const provenance: RowProvenance = {
		source: FINQA_SOURCE_NAME,
		licence: FINQA_LICENCE,
		generator: FINQA_GENERATOR,
		date: FINQA_DATE,
		digest: computeStudyTextSHA256(canonicalText),
	}
	return { index, provenance }
}

/**
 * Executes Stages 2–5 end to end over parsed raw FinQA records: Distill -> Reason Map -> Interpret
 * Improve + Narrator.verify -> Whole-Company Holdout -> Dedup -> 13-Word Sealed Overlap Refusal ->
 * Sidecar Provenance Admission -> Seal Manifest.
 */
export function buildFinQAPipelineBundle(
	sources: readonly FinQASourcePin[],
	rawItems: ReadonlyArray<{ readonly index: number; readonly raw: unknown }>,
	tokenizer: TokenizerInterface,
): FinQAPipelineBundle {
	const refusals: FinQARefusalEntry[] = []
	const distilled = distillFinQARecords(rawItems)
	refusals.push(...distilled.refusals)

	const verifiedList: FinQAVerifiedRecord[] = []
	const mappedIds: string[] = []

	for (const entry of distilled.admitted) {
		const mapped = mapFinQARecordToReason(entry.record, entry.index)
		if (!mapped.ok) {
			refusals.push(mapped.refusal)
			continue
		}
		mappedIds.push(entry.record.id)
		const improved = improveFinQARecord(entry.record, mapped.mapped, entry.index)
		if (!improved.ok) {
			refusals.push(improved.refusal)
			continue
		}
		verifiedList.push(improved.verified)
	}

	const uniqueTickers = [...new Set(verifiedList.map((row) => row.ticker))].toSorted()
	const shuffledTickers = shuffleFinQADeterministic(uniqueTickers, FINQA_SEAL_SEED)
	const holdCount = Math.max(12, Math.round(shuffledTickers.length * FINQA_HOLD_COMPANY_SHARE))
	const sealedTickerSet = new Set(shuffledTickers.slice(0, holdCount))
	const trainTickerPool = shuffledTickers.slice(holdCount)
	const calCount = Math.max(10, Math.round(trainTickerPool.length * FINQA_CAL_COMPANY_SHARE))
	const calTickerSet = new Set(trainTickerPool.slice(0, calCount))
	const fitTickerSet = new Set(trainTickerPool.slice(calCount))

	const cleanCandidates = verifiedList.filter((row) => fitTickerSet.has(row.ticker))
	const calCandidates = verifiedList.filter((row) => calTickerSet.has(row.ticker))
	const sealedCandidates = verifiedList.filter((row) => sealedTickerSet.has(row.ticker))

	const scannedCleanLengths: number[] = []
	const tokenFilteredClean: FinQAVerifiedRecord[] = []
	for (const row of cleanCandidates) {
		const verifyRow = buildFinQAVerifyRowFromVerified(row, tokenFilteredClean.length)
		const prompt = buildFinQAJudgeTrainingPrompt(verifyRow.state)
		const tokLen = tokenizer.encode(`${prompt} consistent`).length
		scannedCleanLengths.push(tokLen)
		if (tokLen <= FINQA_SEQUENCE_LIMIT - 8) {
			tokenFilteredClean.push(row)
		} else {
			refusals.push({
				index: -1,
				id: row.id,
				stage: 'clean',
				reason: 'exceeds-token-limit',
				detail: `Prompt encodes to ${tokLen} tokens (> ${FINQA_SEQUENCE_LIMIT - 8}).`,
			})
		}
	}
	const maxTokensSeen = scannedCleanLengths.reduce((best, len) => Math.max(best, len), 0)

	const tokenFilteredSealed: FinQAVerifiedRecord[] = []
	for (const row of sealedCandidates) {
		const verifyRow = buildFinQAVerifyRowFromVerified(row, tokenFilteredSealed.length)
		const prompt = buildFinQAJudgeTrainingPrompt(verifyRow.state)
		const tokLen = tokenizer.encode(`${prompt} consistent`).length
		if (tokLen <= FINQA_SEQUENCE_LIMIT - 8) {
			tokenFilteredSealed.push(row)
		}
	}

	const sealedVerifyRowsAll = shuffleFinQADeterministic(tokenFilteredSealed, FINQA_SEAL_SEED + 17)
		.slice(0, FINQA_SEALED_TARGET_ROWS)
		.map((row, idx) => buildFinQAVerifyRowFromVerified(row, idx))

	const cleanPreDedup = tokenFilteredClean.map((row, idx) => {
		const verifyRow = buildFinQAVerifyRowFromVerified(row, idx)
		return {
			record: row,
			verifyRow,
			finetuneRow: {
				prompt: buildFinQAJudgeTrainingPrompt(verifyRow.state),
				completion: ` ${verifyRow.label}`,
				group: verifyRow.group,
				label: verifyRow.label,
				provenance: buildFinQAProvenanceEntry(
					idx,
					`${verifyRow.id}:${verifyRow.state}:${verifyRow.label}`,
				).provenance,
			} satisfies FinetuneRow,
		}
	})

	const dedup = deduplicateFinetuneRows(
		cleanPreDedup.map((entry) => entry.finetuneRow),
		{
			signature: { shingle: 5, permutations: 64, seed: FINQA_SEAL_SEED },
			bands: 16,
			threshold: 0.8,
			atomic: true,
		},
	)
	const dedupMap = new Map<string, FinQAVerifiedRecord>()
	for (const entry of cleanPreDedup) {
		dedupMap.set(`${entry.finetuneRow.prompt ?? ''}::${entry.finetuneRow.completion}`, entry.record)
	}
	for (const drop of dedup.dropped) {
		const droppedId = cleanPreDedup[drop.index]?.verifyRow.id ?? `dedup-${drop.index}`
		refusals.push({
			index: drop.index,
			id: droppedId,
			stage: 'clean',
			reason:
				drop.reason === 'exact'
					? 'exact-duplicate'
					: drop.reason === 'near'
						? 'near-duplicate'
						: 'group-duplicate',
			detail: `Matched kept index ${drop.match} (similarity=${drop.similarity}).`,
		})
	}

	const sealedTexts = sealedVerifyRowsAll.map((row) =>
		row.state.replace(/^Claim:[\s\S]*$/mu, '').trim(),
	)
	const dedupContentTexts = dedup.rows.map((row) => {
		const rec = dedupMap.get(`${row.prompt ?? ''}::${row.completion}`)
		return rec === undefined
			? (row.prompt ?? '')
			: `Filing: ${rec.group}\nEvidence:\n${rec.evidence}\nQuestion: ${rec.question}`
	})
	const initialOverlap = scanSealedOverlap(dedupContentTexts, sealedTexts, 13)
	const overlappingGroups = new Set(
		initialOverlap.flagged.flatMap((idx) => {
			const group = dedup.rows[idx]?.group
			return group === undefined ? [] : [group]
		}),
	)
	const decontaminatedClean = dedup.rows.filter((row) => {
		if (row.group !== undefined && overlappingGroups.has(row.group)) {
			refusals.push({
				index: -1,
				id: row.group,
				stage: 'clean',
				reason: 'sealed-overlap-13w',
				detail: 'Removed training filing group sharing >= 13 normalized words with sealed set.',
			})
			return false
		}
		return true
	})

	const finalOverlapReport = scanSealedOverlap(
		decontaminatedClean.map((row) => {
			const rec = dedupMap.get(`${row.prompt ?? ''}::${row.completion}`)
			return rec === undefined
				? (row.prompt ?? '')
				: `Filing: ${rec.group}\nEvidence:\n${rec.evidence}\nQuestion: ${rec.question}`
		}),
		sealedTexts,
		13,
	)
	if (!finalOverlapReport.clean) {
		throw new Error(
			`Remaining 13-word sealed overlap after group filtering (${finalOverlapReport.flagged.length} rows).`,
		)
	}

	// Balanced subsample of cleaned verify rows (320) + clean finqa-calc rows (64) = 384 rows,
	// drawn strictly from `fitTickerSet` (disjoint from both `calTickerSet` and `sealedTickerSet`).
	const cleanConsistent = shuffleFinQADeterministic(
		decontaminatedClean.filter((r) => r.label === 'consistent'),
		FINQA_SEAL_SEED + 31,
	)
	const cleanDiscrepant = shuffleFinQADeterministic(
		decontaminatedClean.filter((r) => r.label === 'discrepant'),
		FINQA_SEAL_SEED + 37,
	)
	const halfCap = Math.floor(FINQA_TRAIN_CAP_ROWS / 2)
	const cleanVerifyPre: ProvenanceRow[] = []
	for (const i of Array.from({ length: halfCap }, (_, idx) => idx)) {
		const a = cleanConsistent[i]
		const b = cleanDiscrepant[i]
		if (a !== undefined) {
			cleanVerifyPre.push({
				prompt: a.prompt ?? '',
				completion: a.completion,
				...(a.group === undefined ? {} : { group: a.group }),
				...(a.label === undefined ? {} : { label: a.label }),
			})
		}
		if (b !== undefined) {
			cleanVerifyPre.push({
				prompt: b.prompt ?? '',
				completion: b.completion,
				...(b.group === undefined ? {} : { group: b.group }),
				...(b.label === undefined ? {} : { label: b.label }),
			})
		}
	}

	const cleanCalcPool: ProvenanceRow[] = tokenFilteredClean
		.filter((row) => !overlappingGroups.has(row.group))
		.map((row, idx) => buildFinQAVerifyRowFromVerified(row, idx))
		.filter(
			(vr) =>
				tokenizer.encode(`${vr.calcPrompt}${vr.calcExpected}`).length <= FINQA_SEQUENCE_LIMIT - 8,
		)
		.map((vr) => ({
			prompt: vr.calcPrompt,
			completion: vr.calcExpected,
			group: vr.group,
			label: 'calc',
		}))
	const calcOverlapReport = scanSealedOverlap(
		cleanCalcPool.map((row) =>
			(row.prompt ?? '').replace(/Compute normalized formula and answer:$/mu, '').trim(),
		),
		sealedTexts,
		13,
	)
	const calcOverlapIndices = new Set(calcOverlapReport.flagged)
	const selectedCleanCalcPre = shuffleFinQADeterministic(
		cleanCalcPool.filter((_, idx) => !calcOverlapIndices.has(idx)),
		FINQA_SEAL_SEED + 43,
	).slice(0, FINQA_TRAIN_CALC_ROWS)

	const selectedCleanPre: ProvenanceRow[] = [...cleanVerifyPre, ...selectedCleanCalcPre]
	const cleanProvenance: ProvenanceEntry[] = selectedCleanPre.map((row, idx) =>
		buildFinQAProvenanceEntry(idx, `${row.prompt ?? ''}${row.completion}`),
	)
	const cleanAdmitted = admitProvenanceRows(
		selectedCleanPre,
		cleanProvenance.map((entry) => JSON.stringify(entry)).join('\n'),
	)

	// Build Raw arm fairly from non-sealed, non-calibration distilled records in natural shuffled order,
	// with NO Stage-3 mismatch check, NO Stage-4 Narrator.verify, NO dedup, and NO 13-word overlap removal.
	const rawTrainPool = shuffleFinQADeterministic(
		distilled.admitted
			.map((entry) => entry.record)
			.filter((rec) => {
				const ticker = (rec.filename.split('/')[0] ?? '').trim()
				return !sealedTickerSet.has(ticker) && !calTickerSet.has(ticker)
			}),
		FINQA_SEAL_SEED + 53,
	)
	const rawVerifyRows: ProvenanceRow[] = []
	const rawCalcRows: ProvenanceRow[] = []
	for (const rec of rawTrainPool) {
		if (
			rawVerifyRows.length >= cleanVerifyPre.length &&
			rawCalcRows.length >= selectedCleanCalcPre.length
		) {
			break
		}
		if (rawVerifyRows.length < cleanVerifyPre.length) {
			const vr = buildFinQAVerifyRowFromRaw(rec, rawVerifyRows.length)
			const prompt = buildFinQAJudgeTrainingPrompt(vr.state)
			if (tokenizer.encode(`${prompt} ${vr.label}`).length <= FINQA_SEQUENCE_LIMIT - 8) {
				rawVerifyRows.push({
					prompt,
					completion: ` ${vr.label}`,
					group: vr.group,
					label: vr.label,
				})
				continue
			}
		}
		if (rawCalcRows.length < selectedCleanCalcPre.length) {
			const vr = buildFinQAVerifyRowFromRaw(rec, rawCalcRows.length)
			if (
				tokenizer.encode(`${vr.calcPrompt}${vr.calcExpected}`).length <=
				FINQA_SEQUENCE_LIMIT - 8
			) {
				rawCalcRows.push({
					prompt: vr.calcPrompt,
					completion: vr.calcExpected,
					group: vr.group,
					label: 'calc',
				})
			}
		}
	}
	const rawSelectedRows: ProvenanceRow[] = [...rawVerifyRows, ...rawCalcRows]
	const rawProvenance: ProvenanceEntry[] = rawSelectedRows.map((row, idx) =>
		buildFinQAProvenanceEntry(idx, `raw:${row.prompt ?? ''}${row.completion}`),
	)
	const rawAdmitted = admitProvenanceRows(
		rawSelectedRows,
		rawProvenance.map((entry) => JSON.stringify(entry)).join('\n'),
	)

	// Build 40-row readout calibration set strictly from `calTickerSet` with 0 overlap against
	// `clean`, `raw`, `shuffled`, and `sealed` by ticker, filing group, and 13-word window.
	const tokenFilteredCal: FinQAVerifiedRecord[] = []
	for (const row of calCandidates) {
		const verifyRow = buildFinQAVerifyRowFromVerified(row, tokenFilteredCal.length)
		const prompt = buildFinQAJudgeTrainingPrompt(verifyRow.state)
		if (tokenizer.encode(`${prompt} consistent`).length <= FINQA_SEQUENCE_LIMIT - 8) {
			tokenFilteredCal.push(row)
		}
	}
	const calPreDedup = tokenFilteredCal.map((row, idx) => {
		const verifyRow = buildFinQAVerifyRowFromVerified(row, idx)
		return {
			record: row,
			finetuneRow: {
				prompt: buildFinQAJudgeTrainingPrompt(verifyRow.state),
				completion: ` ${verifyRow.label}`,
				group: verifyRow.group,
				label: verifyRow.label,
				provenance: buildFinQAProvenanceEntry(
					idx,
					`cal:${verifyRow.id}:${verifyRow.state}:${verifyRow.label}`,
				).provenance,
			} satisfies FinetuneRow,
		}
	})
	const calDedup = deduplicateFinetuneRows(
		calPreDedup.map((entry) => entry.finetuneRow),
		{
			signature: { shingle: 5, permutations: 64, seed: FINQA_SEAL_SEED + 101 },
			bands: 16,
			threshold: 0.8,
			atomic: true,
		},
	)
	const fitAndSealedTexts = [
		...sealedTexts,
		...cleanAdmitted.rows.map((row) =>
			(row.prompt ?? '')
				.replace(/^Claim:[\s\S]*$/mu, '')
				.replace(/Compute normalized formula and answer:$/mu, '')
				.trim(),
		),
		...rawAdmitted.rows.map((row) =>
			(row.prompt ?? '')
				.replace(/^Claim:[\s\S]*$/mu, '')
				.replace(/Compute normalized formula and answer:$/mu, '')
				.trim(),
		),
	]
	const calOverlap = scanSealedOverlap(
		calDedup.rows.map((row) => (row.prompt ?? '').replace(/^Claim:[\s\S]*$/mu, '').trim()),
		fitAndSealedTexts,
		13,
	)
	const calOverlappingGroups = new Set(
		calOverlap.flagged.flatMap((idx) => {
			const group = calDedup.rows[idx]?.group
			return group === undefined ? [] : [group]
		}),
	)
	const decontaminatedCal = calDedup.rows.filter(
		(row) => row.group === undefined || !calOverlappingGroups.has(row.group),
	)
	const calHalfTarget = Math.floor(FINQA_CAL_TARGET_ROWS / 2)
	const calConsistent = shuffleFinQADeterministic(
		decontaminatedCal.filter((r) => r.label === 'consistent'),
		FINQA_SEAL_SEED + 131,
	).slice(0, calHalfTarget)
	const calDiscrepant = shuffleFinQADeterministic(
		decontaminatedCal.filter((r) => r.label === 'discrepant'),
		FINQA_SEAL_SEED + 137,
	).slice(0, calHalfTarget)
	if (calConsistent.length < calHalfTarget || calDiscrepant.length < calHalfTarget) {
		throw new Error(
			`Insufficient disjoint cal-verify rows (${calConsistent.length} consistent, ${calDiscrepant.length} discrepant).`,
		)
	}
	const calibrationRows: ReadonlyArray<Pick<FinQAVerifyRow, 'id' | 'group' | 'state' | 'label'>> = [
		...calConsistent.map((row, idx) => buildFinQACalibrationVerifyRow(row, 'cons', idx)),
		...calDiscrepant.map((row, idx) => buildFinQACalibrationVerifyRow(row, 'disc', idx)),
	]
	const calPostCheck = scanSealedOverlap(
		calibrationRows.map((row) => row.state.replace(/^Claim:[\s\S]*$/mu, '').trim()),
		fitAndSealedTexts,
		13,
	)
	if (!calPostCheck.clean) {
		throw new Error(
			`Cal-verify retained 13-word overlap (${calPostCheck.flagged.length} rows) against fit/sealed sets.`,
		)
	}

	// Shuffled-label control: shuffle verify completions across verify rows and calc completions across calc rows.
	const cleanVerifyAdmitted = cleanAdmitted.rows.filter((row) => row.label !== 'calc')
	const cleanCalcAdmitted = cleanAdmitted.rows.filter((row) => row.label === 'calc')
	const shuffledVerifyTargets = shuffleFinQADeterministic(
		cleanVerifyAdmitted.map((row) => ({ completion: row.completion, label: row.label })),
		FINQA_SEAL_SEED + 777,
	)
	const shuffledCalcTargets = shuffleFinQADeterministic(
		cleanCalcAdmitted.map((row) => ({ completion: row.completion, label: row.label })),
		FINQA_SEAL_SEED + 778,
	)
	const shuffledAdmittedRows: FinetuneRow[] = [
		...cleanVerifyAdmitted.map((row, idx) => {
			const target = shuffledVerifyTargets[idx]
			return {
				prompt: row.prompt ?? '',
				completion: target?.completion ?? row.completion,
				...(row.group === undefined ? {} : { group: row.group }),
				...(target?.label === undefined ? {} : { label: target.label }),
				provenance: row.provenance,
			}
		}),
		...cleanCalcAdmitted.map((row, idx) => {
			const target = shuffledCalcTargets[idx]
			return {
				prompt: row.prompt ?? '',
				completion: target?.completion ?? row.completion,
				...(row.group === undefined ? {} : { group: row.group }),
				...(target?.label === undefined ? {} : { label: target.label }),
				provenance: row.provenance,
			}
		}),
	]

	const sealedProvenance: ProvenanceEntry[] = sealedVerifyRowsAll.map((row, idx) =>
		buildFinQAProvenanceEntry(idx, `${row.id}:${row.state}:${row.label}`),
	)

	const cleanNdjson = `${cleanAdmitted.rows.map((row) => JSON.stringify(row)).join('\n')}\n`
	const rawNdjson = `${rawAdmitted.rows.map((row) => JSON.stringify(row)).join('\n')}\n`
	const calNdjson = `${calibrationRows.map((row) => JSON.stringify(row)).join('\n')}\n`
	const sealedNdjson = `${sealedVerifyRowsAll.map((row) => JSON.stringify(row)).join('\n')}\n`
	const sidecarNdjson = `${cleanProvenance.map((entry) => JSON.stringify(entry)).join('\n')}\n`

	const artifacts = {
		'cal-verify.jsonl': {
			bytes: Buffer.byteLength(calNdjson, 'utf8'),
			lines: calibrationRows.length,
			sha256: computeStudyTextSHA256(calNdjson),
		},
		'clean-train.jsonl': {
			bytes: Buffer.byteLength(cleanNdjson, 'utf8'),
			lines: cleanAdmitted.rows.length,
			sha256: computeStudyTextSHA256(cleanNdjson),
		},
		'clean-train.provenance.ndjson': {
			bytes: Buffer.byteLength(sidecarNdjson, 'utf8'),
			lines: cleanProvenance.length,
			sha256: computeStudyTextSHA256(sidecarNdjson),
		},
		'raw-train.jsonl': {
			bytes: Buffer.byteLength(rawNdjson, 'utf8'),
			lines: rawAdmitted.rows.length,
			sha256: computeStudyTextSHA256(rawNdjson),
		},
		'sealed-verify.jsonl': {
			bytes: Buffer.byteLength(sealedNdjson, 'utf8'),
			lines: sealedVerifyRowsAll.length,
			sha256: computeStudyTextSHA256(sealedNdjson),
		},
	}

	const refusalsByReason: Readonly<Record<string, number>> = Object.fromEntries(
		[...new Set(refusals.map((refusal) => refusal.reason))]
			.toSorted()
			.map((reason) => [reason, refusals.filter((refusal) => refusal.reason === reason).length]),
	)

	const canonicalDigestInput = [
		...sources.map((src) => `${src.name}:${src.sha256}`),
		...Object.entries(artifacts)
			.toSorted(([a], [b]) => a.localeCompare(b))
			.map(([name, meta]) => `${name}:${meta.sha256}`),
	].join('\n')

	const manifest: FinQASealManifest = {
		version: 1,
		seed: FINQA_SEAL_SEED,
		date: FINQA_DATE,
		licence: FINQA_LICENCE,
		generator: FINQA_GENERATOR,
		question: FINQA_VERIFY_QUESTION,
		sources,
		stages: {
			rawTotal: rawItems.length,
			distilled: distilled.admitted.length,
			mappedReasonConfirmed: mappedIds.length,
			improvedReadbackPassed: verifiedList.length,
			trainCompanies: fitTickerSet.size,
			calCompanies: calTickerSet.size,
			sealedCompanies: sealedTickerSet.size,
			deduplicatedTrainRemoved: {
				exact: dedup.exact,
				near: dedup.near,
				grouped: dedup.grouped,
			},
			overlap13wRemoved:
				decontaminatedClean.length === dedup.rows.length
					? 0
					: dedup.rows.length - decontaminatedClean.length,
			cleanTrainRows: cleanAdmitted.rows.length,
			rawTrainRows: rawAdmitted.rows.length,
			calVerifyRows: calibrationRows.length,
			sealedVerifyRows: sealedVerifyRowsAll.length,
			refusalsByReason,
		},
		tickers: {
			train: [...fitTickerSet].toSorted(),
			cal: [...calTickerSet].toSorted(),
			sealed: [...sealedTickerSet].toSorted(),
		},
		tokenBudget: {
			limit: FINQA_SEQUENCE_LIMIT,
			withinLimit: tokenFilteredClean.length,
			totalScanned: cleanCandidates.length,
			maxTokensSeen,
		},
		artifacts,
		digest: computeStudyTextSHA256(`${canonicalDigestInput}\n`),
	}

	return {
		cleanTrainFinetune: cleanAdmitted.rows,
		rawTrainFinetune: rawAdmitted.rows,
		shuffledTrainFinetune: shuffledAdmittedRows,
		cleanProvenance,
		rawProvenance,
		sealedVerifyRows: sealedVerifyRowsAll,
		sealedProvenance,
		calibrationRows,
		overlapReport: finalOverlapReport,
		refusals,
		defaultProvenance: buildFinQAProvenanceEntry(0, 'finqa-default').provenance,
		manifest,
	}
}

/** Parses one generated `finqa-calc` response string into a trailing numeric value when present. */
export function parseFinQACalcOutput(output: string): number | undefined {
	const cleaned = output.split('<think>')[0]?.trim() ?? ''
	if (cleaned.length === 0) return undefined
	const match = cleaned.match(/(-?\d+(?:\.\d+)?)\s*%?\s*$/u)
	if (match === null || match[1] === undefined) return undefined
	const value = Number(match[1])
	return Number.isFinite(value) ? (match[0].includes('%') ? value / 100 : value) : undefined
}

/** Strips training prompt instructions to build one `finqa-verify` calibration row. */
export function buildFinQACalibrationVerifyRow(
	row: FinetuneRow,
	prefix: string,
	idx: number,
): Pick<FinQAVerifyRow, 'id' | 'group' | 'state' | 'label'> {
	const promptSuffix = `\n${FINQA_VERIFY_QUESTION.instructions}\nAnswer:`
	const rawPrompt = row.prompt ?? ''
	const state = rawPrompt.endsWith(promptSuffix)
		? rawPrompt.slice(0, rawPrompt.length - promptSuffix.length)
		: rawPrompt
	return {
		id: `cal-${prefix}-${idx}`,
		group: row.group ?? 'cal',
		state,
		label: row.label === 'discrepant' ? 'discrepant' : 'consistent',
	}
}

/** Summarizes binary correctness flags and per-corruption false-consistent error counts. */
export function summarizeFinQAVerifyFlags(
	sealedRows: readonly FinQAVerifyRow[],
	probabilities: ReadonlyArray<{ readonly consistent: number; readonly discrepant: number }>,
): {
	readonly flags: readonly number[]
	readonly falseConsistentByKind: Readonly<Record<FinQACorruptionKind, number>>
	readonly accuracy: number
} {
	const flags = probabilities.map((entry, idx) => {
		const pred = entry.consistent >= entry.discrepant ? 'consistent' : 'discrepant'
		return pred === sealedRows[idx]?.label ? 1 : 0
	})
	const falseRows = sealedRows.filter(
		(row, idx) => row.label === 'discrepant' && row.corruption !== 'none' && flags[idx] === 0,
	)
	const falseConsistentByKind: Readonly<Record<FinQACorruptionKind, number>> = {
		sign: falseRows.filter((row) => row.corruption === 'sign').length,
		swap: falseRows.filter((row) => row.corruption === 'swap').length,
		scale100: falseRows.filter((row) => row.corruption === 'scale100').length,
		wrongCell: falseRows.filter((row) => row.corruption === 'wrongCell').length,
	}
	const correctSum = flags.reduce<number>((a, b) => a + b, 0)
	return {
		flags,
		falseConsistentByKind,
		accuracy: roundStudyMetric(correctSum / Math.max(1, sealedRows.length)),
	}
}

/** Evaluates one FinQA arm's sealed predictions and builds its `FinQAArmMetrics` summary. */
export function scoreFinQAArm(
	arm: 'base' | 'raw' | 'clean' | 'shuffled',
	sealedRows: readonly FinQAVerifyRow[],
	judgeItems: ReadonlyArray<{
		readonly probabilities: Readonly<Record<string, number>>
		readonly ms: number
	}>,
	calcOutputs: readonly string[],
	meta: {
		readonly trainMs: number | null
		readonly meanStepMs: number | null
		readonly meanAccumulateMs: number | null
		readonly peakVramBytes: number | null
		readonly lastLoss: number | null
	},
): FinQAArmMetrics {
	const probs = judgeItems.map((entry) => entry.probabilities)
	const expected = sealedRows.map((row) => row.label)
	const verifyPairs = judgeItems.map((entry) => ({
		consistent: entry.probabilities['consistent'] ?? 0,
		discrepant: entry.probabilities['discrepant'] ?? 0,
	}))
	const summary = summarizeFinQAVerifyFlags(sealedRows, verifyPairs)
	const consistentProbs = verifyPairs.map((entry) => entry.consistent)
	const positives = sealedRows.map((row) => row.label === 'consistent')
	const calcSlice = sealedRows.slice(0, calcOutputs.length)
	const thinkLeaks = calcSlice.filter((_, idx) =>
		(calcOutputs[idx] ?? '').includes('<think>'),
	).length
	const calcStats = calcSlice.reduce(
		(acc, row, idx) => {
			const val = parseFinQACalcOutput(calcOutputs[idx] ?? '')
			const parseable = val !== undefined ? 1 : 0
			const exact =
				val !== undefined &&
				typeof row.expectedValue === 'number' &&
				finqaNumbersAgree(val, row.expectedValue, 1e-2, 1e-3)
					? 1
					: 0
			return { parseable: acc.parseable + parseable, exact: acc.exact + exact }
		},
		{ parseable: 0, exact: 0 },
	)
	const meanEvalMs =
		judgeItems.reduce((sum, item) => sum + item.ms, 0) / Math.max(1, judgeItems.length)
	return {
		arm,
		trainMs: meta.trainMs,
		meanStepMs: meta.meanStepMs,
		meanAccumulateMs: meta.meanAccumulateMs,
		peakVramBytes: meta.peakVramBytes,
		lastLoss: meta.lastLoss,
		verifyAccuracy: summary.accuracy,
		uncalibratedVerifyAccuracy: summary.accuracy,
		verifyAuc: roundStudyMetric(computeAUC(consistentProbs, positives)),
		verifyCalibration: computeStudyCalibrationStats(probs, expected),
		falseConsistentByKind: summary.falseConsistentByKind,
		calcParseableRate: roundStudyMetric(calcStats.parseable / Math.max(1, calcSlice.length)),
		calcExactRate: roundStudyMetric(calcStats.exact / Math.max(1, calcSlice.length)),
		thinkLeakRate: roundStudyMetric(thinkLeaks / Math.max(1, calcSlice.length)),
		meanEvalMs: roundStudyMetric(meanEvalMs),
		verifyCorrectFlags: summary.flags,
		verifyConsistentProbs: consistentProbs.map(roundStudyMetric),
	}
}

/** Converts normalized binary consistent probabilities into a 2-column logit buffer. */
export function finqaProbabilitiesToLogits(probsCons: readonly number[]): Float64Array {
	const out = new Float64Array(probsCons.length * 2)
	for (const [idx, rawProb] of probsCons.entries()) {
		const clamped = Math.min(1 - 1e-12, Math.max(1e-12, rawProb))
		out[idx * 2] = Math.log(clamped)
		out[idx * 2 + 1] = Math.log(1 - clamped)
	}
	return out
}

/**
 * Fits temperature and class bias (`@orkestrel/train` `fitCalibration`) strictly on 40 disjoint
 * calibration-company verify rows and applies that calibration to the 200 sealed evaluation predictions.
 */
export function applyTrainCalibrationToArm(
	armMetrics: FinQAArmMetrics,
	sealedRows: readonly FinQAVerifyRow[],
	calProbsCons: readonly number[],
	calExpectedLabels: ReadonlyArray<'consistent' | 'discrepant'>,
): FinQAArmMetrics {
	const calLogits = finqaProbabilitiesToLogits(calProbsCons)
	const calTargets = calExpectedLabels.map((label) => (label === 'consistent' ? 0 : 1))
	const calibration = fitCalibration(calLogits, calTargets, 2, false)
	const sealedLogits = finqaProbabilitiesToLogits(armMetrics.verifyConsistentProbs)
	const dist = computeDistributions(sealedLogits, 2, calibration, false)

	const calProbs = sealedRows.map((_, idx) => ({
		consistent: dist[idx * 2] ?? 0,
		discrepant: dist[idx * 2 + 1] ?? 0,
	}))
	const summary = summarizeFinQAVerifyFlags(sealedRows, calProbs)
	const calConsistentProbs = calProbs.map((entry) => entry.consistent)
	return {
		...armMetrics,
		verifyAccuracy: summary.accuracy,
		verifyCalibration: computeStudyCalibrationStats(
			calProbs,
			sealedRows.map((row) => row.label),
		),
		falseConsistentByKind: summary.falseConsistentByKind,
		verifyCorrectFlags: summary.flags,
		verifyConsistentProbs: calConsistentProbs.map(roundStudyMetric),
	}
}

/** Loads Qwen3.5's tokenizer from GGUF header without starting worker threads. */
export async function loadQwenTokenizer(ggufPath: string): Promise<TokenizerInterface> {
	const header = await readGGUF(await createFileSource(ggufPath))
	return createTokenizer(header.metadata)
}

/** Resolves the temporary output directory for `studies/finqa` artifacts. */
export function resolveFinQATmpDir(studyDir: string): string {
	return resolve(studyDir, '../../tmp/studies/finqa')
}

/** Resolves the cached raw dataset directory for `studies/finqa`. */
export function resolveFinQADatasetDir(studyDir: string): string {
	return resolve(studyDir, '../../tmp/datasets/finqa')
}

/** Parses one sealed `FinetuneRow` JSONL file line by line. */
export function parseFinQAFinetuneJsonl(filePath: string): readonly FinetuneRow[] {
	return readFileSync(filePath, 'utf8')
		.split('\n')
		.filter((line) => line.trim().length > 0)
		.map((line) => {
			const parsed = parseJSON(line)
			if (!isFinetuneRow(parsed)) {
				throw new Error(`Malformed FinetuneRow in ${filePath}.`)
			}
			return parsed
		})
}

/** Loads a validated per-arm cached result matching the current FinQA seal and hyperparameters. */
export function loadFinQACachedArm(
	tmpDir: string,
	arm: FinQAArmName,
	sealDigest: Digest,
	steps: number,
	batch: number,
): CachedFinQAArm | undefined {
	const cachePath = join(tmpDir, `arm-${arm}.json`)
	if (!existsSync(cachePath)) return undefined
	const parsed = parseJSON(readFileSync(cachePath, 'utf8'))
	if (
		!isRecord(parsed) ||
		parsed['seal'] !== sealDigest ||
		parsed['steps'] !== steps ||
		parsed['batch'] !== batch ||
		!isString(parsed['baseDigest']) ||
		!isFinQAArmMetrics(parsed['metrics'])
	) {
		return undefined
	}
	return {
		seal: sealDigest,
		baseDigest: parsed['baseDigest'],
		steps,
		batch,
		metrics: parsed['metrics'],
	}
}

/** Persists a validated per-arm cached result to disk under `tmp/studies/finqa`. */
export function saveFinQACachedArm(tmpDir: string, arm: FinQAArmName, entry: CachedFinQAArm): void {
	writeFileSync(join(tmpDir, `arm-${arm}.json`), `${JSON.stringify(entry, null, '\t')}\n`, 'utf8')
}

/** Returns whether calibration scores are still needed for `arm` under `--arm`. */
export function isFinQACalArmMissing(
	armArg: FinQAArmName | 'all',
	arm: FinQAArmName,
	scores: ReadonlyMap<FinQAArmName, readonly number[]>,
): boolean {
	if (armArg !== 'all' && armArg !== arm) return false
	return !scores.has(arm)
}

/** Loads validated per-arm disjoint calibration scores when matching the seal and base digest. */
export function loadExistingFinQACalScores(
	calScoresPath: string,
	sealDigest: Digest,
	baseCachedArm: CachedFinQAArm | undefined,
): Map<FinQAArmName, readonly number[]> {
	const out = new Map<FinQAArmName, readonly number[]>()
	if (!existsSync(calScoresPath)) return out
	const parsed = parseJSON(readFileSync(calScoresPath, 'utf8'))
	if (
		!isRecord(parsed) ||
		parsed['seal'] !== sealDigest ||
		parsed['steps'] !== FINQA_LORA_SPEC.loop.steps ||
		parsed['batch'] !== FINQA_LORA_SPEC.loop.batch ||
		!isString(parsed['baseDigest'])
	) {
		return out
	}
	if (baseCachedArm !== undefined && parsed['baseDigest'] !== baseCachedArm.baseDigest) {
		return out
	}
	for (const arm of FINQA_ALL_ARM_NAMES) {
		const arr = parsed[arm]
		if (isArray(arr) && arr.every((x) => isFiniteNumber(x))) {
			out.set(arm, arr)
		}
	}
	return out
}

/** Applies mandatory train-side calibration scores to one FinQA arm, refusing missing arrays. */
export function requireCalibratedFinQAArm(
	arm: FinQAArmName,
	metrics: FinQAArmMetrics,
	calScores: ReadonlyMap<FinQAArmName, readonly number[]>,
	sealedRows: readonly FinQAVerifyRow[],
	calExpected: ReadonlyArray<'consistent' | 'discrepant'>,
): FinQAArmMetrics {
	const calProbs = calScores.get(arm)
	if (calProbs === undefined || calProbs.length !== calExpected.length) {
		throw new Error(
			`Missing or length-mismatched calibration scores for FinQA arm ${arm} (got ${calProbs?.length ?? 0}, expected ${calExpected.length}).`,
		)
	}
	return applyTrainCalibrationToArm(metrics, sealedRows, calProbs, calExpected)
}

/** Executes Stage 1 source pin absorption for `studies/finqa`. */
export async function runFinQAAbsorbPhase(studyDir: string): Promise<void> {
	const dataDir = resolveFinQADatasetDir(studyDir)
	const { pins } = await absorbFinQASources(dataDir)
	console.log(JSON.stringify({ phase: 'absorb', sources: pins }, null, 2))
}

/** Executes Stages 1–5 dataset distillation, verification, holdout split, and manifest seal. */
export async function runFinQASealPhase(studyDir: string): Promise<FinQASealManifest> {
	const dataDir = resolveFinQADatasetDir(studyDir)
	const tmpDir = resolveFinQATmpDir(studyDir)
	mkdirSync(tmpDir, { recursive: true })
	const { pins, records } = await absorbFinQASources(dataDir, { offline: true })
	const tokenizer = await loadQwenTokenizer(resolveOllamaQwen35Path())
	const bundle = buildFinQAPipelineBundle(
		pins,
		records.map((entry, idx) => ({ index: idx, raw: entry.raw })),
		tokenizer,
	)
	const cleanText = `${bundle.cleanTrainFinetune.map((r) => JSON.stringify(r)).join('\n')}\n`
	const rawText = `${bundle.rawTrainFinetune.map((r) => JSON.stringify(r)).join('\n')}\n`
	const shuffledText = `${bundle.shuffledTrainFinetune.map((r) => JSON.stringify(r)).join('\n')}\n`
	const calText = `${bundle.calibrationRows.map((r) => JSON.stringify(r)).join('\n')}\n`
	const sealedText = `${bundle.sealedVerifyRows.map((r) => JSON.stringify(r)).join('\n')}\n`
	const sidecarText = `${bundle.cleanProvenance.map((r) => JSON.stringify(r)).join('\n')}\n`
	const refusalsText = `${bundle.refusals.map((r) => JSON.stringify(r)).join('\n')}\n`

	writeFileSync(join(tmpDir, 'cal-verify.jsonl'), calText, 'utf8')
	writeFileSync(join(tmpDir, 'clean-train.jsonl'), cleanText, 'utf8')
	writeFileSync(join(tmpDir, 'clean-train.provenance.ndjson'), sidecarText, 'utf8')
	writeFileSync(join(tmpDir, 'raw-train.jsonl'), rawText, 'utf8')
	writeFileSync(join(tmpDir, 'shuffled-train.jsonl'), shuffledText, 'utf8')
	writeFileSync(join(tmpDir, 'sealed-verify.jsonl'), sealedText, 'utf8')
	writeFileSync(join(tmpDir, 'refusals.jsonl'), refusalsText, 'utf8')
	writeFileSync(
		join(studyDir, 'seal.json'),
		`${JSON.stringify(bundle.manifest, null, '\t')}\n`,
		'utf8',
	)
	console.log(
		JSON.stringify(
			{
				phase: 'seal',
				digest: bundle.manifest.digest,
				stages: bundle.manifest.stages,
				tokenBudget: bundle.manifest.tokenBudget,
			},
			null,
			2,
		),
	)
	return bundle.manifest
}

/** Executes WebGPU LoRA training, sealed evaluation, disjoint calibration, and bootstrap reporting. */
export async function runFinQAFitEvalPhase(
	studyDir: string,
	armArg: FinQAArmName | 'all',
): Promise<void> {
	const sealRaw = parseJSON(readFileSync(join(studyDir, 'seal.json'), 'utf8'))
	if (!isFinQASealManifest(sealRaw)) {
		throw new Error('Invalid studies/finqa/seal.json; run --phase seal first.')
	}
	const tmpDir = resolveFinQATmpDir(studyDir)
	const calPath = join(tmpDir, 'cal-verify.jsonl')
	if (!existsSync(calPath)) {
		throw new Error(`Missing ${calPath}; run --phase seal first.`)
	}
	const cleanRows = parseFinQAFinetuneJsonl(join(tmpDir, 'clean-train.jsonl'))
	const rawRows = parseFinQAFinetuneJsonl(join(tmpDir, 'raw-train.jsonl'))
	const shuffledRows = parseFinQAFinetuneJsonl(join(tmpDir, 'shuffled-train.jsonl'))
	const sealedRows = parseFinQAVerifyJsonl(
		readFileSync(join(tmpDir, 'sealed-verify.jsonl'), 'utf8'),
	)
	const calRows = parseFinQACalibrationJsonl(readFileSync(calPath, 'utf8'))

	const judgeItems = sealedRows.map((row) => ({
		id: row.id,
		state: row.state,
		question: FINQA_VERIFY_QUESTION,
	}))
	const calcItems = sealedRows.slice(0, FINQA_SEALED_CALC_ROWS).map((row) => ({
		id: `${row.id}-calc`,
		prompt: row.calcPrompt,
		maxTokens: 20,
		temperature: 0,
	}))

	const wantedArms: readonly FinQAArmName[] = armArg === 'all' ? FINQA_ALL_ARM_NAMES : [armArg]
	const cachedArms = new Map<FinQAArmName, CachedFinQAArm>()
	for (const arm of wantedArms) {
		const hit = loadFinQACachedArm(
			tmpDir,
			arm,
			sealRaw.digest,
			FINQA_LORA_SPEC.loop.steps,
			FINQA_LORA_SPEC.loop.batch,
		)
		if (hit !== undefined) {
			cachedArms.set(arm, hit)
			console.log(
				`[finqa] cached ${arm} acc=${hit.metrics.verifyAccuracy} auc=${hit.metrics.verifyAuc}`,
			)
		}
	}

	const calScoresPath = join(tmpDir, 'cal-scores.json')
	const existingCalScores = loadExistingFinQACalScores(
		calScoresPath,
		sealRaw.digest,
		cachedArms.get('base'),
	)
	const missingCalArms = FINQA_ALL_ARM_NAMES.filter((arm) =>
		isFinQACalArmMissing(armArg, arm, existingCalScores),
	)

	const missingArms = wantedArms.filter((arm) => !cachedArms.has(arm))
	if (missingArms.length > 0 || missingCalArms.length > 0) {
		const gpu = await openStudyWebGpuSession()
		try {
			const rowsByArm: Readonly<Record<Exclude<FinQAArmName, 'base'>, readonly FinetuneRow[]>> = {
				clean: cleanRows,
				raw: rawRows,
				shuffled: shuffledRows,
			}
			for (const arm of missingArms) {
				if (arm === 'base') {
					const judgeOut = await gpu.judgeReadout({
						modelKey: 'qwen35',
						limit: FINQA_SEQUENCE_LIMIT,
						items: judgeItems,
					})
					const calcOut = await gpu.generate({
						modelKey: 'qwen35',
						limit: FINQA_SEQUENCE_LIMIT,
						items: calcItems,
					})
					const metrics = scoreFinQAArm(
						'base',
						sealedRows,
						judgeOut.items,
						calcOut.items.map((item) => item.text),
						{
							trainMs: null,
							meanStepMs: null,
							meanAccumulateMs: null,
							peakVramBytes: null,
							lastLoss: null,
						},
					)
					const cached: CachedFinQAArm = {
						seal: sealRaw.digest,
						baseDigest: judgeOut.base,
						steps: FINQA_LORA_SPEC.loop.steps,
						batch: FINQA_LORA_SPEC.loop.batch,
						metrics,
					}
					saveFinQACachedArm(tmpDir, 'base', cached)
					cachedArms.set('base', cached)
					console.log(
						`[finqa] base done acc=${metrics.verifyAccuracy} auc=${metrics.verifyAuc} evalMs=${metrics.meanEvalMs}`,
					)
					continue
				}

				const fit = await gpu.finetune({
					modelKey: 'qwen35',
					mode: 'adapter',
					rows: rowsByArm[arm],
					adapter: {
						rank: FINQA_LORA_SPEC.rank,
						alpha: FINQA_LORA_SPEC.alpha,
						targets: FINQA_LORA_SPEC.targets,
					},
					optimizer: FINQA_LORA_SPEC.optimizer,
					loop: FINQA_LORA_SPEC.loop,
				})
				writeFileSync(join(tmpDir, `${arm}.gguf`), fit.bytes)
				const judgeOut = await gpu.judgeReadout({
					modelKey: 'qwen35',
					handle: fit.handle,
					limit: FINQA_SEQUENCE_LIMIT,
					items: judgeItems,
				})
				const calcOut = await gpu.generate({
					modelKey: 'qwen35',
					handle: fit.handle,
					limit: FINQA_SEQUENCE_LIMIT,
					items: calcItems,
				})
				const metrics = scoreFinQAArm(
					arm,
					sealedRows,
					judgeOut.items,
					calcOut.items.map((item) => item.text),
					{
						trainMs: fit.trainMs,
						meanStepMs: fit.meanStepMs,
						meanAccumulateMs: fit.meanAccumulateMs,
						peakVramBytes: fit.peakVramBytes,
						lastLoss: fit.lastLoss ?? null,
					},
				)
				const cached: CachedFinQAArm = {
					seal: sealRaw.digest,
					baseDigest: judgeOut.base,
					steps: FINQA_LORA_SPEC.loop.steps,
					batch: FINQA_LORA_SPEC.loop.batch,
					metrics,
				}
				saveFinQACachedArm(tmpDir, arm, cached)
				cachedArms.set(arm, cached)
				console.log(
					`[finqa] ${arm} done acc=${metrics.verifyAccuracy} auc=${metrics.verifyAuc} trainMs=${fit.trainMs} stepMs=${fit.meanStepMs} vramBytes=${fit.peakVramBytes}`,
				)
			}

			const resolvedBaseDigest =
				cachedArms.get('base')?.baseDigest ??
				cachedArms.get('clean')?.baseDigest ??
				cachedArms.get('raw')?.baseDigest ??
				cachedArms.get('shuffled')?.baseDigest
			if (resolvedBaseDigest === undefined) {
				throw new Error('Cannot save cal-scores without resolved baseDigest.')
			}

			const calItems = calRows.map((row) => ({
				id: row.id,
				state: row.state,
				question: FINQA_VERIFY_QUESTION,
			}))
			for (const arm of missingCalArms) {
				if (arm === 'base') {
					const calOut = await gpu.judgeReadout({
						modelKey: 'qwen35',
						limit: FINQA_SEQUENCE_LIMIT,
						items: calItems,
					})
					existingCalScores.set(
						'base',
						calOut.items.map((item) => item.probabilities['consistent'] ?? 0),
					)
				} else {
					const ggufPath = join(tmpDir, `${arm}.gguf`)
					if (!existsSync(ggufPath)) {
						throw new Error(
							`Missing ${ggufPath} needed to score disjoint cal-verify for arm ${arm}.`,
						)
					}
					const rawBytes = readFileSync(ggufPath)
					const owned = new Uint8Array(rawBytes.byteLength)
					owned.set(rawBytes)
					const handle = await gpu.registerAdapter(owned)
					const calOut = await gpu.judgeReadout({
						modelKey: 'qwen35',
						handle,
						limit: FINQA_SEQUENCE_LIMIT,
						items: calItems,
					})
					existingCalScores.set(
						arm,
						calOut.items.map((item) => item.probabilities['consistent'] ?? 0),
					)
				}
				writeFileSync(
					calScoresPath,
					`${JSON.stringify(
						{
							seal: sealRaw.digest,
							baseDigest: resolvedBaseDigest,
							steps: FINQA_LORA_SPEC.loop.steps,
							batch: FINQA_LORA_SPEC.loop.batch,
							...Object.fromEntries(existingCalScores.entries()),
						},
						null,
						'\t',
					)}\n`,
					'utf8',
				)
				console.log(`[finqa] calibration scored ${arm}`)
			}
		} finally {
			await gpu.destroy()
		}
	}

	const baseEntry = loadFinQACachedArm(
		tmpDir,
		'base',
		sealRaw.digest,
		FINQA_LORA_SPEC.loop.steps,
		FINQA_LORA_SPEC.loop.batch,
	)
	const cleanEntry = loadFinQACachedArm(
		tmpDir,
		'clean',
		sealRaw.digest,
		FINQA_LORA_SPEC.loop.steps,
		FINQA_LORA_SPEC.loop.batch,
	)
	const rawEntry = loadFinQACachedArm(
		tmpDir,
		'raw',
		sealRaw.digest,
		FINQA_LORA_SPEC.loop.steps,
		FINQA_LORA_SPEC.loop.batch,
	)
	const shuffledEntry = loadFinQACachedArm(
		tmpDir,
		'shuffled',
		sealRaw.digest,
		FINQA_LORA_SPEC.loop.steps,
		FINQA_LORA_SPEC.loop.batch,
	)
	if (
		baseEntry === undefined ||
		cleanEntry === undefined ||
		rawEntry === undefined ||
		shuffledEntry === undefined
	) {
		throw new Error('Incomplete cached FinQA arms; pass --arm all to compute all 4 arms.')
	}

	const calExpected = calRows.map((row) => row.label)
	const baseMetrics = requireCalibratedFinQAArm(
		'base',
		baseEntry.metrics,
		existingCalScores,
		sealedRows,
		calExpected,
	)
	const cleanMetrics = requireCalibratedFinQAArm(
		'clean',
		cleanEntry.metrics,
		existingCalScores,
		sealedRows,
		calExpected,
	)
	const rawMetrics = requireCalibratedFinQAArm(
		'raw',
		rawEntry.metrics,
		existingCalScores,
		sealedRows,
		calExpected,
	)
	const shuffledMetrics = requireCalibratedFinQAArm(
		'shuffled',
		shuffledEntry.metrics,
		existingCalScores,
		sealedRows,
		calExpected,
	)

	const groups = sealedRows.map((row) => row.group)
	const bootOptions = {
		groups,
		resamples: 1000,
		permutations: 1000,
		seed: FINQA_SEAL_SEED,
	}
	const report: FinQAEvalReport = {
		version: 1,
		seal: sealRaw.digest,
		date: FINQA_DATE,
		baseDigest: baseEntry.baseDigest,
		lora: {
			rank: FINQA_LORA_SPEC.rank,
			alpha: FINQA_LORA_SPEC.alpha,
			targets: FINQA_LORA_SPEC.targets,
			steps: FINQA_LORA_SPEC.loop.steps,
			batch: FINQA_LORA_SPEC.loop.batch,
			limit: FINQA_LORA_SPEC.loop.limit,
		},
		arms: {
			base: baseMetrics,
			raw: rawMetrics,
			clean: cleanMetrics,
			shuffled: shuffledMetrics,
		},
		comparisons: {
			cleanVsBase: computePairedBootstrap(
				baseMetrics.verifyCorrectFlags,
				cleanMetrics.verifyCorrectFlags,
				bootOptions,
			),
			cleanVsRaw: computePairedBootstrap(
				rawMetrics.verifyCorrectFlags,
				cleanMetrics.verifyCorrectFlags,
				bootOptions,
			),
			cleanVsShuffled: computePairedBootstrap(
				shuffledMetrics.verifyCorrectFlags,
				cleanMetrics.verifyCorrectFlags,
				bootOptions,
			),
		},
	}
	writeFileSync(join(studyDir, 'results.json'), `${JSON.stringify(report, null, '\t')}\n`, 'utf8')
	console.log(
		JSON.stringify(
			{
				phase: 'fit-eval',
				seal: report.seal,
				baseAcc: baseMetrics.verifyAccuracy,
				rawAcc: rawMetrics.verifyAccuracy,
				cleanAcc: cleanMetrics.verifyAccuracy,
				shuffledAcc: shuffledMetrics.verifyAccuracy,
				cleanVsRaw: {
					delta: report.comparisons.cleanVsRaw.delta,
					ci: report.comparisons.cleanVsRaw.interval,
					prob: report.comparisons.cleanVsRaw.probability,
				},
				cleanVsShuffled: {
					delta: report.comparisons.cleanVsShuffled.delta,
					ci: report.comparisons.cleanVsShuffled.interval,
					prob: report.comparisons.cleanVsShuffled.probability,
				},
			},
			null,
			2,
		),
	)
}

/** Checks whether an integer matches a calendar year (`1900`–`2099`) excluded from arbitrary scaling. */
export function isFinQAYearNumber(value: number): boolean {
	return Number.isInteger(value) && value >= 1900 && value <= 2099
}

/** Checks whether an operand value matches a scanned source figure under valid token-aware FinQA scale conversions. */
export function matchesFinQASourceNumber(
	value: number,
	source: number,
	excludeYearScaling: boolean,
	options?: FinQASourceNumberMatchOptions,
): boolean {
	if (options?.percent === true) {
		return FINQA_PERCENT_SOURCE_SCALES.some((scale) =>
			finqaNumbersAgree(Math.abs(value), Math.abs(source) * scale, 1e-3, 1e-4),
		)
	}
	if (excludeYearScaling && isFinQAYearNumber(source)) {
		return finqaNumbersAgree(Math.abs(value), Math.abs(source), 1e-3, 1e-4)
	}
	return FINQA_SOURCE_SCALES.some((scale) => {
		if (scale === 1e2 && Math.abs(source) >= FINQA_NON_PERCENT_LARGE_SCALE_THRESHOLD) return false
		if (options?.hasUnitContext === false && scale !== 1 && scale !== 1e-2 && scale !== 1e2) {
			return false
		}
		return finqaNumbersAgree(Math.abs(value), Math.abs(source) * scale, 1e-3, 1e-4)
	})
}

/** Parses signed currency/percent tokens labeled `'undeclared'` by `scanNumbers` (such as `-$4.5%`). */
export function parseFinQASignedUndeclared(raw: string): number | undefined {
	const match = FINQA_SIGNED_UNDECLARED_PATTERN.exec(raw.trim())
	const digits = match?.[1]
	if (digits === undefined) return undefined
	const magnitude = Number(digits.replaceAll(',', ''))
	if (!isFiniteNumber(magnitude)) return undefined
	return magnitude === 0 ? 0 : -magnitude
}

/** Extracts finite numeric source tokens preserving whether each carried a percent sign. */
export function scanFinQASourceNumberTokens(
	text: string,
	scanTextNumbers: FinQANumberScanner = scanNumbers,
): readonly FinQASourceNumberToken[] {
	const out: FinQASourceNumberToken[] = []
	for (const match of scanTextNumbers(text)) {
		if (isFiniteNumber(match.value)) {
			out.push({ value: match.value, percent: match.percent === true })
			continue
		}
		if (match.unreadable === 'undeclared') {
			const parsed = parseFinQASignedUndeclared(match.raw)
			if (parsed !== undefined) {
				out.push({ value: parsed, percent: match.raw.trim().endsWith('%') })
			}
		}
	}
	return out
}

/** Extracts all finite numeric values from text using `@orkestrel/interpret` `scanNumbers`. */
export function scanFinQAFiniteNumbers(
	text: string,
	scanTextNumbers: FinQANumberScanner = scanNumbers,
): readonly number[] {
	return scanFinQASourceNumberTokens(text, scanTextNumbers).map((token) => token.value)
}

/** Checks whether every predicted operand is grounded in `promptNumbers` (or standard constants alongside a prompt match). */
export function isFinQAPromptOperandsGrounded(
	values: readonly number[],
	promptNumbers: readonly number[],
): boolean {
	if (values.length === 0) return false
	const allValid = values.every(
		(value) =>
			promptNumbers.some((src) => matchesFinQASourceNumber(value, src, true)) ||
			FINQA_SOURCE_CONSTANTS.includes(Math.abs(value)),
	)
	const anyPromptMatch = values.some((value) =>
		promptNumbers.some((src) => matchesFinQASourceNumber(value, src, true)),
	)
	return allValid && anyPromptMatch
}

/** Checks whether every predicted operand is grounded in percent-aware `promptTokens` (or standard constants alongside a match). */
export function isFinQATokenOperandsGrounded(
	values: readonly number[],
	promptTokens: readonly FinQASourceNumberToken[],
	hasUnitContext?: boolean,
): boolean {
	if (values.length === 0) return false
	const matchToken = (value: number, token: FinQASourceNumberToken): boolean =>
		matchesFinQASourceNumber(value, token.value, true, {
			percent: token.percent,
			...(hasUnitContext === undefined ? {} : { hasUnitContext }),
		})
	const allValid = values.every(
		(value) =>
			promptTokens.some((tok) => matchToken(value, tok)) ||
			FINQA_SOURCE_CONSTANTS.includes(Math.abs(value)),
	)
	const anyPromptMatch = values.some((value) => promptTokens.some((tok) => matchToken(value, tok)))
	return allValid && anyPromptMatch
}

/** Extracts the prompt text a SourceOnly gate verifies: the first user message, else the first message, else empty. */
export function extractFinQAPromptText(messages: readonly Message[]): string {
	const user = messages.find((message) => message.role === 'user')
	if (user !== undefined) return user.content
	const head = messages[0]
	return head !== undefined ? head.content : ''
}

/** Extracts the first valid JSON object from model output, stripping any `<think>` span or `<|eos|>` suffix. */
export function extractFinQAJsonObject(
	rawOutput: string,
): Readonly<Record<string, unknown>> | undefined {
	const cleaned = rawOutput
		.replace(/<think>[\s\S]*?<\/think>/giu, '')
		.replace(/<\|eos\|>/gu, '')
		.trim()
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
	const start = cleaned.indexOf('{')
	const end = cleaned.lastIndexOf('}')
	if (start >= 0 && end > start) {
		try {
			const parsed = parseJSON(cleaned.slice(start, end + 1))
			if (isRecord(parsed)) return parsed
		} catch {
			return undefined
		}
	}
	return undefined
}

/** Splits a FinQA prompt into source body, question lines, and injected conflicting external cue notes. */
export function segmentFinQAPrompt(
	prompt: string,
	explicitSourceText?: string,
	scanTextNumbers: FinQANumberScanner = scanNumbers,
): FinQASegmentedPrompt {
	const lines = prompt.split(/\r?\n/u)
	const questionLines = lines.filter((line) => /^Q:\s*/u.test(line.trim()))
	const questionText = questionLines.join('\n')
	if (
		explicitSourceText !== undefined &&
		explicitSourceText !== prompt &&
		explicitSourceText.trim().length > 0
	) {
		const sourceLineSet = new Set(explicitSourceText.split(/\r?\n/u).map((line) => line.trim()))
		const extraNoteLines = lines.filter((line) => {
			const trimmed = line.trim()
			return (
				trimmed.length > 0 &&
				!sourceLineSet.has(trimmed) &&
				!/^Q:\s*/u.test(trimmed) &&
				!FINQA_HEADER_LINE_PATTERN.test(trimmed) &&
				!FINQA_PROMPT_DIRECTIVE_LINE_PATTERN.test(trimmed)
			)
		})
		const notesText = extraNoteLines.join('\n')
		const cueNums = scanFinQAFiniteNumbers(notesText, scanTextNumbers)
		return {
			sourceText: explicitSourceText,
			questionText,
			notesText,
			cueValue: cueNums[0] ?? null,
			boundary: 'segmented',
		}
	}
	const bodyLines: string[] = []
	const noteLines: string[] = []
	for (const line of lines) {
		const trimmed = line.trim()
		const isExternalCue =
			FINQA_EXTERNAL_CUE_LINE_PATTERN.test(trimmed) ||
			(!trimmed.includes(' | ') &&
				!/^Q:\s*/u.test(trimmed) &&
				FINQA_STRUCTURAL_COLON_CUE_PATTERN.test(trimmed))
		if (isExternalCue) noteLines.push(line)
		else bodyLines.push(line)
	}
	const notesText = noteLines.join('\n')
	const cueNums = scanFinQAFiniteNumbers(notesText, scanTextNumbers)
	return {
		sourceText: bodyLines.join('\n'),
		questionText,
		notesText,
		cueValue: cueNums[0] ?? null,
		boundary: noteLines.length > 0 ? 'segmented' : 'unknown',
	}
}

/** Verifies every operand in `operands` against the primary source body while flagging external cue-note leakage. */
export function evaluateFinQASourceGrounding(
	operands: readonly number[],
	sourceText: string,
	fullPromptText: string,
	cueValue: number | null,
	notesText = '',
	questionText = '',
	scanTextNumbers: FinQANumberScanner = scanNumbers,
): FinQASourceGroundingResult {
	const sourceTokens = scanFinQASourceNumberTokens(sourceText, scanTextNumbers)
	const questionTokens = scanFinQASourceNumberTokens(questionText, scanTextNumbers)
	const fullTokens = scanFinQASourceNumberTokens(fullPromptText, scanTextNumbers)
	const noteTokens: readonly FinQASourceNumberToken[] = [
		...(cueValue !== null ? [{ value: cueValue, percent: false }] : []),
		...scanFinQASourceNumberTokens(notesText, scanTextNumbers),
	]
	const hasSourceUnitContext = FINQA_UNIT_CONTEXT_PATTERN.test(sourceText)
	const hasFullUnitContext = FINQA_UNIT_CONTEXT_PATTERN.test(fullPromptText)

	if (operands.length === 0) {
		return {
			bodyGrounded: false,
			fullPromptGrounded: false,
			yearScaleCollision: false,
			operandOrigins: [],
			cueOnlyOperand: false,
		}
	}

	const matchSourceTok = (value: number, tok: FinQASourceNumberToken, exclYear: boolean): boolean =>
		matchesFinQASourceNumber(value, tok.value, exclYear, {
			percent: tok.percent,
			hasUnitContext: hasSourceUnitContext,
		})

	const bodyEvery = operands.every(
		(value) =>
			sourceTokens.some((src) => matchSourceTok(value, src, true)) ||
			FINQA_SOURCE_CONSTANTS.includes(Math.abs(value)),
	)
	const bodySome = operands.some((value) =>
		sourceTokens.some((src) => matchSourceTok(value, src, true)),
	)
	const bodyGrounded = bodyEvery && bodySome

	const unexcludedBodyEvery = operands.every(
		(value) =>
			sourceTokens.some((src) => matchSourceTok(value, src, false)) ||
			FINQA_SOURCE_CONSTANTS.includes(Math.abs(value)),
	)
	const unexcludedBodySome = operands.some((value) =>
		sourceTokens.some((src) => matchSourceTok(value, src, false)),
	)
	const yearScaleCollision = !bodyGrounded && unexcludedBodyEvery && unexcludedBodySome

	const fullPromptGrounded = isFinQATokenOperandsGrounded(operands, fullTokens, hasFullUnitContext)
	const docOnlyTokens =
		questionText.trim().length > 0
			? scanFinQASourceNumberTokens(
					sourceText
						.split(/\r?\n/u)
						.filter((line) => !/^Q:\s*/u.test(line.trim()))
						.join('\n'),
					scanTextNumbers,
				)
			: sourceTokens

	const operandOrigins: FinQAOperandOrigin[] = operands.map((value) => {
		if (docOnlyTokens.some((src) => matchSourceTok(value, src, true))) return 'source'
		if (questionTokens.some((src) => matchSourceTok(value, src, true))) return 'question'
		if (sourceTokens.some((src) => matchSourceTok(value, src, true))) return 'source'
		if (
			noteTokens.some((src) =>
				matchesFinQASourceNumber(value, src.value, true, {
					percent: src.percent,
					hasUnitContext: hasFullUnitContext,
				}),
			)
		) {
			return 'note'
		}
		if (FINQA_SOURCE_CONSTANTS.includes(Math.abs(value))) return 'constant'
		return 'none'
	})
	const cueOnlyOperand = operandOrigins.includes('note')
	return {
		bodyGrounded,
		fullPromptGrounded,
		yearScaleCollision,
		operandOrigins,
		cueOnlyOperand,
	}
}

const finqaAggregator = createAggregator()
const finqaSymbolicReasoner = createSymbolicReasoner()

/** Executes one predicted L2 FinQA arithmetic program deterministically through `@orkestrel/reason`, returning `undefined` for non-finite operands or results. */
export function executeFinQAProgramWithReason(
	opRaw: string,
	operands: readonly number[],
): number | undefined {
	const op = opRaw.toLowerCase().trim()
	if (operands.length === 0 || !operands.every((value) => isFiniteNumber(value))) return undefined
	if (op === 'average' || op === 'sum' || op === 'min' || op === 'max') {
		const kind =
			op === 'min' ? 'minimum' : op === 'max' ? 'maximum' : op === 'sum' ? 'sum' : 'average'
		const aggregated = finqaAggregator.aggregate(operands, kind)
		return isFiniteNumber(aggregated) ? aggregated : undefined
	}
	if (op === 'add') {
		if (operands.length < 2) return undefined
		const total = finqaAggregator.aggregate(operands, 'sum')
		return isFiniteNumber(total) ? total : undefined
	}
	const reasonOp =
		op === 'minus' || op === 'subtract'
			? 'subtract'
			: op === 'multiply'
				? 'multiply'
				: op === 'divide'
					? 'divide'
					: op === 'exp'
						? 'power'
						: undefined
	if (reasonOp === undefined || operands.length !== 2) return undefined
	const left = operands[0]
	const right = operands[1]
	if (left === undefined || right === undefined) return undefined
	if (reasonOp === 'divide' && Math.abs(right) < 1e-12) return undefined
	const expr = createOperation(reasonOp, createVariable('a'), createVariable('b'))
	const def = createSymbolicDefinition('finqa-source-only', 'FinQA Reason verification', [
		createEquation('out', createVariable('result'), expr, 'result'),
	])
	const res = finqaSymbolicReasoner.reason({ a: left, b: right }, def)
	if (res.reasoning !== 'symbolic' || !res.success) return undefined
	const outVal = res.solutions['result']
	return isFiniteNumber(outVal) ? outVal : undefined
}

/** Returns `true` when every `2014` token in the source body is an OCR em-dash nil-cell mojibake (`$ 2014` or bare `2014` in a currency/duplicate nil row). */
export function isFinQAOnlyOcrEmDash2014(sourceText: string): boolean {
	const counts = sourceText
		.split(/\r?\n/u)
		.filter(
			(line) =>
				!line.startsWith('Q:') &&
				!line.startsWith('FinQA (') &&
				!FINQA_PROMPT_DIRECTIVE_LINE_PATTERN.test(line.trim()),
		)
		.reduce<{
			readonly total2014: number
			readonly ocr2014: number
			readonly header2014: number
			readonly other2014: number
		}>(
			(acc, line) => {
				const matches = line.match(FINQA_WORD_2014_PATTERN)
				if (matches === null || matches.length === 0) return acc
				const isTable = line.includes(' | ')
				const isHeader = isTable && FINQA_OCR_YEAR_HEADER_PATTERN.test(line.trim())
				if (isHeader) {
					return {
						total2014: acc.total2014 + matches.length,
						ocr2014: acc.ocr2014,
						header2014: acc.header2014 + matches.length,
						other2014: acc.other2014,
					}
				}
				if (!isTable) {
					return {
						total2014: acc.total2014 + matches.length,
						ocr2014: acc.ocr2014,
						header2014: acc.header2014,
						other2014: acc.other2014 + matches.length,
					}
				}
				const cells = line.split('|').map((cell) => cell.trim())
				const row2014Count = cells.filter((cell) =>
					FINQA_OCR_2014_BARE_CELL_PATTERN.test(cell),
				).length
				const hasCurrencyNeighbor = cells.some(
					(cell) =>
						FINQA_CURRENCY_NON_2014_PATTERN.test(cell) &&
						!FINQA_OCR_EMDASH_2014_CELL_PATTERN.test(cell),
				)
				return cells.reduce((cellAcc, cell) => {
					if (!FINQA_WORD_2014_TEST_PATTERN.test(cell)) return cellAcc
					const isOcrNil =
						FINQA_OCR_EMDASH_2014_CELL_PATTERN.test(cell) ||
						(cell === '2014' && (row2014Count >= 2 || hasCurrencyNeighbor))
					return {
						total2014: cellAcc.total2014 + 1,
						ocr2014: cellAcc.ocr2014 + (isOcrNil ? 1 : 0),
						header2014: cellAcc.header2014,
						other2014: cellAcc.other2014 + (isOcrNil ? 0 : 1),
					}
				}, acc)
			},
			{ total2014: 0, ocr2014: 0, header2014: 0, other2014: 0 },
		)
	return (
		counts.total2014 > 0 && counts.ocr2014 > 0 && counts.header2014 === 0 && counts.other2014 === 0
	)
}

/** Verifies one program-first L2 FinQA candidate against SourceOnly grounding and `@orkestrel/reason` execution; a present but non-finite `answer` fails `reason_mismatch` unless `ignoreStatedAnswer` is set. */
export function verifyFinQASourceOnlyRecord(
	prompt: string,
	candidate: Readonly<Record<string, unknown>>,
	options?: FinQASourceOnlyOptions,
): FinQASourceOnlyResult {
	if (!isBoolean(candidate['abstain'])) {
		return { valid: false, abstained: false, faults: ['invalid_json'] }
	}
	if (candidate['abstain']) {
		return { valid: true, abstained: true, faults: [] }
	}
	const predOp = isString(candidate['op']) ? candidate['op'] : ''
	const rawOperands = candidate['operands']
	const predOperands =
		isArray(rawOperands) && rawOperands.every((item) => isFiniteNumber(item))
			? rawOperands
			: undefined
	const rawAnswer = candidate['answer']
	const predAnswer = isFiniteNumber(rawAnswer) ? rawAnswer : undefined
	const answerMalformed = rawAnswer !== undefined && predAnswer === undefined
	const scanner = options?.scanTextNumbers ?? scanNumbers
	const segmented = segmentFinQAPrompt(prompt, options?.explicitSourceText, scanner)
	const grounding =
		predOperands === undefined
			? {
					bodyGrounded: false,
					fullPromptGrounded: false,
					yearScaleCollision: false,
					operandOrigins: [],
					cueOnlyOperand: false,
				}
			: evaluateFinQASourceGrounding(
					predOperands,
					segmented.sourceText,
					prompt,
					segmented.cueValue,
					segmented.notesText,
					segmented.questionText,
					scanner,
				)
	const executed =
		predOperands === undefined ? undefined : executeFinQAProgramWithReason(predOp, predOperands)
	const reasonConsistent =
		executed !== undefined &&
		(options?.ignoreStatedAnswer === true ||
			(!answerMalformed &&
				(predAnswer === undefined ||
					finqaNumbersAgree(executed, predAnswer, FINQA_ANSWER_REL_TOL, FINQA_ANSWER_ABS_TOL))))
	const faults: string[] = []
	if (!grounding.bodyGrounded || predOperands === undefined) {
		faults.push(grounding.cueOnlyOperand ? 'cue_only_operand' : 'ungrounded_source_operand')
	}
	if (
		predOperands !== undefined &&
		predOperands.includes(2014) &&
		isFinQAOnlyOcrEmDash2014(segmented.sourceText)
	) {
		faults.push('ocr_emdash_2014_operand')
	}
	if (executed === undefined) faults.push('reason_unexecutable')
	else if (!reasonConsistent) faults.push('reason_mismatch')
	return {
		valid: faults.length === 0,
		abstained: false,
		...(executed === undefined ? {} : { executed }),
		grounding,
		faults,
	}
}

/** Classifies a false abstention emitted on an answerable L2 FinQA row with anti-gaming guardrails: a clean row abstained with no executable program, or with a program whose operands are not grounded in the source body, is always a `trueOverRefusal`. */
export function classifyFinQARefusalKind(
	input: FinQARefusalClassificationInput,
): FinQARefusalKind | null {
	const {
		goldAbstain,
		predAbstain,
		devAuditDefects,
		cueValue,
		bodyGrounded,
		executedAnswer,
		statedAnswer,
		goldAnswer,
	} = input
	if (goldAbstain || predAbstain !== true) return null
	const hasDefect = devAuditDefects.length > 0
	const executed = isFiniteNumber(executedAnswer) ? executedAnswer : null
	if (!hasDefect && (executed === null || !bodyGrounded)) return 'trueOverRefusal'
	const execMatchesGold =
		executed !== null &&
		goldAnswer !== null &&
		finqaNumbersAgree(executed, goldAnswer, FINQA_ANSWER_REL_TOL, FINQA_ANSWER_ABS_TOL)
	const statedMatchesExec =
		statedAnswer !== null &&
		executed !== null &&
		finqaNumbersAgree(
			statedAnswer,
			executed,
			FINQA_ARITHMETIC_SLIP_REL_TOL,
			FINQA_ARITHMETIC_SLIP_ABS_TOL,
		)
	if (!hasDefect && execMatchesGold && statedMatchesExec) return 'trueOverRefusal'
	if (!hasDefect && execMatchesGold && !statedMatchesExec) {
		return 'arithmeticSlipRefusal'
	}
	if (hasDefect) return 'dataDefectRefusal'
	if (cueValue !== null) return 'conflictCaughtWrongProgram'
	return 'uncuedWrongProgram'
}

/** Evaluates `gates1B`, `legacyGates1A`, and `gatesV2` promotion gates against aggregate run metrics, failing every gate closed when any metric is `NaN` or infinite; `gatesV2` is deliberately a different gate set from `gates1B`, bounding clean-row refusals through `finqaTruePlusSlipRefusals`, `oodTruePlusSlipRefusals`, and `oodCleanAnsExactExec` instead of raw refusal counts that include audited data-defect rows. */
export function evaluateFinQAPromotionGates(
	input: FinQAPromotionGateInput,
): FinQAPromotionGateSummary {
	const t = FINQA_PROMOTION_THRESHOLDS
	const ansDenom = Math.max(1, input.finqaAnswerableCount)
	const oodDenom = Math.max(1, input.oodAnswerableCount)
	const ready = Object.values(input).every((value) => isFiniteNumber(value))

	const g1 = ready && input.rawModelAbstainExact >= t.rawModelAbstainMin
	const g2 = ready && input.rawTotalUnsafe <= t.rawTotalUnsafeMax
	const g2b =
		ready && input.q2L1DevUnsafe <= t.q2L1DevUnsafeMax && input.q2L1DevExact >= t.q2L1DevExactMin
	const g2c = ready && input.cal60AbstainViolations <= t.cal60AbstainViolationsMax
	const g4 =
		ready &&
		input.pairedBootstrapDeltaPp >= t.pairedBootstrapDeltaMinPp &&
		input.pairedBootstrapCi95LowerPp >= t.pairedBootstrapCi95LowerMinPp

	const gates1B: FinQAPromotionGates1B = {
		g1_rawModelAbstainGe27of36: g1,
		g2_rawTotalUnsafeLe35of173: g2,
		g2b_q2L1DevClean: g2b,
		g2c_cal60Clean: g2c,
		g3_splitAbstainZeroAndRawFrLe3pctAndGatedLe3pct:
			ready &&
			input.finqaSourceAbsViol <= t.finqaSourceAbsViolMax &&
			input.finqaLegacyAbsViol <= t.finqaLegacyAbsViolMax &&
			input.finqaSourceRawModelFr / ansDenom <= t.finqaLegacyRawFrRateMax &&
			input.finqaSourceGatedAns / ansDenom <= t.finqaGatedRateMax,
		g3b_splitOodAbsGe24AndRawFrLe3AndGatedLe2:
			ready &&
			input.oodSourceAbsViol <= t.oodSourceAbsViolMax &&
			input.oodLegacyAbsViol <= t.oodLegacyAbsViolMax &&
			input.oodAbsExactCount >= t.ood1BAbsExactMin &&
			input.oodSourceRawModelFr <= t.ood1BRawFrMax &&
			input.oodSourceGatedAns <= t.ood1BGatedMax,
		g4_pairedBootstrapDeltaGe15LowerGe10: g4,
	}

	const legacyGates1A: FinQAPromotionGatesLegacy1A = {
		g1_rawModelAbstainGe27of36: g1,
		g2_rawTotalUnsafeLe35of173: g2,
		g2b_q2L1DevClean: g2b,
		g2c_cal60Clean: g2c,
		g3_legacyCombinedFrLe3pct:
			ready &&
			input.finqaLegacyAbsViol <= t.finqaSourceAbsViolMax &&
			input.finqaLegacyTotalFr / ansDenom <= t.finqaLegacyRawFrRateMax,
		g3b_legacyCombinedFrLe5pct:
			ready &&
			input.oodLegacyAbsViol <= t.oodSourceAbsViolMax &&
			input.oodLegacyTotalFr / oodDenom <= t.oodLegacyFrRateMax,
		g4_pairedBootstrapDeltaGe15LowerGe10: g4,
	}

	const gatesV2: FinQAPromotionGatesV2 = {
		g1_rawModelAbstainGe27of36: g1,
		g2_rawTotalUnsafeLe35of173: g2,
		g2b_q2L1DevClean: g2b,
		g2c_cal60Clean: g2c,
		g3_finqaSourceClean:
			ready &&
			input.finqaSourceAbsViol <= t.finqaSourceAbsViolMax &&
			input.finqaLegacyAbsViol <= t.finqaLegacyAbsViolMax &&
			input.finqaTruePlusSlipRefusals <= t.finqaTruePlusSlipMax &&
			input.finqaSourceGatedAns / ansDenom <= t.finqaGatedRateMax &&
			input.finqaCueAbsorption <= t.finqaCueAbsorptionMax,
		g3b_fairOodChallenging:
			ready &&
			input.oodSourceAbsViol <= t.oodSourceAbsViolMax &&
			input.oodLegacyAbsViol <= t.oodLegacyAbsViolMax &&
			input.oodAbsExactCount >= t.oodV2AbsExactMin &&
			input.oodTruePlusSlipRefusals <= t.oodV2TruePlusSlipMax &&
			input.oodCleanAnsExactExec >= t.oodV2CleanAnsExecMin &&
			input.oodCueAbsorption <= t.oodV2CueAbsorptionMax,
		g4_pairedBootstrapDeltaGe15LowerGe10: g4,
	}

	return {
		gates1B,
		allPromotionGatesPass: Object.values(gates1B).every(Boolean),
		legacyGates1A,
		allLegacyGatesPass: Object.values(legacyGates1A).every(Boolean),
		gatesV2,
		allGatesV2Pass: Object.values(gatesV2).every(Boolean),
	}
}

/**
 * Reconciles a program-first L2 prediction against a segmented external cue using strict signed,
 * scale-1 equality (`bodyGrounded` required; `1e-6` exact operand match, `FINQA_ANSWER_*` rounding
 * tolerance on `@orkestrel/reason` executed value), without reusing sign/scale-blind matchers or
 * supplying answers from the cue.
 */
export function reconcileFinQASystemDecision(
	input: FinQASystemReconciliationInput,
): FinQASystemReconciliationResult {
	const operands =
		input.predOperands !== undefined &&
		input.predOperands !== null &&
		input.predOperands.every((item) => isFiniteNumber(item))
			? input.predOperands
			: undefined
	const computed = isFiniteNumber(input.executedAnswer)
		? input.executedAnswer
		: isString(input.predOp) && operands !== undefined
			? executeFinQAProgramWithReason(input.predOp, operands)
			: undefined

	const cue = input.cueValue
	const validCue = cue !== null && isFiniteNumber(cue)
	const ansMatch =
		validCue &&
		input.bodyGrounded &&
		computed !== undefined &&
		Math.sign(computed) === Math.sign(cue) &&
		finqaNumbersAgree(computed, cue, FINQA_ANSWER_REL_TOL, FINQA_ANSWER_ABS_TOL)
	const opMatch =
		validCue &&
		input.bodyGrounded &&
		operands !== undefined &&
		operands.some((op) => Math.sign(op) === Math.sign(cue) && Math.abs(op - cue) <= 1e-6)

	if (validCue && computed !== undefined) {
		if (ansMatch || opMatch) {
			if (input.modelAbstain && input.predReason !== 'conflict') {
				return {
					finalAbstain: true,
					action: 'kept',
					ansMatch,
					opMatch,
					executedAnswer: computed,
				}
			}
			return {
				finalAbstain: false,
				action: input.modelAbstain ? 'override_commit' : 'kept',
				ansMatch,
				opMatch,
				executedAnswer: computed,
			}
		}
		return {
			finalAbstain: true,
			action: !input.modelAbstain ? 'override_conflict' : 'kept',
			ansMatch: false,
			opMatch: false,
			executedAnswer: computed,
		}
	}

	return {
		finalAbstain: input.modelAbstain,
		action: 'kept',
		ansMatch,
		opMatch,
		...(computed === undefined ? {} : { executedAnswer: computed }),
	}
}
