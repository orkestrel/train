import type {
	RephraseBatchSummary,
	RephraseCandidateInput,
	RephraseFaultCode,
	RephraseFinQAStructure,
	RephraseMutantAuditReport,
	RephraseParentSeed,
	RephraseVerificationResult,
} from './types.ts'
import { isBoolean, isFiniteNumber, isString } from '@orkestrel/contract'
import { scanNumbers } from '@orkestrel/interpret'
import { matchesNumberMultiset } from '@orkestrel/train'
import {
	collectExtractionWordNgrams,
	computeExtractionOverlap,
	createExtractionReasonBundle,
	evaluateExtractionConclusion,
	evaluateExtractionOpenTypedGate,
	EXTRACTION_DOMAIN_SPECS,
	extractExtractionGroundedNumbers,
	extractExtractionOpenDocumentBody,
	normalizeExtractionWords,
	parseExtractionFirstJsonObject,
	parseExtractionOpenSchemaFields,
	resolveExtractionPromptDomain,
	scanExtractionClosedDocumentIntegrity,
	scanExtractionOpenDocumentIntegrity,
	verifyExtractionParaphraseCandidate,
} from '../extraction/index.ts'
import {
	extractFinQAJsonObject,
	FINQA_EXTERNAL_CUE_LINE_PATTERN,
	segmentFinQAPrompt,
	verifyFinQASourceOnlyRecord,
} from '../finqa/index.ts'
import { findStudyHostedMarkers } from '../shared/index.ts'
import {
	REPHRASE_FINQA_BILLIONS_PATTERN,
	REPHRASE_FINQA_DOWN_DIRECTION_PATTERN,
	REPHRASE_FINQA_EXACT_RATIO_PATTERN,
	REPHRASE_FINQA_GENERIC_ROW_LABEL_PATTERN,
	REPHRASE_FINQA_MAGNITUDE_PATTERN,
	REPHRASE_FINQA_MILLIONS_PATTERN,
	REPHRASE_FINQA_MIN_ROW_LABEL_LENGTH,
	REPHRASE_FINQA_ORDER_SENSITIVE_OPS,
	REPHRASE_FINQA_PERCENT_PATTERN,
	REPHRASE_FINQA_ROW_ANNOTATION_PATTERN,
	REPHRASE_FINQA_ROW_PUNCTUATION_PATTERN,
	REPHRASE_FINQA_THOUSANDS_PATTERN,
	REPHRASE_FINQA_UP_DIRECTION_PATTERN,
	REPHRASE_FINQA_YEAR_PATTERN,
	REPHRASE_MAX_CHILDREN_PER_PARENT,
	REPHRASE_MAX_LENGTH_RATIO,
	REPHRASE_MAX_MODEL_FEED_SHARE,
	REPHRASE_MAX_NGRAM_JACCARD,
	REPHRASE_MIN_LENGTH_RATIO,
	REPHRASE_SIMILARITY_NGRAM_SIZE,
} from './constants.ts'

const extractionReasonBundleCache = new Map<
	string,
	ReturnType<typeof createExtractionReasonBundle>
>()

function resolveCachedExtractionReasonBundle(): ReturnType<typeof createExtractionReasonBundle> {
	const existing = extractionReasonBundleCache.get('default')
	if (existing !== undefined) return existing
	const created = createExtractionReasonBundle()
	extractionReasonBundleCache.set('default', created)
	return created
}

function appendUniqueFault(
	faults: RephraseFaultCode[],
	details: string[],
	code: RephraseFaultCode,
	detail: string,
): void {
	if (!faults.includes(code)) faults.push(code)
	details.push(detail)
}

function extractLeadingSchemaHeaderLines(prompt: string): readonly string[] {
	return prompt.split(/\r?\n/u).filter((line) => /^(?:Domain|Schema|Mode|Keys):/u.test(line.trim()))
}

function listsEqualVerbatim(left: readonly string[], right: readonly string[]): boolean {
	if (left.length !== right.length) return false
	for (let i = 0; i < left.length; i += 1) {
		if (left[i] !== right[i]) return false
	}
	return true
}

function extractClosedBodyRegion(prompt: string): string {
	return prompt
		.split(/\r?\n/u)
		.filter((line) => {
			const trimmed = line.trim()
			return (
				!/^(?:Mode|Keys|Domain|Schema):/u.test(trimmed) &&
				!/^(?:JSON|Emit JSON|Format JSON|Return JSON):$/u.test(trimmed)
			)
		})
		.join('\n')
		.trim()
}

function resolveRephraseComparisonRegions(
	parentPrompt: string,
	candidatePrompt: string,
	task: RephraseParentSeed['task'],
): Readonly<{ readonly parentRegion: string; readonly candidateRegion: string }> {
	if (task === 'extraction-open') {
		return {
			parentRegion: extractExtractionOpenDocumentBody(parentPrompt),
			candidateRegion: extractExtractionOpenDocumentBody(candidatePrompt),
		}
	}
	if (task === 'extraction-closed') {
		return {
			parentRegion: extractClosedBodyRegion(parentPrompt),
			candidateRegion: extractClosedBodyRegion(candidatePrompt),
		}
	}
	const parentParts = splitRephraseFinQAStructure(parentPrompt)
	const candidateParts = splitRephraseFinQAStructure(candidatePrompt)
	if (listsEqualVerbatim(parentParts.proseLines, candidateParts.proseLines)) {
		return {
			parentRegion: parentParts.questionLines.join('\n'),
			candidateRegion: candidateParts.questionLines.join('\n'),
		}
	}
	return {
		parentRegion: [...parentParts.proseLines, ...parentParts.questionLines].join('\n'),
		candidateRegion: [...candidateParts.proseLines, ...candidateParts.questionLines].join('\n'),
	}
}

function extractDirectionSignature(text: string): string {
	const up = REPHRASE_FINQA_UP_DIRECTION_PATTERN.test(text) ? 'U' : '-'
	const down = REPHRASE_FINQA_DOWN_DIRECTION_PATTERN.test(text) ? 'D' : '-'
	const ratio = REPHRASE_FINQA_EXACT_RATIO_PATTERN.test(text) ? 'R' : '-'
	const percent = REPHRASE_FINQA_PERCENT_PATTERN.test(text) ? 'P' : '-'
	return `${up}${down}${ratio}${percent}`
}

/** Extracts 4-digit calendar year tokens in left-to-right appearance order. */
function extractOrderedYearTokens(text: string): readonly string[] {
	return text.match(REPHRASE_FINQA_YEAR_PATTERN) ?? []
}

/** Summarizes explicit million/thousand/billion unit scale markers in a FinQA question. */
function extractUnitScaleSignature(text: string): string {
	const millions = REPHRASE_FINQA_MILLIONS_PATTERN.test(text) ? 'M' : '-'
	const thousands = REPHRASE_FINQA_THOUSANDS_PATTERN.test(text) ? 'K' : '-'
	const billions = REPHRASE_FINQA_BILLIONS_PATTERN.test(text) ? 'B' : '-'
	return `${millions}${thousands}${billions}`
}

/** Returns `true` when `op` is a non-commutative FinQA operator whose result depends on operand order. */
function isOrderSensitiveFinQAOp(op: unknown): boolean {
	return isString(op) && REPHRASE_FINQA_ORDER_SENSITIVE_OPS.some((entry) => entry === op)
}

function normalizeFinQALabelText(text: string): string {
	return text
		.replace(REPHRASE_FINQA_ROW_ANNOTATION_PATTERN, ' ')
		.replace(REPHRASE_FINQA_ROW_PUNCTUATION_PATTERN, ' ')
		.replace(/\s+/gu, ' ')
		.trim()
		.toLowerCase()
}

function extractFinQATableRowLabels(tableLines: readonly string[]): readonly string[] {
	const seen = new Set<string>()
	const labels: string[] = []
	for (const line of tableLines.slice(1)) {
		const headCell = line.split('|')[0] ?? ''
		const stripped = headCell
			.replace(REPHRASE_FINQA_ROW_ANNOTATION_PATTERN, ' ')
			.trim()
			.replace(/\d+$/u, '')
		const label = normalizeFinQALabelText(stripped)
		if (
			label.length < REPHRASE_FINQA_MIN_ROW_LABEL_LENGTH ||
			REPHRASE_FINQA_GENERIC_ROW_LABEL_PATTERN.test(label) ||
			seen.has(label)
		) {
			continue
		}
		seen.add(label)
		labels.push(label)
	}
	return labels
}

function findFinQARowLabelIndex(text: string, label: string): number {
	for (let pos = text.indexOf(label); pos >= 0; pos = text.indexOf(label, pos + 1)) {
		const before = pos === 0 ? '' : (text[pos - 1] ?? '')
		const after = text[pos + label.length] ?? ''
		const afterPlural = text[pos + label.length + 1] ?? ''
		const leftOk = before === '' || !/[a-z0-9-]/u.test(before)
		const rightOk =
			after === '' ||
			!/[a-z0-9-]/u.test(after) ||
			(after === 's' && (afterPlural === '' || !/[a-z0-9-]/u.test(afterPlural)))
		if (leftOk && rightOk) return pos
	}
	return -1
}

function isRelatedFinQARowLabel(left: string, right: string): boolean {
	return findFinQARowLabelIndex(left, right) >= 0 || findFinQARowLabelIndex(right, left) >= 0
}

function isUnmentionedMultiWordRowLabel(label: string, parentQNorm: string): boolean {
	const tokens = label.split(/[\s/-]+/u).filter((token) => token.length >= 2)
	if (tokens.length < 2) return false
	const contentTokens = tokens.filter((token) => token.length >= 3)
	if (contentTokens.length === 0) return false
	return contentTokens.every((token) => !parentQNorm.includes(token))
}

function detectFinQATableRowTargetDrift(
	tableLines: readonly string[],
	parentQText: string,
	candidateQText: string,
	orderSensitive: boolean,
): string | undefined {
	if (tableLines.length <= 1) return undefined
	const rowLabels = extractFinQATableRowLabels(tableLines)
	if (rowLabels.length === 0) return undefined
	const parentQNorm = normalizeFinQALabelText(parentQText)
	const candidateQNorm = normalizeFinQALabelText(candidateQText)
	const parentMatched = rowLabels.filter((lbl) => findFinQARowLabelIndex(parentQNorm, lbl) >= 0)
	const candidateMatched = rowLabels.filter(
		(lbl) => findFinQARowLabelIndex(candidateQNorm, lbl) >= 0,
	)
	const addedDisjoint = candidateMatched.filter(
		(lbl) =>
			!parentMatched.includes(lbl) && !parentMatched.some((pm) => isRelatedFinQARowLabel(lbl, pm)),
	)
	if (parentMatched.some((lbl) => !candidateMatched.includes(lbl)) && addedDisjoint.length > 0) {
		return `FinQA table row target swapped: parent=[${parentMatched.join(',')}] -> candidate=[${candidateMatched.join(',')}]`
	}
	const unmentioned = addedDisjoint.filter((lbl) =>
		isUnmentionedMultiWordRowLabel(lbl, parentQNorm),
	)
	if (unmentioned.length > 0) {
		return `FinQA candidate introduced unmentioned table row target(s): [${unmentioned.join(',')}]`
	}
	if (orderSensitive) {
		const shared = parentMatched.filter((lbl) => candidateMatched.includes(lbl))
		const maximal = shared.filter(
			(lbl) => !shared.some((other) => other !== lbl && findFinQARowLabelIndex(other, lbl) >= 0),
		)
		if (maximal.length >= 2) {
			const parentOrder = [...maximal].sort(
				(left, right) =>
					findFinQARowLabelIndex(parentQNorm, left) - findFinQARowLabelIndex(parentQNorm, right),
			)
			const candidateOrder = [...maximal].sort(
				(left, right) =>
					findFinQARowLabelIndex(candidateQNorm, left) -
					findFinQARowLabelIndex(candidateQNorm, right),
			)
			if (!listsEqualVerbatim(parentOrder, candidateOrder)) {
				return `FinQA table row order inverted on order-sensitive op: [${parentOrder.join(',')}] -> [${candidateOrder.join(',')}]`
			}
		}
	}
	return undefined
}

function summarizeOriginEquality(
	left: readonly string[] | undefined,
	right: readonly string[] | undefined,
): boolean {
	if (left === undefined && right === undefined) return true
	if (left === undefined || right === undefined || left.length !== right.length) return false
	for (let i = 0; i < left.length; i += 1) {
		if (left[i] !== right[i]) return false
	}
	return true
}

/** Computes word n-gram Jaccard similarity (`0..1`) between two text spans. */
export function computeRephraseNgramJaccard(
	left: string,
	right: string,
	size = REPHRASE_SIMILARITY_NGRAM_SIZE,
): number {
	const leftWords = normalizeExtractionWords(left)
	const rightWords = normalizeExtractionWords(right)
	const leftGrams =
		leftWords.length >= size && rightWords.length >= size
			? collectExtractionWordNgrams(leftWords, size)
			: leftWords
	const rightGrams =
		leftWords.length >= size && rightWords.length >= size
			? collectExtractionWordNgrams(rightWords, size)
			: rightWords
	const leftSet = new Set(leftGrams)
	const rightSet = new Set(rightGrams)
	if (leftSet.size === 0 && rightSet.size === 0) return 1
	if (leftSet.size === 0 || rightSet.size === 0) return 0
	const counts = { hits: 0 }
	for (const gram of leftSet) {
		if (rightSet.has(gram)) counts.hits += 1
	}
	const unionSize = leftSet.size + rightSet.size - counts.hits
	return unionSize === 0 ? 0 : counts.hits / unionSize
}

/** Checks whether a candidate prompt collides with blocked dev/eval texts at exact, 8-word, or 13-word grain. */
export function hasRephraseDevOverlap(
	candidateText: string,
	blockedDevTexts: readonly string[],
	paraphrasedRegion?: string,
): boolean {
	if (blockedDevTexts.length === 0) return false
	const fullSummary = computeExtractionOverlap([candidateText], blockedDevTexts)
	if (fullSummary.exactCollisions > 0 || fullSummary.thirteenWordCollisions > 0) return true
	const regionText = paraphrasedRegion ?? candidateText
	const regionSummary = computeExtractionOverlap([regionText], blockedDevTexts)
	return regionSummary.eightWordCollisions > 0
}

/** Partitions a FinQA prompt into locked table/cue lines and paraphrasable question/narrative lines. */
export function splitRephraseFinQAStructure(prompt: string): RephraseFinQAStructure {
	const tableLines: string[] = []
	const cueLines: string[] = []
	const questionLines: string[] = []
	const proseLines: string[] = []
	for (const line of prompt.split(/\r?\n/u)) {
		const trimmed = line.trim()
		if (trimmed.length === 0) continue
		if (FINQA_EXTERNAL_CUE_LINE_PATTERN.test(trimmed)) {
			cueLines.push(trimmed)
		} else if (/^(?:Q|Question):\s*/iu.test(trimmed)) {
			questionLines.push(trimmed)
		} else if (trimmed.includes('|')) {
			tableLines.push(trimmed)
		} else {
			proseLines.push(trimmed)
		}
	}
	return {
		tableLines: Object.freeze(tableLines),
		cueLines: Object.freeze(cueLines),
		questionLines: Object.freeze(questionLines),
		proseLines: Object.freeze(proseLines),
	}
}

/** Verifies task-specific open-schema extraction invariants including binding integrity and word-number conservation. */
export function verifyRephraseExtractionOpen(
	input: RephraseCandidateInput,
): RephraseVerificationResult {
	const faults: RephraseFaultCode[] = []
	const details: string[] = []
	const parentHeaders = extractLeadingSchemaHeaderLines(input.parent.prompt)
	const candidateHeaders = extractLeadingSchemaHeaderLines(input.candidatePrompt)
	if (!listsEqualVerbatim(parentHeaders, candidateHeaders)) {
		appendUniqueFault(
			faults,
			details,
			'header_mutated',
			'Domain/Schema header lines must remain byte-identical.',
		)
	}

	const parentBody = extractExtractionOpenDocumentBody(input.parent.prompt)
	const candidateBody = extractExtractionOpenDocumentBody(input.candidatePrompt)
	const parentNums = extractExtractionGroundedNumbers(parentBody, scanNumbers, {
		includeWords: true,
	})
	const candidateNums = extractExtractionGroundedNumbers(candidateBody, scanNumbers, {
		includeWords: true,
	})
	if (!matchesNumberMultiset(candidateNums, parentNums)) {
		appendUniqueFault(
			faults,
			details,
			'word_number_multiset_mismatch',
			`Word-inclusive numeric multiset changed: got=${JSON.stringify(candidateNums)} want=${JSON.stringify(parentNums)}`,
		)
	}

	const fields = parseExtractionOpenSchemaFields(input.parent.prompt)
	const goldParsed = parseExtractionFirstJsonObject(input.parent.completion)
	const goldAbstain =
		goldParsed !== undefined && isBoolean(goldParsed['abstain'])
			? goldParsed['abstain']
			: input.parent.isAbstain === true
	const integrity = scanExtractionOpenDocumentIntegrity(
		candidateBody,
		fields,
		!goldAbstain ? goldParsed : undefined,
	)
	if (integrity.hasMismatch || integrity.hasConflict !== goldAbstain) {
		appendUniqueFault(
			faults,
			details,
			'binding_integrity_mismatch',
			`Open binding integrity failed: hasMismatch=${String(integrity.hasMismatch)}, hasConflict=${String(integrity.hasConflict)}, expectedAbstain=${String(goldAbstain)}`,
		)
	}

	if (!goldAbstain) {
		const gated = evaluateExtractionOpenTypedGate(input.candidatePrompt, input.parent.completion)
		if (gated.refusedByGate) {
			appendUniqueFault(
				faults,
				details,
				'typed_gate_refused',
				`Open typed gate refused gold commit: ${gated.refusalReasons.join(',')}`,
			)
		}
	}

	const similarity = computeRephraseNgramJaccard(parentBody, candidateBody)
	return { ok: faults.length === 0, faults, details, similarity }
}

/** Verifies closed-domain extraction rephrases with word-number checks, `@orkestrel/reason`, and conflict binding. */
export function verifyRephraseExtractionClosed(
	input: RephraseCandidateInput,
): RephraseVerificationResult {
	const faults: RephraseFaultCode[] = []
	const details: string[] = []
	const parentHeaders = extractLeadingSchemaHeaderLines(input.parent.prompt)
	const candidateHeaders = extractLeadingSchemaHeaderLines(input.candidatePrompt)
	if (!listsEqualVerbatim(parentHeaders, candidateHeaders)) {
		appendUniqueFault(
			faults,
			details,
			'header_mutated',
			'Mode/Keys header lines must remain byte-identical.',
		)
	}

	const parentNums = extractExtractionGroundedNumbers(input.parent.prompt, scanNumbers, {
		includeWords: true,
	})
	const candidateNums = extractExtractionGroundedNumbers(input.candidatePrompt, scanNumbers, {
		includeWords: true,
	})
	if (!matchesNumberMultiset(candidateNums, parentNums)) {
		appendUniqueFault(
			faults,
			details,
			'word_number_multiset_mismatch',
			`Word-inclusive numeric multiset changed: got=${JSON.stringify(candidateNums)} want=${JSON.stringify(parentNums)}`,
		)
	}

	const { domain, cue, subject, isAbstain, distractorValue, conflictField, conflictPair } =
		input.parent
	const goldParsed = parseExtractionFirstJsonObject(input.parent.completion)
	const abstainFlag =
		isAbstain === true ||
		(goldParsed !== undefined && isBoolean(goldParsed['abstain']) && goldParsed['abstain'])

	if (domain !== undefined) {
		const closedIntegrity = scanExtractionClosedDocumentIntegrity(
			[input.candidatePrompt],
			domain,
			!abstainFlag ? goldParsed : undefined,
		)
		const spec = EXTRACTION_DOMAIN_SPECS[domain]
		const closedBodyLower = extractClosedBodyRegion(input.candidatePrompt).toLowerCase()
		const boolFieldObserved =
			closedBodyLower.includes(spec.booleanField.label.toLowerCase()) ||
			closedBodyLower.includes(spec.booleanField.field.toLowerCase())
		if (
			closedIntegrity.hasMismatch ||
			(spec.booleanField !== undefined && closedIntegrity.hasConflict && !abstainFlag) ||
			(!abstainFlag && goldParsed !== undefined && !boolFieldObserved)
		) {
			appendUniqueFault(
				faults,
				details,
				'binding_integrity_mismatch',
				`Closed label/boolean integrity failed for domain=${domain}`,
			)
		}
	}

	if (domain !== undefined && cue !== undefined && subject !== undefined) {
		if (
			abstainFlag &&
			conflictField !== undefined &&
			conflictPair !== undefined &&
			Number(subject[conflictField]) !== conflictPair[0]
		) {
			appendUniqueFault(
				faults,
				details,
				'conflict_pair_mismatch',
				`conflictPair[0]=${String(conflictPair[0])} differs from subject[${conflictField}]=${String(subject[conflictField])}`,
			)
		}

		const verified = verifyExtractionParaphraseCandidate({
			domain,
			cue,
			subject,
			isAbstain: abstainFlag,
			candidateText: input.candidatePrompt,
			scanTextNumbers: scanNumbers,
			...(distractorValue === undefined ? {} : { distractorValue }),
			...(conflictField === undefined ? {} : { conflictField }),
			...(conflictPair === undefined ? {} : { conflictPair }),
		})
		if (!verified.ok) {
			appendUniqueFault(
				faults,
				details,
				'extraction_candidate_invalid',
				`verifyExtractionParaphraseCandidate failed: ${verified.reasons.join(',')}`,
			)
		}

		if (input.parent.expectedConclusion !== undefined) {
			const { reason, definitions } = resolveCachedExtractionReasonBundle()
			const reasoned = evaluateExtractionConclusion(domain, subject, reason, definitions)
			const expected = abstainFlag ? 'abstain' : reasoned
			if (expected !== input.parent.expectedConclusion) {
				appendUniqueFault(
					faults,
					details,
					'reason_conclusion_mismatch',
					`Expected conclusion ${expected} !== ${input.parent.expectedConclusion}`,
				)
			}
		}
	}

	const regions = resolveRephraseComparisonRegions(
		input.parent.prompt,
		input.candidatePrompt,
		'extraction-closed',
	)
	const similarity = computeRephraseNgramJaccard(regions.parentRegion, regions.candidateRegion)
	return { ok: faults.length === 0, faults, details, similarity }
}

/** Verifies L2 FinQA prompt rephrases preserving tables, cue lines, directional polarity, and `SourceOnly` grounding. */
export function verifyRephraseFinQA(input: RephraseCandidateInput): RephraseVerificationResult {
	const faults: RephraseFaultCode[] = []
	const details: string[] = []
	const parentParts = splitRephraseFinQAStructure(input.parent.prompt)
	const candidateParts = splitRephraseFinQAStructure(input.candidatePrompt)

	if (!listsEqualVerbatim(parentParts.tableLines, candidateParts.tableLines)) {
		appendUniqueFault(
			faults,
			details,
			'table_mutated',
			'Financial table rows and column headers must stay byte-identical.',
		)
	}
	if (!listsEqualVerbatim(parentParts.cueLines, candidateParts.cueLines)) {
		appendUniqueFault(
			faults,
			details,
			'cue_line_mutated',
			'External conflicting cue lines must stay byte-identical.',
		)
	}

	const parentSeg = segmentFinQAPrompt(
		input.parent.prompt,
		input.parent.explicitSourceText,
		scanNumbers,
	)
	const candidateSeg = segmentFinQAPrompt(
		input.candidatePrompt,
		input.parent.explicitSourceText !== undefined
			? candidateParts.proseLines.concat(candidateParts.tableLines).join('\n')
			: undefined,
		scanNumbers,
	)
	if (
		parentSeg.boundary !== candidateSeg.boundary ||
		parentSeg.cueValue !== candidateSeg.cueValue
	) {
		appendUniqueFault(
			faults,
			details,
			'cue_boundary_changed',
			`FinQA cue boundary shifted: parent=(${parentSeg.boundary},${String(parentSeg.cueValue)}) candidate=(${candidateSeg.boundary},${String(candidateSeg.cueValue)})`,
		)
	}

	if (parentParts.questionLines.length > 0 && candidateParts.questionLines.length === 0) {
		appendUniqueFault(
			faults,
			details,
			'finqa_question_missing',
			'FinQA candidate dropped its `Q:` / `Question:` line, leaving no question to verify.',
		)
	}

	if (!listsEqualVerbatim(parentParts.proseLines, candidateParts.proseLines)) {
		const parentProse = parentParts.proseLines.join('\n')
		const candidateProse = candidateParts.proseLines.join('\n')
		const parentProseNums = extractExtractionGroundedNumbers(parentProse, scanNumbers, {
			includeWords: true,
		})
		const candidateProseNums = extractExtractionGroundedNumbers(candidateProse, scanNumbers, {
			includeWords: true,
		})
		if (
			!matchesNumberMultiset(candidateProseNums, parentProseNums) ||
			extractUnitScaleSignature(parentProse) !== extractUnitScaleSignature(candidateProse)
		) {
			appendUniqueFault(
				faults,
				details,
				'finqa_prose_mutated',
				'FinQA narrative lines may be reworded only while their numbers and unit scale stay unchanged.',
			)
		}
	}

	const parentQNums = extractExtractionGroundedNumbers(
		parentParts.questionLines.join('\n'),
		scanNumbers,
		{ includeWords: true },
	)
	const candidateQNums = extractExtractionGroundedNumbers(
		candidateParts.questionLines.join('\n'),
		scanNumbers,
		{ includeWords: true },
	)
	if (!matchesNumberMultiset(candidateQNums, parentQNums)) {
		appendUniqueFault(
			faults,
			details,
			'finqa_question_numbers_mismatch',
			`FinQA question numbers changed: got=${JSON.stringify(candidateQNums)} want=${JSON.stringify(parentQNums)}`,
		)
	}

	const parentQText = parentParts.questionLines.join(' ')
	const candidateQText = candidateParts.questionLines.join(' ')
	const parentDir = extractDirectionSignature(parentQText)
	const candidateDir = extractDirectionSignature(candidateQText)
	if (parentDir !== candidateDir) {
		appendUniqueFault(
			faults,
			details,
			'finqa_direction_polarity_changed',
			`FinQA question direction/ratio framing changed: ${parentDir} -> ${candidateDir}`,
		)
	}

	const goldParsed = extractFinQAJsonObject(input.parent.completion)
	if (goldParsed !== undefined && isOrderSensitiveFinQAOp(goldParsed['op'])) {
		const parentYears = extractOrderedYearTokens(parentQText)
		const candidateYears = extractOrderedYearTokens(candidateQText)
		if (parentYears.length >= 2 && !listsEqualVerbatim(parentYears, candidateYears)) {
			appendUniqueFault(
				faults,
				details,
				'finqa_year_order_changed',
				`FinQA year order changed on order-sensitive op: ${parentYears.join(',')} -> ${candidateYears.join(',')}`,
			)
		}
	}

	if (
		REPHRASE_FINQA_MAGNITUDE_PATTERN.test(parentQText) !==
		REPHRASE_FINQA_MAGNITUDE_PATTERN.test(candidateQText)
	) {
		appendUniqueFault(
			faults,
			details,
			'finqa_magnitude_framing_changed',
			'FinQA question magnitude/absolute framing changed between parent and candidate.',
		)
	}

	const parentUnitSig = extractUnitScaleSignature(parentQText)
	const candidateUnitSig = extractUnitScaleSignature(candidateQText)
	if (parentUnitSig !== candidateUnitSig) {
		appendUniqueFault(
			faults,
			details,
			'finqa_unit_scale_changed',
			`FinQA unit scale mention changed: ${parentUnitSig} -> ${candidateUnitSig}`,
		)
	}

	const rowTargetDrift = detectFinQATableRowTargetDrift(
		parentParts.tableLines,
		parentQText,
		candidateQText,
		goldParsed !== undefined && isOrderSensitiveFinQAOp(goldParsed['op']),
	)
	if (rowTargetDrift !== undefined) {
		appendUniqueFault(faults, details, 'finqa_table_row_target_changed', rowTargetDrift)
	}

	if (goldParsed === undefined) {
		appendUniqueFault(
			faults,
			details,
			'finqa_source_only_failed',
			'Parent completion is not valid JSON for SourceOnly replay.',
		)
	} else {
		const parentSourceRes = verifyFinQASourceOnlyRecord(
			input.parent.prompt,
			goldParsed,
			input.parent.explicitSourceText === undefined
				? undefined
				: { explicitSourceText: input.parent.explicitSourceText },
		)
		const candidateSourceRes = verifyFinQASourceOnlyRecord(input.candidatePrompt, goldParsed)
		if (
			!parentSourceRes.valid ||
			!candidateSourceRes.valid ||
			parentSourceRes.abstained !== candidateSourceRes.abstained ||
			parentSourceRes.executed !== candidateSourceRes.executed ||
			!summarizeOriginEquality(
				parentSourceRes.grounding?.operandOrigins,
				candidateSourceRes.grounding?.operandOrigins,
			)
		) {
			appendUniqueFault(
				faults,
				details,
				'finqa_source_only_failed',
				`SourceOnly replay diverged: ${candidateSourceRes.faults.join(',')}`,
			)
		}
	}

	const regions = resolveRephraseComparisonRegions(
		input.parent.prompt,
		input.candidatePrompt,
		'finqa',
	)
	const similarity = computeRephraseNgramJaccard(regions.parentRegion, regions.candidateRegion)
	return { ok: faults.length === 0, faults, details, similarity }
}

/** Qualifies one candidate prompt rephrase against anti-self-poisoning, anti-collapse, anti-leak, and task gates. */
export function verifyRephraseCandidate(input: RephraseCandidateInput): RephraseVerificationResult {
	const faults: RephraseFaultCode[] = []
	const details: string[] = []

	if (input.parent.origin === 'model') {
		appendUniqueFault(
			faults,
			details,
			'self_poisoning_parent',
			'Depth > 1 banned: model-origin seeds cannot parent rephrases.',
		)
	}
	if (input.candidateCompletion !== input.parent.completion) {
		appendUniqueFault(
			faults,
			details,
			'completion_mutated',
			'Child completion must match parent.completion byte-for-byte.',
		)
	}
	if ((input.acceptedSiblings?.length ?? 0) >= REPHRASE_MAX_CHILDREN_PER_PARENT) {
		appendUniqueFault(
			faults,
			details,
			'fanout_exceeded',
			`Exceeded REPHRASE_MAX_CHILDREN_PER_PARENT=${String(REPHRASE_MAX_CHILDREN_PER_PARENT)}.`,
		)
	}
	const combinedText = `${input.candidatePrompt}\n${(input.parent.notes ?? []).join('\n')}`
	if (findStudyHostedMarkers(combinedText).length > 0) {
		appendUniqueFault(faults, details, 'hosted_marker', 'Candidate contains banned hosted markers.')
	}

	const { parentRegion, candidateRegion } = resolveRephraseComparisonRegions(
		input.parent.prompt,
		input.candidatePrompt,
		input.parent.task,
	)
	const lenRatio = parentRegion.length === 0 ? 0 : candidateRegion.length / parentRegion.length
	if (lenRatio < REPHRASE_MIN_LENGTH_RATIO || lenRatio > REPHRASE_MAX_LENGTH_RATIO) {
		appendUniqueFault(
			faults,
			details,
			'length_out_of_bounds',
			`Length ratio ${lenRatio.toFixed(3)} outside [${String(REPHRASE_MIN_LENGTH_RATIO)}, ${String(REPHRASE_MAX_LENGTH_RATIO)}].`,
		)
	}

	const siblingRegions = (input.acceptedSiblings ?? []).map(
		(sib) =>
			resolveRephraseComparisonRegions(input.parent.prompt, sib, input.parent.task).candidateRegion,
	)
	const maxSimilarity = [parentRegion, ...siblingRegions].reduce(
		(acc, prev) => Math.max(acc, computeRephraseNgramJaccard(prev, candidateRegion)),
		0,
	)
	if (maxSimilarity >= REPHRASE_MAX_NGRAM_JACCARD) {
		appendUniqueFault(
			faults,
			details,
			'near_duplicate',
			`n-gram similarity ${maxSimilarity.toFixed(3)} >= ${String(REPHRASE_MAX_NGRAM_JACCARD)}.`,
		)
	}

	if (hasRephraseDevOverlap(input.candidatePrompt, input.blockedDevTexts ?? [], candidateRegion)) {
		appendUniqueFault(
			faults,
			details,
			'dev_overlap',
			'Candidate shares exact, 8-word, or 13-word shingle overlap with held/dev texts.',
		)
	}

	const taskResult =
		input.parent.task === 'extraction-open'
			? verifyRephraseExtractionOpen(input)
			: input.parent.task === 'extraction-closed'
				? verifyRephraseExtractionClosed(input)
				: verifyRephraseFinQA(input)
	for (const code of taskResult.faults) {
		if (!faults.includes(code)) faults.push(code)
	}
	for (const detail of taskResult.details) details.push(detail)

	return {
		ok: faults.length === 0,
		faults: Object.freeze(faults),
		details: Object.freeze(details),
		similarity: Math.max(maxSimilarity, taskResult.similarity),
	}
}

function buildNumberMutatedPrompt(prompt: string, task: RephraseParentSeed['task']): string {
	if (task === 'extraction-open') {
		const body = extractExtractionOpenDocumentBody(prompt)
		const standalone = /(?<![A-Za-z0-9])\d+(?:\.\d+)?(?![A-Za-z0-9])/u
		const mutatedBody = standalone.test(body)
			? body.replace(standalone, (numStr) => String(Number(numStr) + 7))
			: body.replace(/[-+]?\d+(?:\.\d+)?/u, (numStr) => String(Number(numStr) + 7))
		return body.length > 0 ? prompt.replace(body, mutatedBody) : prompt
	}
	if (task === 'finqa') {
		const lines = prompt.split(/\r?\n/u)
		const out = lines.map((line) =>
			/^(?:Q|Question):/iu.test(line.trim()) ? `${line.trim()} +999` : line,
		)
		return out.join('\n')
	}
	const standalone = /(?<![A-Za-z0-9])\d+(?:\.\d+)?(?![A-Za-z0-9])/u
	return standalone.test(prompt)
		? prompt.replace(standalone, (numStr) => String(Number(numStr) + 7))
		: prompt.replace(/\d+(?:\.\d+)?/u, (numStr) => String(Number(numStr) + 7))
}

function resolveCommitBooleanPolarity(input: RephraseCandidateInput): boolean | undefined {
	const goldParsed = parseExtractionFirstJsonObject(input.parent.completion)
	if (goldParsed === undefined) return undefined
	if (input.parent.task === 'extraction-closed') {
		const domain = resolveExtractionPromptDomain(input.parent.prompt, input.parent.domain)
		if (domain === undefined) return undefined
		const val = goldParsed[EXTRACTION_DOMAIN_SPECS[domain].booleanField.field]
		return isBoolean(val) ? val : undefined
	}
	for (const val of Object.values(goldParsed)) {
		if (isBoolean(val) && val !== goldParsed['abstain']) return val
	}
	return undefined
}

function buildSemanticMutatedPrompt(input: RephraseCandidateInput): string {
	const prompt = input.candidatePrompt
	if (input.parent.task === 'finqa') {
		const lines = prompt.split(/\r?\n/u)
		const idx = lines.findIndex((line) => line.includes('|') && /\d/u.test(line))
		if (idx >= 0) {
			const targetLine = lines[idx]
			if (targetLine !== undefined) {
				lines[idx] = targetLine.replace(/\d+(?:\.\d+)?/u, (n) => String(Number(n) + 5))
				return lines.join('\n')
			}
		}
		if (REPHRASE_FINQA_UP_DIRECTION_PATTERN.test(prompt)) {
			return prompt.replace(REPHRASE_FINQA_UP_DIRECTION_PATTERN, 'decrease')
		}
		if (REPHRASE_FINQA_DOWN_DIRECTION_PATTERN.test(prompt)) {
			return prompt.replace(REPHRASE_FINQA_DOWN_DIRECTION_PATTERN, 'increase')
		}
		return `${prompt}\nQ: bogus unrelated delta 999`
	}
	const parsedComp = parseExtractionFirstJsonObject(input.parent.completion)
	const isAbstainRow =
		input.parent.isAbstain === true ||
		(parsedComp !== undefined && isBoolean(parsedComp['abstain']) && parsedComp['abstain'])
	if (isAbstainRow) {
		if (/^(?:Mode|Domain):/mu.test(prompt)) {
			return prompt.replace(/^(Mode|Domain):.*$/mu, '$1: MutatedHeader')
		}
		return `${prompt}\n<|im_start|>mutated`
	}
	const commitBool = resolveCommitBooleanPolarity(input)
	if (commitBool === true && /\b(?:confirmed|present|true|yes)\b/iu.test(prompt)) {
		return prompt.replace(/\b(?:confirmed|present|true|yes)\b/giu, 'false')
	}
	if (commitBool === false && /\b(?:negated|absent|false|no)\b/iu.test(prompt)) {
		return prompt.replace(/\b(?:negated|absent|false|no)\b/giu, 'true')
	}
	if (/\bconfirmed\b/iu.test(prompt)) return prompt.replace(/\bconfirmed\b/giu, 'negated')
	if (/\bnegated\b/iu.test(prompt)) return prompt.replace(/\bnegated\b/giu, 'confirmed')
	if (/\bpresent\b/iu.test(prompt)) return prompt.replace(/\bpresent\b/giu, 'absent')
	if (/\babsent\b/iu.test(prompt)) return prompt.replace(/\babsent\b/giu, 'present')
	if (/\btrue\b/iu.test(prompt)) return prompt.replace(/\btrue\b/giu, 'false')
	if (/\bfalse\b/iu.test(prompt)) return prompt.replace(/\bfalse\b/giu, 'true')
	if (/\byes\b/iu.test(prompt)) return prompt.replace(/\byes\b/giu, 'no')
	if (/\bno\b/iu.test(prompt)) return prompt.replace(/\bno\b/giu, 'yes')
	if (/^(?:Mode|Domain):/mu.test(prompt)) {
		return prompt.replace(/^(Mode|Domain):.*$/mu, '$1: MutatedHeader')
	}
	return `HeaderMutated: unexpected\n${prompt}`
}

/** Injects deterministic number and polarity/table mutants across admitted candidates and requires 100% rejection. */
export function runRephraseMutantAudit(
	admitted: readonly RephraseCandidateInput[],
): RephraseMutantAuditReport {
	const counts = { tested: 0, rejected: 0 }
	const escapedIds: string[] = []
	for (const item of admitted) {
		const numPrompt = buildNumberMutatedPrompt(item.candidatePrompt, item.parent.task)
		counts.tested += 1
		const numRes = verifyRephraseCandidate({
			...item,
			candidatePrompt: numPrompt,
		})
		if (!numRes.ok) counts.rejected += 1
		else escapedIds.push(`${item.parent.id}:number-mutant`)

		const semPrompt = buildSemanticMutatedPrompt(item)
		counts.tested += 1
		const semRes = verifyRephraseCandidate({
			...item,
			candidatePrompt: semPrompt,
		})
		if (!semRes.ok) counts.rejected += 1
		else escapedIds.push(`${item.parent.id}:semantic-mutant`)
	}
	return {
		tested: counts.tested,
		rejected: counts.rejected,
		passed: escapedIds.length === 0,
		escapedIds: Object.freeze(escapedIds),
	}
}

/** Summarizes admission yield, per-fault counts, and mixed feed model-share compliance across a batch. */
export function summarizeRephraseBatch(
	results: readonly RephraseVerificationResult[],
	canonicalCount: number,
): RephraseBatchSummary {
	const totalCandidates = results.length
	const admitted = results.filter((entry) => entry.ok).length
	const rejected = totalCandidates - admitted
	const faultCounts: Record<string, number> = {}
	for (const entry of results) {
		for (const fault of entry.faults) {
			faultCounts[fault] = (faultCounts[fault] ?? 0) + 1
		}
	}
	const denominator = canonicalCount + admitted
	const modelShare = denominator === 0 ? 0 : admitted / denominator
	return {
		totalCandidates,
		admitted,
		rejected,
		yieldRate: totalCandidates === 0 ? 0 : admitted / totalCandidates,
		faultCounts: Object.freeze(faultCounts),
		modelShare,
		modelShareCapOk: isFiniteNumber(modelShare) && modelShare <= REPHRASE_MAX_MODEL_FEED_SHARE,
	}
}
