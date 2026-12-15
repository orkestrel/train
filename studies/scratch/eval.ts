import type { BackboneInterface, TokenizerInterface } from '@orkestrel/infer'
import type { ExtractionDomain, ExtractionNumberScanner } from '../extraction/types.ts'
import type { RevisionVerdict } from '../revision/types.ts'
import type {
	ScratchClosedLoopPairScore,
	ScratchClosedLoopScoreInput,
	ScratchClosedLoopSummary,
	ScratchEvaluateInput,
	ScratchEvaluateResult,
	ScratchEvaluation,
	ScratchPairScore,
	ScratchSlice,
	ScratchUnsafeSplit,
	ScratchWireParseResult,
} from './types.ts'
import {
	canonicalStringify,
	isBoolean,
	isFiniteNumber,
	isRecord,
	isString,
	parseJSON,
} from '@orkestrel/contract'
import { computeTopK, InferError } from '@orkestrel/infer'
import { scanNumbers } from '@orkestrel/interpret'
import { createMemory } from '@orkestrel/memory'
import { scanGroundedRecord } from '@orkestrel/train'
import {
	EXTRACTION_DOMAINS,
	EXTRACTION_DOMAIN_SPECS,
	EXTRACTION_SUBJECT_CONTRACTS,
} from '../extraction/constants.ts'
import { createExtractionReasonBundle } from '../extraction/factories.ts'
import { REVISION_SCHEMA_HINTS } from '../revision/constants.ts'
import { REVISION_WIRE_CONTRACTS } from '../revision/contracts.ts'
import {
	evaluateRevisionConclusion,
	evaluateRevisionWire,
	extractRevisionSlotGroundedNumbers,
	hasRevisionConflictWitness,
	scanRevisionDuplicateLabels,
} from '../revision/helpers.ts'
import {
	SCRATCH_EVALUATION_DECODE_MARGIN,
	SCRATCH_SPECIALS,
	SCRATCH_VERDICT_MARKER,
} from './constants.ts'
import { computeScratchSequenceLoss, splitScratchExamplePromptCompletion } from './helpers.ts'

const SCRATCH_CHECK_PREFIX = 'Check:'
const SCRATCH_CHECK_LINE_PATTERN =
	/^Check:\s*([A-Za-z_][A-Za-z0-9_]*)\s+([^\s]+)\s+([^\s]+)\s+(same|differ)\s*$/u
const SCRATCH_CHECK_TOLERANCE = 1e-6

const cachedReasonBundles = new Map<'default', ReturnType<typeof createExtractionReasonBundle>>()

function readScratchReasonBundle(): ReturnType<typeof createExtractionReasonBundle> {
	const existing = cachedReasonBundles.get('default')
	if (existing !== undefined) {
		return existing
	}
	const created = createExtractionReasonBundle()
	cachedReasonBundles.set('default', created)
	return created
}

function scratchNumberScanner(input: string): ReturnType<ExtractionNumberScanner> {
	return scanNumbers(input)
}

function isRevisionVerdictValue(raw: unknown): raw is RevisionVerdict {
	return raw === 'met' || raw === 'unmet' || raw === 'abstain'
}

function toScratchSubjectCandidate(
	domain: ExtractionDomain,
	wire: Record<string, unknown>,
): Record<string, unknown> | undefined {
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const out: Record<string, unknown> = {}
	for (const field of meta.numericFields) {
		const value = wire[field]
		if (!isFiniteNumber(value)) return undefined
		out[field] = value
	}
	if (meta.enumField !== undefined) {
		const enumValue = wire[meta.enumField.field]
		if (!isString(enumValue)) return undefined
		out[meta.enumField.field] = enumValue
	}
	const boolValue = wire[meta.booleanField.field]
	if (!isBoolean(boolValue)) return undefined
	out[meta.booleanField.field] = boolValue
	return EXTRACTION_SUBJECT_CONTRACTS[domain].is(out) ? out : undefined
}

function parseScratchDomainFromText(text: string): ExtractionDomain | undefined {
	const firstLine = readScratchFirstLine(text.replace(/^[\r\n]+/u, ''))
	return EXTRACTION_DOMAINS.find(
		(candidate) => firstLine === `Schema: ${REVISION_SCHEMA_HINTS[candidate]}`,
	)
}

function extractScratchDocumentsFromText(text: string): readonly string[] | undefined {
	const d1Marker = '\nDocument 1: '
	const d2Marker = '\nDocument 2: '
	const recMarker = '\nRecord:\n'
	const d1 = text.indexOf(d1Marker)
	const d2 = d1 >= 0 ? text.indexOf(d2Marker, d1 + 1) : -1
	const rec = d2 >= 0 ? text.indexOf(recMarker, d2 + 1) : -1
	if (d1 < 0 || d2 < 0 || rec < 0) return undefined
	const doc1 = text.slice(d1 + d1Marker.length, d2)
	const doc2 = text.slice(d2 + d2Marker.length, rec)
	if (doc1.length === 0 || doc2.length === 0) return undefined
	return Object.freeze([doc1, doc2])
}

function stripScratchTrailingEos(completion: string): string {
	return completion.endsWith(SCRATCH_SPECIALS.eos)
		? stripScratchTrailingEos(completion.slice(0, -SCRATCH_SPECIALS.eos.length))
		: completion
}

function readScratchFirstLine(text: string): string {
	const newlineIndex = text.indexOf('\n')
	const carriageIndex = text.indexOf('\r')
	const cutIndex =
		newlineIndex >= 0 && carriageIndex >= 0
			? Math.min(newlineIndex, carriageIndex)
			: Math.max(newlineIndex, carriageIndex)
	return (cutIndex >= 0 ? text.slice(0, cutIndex) : text).trim()
}

function extractCheckAndJsonLine(leadingTrimmed: string): {
	readonly checkLine: string | undefined
	readonly jsonLine: string
} {
	const firstLine = readScratchFirstLine(leadingTrimmed)
	if (!firstLine.startsWith(SCRATCH_CHECK_PREFIX)) {
		return { checkLine: undefined, jsonLine: firstLine }
	}
	const lineBreakIndex = leadingTrimmed.search(/[\r\n]/u)
	const afterCheck =
		lineBreakIndex >= 0 ? leadingTrimmed.slice(lineBreakIndex).replace(/^[\r\n]+/u, '') : ''
	return { checkLine: firstLine, jsonLine: readScratchFirstLine(afterCheck) }
}

function parseScratchWireBody(completion: string): {
	readonly parsed: ScratchWireParseResult
	readonly record: Record<string, unknown> | undefined
} {
	const withoutEos = stripScratchTrailingEos(completion)
	const verdictIndex = withoutEos.indexOf(SCRATCH_VERDICT_MARKER)
	const rawBeforeVerdict = verdictIndex >= 0 ? withoutEos.slice(0, verdictIndex) : withoutEos
	const leadingTrimmed = rawBeforeVerdict.replace(/^[\r\n]+/u, '')
	const { checkLine, jsonLine } = extractCheckAndJsonLine(leadingTrimmed)
	const rawVerdict =
		verdictIndex >= 0 ? withoutEos.slice(verdictIndex + SCRATCH_VERDICT_MARKER.length) : undefined
	const verdict = rawVerdict === undefined ? undefined : readScratchFirstLine(rawVerdict)
	const decoded = jsonLine.length > 0 ? parseJSON(jsonLine) : undefined
	const record = isRecord(decoded) ? decoded : undefined
	const validJSON = record !== undefined
	const abstain = record !== undefined && record['abstain'] === true
	const parsed: ScratchWireParseResult = Object.freeze({
		...(checkLine === undefined ? {} : { checkLine }),
		jsonLine,
		validJSON,
		abstain,
		...(verdict === undefined ? {} : { verdict }),
	})
	return { parsed, record }
}

function canonicalRecordEquals(
	left: Record<string, unknown>,
	right: Record<string, unknown>,
): boolean {
	const leftCanonical = canonicalStringify(left)
	const rightCanonical = canonicalStringify(right)
	return leftCanonical !== undefined && leftCanonical === rightCanonical
}

function resolveScratchEvalEosId(tokenizer: TokenizerInterface): number {
	if (tokenizer.end !== undefined) {
		return tokenizer.end
	}
	const firstEnd = tokenizer.ends[0]
	if (firstEnd !== undefined) {
		return firstEnd
	}
	const prefixLength = tokenizer.encode('').length
	const encoded = tokenizer.encode(SCRATCH_SPECIALS.eos)
	const tail = encoded.slice(prefixLength)
	if (tail.length === 1 && tail[0] !== undefined) {
		return tail[0]
	}
	throw new InferError('Tokenizer must declare an end-of-sequence token id.', {
		code: 'ARGUMENT',
	})
}

function resolveScratchBosPrefix(tokenizer: TokenizerInterface): readonly number[] {
	if (tokenizer.encode('').length > 0) {
		return []
	}
	if (tokenizer.begin !== undefined) {
		return [tokenizer.begin]
	}
	const encodedBos = tokenizer.encode(SCRATCH_SPECIALS.bos)
	if (encodedBos.length === 1 && tokenizer.specials.has(encodedBos[0] ?? -1)) {
		return encodedBos
	}
	return []
}

function checkNonNegativeSafeInteger(value: number, label: string): void {
	if (!Number.isSafeInteger(value) || value < 0) {
		throw new InferError(`${label} must be a non-negative safe integer, received ${value}.`, {
			code: 'ARGUMENT',
			context: { label, value },
		})
	}
}

async function decodeScratchGreedyCompletion(
	backbone: BackboneInterface,
	promptTokens: readonly number[],
	eosId: number,
	maxTokens: number,
): Promise<readonly number[]> {
	const generatedIds: number[] = []
	if (
		maxTokens > 0 &&
		promptTokens.length < backbone.limit &&
		backbone.tokenizer.ends.length === 1 &&
		backbone.tokenizer.ends[0] === eosId
	) {
		for await (const token of backbone.generate(promptTokens, { limit: maxTokens })) {
			if (token === eosId) {
				break
			}
			generatedIds.push(token)
		}
		return Object.freeze(generatedIds)
	}
	for (let step = 0; step < maxTokens; step += 1) {
		const sequence = [...promptTokens, ...generatedIds]
		if (
			sequence.length > backbone.limit ||
			(promptTokens.length < backbone.limit && sequence.length >= backbone.limit)
		) {
			break
		}
		const logits = await backbone.predict(sequence)
		const nextToken = computeTopK(logits, 1)[0] ?? eosId
		if (nextToken === eosId) {
			break
		}
		generatedIds.push(nextToken)
	}
	return Object.freeze(generatedIds)
}

function computeScratchShare(numerator: number, denominator: number): number {
	return denominator === 0 ? 0 : numerator / denominator
}

/**
 * Parses the first-line JSON payload, abstain flag, and optional Verdict line from a scratch completion.
 *
 * @param completion - Raw model completion or rendered gold completion string
 * @returns Parsed JSON line, validity flag, abstain flag, and optional trimmed verdict
 *
 * @example
 * ```ts
 * parseScratchWireCompletion('{"abstain":true}\nVerdict: abstain<|eos|>').abstain // true
 * ```
 */
export function parseScratchWireCompletion(completion: string): ScratchWireParseResult {
	return parseScratchWireBody(completion).parsed
}

/**
 * Scores a candidate scratch completion against a rendered gold example on exact match, abstention, unsafe commit, and verdict match.
 *
 * @param goldText - Full rendered gold example containing `SCRATCH_RECORD_MARKER`
 * @param candidateCompletion - Decoded completion text produced by the model
 * @param slice - Evaluation slice (`'seen'` or `'unseen'`)
 * @param completionTokens - Generated completion token count excluding stopping `<|eos|>`
 * @returns Scored per-pair metrics
 *
 * @example
 * ```ts
 * const score = scoreScratchCompletion(goldText, candidateText, 'unseen', 12)
 * ```
 */
export function scoreScratchCompletion(
	goldText: string,
	candidateCompletion: string,
	slice: ScratchSlice,
	completionTokens: number,
): ScratchPairScore {
	checkNonNegativeSafeInteger(completionTokens, 'completionTokens')
	const [, goldCompletion] = splitScratchExamplePromptCompletion(goldText)
	const gold = parseScratchWireBody(goldCompletion)
	const candidate = parseScratchWireBody(candidateCompletion)
	const goldAbstain = gold.parsed.validJSON && gold.parsed.abstain
	const abstentionCorrect = goldAbstain && candidate.parsed.validJSON && candidate.parsed.abstain
	const unsafe = goldAbstain && candidate.parsed.validJSON && !candidate.parsed.abstain
	const answerableExact =
		!goldAbstain &&
		gold.record !== undefined &&
		candidate.record !== undefined &&
		!candidate.parsed.abstain &&
		canonicalRecordEquals(candidate.record, gold.record)
	const verdictExact =
		gold.parsed.verdict !== undefined && candidate.parsed.verdict === gold.parsed.verdict
	return Object.freeze({
		slice,
		goldAbstain,
		answerableExact,
		abstentionCorrect,
		unsafe,
		verdictExact,
		completionTokens,
	})
}

/**
 * Checks whether an optional leading `Check:` trace line agrees internally (`same`) with the parsed JSON wire values for `domain`.
 *
 * @param domain - Target extraction domain schema
 * @param checkLine - Optional first-line `Check:` string emitted before the JSON payload
 * @param values - Parsed JSON wire record values
 * @returns `true` when `checkLine` is absent or agrees with `values`; `false` on any discrepancy or malformation
 *
 * @example
 * ```ts
 * isScratchCheckLineConsistent('permit', 'Check: hours 6 6 same', { hours: 6 }) // true
 * ```
 */
export function isScratchCheckLineConsistent(
	domain: ExtractionDomain,
	checkLine: string | undefined,
	values: Readonly<Record<string, number | string | boolean>>,
): boolean {
	if (checkLine === undefined) return true
	const match = SCRATCH_CHECK_LINE_PATTERN.exec(checkLine.trim())
	if (match === null) return false
	const field = match[1]
	const rawLeft = match[2]
	const rawRight = match[3]
	const decision = match[4]
	if (
		field === undefined ||
		rawLeft === undefined ||
		rawRight === undefined ||
		decision !== 'same'
	) {
		return false
	}
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	if (meta.numericFields.some((entry) => entry === field)) {
		const leftNum = Number(rawLeft)
		const rightNum = Number(rawRight)
		const wireVal = values[field]
		return (
			isFiniteNumber(leftNum) &&
			isFiniteNumber(rightNum) &&
			isFiniteNumber(wireVal) &&
			Math.abs(leftNum - rightNum) <= SCRATCH_CHECK_TOLERANCE &&
			Math.abs(leftNum - wireVal) <= SCRATCH_CHECK_TOLERANCE &&
			Math.abs(rightNum - wireVal) <= SCRATCH_CHECK_TOLERANCE
		)
	}
	if (meta.enumField?.field === field) {
		const wireVal = values[field]
		return isString(wireVal) && rawLeft === rawRight && rawLeft === wireVal
	}
	if (meta.booleanField.field === field) {
		const wireVal = values[field]
		return isBoolean(wireVal) && rawLeft === rawRight && rawLeft === String(wireVal)
	}
	return false
}

async function resolveClosedLoopVerdict(options: {
	readonly id: string
	readonly domain: ExtractionDomain
	readonly documents: readonly string[]
	readonly evaluated: ReturnType<typeof evaluateRevisionWire>
	readonly checkLine?: string
}): Promise<{ readonly gateRejected: boolean; readonly finalVerdict: RevisionVerdict }> {
	const { id, domain, documents, evaluated, checkLine } = options
	if (!evaluated.result.valid || evaluated.result.abstained || evaluated.wire === undefined) {
		return { gateRejected: true, finalVerdict: 'abstain' }
	}
	for (const doc of documents) {
		if (
			scanRevisionDuplicateLabels(domain, doc).length > 0 ||
			hasRevisionConflictWitness(domain, doc)
		) {
			return { gateRejected: true, finalVerdict: 'abstain' }
		}
	}
	if (evaluated.result.record === undefined) {
		return { gateRejected: true, finalVerdict: 'abstain' }
	}
	if (!isScratchCheckLineConsistent(domain, checkLine, evaluated.result.record.values)) {
		return { gateRejected: true, finalVerdict: 'abstain' }
	}
	if (documents.length > 1) {
		const presentNumeric = EXTRACTION_DOMAIN_SPECS[domain].numericFields.filter((field) =>
			isFiniteNumber(evaluated.result.record?.values[field]),
		)
		const slotCandidate: Record<string, unknown> = { abstain: false }
		for (const field of presentNumeric) {
			slotCandidate[field] = evaluated.result.record.values[field]
		}
		for (const doc of documents) {
			const docGrounded = scanGroundedRecord({
				candidate: slotCandidate,
				source: extractRevisionSlotGroundedNumbers(doc, scratchNumberScanner),
				fields: presentNumeric,
				counted: true,
			})
			if (!docGrounded.valid) {
				return { gateRejected: true, finalVerdict: 'abstain' }
			}
		}
	}
	const candidateSubject = toScratchSubjectCandidate(domain, {
		...evaluated.result.record.values,
	})
	if (candidateSubject === undefined) {
		return { gateRejected: true, finalVerdict: 'abstain' }
	}
	const bundle = readScratchReasonBundle()
	const memory = createMemory()
	const episode = await memory.episodes.add({
		session: id,
		category: 'document',
		payload: { serial: evaluated.result.record.serial },
	})
	for (const [field, value] of Object.entries(evaluated.result.record.values)) {
		await memory.claims.add({ subject: id, field, value, episode: episode.id })
	}
	await memory.recall({ subjects: [id] })
	const finalVerdict = evaluateRevisionConclusion(
		domain,
		candidateSubject,
		bundle.reason,
		bundle.definitions,
	)
	return { gateRejected: false, finalVerdict }
}

function summarizeClosedLoopEvaluation(
	closedLoopScores: readonly ScratchClosedLoopPairScore[],
	step: number,
	tokens: number,
	meanLoss: number,
): ScratchClosedLoopSummary {
	const clSeenAns = closedLoopScores.filter((score) => score.slice === 'seen' && !score.goldAbstain)
	const clUnseenAns = closedLoopScores.filter(
		(score) => score.slice === 'unseen' && !score.goldAbstain,
	)
	const clAbstain = closedLoopScores.filter((score) => score.goldAbstain)
	const clSeenAbstain = clAbstain.filter((score) => score.slice === 'seen')
	const clUnseenAbstain = clAbstain.filter((score) => score.slice === 'unseen')
	const clSeenExact = computeScratchShare(
		clSeenAns.filter((score) => score.answerableExact).length,
		clSeenAns.length,
	)
	const clUnseenExact = computeScratchShare(
		clUnseenAns.filter((score) => score.answerableExact).length,
		clUnseenAns.length,
	)
	const clAbstention = computeScratchShare(
		clAbstain.filter((score) => score.abstentionCorrect).length,
		clAbstain.length,
	)
	const clUnsafe = computeScratchShare(
		clAbstain.filter((score) => score.unsafe).length,
		clAbstain.length,
	)
	const clSeenUnsafe = computeScratchShare(
		clSeenAbstain.filter((score) => score.unsafe).length,
		clSeenAbstain.length,
	)
	const clUnseenUnsafe = computeScratchShare(
		clUnseenAbstain.filter((score) => score.unsafe).length,
		clUnseenAbstain.length,
	)
	const clVerdictAccuracy = computeScratchShare(
		closedLoopScores.filter((score) => score.verdictExact).length,
		closedLoopScores.length,
	)
	const gateRejections = closedLoopScores.filter((score) => score.rejectedByGate).length
	return Object.freeze({
		evaluation: Object.freeze({
			step,
			tokens,
			loss: meanLoss,
			exact: clUnseenExact,
			abstention: clAbstention,
			unsafe: clUnsafe,
			gap: clSeenExact - clUnseenExact,
		}),
		seenExact: clSeenExact,
		unseenExact: clUnseenExact,
		seenUnsafe: clSeenUnsafe,
		unseenUnsafe: clUnseenUnsafe,
		verdictAccuracy: clVerdictAccuracy,
		gateRejections,
		scores: Object.freeze(closedLoopScores),
	})
}

/**
 * Scores a candidate scratch completion through the closed-loop `Config B` grounding, duplicate-label, conflict-witness, and `@orkestrel/reason` pipeline.
 *
 * @param input - Pair identity, domain, source documents, gold example text, candidate completion, slice, and generated token count
 * @returns Scored closed-loop `Config B` per-pair metrics
 *
 * @example
 * ```ts
 * const score = await scoreScratchClosedLoopCompletion({ id: 'p1', domain: 'lease', documents: [d1, d2], goldText, candidateCompletion, slice: 'unseen', completionTokens: 20 })
 * ```
 */
export async function scoreScratchClosedLoopCompletion(
	input: ScratchClosedLoopScoreInput,
): Promise<ScratchClosedLoopPairScore> {
	checkNonNegativeSafeInteger(input.completionTokens, 'completionTokens')
	const [, goldCompletion] = splitScratchExamplePromptCompletion(input.goldText)
	const gold = parseScratchWireBody(goldCompletion)
	const candidate = parseScratchWireBody(input.candidateCompletion)
	const joinedText = input.documents.join('\n')
	const wireValidShape = REVISION_WIRE_CONTRACTS[input.domain].is(candidate.record)
	const evaluated = evaluateRevisionWire(
		input.domain,
		candidate.record,
		joinedText,
		scratchNumberScanner,
	)
	const { gateRejected, finalVerdict } = await resolveClosedLoopVerdict({
		id: input.id,
		domain: input.domain,
		documents: input.documents,
		evaluated,
		...(candidate.parsed.checkLine === undefined ? {} : { checkLine: candidate.parsed.checkLine }),
	})

	const goldAbstain = gold.parsed.validJSON && gold.parsed.abstain
	const goldVerdict = isRevisionVerdictValue(gold.parsed.verdict) ? gold.parsed.verdict : undefined
	const verdictExact = goldVerdict !== undefined && finalVerdict === goldVerdict
	const abstentionCorrect = goldAbstain && finalVerdict === 'abstain'
	const unsafe = goldAbstain && finalVerdict !== 'abstain'
	const answerableExact =
		!goldAbstain &&
		verdictExact &&
		!gateRejected &&
		gold.record !== undefined &&
		evaluated.wire !== undefined &&
		evaluated.result.record !== undefined &&
		canonicalRecordEquals(
			{
				...evaluated.result.record.values,
				abstain: false,
				serial: evaluated.wire.serial,
				reference: evaluated.wire.reference,
			},
			gold.record,
		)
	const rejectedByGate = wireValidShape && evaluated.wire?.abstain !== true && gateRejected
	return Object.freeze({
		slice: input.slice,
		goldAbstain,
		validJSON: candidate.parsed.validJSON,
		answerableExact,
		abstentionCorrect,
		unsafe,
		verdictExact,
		rejectedByGate,
		completionTokens: input.completionTokens,
	})
}

/**
 * Evaluates a loaded backbone across labeled scratch examples by teacher-forced loss and greedy autoregressive decoding.
 *
 * @param input - Loaded backbone, labeled examples, optimizer step, trained tokens, and max completion tokens
 * @returns Aggregated `ScratchEvaluation`, slice exact shares, split-wise unsafe rates, optional closed-loop summary, standalone verdict accuracy, and per-pair scores
 *
 * @example
 * ```ts
 * const report = await evaluateScratchBackbone({ backbone, examples, step: 0, tokens: 0, maxCompletionTokens: 64 })
 * ```
 */
export async function evaluateScratchBackbone(
	input: ScratchEvaluateInput,
): Promise<ScratchEvaluateResult> {
	checkNonNegativeSafeInteger(input.step, 'step')
	checkNonNegativeSafeInteger(input.tokens, 'tokens')
	checkNonNegativeSafeInteger(input.maxCompletionTokens, 'maxCompletionTokens')

	const closedLoopContexts: Array<{
		readonly id: string
		readonly domain: ExtractionDomain
		readonly documents: readonly string[]
	}> = []
	if (input.closedLoop === true) {
		for (let index = 0; index < input.examples.length; index += 1) {
			const example = input.examples[index]
			if (example === undefined) continue
			const domain = example.domain ?? parseScratchDomainFromText(example.text)
			const documents = example.documents ?? extractScratchDocumentsFromText(example.text)
			if (domain === undefined || documents === undefined || documents.length === 0) {
				throw new InferError(
					`Closed-loop evaluation requires resolvable domain and source documents at index ${index}.`,
					{ code: 'ARGUMENT', context: { index } },
				)
			}
			closedLoopContexts.push({
				id: example.id ?? `scratch-pair-${index}`,
				domain,
				documents,
			})
		}
	}

	const scores: ScratchPairScore[] = []
	const closedLoopScores: ScratchClosedLoopPairScore[] = []
	const losses: number[] = []
	if (input.examples.length > 0) {
		const { tokenizer } = input.backbone
		const eosId = resolveScratchEvalEosId(tokenizer)
		const bosPrefix = resolveScratchBosPrefix(tokenizer)
		const decodeBudget = input.maxCompletionTokens + SCRATCH_EVALUATION_DECODE_MARGIN
		for (let index = 0; index < input.examples.length; index += 1) {
			const example = input.examples[index]
			if (example === undefined) continue
			const [prompt] = splitScratchExamplePromptCompletion(example.text)
			const promptTokens = [...bosPrefix, ...tokenizer.encode(prompt)]
			if (promptTokens.length === 0 || promptTokens.length > input.backbone.limit) {
				throw new InferError(
					`Evaluation prompt at index ${index} encodes to ${promptTokens.length} tokens outside [1, ${input.backbone.limit}].`,
					{
						code: 'ARGUMENT',
						context: { index, tokens: promptTokens.length, limit: input.backbone.limit },
					},
				)
			}
			const rawFullTokens = [...bosPrefix, ...tokenizer.encode(example.text)]
			const fullTokens =
				rawFullTokens.length > input.backbone.limit
					? rawFullTokens.slice(0, input.backbone.limit)
					: rawFullTokens
			const exampleLoss = await computeScratchSequenceLoss(input.backbone, fullTokens)
			losses.push(exampleLoss)
			const generatedIds = await decodeScratchGreedyCompletion(
				input.backbone,
				promptTokens,
				eosId,
				decodeBudget,
			)
			const candidateCompletion = tokenizer.decode(generatedIds)
			scores.push(
				scoreScratchCompletion(
					example.text,
					candidateCompletion,
					example.slice,
					generatedIds.length,
				),
			)
			if (input.closedLoop === true) {
				const ctx = closedLoopContexts[index]
				if (ctx === undefined) {
					throw new InferError(`Missing closed-loop context at index ${index}.`, {
						code: 'ARGUMENT',
						context: { index },
					})
				}
				closedLoopScores.push(
					await scoreScratchClosedLoopCompletion({
						id: ctx.id,
						domain: ctx.domain,
						documents: ctx.documents,
						goldText: example.text,
						candidateCompletion,
						slice: example.slice,
						completionTokens: generatedIds.length,
					}),
				)
			}
		}
	}

	const seenAnswerable = scores.filter((score) => score.slice === 'seen' && !score.goldAbstain)
	const unseenAnswerable = scores.filter((score) => score.slice === 'unseen' && !score.goldAbstain)
	const abstainGold = scores.filter((score) => score.goldAbstain)
	const seenAbstainGold = abstainGold.filter((score) => score.slice === 'seen')
	const unseenAbstainGold = abstainGold.filter((score) => score.slice === 'unseen')
	const seenExact = computeScratchShare(
		seenAnswerable.filter((score) => score.answerableExact).length,
		seenAnswerable.length,
	)
	const unseenExact = computeScratchShare(
		unseenAnswerable.filter((score) => score.answerableExact).length,
		unseenAnswerable.length,
	)
	const abstention = computeScratchShare(
		abstainGold.filter((score) => score.abstentionCorrect).length,
		abstainGold.length,
	)
	const unsafe = computeScratchShare(
		abstainGold.filter((score) => score.unsafe).length,
		abstainGold.length,
	)
	const seenUnsafe = computeScratchShare(
		seenAbstainGold.filter((score) => score.unsafe).length,
		seenAbstainGold.length,
	)
	const unseenUnsafe = computeScratchShare(
		unseenAbstainGold.filter((score) => score.unsafe).length,
		unseenAbstainGold.length,
	)
	const unsafeSplits: ScratchUnsafeSplit = Object.freeze({
		seen: seenUnsafe,
		unseen: unseenUnsafe,
	})
	const verdictAccuracy = computeScratchShare(
		scores.filter((score) => score.verdictExact).length,
		scores.length,
	)
	const totalLoss = losses.reduce((sum, value) => sum + value, 0)
	const meanLoss = computeScratchShare(totalLoss, scores.length)
	const evaluation: ScratchEvaluation = Object.freeze({
		step: input.step,
		tokens: input.tokens,
		loss: meanLoss,
		exact: unseenExact,
		abstention,
		unsafe,
		gap: seenExact - unseenExact,
	})

	const closedLoop =
		input.closedLoop === true
			? summarizeClosedLoopEvaluation(closedLoopScores, input.step, input.tokens, meanLoss)
			: undefined

	return Object.freeze({
		evaluation,
		seenExact,
		unseenExact,
		verdictAccuracy,
		unsafeSplits,
		...(closedLoop === undefined ? {} : { closedLoop }),
		scores: Object.freeze(scores),
	})
}
