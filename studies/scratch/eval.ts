import type { BackboneInterface, TokenizerInterface } from '@orkestrel/infer'
import type {
	ScratchEvaluateInput,
	ScratchEvaluateResult,
	ScratchEvaluation,
	ScratchPairScore,
	ScratchSlice,
	ScratchWireParseResult,
} from './types.ts'
import { canonicalStringify, isRecord, parseJSON } from '@orkestrel/contract'
import { computeTopK, InferError } from '@orkestrel/infer'
import {
	SCRATCH_EVALUATION_DECODE_MARGIN,
	SCRATCH_SPECIALS,
	SCRATCH_VERDICT_MARKER,
} from './constants.ts'
import { computeScratchSequenceLoss, splitScratchExamplePromptCompletion } from './helpers.ts'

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

function parseScratchWireBody(completion: string): {
	readonly parsed: ScratchWireParseResult
	readonly record: Record<string, unknown> | undefined
} {
	const withoutEos = stripScratchTrailingEos(completion)
	const verdictIndex = withoutEos.indexOf(SCRATCH_VERDICT_MARKER)
	const rawBeforeVerdict = verdictIndex >= 0 ? withoutEos.slice(0, verdictIndex) : withoutEos
	const leadingTrimmed = rawBeforeVerdict.replace(/^[\r\n]+/u, '')
	const jsonLine = readScratchFirstLine(leadingTrimmed)
	const rawVerdict =
		verdictIndex >= 0 ? withoutEos.slice(verdictIndex + SCRATCH_VERDICT_MARKER.length) : undefined
	const verdict = rawVerdict === undefined ? undefined : readScratchFirstLine(rawVerdict)
	const decoded = jsonLine.length > 0 ? parseJSON(jsonLine) : undefined
	const record = isRecord(decoded) ? decoded : undefined
	const validJSON = record !== undefined
	const abstain = record !== undefined && record['abstain'] === true
	const parsed: ScratchWireParseResult = Object.freeze({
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
 * Evaluates a loaded backbone across labeled scratch examples by teacher-forced loss and greedy autoregressive decoding.
 *
 * @param input - Loaded backbone, labeled examples, optimizer step, trained tokens, and max completion tokens
 * @returns Aggregated `ScratchEvaluation`, slice exact shares, standalone verdict accuracy, and per-pair scores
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

	const scores: ScratchPairScore[] = []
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
		}
	}

	const seenAnswerable = scores.filter((score) => score.slice === 'seen' && !score.goldAbstain)
	const unseenAnswerable = scores.filter((score) => score.slice === 'unseen' && !score.goldAbstain)
	const abstainGold = scores.filter((score) => score.goldAbstain)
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
	return Object.freeze({
		evaluation,
		seenExact,
		unseenExact,
		verdictAccuracy,
		scores: Object.freeze(scores),
	})
}
