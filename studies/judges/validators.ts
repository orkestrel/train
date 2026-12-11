import type { RevisionTrace } from '../revision/types.ts'
import type {
	JudgeCacheFile,
	JudgeEvalSplit,
	JudgeMicaLogprobEntry,
	JudgeModelKey,
	JudgePairObservation,
	JudgeProbabilityTriple,
	JudgeRotationObservation,
	JudgeVariant,
} from './types.ts'
import { isArray, isBoolean, isFiniteNumber, isRecord, isString } from '@orkestrel/contract'
import { isExtractionDomain } from '../extraction/validators.ts'
import { isRevisionArm, isRevisionVerdict } from '../revision/validators.ts'
import { JUDGE_MODELS, JUDGE_STUDY_VERSION, JUDGE_VARIANTS, JUDGE_VERDICTS } from './constants.ts'

/** Validates whether an unknown string matches a supported external judge identifier. */
export function isJudgeModelKey(value: unknown): value is JudgeModelKey {
	return isString(value) && JUDGE_MODELS.some((model) => model === value)
}

/** Validates whether an unknown string matches one of the three registered prompt variants. */
export function isJudgeVariant(value: unknown): value is JudgeVariant {
	return isString(value) && JUDGE_VARIANTS.some((variant) => variant === value)
}

/** Validates whether an unknown string matches `dev` or `sealed` evaluation split names. */
export function isJudgeEvalSplit(value: unknown): value is JudgeEvalSplit {
	return value === 'dev' || value === 'sealed'
}

/** Validates whether a value represents finite `{ met, unmet, abstain }` choice probabilities. */
export function isJudgeProbabilityTriple(value: unknown): value is JudgeProbabilityTriple {
	return (
		isRecord(value) &&
		isFiniteNumber(value['met']) &&
		isFiniteNumber(value['unmet']) &&
		isFiniteNumber(value['abstain']) &&
		value['met'] >= 0 &&
		value['unmet'] >= 0 &&
		value['abstain'] >= 0
	)
}

/** Validates one `JudgeRotationObservation` cache record. */
export function isJudgeRotationObservation(value: unknown): value is JudgeRotationObservation {
	return (
		isRecord(value) &&
		isFiniteNumber(value['rotation']) &&
		isArray(value['labels']) &&
		value['labels'].every(isString) &&
		isJudgeProbabilityTriple(value['probabilities']) &&
		isString(value['verdict']) &&
		JUDGE_VERDICTS.some((entry) => entry === value['verdict']) &&
		isFiniteNumber(value['ms']) &&
		(value['promptTokens'] === undefined || isFiniteNumber(value['promptTokens'])) &&
		(value['capturedMass'] === undefined || isFiniteNumber(value['capturedMass'])) &&
		(value['missingLabelFloored'] === undefined || isBoolean(value['missingLabelFloored'])) &&
		isBoolean(value['fallbackUsed']) &&
		isBoolean(value['failed']) &&
		(value['error'] === undefined || isString(value['error']))
	)
}

/** Validates one `JudgePairObservation` record stored in resumable `v5.0b` caches. */
export function isJudgePairObservation(value: unknown): value is JudgePairObservation {
	return (
		isRecord(value) &&
		isString(value['pair']) &&
		isExtractionDomain(value['domain']) &&
		(value['split'] === 'dev' || value['split'] === 'seen' || value['split'] === 'unseen') &&
		isString(value['skeleton']) &&
		isJudgeModelKey(value['model']) &&
		isJudgeVariant(value['variant']) &&
		isArray(value['rotations']) &&
		value['rotations'].every(isJudgeRotationObservation) &&
		isJudgeProbabilityTriple(value['meanProbabilities']) &&
		isBoolean(value['rotationDisagreed']) &&
		isFiniteNumber(value['totalMs']) &&
		isFiniteNumber(value['transportFailures']) &&
		isFiniteNumber(value['fallbackCalls']) &&
		isFiniteNumber(value['flooredCalls']) &&
		isFiniteNumber(value['maxPromptTokens'])
	)
}

/** Validates a persisted `JudgeCacheFile` payload before resuming cached observations. */
export function isJudgeCacheFile(value: unknown): value is JudgeCacheFile {
	return (
		isRecord(value) &&
		value['version'] === JUDGE_STUDY_VERSION &&
		isString(value['signature']) &&
		isJudgeModelKey(value['model']) &&
		isJudgeEvalSplit(value['split']) &&
		isJudgeVariant(value['variant']) &&
		isString(value['timestamp']) &&
		isArray(value['observations']) &&
		value['observations'].every(isJudgePairObservation)
	)
}

/** Parses first-token `top_logprobs`, response text, and prompt token count from Ollama `/api/generate`. */
export function parseMicaGenerateResponse(value: unknown): {
	readonly response: string
	readonly promptTokens: number
	readonly topLogprobs: readonly JudgeMicaLogprobEntry[]
} {
	if (!isRecord(value) || !isString(value['response'])) {
		throw new Error('Malformed Mica /api/generate reply: missing response text.')
	}
	const promptTokens = isFiniteNumber(value['prompt_eval_count']) ? value['prompt_eval_count'] : 0
	const logprobsRaw = value['logprobs']
	if (!isArray(logprobsRaw) || logprobsRaw.length === 0) {
		throw new Error('Malformed Mica /api/generate reply: missing logprobs array.')
	}
	const firstStep = logprobsRaw[0]
	if (!isRecord(firstStep) || !isArray(firstStep['top_logprobs'])) {
		throw new Error('Malformed Mica /api/generate reply: missing top_logprobs on step 0.')
	}
	const topLogprobs: JudgeMicaLogprobEntry[] = []
	for (const entry of firstStep['top_logprobs']) {
		if (isRecord(entry) && isString(entry['token']) && isFiniteNumber(entry['logprob'])) {
			topLogprobs.push({ token: entry['token'], logprob: entry['logprob'] })
		}
	}
	if (topLogprobs.length === 0) {
		throw new Error('Malformed Mica /api/generate reply: empty top_logprobs array.')
	}
	return Object.freeze({
		response: value['response'],
		promptTokens,
		topLogprobs: Object.freeze(topLogprobs),
	})
}

/** Parses `content`, `timings.prompt_n`, and step-0 `top_logprobs` from `llama-server` `POST /completion`. */
export function parseLlamaServerCompletionResponse(value: unknown): {
	readonly response: string
	readonly promptTokens: number
	readonly topLogprobs: readonly JudgeMicaLogprobEntry[]
} {
	if (!isRecord(value) || !isString(value['content'])) {
		throw new Error('Malformed llama-server /completion reply: missing content string.')
	}
	const timings = value['timings']
	const promptTokens =
		isRecord(timings) && isFiniteNumber(timings['prompt_n']) ? timings['prompt_n'] : 0
	const compProbs = value['completion_probabilities']
	if (!isArray(compProbs) || compProbs.length === 0) {
		throw new Error(
			'Malformed llama-server /completion reply: missing completion_probabilities array.',
		)
	}
	const firstStep = compProbs[0]
	if (!isRecord(firstStep) || !isArray(firstStep['top_logprobs'])) {
		throw new Error('Malformed llama-server /completion reply: missing top_logprobs on step 0.')
	}
	const topLogprobs: JudgeMicaLogprobEntry[] = []
	for (const entry of firstStep['top_logprobs']) {
		if (isRecord(entry) && isString(entry['token']) && isFiniteNumber(entry['logprob'])) {
			topLogprobs.push({ token: entry['token'], logprob: entry['logprob'] })
		}
	}
	if (topLogprobs.length === 0) {
		throw new Error('Malformed llama-server /completion reply: empty top_logprobs array.')
	}
	return Object.freeze({
		response: value['content'],
		promptTokens,
		topLogprobs: Object.freeze(topLogprobs),
	})
}

/** Validates read-only `RevisionTrace` records loaded from sealed `studies/revision/results.json`. */
export function isJudgeSealedTrace(value: unknown): value is RevisionTrace {
	return (
		isRecord(value) &&
		isString(value['pair']) &&
		isRevisionArm(value['arm']) &&
		isRevisionVerdict(value['verdict']) &&
		isArray(value['steps']) &&
		isArray(value['statuses']) &&
		isRecord(value['wall']) &&
		isFiniteNumber(value['wall']['extraction']) &&
		isFiniteNumber(value['wall']['storage']) &&
		isFiniteNumber(value['wall']['reasoning']) &&
		isFiniteNumber(value['wall']['adaptation'])
	)
}
