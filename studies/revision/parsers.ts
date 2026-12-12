import type { ExtractionDomain, ExtractionNumberScanner } from '../extraction/index.ts'
import type {
	RevisionDraw,
	RevisionExtraction,
	RevisionFinetuneResponse,
	RevisionInferenceResponse,
	RevisionParseResult,
	RevisionWire,
} from './types.ts'
import { isArray, isFiniteNumber, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { REVISION_DRAW_CATEGORIES } from './constants.ts'
import { REVISION_WIRE_CONTRACTS } from './contracts.ts'
import { evaluateRevisionWire, splitRevisionThinkCompletion } from './helpers.ts'
import { isRevisionEntropy, isRevisionMargin } from './validators.ts'

/** Parses raw completion text (with optional `</think>` prefix) into a `RevisionWire` record. */
export function parseRevisionWire(domain: ExtractionDomain, raw: string): RevisionWire | undefined {
	if (!isString(raw)) return undefined
	try {
		const parsed = parseJSON(splitRevisionThinkCompletion(raw).answer)
		return REVISION_WIRE_CONTRACTS[domain].is(parsed) ? parsed : undefined
	} catch {
		return undefined
	}
}

/**
 * Parses and verifies one extracted JSON record against `REVISION_WIRE_CONTRACTS[domain]` and
 * partial-document numeric grounding through `evaluateRevisionWire`.
 */
export function parseRevisionRecord(
	domain: ExtractionDomain,
	raw: string,
	documentText: string,
	scan: ExtractionNumberScanner,
): RevisionParseResult {
	return evaluateRevisionWire(domain, parseRevisionWire(domain, raw), documentText, scan).result
}

/** Parses one per-draw telemetry sample, returning `undefined` when any required numeric field is missing or malformed. */
export function parseRevisionDraw(raw: unknown): RevisionDraw | undefined {
	if (
		!isRecord(raw) ||
		!isFiniteNumber(raw['index']) ||
		!isFiniteNumber(raw['token']) ||
		!isFiniteNumber(raw['rival']) ||
		!isFiniteNumber(raw['margin']) ||
		!isFiniteNumber(raw['entropy']) ||
		!isFiniteNumber(raw['width'])
	) {
		return undefined
	}
	const category = REVISION_DRAW_CATEGORIES.find((entry) => entry === raw['category'])
	if (raw['category'] !== undefined && category === undefined) return undefined
	if (raw['field'] !== undefined && !isString(raw['field'])) return undefined
	return Object.freeze({
		index: raw['index'],
		token: raw['token'],
		rival: raw['rival'],
		margin: raw['margin'],
		entropy: raw['entropy'],
		width: raw['width'],
		...(category === undefined ? {} : { category }),
		...(isString(raw['field']) ? { field: raw['field'] } : {}),
	})
}

/** Parses one browser bridge extraction element, rejecting the legacy `abstain` / `slot` margin cache shape. */
export function parseRevisionExtraction(raw: unknown): RevisionExtraction | undefined {
	if (!isRecord(raw) || !isString(raw['id']) || !isRecord(raw['result'])) return undefined
	const result = raw['result']
	const margin = result['margin']
	const entropy = result['entropy']
	const thought = result['thought']
	if (
		!isRevisionMargin(margin) ||
		!isRevisionEntropy(entropy) ||
		!isString(result['raw']) ||
		!isRecord(thought) ||
		!isFiniteNumber(result['wall'])
	) {
		return undefined
	}
	const rawDraws = result['draws']
	const draws = isArray(rawDraws)
		? rawDraws.flatMap((entry) => {
				const draw = parseRevisionDraw(entry)
				return draw === undefined ? [] : [draw]
			})
		: undefined
	if (
		rawDraws !== undefined &&
		(!isArray(rawDraws) || draws === undefined || draws.length !== rawDraws.length)
	) {
		return undefined
	}
	return Object.freeze({
		id: raw['id'],
		result: Object.freeze({
			raw: result['raw'],
			margin: Object.freeze({
				mean: margin.mean,
				floor: margin.floor,
				...(margin.lead === undefined ? {} : { lead: margin.lead }),
				...(margin.rest === undefined ? {} : { rest: margin.rest }),
				...(margin.semantic === undefined ? {} : { semantic: margin.semantic }),
			}),
			entropy: Object.freeze({
				mean: entropy.mean,
				peak: entropy.peak,
				...(entropy.lead === undefined ? {} : { lead: entropy.lead }),
				...(entropy.rest === undefined ? {} : { rest: entropy.rest }),
				...(entropy.semantic === undefined ? {} : { semantic: entropy.semantic }),
			}),
			thought: Object.freeze({
				tokens: Number(thought['tokens']),
				closed: Boolean(thought['closed']),
				truncated: Boolean(thought['truncated']),
				sample: String(thought['sample'] ?? ''),
			}),
			wall: result['wall'],
			...(draws === undefined ? {} : { draws: Object.freeze(draws) }),
		}),
	})
}

/** Parses a raw browser bridge inference payload, returning `undefined` when it is malformed or carries a legacy margin or entropy shape. */
export function parseRevisionInferenceResponse(
	raw: unknown,
): RevisionInferenceResponse | undefined {
	if (
		!isRecord(raw) ||
		!isString(raw['digest']) ||
		!isFiniteNumber(raw['adaptation']) ||
		!isArray(raw['extractions'])
	) {
		return undefined
	}
	const extractions = raw['extractions'].flatMap((entry) => {
		const extraction = parseRevisionExtraction(entry)
		return extraction === undefined ? [] : [extraction]
	})
	if (extractions.length !== raw['extractions'].length) return undefined
	return Object.freeze({
		digest: raw['digest'],
		...(isString(raw['signature']) ? { signature: raw['signature'] } : {}),
		adaptation: raw['adaptation'],
		extractions: Object.freeze(extractions),
	})
}

/** Parses a raw browser bridge fine-tuning payload, returning `undefined` when it is malformed. */
export function parseRevisionFinetuneResponse(raw: unknown): RevisionFinetuneResponse | undefined {
	if (
		!isRecord(raw) ||
		!isString(raw['digest']) ||
		!isString(raw['dataset']) ||
		!isString(raw['encoded']) ||
		!isFiniteNumber(raw['duration']) ||
		!isRecord(raw['loss']) ||
		!isFiniteNumber(raw['tokens'])
	) {
		return undefined
	}
	return Object.freeze({
		digest: raw['digest'],
		dataset: raw['dataset'],
		encoded: raw['encoded'],
		duration: raw['duration'],
		...(isFiniteNumber(raw['cadence']) ? { cadence: raw['cadence'] } : {}),
		loss: Object.freeze({
			initial: Number(raw['loss']['initial']),
			final: Number(raw['loss']['final']),
			validation: Object.freeze(
				isArray(raw['loss']['validation']) ? raw['loss']['validation'].map(Number) : [],
			),
		}),
		tokens: raw['tokens'],
	})
}
