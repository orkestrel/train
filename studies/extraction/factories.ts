import type {
	AgentCheckHandler,
	Message,
	ProviderDelta,
	ProviderInterface,
	ProviderRequest,
	ProviderResult,
	ProviderStreamOptions,
} from '@orkestrel/agent'
import type { BackboneInterface } from '@orkestrel/infer'
import type { LogicalDefinition, ReasonInterface } from '@orkestrel/reason'
import type { StudyDomainSpec } from '../records/types.ts'
import type {
	ExtractionDomain,
	ExtractionNumberScanner,
	ExtractionRecord,
	ExtractionThinkTelemetry,
} from './types.ts'
import { buildProviderResult, ProviderAbortError } from '@orkestrel/agent'
import { isFiniteNumber, isRecord } from '@orkestrel/contract'
import {
	compileSchemaGrammar,
	createQwen35Format,
	createSampler,
	createSchemaMask,
	createSpanMask,
} from '@orkestrel/infer'
import { createLogicalReasoner, createReason } from '@orkestrel/reason'
import { buildStudyDomainSpecs } from '../records/helpers.ts'
import { EXTRACTION_DOMAIN_SPECS, EXTRACTION_DOMAINS } from './constants.ts'
import { extractExtractionGroundedNumbers } from './helpers.ts'

/** Creates the `@orkestrel/reason` engine and logical definitions for all five domains. */
export function createExtractionReasonBundle(): {
	readonly reason: ReasonInterface
	readonly definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>
	readonly specsByDomain: ReadonlyMap<ExtractionDomain, StudyDomainSpec>
} {
	const specs = buildStudyDomainSpecs()
	const specsByDomain = new Map<ExtractionDomain, StudyDomainSpec>()
	const definitions = new Map<ExtractionDomain, LogicalDefinition>()
	for (const domain of EXTRACTION_DOMAINS) {
		const spec = specs.find((entry) => entry.domain === domain)
		if (spec === undefined) {
			throw new Error(`Missing domain spec for ${domain} in buildStudyDomainSpecs().`)
		}
		specsByDomain.set(domain, spec)
		definitions.set(domain, spec.definition)
	}
	const reason = createReason({ reasoners: [createLogicalReasoner()] })
	return { reason, definitions, specsByDomain }
}

/**
 * Creates the unlabeled source-evidence `AgentCheckHandler` enforcing `abstain === true => null`
 * and `abstain === false => utterance-grounded finite numbers`.
 */
export function createExtractionGroundingCheck(
	domain: ExtractionDomain,
	utteranceText: string,
	scanTextNumbers: ExtractionNumberScanner,
): AgentCheckHandler<ExtractionRecord> {
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const grounded = extractExtractionGroundedNumbers(utteranceText, scanTextNumbers)
	return (value) => {
		if (!isRecord(value)) return ['Extracted output must be an object.']
		const faults: string[] = []
		if (value['abstain'] === true) {
			for (const field of meta.numericFields) {
				if (value[field] !== null) {
					faults.push(
						`Field "${field}" must be null when abstain=true; received ${String(value[field])}.`,
					)
				}
			}
			return faults.length === 0 ? true : faults
		}
		for (const field of meta.numericFields) {
			const rawVal = value[field]
			if (!isFiniteNumber(rawVal)) {
				faults.push(`Field "${field}" must be a finite number when abstain=false.`)
				continue
			}
			const matched = grounded.some((num) => Math.abs(num - rawVal) < 1e-6)
			if (!matched) {
				faults.push(
					`Ungrounded numeric value ${String(rawVal)} for field "${field}" absent from utterance.`,
				)
			}
		}
		return faults.length === 0 ? true : faults
	}
}

/** Creates a scripted single-reply `ProviderInterface` for offline control verification. */
export function createExtractionScriptedProvider(id: string, reply: string): ProviderInterface {
	return {
		id,
		name: id,
		model: `scripted:${id}`,
		replay: 'none',
		async generate(): Promise<ProviderResult> {
			return { content: reply }
		},
		async *stream() {
			yield { channel: 'content', text: reply }
			return { content: reply }
		},
	}
}

/** Creates a greedy `SpanMask` think-bounded provider backed by `backbone` and `telemetry`. */
export function createExtractionBoundedThinkProvider(
	backbone: BackboneInterface,
	generationLimit: number,
	thinkLimit: number,
	telemetry: ExtractionThinkTelemetry,
): ProviderInterface {
	const format = createQwen35Format()
	const emptyPrefix = backbone.tokenizer.encode('').length
	const openThink = backbone.tokenizer.encode('</think>').slice(emptyPrefix)

	return {
		id: 'extraction-bounded-spanmask-think',
		name: 'extraction-bounded-spanmask-think',
		model: `infer:${backbone.digest}`,
		replay: 'none',
		async generate(
			messages: readonly Message[],
			signal: AbortSignal,
			tools?: ProviderRequest['tools'],
			options?: ProviderStreamOptions,
		): Promise<ProviderResult> {
			const generator = this.stream(messages, signal, tools, options)
			for (;;) {
				const step = await generator.next()
				if (step.done === true) return step.value
			}
		},
		async *stream(
			messages: readonly Message[],
			signal: AbortSignal,
			_tools?: ProviderRequest['tools'],
			options?: ProviderStreamOptions,
		): AsyncGenerator<ProviderDelta, ProviderResult> {
			if (signal.aborted) throw new ProviderAbortError({ content: '' })
			const rendered = format.render(messages, { think: true })
			const promptIds = backbone.tokenizer.encode(rendered)
			const parser = format.parse(messages, { think: true })
			const schema = options?.schema
			const mask =
				schema === undefined
					? undefined
					: createSpanMask({
							inner: createSchemaMask({
								grammar: compileSchemaGrammar(schema),
								tokenizer: backbone.tokenizer,
								vocabulary: backbone.architecture.vocabulary,
							}),
							open: openThink,
							limit: thinkLimit,
						})
			const decoder = new TextDecoder()
			const streamState = {
				completion: 0,
				rawSoFar: '',
				closedThink: false,
				measuredThinkTokens: 0,
			}
			const generation = backbone.generate(
				promptIds,
				{
					sampler: createSampler({ temperature: 0 }),
					...(mask === undefined ? {} : { mask }),
					limit: generationLimit,
				},
				signal,
			)
			for (;;) {
				const step = await generation.next()
				if (step.done !== true) {
					streamState.completion += 1
					const chunk = decoder.decode(backbone.tokenizer.bytes(step.value), { stream: true })
					streamState.rawSoFar += chunk
					if (!streamState.closedThink && streamState.rawSoFar.includes('</think>')) {
						streamState.closedThink = true
						streamState.measuredThinkTokens = Math.max(0, streamState.completion - openThink.length)
					}
					if (chunk.length > 0) yield* parser.read(chunk)
				} else {
					const tail = decoder.decode()
					streamState.rawSoFar += tail
					if (!streamState.closedThink && streamState.rawSoFar.includes('</think>')) {
						streamState.closedThink = true
						streamState.measuredThinkTokens = Math.max(0, streamState.completion - openThink.length)
					} else if (!streamState.closedThink) {
						streamState.measuredThinkTokens = streamState.completion
					}
					if (tail.length > 0) yield* parser.read(tail)
					yield* parser.stop()
					const truncated =
						step.value.reason === 'limit' || step.value.reason === 'context' ? true : undefined
					telemetry.thinking = parser.result.thinking
					telemetry.thinkTokens = streamState.measuredThinkTokens
					telemetry.hitThinkLimit =
						!streamState.closedThink || streamState.measuredThinkTokens >= thinkLimit
					telemetry.truncated = truncated === true
					return buildProviderResult(
						parser.result.content,
						parser.result.thinking,
						parser.result.calls,
						{
							prompt: promptIds.length,
							completion: streamState.completion + (step.value.reason === 'end' ? 1 : 0),
							total:
								promptIds.length + streamState.completion + (step.value.reason === 'end' ? 1 : 0),
						},
						truncated,
					)
				}
			}
		},
	}
}
