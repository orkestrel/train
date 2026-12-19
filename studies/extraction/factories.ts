import type {
	AgentCheckHandler,
	FunnelGateInput,
	FunnelGateInterface,
	FunnelVerdict,
	Message,
	ProviderDelta,
	ProviderInterface,
	ProviderRequest,
	ProviderResult,
	ProviderStreamOptions,
} from '@orkestrel/agent'
import type {
	BackboneInterface,
	MaskInterface,
	SchemaDocument,
	TokenizerInterface,
} from '@orkestrel/infer'
import type { LogicalDefinition, ReasonInterface } from '@orkestrel/reason'
import type { StudyDomainSpec } from '../records/types.ts'
import type {
	ExtractionDomain,
	ExtractionNumberScanner,
	ExtractionOpenSchemaField,
	ExtractionRecord,
	ExtractionThinkTelemetry,
	ExtractionTypedGateOptions,
} from './types.ts'
import { buildProviderResult, ProviderAbortError } from '@orkestrel/agent'
import { isBoolean, isRecord, isString } from '@orkestrel/contract'
import { scanGroundedRecord } from '@orkestrel/train'
import {
	compileSchemaGrammar,
	createQwen35Format,
	createSampler,
	createSchemaMask,
	createSpanMask,
} from '@orkestrel/infer'
import { scanNumbers } from '@orkestrel/interpret'
import { createLogicalReasoner, createReason } from '@orkestrel/reason'
import { buildStudyDomainSpecs } from '../records/helpers.ts'
import {
	EXTRACTION_DOMAIN_SPECS,
	EXTRACTION_DOMAINS,
	EXTRACTION_MASK_CACHE_LIMIT,
	EXTRACTION_TYPED_SPAN_LIMIT,
} from './constants.ts'
import {
	analyzeExtractionCheckLine,
	buildExtractionOpenSchemaCacheKey,
	evaluateExtractionOpenTypedGate,
	extractExtractionGroundedNumbers,
	parseExtractionFirstJsonObject,
	parseExtractionOpenSchemaFields,
	readOrStoreBoundedCache,
	resolveExtractionNewlineTokenId,
	resolveExtractionPromptDomain,
	resolveExtractionTokenizerMaskCache,
	resolveExtractionUserPromptText,
	scanExtractionClosedDocumentIntegrity,
} from './helpers.ts'

const extractionOpenMaskCaches = new WeakMap<TokenizerInterface, Map<string, MaskInterface>>()
const extractionClosedMaskCaches = new WeakMap<TokenizerInterface, Map<string, MaskInterface>>()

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
		const checked = scanGroundedRecord({
			candidate: value,
			source: grounded,
			fields: meta.numericFields,
		})
		if (checked.valid) return true
		return checked.faults.map((fault) => {
			if (fault.reason === 'nonnull') {
				return `Field "${fault.field}" must be null when abstain=true; received ${String(value[fault.field])}.`
			}
			if (fault.reason === 'nonfinite') {
				return `Field "${fault.field}" must be a finite number when abstain=false.`
			}
			return `Ungrounded numeric value ${String(fault.value)} for field "${fault.field}" absent from utterance.`
		})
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
	const maskCache = new Map<string, MaskInterface>()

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
					: readOrStoreBoundedCache(
							maskCache,
							JSON.stringify(schema),
							EXTRACTION_MASK_CACHE_LIMIT,
							() =>
								createSpanMask({
									inner: createSchemaMask({
										grammar: compileSchemaGrammar(schema),
										tokenizer: backbone.tokenizer,
										vocabulary: backbone.architecture.vocabulary,
									}),
									open: openThink,
									limit: thinkLimit,
								}),
						)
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

/** Builds a JSON Schema document constraining open-schema typed commits and abstentions. */
export function createExtractionOpenSchemaDocument(
	fields: readonly ExtractionOpenSchemaField[],
): SchemaDocument {
	const commitProperties: Record<string, SchemaDocument> = {
		abstain: { const: false },
	}
	const commitRequired: string[] = ['abstain']
	for (const field of fields) {
		commitRequired.push(field.name)
		if (field.kind === 'number') {
			commitProperties[field.name] = { type: 'number' }
		} else if (field.kind === 'boolean') {
			commitProperties[field.name] = { type: 'boolean' }
		} else {
			commitProperties[field.name] = { enum: [...(field.enumValues ?? [])] }
		}
	}
	return {
		oneOf: [
			{
				type: 'object',
				properties: {
					abstain: { const: true },
					reason: { const: 'conflict' },
				},
				required: ['abstain', 'reason'],
				additionalProperties: false,
			},
			{
				type: 'object',
				properties: commitProperties,
				required: commitRequired,
				additionalProperties: false,
			},
		],
	}
}

/** Builds a JSON Schema document constraining closed 5-domain extraction commits and abstentions. */
export function createExtractionClosedSchemaDocument(domain: ExtractionDomain): SchemaDocument {
	const spec = EXTRACTION_DOMAIN_SPECS[domain]
	const abstainProps: Record<string, SchemaDocument> = {
		abstain: { const: true },
		serial: { type: 'null' },
		reference: { type: 'null' },
	}
	const commitProps: Record<string, SchemaDocument> = {
		abstain: { const: false },
		serial: { type: 'number' },
		reference: { type: 'number' },
	}
	const requiredKeys: string[] = ['abstain', 'serial', 'reference']
	for (const nf of spec.numericFields) {
		requiredKeys.push(nf)
		abstainProps[nf] = { type: 'null' }
		commitProps[nf] = { type: 'number' }
	}
	if (spec.enumField !== undefined) {
		requiredKeys.push(spec.enumField.field)
		abstainProps[spec.enumField.field] = { type: 'null' }
		commitProps[spec.enumField.field] = { enum: [...spec.enumField.values] }
	}
	requiredKeys.push(spec.booleanField.field)
	abstainProps[spec.booleanField.field] = { type: 'null' }
	commitProps[spec.booleanField.field] = { type: 'boolean' }

	return {
		oneOf: [
			{
				type: 'object',
				properties: abstainProps,
				required: requiredKeys,
				additionalProperties: false,
			},
			{
				type: 'object',
				properties: commitProps,
				required: requiredKeys,
				additionalProperties: false,
			},
		],
	}
}

/** Creates a `SpanMask`-bounded `SchemaMask` for open-schema prompts starting on `Check:` newline. */
export function createExtractionOpenSchemaMask(
	fields: readonly ExtractionOpenSchemaField[],
	tokenizer: TokenizerInterface,
	limit = EXTRACTION_TYPED_SPAN_LIMIT,
): MaskInterface {
	const cache = resolveExtractionTokenizerMaskCache(extractionOpenMaskCaches, tokenizer)
	const key = buildExtractionOpenSchemaCacheKey(fields, limit)
	return readOrStoreBoundedCache(cache, key, EXTRACTION_MASK_CACHE_LIMIT, () => {
		const grammar = compileSchemaGrammar(createExtractionOpenSchemaDocument(fields))
		const inner = createSchemaMask({ grammar, tokenizer })
		const nlId = resolveExtractionNewlineTokenId(tokenizer)
		return createSpanMask({ inner, open: [nlId], limit })
	})
}

/** Creates a `SpanMask`-bounded `SchemaMask` for closed 5-domain extraction prompts. */
export function createExtractionClosedSchemaMask(
	domain: ExtractionDomain,
	tokenizer: TokenizerInterface,
	limit = EXTRACTION_TYPED_SPAN_LIMIT,
): MaskInterface {
	const cache = resolveExtractionTokenizerMaskCache(extractionClosedMaskCaches, tokenizer)
	const key = `${domain}:${String(limit)}`
	return readOrStoreBoundedCache(cache, key, EXTRACTION_MASK_CACHE_LIMIT, () => {
		const grammar = compileSchemaGrammar(createExtractionClosedSchemaDocument(domain))
		const inner = createSchemaMask({ grammar, tokenizer })
		const nlId = resolveExtractionNewlineTokenId(tokenizer)
		return createSpanMask({ inner, open: [nlId], limit })
	})
}

/**
 * Creates a `@orkestrel/agent` `FunnelGateInterface` enforcing open- and closed-domain
 * typed grounding checks across multi-stage escalation (`accept` on grounded commit,
 * `conflict` on terminal or confirmed abstention, `refuse` on upstream uncertainty/faults).
 */
export function createExtractionTypedGate(
	options?: ExtractionTypedGateOptions,
): FunnelGateInterface {
	const terminalStage = options?.terminalAbstainStage ?? 0
	return {
		async check(input: FunnelGateInput, signal: AbortSignal): Promise<FunnelVerdict> {
			void signal
			const promptText = resolveExtractionUserPromptText(input.request.messages)
			const fields = parseExtractionOpenSchemaFields(promptText)
			if (fields.length > 0) {
				const outcome = evaluateExtractionOpenTypedGate(promptText, input.result.content)
				if (outcome.modelAbstained && outcome.parsed !== undefined) {
					const confirmed =
						input.stage >= terminalStage ||
						outcome.integrity.hasConflict ||
						(options?.confirmConflict !== undefined &&
							options.confirmConflict(promptText, outcome.parsed))
					return confirmed
						? { verdict: 'conflict', content: input.result.content }
						: { verdict: 'refuse', findings: ['uncorroborated_abstain'] }
				}
				if (!outcome.refusedByGate) return { verdict: 'accept' }
				return { verdict: 'refuse', findings: outcome.refusalReasons }
			}

			const parsed = parseExtractionFirstJsonObject(input.result.content)
			if (parsed === undefined || !isBoolean(parsed['abstain'])) {
				return { verdict: 'refuse', findings: ['invalid_json'] }
			}
			const domain = resolveExtractionPromptDomain(promptText, options?.domain)
			const docs = options?.documents ?? [promptText]
			if (parsed['abstain']) {
				const closedConflict =
					domain === undefined
						? false
						: scanExtractionClosedDocumentIntegrity(docs, domain).hasConflict
				const confirmed =
					input.stage >= terminalStage ||
					closedConflict ||
					(options?.confirmConflict !== undefined && options.confirmConflict(promptText, parsed))
				return confirmed
					? { verdict: 'conflict', content: input.result.content }
					: { verdict: 'refuse', findings: ['uncorroborated_abstain'] }
			}
			if (domain === undefined) {
				return { verdict: 'refuse', findings: ['schema_shape'] }
			}
			const spec = EXTRACTION_DOMAIN_SPECS[domain]
			const schemaKeys = new Set<string>([
				'serial',
				'reference',
				...spec.numericFields,
				...(spec.enumField !== undefined ? [spec.enumField.field] : []),
				spec.booleanField.field,
			])
			const checkAnalysis = analyzeExtractionCheckLine(input.result.content, schemaKeys, parsed)
			const grounded = extractExtractionGroundedNumbers(promptText, scanNumbers)
			const numericCheck = scanGroundedRecord({
				candidate: parsed,
				source: grounded,
				fields: spec.numericFields,
			})
			const closedIntegrity = scanExtractionClosedDocumentIntegrity(docs, domain, parsed)
			const findings: string[] = []
			if (!numericCheck.valid) findings.push('ungrounded_number')
			if (spec.enumField !== undefined) {
				const ev = parsed[spec.enumField.field]
				if (!isString(ev) || !spec.enumField.values.includes(ev)) findings.push('schema_shape')
			}
			if (!isBoolean(parsed[spec.booleanField.field])) findings.push('schema_shape')
			if (closedIntegrity.hasConflict) findings.push('doc_conflict')
			if (closedIntegrity.hasMismatch) findings.push('doc_mismatch')
			if (checkAnalysis.hasSafetyContradiction) findings.push('check_contradiction')
			return findings.length === 0 ? { verdict: 'accept' } : { verdict: 'refuse', findings }
		},
	}
}
