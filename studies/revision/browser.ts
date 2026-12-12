import type { BackboneInterface, SchemaMaskInterface, TokenizerInterface } from '@orkestrel/infer'
import type { ExtractionDomain } from '../extraction/types.ts'
import type {
	RevisionBrowserBridgeInterface,
	RevisionDraw,
	RevisionExtraction,
	RevisionFinetuneRequest,
	RevisionFinetuneResponse,
	RevisionInferenceRequest,
	RevisionBackboneCache,
	RevisionInferenceResponse,
	RevisionModelCache,
} from './types.ts'
import { isRecord, isString } from '@orkestrel/contract'
import {
	Adapter,
	compileSchemaGrammar,
	computeWeightLayout,
	createBackbone,
	createGraphicsBackward,
	createGraphicsForward,
	createHTTPSource,
	createQwen35Format,
	createSampler,
	createSchemaMask,
	createSerialExecutor,
	createSpanMask,
	createTokenizer,
	digestBytes,
	MEMORY_PAGE,
	MemorySource,
	readAdapter,
	readArchitecture,
	readGGUFHeader,
	writeWeights,
} from '@orkestrel/infer'
import { THINK_CLOSE } from '@orkestrel/agent'
import { admitFinetuneRows, Finetuner } from '@orkestrel/train'
import { EXTRACTION_DOMAINS } from '../extraction/constants.ts'
import {
	REVISION_BRIDGE_KEY,
	REVISION_BRIDGE_READY_KEY,
	REVISION_PREFIX_SNAPSHOTS,
} from './constants.ts'
import { REVISION_WIRE_CONTRACTS } from './contracts.ts'
import { createRevisionSampler } from './factories.ts'
import {
	alignRevisionDecisionDraws,
	classifyRevisionDraw,
	computeRevisionPrefixBoundary,
	splitRevisionThinkCompletion,
} from './helpers.ts'

const REVISION_MODEL_CACHE_STATE: { entry: RevisionModelCache | undefined } = {
	entry: undefined,
}

const REVISION_BACKBONE_CACHE_STATE: { entry: RevisionBackboneCache | undefined } = {
	entry: undefined,
}

/** Encodes binary GGUF bytes into base64 for transfer over the Playwright bridge. */
export function encodeRevisionBase64(bytes: Uint8Array): string {
	const chunkSize = 0x8000
	const parts: string[] = []
	for (let i = 0; i < bytes.byteLength; i += chunkSize) {
		const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.byteLength))
		parts.push(String.fromCharCode(...slice))
	}
	return btoa(parts.join(''))
}

/** Rounds a millisecond timing measurement to two decimal places. */
export function roundRevisionDuration(value: number): number {
	return Math.round(value * 100) / 100
}

/** Compiles one `SchemaMask` per extraction domain from its wire contract schema. */
export function buildRevisionSchemaMasks(
	tokenizer: TokenizerInterface,
	vocabulary: number,
): ReadonlyMap<ExtractionDomain, SchemaMaskInterface> {
	const masks = new Map<ExtractionDomain, SchemaMaskInterface>()
	for (const domain of EXTRACTION_DOMAINS) {
		masks.set(
			domain,
			createSchemaMask({
				grammar: compileSchemaGrammar(REVISION_WIRE_CONTRACTS[domain].schema),
				tokenizer,
				vocabulary,
			}),
		)
	}
	return masks
}

/** Returns the cached domain `SchemaMask` when `cached` is true and present, otherwise compiles a fresh one. */
export function resolveRevisionSchemaMask(
	entry: RevisionModelCache,
	domain: ExtractionDomain,
	cached: boolean,
): SchemaMaskInterface {
	if (cached) {
		const existing = entry.masks.get(domain)
		if (existing !== undefined) return existing
	}
	return createSchemaMask({
		grammar: compileSchemaGrammar(REVISION_WIRE_CONTRACTS[domain].schema),
		tokenizer: entry.tokenizer,
		vocabulary: entry.architecture.vocabulary,
	})
}

/** Returns the cached domain `SchemaMask` for `backbone` when `cached` is true and present, otherwise compiles a fresh one. */
export function resolveRevisionBackboneMask(
	backbone: BackboneInterface,
	domain: ExtractionDomain,
	cached: boolean,
): SchemaMaskInterface {
	const entry = REVISION_BACKBONE_CACHE_STATE.entry
	if (cached && entry?.backbone === backbone) {
		const existing = entry.masks.get(domain)
		if (existing !== undefined) return existing
	}
	return createSchemaMask({
		grammar: compileSchemaGrammar(REVISION_WIRE_CONTRACTS[domain].schema),
		tokenizer: backbone.tokenizer,
		vocabulary: backbone.architecture.vocabulary,
	})
}

/** Releases every active WebGPU forward backbone held inside the browser module caches. */
export async function releaseRevisionBackbone(): Promise<void> {
	const resident = REVISION_BACKBONE_CACHE_STATE.entry
	REVISION_BACKBONE_CACHE_STATE.entry = undefined
	if (resident !== undefined) {
		await resident.backbone.destroy()
	}
	const current = REVISION_MODEL_CACHE_STATE.entry
	if (current?.backbone !== undefined) {
		const active = current.backbone
		REVISION_MODEL_CACHE_STATE.entry = {
			url: current.url,
			bytes: current.bytes,
			digest: current.digest,
			architecture: current.architecture,
			tokenizer: current.tokenizer,
			weights: current.weights,
			memory: current.memory,
			limit: current.limit,
			masks: new Map(),
		}
		await active.destroy()
	}
}

/** Fetches and prepares weights, layout, and tokenizer once per model URL and context ceiling. */
export async function ensureRevisionModel(url: string, limit: number): Promise<RevisionModelCache> {
	const existing = REVISION_MODEL_CACHE_STATE.entry
	if (existing !== undefined && existing.url === url && existing.limit >= limit) {
		return existing
	}
	await releaseRevisionBackbone()
	const response = await fetch(url)
	const bytes = new Uint8Array(await response.arrayBuffer())
	const digest = await digestBytes(bytes)
	const header = readGGUFHeader(bytes)
	const architecture = readArchitecture(header.metadata)
	const tokenizer = createTokenizer(header.metadata)
	const weights = computeWeightLayout(architecture, limit, header.tensors)
	const pages = Math.ceil(weights.length / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	writeWeights(memory, bytes, header, weights)
	const loaded: RevisionModelCache = {
		url,
		bytes,
		digest,
		architecture,
		tokenizer,
		weights,
		memory,
		limit,
		masks: new Map(),
	}
	REVISION_MODEL_CACHE_STATE.entry = loaded
	return loaded
}

/** Ensures an active WebGPU forward backbone streams from `url` by range reads, never buffering the full file. */
export async function ensureRevisionBackbone(
	url: string,
	limit: number,
): Promise<BackboneInterface> {
	const existing = REVISION_BACKBONE_CACHE_STATE.entry
	if (existing !== undefined && existing.url === url && existing.limit >= limit) {
		return existing.backbone
	}
	await releaseRevisionBackbone()
	const backbone = await createBackbone(await createHTTPSource(url), {
		executor: createSerialExecutor(),
		forward: (opts, signal) =>
			createGraphicsForward({ ...opts, request: { powerPreference: 'high-performance' } }, signal),
		strict: false,
		limit,
		prefixes: REVISION_PREFIX_SNAPSHOTS,
	})
	REVISION_BACKBONE_CACHE_STATE.entry = {
		url,
		limit,
		backbone,
		masks: buildRevisionSchemaMasks(backbone.tokenizer, backbone.architecture.vocabulary),
	}
	return backbone
}

/** Executes real WebGPU LoRA fine-tuning in Chromium and returns GGUF adapter bytes and loss metrics. */
export async function executeRevisionFineTune(
	request: RevisionFinetuneRequest,
): Promise<RevisionFinetuneResponse> {
	const limit = request.loop.limit ?? 1024
	const entry = await ensureRevisionModel(request.model, limit)
	await releaseRevisionBackbone()
	const longest = request.rows.reduce((best, row) => {
		const promptText = row.prompt ?? ''
		const promptLen = entry.tokenizer.encode(promptText).length
		const completionLen = entry.tokenizer.encode(row.completion).length
		return Math.max(best, promptLen + completionLen)
	}, 0)

	const backward = await createGraphicsBackward({
		context: {
			memory: entry.memory,
			strict: false,
			architecture: entry.architecture,
			limit,
		},
		weights: entry.weights,
		base: entry.digest,
		request: { powerPreference: 'high-performance' },
	})

	try {
		const stepStats = { total: 0, count: 0 }
		const startedAt = performance.now()
		const finetuner = new Finetuner({
			mode: 'adapter',
			backward,
			tokenizer: entry.tokenizer,
			architecture: entry.architecture,
			base: entry.digest,
			rows: request.rows,
			adapter: request.adapter,
			optimizer: request.optimizer,
			loop: request.loop,
		})
		finetuner.emitter.on('metric', (name: string, value: number) => {
			if (name === 'step' && Number.isFinite(value)) {
				stepStats.total += value
				stepStats.count += 1
			}
		})
		const result = await finetuner.execute()
		const duration = Math.round(performance.now() - startedAt)
		const firstEntry = result.history[0]
		const lastEntry = result.history[result.history.length - 1]
		const cadence =
			stepStats.count > 0
				? Math.round((stepStats.total / stepStats.count) * 1000) / 1000
				: undefined
		const validationStats = { lossWeighted: 0, tokens: 0 }
		if (request.validation !== undefined && request.validation.length > 0) {
			try {
				const valSpans = admitFinetuneRows(request.validation, entry.tokenizer, limit)
				await backward.zero()
				for (const span of valSpans) {
					const reading = await backward.accumulate(span)
					validationStats.lossWeighted += reading.loss * reading.count
					validationStats.tokens += reading.count
				}
				await backward.zero()
			} catch (error) {
				// Preserve trained adapter bytes even if held-out validation accumulation fails.
				console.error('[revision-val] post-training validation failed:', error)
			}
		}
		const heldValidation =
			validationStats.tokens > 0
				? [
						Math.round((validationStats.lossWeighted / validationStats.tokens) * 1_000_000) /
							1_000_000,
					]
				: []
		return {
			digest: entry.digest,
			dataset: result.dataset,
			encoded: encodeRevisionBase64(result.bytes),
			duration,
			...(cadence === undefined ? {} : { cadence }),
			loss: {
				initial: firstEntry !== undefined ? firstEntry.loss : 0,
				final: lastEntry !== undefined ? lastEntry.loss : 0,
				validation: heldValidation,
			},
			tokens: longest,
		}
	} finally {
		await backward.destroy()
	}
}

/** Executes direct or bounded-think constrained WebGPU generation with `RevisionSampler` telemetry. */
export async function executeRevisionInferenceBatch(
	request: RevisionInferenceRequest,
): Promise<RevisionInferenceResponse> {
	const backbone = await ensureRevisionBackbone(request.model, request.budget.context)
	const adaptStart = performance.now()
	if (isString(request.adapter) && request.adapter.length > 0) {
		const adapterResp = await fetch(request.adapter)
		const adapterBuf = new Uint8Array(await adapterResp.arrayBuffer())
		const adapter = new Adapter(await readAdapter(new MemorySource(adapterBuf)))
		await backbone.adapt?.(adapter)
	} else {
		await backbone.adapt?.(undefined)
	}
	const adaptation = roundRevisionDuration(performance.now() - adaptStart)

	const firstTask = request.tasks[0]
	if (firstTask !== undefined) {
		const warmIds = backbone.tokenizer.encode(firstTask.prompt)
		for await (const tok of backbone.generate(warmIds, { limit: 4 })) {
			void tok
		}
	}

	const format = createQwen35Format()
	const emptyPrefix = backbone.tokenizer.encode('').length
	const openThink = backbone.tokenizer.encode(THINK_CLOSE).slice(emptyPrefix)
	const endSet = new Set(backbone.tokenizer.ends)
	const useThink = request.mode === 'think'
	const extractions: RevisionExtraction[] = []
	const cached = request.cached === true

	for (const task of request.tasks) {
		const messages = [{ id: task.id, role: 'user' as const, content: task.prompt }]
		const rendered = format.render(messages, { think: useThink })
		const promptIds = backbone.tokenizer.encode(rendered)
		const parser = format.parse(messages, { think: useThink })
		const schemaMask = resolveRevisionBackboneMask(backbone, task.domain, cached)
		const prefix = cached
			? computeRevisionPrefixBoundary(rendered, promptIds, backbone.tokenizer)
			: 0
		const mask = useThink
			? createSpanMask({
					inner: schemaMask,
					open: openThink,
					limit: request.budget.thought,
				})
			: schemaMask
		const sampler = createRevisionSampler(createSampler({ temperature: 0 }))
		const decoder = new TextDecoder()
		const rivalDecoder = new TextDecoder()
		const classifiedDraws: RevisionDraw[] = []
		const streamState = {
			completion: 0,
			rawSoFar: '',
			answerSoFar: '',
			closedThink: false,
			closeOffset: 0,
			thinkTokens: 0,
			truncated: false,
		}
		const startedAt = performance.now()
		const generation = backbone.generate(
			promptIds,
			{
				sampler,
				mask,
				limit: request.budget.completion,
				...(prefix > 0 ? { prefix } : {}),
			},
			new AbortController().signal,
		)
		try {
			for (;;) {
				const step = await generation.next()
				if (step.done !== true) {
					streamState.completion += 1
					const chunk = decoder.decode(backbone.tokenizer.bytes(step.value), { stream: true })
					const answerBefore = streamState.answerSoFar
					const wasClosed = streamState.closedThink
					const sampled = sampler.draws
					for (const draw of sampled.slice(classifiedDraws.length)) {
						const classified = classifyRevisionDraw(
							task.domain,
							answerBefore,
							chunk,
							rivalDecoder.decode(backbone.tokenizer.bytes(draw.rival)),
							draw.token,
							endSet,
						)
						classifiedDraws.push({
							...draw,
							category: classified.category,
							...(classified.field === undefined ? {} : { field: classified.field }),
						})
					}
					streamState.rawSoFar += chunk
					if (!streamState.closedThink && streamState.rawSoFar.includes(THINK_CLOSE)) {
						streamState.closedThink = true
						streamState.closeOffset = sampler.draws.length
						streamState.thinkTokens = Math.max(0, streamState.completion - openThink.length)
					}
					if (!useThink || wasClosed) {
						streamState.answerSoFar += chunk
					} else if (streamState.closedThink) {
						streamState.answerSoFar = splitRevisionThinkCompletion(streamState.rawSoFar).answer
					}
					if (chunk.length > 0) parser.read(chunk)
				} else {
					const tail = decoder.decode()
					streamState.rawSoFar += tail
					if (!streamState.closedThink && streamState.rawSoFar.includes(THINK_CLOSE)) {
						streamState.closedThink = true
						streamState.closeOffset = sampler.draws.length
						streamState.thinkTokens = Math.max(0, streamState.completion - openThink.length)
					} else if (!streamState.closedThink) {
						streamState.thinkTokens = streamState.completion
					}
					if (tail.length > 0) parser.read(tail)
					parser.stop()
					streamState.truncated = step.value.reason === 'limit' || step.value.reason === 'context'
					break
				}
			}
		} catch (error) {
			const diag = isRecord(error) && isString(error['message']) ? error['message'] : String(error)
			streamState.rawSoFar += diag
		}

		const wall = roundRevisionDuration(performance.now() - startedAt)
		const aligned = alignRevisionDecisionDraws(
			classifiedDraws,
			useThink
				? streamState.closedThink
					? { offset: streamState.closeOffset, ends: endSet }
					: { closed: true, ends: endSet }
				: { offset: 0, ends: endSet },
		)
		const thinking = parser.result.thinking
		const raw = parser.result.content.trim()
		extractions.push({
			id: task.id,
			result: {
				raw,
				margin: aligned.margin,
				entropy: aligned.entropy,
				thought: {
					tokens: useThink ? streamState.thinkTokens : 0,
					closed: useThink ? streamState.closedThink : false,
					truncated: streamState.truncated,
					sample: thinking.slice(0, 1024),
				},
				wall,
				draws: aligned.draws,
			},
		})
	}

	await backbone.adapt?.(undefined)
	return {
		digest: backbone.digest,
		adaptation,
		extractions,
	}
}

const REVISION_BRIDGE: RevisionBrowserBridgeInterface = {
	finetune: executeRevisionFineTune,
	evaluate: executeRevisionInferenceBatch,
	clear: releaseRevisionBackbone,
}

Reflect.set(globalThis, REVISION_BRIDGE_KEY, REVISION_BRIDGE)
Reflect.set(globalThis, REVISION_BRIDGE_READY_KEY, true)
