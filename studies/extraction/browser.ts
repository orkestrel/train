import type { ProviderInterface } from '@orkestrel/agent'
import type { BackboneInterface } from '@orkestrel/infer'
import type {
	ExtractionBrowserBridge,
	ExtractionFineTuneRequest,
	ExtractionFineTuneResponse,
	ExtractionInferenceItem,
	ExtractionInferenceRequest,
	ExtractionInferenceResponse,
	ExtractionModelCache,
	ExtractionParaphraseItem,
	ExtractionParaphraseRequest,
	ExtractionParaphraseResponse,
	ExtractionRecord,
	ExtractionThinkTelemetry,
} from './types.ts'
import { createAgent, createConversation, isAgentError } from '@orkestrel/agent'
import { isRecord, isString } from '@orkestrel/contract'
import {
	Adapter,
	computeWeightLayout,
	createBackbone,
	createGraphicsBackward,
	createGraphicsForward,
	createQwen35Format,
	createSerialExecutor,
	createTokenizer,
	digestBytes,
	InferProvider,
	MEMORY_PAGE,
	MemorySource,
	readAdapter,
	readArchitecture,
	readGGUFHeader,
	writeWeights,
} from '@orkestrel/infer'
import { scanNumbers } from '@orkestrel/interpret'
import { Finetuner } from '@orkestrel/train'
import {
	EXTRACTION_BRIDGE_KEY,
	EXTRACTION_BRIDGE_READY_KEY,
	EXTRACTION_CONTRACTS,
} from './constants.ts'
import {
	createExtractionBoundedThinkProvider,
	createExtractionGroundingCheck,
} from './factories.ts'
import { buildExtractionPrompt } from './helpers.ts'

const EXTRACTION_MODEL_CACHE_STATE: { entry: ExtractionModelCache | undefined } = {
	entry: undefined,
}

/** Encodes a `Uint8Array` into base64 for transfer across the browser harness bridge. */
export function encodeExtractionBase64(bytes: Uint8Array): string {
	const chunkSize = 0x8000
	const parts: string[] = []
	for (let i = 0; i < bytes.byteLength; i += chunkSize) {
		const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.byteLength))
		parts.push(String.fromCharCode(...slice))
	}
	return btoa(parts.join(''))
}

/** Rounds a millisecond timing reading to two decimal places. */
export function roundExtractionDuration(value: number): number {
	return Math.round(value * 100) / 100
}

/** Formats an agent, provider, or native exception into a diagnostic string. */
export function formatExtractionFault(error: unknown): string {
	if (isAgentError(error)) {
		const faults = isRecord(error.context) ? error.context['faults'] : undefined
		if (faults !== undefined) {
			return `${error.code}: ${error.message} :: ${JSON.stringify(faults)}`
		}
		return `${error.code}: ${error.message}`
	}
	if (error instanceof Error) {
		return error.message
	}
	return String(error)
}

/** Releases the active forward WebGPU backbone held in the browser cache. */
export async function releaseExtractionBackbone(): Promise<void> {
	const current = EXTRACTION_MODEL_CACHE_STATE.entry
	if (current?.backbone !== undefined) {
		const backbone = current.backbone
		current.backbone = undefined
		await backbone.destroy()
	}
}

/** Fetches, digests, and initializes weight layout and tokenizer for a model URL and context ceiling. */
export async function ensureExtractionModel(
	url: string,
	limit: number,
): Promise<ExtractionModelCache> {
	const existing = EXTRACTION_MODEL_CACHE_STATE.entry
	if (existing !== undefined && existing.url === url && existing.limit >= limit) {
		return existing
	}
	await releaseExtractionBackbone()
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
	const loaded: ExtractionModelCache = {
		url,
		bytes,
		digest,
		architecture,
		tokenizer,
		weights,
		memory,
		limit,
		backbone: undefined,
	}
	EXTRACTION_MODEL_CACHE_STATE.entry = loaded
	return loaded
}

/** Ensures a cached forward WebGPU backbone is active for inference and generation. */
export async function ensureExtractionBackbone(
	url: string,
	limit: number,
): Promise<BackboneInterface> {
	const entry = await ensureExtractionModel(url, limit)
	if (entry.backbone !== undefined) return entry.backbone
	entry.backbone = await createBackbone(new MemorySource(entry.bytes), {
		executor: createSerialExecutor(),
		forward: (opts, signal) =>
			createGraphicsForward({ ...opts, request: { powerPreference: 'high-performance' } }, signal),
		strict: false,
		limit: entry.limit,
	})
	return entry.backbone
}

/** Executes a batch of local WebGPU paraphrase generations over un-adapted base weights. */
export async function executeExtractionParaphraseBatch(
	request: ExtractionParaphraseRequest,
): Promise<ExtractionParaphraseResponse> {
	const backbone = await ensureExtractionBackbone(request.modelURL, request.limit)
	await backbone.adapt?.(undefined)
	const format = createQwen35Format()
	const items: ExtractionParaphraseItem[] = []

	for (let i = 0; i < request.tasks.length; i += 1) {
		const task = request.tasks[i]
		if (task === undefined) continue
		const startedAt = performance.now()
		const provider = new InferProvider({
			backbone,
			format,
			sampler: {
				temperature: task.temperature,
				topK: task.topK,
				seed: task.seed,
			},
			limit: task.maxTokens,
			think: false,
		})
		const result = await provider.generate(
			[{ id: `p-${i}`, role: 'user', content: task.prompt }],
			new AbortController().signal,
			undefined,
			{ think: false },
		)
		items.push({
			id: task.id,
			text: result.content.trim(),
			tokens: result.usage?.completion ?? 0,
			ms: roundExtractionDuration(performance.now() - startedAt),
		})
	}

	return {
		base: backbone.digest,
		items,
	}
}

/** Runs real WebGPU adapter fine-tuning in browser state and returns GGUF bytes and loss metrics. */
export async function executeExtractionFineTune(
	request: ExtractionFineTuneRequest,
): Promise<ExtractionFineTuneResponse> {
	const entry = await ensureExtractionModel(request.modelURL, request.loop.limit)
	await releaseExtractionBackbone()
	const maxRowTokens = request.rows.reduce((best, row) => {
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
			limit: request.loop.limit,
		},
		weights: entry.weights,
		base: entry.digest,
		request: { powerPreference: 'high-performance' },
	})

	try {
		const stepStats = { total: 0, count: 0 }
		const accumulateStats = { total: 0, count: 0 }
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
			} else if (name === 'accumulate' && Number.isFinite(value)) {
				accumulateStats.total += value
				accumulateStats.count += 1
			}
		})
		const result = await finetuner.execute()
		const trainMs = Math.round(performance.now() - startedAt)
		const firstEntry = result.history[0]
		const lastEntry = result.history[result.history.length - 1]
		return {
			base: entry.digest,
			base64: encodeExtractionBase64(result.bytes),
			trainMs,
			meanStepMs:
				stepStats.count > 0 ? Math.round((stepStats.total / stepStats.count) * 1000) / 1000 : null,
			meanAccumulateMs:
				accumulateStats.count > 0
					? Math.round((accumulateStats.total / accumulateStats.count) * 1000) / 1000
					: null,
			firstLoss: firstEntry !== undefined ? firstEntry.loss : 0,
			lastLoss: lastEntry !== undefined ? lastEntry.loss : 0,
			maxRowTokens,
			held: [...result.held],
		}
	} finally {
		await backward.destroy()
	}
}

/** Runs direct or bounded-think `createAgent` extraction across a batch of WebGPU tasks. */
export async function executeExtractionInferenceBatch(
	request: ExtractionInferenceRequest,
): Promise<ExtractionInferenceResponse> {
	const backbone = await ensureExtractionBackbone(request.modelURL, request.contextLimit)
	if (isString(request.adapterURL) && request.adapterURL.length > 0) {
		const adapterResp = await fetch(request.adapterURL)
		const adapterBuf = new Uint8Array(await adapterResp.arrayBuffer())
		const adapter = new Adapter(await readAdapter(new MemorySource(adapterBuf)))
		await backbone.adapt?.(adapter)
	} else {
		await backbone.adapt?.(undefined)
	}

	const format = createQwen35Format()
	const telemetry: ExtractionThinkTelemetry = {
		thinking: '',
		thinkTokens: 0,
		hitThinkLimit: false,
		truncated: false,
	}
	const provider: ProviderInterface =
		request.mode === 'direct'
			? new InferProvider({
					backbone,
					format,
					sampler: { temperature: 0 },
					limit: request.generationLimit,
					think: false,
				})
			: createExtractionBoundedThinkProvider(
					backbone,
					request.generationLimit,
					request.thinkLimit,
					telemetry,
				)

	const agent = createAgent(provider, { strict: true })

	if (request.tasks.length > 0) {
		const warmTask = request.tasks[0]
		if (warmTask !== undefined) {
			const warmIds = backbone.tokenizer.encode(
				buildExtractionPrompt(warmTask.domain, warmTask.passage),
			)
			for await (const tok of backbone.generate(warmIds, { limit: 4 })) {
				void tok
			}
		}
	}

	const useThink = request.mode === 'think'
	const items: ExtractionInferenceItem[] = []

	for (let i = 0; i < request.tasks.length; i += 1) {
		const task = request.tasks[i]
		if (task === undefined) continue
		const userContent = buildExtractionPrompt(task.domain, task.passage)
		const contract = EXTRACTION_CONTRACTS[task.domain]
		const check = createExtractionGroundingCheck(task.domain, task.passage, scanNumbers)

		telemetry.thinking = ''
		telemetry.thinkTokens = 0
		telemetry.hitThinkLimit = false
		telemetry.truncated = false
		const startedAt = performance.now()
		const itemState: {
			thinking: string
			content: string
			truncated: boolean
			admitted: boolean
			value: ExtractionRecord | undefined
			fault: string | undefined
		} = {
			thinking: '',
			content: '',
			truncated: false,
			admitted: false,
			value: undefined,
			fault: undefined,
		}

		try {
			const res = await agent.generate({
				conversation: createConversation(),
				prompt: { content: userContent },
				contract,
				check,
				think: useThink,
			})
			itemState.thinking = res.thinking ?? telemetry.thinking
			itemState.content = res.content
			itemState.truncated = res.stop?.layer === 'model' || telemetry.truncated
			if (res.value !== undefined) {
				itemState.admitted = true
				itemState.value = res.value
			} else {
				itemState.fault = 'Settled with undefined value'
			}
		} catch (error) {
			itemState.thinking = telemetry.thinking
			itemState.truncated = telemetry.truncated
			itemState.fault = formatExtractionFault(error)
		}

		items.push({
			id: task.id,
			domain: task.domain,
			wallMs: roundExtractionDuration(performance.now() - startedAt),
			thinking: itemState.thinking,
			thinkingChars: itemState.thinking.length,
			thinkTokens: useThink ? telemetry.thinkTokens : 0,
			hitThinkLimit: useThink ? telemetry.hitThinkLimit : false,
			content: itemState.content,
			truncated: itemState.truncated,
			admitted: itemState.admitted,
			...(itemState.value === undefined ? {} : { value: itemState.value }),
			...(itemState.fault === undefined ? {} : { fault: itemState.fault }),
		})
	}

	await backbone.adapt?.(undefined)
	return {
		base: backbone.digest,
		items,
	}
}

const EXTRACTION_BRIDGE: ExtractionBrowserBridge = {
	paraphraseBatch: executeExtractionParaphraseBatch,
	fineTune: executeExtractionFineTune,
	evaluateBatch: executeExtractionInferenceBatch,
	clear: releaseExtractionBackbone,
}

Reflect.set(globalThis, EXTRACTION_BRIDGE_KEY, EXTRACTION_BRIDGE)
Reflect.set(globalThis, EXTRACTION_BRIDGE_READY_KEY, true)
