import type {
	Message,
	ProviderDelta,
	ProviderInterface,
	ProviderRequest,
	ProviderResult,
	ProviderStreamOptions,
} from '@orkestrel/agent'
import type {
	Architecture,
	BackboneInterface,
	TokenizerInterface,
	WeightLayout,
} from '@orkestrel/infer'
import type {
	PipelineBrowserEvalItemResult,
	PipelineBrowserEvalRequest,
	PipelineBrowserEvalResponse,
	PipelineBrowserFinetuneRequest,
	PipelineBrowserFinetuneResponse,
	PipelineBrowserParaphraseItemResult,
	PipelineBrowserParaphraseRequest,
	PipelineBrowserParaphraseResponse,
	PipelineExtractionRecord,
} from './types.ts'
import {
	buildProviderResult,
	createAgent,
	createConversation,
	isAgentError,
	ProviderAbortError,
} from '@orkestrel/agent'
import { isRecord, isString } from '@orkestrel/contract'
import {
	Adapter,
	compileSchemaGrammar,
	computeWeightLayout,
	createBackbone,
	createGraphicsBackward,
	createGraphicsForward,
	createQwen35Format,
	createSampler,
	createSchemaMask,
	createSerialExecutor,
	createSpanMask,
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
import { PIPELINE_EXTRACTION_CONTRACTS } from './constants.ts'
import {
	buildPipelineExtractionUserContent,
	createPipelineStrictGroundingCheck,
} from './helpers.ts'

interface CachedModelEntry {
	readonly url: string
	readonly buf: Uint8Array<ArrayBuffer>
	readonly digest: string
	readonly architecture: Architecture
	readonly tokenizer: TokenizerInterface
	readonly weights: WeightLayout
	readonly memory: WebAssembly.Memory
	readonly limit: number
	backbone: BackboneInterface | undefined
}

interface ThinkTokenTelemetry {
	thinking: string
	thinkTokens: number
	hitThinkLimit: boolean
	truncated: boolean
}

const MODEL_CACHE_STATE: { entry: CachedModelEntry | undefined } = { entry: undefined }

function encodeBase64(bytes: Uint8Array): string {
	const chunkSize = 0x8000
	const parts: string[] = []
	for (let i = 0; i < bytes.byteLength; i += chunkSize) {
		const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.byteLength))
		parts.push(String.fromCharCode(...slice))
	}
	return btoa(parts.join(''))
}

function roundMs(value: number): number {
	return Math.round(value * 100) / 100
}

function formatCaughtFault(error: unknown): string {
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

async function releaseForwardBackbone(): Promise<void> {
	const current = MODEL_CACHE_STATE.entry
	if (current?.backbone !== undefined) {
		const bb = current.backbone
		current.backbone = undefined
		await bb.destroy()
	}
}

async function ensureModel(url: string, limit: number): Promise<CachedModelEntry> {
	const existing = MODEL_CACHE_STATE.entry
	if (existing !== undefined && existing.url === url && existing.limit >= limit) {
		return existing
	}
	await releaseForwardBackbone()
	const response = await fetch(url)
	const buf = new Uint8Array(await response.arrayBuffer())
	const digest = await digestBytes(buf)
	const header = readGGUFHeader(buf)
	const architecture = readArchitecture(header.metadata)
	const tokenizer = createTokenizer(header.metadata)
	const weights = computeWeightLayout(architecture, limit, header.tensors)
	const pages = Math.ceil(weights.length / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	writeWeights(memory, buf, header, weights)
	const loaded: CachedModelEntry = {
		url,
		buf,
		digest,
		architecture,
		tokenizer,
		weights,
		memory,
		limit,
		backbone: undefined,
	}
	MODEL_CACHE_STATE.entry = loaded
	return loaded
}

async function ensureForwardBackbone(url: string, limit: number): Promise<BackboneInterface> {
	const entry = await ensureModel(url, limit)
	if (entry.backbone !== undefined) return entry.backbone
	entry.backbone = await createBackbone(new MemorySource(entry.buf), {
		executor: createSerialExecutor(),
		forward: (opts, sig) =>
			createGraphicsForward({ ...opts, request: { powerPreference: 'high-performance' } }, sig),
		strict: false,
		limit: entry.limit,
	})
	return entry.backbone
}

async function runParaphraseBatch(
	req: PipelineBrowserParaphraseRequest,
): Promise<PipelineBrowserParaphraseResponse> {
	const backbone = await ensureForwardBackbone(req.qwenUrl, req.limit)
	await backbone.adapt?.(undefined)
	const format = createQwen35Format()
	const items: PipelineBrowserParaphraseItemResult[] = []

	for (let i = 0; i < req.tasks.length; i += 1) {
		const task = req.tasks[i]
		if (task === undefined) continue
		const t0 = performance.now()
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
			ms: roundMs(performance.now() - t0),
		})
	}

	return {
		base: backbone.digest,
		items,
	}
}

async function runFinetune(
	req: PipelineBrowserFinetuneRequest,
): Promise<PipelineBrowserFinetuneResponse> {
	const entry = await ensureModel(req.qwenUrl, req.loop.limit)
	await releaseForwardBackbone()
	const maxRowTokens = req.rows.reduce((best, row) => {
		const promptText = row.prompt ?? ''
		const promptLen = entry.tokenizer.encode(promptText).length
		const compLen = entry.tokenizer.encode(row.completion).length
		return Math.max(best, promptLen + compLen)
	}, 0)

	const backward = await createGraphicsBackward({
		context: {
			memory: entry.memory,
			strict: false,
			architecture: entry.architecture,
			limit: req.loop.limit,
		},
		weights: entry.weights,
		base: entry.digest,
		request: { powerPreference: 'high-performance' },
	})

	try {
		const stepStats = { total: 0, count: 0 }
		const accStats = { total: 0, count: 0 }
		const t0 = performance.now()
		const finetuner = new Finetuner({
			mode: 'adapter',
			backward,
			tokenizer: entry.tokenizer,
			architecture: entry.architecture,
			base: entry.digest,
			rows: req.rows,
			adapter: req.adapter,
			optimizer: req.optimizer,
			loop: req.loop,
		})
		finetuner.emitter.on('metric', (name: string, value: number) => {
			if (name === 'step' && Number.isFinite(value)) {
				stepStats.total += value
				stepStats.count += 1
			} else if (name === 'accumulate' && Number.isFinite(value)) {
				accStats.total += value
				accStats.count += 1
			}
		})
		const result = await finetuner.execute()
		const trainMs = Math.round(performance.now() - t0)
		const firstEntry = result.history[0]
		const lastEntry = result.history[result.history.length - 1]
		return {
			base: entry.digest,
			base64: encodeBase64(result.bytes),
			trainMs,
			meanStepMs:
				stepStats.count > 0 ? Math.round((stepStats.total / stepStats.count) * 1000) / 1000 : null,
			meanAccumulateMs:
				accStats.count > 0 ? Math.round((accStats.total / accStats.count) * 1000) / 1000 : null,
			firstLoss: firstEntry !== undefined ? firstEntry.loss : 0,
			lastLoss: lastEntry !== undefined ? lastEntry.loss : 0,
			maxRowTokens,
			held: [...result.held],
		}
	} finally {
		await backward.destroy()
	}
}

function createBoundedThinkProvider(
	backbone: BackboneInterface,
	generationLimit: number,
	thinkLimit: number,
	lastTelemetry: ThinkTokenTelemetry,
): ProviderInterface {
	const format = createQwen35Format()
	const emptyPrefix = backbone.tokenizer.encode('').length
	const openThink = backbone.tokenizer.encode('</think>').slice(emptyPrefix)

	return {
		id: 'pipeline-bounded-spanmask-tier2',
		name: 'pipeline-bounded-spanmask-tier2',
		model: `infer:${backbone.digest}`,
		replay: 'none',
		async generate(
			messages: readonly Message[],
			signal: AbortSignal,
			tools?: ProviderRequest['tools'],
			options?: ProviderStreamOptions,
		): Promise<ProviderResult> {
			const gen = this.stream(messages, signal, tools, options)
			for (;;) {
				const step = await gen.next()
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
					lastTelemetry.thinking = parser.result.thinking
					lastTelemetry.thinkTokens = streamState.measuredThinkTokens
					lastTelemetry.hitThinkLimit =
						!streamState.closedThink || streamState.measuredThinkTokens >= thinkLimit
					lastTelemetry.truncated = truncated === true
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

async function runEvalAgentBatch(
	req: PipelineBrowserEvalRequest,
): Promise<PipelineBrowserEvalResponse> {
	const backbone = await ensureForwardBackbone(req.qwenUrl, req.contextLimit)
	if (isString(req.loraUrl) && req.loraUrl.length > 0) {
		const loraResp = await fetch(req.loraUrl)
		const loraBuf = new Uint8Array(await loraResp.arrayBuffer())
		const adapter = new Adapter(await readAdapter(new MemorySource(loraBuf)))
		await backbone.adapt?.(adapter)
	} else {
		await backbone.adapt?.(undefined)
	}

	const format = createQwen35Format()
	const telemetry: ThinkTokenTelemetry = {
		thinking: '',
		thinkTokens: 0,
		hitThinkLimit: false,
		truncated: false,
	}
	const provider: ProviderInterface =
		req.evalMode === 'direct'
			? new InferProvider({
					backbone,
					format,
					sampler: { temperature: 0 },
					limit: req.generationLimit,
					think: false,
				})
			: createBoundedThinkProvider(backbone, req.generationLimit, req.thinkLimit, telemetry)

	const agent = createAgent(provider, { strict: true })

	if (req.tasks.length > 0) {
		const warmTask = req.tasks[0]
		if (warmTask !== undefined) {
			const warmIds = backbone.tokenizer.encode(
				buildPipelineExtractionUserContent(warmTask.domain, warmTask.passage),
			)
			for await (const tok of backbone.generate(warmIds, { limit: 4 })) {
				void tok
			}
		}
	}

	const useThink = req.evalMode === 'think'
	const items: PipelineBrowserEvalItemResult[] = []

	for (let i = 0; i < req.tasks.length; i += 1) {
		const task = req.tasks[i]
		if (task === undefined) continue
		const userContent = buildPipelineExtractionUserContent(task.domain, task.passage)
		const contract = PIPELINE_EXTRACTION_CONTRACTS[task.domain]
		const check = createPipelineStrictGroundingCheck(task.domain, task.passage, scanNumbers)

		telemetry.thinking = ''
		telemetry.thinkTokens = 0
		telemetry.hitThinkLimit = false
		telemetry.truncated = false
		const t0 = performance.now()
		const itemState: {
			thinking: string
			content: string
			truncated: boolean
			admitted: boolean
			value: PipelineExtractionRecord | undefined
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
			itemState.fault = formatCaughtFault(error)
		}

		items.push({
			id: task.id,
			domain: task.domain,
			wallMs: roundMs(performance.now() - t0),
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

const PIPELINE_BRIDGE = {
	paraphraseBatch: runParaphraseBatch,
	finetune: runFinetune,
	evalAgentBatch: runEvalAgentBatch,
	clear: releaseForwardBackbone,
}

Reflect.set(globalThis, 'pipelineStudyGpu', PIPELINE_BRIDGE)
Reflect.set(globalThis, 'pipelineStudyGpuReady', true)
