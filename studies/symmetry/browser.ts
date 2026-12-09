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
import type {
	ExtractionBrowserBridge,
	ExtractionDomain,
	ExtractionFineTuneRequest,
	ExtractionFineTuneResponse,
	ExtractionInferenceItem,
	ExtractionInferenceRequest,
	ExtractionInferenceResponse,
	ExtractionModelCache,
	ExtractionNumberScanner,
	ExtractionParaphraseItem,
	ExtractionParaphraseRequest,
	ExtractionParaphraseResponse,
	ExtractionRecord,
	ExtractionThinkTelemetry,
} from '../extraction/types.ts'
import {
	buildProviderResult,
	createAgent,
	createConversation,
	isAgentError,
	ProviderAbortError,
} from '@orkestrel/agent'
import { isFiniteNumber, isRecord, isString } from '@orkestrel/contract'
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
import {
	EXTRACTION_CONTRACTS,
	EXTRACTION_DOMAIN_SCHEMA_HINTS,
	EXTRACTION_DOMAIN_SPECS,
	EXTRACTION_NUMBER_LITERAL_PATTERN,
} from '../extraction/constants.ts'
import { SYMMETRY_BRIDGE_KEY, SYMMETRY_BRIDGE_READY_KEY } from './constants.ts'

const SYMMETRY_MODEL_CACHE_STATE: { entry: ExtractionModelCache | undefined } = {
	entry: undefined,
}

/** Builds the deterministic user prompt for field extraction in browser runtime. */
export function buildSymmetryBrowserPrompt(domain: ExtractionDomain, passage: string): string {
	return (
		`Extract verified current fields into compact JSON ${EXTRACTION_DOMAIN_SCHEMA_HINTS[domain]}. ` +
		'Ignore an earlier/initial figure when a later/signed/confirmed value resolves it. ' +
		'Set abstain=true whenever two separate readings/records for the SAME field disagree without resolution, even if no warning word appears.\n\n' +
		`Passage: ${passage}`
	)
}

/** Extracts grounded numbers from text in browser runtime without Node imports. */
export function extractSymmetryBrowserGroundedNumbers(
	text: string,
	scanTextNumbers: ExtractionNumberScanner,
): readonly number[] {
	const scanned = scanTextNumbers(text)
	const values: number[] = []
	for (const entry of scanned) {
		if (entry.word === true) continue
		if (isFiniteNumber(entry.value)) {
			values.push(entry.value)
			continue
		}
		const matches = entry.raw.match(EXTRACTION_NUMBER_LITERAL_PATTERN)
		if (matches !== null) {
			for (const token of matches) {
				const parsed = Number(token.replace(/,/gu, ''))
				if (Number.isFinite(parsed)) values.push(parsed)
			}
		}
	}
	return values
}

/** Creates the unlabeled source-evidence `AgentCheckHandler` in browser runtime. */
export function createSymmetryBrowserGroundingCheck(
	domain: ExtractionDomain,
	utteranceText: string,
): AgentCheckHandler<ExtractionRecord> {
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const grounded = extractSymmetryBrowserGroundedNumbers(utteranceText, scanNumbers)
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

/** Creates a greedy `SpanMask` think-bounded provider in browser runtime. */
export function createSymmetryBrowserBoundedThinkProvider(
	backbone: BackboneInterface,
	generationLimit: number,
	thinkLimit: number,
	telemetry: ExtractionThinkTelemetry,
): ProviderInterface {
	const format = createQwen35Format()
	const emptyPrefix = backbone.tokenizer.encode('').length
	const openThink = backbone.tokenizer.encode('</think>').slice(emptyPrefix)

	return {
		id: 'symmetry-bounded-spanmask-think',
		name: 'symmetry-bounded-spanmask-think',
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

/** Encodes a `Uint8Array` into base64 for transfer across the browser harness bridge. */
export function encodeSymmetryBase64(bytes: Uint8Array): string {
	const chunkSize = 0x8000
	const parts: string[] = []
	for (let i = 0; i < bytes.byteLength; i += chunkSize) {
		const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.byteLength))
		parts.push(String.fromCharCode(...slice))
	}
	return btoa(parts.join(''))
}

/** Rounds a millisecond timing reading to two decimal places. */
export function roundSymmetryDuration(value: number): number {
	return Math.round(value * 100) / 100
}

/** Formats an agent, provider, or native exception into a diagnostic string. */
export function formatSymmetryFault(error: unknown): string {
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
export async function releaseSymmetryBackbone(): Promise<void> {
	const current = SYMMETRY_MODEL_CACHE_STATE.entry
	if (current?.backbone !== undefined) {
		const backbone = current.backbone
		current.backbone = undefined
		await backbone.destroy()
	}
}

/** Fetches, digests, and initializes weight layout and tokenizer for a model URL and context ceiling. */
export async function ensureSymmetryModel(
	url: string,
	limit: number,
): Promise<ExtractionModelCache> {
	const existing = SYMMETRY_MODEL_CACHE_STATE.entry
	if (existing !== undefined && existing.url === url && existing.limit >= limit) {
		return existing
	}
	await releaseSymmetryBackbone()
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
	SYMMETRY_MODEL_CACHE_STATE.entry = loaded
	return loaded
}

/** Ensures a cached forward WebGPU backbone is active for inference and generation. */
export async function ensureSymmetryBackbone(
	url: string,
	limit: number,
): Promise<BackboneInterface> {
	const entry = await ensureSymmetryModel(url, limit)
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
export async function executeSymmetryParaphraseBatch(
	request: ExtractionParaphraseRequest,
): Promise<ExtractionParaphraseResponse> {
	const backbone = await ensureSymmetryBackbone(request.modelURL, request.limit)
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
			ms: roundSymmetryDuration(performance.now() - startedAt),
		})
	}

	return {
		base: backbone.digest,
		items,
	}
}

/** Runs real WebGPU adapter fine-tuning in browser state and returns GGUF bytes and loss metrics. */
export async function executeSymmetryFineTune(
	request: ExtractionFineTuneRequest,
): Promise<ExtractionFineTuneResponse> {
	const entry = await ensureSymmetryModel(request.modelURL, request.loop.limit)
	await releaseSymmetryBackbone()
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
			base64: encodeSymmetryBase64(result.bytes),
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
export async function executeSymmetryInferenceBatch(
	request: ExtractionInferenceRequest,
): Promise<ExtractionInferenceResponse> {
	const backbone = await ensureSymmetryBackbone(request.modelURL, request.contextLimit)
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
			: createSymmetryBrowserBoundedThinkProvider(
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
				buildSymmetryBrowserPrompt(warmTask.domain, warmTask.passage),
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
		const userContent = buildSymmetryBrowserPrompt(task.domain, task.passage)
		const contract = EXTRACTION_CONTRACTS[task.domain]
		const check = createSymmetryBrowserGroundingCheck(task.domain, task.passage)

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
			itemState.fault = formatSymmetryFault(error)
		}

		items.push({
			id: task.id,
			domain: task.domain,
			wallMs: roundSymmetryDuration(performance.now() - startedAt),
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

const SYMMETRY_BRIDGE: ExtractionBrowserBridge = {
	paraphraseBatch: executeSymmetryParaphraseBatch,
	fineTune: executeSymmetryFineTune,
	evaluateBatch: executeSymmetryInferenceBatch,
	clear: releaseSymmetryBackbone,
}

Reflect.set(globalThis, SYMMETRY_BRIDGE_KEY, SYMMETRY_BRIDGE)
Reflect.set(globalThis, SYMMETRY_BRIDGE_READY_KEY, true)
