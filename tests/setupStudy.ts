import type { AdapterInterface, BackboneInterface } from '@orkestrel/infer'
import type { ChildHandle } from '@orkestrel/test/server'
import type { IncomingMessage } from 'node:http'
import {
	defaultOption,
	isArray,
	isFiniteNumber,
	isNonEmptyString,
	isNumber,
	isRecord,
	isString,
	optionalOption,
	optionFaultToError,
	parseJSON,
	resolveOptions,
} from '@orkestrel/contract'
import { requireValue, waitForCondition } from '@orkestrel/test'
import {
	createLoopback,
	createScratch,
	removeTree,
	terminateChild,
	terminatePid,
} from '@orkestrel/test/server'
import { spawn, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createReadStream, existsSync, mkdtempSync, writeFileSync } from 'node:fs'
import { stat } from 'node:fs/promises'
import { createServer, request } from 'node:http'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { text } from 'node:stream/consumers'
import { pipeline } from 'node:stream/promises'
import { roundStudyMetric } from '../studies/shared/index.ts'

/** Holds the handle of one isolated ephemeral Ollama daemon bound to a dedicated loopback port. */
export interface IsolatedOllamaHandle {
	/** Holds the dedicated loopback origin (`http://127.0.0.1:<port>`, never `11434`). */
	readonly origin: string
	/** Holds the temporary `OLLAMA_MODELS` directory owned by this daemon. */
	readonly modelsDir: string
	/** Uploads a GGUF file as a content-addressed blob and returns its SHA-256 hex digest. */
	readonly uploadBlob: (filePath: string) => Promise<string>
	/** Creates a model from an uploaded GGUF blob digest through `POST /api/create`. */
	readonly createModel: (model: string, digest: string) => Promise<void>
	/** Runs one greedy raw `POST /api/generate` call and returns the generated text. */
	readonly generate: (model: string, prompt: string, predict: number) => Promise<string>
	/** Terminates this daemon's own process tree and deletes its temporary store. */
	readonly destroy: () => Promise<void>
}

/**
 * Resolves the `STUDY_OLLAMA` executable path from `env`, throwing loudly when unset or missing.
 *
 * @param env - Environment map to inspect. Default: `process.env`
 * @returns The verified Ollama executable path
 */
export function resolveOllamaExecutable(env: NodeJS.ProcessEnv = process.env): string {
	const executable = env['STUDY_OLLAMA']
	if (executable === undefined || executable.length === 0 || !existsSync(executable)) {
		throw new Error(
			`Set STUDY_OLLAMA to the path of the Ollama 0.40.19 executable; it reads ${JSON.stringify(executable)}.`,
		)
	}
	return executable
}

/**
 * Verifies that an Ollama daemon origin uses `127.0.0.1` on an explicit ephemeral port other than
 * Ollama's default `11434`.
 *
 * @param origin - The candidate origin URL
 * @returns The validated origin URL
 */
export function checkIsolatedOrigin(origin: string): string {
	const parsed = new URL(origin)
	if (parsed.hostname !== '127.0.0.1' || parsed.port === '' || parsed.port === '11434') {
		throw new Error(
			`The Ollama origin ${JSON.stringify(origin)} must bind 127.0.0.1 on a port other than 11434.`,
		)
	}
	return origin
}

/**
 * Reserves and releases one ephemeral TCP port on `127.0.0.1`, refusing port `11434`.
 *
 * @returns An ephemeral loopback port number
 */
export async function findEphemeralLoopbackPort(): Promise<number> {
	const loopback = await createLoopback(createServer())
	const { port } = loopback
	await loopback.destroy()
	if (port === 11434) {
		throw new Error('Failed to acquire a non-11434 loopback port.')
	}
	return port
}

/**
 * Streams a file from disk through Node's SHA-256 hash without buffering the file in memory.
 *
 * @param filePath - The file to hash
 * @returns Lowercase 64-character SHA-256 hex digest
 */
export async function computeFileSHA256(filePath: string): Promise<string> {
	const hash = createHash('sha256')
	for await (const chunk of createReadStream(filePath)) {
		hash.update(chunk)
	}
	return hash.digest('hex')
}

/**
 * Builds the `POST /api/create` request body that registers one merged `model.gguf` blob.
 *
 * @param model - Model name in the isolated daemon
 * @param digest - Lowercase SHA-256 hex digest of the uploaded GGUF blob
 * @returns The JSON wire body
 */
export function buildOllamaCreateBody(
	model: string,
	digest: string,
): Readonly<Record<string, unknown>> {
	return {
		model,
		files: { 'model.gguf': `sha256:${digest}` },
		template: '{{ .Prompt }}',
		stream: false,
	}
}

/**
 * Builds one deterministic greedy raw `POST /api/generate` request body.
 *
 * @param model - Model name in the isolated daemon
 * @param prompt - Raw prompt text
 * @param predict - Maximum tokens to generate
 * @returns The JSON wire body
 */
export function buildOllamaGenerateBody(
	model: string,
	prompt: string,
	predict: number,
): Readonly<Record<string, unknown>> {
	return {
		model,
		prompt,
		raw: true,
		stream: false,
		keep_alive: 0,
		options: {
			temperature: 0,
			repeat_penalty: 1,
			presence_penalty: 0,
			num_ctx: 128,
			num_predict: predict,
		},
	}
}

/**
 * Extracts the `response` text from an Ollama `/api/generate` JSON payload.
 *
 * @param payload - Raw JSON response text
 * @returns The generated text string
 */
export function parseOllamaGenerateResponse(payload: string): string {
	const parsed = parseJSON(payload)
	if (!isRecord(parsed) || !isString(parsed['response'])) {
		throw new Error(`Unexpected Ollama /api/generate reply: ${payload.slice(0, 300)}`)
	}
	return parsed['response']
}

/**
 * Streams a GGUF file directly to Ollama's `POST /api/blobs/sha256:<digest>` endpoint.
 *
 * @param origin - Dedicated loopback daemon origin
 * @param filePath - Path of the GGUF file on disk
 * @returns The uploaded blob's lowercase SHA-256 hex digest
 */
export async function uploadOllamaBlob(origin: string, filePath: string): Promise<string> {
	const safeOrigin = checkIsolatedOrigin(origin)
	const digest = await computeFileSHA256(filePath)
	const { size } = await stat(filePath)
	const url = new URL(`/api/blobs/sha256:${digest}`, safeOrigin)
	const upload = request(url, {
		method: 'POST',
		headers: { 'content-length': size },
		signal: AbortSignal.timeout(60_000),
	})
	const replied = new Promise<IncomingMessage>((done, fail) => {
		upload.once('response', done)
		upload.on('error', fail)
	})
	const sent = Promise.allSettled([pipeline(createReadStream(filePath), upload)])
	try {
		const reply = await replied
		const body = await text(reply)
		const status = reply.statusCode ?? 502
		if (status < 200 || status >= 300) {
			throw new Error(`Ollama blob upload failed with ${status}: ${body.slice(0, 300)}`)
		}
	} finally {
		upload.destroy()
		await sent
	}
	return digest
}

/**
 * Terminates an isolated Ollama child process tree and removes its temporary `OLLAMA_MODELS`
 * directory.
 *
 * @param child - Spawned Ollama child process
 * @param modelsDir - Temporary store directory owned by this child
 */
export async function stopIsolatedOllamaProcess(
	child: ChildHandle,
	modelsDir: string,
): Promise<void> {
	if (child.exitCode === null && child.signalCode === null) {
		if (process.platform === 'win32' && child.pid !== undefined) {
			spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { stdio: 'ignore' })
		}
		terminatePid(child.pid)
		await terminateChild(child)
	}
	removeTree(modelsDir)
}

/**
 * Starts an isolated CPU-only `ollama.exe serve` daemon on a fresh ephemeral loopback port with a
 * temporary `OLLAMA_MODELS` directory.
 *
 * @param options - Optional executable override and readiness timeout
 * @returns The running daemon handle whose `destroy` kills its tree and cleans up its store
 */
export async function startIsolatedOllama(
	options: { readonly executable?: string; readonly timeout?: number } = {},
): Promise<IsolatedOllamaHandle> {
	const resolved = resolveOptions(
		options,
		{
			executable: optionalOption(isNonEmptyString),
			timeout: defaultOption(
				(value): value is number => isFiniteNumber(value) && value > 0,
				30_000,
			),
		},
		{
			door: 'startIsolatedOllama',
			refuse: (fault) => optionFaultToError(fault, 'startIsolatedOllama'),
		},
	)
	const executable = resolved.executable ?? resolveOllamaExecutable()
	const timeout = resolved.timeout
	const modelsDir = mkdtempSync(join(tmpdir(), 'orkestrel-train-ollama-'))
	const port = await findEphemeralLoopbackPort()
	const origin = checkIsolatedOrigin(`http://127.0.0.1:${port}`)
	const child = spawn(executable, ['serve'], {
		env: {
			...process.env,
			OLLAMA_HOST: `127.0.0.1:${port}`,
			OLLAMA_MODELS: modelsDir,
			CUDA_VISIBLE_DEVICES: '-1',
			GGML_VK_VISIBLE_DEVICES: '-1',
		},
		stdio: ['ignore', 'ignore', 'pipe'],
		windowsHide: true,
	})
	const stderrTail: string[] = []
	child.stderr?.on('data', (chunk: Buffer) => {
		stderrTail.push(chunk.toString('utf8'))
		if (stderrTail.length > 40) stderrTail.shift()
	})
	try {
		await waitForCondition(
			`isolated Ollama readiness at ${origin}`,
			async () => {
				if (child.exitCode !== null) {
					throw new Error(
						`Isolated Ollama exited with ${child.exitCode}: ${stderrTail.slice(-8).join('')}`,
					)
				}
				const response = await fetch(`${origin}/api/tags`, {
					signal: AbortSignal.timeout(2_000),
				}).catch(() => undefined)
				return response?.ok === true
			},
			{ budget: timeout, interval: 150 },
		)
	} catch (error) {
		await stopIsolatedOllamaProcess(child, modelsDir)
		throw error
	}
	return {
		origin,
		modelsDir,
		uploadBlob: (filePath) => uploadOllamaBlob(origin, filePath),
		createModel: async (model, digest) => {
			const response = await fetch(`${origin}/api/create`, {
				method: 'POST',
				body: JSON.stringify(buildOllamaCreateBody(model, digest)),
				signal: AbortSignal.timeout(60_000),
			})
			const body = await response.text()
			if (!response.ok) {
				throw new Error(`Ollama /api/create failed with ${response.status}: ${body.slice(0, 300)}`)
			}
		},
		generate: async (model, prompt, predict) => {
			const response = await fetch(`${origin}/api/generate`, {
				method: 'POST',
				body: JSON.stringify(buildOllamaGenerateBody(model, prompt, predict)),
				signal: AbortSignal.timeout(60_000),
			})
			const body = await response.text()
			if (!response.ok) {
				throw new Error(
					`Ollama /api/generate failed with ${response.status}: ${body.slice(0, 300)}`,
				)
			}
			return parseOllamaGenerateResponse(body)
		},
		destroy: async () => {
			await stopIsolatedOllamaProcess(child, modelsDir)
		},
	}
}

/** Describes one parsed greedy `llama-server` completion response. */
export interface LlamaServerCompletion {
	readonly content: string
	readonly topId: number
	readonly topLogprobs: ReadonlyArray<{
		readonly id: number
		readonly token: string
		readonly logprob: number
	}>
}

/** Holds one isolated ephemeral CPU-only `llama-server.exe` handle. */
export interface IsolatedLlamaServer {
	readonly origin: string
	readonly complete: (tokens: readonly number[]) => Promise<LlamaServerCompletion>
	readonly setScale: (scale: number) => Promise<void>
	readonly destroy: () => Promise<void>
}

/** Parses a `llama-server` `/completion` JSON payload into top-1 token and logprobs. */
export function parseLlamaServerCompletion(payload: string): LlamaServerCompletion {
	const parsed = parseJSON(payload)
	if (!isRecord(parsed) || !isString(parsed['content'])) {
		throw new Error(`Unexpected llama-server /completion reply: ${payload.slice(0, 300)}`)
	}
	const probs = parsed['completion_probabilities']
	if (!isArray(probs) || probs.length === 0 || !isRecord(probs[0])) {
		throw new Error(
			`Missing completion_probabilities in llama-server reply: ${payload.slice(0, 300)}`,
		)
	}
	const first = probs[0]
	const topId = first['id']
	const rawTop = first['top_logprobs']
	if (!isNumber(topId) || !isArray(rawTop)) {
		throw new Error(`Malformed completion_probabilities entry: ${payload.slice(0, 300)}`)
	}
	const topLogprobs = rawTop.map((entry) => {
		if (
			!isRecord(entry) ||
			!isNumber(entry['id']) ||
			!isString(entry['token']) ||
			!isNumber(entry['logprob'])
		) {
			throw new Error(`Malformed top_logprobs entry: ${JSON.stringify(entry)}`)
		}
		return { id: entry['id'], token: entry['token'], logprob: entry['logprob'] }
	})
	return { content: parsed['content'], topId, topLogprobs }
}

/** Starts an isolated CPU-only `llama-server.exe` instance beside `STUDY_OLLAMA`. */
export async function startIsolatedLlamaServer(
	modelPath: string,
	loraPath?: string,
): Promise<IsolatedLlamaServer> {
	const ollamaExe = resolveOllamaExecutable()
	const llamaServerExe = join(dirname(ollamaExe), 'lib', 'ollama', 'llama-server.exe')
	const port = await findEphemeralLoopbackPort()
	const origin = `http://127.0.0.1:${port}`
	const child = spawn(
		llamaServerExe,
		[
			'--model',
			modelPath,
			...(loraPath === undefined ? [] : ['--lora', loraPath]),
			'--host',
			'127.0.0.1',
			'--port',
			String(port),
			'--ctx-size',
			'512',
			'--n-gpu-layers',
			'0',
			'--threads',
			'4',
			'--no-warmup',
			'--cache-type-k',
			'f32',
			'--cache-type-v',
			'f32',
			'-fa',
			'off',
		],
		{
			env: { ...process.env, CUDA_VISIBLE_DEVICES: '-1', GGML_VK_VISIBLE_DEVICES: '-1' },
			stdio: ['ignore', 'ignore', 'pipe'],
			windowsHide: true,
		},
	)
	const stderrTail: string[] = []
	child.stderr?.on('data', (chunk: Buffer) => {
		stderrTail.push(chunk.toString('utf8'))
		if (stderrTail.length > 30) stderrTail.shift()
	})
	try {
		await waitForCondition(
			`isolated llama-server readiness at ${origin}`,
			async () => {
				if (child.exitCode !== null) {
					throw new Error(
						`Isolated llama-server exited with ${child.exitCode}: ${stderrTail.slice(-8).join('')}`,
					)
				}
				const response = await fetch(`${origin}/health`, {
					signal: AbortSignal.timeout(2_000),
				}).catch(() => undefined)
				return response?.ok === true
			},
			{ budget: 30_000, interval: 150 },
		)
	} catch (error) {
		await terminateChild(child)
		throw error
	}
	return {
		origin,
		complete: async (tokens) => {
			const response = await fetch(`${origin}/completion`, {
				method: 'POST',
				headers: { 'content-type': 'application/json' },
				body: JSON.stringify({
					prompt: [...tokens],
					n_predict: 1,
					temperature: 0,
					n_probs: 5,
					cache_prompt: false,
					repeat_penalty: 1,
					top_k: 0,
					top_p: 1,
					min_p: 0,
					typical_p: 1,
					post_sampling_probs: false,
				}),
				signal: AbortSignal.timeout(60_000),
			})
			const body = await response.text()
			if (!response.ok) {
				throw new Error(
					`llama-server /completion failed with ${response.status}: ${body.slice(0, 300)}`,
				)
			}
			return parseLlamaServerCompletion(body)
		},
		setScale: async (scale) => {
			const response = await fetch(`${origin}/lora-adapters`, {
				method: 'POST',
				headers: { 'content-type': 'application/json' },
				body: JSON.stringify([{ id: 0, scale }]),
				signal: AbortSignal.timeout(30_000),
			})
			const body = await response.text()
			if (!response.ok) {
				throw new Error(
					`llama-server /lora-adapters failed with ${response.status}: ${body.slice(0, 300)}`,
				)
			}
		},
		destroy: async () => {
			await terminateChild(child)
		},
	}
}

function computeServerLogSoftmax(logits: Float32Array): Float64Array {
	const maxLogit = logits.reduce(
		(best, value) => (value > best ? value : best),
		Number.NEGATIVE_INFINITY,
	)
	const sumExp = logits.reduce((sum, value) => sum + Math.exp(value - maxLogit), 0)
	const lse = maxLogit + Math.log(sumExp)
	return Float64Array.from(logits, (value) => value - lse)
}

function findServerTopTokenId(logits: Float32Array): number {
	return logits.reduce(
		(best, value, index) => (value > (logits[best] ?? Number.NEGATIVE_INFINITY) ? index : best),
		0,
	)
}

/** Measures top-1 and logprob parity between `Backbone` and `llama-server --lora`, including `1 -> 0 -> 1` scale checks. */
export async function verifyLlamaServerParity(
	backbone: BackboneInterface,
	adapter: AdapterInterface,
	modelPath: string,
	loraBytes: Uint8Array<ArrayBuffer>,
	prompts: readonly string[],
): Promise<{
	readonly total: number
	readonly top1Matches: number
	readonly agreement: number
	readonly maxTop1LogprobDiff: number
	readonly meanTop1LogprobDiff: number
	readonly baseTop1Matches: number
	readonly baseAgreement: number
	readonly baseMaxTop1LogprobDiff: number
	readonly baseMeanTop1LogprobDiff: number
	readonly meanAdapterDeltaDiff: number
	readonly maxAdapterExcessDiff: number
	readonly adaptedDiffersFromBase: boolean
	readonly scaleZeroMatchesBase: boolean
	readonly restoredScaleMatchesAdapted: boolean
}> {
	const scratch = createScratch()
	const loraPath = join(scratch.path, 'trained-lora.gguf')
	writeFileSync(loraPath, loraBytes)
	const baseServer = await startIsolatedLlamaServer(modelPath)
	const server = await startIsolatedLlamaServer(modelPath, loraPath)
	try {
		await requireValue(backbone.adapt).call(backbone, undefined)
		const baseStats = { matches: 0, maxTop1Diff: 0, sumTop1Diff: 0, measured: 0 }
		const baseFirstTopId = { id: -1 }
		for (const [index, prompt] of prompts.entries()) {
			const tokens = backbone.tokenizer.encode(prompt)
			const baseLogits = await backbone.predict(tokens)
			const baseLogprobs = computeServerLogSoftmax(baseLogits)
			const learnBaseTopId = findServerTopTokenId(baseLogits)
			if (index === 0) baseFirstTopId.id = learnBaseTopId
			const baseReply = await baseServer.complete(tokens)
			if (baseReply.topId === learnBaseTopId) baseStats.matches += 1
			const topEntry = baseReply.topLogprobs.find((entry) => entry.id === baseReply.topId)
			const learnTopLp = topEntry === undefined ? undefined : baseLogprobs[topEntry.id]
			if (topEntry !== undefined && learnTopLp !== undefined) {
				const diff = Math.abs(topEntry.logprob - learnTopLp)
				baseStats.maxTop1Diff = Math.max(baseStats.maxTop1Diff, diff)
				baseStats.sumTop1Diff += diff
				baseStats.measured += 1
			}
		}

		await requireValue(backbone.adapt).call(backbone, adapter)
		const stats = { matches: 0, maxTop1Diff: 0, sumTop1Diff: 0, measured: 0 }
		const adaptedFirstTopId = { id: -1 }
		for (const [index, prompt] of prompts.entries()) {
			const tokens = backbone.tokenizer.encode(prompt)
			const logits = await backbone.predict(tokens)
			const logprobs = computeServerLogSoftmax(logits)
			const learnTopId = findServerTopTokenId(logits)
			if (index === 0) adaptedFirstTopId.id = learnTopId
			const serverReply = await server.complete(tokens)
			if (serverReply.topId === learnTopId) stats.matches += 1
			const topEntry = serverReply.topLogprobs.find((entry) => entry.id === serverReply.topId)
			const learnTopLp = topEntry === undefined ? undefined : logprobs[topEntry.id]
			if (topEntry !== undefined && learnTopLp !== undefined) {
				const diff = Math.abs(topEntry.logprob - learnTopLp)
				stats.maxTop1Diff = Math.max(stats.maxTop1Diff, diff)
				stats.sumTop1Diff += diff
				stats.measured += 1
			}
		}
		const probeTokens = backbone.tokenizer.encode(requireValue(prompts[0]))
		await server.setScale(0)
		const zeroReply = await server.complete(probeTokens)
		await server.setScale(1)
		const restoredReply = await server.complete(probeTokens)
		const meanDiff = stats.measured === 0 ? 0 : stats.sumTop1Diff / stats.measured
		const baseMeanDiff = baseStats.measured === 0 ? 0 : baseStats.sumTop1Diff / baseStats.measured
		return {
			total: prompts.length,
			top1Matches: stats.matches,
			agreement: roundStudyMetric(stats.matches / prompts.length),
			maxTop1LogprobDiff: roundStudyMetric(stats.maxTop1Diff),
			meanTop1LogprobDiff: roundStudyMetric(meanDiff),
			baseTop1Matches: baseStats.matches,
			baseAgreement: roundStudyMetric(baseStats.matches / prompts.length),
			baseMaxTop1LogprobDiff: roundStudyMetric(baseStats.maxTop1Diff),
			baseMeanTop1LogprobDiff: roundStudyMetric(baseMeanDiff),
			meanAdapterDeltaDiff: roundStudyMetric(Math.abs(meanDiff - baseMeanDiff)),
			maxAdapterExcessDiff: roundStudyMetric(
				Math.max(0, stats.maxTop1Diff - baseStats.maxTop1Diff),
			),
			adaptedDiffersFromBase: adaptedFirstTopId.id !== baseFirstTopId.id,
			scaleZeroMatchesBase: zeroReply.topId === baseFirstTopId.id,
			restoredScaleMatchesAdapted: restoredReply.topId === adaptedFirstTopId.id,
		}
	} finally {
		await requireValue(backbone.adapt).call(backbone, undefined)
		await baseServer.destroy()
		await server.destroy()
		scratch.destroy()
	}
}
