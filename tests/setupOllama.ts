import type { AdapterInterface, AdapterPair, AdapterTarget } from '@orkestrel/infer'
import type { ChildHandle } from '@orkestrel/test/server'
import type { IncomingMessage } from 'node:http'
import type { LaunchOptions } from 'playwright'
import {
	defaultOption,
	isArray,
	isFiniteNumber,
	isNonEmptyString,
	isRecord,
	isString,
	optionalOption,
	optionFaultToError,
	parseJSON,
	resolveOptions,
	seededRandom,
} from '@orkestrel/contract'
import {
	Adapter,
	ADAPTER_TARGET_SPECS,
	computeMixers,
	computeTensorDimensions,
	readArchitecture,
	readGGUF,
} from '@orkestrel/infer'
import { createFileSource } from '@orkestrel/infer/server'
import { waitForCondition } from '@orkestrel/test'
import { createLoopback, removeTree, terminateChild, terminatePid } from '@orkestrel/test/server'
import { spawn, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createReadStream, existsSync, mkdtempSync, readFileSync } from 'node:fs'
import { stat } from 'node:fs/promises'
import { createServer, request } from 'node:http'
import { homedir, tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { text } from 'node:stream/consumers'
import { pipeline } from 'node:stream/promises'
import { fileURLToPath } from 'node:url'

/** Resolves the workspace root of `@orkestrel/train`. */
export const TRAIN_WORKSPACE_ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)))

/** Resolves the pinned SmolLM2-135M-Instruct Q8_0 GGUF file from the sibling `../infer` checkout. */
export const OLLAMA_SMOLLM2_PATH = resolve(
	TRAIN_WORKSPACE_ROOT,
	'../infer/tmp/ref/ollama-smollm2/135m-instruct-q8_0/model.gguf',
)

/** Resolves the pinned SmolLM2-135M-Instruct Q4_K_M GGUF file from the sibling `../infer` checkout. */
export const OLLAMA_SMOLLM2_Q4KM_PATH = resolve(
	TRAIN_WORKSPACE_ROOT,
	'../infer/tmp/ref/ollama-smollm2/135m-instruct-q4_K_M/model.gguf',
)

/** Resolves the pinned SmolLM2-135M-Instruct BF16 checkpoint directory from the sibling `../infer` checkout. */
export const OLLAMA_SMOLLM2_BF16_DIR = resolve(
	TRAIN_WORKSPACE_ROOT,
	'../infer/tmp/ref/smollm2-135m-instruct',
)

/** Resolves the pinned Qwen3.5-0.8B Q8_0 GGUF file from the sibling `../infer` checkout. */
export const OLLAMA_QWEN35_PATH = resolve(
	TRAIN_WORKSPACE_ROOT,
	'../infer/tmp/ref/qwen35/model.gguf',
)

/**
 * Looks up a pulled model's GGUF blob path inside an Ollama store (`OLLAMA_MODELS` or
 * `~/.ollama/models`) by library model name and tag.
 *
 * @param model - Library model name (for example, `'smollm2'` or `'qwen3.5'`)
 * @param tag - Model tag (for example, `'135m-instruct-q8_0'` or `'0.8b'`)
 * @param env - Environment map to inspect. Default: `process.env`
 * @returns The existing blob file path, or `undefined` when absent
 */
export function resolveOllamaManifestBlob(
	model: string,
	tag: string,
	env: NodeJS.ProcessEnv = process.env,
): string | undefined {
	const modelsRoot =
		env['OLLAMA_MODELS'] !== undefined && env['OLLAMA_MODELS'].length > 0
			? env['OLLAMA_MODELS']
			: join(homedir(), '.ollama', 'models')
	const manifestPath = join(modelsRoot, 'manifests', 'registry.ollama.ai', 'library', model, tag)
	if (!existsSync(manifestPath)) return undefined
	const parsed = parseJSON(readFileSync(manifestPath, 'utf8'))
	if (!isRecord(parsed) || !isArray(parsed['layers'])) return undefined
	const modelLayer = parsed['layers'].find(
		(layer) =>
			isRecord(layer) &&
			layer['mediaType'] === 'application/vnd.ollama.image.model' &&
			isString(layer['digest']),
	)
	if (!isRecord(modelLayer) || !isString(modelLayer['digest'])) return undefined
	const blobPath = join(modelsRoot, 'blobs', modelLayer['digest'].replace(':', '-'))
	return existsSync(blobPath) ? blobPath : undefined
}

/**
 * Resolves a local study model file or directory from an explicit environment override, a pinned
 * sibling checkout path, or a local Ollama manifest entry.
 *
 * @param options - Environment variable name, pinned sibling path, and optional Ollama manifest tag
 * @param env - Environment map to inspect. Default: `process.env`
 * @returns The verified existing filesystem path
 */
export function resolveStudyModelPath(
	options: {
		readonly envKey: string
		readonly siblingPath: string
		readonly ollama?: readonly [model: string, tag: string]
	},
	env: NodeJS.ProcessEnv = process.env,
): string {
	const override = env[options.envKey]
	if (override !== undefined && override.length > 0) {
		const resolved = resolve(override)
		if (!existsSync(resolved)) {
			throw new Error(
				`The ${options.envKey} override points to a missing path: ${JSON.stringify(resolved)}.`,
			)
		}
		return resolved
	}
	if (existsSync(options.siblingPath)) return options.siblingPath
	if (options.ollama !== undefined) {
		const blob = resolveOllamaManifestBlob(options.ollama[0], options.ollama[1], env)
		if (blob !== undefined) return blob
	}
	const ollamaHint =
		options.ollama === undefined
			? ''
			: ` or pull ${options.ollama[0]}:${options.ollama[1]} in Ollama`
	throw new Error(
		`Set ${options.envKey} to an existing model path, provide ${options.siblingPath}${ollamaHint}.`,
	)
}

/** Resolves the SmolLM2-135M-Instruct Q8_0 GGUF file through `STUDY_SMOLLM2_GGUF`, sibling ref, or Ollama store. */
export function resolveOllamaSmolLM2Path(env: NodeJS.ProcessEnv = process.env): string {
	return resolveStudyModelPath(
		{
			envKey: 'STUDY_SMOLLM2_GGUF',
			siblingPath: OLLAMA_SMOLLM2_PATH,
			ollama: ['smollm2', '135m-instruct-q8_0'],
		},
		env,
	)
}

/** Resolves the SmolLM2-135M-Instruct Q4_K_M GGUF file through `STUDY_SMOLLM2_Q4KM_GGUF`, sibling ref, or Ollama store. */
export function resolveSmolLM2Q4KMPath(env: NodeJS.ProcessEnv = process.env): string {
	return resolveStudyModelPath(
		{
			envKey: 'STUDY_SMOLLM2_Q4KM_GGUF',
			siblingPath: OLLAMA_SMOLLM2_Q4KM_PATH,
			ollama: ['smollm2', '135m-instruct-q4_K_M'],
		},
		env,
	)
}

/** Resolves the SmolLM2-135M-Instruct BF16 checkpoint directory through `STUDY_SMOLLM2_BF16_DIR` or sibling ref. */
export function resolveSmolLM2BF16Dir(env: NodeJS.ProcessEnv = process.env): string {
	return resolveStudyModelPath(
		{
			envKey: 'STUDY_SMOLLM2_BF16_DIR',
			siblingPath: OLLAMA_SMOLLM2_BF16_DIR,
		},
		env,
	)
}

/** Resolves the Qwen3.5-0.8B Q8_0 GGUF file through `STUDY_QWEN35_GGUF`, sibling ref, or Ollama store. */
export function resolveOllamaQwen35Path(env: NodeJS.ProcessEnv = process.env): string {
	return resolveStudyModelPath(
		{
			envKey: 'STUDY_QWEN35_GGUF',
			siblingPath: OLLAMA_QWEN35_PATH,
			ollama: ['qwen3.5', '0.8b'],
		},
		env,
	)
}

/**
 * Builds the headless Chromium launch options that put a live study on the high-performance GPU.
 *
 * @param options - The browser resolver's launch options, when it returned any
 * @returns The resolver's options with the GPU switch appended to its own arguments
 */
export function buildStudyLaunchOptions(options: LaunchOptions = {}): LaunchOptions {
	return {
		headless: true,
		...options,
		args: [...(options.args ?? []), '--force_high_performance_gpu'],
	}
}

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

/**
 * Builds a deterministic rank-4 LoRA `Adapter` targeting selected layer-0 projections of a real
 * GGUF model file by reading only its GGUF header.
 *
 * @param sourcePath - Path to the base GGUF model file
 * @param targets - Target stems on layer 0 to adapt
 * @param options - Optional rank, alpha, amplitude, seed, and scale
 * @returns The constructed `AdapterInterface`
 */
export async function buildModelFileAdapter(
	sourcePath: string,
	targets: readonly AdapterTarget[],
	options: {
		readonly rank?: number
		readonly alpha?: number
		readonly amplitude?: number
		readonly seed?: number
		readonly scale?: number
	} = {},
): Promise<AdapterInterface> {
	const rank = options.rank ?? 4
	const alpha = options.alpha ?? 16
	const amplitude = options.amplitude ?? 0.35
	const random = seededRandom(options.seed ?? 9107)
	const header = await readGGUF(await createFileSource(sourcePath))
	const architecture = readArchitecture(header.metadata)
	const mixers = computeMixers(architecture)
	const pairs: AdapterPair[] = []
	for (const target of targets) {
		const spec = ADAPTER_TARGET_SPECS[target]
		const layer =
			spec.group === 'attention'
				? mixers.findIndex((mixer) => mixer === 'attention')
				: spec.group === 'delta'
					? mixers.findIndex((mixer) => mixer === 'delta')
					: 0
		const [columns, rows] = computeTensorDimensions(`${target}.weight`, architecture)
		if (layer < 0 || columns === undefined || rows === undefined) {
			throw new Error(`Unable to place target ${target} on ${sourcePath}.`)
		}
		const down = Float32Array.from({ length: rank * columns }, () =>
			Math.fround((random() - 0.5) * amplitude),
		)
		const up = Float32Array.from({ length: rows * rank }, () =>
			Math.fround((random() - 0.5) * amplitude),
		)
		pairs.push({
			name: `blk.${layer}.${target}.weight`,
			layer,
			group: spec.group,
			slot: spec.slot,
			target,
			columns,
			rows,
			rank,
			alpha,
			down,
			up,
		})
	}
	return new Adapter({
		digest: '2'.repeat(64),
		family: architecture.family,
		alpha,
		...(options.scale === undefined ? {} : { scale: options.scale }),
		pairs,
	})
}
