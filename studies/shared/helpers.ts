import type { ChildProcess } from 'node:child_process'
import type { Browser, Page } from 'playwright'
import type { ViteDevServer } from 'vite'
import type {
	StudyCalibrationStats,
	StudyModelKey,
	StudySystemOneDaemon,
	StudySystemOneDevice,
	StudySystemOneOptions,
	StudyWebGpuCalibrateHeadResult,
	StudyWebGpuEmbedOutcome,
	StudyWebGpuFinetuneResult,
	StudyWebGpuGenerateEntry,
	StudyWebGpuGenerateOutcome,
	StudyWebGpuJudgeEntry,
	StudyWebGpuJudgeOutcome,
	StudyWebGpuScorePairEntry,
	StudyWebGpuScorePairsOutcome,
	StudyWebGpuSession,
	StudyWebGpuTrainHeadResult,
} from './types.ts'
import { createSystemOneJudge } from '@orkestrel/agent'
import {
	isArray,
	isFiniteNumber,
	isNumber,
	isRecord,
	isString,
	parseJSON,
} from '@orkestrel/contract'
import { waitForCondition } from '@orkestrel/test'
import { removeTree, terminateChild, terminatePid } from '@orkestrel/test/server'
import { execFile, spawn, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
	copyFileSync,
	createReadStream,
	existsSync,
	linkSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	statSync,
} from 'node:fs'
import { createServer as createHttpServer } from 'node:http'
import { homedir, tmpdir } from 'node:os'
import { join } from 'node:path'
import { promisify } from 'node:util'
import { chromium } from 'playwright'
import { createServer as createViteServer } from 'vite'
import { resolveBrowser, resolvePinnedBrowser } from '../../configs/browsers.ts'
import {
	checkIsolatedOrigin,
	findEphemeralLoopbackPort,
	resolveOllamaExecutable,
	resolveOllamaQwen35Path,
	resolveOllamaSmolLM2Path,
} from '../../tests/setupOllama.ts'
import {
	STUDY_CALIBRATION_BINS,
	STUDY_GPU_BROWSER_HTML,
	STUDY_MICA_MANIFEST_SEGMENTS,
	STUDY_MICA_MODEL,
	STUDY_SHARED_WORKSPACE_ROOT,
	STUDY_TEV1_MANIFEST_SEGMENTS,
	STUDY_TEV1_MANIFEST_V2_SEGMENTS,
	STUDY_TEV1_MODEL,
} from './constants.ts'
import {
	isStudyCalibrationValue,
	isStudyHeadRecordValue,
	isStudySha256,
	isStudyTrainerLabelArray,
	isStudyTrainerSelectionArray,
} from './validators.ts'

/** Samples current GPU memory usage in MiB using `nvidia-smi`, or returns `null` when unavailable. */
export async function sampleNvidiaVramMiB(): Promise<number | null> {
	try {
		const execFileAsync = promisify(execFile)
		const { stdout } = await execFileAsync(
			'nvidia-smi',
			['--query-gpu=memory.used', '--format=csv,noheader,nounits'],
			{ timeout: 1_500, windowsHide: true },
		)
		const values = stdout
			.trim()
			.split(/\r?\n/u)
			.map((line) => Number(line.trim()))
			.filter((val) => Number.isFinite(val))
		return values.length > 0 ? Math.max(...values) : null
	} catch {
		return null
	}
}

/** Builds the local HTTP file URL serving a study's quantized GGUF model to Chromium WebGPU. */
export function buildStudyModelUrl(fileOrigin: string, modelKey: StudyModelKey): string {
	return `${fileOrigin}/${modelKey === 'smollm2' ? 'smollm2.gguf' : 'qwen35.gguf'}`
}

/** Computes the lowercase 64-character SHA-256 hex digest of UTF-8 text. */
export function computeStudyTextSHA256(text: string): string {
	return createHash('sha256').update(text, 'utf8').digest('hex')
}

/** Computes the lowercase 64-character SHA-256 hex digest of raw bytes. */
export function computeStudyBytesSHA256(bytes: Uint8Array): string {
	return createHash('sha256').update(bytes).digest('hex')
}

/** Rounds a finite floating-point metric to six decimal places. */
export function roundStudyMetric(value: number): number {
	return Math.round(value * 1_000_000) / 1_000_000
}

/** Scans text for hosted-model attribution markers prohibited by `.orkestrel/infer/tenets.md`. */
export function findStudyHostedMarkers(text: string): readonly string[] {
	const lower = text.toLowerCase()
	const markers: readonly string[] = [
		'anthropic',
		'openai',
		'google',
		'xai',
		'claude',
		'chatgpt',
		'gpt-',
		'gemini',
		'grok',
	]
	return markers.filter((marker) => lower.includes(marker))
}

/** Decodes base64 UTF-8 bytes from browser RPC into an owned `Uint8Array<ArrayBuffer>`. */
export function decodeStudyBase64(encoded: string): Uint8Array<ArrayBuffer> {
	const raw = Buffer.from(encoded, 'base64')
	const copy = new Uint8Array(raw.byteLength)
	copy.set(raw)
	return copy
}

/** Encodes raw bytes into base64 for browser RPC transport. */
export function encodeStudyBase64(bytes: Uint8Array): string {
	return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64')
}

/** Validates that a nullable numeric RPC field is `null` or finite. */
export function assertNullableFiniteNumber(value: unknown, label: string): number | null {
	if (value === null) return null
	if (isFiniteNumber(value)) return value
	throw new Error(`Malformed WebGPU finetune ${label}: expected null or finite number.`)
}

/** Extracts finite probability entries from a judge answer record. */
export function extractStudyJudgeProbabilities(answer: unknown): Readonly<Record<string, number>> {
	if (!isRecord(answer) || !isRecord(answer['probabilities'])) return {}
	const entries: Array<readonly [string, number]> = []
	for (const [key, value] of Object.entries(answer['probabilities'])) {
		if (isFiniteNumber(value)) entries.push([key, value])
	}
	return Object.fromEntries(entries)
}

/** Validates and parses a WebGPU fine-tuning response from the Chromium worker page. */
export function parseStudyWebGpuFinetuneResult(value: unknown): StudyWebGpuFinetuneResult {
	if (
		!isRecord(value) ||
		!isStudySha256(value['base']) ||
		!isString(value['handle']) ||
		!isString(value['base64']) ||
		!isFiniteNumber(value['trainMs']) ||
		!isFiniteNumber(value['firstLoss']) ||
		!isFiniteNumber(value['lastLoss']) ||
		!isArray(value['held'])
	) {
		throw new Error('Malformed WebGPU finetune reply.')
	}
	const peakVramBytes = assertNullableFiniteNumber(value['peakVramBytes'], 'peakVramBytes')
	const meanStepMs = assertNullableFiniteNumber(value['meanStepMs'], 'meanStepMs')
	const meanAccumulateMs = assertNullableFiniteNumber(value['meanAccumulateMs'], 'meanAccumulateMs')
	const firstPreferenceLoss = value['firstPreferenceLoss']
	const lastPreferenceLoss = value['lastPreferenceLoss']
	const meanStepWinRate = value['meanStepWinRate']
	if (firstPreferenceLoss !== undefined && !isFiniteNumber(firstPreferenceLoss)) {
		throw new Error('Malformed WebGPU finetune firstPreferenceLoss.')
	}
	if (lastPreferenceLoss !== undefined && !isFiniteNumber(lastPreferenceLoss)) {
		throw new Error('Malformed WebGPU finetune lastPreferenceLoss.')
	}
	if (meanStepWinRate !== undefined && !isFiniteNumber(meanStepWinRate)) {
		throw new Error('Malformed WebGPU finetune meanStepWinRate.')
	}
	const held = value['held'].map((idx) => {
		if (!isNumber(idx)) throw new Error('Malformed WebGPU finetune held index.')
		return idx
	})
	return {
		base: value['base'],
		handle: value['handle'],
		bytes: decodeStudyBase64(value['base64']),
		trainMs: value['trainMs'],
		peakVramBytes,
		meanStepMs,
		meanAccumulateMs,
		firstLoss: value['firstLoss'],
		lastLoss: value['lastLoss'],
		...(firstPreferenceLoss === undefined ? {} : { firstPreferenceLoss }),
		...(lastPreferenceLoss === undefined ? {} : { lastPreferenceLoss }),
		...(meanStepWinRate === undefined ? {} : { meanStepWinRate }),
		held,
	}
}

/** Validates and parses a WebGPU `Trainer.execute` head fitting outcome. */
export function parseStudyWebGpuTrainHeadResult(value: unknown): StudyWebGpuTrainHeadResult {
	if (
		!isRecord(value) ||
		!isString(value['base']) ||
		!isString(value['base64']) ||
		!isNumber(value['trainMs']) ||
		!isStudyHeadRecordValue(value['record']) ||
		!isStudyTrainerLabelArray(value['labels']) ||
		!isStudyTrainerSelectionArray(value['selection']) ||
		!isArray(value['held'])
	) {
		throw new Error('Malformed WebGPU trainHead reply.')
	}
	const held = value['held'].map((idx) => {
		if (!isNumber(idx)) throw new Error('Malformed WebGPU trainHead held index.')
		return idx
	})
	return {
		base: value['base'],
		bytes: decodeStudyBase64(value['base64']),
		record: value['record'],
		labels: value['labels'],
		selection: value['selection'],
		held,
		trainMs: value['trainMs'],
	}
}

/** Validates and parses a WebGPU `calibrateHead` outcome. */
export function parseStudyWebGpuCalibrateHeadResult(
	value: unknown,
): StudyWebGpuCalibrateHeadResult {
	if (
		!isRecord(value) ||
		!isString(value['base']) ||
		!isString(value['base64']) ||
		!isFiniteNumber(value['calibrateMs']) ||
		!isStudyHeadRecordValue(value['record']) ||
		!isStudyCalibrationValue(value['before']) ||
		!isStudyCalibrationValue(value['calibration']) ||
		!isStudyTrainerLabelArray(value['labels'])
	) {
		throw new Error('Malformed WebGPU calibrateHead reply.')
	}
	return {
		base: value['base'],
		bytes: decodeStudyBase64(value['base64']),
		record: value['record'],
		before: value['before'],
		calibration: value['calibration'],
		labels: value['labels'],
		calibrateMs: value['calibrateMs'],
	}
}

/** Validates and parses a single `InferJudge(readout)` entry from Chromium RPC. */
export function parseStudyWebGpuJudgeEntry(value: unknown): StudyWebGpuJudgeEntry {
	if (
		!isRecord(value) ||
		!isString(value['id']) ||
		!isString(value['winner']) ||
		!isRecord(value['probabilities']) ||
		!isNumber(value['ms'])
	) {
		throw new Error('Malformed WebGPU judgeReadout entry.')
	}
	const entries: ReadonlyArray<readonly [string, number]> = Object.entries(
		value['probabilities'],
	).map(([key, rawProbability]) => {
		if (!isFiniteNumber(rawProbability)) {
			throw new Error(`Malformed probability for key ${key}.`)
		}
		return [key, rawProbability]
	})
	return {
		id: value['id'],
		winner: value['winner'],
		probabilities: Object.fromEntries(entries),
		ms: value['ms'],
	}
}

/** Validates and parses a WebGPU `InferJudge(readout)` batch outcome. */
export function parseStudyWebGpuJudgeOutcome(value: unknown): StudyWebGpuJudgeOutcome {
	if (
		!isRecord(value) ||
		!isString(value['base']) ||
		!isNumber(value['totalMs']) ||
		!isArray(value['items'])
	) {
		throw new Error('Malformed WebGPU judgeReadout reply.')
	}
	return {
		base: value['base'],
		totalMs: value['totalMs'],
		items: value['items'].map((item) => parseStudyWebGpuJudgeEntry(item)),
	}
}

/** Validates and parses a single generation entry from Chromium RPC. */
export function parseStudyWebGpuGenerateEntry(value: unknown): StudyWebGpuGenerateEntry {
	if (
		!isRecord(value) ||
		!isString(value['id']) ||
		!isString(value['text']) ||
		!isNumber(value['tokens']) ||
		!isNumber(value['ms'])
	) {
		throw new Error('Malformed WebGPU generate entry.')
	}
	return {
		id: value['id'],
		text: value['text'],
		tokens: value['tokens'],
		ms: value['ms'],
	}
}

/** Validates and parses a WebGPU generation batch outcome. */
export function parseStudyWebGpuGenerateOutcome(value: unknown): StudyWebGpuGenerateOutcome {
	if (
		!isRecord(value) ||
		!isString(value['base']) ||
		!isNumber(value['totalMs']) ||
		!isArray(value['items'])
	) {
		throw new Error('Malformed WebGPU generate reply.')
	}
	return {
		base: value['base'],
		totalMs: value['totalMs'],
		items: value['items'].map((item) => parseStudyWebGpuGenerateEntry(item)),
	}
}

/** Validates and parses a single pairwise NLL scoring entry from Chromium RPC. */
export function parseStudyWebGpuScorePairEntry(value: unknown): StudyWebGpuScorePairEntry {
	if (
		!isRecord(value) ||
		!isString(value['id']) ||
		!isFiniteNumber(value['chosenNll']) ||
		!isFiniteNumber(value['rejectedNll']) ||
		!isNumber(value['chosenTokens']) ||
		!isNumber(value['rejectedTokens']) ||
		!isFiniteNumber(value['margin']) ||
		typeof value['won'] !== 'boolean' ||
		!isNumber(value['ms'])
	) {
		throw new Error('Malformed WebGPU scorePairs entry.')
	}
	return {
		id: value['id'],
		chosenNll: value['chosenNll'],
		rejectedNll: value['rejectedNll'],
		chosenTokens: value['chosenTokens'],
		rejectedTokens: value['rejectedTokens'],
		margin: value['margin'],
		won: value['won'],
		ms: value['ms'],
	}
}

/** Validates and parses a WebGPU pairwise NLL scoring batch outcome. */
export function parseStudyWebGpuScorePairsOutcome(value: unknown): StudyWebGpuScorePairsOutcome {
	if (
		!isRecord(value) ||
		!isString(value['base']) ||
		!isNumber(value['totalMs']) ||
		!isArray(value['items'])
	) {
		throw new Error('Malformed WebGPU scorePairs reply.')
	}
	return {
		base: value['base'],
		totalMs: value['totalMs'],
		items: value['items'].map((item) => parseStudyWebGpuScorePairEntry(item)),
	}
}

/** Validates and parses a WebGPU embedding batch outcome. */
export function parseStudyWebGpuEmbedOutcome(value: unknown): StudyWebGpuEmbedOutcome {
	if (
		!isRecord(value) ||
		!isString(value['base']) ||
		!isNumber(value['totalMs']) ||
		!isArray(value['vectors'])
	) {
		throw new Error('Malformed WebGPU embed reply.')
	}
	const features = value['vectors'].map((row) => {
		if (!isArray(row) || !row.every(isFiniteNumber)) {
			throw new Error('Malformed WebGPU embedding vector.')
		}
		return Float32Array.from(row)
	})
	return {
		base: value['base'],
		totalMs: value['totalMs'],
		features,
	}
}

/** Sends one RPC request to the browser `studySharedGpu` bridge inside Playwright. */
export function dispatchStudySharedGpu(
	page: Page,
	request: Record<string, unknown>,
): Promise<unknown> {
	return page.evaluate((req) => {
		const bridge = Reflect.get(globalThis, 'studySharedGpu')
		if (typeof bridge !== 'object' || bridge === null) {
			throw new Error('Missing studySharedGpu browser bridge.')
		}
		const fn = Reflect.get(bridge, 'dispatch')
		if (typeof fn !== 'function') {
			throw new Error('Missing studySharedGpu.dispatch method.')
		}
		return fn.call(bridge, req)
	}, request)
}

/** Terminates an isolated `ollama serve` daemon and cleans its temporary model store directory. */
export async function cleanupStudySystemOneDaemon(
	child: ChildProcess,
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
 * Resolves the local Ollama `0.40.19` binary, preferring `STUDY_OLLAMA`, then the Scoop `ollama-full`
 * install that serves `/v1/systemone`, then the older Windows user path.
 */
export function resolveStudyOllamaExecutable(env: NodeJS.ProcessEnv = process.env): string {
	if (env['STUDY_OLLAMA'] !== undefined && env['STUDY_OLLAMA'].length > 0) {
		return resolveOllamaExecutable(env)
	}
	const scoopPath = join(homedir(), 'scoop', 'apps', 'ollama-full', 'current', 'ollama.exe')
	if (existsSync(scoopPath)) return scoopPath
	const windowsDefault = join(homedir(), 'AppData', 'Local', 'Programs', 'Ollama', 'ollama.exe')
	if (existsSync(windowsDefault)) return windowsDefault
	return resolveOllamaExecutable(env)
}

/**
 * Resolves the host Ollama store root containing `tev1:0.8b`.
 */
export function resolveStudyOllamaModelsRoot(env: NodeJS.ProcessEnv = process.env): string {
	const configured = env['OLLAMA_MODELS']
	return configured !== undefined && configured.length > 0
		? configured
		: join(homedir(), '.ollama', 'models')
}

/** Hard-links or copies an Ollama blob into an isolated temporary daemon directory. */
export function linkOrCopyBlob(sourcePath: string, targetPath: string): void {
	if (existsSync(targetPath)) return
	try {
		linkSync(sourcePath, targetPath)
	} catch {
		copyFileSync(sourcePath, targetPath)
	}
}

/** Collects distinct manifest config and layer digests from an Ollama manifest JSON object. */
export function collectManifestDigests(manifest: unknown): readonly string[] {
	if (!isRecord(manifest)) {
		throw new Error('Malformed tev1:0.8b Ollama manifest JSON.')
	}
	const digests: string[] = []
	const config = manifest['config']
	if (isRecord(config) && isString(config['digest'])) {
		digests.push(config['digest'])
	}
	const layers = manifest['layers']
	if (isArray(layers)) {
		for (const layer of layers) {
			if (isRecord(layer) && isString(layer['digest'])) {
				digests.push(layer['digest'])
			}
		}
	}
	return [...new Set(digests)]
}

/** Resolves host Ollama manifest path segments for a supported System-1 study model. */
export function resolveStudySystemOneManifests(model: string): {
	readonly v1: readonly string[]
	readonly v2?: readonly string[]
} {
	if (model === STUDY_TEV1_MODEL) {
		return { v1: STUDY_TEV1_MANIFEST_SEGMENTS, v2: STUDY_TEV1_MANIFEST_V2_SEGMENTS }
	}
	if (model === STUDY_MICA_MODEL) {
		return { v1: STUDY_MICA_MANIFEST_SEGMENTS }
	}
	throw new Error(
		`Unsupported System-1 study model ${JSON.stringify(model)}; expected ${STUDY_TEV1_MODEL} or ${STUDY_MICA_MODEL}.`,
	)
}

/**
 * Starts an ephemeral `ollama.exe serve` daemon on a dedicated non-`11434` loopback port,
 * hard-linking blobs from the host store without copying large model files or touching `~/.ollama/models`.
 */
export async function startStudySystemOneDaemon(
	options: StudySystemOneOptions = {},
): Promise<StudySystemOneDaemon> {
	const model = options.model ?? STUDY_TEV1_MODEL
	const device: StudySystemOneDevice = options.device ?? 'cpu'
	const env = options.env ?? process.env
	const executable = resolveStudyOllamaExecutable(env)
	const hostRoot = resolveStudyOllamaModelsRoot(env)
	const manifests = resolveStudySystemOneManifests(model)
	const hostManifest = join(hostRoot, ...manifests.v1)
	const hostManifestV2 = manifests.v2 === undefined ? undefined : join(hostRoot, ...manifests.v2)
	if (!existsSync(hostManifest)) {
		throw new Error(`Missing ${model} manifest at ${JSON.stringify(hostManifest)}.`)
	}
	const v1Digests = collectManifestDigests(parseJSON(readFileSync(hostManifest, 'utf8')))
	const v2Digests =
		hostManifestV2 !== undefined && existsSync(hostManifestV2)
			? collectManifestDigests(parseJSON(readFileSync(hostManifestV2, 'utf8')))
			: []
	const digests = [...new Set([...v1Digests, ...v2Digests])]
	const modelsDir = mkdtempSync(join(tmpdir(), 'orkestrel-study-systemone-'))
	const tempManifestDir = join(modelsDir, ...manifests.v1.slice(0, -1))
	const tempBlobsDir = join(modelsDir, 'blobs')
	mkdirSync(tempManifestDir, { recursive: true })
	mkdirSync(tempBlobsDir, { recursive: true })
	copyFileSync(hostManifest, join(modelsDir, ...manifests.v1))
	if (manifests.v2 !== undefined && hostManifestV2 !== undefined && existsSync(hostManifestV2)) {
		mkdirSync(join(modelsDir, ...manifests.v2.slice(0, -1)), { recursive: true })
		copyFileSync(hostManifestV2, join(modelsDir, ...manifests.v2))
	}
	for (const digest of digests) {
		const blobName = digest.replace(':', '-')
		const sourceBlob = join(hostRoot, 'blobs', blobName)
		if (!existsSync(sourceBlob)) {
			removeTree(modelsDir)
			throw new Error(`Missing ${model} blob ${JSON.stringify(sourceBlob)}.`)
		}
		linkOrCopyBlob(sourceBlob, join(tempBlobsDir, blobName))
	}

	const timeout = options.timeout ?? 30_000
	const port = await findEphemeralLoopbackPort()
	const origin = checkIsolatedOrigin(`http://127.0.0.1:${port}`)
	const childEnv: NodeJS.ProcessEnv =
		device === 'cpu'
			? {
					...env,
					OLLAMA_HOST: `127.0.0.1:${port}`,
					OLLAMA_MODELS: modelsDir,
					CUDA_VISIBLE_DEVICES: '-1',
					GGML_VK_VISIBLE_DEVICES: '-1',
				}
			: {
					...env,
					OLLAMA_HOST: `127.0.0.1:${port}`,
					OLLAMA_MODELS: modelsDir,
				}
	const child = spawn(executable, ['serve'], {
		env: childEnv,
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
			`isolated ${model} Ollama readiness at ${origin}`,
			async () => {
				if (child.exitCode !== null) {
					throw new Error(
						`Isolated ${model} Ollama exited with ${child.exitCode}: ${stderrTail.slice(-8).join('')}`,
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
		await cleanupStudySystemOneDaemon(child, modelsDir)
		throw error
	}

	const judge = createSystemOneJudge({
		url: origin,
		model,
		timeout: 120_000,
	})
	return {
		origin,
		modelsDir,
		model,
		device,
		judge,
		destroy: () => cleanupStudySystemOneDaemon(child, modelsDir),
	}
}

/**
 * Opens a headless Chromium WebGPU study session hosting local `SmolLM2-135M` and `Qwen3.5-0.8B`
 * GGUF models with `Finetuner`, `InferJudge(readout: true)`, `generate`, and `embed` endpoints.
 */
export async function openStudyWebGpuSession(): Promise<StudyWebGpuSession> {
	const files: Readonly<Record<string, string>> = {
		'/smollm2.gguf': resolveOllamaSmolLM2Path(),
		'/qwen35.gguf': resolveOllamaQwen35Path(),
	}
	const fileServer = createHttpServer((req, res) => {
		const filePath = files[req.url ?? '']
		if (filePath === undefined) {
			res.statusCode = 404
			res.end('not found')
			return
		}
		const size = statSync(filePath).size
		res.writeHead(200, {
			'content-type': 'application/octet-stream',
			'content-length': size,
			'access-control-allow-origin': '*',
		})
		createReadStream(filePath).pipe(res)
	})
	await new Promise<void>((resolveReady) => fileServer.listen(0, '127.0.0.1', () => resolveReady()))
	const address = fileServer.address()
	if (address === null || typeof address === 'string') {
		fileServer.close()
		throw new Error('Failed to bind local GGUF file server.')
	}
	const fileOrigin = `http://127.0.0.1:${address.port}`
	const vite: ViteDevServer = await createViteServer({
		configFile: false,
		root: STUDY_SHARED_WORKSPACE_ROOT,
		resolve: {
			alias: {
				'@src/core': join(STUDY_SHARED_WORKSPACE_ROOT, 'src/core/index.ts'),
				'@orkestrel/train': join(STUDY_SHARED_WORKSPACE_ROOT, 'src/core/index.ts'),
			},
		},
		optimizeDeps: { noDiscovery: true },
		publicDir: false,
		cacheDir: join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp/harness-vite'),
		logLevel: 'error',
		plugins: [
			{
				name: 'study-shared-webgpu-html',
				configureServer(server) {
					server.middlewares.use((req, res, next) => {
						if (req.url === '/' || req.url === '/index.html') {
							server.transformIndexHtml(req.url, STUDY_GPU_BROWSER_HTML).then((html) => {
								res.setHeader('content-type', 'text/html; charset=utf-8')
								res.end(html)
							}, next)
							return
						}
						next()
					})
				},
			},
		],
		server: {
			host: '127.0.0.1',
			port: 0,
			fs: { allow: [STUDY_SHARED_WORKSPACE_ROOT] },
			hmr: false,
			watch: null,
		},
	})
	await vite.listen()
	const viteOrigin = (vite.resolvedUrls?.local[0] ?? '').replace(/\/$/u, '')
	const launchOpts = resolveBrowser(resolvePinnedBrowser(), process.platform, process.env)
	const browser: Browser = await chromium.launch({
		headless: true,
		...(launchOpts.launchOptions ?? {}),
		args: ['--force_high_performance_gpu'],
	})
	const page: Page = await browser.newPage()
	page.on('pageerror', (error) => {
		console.error('[study-shared:pageerror]', error.message)
	})
	await page.goto(`${viteOrigin}/`, { waitUntil: 'load' })
	await page.waitForFunction('globalThis.studySharedGpuReady === true', undefined, {
		timeout: 60_000,
	})

	return {
		finetune: async (req) => {
			const baselineMiB = await sampleNvidiaVramMiB()
			const samplesMiB: number[] = baselineMiB === null ? [] : [baselineMiB]
			const timer =
				baselineMiB === null
					? undefined
					: setInterval(() => {
							void sampleNvidiaVramMiB().then((current) => {
								if (current !== null) {
									samplesMiB.push(current)
								}
							})
						}, 500)
			try {
				const parsed = parseStudyWebGpuFinetuneResult(
					await dispatchStudySharedGpu(page, {
						op: 'finetune',
						modelKey: req.modelKey,
						modelUrl: buildStudyModelUrl(fileOrigin, req.modelKey),
						mode: req.mode,
						rows: req.rows,
						...(req.adapter === undefined ? {} : { adapter: req.adapter }),
						...(req.section === undefined ? {} : { section: req.section }),
						...(req.preference === undefined ? {} : { preference: req.preference }),
						optimizer: req.optimizer,
						loop: req.loop,
					}),
				)
				const afterMiB = await sampleNvidiaVramMiB()
				if (afterMiB !== null) {
					samplesMiB.push(afterMiB)
				}
				const maxMiB = samplesMiB.reduce((best, sample) => Math.max(best, sample), 0)
				const measuredPeakVramBytes =
					baselineMiB === null
						? parsed.peakVramBytes
						: Math.max(0, maxMiB - baselineMiB) * 1024 * 1024
				return {
					...parsed,
					peakVramBytes: measuredPeakVramBytes,
				}
			} finally {
				if (timer !== undefined) clearInterval(timer)
			}
		},
		registerAdapter: async (bytes) => {
			const reply = await dispatchStudySharedGpu(page, {
				op: 'registerAdapter',
				base64: encodeStudyBase64(bytes),
			})
			if (!isRecord(reply) || !isString(reply['handle'])) {
				throw new Error('Malformed WebGPU registerAdapter reply.')
			}
			return reply['handle']
		},
		trainHead: async (req) =>
			parseStudyWebGpuTrainHeadResult(
				await dispatchStudySharedGpu(page, {
					op: 'trainHead',
					modelKey: req.modelKey,
					modelUrl: buildStudyModelUrl(fileOrigin, req.modelKey),
					depth: req.depth,
					limit: req.limit,
					question: req.question,
					...(req.target === undefined ? {} : { target: req.target }),
					...(req.folds === undefined ? {} : { folds: req.folds }),
					...(req.repeats === undefined ? {} : { repeats: req.repeats }),
					...(req.seed === undefined ? {} : { seed: req.seed }),
					...(req.penalties === undefined ? {} : { penalties: req.penalties }),
					...(req.handle === undefined ? {} : { handle: req.handle }),
					...(req.scale === undefined ? {} : { scale: req.scale }),
					rows: req.rows,
				}),
			),
		calibrateHead: async (req) =>
			parseStudyWebGpuCalibrateHeadResult(
				await dispatchStudySharedGpu(page, {
					op: 'calibrateHead',
					modelKey: req.modelKey,
					modelUrl: buildStudyModelUrl(fileOrigin, req.modelKey),
					limit: req.limit,
					headBase64: encodeStudyBase64(req.headBytes),
					question: req.question,
					...(req.target === undefined ? {} : { target: req.target }),
					...(req.handle === undefined ? {} : { handle: req.handle }),
					...(req.scale === undefined ? {} : { scale: req.scale }),
					rows: req.rows,
				}),
			),
		evalHead: async (req) =>
			parseStudyWebGpuJudgeOutcome(
				await dispatchStudySharedGpu(page, {
					op: 'evalHead',
					modelKey: req.modelKey,
					modelUrl: buildStudyModelUrl(fileOrigin, req.modelKey),
					limit: req.limit,
					headBase64: encodeStudyBase64(req.headBytes),
					...(req.handle === undefined ? {} : { handle: req.handle }),
					...(req.scale === undefined ? {} : { scale: req.scale }),
					strict: req.strict === true,
					items: req.items,
				}),
			),
		judgeReadout: async (req) =>
			parseStudyWebGpuJudgeOutcome(
				await dispatchStudySharedGpu(page, {
					op: 'judgeReadout',
					modelKey: req.modelKey,
					modelUrl: buildStudyModelUrl(fileOrigin, req.modelKey),
					...(req.handle === undefined ? {} : { handle: req.handle }),
					...(req.scale === undefined ? {} : { scale: req.scale }),
					limit: req.limit,
					strict: req.strict === true,
					items: req.items,
				}),
			),
		generate: async (req) =>
			parseStudyWebGpuGenerateOutcome(
				await dispatchStudySharedGpu(page, {
					op: 'generate',
					modelKey: req.modelKey,
					modelUrl: buildStudyModelUrl(fileOrigin, req.modelKey),
					...(req.handle === undefined ? {} : { handle: req.handle }),
					...(req.scale === undefined ? {} : { scale: req.scale }),
					limit: req.limit,
					strict: req.strict === true,
					items: req.items,
				}),
			),
		scorePairs: async (req) =>
			parseStudyWebGpuScorePairsOutcome(
				await dispatchStudySharedGpu(page, {
					op: 'scorePairs',
					modelKey: req.modelKey,
					modelUrl: buildStudyModelUrl(fileOrigin, req.modelKey),
					...(req.handle === undefined ? {} : { handle: req.handle }),
					...(req.scale === undefined ? {} : { scale: req.scale }),
					limit: req.limit,
					strict: req.strict === true,
					items: req.items,
				}),
			),
		embed: async (req) =>
			parseStudyWebGpuEmbedOutcome(
				await dispatchStudySharedGpu(page, {
					op: 'embed',
					modelKey: req.modelKey,
					modelUrl: buildStudyModelUrl(fileOrigin, req.modelKey),
					depth: req.depth,
					limit: req.limit,
					...(req.handle === undefined ? {} : { handle: req.handle }),
					states: req.states,
				}),
			),
		clear: async () => {
			await dispatchStudySharedGpu(page, { op: 'clear' })
		},
		destroy: async () => {
			await dispatchStudySharedGpu(page, { op: 'clear' }).catch(() => undefined)
			await browser.close()
			await vite.close()
			fileServer.close()
		},
	}
}

/**
 * Computes Brier score and binned Expected Calibration Error over predicted probability vectors
 * aligned with expected category keys.
 */
export function computeStudyCalibrationStats(
	distributions: ReadonlyArray<Readonly<Record<string, number>>>,
	expectedLabels: readonly string[],
	bins: number = STUDY_CALIBRATION_BINS,
): StudyCalibrationStats {
	if (distributions.length === 0 || distributions.length !== expectedLabels.length) {
		throw new Error('Calibration stats require non-empty aligned predictions and labels.')
	}
	const scored = distributions.map((probs, idx) => {
		const expected = expectedLabels[idx] ?? ''
		const entries = Object.entries(probs)
		const top = entries.reduce<[string, number]>(
			(best, entry) => (entry[1] > best[1] ? entry : best),
			['', Number.NEGATIVE_INFINITY],
		)
		const brier = entries.reduce(
			(sum, [label, prob]) => sum + (prob - (label === expected ? 1 : 0)) ** 2,
			0,
		)
		return {
			confidence: top[1],
			correct: top[0] === expected,
			brier,
		}
	})
	const brier = scored.reduce((sum, item) => sum + item.brier, 0) / scored.length
	const ece = Array.from({ length: bins }, (_, bin) =>
		scored.filter((item) => Math.min(bins - 1, Math.floor(item.confidence * bins)) === bin),
	).reduce((sum, group) => {
		if (group.length === 0) return sum
		const share = group.length / scored.length
		const accuracy = group.filter((item) => item.correct).length / group.length
		const confidence = group.reduce((acc, item) => acc + item.confidence, 0) / group.length
		return sum + share * Math.abs(accuracy - confidence)
	}, 0)
	return {
		brier: roundStudyMetric(brier),
		ece: roundStudyMetric(ece),
	}
}
