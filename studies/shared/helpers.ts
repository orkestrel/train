import type { ChildProcess } from 'node:child_process'
import type { IncomingMessage, ServerResponse } from 'node:http'
import type { Page } from 'playwright'
import type {
	StudyCalibrationStats,
	StudyHTTPBodyResult,
	StudyModelKey,
	StudyResumePlan,
	StudyResumeState,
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
	StudyWebGpuTrainHeadResult,
} from './types.ts'
import { createSystemOneJudge } from '@orkestrel/agent'
import {
	attempt,
	isArray,
	isBoolean,
	isFiniteNumber,
	isNonNegativeInteger,
	isNumber,
	isRecord,
	isSafeInteger,
	isString,
	isSuccess,
	parseJSON,
} from '@orkestrel/contract'
import { InferError, joinBytes, UTF8_ENCODER } from '@orkestrel/infer'
import { createNDJSONParser, renderNDJSON } from '@orkestrel/ndjson'
import { waitForCondition } from '@orkestrel/test'
import { removeTree, terminateChild, terminatePid } from '@orkestrel/test/server'
import { execFile, spawn, spawnSync } from 'node:child_process'
import { createHash, randomUUID } from 'node:crypto'
import {
	appendFileSync,
	copyFileSync,
	existsSync,
	linkSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	truncateSync,
} from 'node:fs'
import { mkdir, rename, rm, writeFile } from 'node:fs/promises'
import { homedir, tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { promisify } from 'node:util'
import {
	checkIsolatedOrigin,
	findEphemeralLoopbackPort,
	resolveOllamaExecutable,
} from '../../tests/setupOllama.ts'
import {
	STUDY_CALIBRATION_BINS,
	STUDY_HTTP_CHECKPOINT_MAX_BODY_BYTES,
	STUDY_HTTP_CONTENT_LENGTH_PATTERN,
	STUDY_MICA_MANIFEST_SEGMENTS,
	STUDY_MICA_MODEL,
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
	isStudyWebGpuGenerateEntry,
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
		!isArray(value['held'])
	) {
		throw new Error('Malformed WebGPU finetune reply.')
	}
	const peakVramBytes = assertNullableFiniteNumber(value['peakVramBytes'], 'peakVramBytes')
	const meanStepMs = assertNullableFiniteNumber(value['meanStepMs'], 'meanStepMs')
	const meanAccumulateMs = assertNullableFiniteNumber(value['meanAccumulateMs'], 'meanAccumulateMs')
	const firstLoss = value['firstLoss']
	const lastLoss = value['lastLoss']
	const step = value['step']
	const resumed = value['resumed']
	const firstPreferenceLoss = value['firstPreferenceLoss']
	const lastPreferenceLoss = value['lastPreferenceLoss']
	const meanStepWinRate = value['meanStepWinRate']
	if (firstLoss !== undefined && !isFiniteNumber(firstLoss)) {
		throw new Error('Malformed WebGPU finetune firstLoss.')
	}
	if (lastLoss !== undefined && !isFiniteNumber(lastLoss)) {
		throw new Error('Malformed WebGPU finetune lastLoss.')
	}
	if (step !== undefined && !isNonNegativeInteger(step)) {
		throw new Error('Malformed WebGPU finetune step.')
	}
	if (resumed !== undefined && !isBoolean(resumed)) {
		throw new Error('Malformed WebGPU finetune resumed flag.')
	}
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
		...(firstLoss === undefined ? {} : { firstLoss }),
		...(lastLoss === undefined ? {} : { lastLoss }),
		...(step === undefined ? {} : { step }),
		...(resumed === undefined ? {} : { resumed }),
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

/** Validates an optional HTTP body byte limit as a positive safe integer. */
export function resolveStudyMaxBodyBytes(
	limit: number | undefined,
	fallback: number = STUDY_HTTP_CHECKPOINT_MAX_BODY_BYTES,
): number {
	const value = limit ?? fallback
	if (!isSafeInteger(value) || value < 1) {
		throw new InferError(
			`Study HTTP maximum body limit must be a positive safe integer, received ${String(value)}.`,
			{ code: 'ARGUMENT', context: { limit: value } },
		)
	}
	return value
}

/** Extracts the URL pathname without any query component. */
export function readStudyRequestPathname(url: string | undefined): string {
	const raw = url ?? '/'
	const q = raw.indexOf('?')
	return q >= 0 ? raw.slice(0, q) : raw
}

/** Sends a plain-text HTTP error or refusal response, optionally closing and destroying the socket. */
export function sendStudyTextResponse(
	req: IncomingMessage,
	res: ServerResponse,
	status: number,
	message: string,
	closeSocket = false,
	extraHeaders?: Readonly<Record<string, string>>,
): void {
	if (res.headersSent) {
		if (closeSocket && !req.destroyed) req.destroy()
		return
	}
	res.statusCode = status
	res.setHeader('content-type', 'text/plain; charset=utf-8')
	if (extraHeaders !== undefined) {
		for (const [name, value] of Object.entries(extraHeaders)) {
			res.setHeader(name, value)
		}
	}
	if (closeSocket) {
		res.setHeader('connection', 'close')
		res.end(message, () => {
			if (!req.destroyed) req.destroy()
		})
		return
	}
	res.end(message)
}

/** Sends binary bytes with `200` status and explicit `Content-Length`. */
export function sendStudyBytesResponse(
	res: ServerResponse,
	contentType: string,
	bytes: Uint8Array<ArrayBuffer>,
): void {
	res.statusCode = 200
	res.setHeader('content-type', contentType)
	res.setHeader('content-length', String(bytes.byteLength))
	res.end(bytes)
}

/** Serializes a JSON value with explicit status code and `Content-Length`. */
export function sendStudyJSONResponse(res: ServerResponse, status: number, payload: unknown): void {
	const body = UTF8_ENCODER.encode(JSON.stringify(payload))
	res.statusCode = status
	res.setHeader('content-type', 'application/json; charset=utf-8')
	res.setHeader('content-length', String(body.byteLength))
	res.end(body)
}

/**
 * Reads an incoming Node HTTP body up to `maxBytes`, enforcing strict single-header
 * `Content-Length` framing, exact declared-length completion, and client abort propagation.
 */
export function readStudyHTTPBody(
	req: IncomingMessage,
	maxBytes: number,
): Promise<StudyHTTPBodyResult> {
	const limit = resolveStudyMaxBodyBytes(maxBytes)
	const rawLength = req.headers['content-length']
	const declaredLengthBox: { value?: number } = {}
	if (rawLength !== undefined) {
		if (Array.isArray(rawLength) || !STUDY_HTTP_CONTENT_LENGTH_PATTERN.test(rawLength)) {
			return Promise.resolve({
				ok: false,
				status: 400,
				message: 'Invalid content-length header.',
				aborted: false,
			})
		}
		const parsedLength = Number(rawLength)
		if (!Number.isSafeInteger(parsedLength) || parsedLength < 0) {
			return Promise.resolve({
				ok: false,
				status: 400,
				message: 'Invalid content-length header.',
				aborted: false,
			})
		}
		if (parsedLength > limit) {
			return Promise.resolve({
				ok: false,
				status: 413,
				message: `Request body length ${parsedLength} exceeds ${limit} bytes.`,
				aborted: false,
			})
		}
		declaredLengthBox.value = parsedLength
	}
	return new Promise((resolvePromise, rejectPromise) => {
		const chunks: Array<Uint8Array<ArrayBuffer>> = []
		const totalBox = { bytes: 0 }
		const controller = new AbortController()
		req.on('aborted', () => {
			if (controller.signal.aborted) return
			controller.abort()
			resolvePromise({ ok: false, aborted: true })
		})
		req.on('close', () => {
			if (controller.signal.aborted || req.complete) return
			controller.abort()
			resolvePromise({ ok: false, aborted: true })
		})
		req.on('data', (chunk: unknown) => {
			if (controller.signal.aborted) return
			const part =
				typeof chunk === 'string'
					? UTF8_ENCODER.encode(chunk)
					: chunk instanceof Uint8Array
						? Uint8Array.from(chunk)
						: undefined
			if (part === undefined) {
				controller.abort()
				req.pause()
				resolvePromise({
					ok: false,
					status: 400,
					message: 'Unsupported request body chunk type.',
					aborted: false,
				})
				return
			}
			if (totalBox.bytes + part.byteLength > limit) {
				controller.abort()
				req.pause()
				resolvePromise({
					ok: false,
					status: 413,
					message: `Streaming request body exceeds ${limit} bytes.`,
					aborted: false,
				})
				return
			}
			chunks.push(part)
			totalBox.bytes += part.byteLength
		})
		req.on('end', () => {
			if (controller.signal.aborted) return
			controller.abort()
			if (declaredLengthBox.value !== undefined && totalBox.bytes !== declaredLengthBox.value) {
				resolvePromise({
					ok: false,
					status: 400,
					message: `Request body ended after ${totalBox.bytes} bytes, expected ${declaredLengthBox.value}.`,
					aborted: false,
				})
				return
			}
			resolvePromise({ ok: true, bytes: joinBytes(chunks) })
		})
		req.on('error', (error) => {
			if (controller.signal.aborted) return
			controller.abort()
			rejectPromise(error)
		})
	})
}

/**
 * Writes a file atomically through an exclusive sibling `.part` temporary file and `rename`,
 * removing any leftover `.part` file on error.
 */
export async function writeStudyFileAtomic(
	filePath: string,
	content: Uint8Array | string,
): Promise<void> {
	await mkdir(dirname(filePath), { recursive: true })
	const partPath = `${filePath}.${process.pid}.${randomUUID()}.part`
	try {
		await writeFile(partPath, content, {
			flag: 'wx',
			...(typeof content === 'string' ? { encoding: 'utf8' } : {}),
		})
		await rename(partPath, filePath)
	} catch (error) {
		await rm(partPath, { force: true, maxRetries: 3 }).catch(() => undefined)
		throw error
	}
}

/**
 * Reads completed evaluation progress entries from an NDJSON log through `@orkestrel/ndjson`.
 * Refuses corrupt interior lines or malformed entries with `InferError('FORMAT')`, while
 * tolerating a single incomplete unterminated trailing line left by a mid-write kill.
 */
export function readStudyEvaluationProgress(
	filePath: string,
): ReadonlyMap<string, StudyWebGpuGenerateEntry> {
	const out = new Map<string, StudyWebGpuGenerateEntry>()
	if (!existsSync(filePath)) return out
	const text = readFileSync(filePath, 'utf8')
	if (text.length === 0) return out
	const parser = createNDJSONParser({ strict: true })
	const parsedComplete = attempt(() => parser.parse(text))
	if (!isSuccess(parsedComplete)) {
		throw new InferError(`Corrupt interior record in evaluation progress log ${filePath}.`, {
			code: 'FORMAT',
			cause: parsedComplete.error,
			context: { filePath },
		})
	}
	for (const record of parsedComplete.value) {
		if (!isStudyWebGpuGenerateEntry(record)) {
			throw new InferError(`Invalid evaluation progress entry in ${filePath}.`, {
				code: 'FORMAT',
				context: { filePath },
			})
		}
		out.set(record.id, record)
	}
	const flushedTail = attempt(() => parser.flush())
	if (isSuccess(flushedTail)) {
		for (const record of flushedTail.value) {
			if (!isStudyWebGpuGenerateEntry(record)) {
				throw new InferError(`Invalid trailing evaluation progress entry in ${filePath}.`, {
					code: 'FORMAT',
					context: { filePath },
				})
			}
			out.set(record.id, record)
		}
	}
	return out
}

/**
 * Appends validated evaluation progress entries as NDJSON lines, healing any missing trailing
 * newline or truncated partial trailing line before appending.
 */
export function appendStudyEvaluationProgress(
	filePath: string,
	entries: readonly StudyWebGpuGenerateEntry[],
): void {
	for (const entry of entries) {
		if (!isStudyWebGpuGenerateEntry(entry)) {
			throw new InferError('Cannot append malformed evaluation progress entry.', {
				code: 'ARGUMENT',
			})
		}
	}
	if (existsSync(filePath)) {
		readStudyEvaluationProgress(filePath)
		const raw = readFileSync(filePath)
		if (raw.byteLength > 0 && raw[raw.byteLength - 1] !== 0x0a) {
			const lastNewline = raw.lastIndexOf(0x0a)
			const tailText = raw.subarray(lastNewline + 1).toString('utf8')
			const tailParser = createNDJSONParser({ strict: true })
			const parsedTail = attempt(() => [...tailParser.parse(tailText), ...tailParser.flush()])
			const validTail =
				isSuccess(parsedTail) &&
				parsedTail.value.length === 1 &&
				isStudyWebGpuGenerateEntry(parsedTail.value[0])
			if (validTail) {
				appendFileSync(filePath, '\n', 'utf8')
			} else {
				truncateSync(filePath, lastNewline + 1)
			}
		}
	}
	if (entries.length === 0) return
	mkdirSync(dirname(filePath), { recursive: true })
	const serialized = renderNDJSON(entries.map((entry) => ({ ...entry })))
	appendFileSync(filePath, serialized, 'utf8')
}

/** Resolves the deterministic train/eval resume stage from inspected filesystem state. */
export function resolveStudyResumePlan(state: StudyResumeState): StudyResumePlan {
	if (!state.resume) {
		return {
			stage: 'trainFresh',
			progress: 'clear',
			action: 'execute',
			reason: 'Fresh run requested (--fresh); clearing cached artifacts and restarting training.',
		}
	}
	if (
		state.adapter === 'corrupt' ||
		state.adapter === 'mismatched' ||
		state.metadata === 'corrupt' ||
		state.metadata === 'mismatched'
	) {
		return {
			stage: 'refuse',
			progress: 'refuse',
			action: 'refuse',
			reason:
				'Persisted adapter or training metadata is corrupt or mismatched; pass --fresh to rebuild.',
		}
	}
	if (
		(state.adapter === 'valid' && state.metadata === 'absent') ||
		(state.adapter === 'absent' && state.metadata === 'valid')
	) {
		return {
			stage: 'refuse',
			progress: 'refuse',
			action: 'refuse',
			reason:
				'Found partial adapter/metadata pair on disk without its verified counterpart; pass --fresh.',
		}
	}
	if (state.adapter === 'absent' && state.metadata === 'absent') {
		if (state.checkpoint === 'final') {
			return {
				stage: 'exportOnly',
				progress: 'clear',
				action: 'execute',
				reason:
					'Found final training checkpoint without exported adapter; completing adapter export.',
			}
		}
		if (state.checkpoint === 'partial') {
			return {
				stage: 'trainResume',
				progress: 'clear',
				action: 'execute',
				reason: 'Resuming interrupted training from verified step checkpoint.',
			}
		}
		return {
			stage: 'trainFresh',
			progress: 'clear',
			action: 'execute',
			reason: 'No persisted checkpoint or adapter found; starting fresh training.',
		}
	}
	if (state.progress === 'corruptInterior') {
		return {
			stage: 'refuse',
			progress: 'refuse',
			action: 'refuse',
			reason:
				'Evaluation progress log contains a corrupt interior record; inspect log or pass --fresh.',
		}
	}
	if (state.progress === 'complete') {
		return {
			stage: 'evalDone',
			progress: 'loadComplete',
			action: 'execute',
			reason: 'Verified adapter, metadata, and complete evaluation progress loaded from disk.',
		}
	}
	if (state.progress === 'truncatedTail') {
		return {
			stage: 'evalResume',
			progress: 'loadPartial',
			action: 'heal',
			reason:
				'Verified adapter and metadata found; healing truncated trailing NDJSON line before resume.',
		}
	}
	if (state.progress === 'partial') {
		return {
			stage: 'evalResume',
			progress: 'loadPartial',
			action: 'execute',
			reason: 'Verified adapter and metadata found; resuming evaluation from cached rows.',
		}
	}
	return {
		stage: 'evalResume',
		progress: 'clear',
		action: 'execute',
		reason: 'Verified adapter and metadata found; starting evaluation.',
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
