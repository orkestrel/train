import type {
	AdapterInterface,
	AdapterPair,
	AdapterTarget,
	Architecture,
	BackboneInterface,
	Digest,
	HeadWeights,
	TokenSpan,
} from '@orkestrel/infer'
import type { FinetuneRow, HeadTraceResult, MergeGGUFOptions } from '@src/core'
import type { Browser, LaunchOptions, Page } from 'playwright'
import type { ViteDevServer } from 'vite'
import type { StudyPromptSpec, StudyRecordRow } from '../studies/records/index.ts'
import { isArray, isNumber, isRecord, isString, parseJSON, seededRandom } from '@orkestrel/contract'
import {
	Adapter,
	ADAPTER_TARGET_SPECS,
	computeMixers,
	computeTensorDimensions,
	createBackbone,
	createThreadExecutor,
	importBase,
	MemorySource,
	readAdapter,
	readArchitecture,
	readGGUF,
} from '@orkestrel/infer'
import { createFileSource, createNodeThreadHost } from '@orkestrel/infer/server'
import { checkRowProvenance, ggufToPEFT, mergeGGUF, peftToGGUF, writeByteSink } from '@src/core'
import { buildFileByteSink } from '@src/server'
import { createReadStream, existsSync, readFileSync, statSync } from 'node:fs'
import { open } from 'node:fs/promises'
import { createServer as createHttpServer } from 'node:http'
import { homedir } from 'node:os'
import { join, resolve } from 'node:path'
import { chromium } from 'playwright'
import { createServer as createViteServer } from 'vite'
import { resolveBrowser, resolvePinnedBrowser } from '../configs/browsers.js'
import {
	computeStudyWordOverlap,
	generateStudyGreedyText,
	matchesStudyVerdictPolarity,
	parseStudyVerdictOutput,
	STUDY_RECORDS_REWORD_MAX_TOKENS,
	STUDY_RECORDS_VERDICT_MAX_TOKENS,
} from '../studies/records/index.ts'
import { roundStudyMetric } from '../studies/shared/index.ts'
import { srcBrowser } from '../vite.config.js'
import { viewBytes } from './setup.js'
import { TRAIN_WORKSPACE_ROOT } from './setupServer.js'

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

/** Summarizes byte size, peak RSS, RSS delta, and write count for one streaming GGUF merge. */
export interface MergeMeasurement {
	readonly bytes: number
	readonly baseBytes: number
	readonly sizeRatio: number
	readonly rssDelta: number
	readonly peakRss: number
	readonly writes: number
}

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

/** Streams a merged GGUF write while measuring output size, write count, RSS delta, and peak RSS. */
export async function measureMergeGGUFStream(
	sourcePath: string,
	outputPath: string,
	options: Omit<MergeGGUFOptions, 'source'>,
): Promise<MergeMeasurement> {
	const baseBytes = statSync(sourcePath).size
	const startRss = process.memoryUsage().rss
	const metrics = { peakRss: startRss, writes: 0 }
	const handle = await open(outputPath, 'wx')
	const fileSink = buildFileByteSink(handle)
	await writeByteSink(
		mergeGGUF({
			source: await createFileSource(sourcePath),
			...options,
		}),
		{
			async write(chunk) {
				await fileSink.write(chunk)
				metrics.writes += 1
				metrics.peakRss = Math.max(metrics.peakRss, process.memoryUsage().rss)
			},
			close: () => fileSink.close(),
			abort: (reason) => fileSink.abort?.(reason),
		},
	)
	const bytes = statSync(outputPath).size
	return {
		bytes,
		baseBytes,
		sizeRatio: roundStudyMetric(bytes / baseBytes),
		rssDelta: metrics.peakRss - startRss,
		peakRss: metrics.peakRss,
		writes: metrics.writes,
	}
}

const STUDY_GPU_BROWSER_HTML = `<!doctype html><html><body><script type="module">
import * as learn from '@orkestrel/infer'
import * as train from '@src/core'

const models = new Map()
const artifacts = new Map()
let nextArtifactId = 1

function encodeBase64(bytes) {
	const chunkSize = 0x8000
	const parts = []
	for (let i = 0; i < bytes.byteLength; i += chunkSize) {
		parts.push(String.fromCharCode(...bytes.subarray(i, Math.min(i + chunkSize, bytes.byteLength))))
	}
	return btoa(parts.join(''))
}

function decodeBase64(text) {
	const bin = atob(text)
	const out = new Uint8Array(bin.length)
	for (let i = 0; i < bin.length; i += 1) out[i] = bin.charCodeAt(i)
	return out
}

function parseVerdict(output) {
	const m = output.trim().match(/^[A-Za-z]+/)
	const tok = m && m[0] ? m[0].toLowerCase() : null
	return tok === 'met' || tok === 'unmet' ? tok : null
}

function wordOverlap(predicted, expected) {
	const a = new Set(predicted.toLowerCase().match(/[a-z0-9]+/g) ?? [])
	const b = new Set(expected.toLowerCase().match(/[a-z0-9]+/g) ?? [])
	if (a.size === 0 || b.size === 0) return 0
	let shared = 0
	for (const w of a) if (b.has(w)) shared += 1
	return Math.round(((2 * shared) / (a.size + b.size)) * 1_000_000) / 1_000_000
}

async function ensureModel(key, url, limit) {
	const cached = models.get(key)
	if (cached !== undefined && cached.limit >= limit) return cached
	if (cached !== undefined && cached.backbone !== undefined) {
		await cached.backbone.destroy()
	}
	const buf = new Uint8Array(await (await fetch(url)).arrayBuffer())
	const digest = await learn.digestBytes(buf)
	const header = learn.readGGUFHeader(buf)
	const architecture = learn.readArchitecture(header.metadata)
	const tokenizer = learn.createTokenizer(header.metadata)
	const weights = learn.computeWeightLayout(architecture, limit, header.tensors)
	const pages = Math.ceil(weights.length / learn.MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	learn.writeWeights(memory, buf, header, weights)
	const entry = { buf, digest, architecture, tokenizer, weights, memory, limit, backbone: undefined }
	models.set(key, entry)
	return entry
}

async function ensureForwardBackbone(entry) {
	if (entry.backbone !== undefined) return entry.backbone
	entry.backbone = await learn.createBackbone(new learn.MemorySource(entry.buf), {
		executor: learn.createSerialExecutor(),
		forward: (opts, sig) =>
			learn.createGraphicsForward(
				{ ...opts, request: { powerPreference: 'high-performance' } },
				sig,
			),
		strict: false,
		limit: entry.limit,
	})
	return entry.backbone
}

async function releaseForwardBackbone(entry) {
	if (entry.backbone !== undefined) {
		const bb = entry.backbone
		entry.backbone = undefined
		await bb.destroy()
	}
}

async function runTraceSections(req) {
	const entry = await ensureModel(req.modelKey, req.modelUrl, req.limit)
	await releaseForwardBackbone(entry)
	const spans = train.admitFinetuneRows(req.rows, entry.tokenizer, req.limit)
	const backward = await learn.createGraphicsBackward({
		context: { memory: entry.memory, strict: false, architecture: entry.architecture, limit: req.limit },
		weights: entry.weights,
		base: entry.digest,
		request: { powerPreference: 'high-performance' },
	})
	try {
		const trace = await train.traceSections({
			backward,
			architecture: entry.architecture,
			examples: spans,
			targets: req.targets,
		})
		return {
			total: trace.total,
			fisher: trace.fisher,
			coherence: trace.coherence,
			blocks: trace.blocks.map((b) => ({
				layer: b.layer,
				norm: b.norm,
				fisher: b.fisher,
				coherence: b.coherence,
			})),
		}
	} finally {
		await backward.destroy()
	}
}

async function runFinetune(req) {
	const entry = await ensureModel(req.modelKey, req.modelUrl, req.loop.limit)
	await releaseForwardBackbone(entry)
	const backward = await learn.createGraphicsBackward({
		context: { memory: entry.memory, strict: false, architecture: entry.architecture, limit: req.loop.limit },
		weights: entry.weights,
		base: entry.digest,
		request: { powerPreference: 'high-performance' },
	})
	try {
		const t0 = performance.now()
		const result = await new train.Finetuner({
			mode: req.mode,
			backward,
			tokenizer: entry.tokenizer,
			architecture: entry.architecture,
			base: entry.digest,
			rows: req.rows,
			...(req.adapter === undefined ? {} : { adapter: req.adapter }),
			...(req.section === undefined ? {} : { section: req.section }),
			optimizer: req.optimizer,
			loop: req.loop,
		}).execute()
		const trainMs = Math.round(performance.now() - t0)
		const handle = 'art-' + String(nextArtifactId)
		nextArtifactId += 1
		artifacts.set(handle, {
			mode: req.mode,
			adapter: result.adapter,
			section: result.section,
		})
		return {
			handle,
			base64: encodeBase64(result.bytes),
			trainMs,
			firstLoss: result.history[0] ? result.history[0].loss : 0,
			lastLoss: result.history.length > 0 ? result.history[result.history.length - 1].loss : 0,
			held: [...result.held],
		}
	} finally {
		await backward.destroy()
	}
}

async function runRegisterAdapter(req) {
	const bytes = decodeBase64(req.base64)
	const adapter = new learn.Adapter(await learn.readAdapter(new learn.MemorySource(bytes)))
	const handle = 'art-' + String(nextArtifactId)
	nextArtifactId += 1
	artifacts.set(handle, { mode: 'adapter', adapter, section: undefined })
	return { handle }
}

async function runEvaluate(req) {
	const entry = await ensureModel(req.modelKey, req.modelUrl, req.limit)
	const bb = await ensureForwardBackbone(entry)
	await bb.adapt?.(undefined)
	await bb.section?.(undefined)
	if (req.handle !== undefined) {
		const stored = artifacts.get(req.handle)
		if (stored === undefined) throw new Error('Missing GPU artifact ' + req.handle)
		if (stored.mode === 'adapter' && stored.adapter !== undefined) {
			const target = req.scale === undefined ? stored.adapter : stored.adapter.scaled(req.scale)
			await bb.adapt?.(target)
		} else if (stored.mode === 'section' && stored.section !== undefined) {
			await bb.section?.(stored.section)
		}
	}
	const verdictPredictions = []
	let verdictCorrect = 0
	let verdictParseable = 0
	for (const row of req.verdicts ?? []) {
		const ids = bb.tokenizer.encode(row.prompt)
		const logits = await bb.predict(ids)
		let best = 0
		for (let i = 1; i < logits.length; i += 1) {
			if (logits[i] > logits[best]) best = i
		}
		let parsed = parseVerdict(bb.tokenizer.decode([best]))
		if (parsed === null) {
			const outIds = []
			for await (const tok of bb.generate(ids, { limit: req.verdictMaxTokens })) {
				outIds.push(tok)
				const decoded = bb.tokenizer.decode(outIds)
				if (/^\\s*(?:met|unmet)[^A-Za-z]/i.test(decoded) || outIds.length >= req.verdictMaxTokens) break
			}
			parsed = parseVerdict(bb.tokenizer.decode(outIds))
		}
		verdictPredictions.push(parsed ?? 'unparseable')
		if (parsed !== null) verdictParseable += 1
		if (parsed === row.label) verdictCorrect += 1
	}
	let rewordOverlapSum = 0
	const rewordCount = (req.rewords ?? []).length
	for (const row of req.rewords ?? []) {
		const ids = bb.tokenizer.encode(row.prompt)
		const outIds = []
		for await (const tok of bb.generate(ids, { limit: req.rewordMaxTokens })) {
			outIds.push(tok)
			if (outIds.length >= req.rewordMaxTokens) break
		}
		rewordOverlapSum += wordOverlap(bb.tokenizer.decode(outIds), row.expected)
	}
	let promptExact = 0
	for (const spec of req.prompts ?? []) {
		const promptIds = bb.tokenizer.encode(spec.prompt)
		const fullIds = bb.tokenizer.encode(spec.prompt + spec.target)
		const target0 = fullIds[promptIds.length]
		const logits = await bb.predict(promptIds)
		let best = 0
		for (let i = 1; i < logits.length; i += 1) {
			if (logits[i] > logits[best]) best = i
		}
		if (best === target0) promptExact += 1
	}
	await bb.adapt?.(undefined)
	await bb.section?.(undefined)
	const verdictTotal = (req.verdicts ?? []).length
	return {
		verdictPredictions,
		verdictCorrect,
		verdictAccuracy: verdictTotal === 0 ? 0 : Math.round((verdictCorrect / verdictTotal) * 1_000_000) / 1_000_000,
		verdictParseable,
		verdictParseableRate: verdictTotal === 0 ? 0 : Math.round((verdictParseable / verdictTotal) * 1_000_000) / 1_000_000,
		rewordMeanOverlap: rewordCount === 0 ? 0 : Math.round((rewordOverlapSum / rewordCount) * 1_000_000) / 1_000_000,
		promptExact,
	}
}

async function runClear() {
	for (const entry of models.values()) {
		await releaseForwardBackbone(entry)
	}
	models.clear()
	artifacts.clear()
	return { ok: true }
}

globalThis.studyGpu = {
	async dispatch(req) {
		if (req.op === 'traceSections') return runTraceSections(req)
		if (req.op === 'finetune') return runFinetune(req)
		if (req.op === 'registerAdapter') return runRegisterAdapter(req)
		if (req.op === 'evaluate') return runEvaluate(req)
		if (req.op === 'clear') return runClear()
		throw new Error('Unknown studyGpu op ' + String(req.op))
	},
}
globalThis.studyGpuReady = true
</script></body></html>`

/** Summarizes a WebGPU `traceSections` response. */
export interface StudyGpuTraceResult {
	readonly total: number
	readonly fisher: number
	readonly coherence: number
	readonly blocks: ReadonlyArray<{
		readonly layer: number
		readonly norm: number
		readonly fisher: number
		readonly coherence: number
	}>
}

/** Summarizes a WebGPU `finetune` response. */
export interface StudyGpuFinetuneResult {
	readonly handle: string
	readonly bytes: Uint8Array<ArrayBuffer>
	readonly trainMs: number
	readonly firstLoss: number
	readonly lastLoss: number
	readonly held: readonly number[]
}

/** Summarizes a WebGPU `evaluate` response. */
export interface StudyGpuEvaluateResult {
	readonly verdictPredictions: readonly string[]
	readonly verdictCorrect: number
	readonly verdictAccuracy: number
	readonly verdictParseable: number
	readonly verdictParseableRate: number
	readonly rewordMeanOverlap: number
	readonly promptExact: number
}

/** Exposes one headless WebGPU Chromium session driving `traceSections`, `finetune`, and `evaluate`. */
export interface StudyWebGpuSession {
	readonly traceSections: (options: {
		readonly modelKey: 'smollm2' | 'qwen35'
		readonly rows: readonly FinetuneRow[]
		readonly targets: readonly string[]
		readonly limit: number
	}) => Promise<StudyGpuTraceResult>
	readonly finetune: (options: {
		readonly modelKey: 'smollm2' | 'qwen35'
		readonly mode: 'adapter' | 'section'
		readonly rows: readonly FinetuneRow[]
		readonly adapter?: {
			readonly rank: number
			readonly alpha: number
			readonly targets: readonly string[]
		}
		readonly section?: {
			readonly blocks?: number
			readonly interval?: number
			readonly layers?: readonly number[]
			readonly targets: readonly string[]
			readonly norms: boolean
			readonly format: 'F32' | 'BF16' | 'Q8_0'
		}
		readonly optimizer: {
			readonly rate: number
			readonly warmup: number
			readonly schedule: 'cosine' | 'constant'
			readonly clip: number
			readonly decay: number
		}
		readonly loop: {
			readonly epochs: number
			readonly batch: number
			readonly steps: number
			readonly segment: number
			readonly limit: number
			readonly seed: number
			readonly folds?: number
			readonly fold?: number
		}
	}) => Promise<StudyGpuFinetuneResult>
	readonly registerAdapter: (bytes: Uint8Array<ArrayBuffer>) => Promise<string>
	readonly evaluate: (options: {
		readonly modelKey: 'smollm2' | 'qwen35'
		readonly handle?: string
		readonly scale?: number
		readonly limit: number
		readonly verdicts?: readonly StudyRecordRow[]
		readonly rewords?: readonly StudyRecordRow[]
		readonly prompts?: readonly StudyPromptSpec[]
	}) => Promise<StudyGpuEvaluateResult>
	readonly clear: () => Promise<void>
	readonly destroy: () => Promise<void>
}

function decodeBase64ToBytes(encoded: string): Uint8Array<ArrayBuffer> {
	const raw = Buffer.from(encoded, 'base64')
	const copy = new Uint8Array(raw.byteLength)
	copy.set(raw)
	return copy
}

function encodeBytesToBase64(bytes: Uint8Array): string {
	return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64')
}

function parseGpuTraceResult(value: unknown): StudyGpuTraceResult {
	if (
		!isRecord(value) ||
		!isNumber(value['total']) ||
		!isNumber(value['fisher']) ||
		!isNumber(value['coherence']) ||
		!isArray(value['blocks'])
	) {
		throw new Error('Malformed GPU traceSections reply.')
	}
	const blocks = value['blocks'].map((entry) => {
		if (
			!isRecord(entry) ||
			!isNumber(entry['layer']) ||
			!isNumber(entry['norm']) ||
			!isNumber(entry['fisher']) ||
			!isNumber(entry['coherence'])
		) {
			throw new Error('Malformed GPU traceSections block entry.')
		}
		return {
			layer: entry['layer'],
			norm: entry['norm'],
			fisher: entry['fisher'],
			coherence: entry['coherence'],
		}
	})
	return {
		total: value['total'],
		fisher: value['fisher'],
		coherence: value['coherence'],
		blocks,
	}
}

function parseGpuFinetuneResult(value: unknown): StudyGpuFinetuneResult {
	if (
		!isRecord(value) ||
		!isString(value['handle']) ||
		!isString(value['base64']) ||
		!isNumber(value['trainMs']) ||
		!isNumber(value['firstLoss']) ||
		!isNumber(value['lastLoss']) ||
		!isArray(value['held'])
	) {
		throw new Error('Malformed GPU finetune reply.')
	}
	const held = value['held'].map((idx) => {
		if (!isNumber(idx)) throw new Error('Malformed GPU finetune held index.')
		return idx
	})
	return {
		handle: value['handle'],
		bytes: decodeBase64ToBytes(value['base64']),
		trainMs: value['trainMs'],
		firstLoss: value['firstLoss'],
		lastLoss: value['lastLoss'],
		held,
	}
}

function parseGpuEvaluateResult(value: unknown): StudyGpuEvaluateResult {
	if (
		!isRecord(value) ||
		!isArray(value['verdictPredictions']) ||
		!isNumber(value['verdictCorrect']) ||
		!isNumber(value['verdictAccuracy']) ||
		!isNumber(value['verdictParseable']) ||
		!isNumber(value['verdictParseableRate']) ||
		!isNumber(value['rewordMeanOverlap']) ||
		!isNumber(value['promptExact'])
	) {
		throw new Error('Malformed GPU evaluate reply.')
	}
	const verdictPredictions = value['verdictPredictions'].map((item) => {
		if (!isString(item)) throw new Error('Malformed GPU verdict prediction.')
		return item
	})
	return {
		verdictPredictions,
		verdictCorrect: value['verdictCorrect'],
		verdictAccuracy: value['verdictAccuracy'],
		verdictParseable: value['verdictParseable'],
		verdictParseableRate: value['verdictParseableRate'],
		rewordMeanOverlap: value['rewordMeanOverlap'],
		promptExact: value['promptExact'],
	}
}

function buildStudyModelUrl(fileOrigin: string, key: 'smollm2' | 'qwen35'): string {
	return `${fileOrigin}/${key === 'smollm2' ? 'smollm2.gguf' : 'qwen35.gguf'}`
}

function dispatchStudyGpu(page: Page, payload: Record<string, unknown>): Promise<unknown> {
	return page.evaluate(`globalThis.studyGpu.dispatch(${JSON.stringify(payload)})`)
}

/** Opens a headless WebGPU Chromium session serving local GGUF model files over loopback. */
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
	const project = srcBrowser()
	const vite: ViteDevServer = await createViteServer({
		configFile: false,
		root: TRAIN_WORKSPACE_ROOT,
		...(project.resolve === undefined ? {} : { resolve: project.resolve }),
		optimizeDeps: { ...(project.optimizeDeps ?? {}), noDiscovery: true },
		publicDir: false,
		cacheDir: join(TRAIN_WORKSPACE_ROOT, 'tmp/harness-vite'),
		logLevel: 'error',
		plugins: [
			{
				name: 'study-webgpu-html',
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
			fs: { allow: [TRAIN_WORKSPACE_ROOT] },
			hmr: false,
			watch: null,
		},
	})
	await vite.listen()
	const viteOrigin = (vite.resolvedUrls?.local[0] ?? '').replace(/\/$/u, '')
	const launchOpts = resolveBrowser(resolvePinnedBrowser(), process.platform, process.env)
	const browser: Browser = await chromium.launch(buildStudyLaunchOptions(launchOpts.launchOptions))
	const page: Page = await browser.newPage()
	page.on('pageerror', (error) => {
		console.error('[finetune:pageerror]', error.message)
	})
	await page.goto(`${viteOrigin}/`, { waitUntil: 'load' })
	await page.waitForFunction('globalThis.studyGpuReady === true', undefined, { timeout: 60_000 })

	return {
		traceSections: async (options) =>
			parseGpuTraceResult(
				await dispatchStudyGpu(page, {
					op: 'traceSections',
					modelKey: options.modelKey,
					modelUrl: buildStudyModelUrl(fileOrigin, options.modelKey),
					rows: options.rows,
					targets: options.targets,
					limit: options.limit,
				}),
			),
		finetune: async (options) =>
			parseGpuFinetuneResult(
				await dispatchStudyGpu(page, {
					op: 'finetune',
					modelKey: options.modelKey,
					modelUrl: buildStudyModelUrl(fileOrigin, options.modelKey),
					mode: options.mode,
					rows: options.rows,
					...(options.adapter === undefined ? {} : { adapter: options.adapter }),
					...(options.section === undefined ? {} : { section: options.section }),
					optimizer: options.optimizer,
					loop: options.loop,
				}),
			),
		registerAdapter: async (bytes) => {
			const reply = await dispatchStudyGpu(page, {
				op: 'registerAdapter',
				base64: encodeBytesToBase64(bytes),
			})
			if (!isRecord(reply) || !isString(reply['handle'])) {
				throw new Error('Malformed GPU registerAdapter reply.')
			}
			return reply['handle']
		},
		evaluate: async (options) =>
			parseGpuEvaluateResult(
				await dispatchStudyGpu(page, {
					op: 'evaluate',
					modelKey: options.modelKey,
					modelUrl: buildStudyModelUrl(fileOrigin, options.modelKey),
					...(options.handle === undefined ? {} : { handle: options.handle }),
					...(options.scale === undefined ? {} : { scale: options.scale }),
					limit: options.limit,
					verdictMaxTokens: STUDY_RECORDS_VERDICT_MAX_TOKENS,
					rewordMaxTokens: STUDY_RECORDS_REWORD_MAX_TOKENS,
					verdicts: (options.verdicts ?? []).map((row) => ({
						prompt: row.prompt,
						label: row.label,
					})),
					rewords: (options.rewords ?? []).map((row) => ({
						prompt: row.prompt,
						expected: row.expected,
					})),
					prompts: (options.prompts ?? []).map((spec) => ({
						prompt: spec.prompt,
						target: spec.target,
					})),
				}),
			),
		clear: async () => {
			await dispatchStudyGpu(page, { op: 'clear' })
		},
		destroy: async () => {
			await dispatchStudyGpu(page, { op: 'clear' }).catch(() => undefined)
			await browser.close()
			await vite.close()
			fileServer.close()
		},
	}
}

/** Builds validated local-provenance fine-tuning rows from train-split study records. */
export function buildStudyFinetuneRows(
	rows: readonly StudyRecordRow[],
	trimVerdictNewline = false,
): readonly FinetuneRow[] {
	return rows.map((row) => {
		if (row.split !== 'train') {
			throw new Error(`Refusing non-train row ${row.id} (${row.split}) in fine-tuning input.`)
		}
		checkRowProvenance(row.provenance)
		const suffix = trimVerdictNewline && row.task === 'verdict' ? '' : '\n'
		return {
			prompt: row.prompt,
			completion: ` ${row.expected}${suffix}`,
			group: row.group,
			label: `${row.task}:${row.label}`,
			provenance: row.provenance,
		}
	})
}

/** Opens a strict CPU threaded `Backbone` for a local GGUF model file. */
export async function loadCpuStudyBackbone(path: string, limit = 512): Promise<BackboneInterface> {
	return createBackbone(await createFileSource(path), {
		executor: createThreadExecutor(createNodeThreadHost()),
		strict: true,
		limit,
	})
}

/** Wraps a `Backbone` to drop prefix caching for slow-path trace benchmarks. */
export function wrapBackboneWithoutPrefixes(backbone: BackboneInterface): BackboneInterface {
	return {
		architecture: backbone.architecture,
		digest: backbone.digest,
		tokenizer: backbone.tokenizer,
		strict: backbone.strict,
		limit: backbone.limit,
		embed: (tokens, depth, signal) => backbone.embed(tokens, depth, signal),
		predict: (sequence, signal) => backbone.predict(sequence, signal),
		generate: (sequence, options, signal) => backbone.generate(sequence, options, signal),
		destroy: () => backbone.destroy(),
	}
}

/** Computes the maximum absolute logit identity error of a `HeadTraceResult`. */
export function computeTraceIdentityError(trace: HeadTraceResult, weights: HeadWeights): number {
	return trace.labels.reduce((worst, _, labelIndex) => {
		const shareSum = trace.tokens.reduce(
			(sum, token) => sum + (token.shares[labelIndex] ?? 0),
			weights.bias[labelIndex] ?? 0,
		)
		const diff = Math.abs(shareSum - (trace.logits[labelIndex] ?? 0))
		return Math.max(worst, diff)
	}, 0)
}

/** Computes log-softmax probabilities over a logit vector. */
export function computeLogSoftmax(logits: Float32Array): Float64Array {
	const maxLogit = logits.reduce(
		(best, value) => (value > best ? value : best),
		Number.NEGATIVE_INFINITY,
	)
	const sumExp = logits.reduce((sum, value) => sum + Math.exp(value - maxLogit), 0)
	const lse = maxLogit + Math.log(sumExp)
	return Float64Array.from(logits, (value) => value - lse)
}

/** Finds the argmax token index of a logit vector. */
export function findTopTokenId(logits: Float32Array): number {
	return logits.reduce(
		(best, value, index) => (value > (logits[best] ?? Number.NEGATIVE_INFINITY) ? index : best),
		0,
	)
}

/** Scores held prompt spans against a live `Backbone`. */
export async function measureHeldTargets(
	backbone: BackboneInterface,
	spans: readonly TokenSpan[],
): Promise<{
	readonly logits: readonly Float32Array[]
	readonly tops: readonly number[]
	readonly loss: number
}> {
	const logits: Float32Array[] = []
	const losses: number[] = []
	for (const span of spans) {
		const reading = await backbone.predict(Array.from(span.tokens.subarray(0, span.prompt)))
		const target = span.tokens[span.prompt] ?? 0
		logits.push(reading)
		losses.push(-(computeLogSoftmax(reading)[target] ?? Number.NEGATIVE_INFINITY))
	}
	return {
		logits,
		tops: logits.map((reading) => findTopTokenId(reading)),
		loss: losses.reduce((sum, value) => sum + value, 0) / Math.max(1, losses.length),
	}
}

/** Evaluates verdict rows greedily on CPU. */
export async function evaluateStudyVerdictsCpu(
	backbone: BackboneInterface,
	rows: readonly StudyRecordRow[],
): Promise<{
	readonly predictions: readonly string[]
	readonly correct: number
	readonly accuracy: number
	readonly parseable: number
	readonly parseableRate: number
}> {
	const predictions: string[] = []
	const counts = { correct: 0, parseable: 0 }
	for (const row of rows) {
		const output = await generateStudyGreedyText(
			backbone,
			row.prompt,
			STUDY_RECORDS_VERDICT_MAX_TOKENS,
		)
		const parsed = parseStudyVerdictOutput(output)
		predictions.push(parsed ?? 'unparseable')
		if (parsed !== null) counts.parseable += 1
		if (parsed === row.label) counts.correct += 1
	}
	return {
		predictions,
		correct: counts.correct,
		accuracy: rows.length === 0 ? 0 : roundStudyMetric(counts.correct / rows.length),
		parseable: counts.parseable,
		parseableRate: rows.length === 0 ? 0 : roundStudyMetric(counts.parseable / rows.length),
	}
}

/** Evaluates reword rows greedily on CPU. */
export async function evaluateStudyRewordsCpu(
	backbone: BackboneInterface,
	rows: readonly StudyRecordRow[],
): Promise<{ readonly meanOverlap: number; readonly polarityRate: number }> {
	const totals = { overlap: 0, polarity: 0 }
	for (const row of rows) {
		const output = await generateStudyGreedyText(
			backbone,
			row.prompt,
			STUDY_RECORDS_REWORD_MAX_TOKENS,
		)
		totals.overlap += computeStudyWordOverlap(output, row.expected)
		if (matchesStudyVerdictPolarity(output, row.label)) totals.polarity += 1
	}
	return {
		meanOverlap: rows.length === 0 ? 0 : roundStudyMetric(totals.overlap / rows.length),
		polarityRate: rows.length === 0 ? 0 : roundStudyMetric(totals.polarity / rows.length),
	}
}

/** Verifies bit-exact GGUF -> PEFT -> GGUF adapter round-trip conversion. */
export async function verifyPEFTRoundTrip(
	adapterBytes: Uint8Array<ArrayBuffer>,
	architecture: Architecture,
	base: Digest,
): Promise<{ readonly pairs: number; readonly maxByteDiff: number }> {
	const peft = await ggufToPEFT(adapterBytes, { architecture })
	const restoredBytes = await peftToGGUF(peft, { architecture, base })
	const original = await readAdapter(new MemorySource(adapterBytes))
	const restored = await readAdapter(new MemorySource(restoredBytes))
	const maxByteDiff = original.pairs.reduce((worst, pair, index) => {
		const target = restored.pairs[index]
		if (target === undefined) return worst + 1
		const downA = viewBytes(pair.down)
		const downB = viewBytes(target.down)
		const upA = viewBytes(pair.up)
		const upB = viewBytes(target.up)
		const downDiff =
			downA.byteLength === downB.byteLength
				? downA.reduce((acc, value, offset) => (value === downB[offset] ? acc : acc + 1), 0)
				: Math.abs(downA.byteLength - downB.byteLength) + 1
		const upDiff =
			upA.byteLength === upB.byteLength
				? upA.reduce((acc, value, offset) => (value === upB[offset] ? acc : acc + 1), 0)
				: Math.abs(upA.byteLength - upB.byteLength) + 1
		return Math.max(worst, downDiff, upDiff)
	}, 0)
	return { pairs: original.pairs.length, maxByteDiff }
}

/** Rebinds an adapter instance onto a different base digest without copying pair weights. */
export function rebindAdapterForBackbone(
	adapter: AdapterInterface,
	base: Digest,
): AdapterInterface {
	return new Adapter({
		digest: adapter.digest,
		family: adapter.family,
		alpha: adapter.alpha,
		scale: adapter.scale,
		base,
		pairs: adapter.pairs,
	})
}

/** Imports the pinned SmolLM2 BF16 checkpoint directory into GGUF bytes. */
export function loadSmolLM2BF16Bytes(): Uint8Array<ArrayBuffer> {
	const dir = resolveSmolLM2BF16Dir()
	return importBase(
		readFileSync(join(dir, 'model.safetensors')),
		readFileSync(join(dir, 'tokenizer.json'), 'utf8'),
		readFileSync(join(dir, 'config.json'), 'utf8'),
		readFileSync(join(dir, 'tokenizer_config.json'), 'utf8'),
	)
}
