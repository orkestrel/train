import type { JudgeQuestion } from '@orkestrel/agent'
import type {
	AdapterInterface,
	Architecture,
	BackboneInterface,
	Digest,
	HeadWeights,
	TokenSpan,
} from '@orkestrel/infer'
import type {
	FinetuneRow,
	HeadTraceResult,
	MergeGGUFOptions,
	TrainerRow,
	TrainerSettings,
} from '@src/core'
import type { Browser, Page } from 'playwright'
import type { ViteDevServer } from 'vite'
import type { StudyPromptSpec, StudyRecordRow } from '../../../studies/records/index.ts'
import { isArray, isNumber, isRecord, isString, parseJSON } from '@orkestrel/contract'
import {
	Adapter,
	createBackbone,
	createHead,
	createInferJudge,
	createSerialExecutor,
	createThreadExecutor,
	importBase,
	isInferError,
	MemorySource,
	readAdapter,
	readSection,
	Section,
} from '@orkestrel/infer'
import { createFileSource, createNodeThreadHost } from '@orkestrel/infer/server'
import { captureError, captureProduction, requireValue, waitForCondition } from '@orkestrel/test'
import { createScratch, terminateChild } from '@orkestrel/test/server'
import {
	admitFinetuneRows,
	assignFolds,
	buildAdapterGGUF,
	buildSectionGGUF,
	calibrateAdapter,
	checkFolds,
	checkRowProvenance,
	combineAdapters,
	countChanges,
	countFlips,
	countFormatChanges,
	diffWeights,
	Finetuner,
	ggufToPEFT,
	inferAnswerLabel,
	mergeGGUF,
	mergeSafetensors,
	peftToGGUF,
	readSafetensorsHeader,
	refitTracedHead,
	traceHead,
	Trainer,
	writeByteSink,
} from '@src/core'
import { buildFileByteSink, writeMergedFile } from '@src/server'
import { spawn } from 'node:child_process'
import { createReadStream, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { open } from 'node:fs/promises'
import { createServer as createHttpServer } from 'node:http'
import { dirname, join } from 'node:path'
import { chromium } from 'playwright'
import { createServer as createViteServer } from 'vite'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { resolveBrowser, resolvePinnedBrowser } from '../../../configs/browsers.js'
import {
	computeStudyWordOverlap,
	generateStudyRecordsBundle,
	generateStudyGreedyText,
	matchesStudyVerdictPolarity,
	parseStudyVerdictOutput,
	readStudySealedFiles,
	readStudySealManifest,
	selectStudyHeadroomSlice,
	STUDY_RECORDS_KEEP_BOUND_CAP,
	STUDY_RECORDS_KEEP_FLOOR,
	STUDY_RECORDS_REWORD_MAX_TOKENS,
	STUDY_RECORDS_TRAIN_DOMAINS,
	STUDY_RECORDS_VERDICT_MAX_TOKENS,
	verifyStudySeal,
} from '../../../studies/records/index.ts'
import { roundStudyMetric } from '../../../studies/shared/index.ts'
import { srcBrowser } from '../../../vite.config.js'
import { computeCosine, viewBytes } from '../../setup.js'
import { createThreadBackwardHandle } from '../../setupServer.js'
import {
	computeFileSHA256,
	findEphemeralLoopbackPort,
	resolveOllamaExecutable,
	resolveOllamaQwen35Path,
	resolveOllamaSmolLM2Path,
	resolveSmolLM2BF16Dir,
	resolveSmolLM2Q4KMPath,
	startIsolatedOllama,
	TRAIN_WORKSPACE_ROOT,
} from '../../setupOllama.js'

const RECORDS_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/records')
const SEAL_DIGEST = '12abf9d8b2f5325edfe22a5d25566143bb844750267ea94e7a0cc9d706563ccd'
const MERGE_RSS_DELTA_CEILING = 250 * 1024 * 1024
const QWEN35_Q80_SIZE_CEILING = 825 * 1024 * 1024

const VERDICT_QUESTION: JudgeQuestion = Object.freeze({
	form: 'choice',
	instructions: 'Does the subject satisfy the domain rules?',
	criteria: {
		met: 'Every required rule holds for the subject.',
		unmet: 'At least one required rule fails for the subject.',
	},
})

const CALIBRATION_FOLD_SETTINGS: TrainerSettings = Object.freeze({
	depth: 18,
	labels: ['met', 'unmet'],
	target: undefined,
	folds: 5,
	repeats: 1,
	seed: 20261130,
	penalties: [0.1],
})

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

interface StudyGpuTraceResult {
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

interface StudyGpuFinetuneResult {
	readonly handle: string
	readonly bytes: Uint8Array<ArrayBuffer>
	readonly trainMs: number
	readonly firstLoss: number
	readonly lastLoss: number
	readonly held: readonly number[]
}

interface StudyGpuEvaluateResult {
	readonly verdictPredictions: readonly string[]
	readonly verdictCorrect: number
	readonly verdictAccuracy: number
	readonly verdictParseable: number
	readonly verdictParseableRate: number
	readonly rewordMeanOverlap: number
	readonly promptExact: number
}

interface StudyWebGpuSession {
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

interface LlamaServerCompletion {
	readonly content: string
	readonly topId: number
	readonly topLogprobs: ReadonlyArray<{
		readonly id: number
		readonly token: string
		readonly logprob: number
	}>
}

interface IsolatedLlamaServer {
	readonly origin: string
	readonly complete: (tokens: readonly number[]) => Promise<LlamaServerCompletion>
	readonly setScale: (scale: number) => Promise<void>
	readonly destroy: () => Promise<void>
}

interface MergeMeasurement {
	readonly bytes: number
	readonly baseBytes: number
	readonly sizeRatio: number
	readonly rssDelta: number
	readonly peakRss: number
	readonly writes: number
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

async function openStudyWebGpuSession(): Promise<StudyWebGpuSession> {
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
	const browser: Browser = await chromium.launch({
		headless: true,
		...(launchOpts.launchOptions ?? {}),
		args: ['--force_high_performance_gpu'],
	})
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

function buildStudyFinetuneRows(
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

async function loadCpuStudyBackbone(path: string, limit = 512): Promise<BackboneInterface> {
	return createBackbone(await createFileSource(path), {
		executor: createThreadExecutor(createNodeThreadHost()),
		strict: true,
		limit,
	})
}

function wrapBackboneWithoutPrefixes(backbone: BackboneInterface): BackboneInterface {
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

function computeTraceIdentityError(trace: HeadTraceResult, weights: HeadWeights): number {
	return trace.labels.reduce((worst, _, labelIndex) => {
		const shareSum = trace.tokens.reduce(
			(sum, token) => sum + (token.shares[labelIndex] ?? 0),
			weights.bias[labelIndex] ?? 0,
		)
		const diff = Math.abs(shareSum - (trace.logits[labelIndex] ?? 0))
		return Math.max(worst, diff)
	}, 0)
}

async function evaluateStudyVerdictsCpu(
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

async function evaluateStudyRewordsCpu(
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

function parseLlamaServerCompletion(payload: string): LlamaServerCompletion {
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

async function startIsolatedLlamaServer(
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

function computeLogSoftmax(logits: Float32Array): Float64Array {
	const maxLogit = logits.reduce(
		(best, value) => (value > best ? value : best),
		Number.NEGATIVE_INFINITY,
	)
	const sumExp = logits.reduce((sum, value) => sum + Math.exp(value - maxLogit), 0)
	const lse = maxLogit + Math.log(sumExp)
	return Float64Array.from(logits, (value) => value - lse)
}

function findTopTokenId(logits: Float32Array): number {
	return logits.reduce(
		(best, value, index) => (value > (logits[best] ?? Number.NEGATIVE_INFINITY) ? index : best),
		0,
	)
}

async function measureHeldTargets(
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

async function verifyLlamaServerParity(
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
	readonly scaleZeroMatchesBase: boolean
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
			const baseLogprobs = computeLogSoftmax(baseLogits)
			const learnBaseTopId = findTopTokenId(baseLogits)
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
		for (const prompt of prompts) {
			const tokens = backbone.tokenizer.encode(prompt)
			const logits = await backbone.predict(tokens)
			const logprobs = computeLogSoftmax(logits)
			const learnTopId = findTopTokenId(logits)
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
			scaleZeroMatchesBase: zeroReply.topId === baseFirstTopId.id,
		}
	} finally {
		await requireValue(backbone.adapt).call(backbone, undefined)
		await baseServer.destroy()
		await server.destroy()
		scratch.destroy()
	}
}

async function measureStreamingMergeGGUF(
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

async function verifyPEFTRoundTrip(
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

function rebindAdapterForBackbone(adapter: AdapterInterface, base: Digest): AdapterInterface {
	return new Adapter({
		digest: adapter.digest,
		family: adapter.family,
		alpha: adapter.alpha,
		scale: adapter.scale,
		base,
		pairs: adapter.pairs,
	})
}

function loadSmolLM2BF16Bytes(): Uint8Array<ArrayBuffer> {
	const dir = resolveSmolLM2BF16Dir()
	return importBase(
		readFileSync(join(dir, 'model.safetensors')),
		readFileSync(join(dir, 'tokenizer.json'), 'utf8'),
		readFileSync(join(dir, 'config.json'), 'utf8'),
		readFileSync(join(dir, 'tokenizer_config.json'), 'utf8'),
	)
}

describe('sealed fine-tuning pipeline and four-runtime interop', () => {
	const daemonHandles: Array<Awaited<ReturnType<typeof startIsolatedOllama>>> = []
	const gpuHandles: StudyWebGpuSession[] = []

	beforeAll(async () => {
		daemonHandles.push(await startIsolatedOllama())
		gpuHandles.push(await openStudyWebGpuSession())
	}, 90_000)

	afterAll(async () => {
		for (const gpu of gpuHandles) {
			await gpu.destroy()
		}
		for (const handle of daemonHandles) {
			await handle.destroy()
		}
	}, 30_000)

	it('proves seal integrity, O(L) traceHead speedup, refitTracedHead on lease, and traceSections block ranking', async () => {
		const [gpu] = gpuHandles
		if (gpu === undefined) throw new Error('WebGPU study session was not started.')
		const seal = readStudySealManifest(RECORDS_DIR)
		const diskFiles = readStudySealedFiles(RECORDS_DIR, seal)
		expect(seal.digest).toBe(SEAL_DIGEST)
		expect(verifyStudySeal(seal, diskFiles)).toEqual([])

		const bundle = generateStudyRecordsBundle(seal.seed)
		const trainRecords = STUDY_RECORDS_TRAIN_DOMAINS.flatMap(
			(domain) => bundle.rowsByDomain[domain],
		)
		const finetuneTrainRows = buildStudyFinetuneRows(trainRecords)
		expect(finetuneTrainRows).toHaveLength(240)

		const hostedErr = captureError(() =>
			checkRowProvenance({
				source: 'hosted-seed',
				licence: 'MIT',
				generator: 'claude-3',
				date: '2026-11-30',
				digest: '0'.repeat(64),
			}),
		)
		expect(isInferError(hostedErr) && hostedErr.code).toBe('ARGUMENT')

		const backbone = await loadCpuStudyBackbone(resolveOllamaSmolLM2Path(), 512)
		try {
			const berthLoanRows: readonly TrainerRow[] = [
				...bundle.rowsByDomain.berth,
				...bundle.rowsByDomain.loan,
			].map((row) => ({ state: row.state, label: row.label, group: row.group }))
			const leaseRows: readonly TrainerRow[] = bundle.rowsByDomain.lease.map((row) => ({
				state: row.state,
				label: row.label,
				group: row.group,
			}))

			const initialHead = await new Trainer({
				backbone,
				depth: 18,
				question: VERDICT_QUESTION,
				folds: 5,
				repeats: 1,
				seed: seal.seed,
				penalties: [0.01, 0.1, 1],
				threads: () => createNodeThreadHost({ size: 4 }),
			}).execute(berthLoanRows)

			const traceState = requireValue(leaseRows[1]).state
			const traceTokens = backbone.tokenizer.encode(traceState)
			expect(traceTokens.length).toBeGreaterThanOrEqual(80)

			const tFast0 = performance.now()
			const fastTrace = await traceHead({
				backbone,
				record: initialHead.record,
				weights: initialHead.weights,
				state: traceState,
			})
			const fastMs = performance.now() - tFast0

			const tSlow0 = performance.now()
			const slowTrace = await traceHead({
				backbone: wrapBackboneWithoutPrefixes(backbone),
				record: initialHead.record,
				weights: initialHead.weights,
				state: traceState,
			})
			const slowMs = performance.now() - tSlow0

			const speedup = slowMs / fastMs
			const fastIdentityErr = computeTraceIdentityError(fastTrace, initialHead.weights)
			const logitDiff = Math.max(
				...fastTrace.labels.map((_, idx) =>
					Math.abs((fastTrace.logits[idx] ?? 0) - (slowTrace.logits[idx] ?? 0)),
				),
			)
			expect(fastIdentityErr).toBeLessThanOrEqual(1e-5)
			expect(logitDiff).toBeLessThanOrEqual(1e-5)
			expect(speedup).toBeGreaterThanOrEqual(30)

			const refit = await refitTracedHead({
				backbone,
				question: VERDICT_QUESTION,
				record: initialHead.record,
				weights: initialHead.weights,
				train: berthLoanRows,
				development: leaseRows,
				weight: 2,
				folds: 5,
				repeats: 1,
				seed: seal.seed,
				penalties: [0.01, 0.1, 1],
				threads: () => createNodeThreadHost({ size: 4 }),
			})
			expect(refit.flips.total).toBe(80)
			expect(refit.traces.length).toBeGreaterThan(0)
			for (const traced of refit.traces) {
				expect(computeTraceIdentityError(traced.trace, initialHead.weights)).toBeLessThanOrEqual(
					1e-5,
				)
			}
			expect(refit.flips.positive).toBeGreaterThan(refit.flips.negative)

			const sectionTrace = await gpu.traceSections({
				modelKey: 'smollm2',
				rows: finetuneTrainRows.slice(0, 4),
				targets: ['attn_output', 'ffn_down'],
				limit: 256,
			})
			expect(sectionTrace.blocks).toHaveLength(backbone.architecture.layers)
			expect(sectionTrace.total).toBeGreaterThan(0)
			expect(sectionTrace.fisher).toBeGreaterThan(0)
			for (const [index, block] of sectionTrace.blocks.slice(1).entries()) {
				expect(block.fisher).toBeLessThanOrEqual(requireValue(sectionTrace.blocks[index]).fisher)
			}
			for (const block of sectionTrace.blocks) {
				expect(block.fisher).toBeGreaterThanOrEqual(
					block.norm * block.norm - 1e-6 * Math.max(1, block.fisher),
				)
				expect(block.coherence).toBeGreaterThanOrEqual(0)
				expect(block.coherence).toBeLessThanOrEqual(1)
			}

			console.info(
				'[finetune qwen35 lora]',
				JSON.stringify({
					seal: seal.digest,
					traceTokens: traceTokens.length,
					traceFastMs: roundStudyMetric(fastMs),
					traceSlowMs: roundStudyMetric(slowMs),
					traceSpeedup: roundStudyMetric(speedup),
					traceIdentityErr: fastIdentityErr,
					headCvAcc: initialHead.record.metrics.accuracy,
					headCvAuc: initialHead.record.metrics.auc,
					refitTraces: refit.traces.length,
					refitFlips: {
						kept: refit.flips.kept,
						positive: refit.flips.positive,
						negative: refit.flips.negative,
						wrong: refit.flips.wrong,
					},
					topSectionBlocks: sectionTrace.blocks.slice(0, 4).map((block) => ({
						layer: block.layer,
						norm: roundStudyMetric(block.norm),
						fisher: roundStudyMetric(block.fisher),
						coherence: roundStudyMetric(block.coherence),
					})),
				}),
			)
		} finally {
			await backbone.destroy()
		}
	}, 240_000)

	it('proves the consumer smoke: a judged head, a wagered calibration, and an exact zero-scale control', async () => {
		const seal = readStudySealManifest(RECORDS_DIR)
		const bundle = generateStudyRecordsBundle(seal.seed)
		const headRows: readonly TrainerRow[] = bundle.rowsByDomain.berth.map((row) => ({
			state: row.state,
			label: row.label,
			group: row.group,
		}))
		const judgedRecords = bundle.rowsByDomain.lease
			.filter((row) => row.task === 'verdict')
			.slice(0, 6)
		const tuneRecords = STUDY_RECORDS_TRAIN_DOMAINS.flatMap((domain) => bundle.rowsByDomain[domain])
			.filter((row) => row.task === 'verdict')
			.slice(0, 24)
		const tuneRows = buildStudyFinetuneRows(tuneRecords, true)
		const calibrationRows: readonly TrainerRow[] = tuneRecords.map((row) => ({
			state: row.state,
			label: row.label,
			group: row.group,
		}))
		const backbone = await loadCpuStudyBackbone(resolveOllamaSmolLM2Path(), 512)
		try {
			const handle = await createThreadBackwardHandle(
				new Uint8Array(readFileSync(resolveOllamaSmolLM2Path())),
				256,
				4,
			)
			try {
				const adapt = requireValue(backbone.adapt)
				// Public Trainer -> head file -> createHead + createInferJudge over held lease verdicts.
				const fitted = await new Trainer({
					backbone,
					depth: 18,
					question: VERDICT_QUESTION,
					folds: 3,
					repeats: 1,
					seed: seal.seed,
					penalties: [0.1],
					threads: () => createNodeThreadHost({ size: 4 }),
				}).execute(headRows)
				const head = await createHead(new MemorySource(fitted.bytes), { backbone })
				const judge = createInferJudge({ backbone, heads: [head] })
				const judgedLabels: Array<string | undefined> = []
				const directLabels: Array<string | undefined> = []
				for (const row of judgedRecords) {
					const result = await judge.ask(
						{ state: row.state, questions: { verdict: VERDICT_QUESTION } },
						new AbortController().signal,
					)
					judgedLabels.push(inferAnswerLabel(requireValue(result.answers['verdict'])))
					const probabilities = head.predict(
						await backbone.embed(backbone.tokenizer.encode(row.state), head.record.depth),
					)
					directLabels.push(head.record.labels[probabilities.indexOf(Math.max(...probabilities))])
				}
				const judgedAccuracy =
					judgedLabels.filter((label, index) => label === judgedRecords[index]?.label).length /
					judgedRecords.length
				const directAccuracy =
					directLabels.filter((label, index) => label === judgedRecords[index]?.label).length /
					judgedRecords.length
				expect(judgedLabels).toHaveLength(judgedRecords.length)
				expect(judgedLabels.every((label) => label === 'met' || label === 'unmet')).toBe(true)
				expect(judgedLabels).toStrictEqual(directLabels)
				expect(judgedAccuracy).toBe(directAccuracy)

				// Public Finetuner: a short LoRA fit with one held fold.
				const tuned = await new Finetuner({
					mode: 'adapter',
					backward: handle.backward,
					tokenizer: handle.tokenizer,
					architecture: handle.architecture,
					base: handle.base,
					rows: tuneRows,
					adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] },
					optimizer: { rate: 2e-3, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
					loop: {
						epochs: 1,
						batch: 2,
						steps: 4,
						segment: 64,
						limit: 256,
						seed: 7,
						folds: 3,
						fold: 0,
					},
				}).execute()
				const adapter = requireValue(tuned.adapter)
				const spans = admitFinetuneRows(tuneRows, backbone.tokenizer, 256)
				const heldSpans = tuned.held.map((index) => requireValue(spans[index]))
				expect(heldSpans.length).toBeGreaterThan(0)

				// Zero-scale control: scaled(0) reproduces the base logits bit for bit.
				await adapt.call(backbone, undefined)
				const base = await measureHeldTargets(backbone, heldSpans)
				await adapt.call(backbone, adapter.scaled(0))
				const zero = await measureHeldTargets(backbone, heldSpans)
				await adapt.call(backbone, adapter.scaled(1))
				const adapted = await measureHeldTargets(backbone, heldSpans)
				await adapt.call(backbone, undefined)
				const maxAbsDiff = base.logits.reduce((worst, logits, index) => {
					const other = requireValue(zero.logits[index])
					return logits.reduce(
						(inner, value, slot) => Math.max(inner, Math.abs(value - (other[slot] ?? Number.NaN))),
						worst,
					)
				}, 0)
				const targets = heldSpans.map((span) => String(span.tokens[span.prompt]))
				const zeroFlips = countFlips({
					expected: targets,
					before: base.tops.map(String),
					after: zero.tops.map(String),
				})
				expect(maxAbsDiff).toBe(0)
				expect(zero.tops).toStrictEqual(base.tops)
				expect([zeroFlips.negative, zeroFlips.changed]).toStrictEqual([0, 0])
				expect(Number.isFinite(base.loss - adapted.loss)).toBe(true)
				expect(base.loss - adapted.loss).toBeGreaterThan(0)

				// calibrateAdapter with an anytime wager over the CPU backbone.
				const targetLabels = new Map<number, string>(
					spans.map((span, index) => [
						span.tokens[span.prompt] ?? -1,
						requireValue(tuneRecords[index]).label,
					]),
				)
				const calibrated = await calibrateAdapter({
					adapter,
					rows: calibrationRows,
					folds: 3,
					fold: 0,
					seed: 7,
					scales: [0, 1],
					wager: {},
					evaluate: async (scaled, _held, indexes) => {
						await adapt.call(backbone, scaled)
						const reading = await measureHeldTargets(
							backbone,
							indexes.map((index) => requireValue(spans[index])),
						)
						return { predictions: reading.tops.map((top) => targetLabels.get(top) ?? 'other') }
					},
				})
				await adapt.call(backbone, undefined)
				const zeroCandidate = requireValue(calibrated.candidates.find((entry) => entry.scale === 0))
				expect(calibrated.candidates.every((entry) => entry.wager !== undefined)).toBe(true)
				expect([zeroCandidate.wager?.rows, zeroCandidate.wager?.rejected]).toStrictEqual([
					calibrated.held.length,
					false,
				])
				expect(Number.isFinite(calibrated.score)).toBe(true)

				console.info(
					'[finetune d109 smoke]',
					JSON.stringify({
						headAccuracy: judgedAccuracy,
						baseLoss: roundStudyMetric(base.loss),
						adaptedLoss: roundStudyMetric(adapted.loss),
						maxAbsDiff,
						calibratedScale: calibrated.scale,
						wagers: calibrated.candidates.map((entry) => ({
							scale: entry.scale,
							rows: entry.wager?.rows,
							evidence: entry.wager?.evidence,
							rejected: entry.wager?.rejected,
						})),
					}),
				)
			} finally {
				await handle.destroy()
			}
		} finally {
			await backbone.destroy()
		}
	}, 900_000)

	it('calibrates a held-fold adapter with zero copies and zero leaks and records BF16 vs Q8_0 vs Q4_K_M shifts', async () => {
		const [gpu] = gpuHandles
		if (gpu === undefined) throw new Error('WebGPU study session was not started.')
		const seal = readStudySealManifest(RECORDS_DIR)
		const bundle = generateStudyRecordsBundle(seal.seed)
		const trainRecords = STUDY_RECORDS_TRAIN_DOMAINS.flatMap(
			(domain) => bundle.rowsByDomain[domain],
		)
		const finetuneTrainRows = buildStudyFinetuneRows(trainRecords)
		const trainerRows: readonly TrainerRow[] = trainRecords.map((row) => ({
			state: row.state,
			label: row.label,
			group: row.group,
		}))
		const strata = trainRecords.map((row) => (row.label === 'met' ? 0 : 1))
		const groups = trainRecords.map((row) => row.group)
		const assignment = assignFolds(strata, 5, seal.seed, groups)
		expect(() => checkFolds(assignment, strata, CALIBRATION_FOLD_SETTINGS, groups)).not.toThrow()

		// Train rank-8 LoRA on folds 1..4 only (fold 0 held out for calibrateAdapter).
		const foldFit = await gpu.finetune({
			modelKey: 'smollm2',
			mode: 'adapter',
			rows: finetuneTrainRows,
			adapter: {
				rank: 8,
				alpha: 16,
				targets: ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down'],
			},
			optimizer: { rate: 1.5e-3, warmup: 3, schedule: 'cosine', clip: 1, decay: 0.01 },
			loop: {
				epochs: 2,
				batch: 4,
				steps: 18,
				segment: 64,
				limit: 256,
				seed: seal.seed,
				folds: 5,
				fold: 0,
			},
		})
		const trainedAdapter = new Adapter(await readAdapter(new MemorySource(foldFit.bytes)))

		const heldSet = new Set(foldFit.held)
		const heldGroups = new Set(foldFit.held.map((idx) => requireValue(trainRecords[idx]).group))
		const trainGroups = new Set(
			trainRecords.filter((_, idx) => !heldSet.has(idx)).map((row) => row.group),
		)
		expect([...heldGroups].filter((group) => trainGroups.has(group))).toStrictEqual([])

		const calibrated = await calibrateAdapter({
			adapter: trainedAdapter,
			rows: trainerRows,
			folds: 5,
			fold: 0,
			seed: seal.seed,
			assignment,
			scales: [0, 0.25, 0.5, 0.75, 1.0],
			evaluate: async (scaled, _held, indexes) => {
				const heldRecords = indexes.map((idx) => requireValue(trainRecords[idx]))
				const verdictRows = heldRecords.filter((row) => row.task === 'verdict')
				const rewordRows = heldRecords.filter((row) => row.task === 'reword').slice(0, 8)
				const evalOut = await gpu.evaluate({
					modelKey: 'smollm2',
					handle: foldFit.handle,
					scale: scaled.scale,
					limit: 256,
					verdicts: verdictRows,
					rewords: rewordRows,
				})
				const verdictById = new Map(
					verdictRows.map((row, pos) => [row.id, requireValue(evalOut.verdictPredictions[pos])]),
				)
				const predictions = heldRecords.map((row) =>
					row.task === 'verdict' ? (verdictById.get(row.id) ?? 'unparseable') : row.label,
				)
				return {
					predictions,
					score: roundStudyMetric(0.5 * evalOut.verdictAccuracy + 0.5 * evalOut.rewordMeanOverlap),
				}
			},
		})

		expect(
			Object.is(
				requireValue(calibrated.adapter.pairs[0]).down,
				requireValue(trainedAdapter.pairs[0]).down,
			),
		).toBe(true)
		expect(
			Object.is(
				requireValue(calibrated.adapter.pairs[0]).up,
				requireValue(trainedAdapter.pairs[0]).up,
			),
		).toBe(true)
		expect(calibrated.held).toHaveLength(48)
		expect(calibrated.safe).toBe(true)
		expect(calibrated.flips.negative).toBe(0)
		const baseCandidate = requireValue(calibrated.candidates.find((c) => c.scale === 0))
		expect(calibrated.score).toBeGreaterThan(baseCandidate.score)

		const leakedAssignment = assignment.map((foldIndex, idx) =>
			idx === 1 ? (requireValue(assignment[0]) + 1) % 5 : foldIndex,
		)
		const leakOutcome = await captureProduction(() =>
			calibrateAdapter({
				adapter: trainedAdapter,
				rows: trainerRows,
				folds: 5,
				fold: 0,
				assignment: leakedAssignment,
				scales: [0, 1],
				evaluate: (_scaled, held) => ({ predictions: held.map((row) => row.label) }),
			}),
		)
		expect(leakOutcome.status).toBe('rejected')
		expect(
			leakOutcome.status === 'rejected' &&
				isInferError(leakOutcome.reason) &&
				leakOutcome.reason.code,
		).toBe('ARGUMENT')

		const heldVerdictRows = calibrated.held
			.map((idx) => requireValue(trainRecords[idx]))
			.filter((row) => row.task === 'verdict')
			.slice(0, 8)
		const heldRewordRows = calibrated.held
			.map((idx) => requireValue(trainRecords[idx]))
			.filter((row) => row.task === 'reword')
			.slice(0, 4)

		const bf16Backbone = await createBackbone(new MemorySource(loadSmolLM2BF16Bytes()), {
			executor: createThreadExecutor(createNodeThreadHost()),
			strict: true,
			limit: 512,
		})
		const q80Backbone = await loadCpuStudyBackbone(resolveOllamaSmolLM2Path(), 512)
		const q4kmBackbone = await loadCpuStudyBackbone(resolveSmolLM2Q4KMPath(), 512)
		try {
			const baseBF16 = await evaluateStudyVerdictsCpu(bf16Backbone, heldVerdictRows)
			const baseQ80 = await evaluateStudyVerdictsCpu(q80Backbone, heldVerdictRows)
			const baseQ4KM = await evaluateStudyVerdictsCpu(q4kmBackbone, heldVerdictRows)
			const baseRewordQ80 = await evaluateStudyRewordsCpu(q80Backbone, heldRewordRows)

			await requireValue(bf16Backbone.adapt).call(
				bf16Backbone,
				rebindAdapterForBackbone(calibrated.adapter, bf16Backbone.digest),
			)
			await requireValue(q80Backbone.adapt).call(q80Backbone, calibrated.adapter)
			await requireValue(q4kmBackbone.adapt).call(
				q4kmBackbone,
				rebindAdapterForBackbone(calibrated.adapter, q4kmBackbone.digest),
			)

			const adaptedBF16 = await evaluateStudyVerdictsCpu(bf16Backbone, heldVerdictRows)
			const adaptedQ80 = await evaluateStudyVerdictsCpu(q80Backbone, heldVerdictRows)
			const adaptedQ4KM = await evaluateStudyVerdictsCpu(q4kmBackbone, heldVerdictRows)
			const adaptedRewordQ80 = await evaluateStudyRewordsCpu(q80Backbone, heldRewordRows)

			const formatReport = countFormatChanges({
				reference: 'BF16',
				base: {
					BF16: baseBF16.predictions,
					Q8_0: baseQ80.predictions,
					Q4_K_M: baseQ4KM.predictions,
				},
				adapted: {
					BF16: adaptedBF16.predictions,
					Q8_0: adaptedQ80.predictions,
					Q4_K_M: adaptedQ4KM.predictions,
				},
				expected: heldVerdictRows.map((row) => row.label),
			})
			const pairShift = countChanges({
				before: adaptedBF16.predictions,
				after: adaptedQ80.predictions,
				formats: { before: 'BF16', after: 'Q8_0' },
			})

			expect(formatReport.reference).toBe('BF16')
			expect(formatReport.formats).toHaveLength(2)
			expect(pairShift.total).toBe(heldVerdictRows.length)
			expect(adaptedBF16.accuracy).toBeGreaterThanOrEqual(baseBF16.accuracy)
			expect(adaptedBF16.parseableRate).toBeGreaterThanOrEqual(baseBF16.parseableRate)
			expect(adaptedQ80.accuracy).toBeGreaterThan(baseQ80.accuracy)
			expect(adaptedQ4KM.accuracy).toBeGreaterThan(baseQ4KM.accuracy)
			expect(adaptedRewordQ80.meanOverlap).toBeGreaterThan(baseRewordQ80.meanOverlap)

			console.info(
				'[finetune qwen35 qlora]',
				JSON.stringify({
					foldTrainMs: foldFit.trainMs,
					selectedScale: calibrated.scale,
					baseScore: baseCandidate.score,
					selectedScore: calibrated.score,
					flips: {
						positive: calibrated.flips.positive,
						negative: calibrated.flips.negative,
						bound: calibrated.flips.bound,
					},
					candidates: calibrated.candidates.map((c) => ({
						scale: c.scale,
						score: c.score,
						neg: c.flips.negative,
					})),
					formatShifts: {
						baseAcc: {
							BF16: baseBF16.accuracy,
							Q8_0: baseQ80.accuracy,
							Q4_K_M: baseQ4KM.accuracy,
						},
						adaptedAcc: {
							BF16: adaptedBF16.accuracy,
							Q8_0: adaptedQ80.accuracy,
							Q4_K_M: adaptedQ4KM.accuracy,
						},
						rewordQ80: { before: baseRewordQ80.meanOverlap, after: adaptedRewordQ80.meanOverlap },
						bf16VsQ80AdaptedShiftRate: pairShift.rate,
						formats: formatReport.formats.map((entry) => ({
							format: entry.format,
							baseShift: entry.base.rate,
							adaptedShift: entry.adapted?.rate,
							deltaRate: entry.delta?.rate,
						})),
					},
				}),
			)
		} finally {
			await bf16Backbone.destroy()
			await q80Backbone.destroy()
			await q4kmBackbone.destroy()
		}
	}, 300_000)

	it('beats headroom on sealed SmolLM2-135M q8_0 adapter and section fits with four-runtime interop', async () => {
		const [daemon] = daemonHandles
		const [gpu] = gpuHandles
		if (daemon === undefined || gpu === undefined) {
			throw new Error('Isolated Ollama daemon or WebGPU session was not started.')
		}
		const seal = readStudySealManifest(RECORDS_DIR)
		const bundle = generateStudyRecordsBundle(seal.seed)
		const slice = selectStudyHeadroomSlice(bundle)

		const trainRecords = STUDY_RECORDS_TRAIN_DOMAINS.flatMap(
			(domain) => bundle.rowsByDomain[domain],
		)
		const finetuneRows = buildStudyFinetuneRows(trainRecords)
		const shipmentVerdicts = bundle.rowsByDomain.shipment.filter((row) => row.task === 'verdict')
		const shipmentRewords = bundle.rowsByDomain.shipment.filter((row) => row.task === 'reword')
		const permitVerdicts = bundle.rowsByDomain.permit.filter((row) => row.task === 'verdict')
		expect(shipmentRewords).toHaveLength(40)
		expect(permitVerdicts.length).toBeGreaterThanOrEqual(STUDY_RECORDS_KEEP_FLOOR)

		const baseShaBefore = await computeFileSHA256(resolveOllamaSmolLM2Path())
		const baseSlice = await gpu.evaluate({
			modelKey: 'smollm2',
			limit: 256,
			verdicts: slice.verdict,
			rewords: slice.reword,
			prompts: slice.prompts,
		})
		const baseShip = await gpu.evaluate({
			modelKey: 'smollm2',
			limit: 256,
			verdicts: shipmentVerdicts,
			rewords: shipmentRewords,
		})
		const basePermit = await gpu.evaluate({
			modelKey: 'smollm2',
			limit: 256,
			verdicts: permitVerdicts,
		})
		console.info(
			'[finetune:smollm2:base]',
			JSON.stringify({
				sliceVerdict: baseSlice.verdictAccuracy,
				sliceParseable: baseSlice.verdictParseableRate,
				sliceReword: baseSlice.rewordMeanOverlap,
				promptsExact: baseSlice.promptExact,
				shipVerdict: baseShip.verdictAccuracy,
				shipReword: baseShip.rewordMeanOverlap,
				permitCorrect: basePermit.verdictCorrect,
			}),
		)

		// 1. Live mode: 'adapter' (rank-8 LoRA) trained strictly on berth+loan+lease (240 rows).
		const adapterRun = await gpu.finetune({
			modelKey: 'smollm2',
			mode: 'adapter',
			rows: finetuneRows,
			adapter: {
				rank: 8,
				alpha: 16,
				targets: ['attn_q', 'attn_v', 'attn_output', 'ffn_down'],
			},
			optimizer: { rate: 1.5e-3, warmup: 3, schedule: 'cosine', clip: 1, decay: 0.01 },
			loop: { epochs: 2, batch: 4, steps: 20, segment: 64, limit: 256, seed: seal.seed },
		})
		const trainedAdapter = new Adapter(await readAdapter(new MemorySource(adapterRun.bytes)))

		const adapterSlice = await gpu.evaluate({
			modelKey: 'smollm2',
			handle: adapterRun.handle,
			limit: 256,
			verdicts: slice.verdict,
			rewords: slice.reword,
			prompts: slice.prompts,
		})
		const adapterShip = await gpu.evaluate({
			modelKey: 'smollm2',
			handle: adapterRun.handle,
			limit: 256,
			verdicts: shipmentVerdicts,
			rewords: shipmentRewords,
		})
		const adapterPermit = await gpu.evaluate({
			modelKey: 'smollm2',
			handle: adapterRun.handle,
			limit: 256,
			verdicts: permitVerdicts,
		})
		const adapterPermitFlips = countFlips({
			expected: permitVerdicts.map((row) => row.label),
			before: basePermit.verdictPredictions,
			after: adapterPermit.verdictPredictions,
		})
		console.info(
			'[finetune:smollm2:adapter]',
			JSON.stringify({
				trainMs: adapterRun.trainMs,
				sliceVerdict: adapterSlice.verdictAccuracy,
				sliceParseable: adapterSlice.verdictParseableRate,
				shipVerdict: adapterShip.verdictAccuracy,
				sliceReword: adapterSlice.rewordMeanOverlap,
				shipReword: adapterShip.rewordMeanOverlap,
				permitPos: adapterPermitFlips.positive,
				permitNeg: adapterPermitFlips.negative,
				permitBound: adapterPermitFlips.bound,
				promptsExact: adapterSlice.promptExact,
			}),
		)

		expect(adapterSlice.verdictAccuracy).toBeGreaterThan(baseSlice.verdictAccuracy)
		expect(adapterSlice.verdictAccuracy).toBeGreaterThanOrEqual(0.5)
		expect(adapterSlice.verdictParseableRate).toBeGreaterThanOrEqual(0.95)
		expect(adapterShip.verdictAccuracy).toBeGreaterThan(baseShip.verdictAccuracy)
		expect(adapterShip.verdictAccuracy).toBeGreaterThanOrEqual(0.5)
		expect(adapterSlice.rewordMeanOverlap).toBeGreaterThan(baseSlice.rewordMeanOverlap)
		expect(adapterSlice.rewordMeanOverlap).toBeGreaterThanOrEqual(0.55)
		expect(adapterShip.rewordMeanOverlap).toBeGreaterThan(baseShip.rewordMeanOverlap)
		expect(adapterShip.rewordMeanOverlap).toBeGreaterThanOrEqual(0.55)
		expect(adapterPermitFlips.total).toBeGreaterThanOrEqual(STUDY_RECORDS_KEEP_FLOOR)
		expect(adapterPermitFlips.negative).toBe(0)
		expect(adapterPermitFlips.bound).toBeLessThanOrEqual(STUDY_RECORDS_KEEP_BOUND_CAP)
		expect(adapterSlice.promptExact).toBeGreaterThanOrEqual(baseSlice.promptExact - 1)

		// 2. Live mode: 'section' (LISA rotating blocks, norms: false) trained strictly on berth+loan+lease.
		const sectionRun = await gpu.finetune({
			modelKey: 'smollm2',
			mode: 'section',
			rows: finetuneRows,
			section: {
				blocks: 4,
				interval: 10,
				layers: [22, 23, 24, 25, 26, 27, 28, 29],
				targets: ['attn_q', 'attn_v', 'attn_output', 'ffn_down'],
				norms: false,
				format: 'BF16',
			},
			optimizer: { rate: 4e-4, warmup: 3, schedule: 'cosine', clip: 1, decay: 0.01 },
			loop: { epochs: 2, batch: 4, steps: 24, segment: 64, limit: 256, seed: seal.seed },
		})
		const trainedSection = new Section(await readSection(new MemorySource(sectionRun.bytes)))

		const sectionSlice = await gpu.evaluate({
			modelKey: 'smollm2',
			handle: sectionRun.handle,
			limit: 256,
			verdicts: slice.verdict,
			rewords: slice.reword,
			prompts: slice.prompts,
		})
		const sectionShip = await gpu.evaluate({
			modelKey: 'smollm2',
			handle: sectionRun.handle,
			limit: 256,
			verdicts: shipmentVerdicts,
			rewords: shipmentRewords,
		})
		const sectionPermit = await gpu.evaluate({
			modelKey: 'smollm2',
			handle: sectionRun.handle,
			limit: 256,
			verdicts: permitVerdicts,
		})
		const sectionPermitFlips = countFlips({
			expected: permitVerdicts.map((row) => row.label),
			before: basePermit.verdictPredictions,
			after: sectionPermit.verdictPredictions,
		})
		console.info(
			'[finetune:smollm2:section]',
			JSON.stringify({
				trainMs: sectionRun.trainMs,
				sliceVerdict: sectionSlice.verdictAccuracy,
				sliceParseable: sectionSlice.verdictParseableRate,
				shipVerdict: sectionShip.verdictAccuracy,
				sliceReword: sectionSlice.rewordMeanOverlap,
				shipReword: sectionShip.rewordMeanOverlap,
				permitPos: sectionPermitFlips.positive,
				permitNeg: sectionPermitFlips.negative,
				permitBound: sectionPermitFlips.bound,
				promptsExact: sectionSlice.promptExact,
			}),
		)

		expect(sectionSlice.verdictAccuracy).toBeGreaterThan(baseSlice.verdictAccuracy)
		expect(sectionSlice.verdictAccuracy).toBeGreaterThanOrEqual(0.5)
		expect(sectionSlice.verdictParseableRate).toBeGreaterThanOrEqual(0.95)
		expect(sectionShip.verdictAccuracy).toBeGreaterThan(baseShip.verdictAccuracy)
		expect(sectionShip.verdictAccuracy).toBeGreaterThanOrEqual(0.5)
		expect(sectionSlice.rewordMeanOverlap).toBeGreaterThan(baseSlice.rewordMeanOverlap)
		expect(sectionSlice.rewordMeanOverlap).toBeGreaterThanOrEqual(0.55)
		expect(sectionShip.rewordMeanOverlap).toBeGreaterThan(baseShip.rewordMeanOverlap)
		expect(sectionShip.rewordMeanOverlap).toBeGreaterThanOrEqual(0.55)
		expect(sectionPermitFlips.total).toBeGreaterThanOrEqual(STUDY_RECORDS_KEEP_FLOOR)
		expect(sectionPermitFlips.negative).toBe(0)
		expect(sectionPermitFlips.bound).toBeLessThanOrEqual(STUDY_RECORDS_KEEP_BOUND_CAP)
		expect(sectionSlice.promptExact).toBeGreaterThanOrEqual(baseSlice.promptExact - 1)

		expect(await computeFileSHA256(resolveOllamaSmolLM2Path())).toBe(baseShaBefore)
		await gpu.clear()

		// 3. Four-runtime interop: CPU strict @orkestrel/infer, llama-server.exe --lora, ollama.exe 0.40.19, PEFT + Safetensors + diffWeights + combineAdapters.
		const backbone = await loadCpuStudyBackbone(resolveOllamaSmolLM2Path(), 512)
		const scratch = createScratch()
		try {
			const interopPrompts: readonly string[] = [
				...slice.prompts.map((spec) => spec.prompt),
				...bundle.rowsByDomain.berth.slice(0, 4).map((row) => row.prompt),
			]
			const llamaParity = await verifyLlamaServerParity(
				backbone,
				trainedAdapter,
				resolveOllamaSmolLM2Path(),
				adapterRun.bytes,
				interopPrompts,
			)
			expect(llamaParity.agreement).toBeGreaterThanOrEqual(0.95)
			expect(llamaParity.meanTop1LogprobDiff).toBeLessThanOrEqual(5e-2)
			expect(llamaParity.maxTop1LogprobDiff).toBeLessThanOrEqual(
				Math.max(8e-2, llamaParity.baseMaxTop1LogprobDiff + 5e-2),
			)
			expect(llamaParity.meanAdapterDeltaDiff).toBeLessThanOrEqual(5e-2)
			expect(llamaParity.maxAdapterExcessDiff).toBeLessThanOrEqual(5e-2)
			expect(llamaParity.scaleZeroMatchesBase).toBe(true)

			const mergedQ80Path = join(scratch.path, 'smollm2-adapter-q80.gguf')
			const mergedSectionPath = join(scratch.path, 'smollm2-section-bf16.gguf')
			const q80Merge = await measureStreamingMergeGGUF(resolveOllamaSmolLM2Path(), mergedQ80Path, {
				adapter: trainedAdapter,
				format: 'Q8_0',
			})
			expect(q80Merge.sizeRatio).toBeLessThanOrEqual(1.02)
			expect(q80Merge.rssDelta).toBeLessThan(MERGE_RSS_DELTA_CEILING)

			const sectionMerge = await measureStreamingMergeGGUF(
				resolveOllamaSmolLM2Path(),
				mergedSectionPath,
				{
					section: trainedSection,
					format: 'BF16',
				},
			)
			expect(sectionMerge.rssDelta).toBeLessThan(MERGE_RSS_DELTA_CEILING)

			const ollamaPrompt = requireValue(slice.prompts[4]).prompt
			const q80Digest = await daemon.uploadBlob(mergedQ80Path)
			await daemon.createModel('s4-smollm2-adapter-q80:latest', q80Digest)
			const ollamaQ80Text = await daemon.generate('s4-smollm2-adapter-q80:latest', ollamaPrompt, 1)

			const sectionDigest = await daemon.uploadBlob(mergedSectionPath)
			await daemon.createModel('s4-smollm2-section-bf16:latest', sectionDigest)
			const ollamaSectionText = await daemon.generate(
				's4-smollm2-section-bf16:latest',
				ollamaPrompt,
				1,
			)

			const q80MergedBackbone = await createBackbone(await createFileSource(mergedQ80Path), {
				executor: createSerialExecutor(),
				strict: true,
				limit: 512,
			})
			const sectionMergedBackbone = await createBackbone(
				await createFileSource(mergedSectionPath),
				{
					executor: createSerialExecutor(),
					strict: true,
					limit: 512,
				},
			)
			try {
				const ollamaTokens = backbone.tokenizer.encode(ollamaPrompt)
				await requireValue(backbone.adapt).call(backbone, trainedAdapter)
				const dynAdapterLogits = await backbone.predict(ollamaTokens)
				const q80Logits = await q80MergedBackbone.predict(ollamaTokens)
				const q80Cosine = computeCosine(dynAdapterLogits, q80Logits)
				const learnAdapterTopText = backbone.tokenizer.decode([findTopTokenId(dynAdapterLogits)])
				expect(q80Cosine).toBeGreaterThanOrEqual(0.995)
				expect(ollamaQ80Text).toBe(learnAdapterTopText)

				await requireValue(backbone.adapt).call(backbone, undefined)
				await requireValue(backbone.section).call(backbone, trainedSection)
				const dynSectionLogits = await backbone.predict(ollamaTokens)
				const mergedSectionLogits = await sectionMergedBackbone.predict(ollamaTokens)
				const sectionCosine = computeCosine(dynSectionLogits, mergedSectionLogits)
				const learnSectionTopText = backbone.tokenizer.decode([findTopTokenId(dynSectionLogits)])
				expect(sectionCosine).toBeGreaterThanOrEqual(0.999)
				expect(ollamaSectionText).toBe(learnSectionTopText)
				await requireValue(backbone.section).call(backbone, undefined)

				const peftRoundTrip = await verifyPEFTRoundTrip(
					adapterRun.bytes,
					backbone.architecture,
					backbone.digest,
				)
				expect(peftRoundTrip.pairs).toBe(trainedAdapter.pairs.length)
				expect(peftRoundTrip.maxByteDiff).toBe(0)
				const reloadedSection = await readSection(
					new MemorySource(buildSectionGGUF(trainedSection, 'BF16')),
				)
				expect(reloadedSection.entries).toHaveLength(trainedSection.entries.length)

				const mergedSfPath = join(scratch.path, 'smollm2-section.safetensors')
				const baseSfPath = join(resolveSmolLM2BF16Dir(), 'model.safetensors')
				await writeMergedFile(
					mergedSfPath,
					mergeSafetensors({
						source: await createFileSource(baseSfPath),
						section: trainedSection,
						architecture: backbone.architecture,
					}),
				)
				const baseSfHeader = await readSafetensorsHeader(await createFileSource(baseSfPath))
				const mergedSfHeader = await readSafetensorsHeader(await createFileSource(mergedSfPath))
				expect(mergedSfHeader.tensors).toHaveLength(baseSfHeader.tensors.length)
				expect(statSync(mergedSfPath).size - mergedSfHeader.offset).toBe(
					statSync(baseSfPath).size - baseSfHeader.offset,
				)

				const weightDiff = await diffWeights({
					before: await createFileSource(resolveOllamaSmolLM2Path()),
					after: await createFileSource(mergedSectionPath),
				})
				const sectionNames = new Set(trainedSection.entries.map((entry) => entry.name))
				const frozenTensors = weightDiff.tensors.filter((tensor) => !sectionNames.has(tensor.name))
				const touchedTensors = weightDiff.tensors.filter((tensor) => sectionNames.has(tensor.name))
				expect(frozenTensors.length).toBeGreaterThan(0)
				expect(frozenTensors.every((tensor) => tensor.exact && tensor.bytes === 0)).toBe(true)
				expect(touchedTensors.length).toBe(sectionNames.size)
				expect(touchedTensors.some((tensor) => !tensor.exact && tensor.frobenius > 0)).toBe(true)

				const secondAdapterRun = await gpu.finetune({
					modelKey: 'smollm2',
					mode: 'adapter',
					rows: finetuneRows,
					adapter: {
						rank: 4,
						alpha: 8,
						targets: ['attn_q', 'attn_v', 'ffn_down'],
					},
					optimizer: { rate: 1e-3, warmup: 2, schedule: 'cosine', clip: 1, decay: 0.01 },
					loop: { epochs: 1, batch: 4, steps: 8, segment: 64, limit: 256, seed: seal.seed + 7 },
				})
				const secondAdapter = new Adapter(
					await readAdapter(new MemorySource(secondAdapterRun.bytes)),
				)
				const combined = await combineAdapters(
					[
						{ adapter: trainedAdapter, weight: 0.8 },
						{ adapter: secondAdapter, weight: 0.2 },
					],
					{ base: backbone.digest },
				)
				const combinedHandle = await gpu.registerAdapter(buildAdapterGGUF(combined))
				const combinedShip = await gpu.evaluate({
					modelKey: 'smollm2',
					handle: combinedHandle,
					limit: 256,
					verdicts: shipmentVerdicts,
					rewords: shipmentRewords,
				})
				const combinedFlips = countFlips({
					expected: shipmentVerdicts.map((row) => row.label),
					before: baseShip.verdictPredictions,
					after: combinedShip.verdictPredictions,
				})
				expect(combinedFlips.positive).toBeGreaterThan(0)
				expect(combinedFlips.negative).toBe(0)
				expect(combinedShip.verdictAccuracy).toBeGreaterThan(baseShip.verdictAccuracy)
				expect(combinedShip.rewordMeanOverlap).toBeGreaterThan(baseShip.rewordMeanOverlap)

				console.info(
					'[finetune:smollm2]',
					JSON.stringify({
						adapterTrainMs: adapterRun.trainMs,
						sectionTrainMs: sectionRun.trainMs,
						base: {
							sliceVerdict: baseSlice.verdictAccuracy,
							sliceParseable: baseSlice.verdictParseableRate,
							sliceReword: baseSlice.rewordMeanOverlap,
							promptsExact: baseSlice.promptExact,
							shipVerdict: baseShip.verdictAccuracy,
							shipReword: baseShip.rewordMeanOverlap,
							permitCorrect: basePermit.verdictCorrect,
						},
						adapter: {
							sliceVerdict: adapterSlice.verdictAccuracy,
							sliceParseable: adapterSlice.verdictParseableRate,
							shipVerdict: adapterShip.verdictAccuracy,
							sliceReword: adapterSlice.rewordMeanOverlap,
							shipReword: adapterShip.rewordMeanOverlap,
							permitPos: adapterPermitFlips.positive,
							permitNeg: adapterPermitFlips.negative,
							permitBound: adapterPermitFlips.bound,
							promptsExact: adapterSlice.promptExact,
						},
						section: {
							sliceVerdict: sectionSlice.verdictAccuracy,
							sliceParseable: sectionSlice.verdictParseableRate,
							shipVerdict: sectionShip.verdictAccuracy,
							sliceReword: sectionSlice.rewordMeanOverlap,
							shipReword: sectionShip.rewordMeanOverlap,
							permitPos: sectionPermitFlips.positive,
							permitNeg: sectionPermitFlips.negative,
							permitBound: sectionPermitFlips.bound,
							promptsExact: sectionSlice.promptExact,
						},
						llamaParity,
						q80Merge: {
							sizeRatio: q80Merge.sizeRatio,
							rssDeltaMiB: roundStudyMetric(q80Merge.rssDelta / (1024 * 1024)),
							cosine: roundStudyMetric(q80Cosine),
						},
						sectionCosine: roundStudyMetric(sectionCosine),
						peftRoundTrip,
						diffWeights: {
							unchanged: weightDiff.unchanged,
							changed: weightDiff.changed,
							frobenius: roundStudyMetric(weightDiff.frobenius),
						},
						combinedShip: {
							verdict: combinedShip.verdictAccuracy,
							reword: combinedShip.rewordMeanOverlap,
						},
					}),
				)
			} finally {
				await q80MergedBackbone.destroy()
				await sectionMergedBackbone.destroy()
				rmSync(mergedQ80Path, { force: true })
				rmSync(mergedSectionPath, { force: true })
			}
		} finally {
			await gpu.clear()
			await backbone.destroy()
			scratch.destroy()
		}
	}, 600_000)

	it('beats headroom on sealed Qwen3.5-0.8B q8_0 adapter and section fits with zero permit flips and four-runtime interop', async () => {
		const [daemon] = daemonHandles
		const [gpu] = gpuHandles
		if (daemon === undefined || gpu === undefined) {
			throw new Error('Isolated Ollama daemon or WebGPU session was not started.')
		}
		await gpu.clear()
		const seal = readStudySealManifest(RECORDS_DIR)
		const bundle = generateStudyRecordsBundle(seal.seed)
		const slice = selectStudyHeadroomSlice(bundle)

		const trainRecords = STUDY_RECORDS_TRAIN_DOMAINS.flatMap(
			(domain) => bundle.rowsByDomain[domain],
		)
		const trainVerdictRows = buildStudyFinetuneRows(
			trainRecords.filter((row) => row.task === 'verdict'),
			true,
		)
		const trainRewordRows = buildStudyFinetuneRows(
			trainRecords.filter((row) => row.task === 'reword'),
		)
		const shipmentVerdicts = bundle.rowsByDomain.shipment.filter((row) => row.task === 'verdict')
		const shipmentRewords = bundle.rowsByDomain.shipment.filter((row) => row.task === 'reword')
		const permitVerdicts = bundle.rowsByDomain.permit.filter((row) => row.task === 'verdict')
		expect(shipmentRewords).toHaveLength(40)
		expect(permitVerdicts.length).toBeGreaterThanOrEqual(STUDY_RECORDS_KEEP_FLOOR)

		const baseShaBefore = await computeFileSHA256(resolveOllamaQwen35Path())
		const baseSlice = await gpu.evaluate({
			modelKey: 'qwen35',
			limit: 256,
			verdicts: slice.verdict,
			rewords: slice.reword,
			prompts: slice.prompts,
		})
		const baseShip = await gpu.evaluate({
			modelKey: 'qwen35',
			limit: 256,
			verdicts: shipmentVerdicts,
			rewords: shipmentRewords,
		})
		const basePermit = await gpu.evaluate({
			modelKey: 'qwen35',
			limit: 256,
			verdicts: permitVerdicts,
		})
		console.info(
			'[finetune:qwen35:base]',
			JSON.stringify({
				sliceVerdict: baseSlice.verdictAccuracy,
				sliceReword: baseSlice.rewordMeanOverlap,
				promptsExact: baseSlice.promptExact,
				shipVerdict: baseShip.verdictAccuracy,
				shipReword: baseShip.rewordMeanOverlap,
				permitCorrect: basePermit.verdictCorrect,
				permitTotal: permitVerdicts.length,
			}),
		)

		// 1. Live mode: 'adapter' composing decoupled verdict + reword LoRAs through combineAdapters into one unified GGUF.
		const verdictRun = await gpu.finetune({
			modelKey: 'qwen35',
			mode: 'adapter',
			rows: trainVerdictRows,
			adapter: {
				rank: 8,
				alpha: 16,
				targets: ['attn_qkv', 'ssm_out', 'attn_q', 'attn_v', 'attn_output', 'ffn_down'],
			},
			optimizer: { rate: 2e-4, warmup: 3, schedule: 'cosine', clip: 1, decay: 0.01 },
			loop: { epochs: 4, batch: 4, steps: 32, segment: 64, limit: 256, seed: seal.seed },
		})
		console.info(
			'[finetune:qwen35:verdictFit]',
			JSON.stringify({ trainMs: verdictRun.trainMs, lastLoss: verdictRun.lastLoss }),
		)
		const rewordRun = await gpu.finetune({
			modelKey: 'qwen35',
			mode: 'adapter',
			rows: trainRewordRows,
			adapter: {
				rank: 8,
				alpha: 16,
				targets: ['attn_qkv', 'ssm_out', 'attn_q', 'attn_v', 'attn_output', 'ffn_down'],
			},
			optimizer: { rate: 4e-4, warmup: 2, schedule: 'cosine', clip: 1, decay: 0.01 },
			loop: { epochs: 2, batch: 4, steps: 8, segment: 64, limit: 256, seed: seal.seed + 1 },
		})
		console.info(
			'[finetune:qwen35:rewordFit]',
			JSON.stringify({ trainMs: rewordRun.trainMs, lastLoss: rewordRun.lastLoss }),
		)

		const verdictAdapter = new Adapter(await readAdapter(new MemorySource(verdictRun.bytes)))
		const rewordAdapter = new Adapter(await readAdapter(new MemorySource(rewordRun.bytes)))
		const trainedAdapter = await combineAdapters(
			[
				{ adapter: verdictAdapter, weight: 1.0 },
				{ adapter: rewordAdapter, weight: 0.65 },
			],
			{ base: requireValue(verdictAdapter.base) },
		)
		const trainedAdapterBytes = buildAdapterGGUF(trainedAdapter)
		const unifiedHandle = await gpu.registerAdapter(trainedAdapterBytes)

		const adapterSlice = await gpu.evaluate({
			modelKey: 'qwen35',
			handle: unifiedHandle,
			limit: 256,
			verdicts: slice.verdict,
			rewords: slice.reword,
			prompts: slice.prompts,
		})
		const adapterShip = await gpu.evaluate({
			modelKey: 'qwen35',
			handle: unifiedHandle,
			limit: 256,
			verdicts: shipmentVerdicts,
			rewords: shipmentRewords,
		})
		const adapterPermit = await gpu.evaluate({
			modelKey: 'qwen35',
			handle: unifiedHandle,
			limit: 256,
			verdicts: permitVerdicts,
		})
		const adapterPermitFlips = countFlips({
			expected: permitVerdicts.map((row) => row.label),
			before: basePermit.verdictPredictions,
			after: adapterPermit.verdictPredictions,
		})
		console.info(
			'[finetune:qwen35:adapter]',
			JSON.stringify({
				verdictTrainMs: verdictRun.trainMs,
				rewordTrainMs: rewordRun.trainMs,
				sliceVerdict: adapterSlice.verdictAccuracy,
				shipVerdict: adapterShip.verdictAccuracy,
				sliceReword: adapterSlice.rewordMeanOverlap,
				shipReword: adapterShip.rewordMeanOverlap,
				permitPos: adapterPermitFlips.positive,
				permitNeg: adapterPermitFlips.negative,
				permitBound: adapterPermitFlips.bound,
				promptsExact: adapterSlice.promptExact,
			}),
		)

		expect(adapterSlice.verdictAccuracy).toBeGreaterThan(baseSlice.verdictAccuracy)
		expect(adapterSlice.verdictAccuracy).toBeGreaterThanOrEqual(0.8)
		expect(adapterShip.verdictAccuracy).toBeGreaterThan(baseShip.verdictAccuracy)
		expect(adapterShip.verdictAccuracy).toBeGreaterThanOrEqual(0.8)
		expect(adapterSlice.rewordMeanOverlap).toBeGreaterThan(baseSlice.rewordMeanOverlap)
		expect(adapterSlice.rewordMeanOverlap).toBeGreaterThanOrEqual(0.8)
		expect(adapterShip.rewordMeanOverlap).toBeGreaterThan(baseShip.rewordMeanOverlap)
		expect(adapterShip.rewordMeanOverlap).toBeGreaterThanOrEqual(0.8)
		expect(adapterPermitFlips.total).toBeGreaterThanOrEqual(STUDY_RECORDS_KEEP_FLOOR)
		expect(adapterPermitFlips.negative).toBe(0)
		expect(adapterPermitFlips.bound).toBeLessThanOrEqual(STUDY_RECORDS_KEEP_BOUND_CAP)
		expect(adapterSlice.promptExact).toBeGreaterThanOrEqual(baseSlice.promptExact - 1)

		// 2. Live mode: 'section' (layer 0 + all 6 attention blocks, norms: false, Q8_0, 4:1 mixed verdict+reword) trained strictly on berth+loan+lease.
		const sectionMixedRows: readonly FinetuneRow[] = [
			...trainVerdictRows,
			...trainVerdictRows,
			...trainVerdictRows,
			...trainVerdictRows,
			...trainRewordRows,
		]
		const sectionRun = await gpu.finetune({
			modelKey: 'qwen35',
			mode: 'section',
			rows: sectionMixedRows,
			section: {
				layers: [0, 3, 7, 11, 15, 19, 23],
				targets: ['attn_qkv', 'ssm_out', 'attn_q', 'attn_v', 'attn_output', 'ffn_down'],
				norms: false,
				format: 'Q8_0',
			},
			optimizer: { rate: 1.2e-5, warmup: 4, schedule: 'cosine', clip: 1, decay: 0.01 },
			loop: { epochs: 4, batch: 4, steps: 40, segment: 64, limit: 256, seed: seal.seed },
		})
		const trainedSection = new Section(await readSection(new MemorySource(sectionRun.bytes)))

		const sectionSlice = await gpu.evaluate({
			modelKey: 'qwen35',
			handle: sectionRun.handle,
			limit: 256,
			verdicts: slice.verdict,
			rewords: slice.reword,
			prompts: slice.prompts,
		})
		const sectionShip = await gpu.evaluate({
			modelKey: 'qwen35',
			handle: sectionRun.handle,
			limit: 256,
			verdicts: shipmentVerdicts,
			rewords: shipmentRewords,
		})
		const sectionPermit = await gpu.evaluate({
			modelKey: 'qwen35',
			handle: sectionRun.handle,
			limit: 256,
			verdicts: permitVerdicts,
		})
		const sectionPermitFlips = countFlips({
			expected: permitVerdicts.map((row) => row.label),
			before: basePermit.verdictPredictions,
			after: sectionPermit.verdictPredictions,
		})
		console.info(
			'[finetune:qwen35:section]',
			JSON.stringify({
				sectionTrainMs: sectionRun.trainMs,
				sliceVerdict: sectionSlice.verdictAccuracy,
				shipVerdict: sectionShip.verdictAccuracy,
				sliceReword: sectionSlice.rewordMeanOverlap,
				shipReword: sectionShip.rewordMeanOverlap,
				permitPos: sectionPermitFlips.positive,
				permitNeg: sectionPermitFlips.negative,
				permitBound: sectionPermitFlips.bound,
				promptsExact: sectionSlice.promptExact,
			}),
		)

		expect(sectionSlice.verdictAccuracy).toBeGreaterThan(baseSlice.verdictAccuracy)
		expect(sectionShip.verdictAccuracy).toBeGreaterThan(baseShip.verdictAccuracy)
		expect(sectionSlice.rewordMeanOverlap).toBeGreaterThan(baseSlice.rewordMeanOverlap)
		expect(sectionShip.rewordMeanOverlap).toBeGreaterThan(baseShip.rewordMeanOverlap)
		expect(sectionPermitFlips.total).toBeGreaterThanOrEqual(STUDY_RECORDS_KEEP_FLOOR)
		expect(sectionPermitFlips.negative).toBe(0)
		expect(sectionPermitFlips.bound).toBeLessThanOrEqual(STUDY_RECORDS_KEEP_BOUND_CAP)
		expect(sectionSlice.promptExact).toBeGreaterThanOrEqual(baseSlice.promptExact - 1)

		expect(await computeFileSHA256(resolveOllamaQwen35Path())).toBe(baseShaBefore)
		await gpu.clear()

		// 3. Four-runtime interop: CPU strict @orkestrel/infer, llama-server.exe --lora, ollama.exe 0.40.19 Q8_0 + section, PEFT bit-exact.
		const backbone = await loadCpuStudyBackbone(resolveOllamaQwen35Path(), 512)
		const scratch = createScratch()
		try {
			const interopPrompts: readonly string[] = [
				...slice.prompts.map((spec) => spec.prompt),
				...bundle.rowsByDomain.berth.slice(0, 4).map((row) => row.prompt),
			]
			const llamaParity = await verifyLlamaServerParity(
				backbone,
				trainedAdapter,
				resolveOllamaQwen35Path(),
				trainedAdapterBytes,
				interopPrompts,
			)
			expect(llamaParity.agreement).toBeGreaterThanOrEqual(0.95)
			expect(llamaParity.meanTop1LogprobDiff).toBeLessThanOrEqual(5e-2)
			expect(llamaParity.maxTop1LogprobDiff).toBeLessThanOrEqual(
				Math.max(8e-2, llamaParity.baseMaxTop1LogprobDiff + 5e-2),
			)
			expect(llamaParity.meanAdapterDeltaDiff).toBeLessThanOrEqual(5e-2)
			expect(llamaParity.maxAdapterExcessDiff).toBeLessThanOrEqual(5e-2)
			expect(llamaParity.scaleZeroMatchesBase).toBe(true)

			const mergedQ80Path = join(scratch.path, 'qwen35-adapter-q80.gguf')
			const mergedSectionPath = join(scratch.path, 'qwen35-section-q80.gguf')
			const q80Merge = await measureStreamingMergeGGUF(resolveOllamaQwen35Path(), mergedQ80Path, {
				adapter: trainedAdapter,
				format: 'Q8_0',
			})
			expect(q80Merge.sizeRatio).toBeLessThanOrEqual(1.02)
			expect(q80Merge.bytes).toBeLessThanOrEqual(QWEN35_Q80_SIZE_CEILING)
			expect(q80Merge.rssDelta).toBeLessThan(MERGE_RSS_DELTA_CEILING)

			const sectionMerge = await measureStreamingMergeGGUF(
				resolveOllamaQwen35Path(),
				mergedSectionPath,
				{
					section: trainedSection,
					format: 'Q8_0',
				},
			)
			expect(sectionMerge.sizeRatio).toBeLessThanOrEqual(1.02)
			expect(sectionMerge.rssDelta).toBeLessThan(MERGE_RSS_DELTA_CEILING)

			const ollamaPrompt = requireValue(slice.prompts[4]).prompt
			const q80Digest = await daemon.uploadBlob(mergedQ80Path)
			await daemon.createModel('s4-qwen35-adapter-q80:latest', q80Digest)
			const ollamaQ80Text = await daemon.generate('s4-qwen35-adapter-q80:latest', ollamaPrompt, 1)

			const sectionDigest = await daemon.uploadBlob(mergedSectionPath)
			await daemon.createModel('s4-qwen35-section-q80:latest', sectionDigest)
			const ollamaSectionText = await daemon.generate(
				's4-qwen35-section-q80:latest',
				ollamaPrompt,
				1,
			)

			const q80MergedBackbone = await createBackbone(await createFileSource(mergedQ80Path), {
				executor: createSerialExecutor(),
				strict: true,
				limit: 512,
			})
			const sectionMergedBackbone = await createBackbone(
				await createFileSource(mergedSectionPath),
				{
					executor: createSerialExecutor(),
					strict: true,
					limit: 512,
				},
			)
			try {
				const ollamaTokens = backbone.tokenizer.encode(ollamaPrompt)
				await requireValue(backbone.adapt).call(backbone, trainedAdapter)
				const dynAdapterLogits = await backbone.predict(ollamaTokens)
				const q80Logits = await q80MergedBackbone.predict(ollamaTokens)
				const q80Cosine = computeCosine(dynAdapterLogits, q80Logits)
				const learnAdapterTopText = backbone.tokenizer.decode([findTopTokenId(dynAdapterLogits)])
				expect(q80Cosine).toBeGreaterThanOrEqual(0.999)
				expect(ollamaQ80Text).toBe(learnAdapterTopText)

				await requireValue(backbone.adapt).call(backbone, undefined)
				await requireValue(backbone.section).call(backbone, trainedSection)
				const dynSectionLogits = await backbone.predict(ollamaTokens)
				const mergedSectionLogits = await sectionMergedBackbone.predict(ollamaTokens)
				const sectionCosine = computeCosine(dynSectionLogits, mergedSectionLogits)
				const learnSectionTopText = backbone.tokenizer.decode([findTopTokenId(dynSectionLogits)])
				expect(sectionCosine).toBeGreaterThanOrEqual(0.999)
				expect(ollamaSectionText).toBe(learnSectionTopText)
				await requireValue(backbone.section).call(backbone, undefined)

				const peftRoundTrip = await verifyPEFTRoundTrip(
					trainedAdapterBytes,
					backbone.architecture,
					backbone.digest,
				)
				expect(peftRoundTrip.pairs).toBe(trainedAdapter.pairs.length)
				expect(peftRoundTrip.maxByteDiff).toBe(0)

				const weightDiff = await diffWeights({
					before: await createFileSource(resolveOllamaQwen35Path()),
					after: await createFileSource(mergedSectionPath),
				})
				const sectionNames = new Set(trainedSection.entries.map((entry) => entry.name))
				const frozenTensors = weightDiff.tensors.filter((tensor) => !sectionNames.has(tensor.name))
				expect(frozenTensors.length).toBeGreaterThan(0)
				expect(frozenTensors.every((tensor) => tensor.exact && tensor.bytes === 0)).toBe(true)

				expect(buildAdapterGGUF(trainedAdapter)).toStrictEqual(trainedAdapterBytes)

				console.info(
					'[finetune:qwen35]',
					JSON.stringify({
						verdictTrainMs: verdictRun.trainMs,
						rewordTrainMs: rewordRun.trainMs,
						sectionTrainMs: sectionRun.trainMs,
						base: {
							sliceVerdict: baseSlice.verdictAccuracy,
							sliceReword: baseSlice.rewordMeanOverlap,
							promptsExact: baseSlice.promptExact,
							shipVerdict: baseShip.verdictAccuracy,
							shipReword: baseShip.rewordMeanOverlap,
							permitCorrect: basePermit.verdictCorrect,
						},
						adapter: {
							sliceVerdict: adapterSlice.verdictAccuracy,
							shipVerdict: adapterShip.verdictAccuracy,
							sliceReword: adapterSlice.rewordMeanOverlap,
							shipReword: adapterShip.rewordMeanOverlap,
							permitPos: adapterPermitFlips.positive,
							permitNeg: adapterPermitFlips.negative,
							permitBound: adapterPermitFlips.bound,
							promptsExact: adapterSlice.promptExact,
						},
						section: {
							sliceVerdict: sectionSlice.verdictAccuracy,
							shipVerdict: sectionShip.verdictAccuracy,
							sliceReword: sectionSlice.rewordMeanOverlap,
							shipReword: sectionShip.rewordMeanOverlap,
							permitPos: sectionPermitFlips.positive,
							permitNeg: sectionPermitFlips.negative,
							permitBound: sectionPermitFlips.bound,
							promptsExact: sectionSlice.promptExact,
						},
						llamaParity,
						q80Merge: {
							sizeRatio: q80Merge.sizeRatio,
							sizeMiB: roundStudyMetric(q80Merge.bytes / (1024 * 1024)),
							rssDeltaMiB: roundStudyMetric(q80Merge.rssDelta / (1024 * 1024)),
							cosine: roundStudyMetric(q80Cosine),
						},
						sectionMerge: {
							sizeRatio: sectionMerge.sizeRatio,
							cosine: roundStudyMetric(sectionCosine),
						},
						peftRoundTrip,
						diffWeights: {
							unchanged: weightDiff.unchanged,
							changed: weightDiff.changed,
							frobenius: roundStudyMetric(weightDiff.frobenius),
						},
					}),
				)
			} finally {
				await q80MergedBackbone.destroy()
				await sectionMergedBackbone.destroy()
				rmSync(mergedQ80Path, { force: true })
				rmSync(mergedSectionPath, { force: true })
			}
		} finally {
			await gpu.clear()
			await backbone.destroy()
			scratch.destroy()
		}
	}, 2_400_000)
})
