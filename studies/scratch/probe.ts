import type { FinetunerStepEvent } from '@orkestrel/train'
import type { IncomingMessage, ServerResponse } from 'node:http'
import type { Browser, Page } from 'playwright'
import type { ViteDevServer } from 'vite'
import type {
	ScratchAgreementBridgeRequest,
	ScratchBrowserTicketOptions,
	ScratchGradientBridgeRequest,
	ScratchGradientTensor,
	ScratchLatencyProbeRequest,
	ScratchLatencyProbeResult,
	ScratchP2aSchemaResult,
	ScratchTicketBridgeRequest,
	ScratchTicketBridgeResult,
	ScratchTimingProbeRequest,
	ScratchViteBridgeRoutes,
} from './types.ts'
import { isArray, isFiniteNumber, isRecord, isSafeInteger, isString } from '@orkestrel/contract'
import {
	createBackbone,
	createSerialExecutor,
	digestBytes,
	InferError,
	MemorySource,
} from '@orkestrel/infer'
import { buildInitialGGUF, isCheckpointId } from '@orkestrel/train'
import { createFileCheckpointStore } from '@orkestrel/train/server'
import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'
import { createServer as createViteServer } from 'vite'
import { resolveBrowser, resolvePinnedBrowser } from '../../configs/browsers.ts'
import { TRAIN_WORKSPACE_ROOT } from '../../tests/setupOllama.ts'
import {
	handleStudyHTTPCheckpointRequest,
	isStudySha256,
	readStudyHTTPBody,
	readStudyRequestPathname,
	resolveStudyMaxBodyBytes,
	sendStudyBytesResponse,
	sendStudyTextResponse,
} from '../shared/index.ts'
import {
	SCRATCH_BRIDGE_KEY,
	SCRATCH_BRIDGE_READY_KEY,
	SCRATCH_BROWSER_HTML,
	SCRATCH_HTTP_MAX_BODY_BYTES,
	SCRATCH_TIMING_STEPS,
	SCRATCH_TIMING_WARMUP,
	SCRATCH_UNSLOTH_PATH,
	SCRATCH_VOCABULARY,
} from './constants.ts'
import {
	buildScratchArchitecture,
	buildScratchProbeMetadata,
	measureScratchBackboneLatency,
	readScratchRungSpec,
} from './helpers.ts'
import { parseScratchTicketRecord } from './ticket.ts'

const SCRATCH_P2A_PROBE_KEYS = Object.freeze([
	'optim',
	'lr_scheduler_type',
	'fp16',
	'bf16',
	'max_grad_norm',
	'resume_from_checkpoint',
] as const)

const SCRATCH_P2A_PROBE_YAML = [
	'model: dummy-model',
	'data:',
	'  local_dataset:',
	'    - dummy.jsonl',
	'  format_type: raw',
	'training:',
	'  training_type: full',
	'  max_seq_length: 2048',
	'  load_in_4bit: false',
	'  output_dir: dummy-out',
	'  max_steps: 20',
	'  save_steps: 10',
	'  optim: adamw_torch',
	'  lr_scheduler_type: cosine',
	'  fp16: false',
	'  bf16: false',
	'  max_grad_norm: 1.0',
	'  resume_from_checkpoint: checkpoint-10',
	'',
].join('\n')

async function handleScratchBridgeRequest(
	req: IncomingMessage,
	res: ServerResponse,
	routes: ScratchViteBridgeRoutes | undefined,
	maxBodyBytes: number,
): Promise<boolean> {
	const pathname = readStudyRequestPathname(req.url)
	const method = req.method ?? 'GET'

	if (pathname === '/scratch-asset/base.gguf') {
		if (method !== 'GET') {
			sendStudyTextResponse(
				req,
				res,
				405,
				`Unsupported method ${method} for /scratch-asset/base.gguf.`,
			)
			return true
		}
		if (routes?.baseBytes === undefined) {
			sendStudyTextResponse(req, res, 404, 'Base GGUF asset is not mounted.')
			return true
		}
		sendStudyBytesResponse(res, 'application/octet-stream', routes.baseBytes)
		return true
	}

	if (pathname === '/scratch-asset/feed.jsonl') {
		if (method !== 'GET') {
			sendStudyTextResponse(
				req,
				res,
				405,
				`Unsupported method ${method} for /scratch-asset/feed.jsonl.`,
			)
			return true
		}
		if (routes?.feedBytes === undefined) {
			sendStudyTextResponse(req, res, 404, 'Feed JSONL asset is not mounted.')
			return true
		}
		sendStudyBytesResponse(res, 'application/x-ndjson; charset=utf-8', routes.feedBytes)
		return true
	}

	if (await handleStudyHTTPCheckpointRequest(req, res, routes?.checkpointStore, maxBodyBytes)) {
		return true
	}

	if (pathname === '/scratch-section') {
		if (method !== 'POST') {
			sendStudyTextResponse(req, res, 405, `Unsupported method ${method} for /scratch-section.`)
			return true
		}
		if (routes?.section === undefined) {
			sendStudyTextResponse(req, res, 404, 'Section upload route is not mounted.')
			return true
		}
		const body = await readStudyHTTPBody(req, maxBodyBytes)
		if (!body.ok) {
			if (body.aborted) {
				if (!req.destroyed) req.destroy()
				return true
			}
			sendStudyTextResponse(req, res, body.status, body.message, true)
			return true
		}
		await routes.section(body.bytes)
		res.statusCode = 204
		res.end()
		return true
	}

	return false
}

/** Starts the Vite dev server that serves the scratch browser probe harness page and optional HTTP bridge endpoints. */
export async function startScratchViteServer(
	routes?: ScratchViteBridgeRoutes,
): Promise<ViteDevServer> {
	const maxBodyBytes = resolveStudyMaxBodyBytes(routes?.maxBodyBytes, SCRATCH_HTTP_MAX_BODY_BYTES)
	const vite = await createViteServer({
		configFile: false,
		root: TRAIN_WORKSPACE_ROOT,
		resolve: {
			alias: {
				'@src/core': join(TRAIN_WORKSPACE_ROOT, 'src/core/index.ts'),
				'@orkestrel/train': join(TRAIN_WORKSPACE_ROOT, 'src/core/index.ts'),
			},
		},
		optimizeDeps: { noDiscovery: true },
		publicDir: false,
		cacheDir: join(TRAIN_WORKSPACE_ROOT, 'tmp/harness-vite'),
		logLevel: 'error',
		plugins: [
			{
				name: 'scratch-study-html',
				configureServer(server) {
					server.middlewares.use((req, res, next) => {
						if (req.url === '/favicon.ico') {
							res.statusCode = 204
							res.end()
							return
						}
						if (req.url === '/' || req.url === '/index.html') {
							server.transformIndexHtml(req.url, SCRATCH_BROWSER_HTML).then((html) => {
								res.setHeader('content-type', 'text/html; charset=utf-8')
								res.end(html)
							}, next)
							return
						}
						handleScratchBridgeRequest(req, res, routes, maxBodyBytes).then(
							(handled) => {
								if (!handled) {
									next()
								}
							},
							(error) => {
								if (!res.headersSent) {
									sendStudyTextResponse(
										req,
										res,
										500,
										error instanceof Error ? error.message : String(error),
									)
								}
							},
						)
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
	return vite
}

/** Opens the harness page and waits for the scratch browser bridge to report ready. */
export async function openScratchPage(browser: Browser, origin: string): Promise<Page> {
	const page = await browser.newPage()
	page.on('pageerror', (err) => {
		console.error('[scratch-browser-pageerror]', err.message)
	})
	page.on('console', (msg) => {
		if (msg.type() === 'error') {
			console.error('[scratch-browser-console]', msg.text())
		}
	})
	await page.goto(`${origin}/`, { waitUntil: 'load' })
	await page.waitForFunction(
		`globalThis[${JSON.stringify(SCRATCH_BRIDGE_READY_KEY)}] === true`,
		undefined,
		{ timeout: 60_000 },
	)
	return page
}

function invokeScratchBridge(
	page: Page,
	method: 'timing' | 'latency' | 'ticket' | 'agreement' | 'gradient',
	request:
		| ScratchTimingProbeRequest
		| ScratchLatencyProbeRequest
		| ScratchTicketBridgeRequest
		| ScratchAgreementBridgeRequest
		| ScratchGradientBridgeRequest,
): Promise<unknown> {
	return page.evaluate(
		({
			payload,
			key,
			name,
		}: {
			payload:
				| ScratchTimingProbeRequest
				| ScratchLatencyProbeRequest
				| ScratchTicketBridgeRequest
				| ScratchAgreementBridgeRequest
				| ScratchGradientBridgeRequest
			key: string
			name: string
		}) => {
			const bridge = Reflect.get(globalThis, key)
			const call =
				typeof bridge === 'object' && bridge !== null ? Reflect.get(bridge, name) : undefined
			if (typeof call !== 'function') throw new Error(`Missing ${key}.${name}.`)
			return call.call(bridge, payload)
		},
		{ payload: request, key: SCRATCH_BRIDGE_KEY, name: method },
	)
}

function parseScratchStepEvent(raw: unknown): FinetunerStepEvent | undefined {
	if (
		!isRecord(raw) ||
		!isSafeInteger(raw['step']) ||
		raw['step'] < 1 ||
		!isSafeInteger(raw['epoch']) ||
		raw['epoch'] < 0 ||
		!isSafeInteger(raw['cursor']) ||
		raw['cursor'] < 0 ||
		!isFiniteNumber(raw['loss']) ||
		!isSafeInteger(raw['tokens']) ||
		raw['tokens'] < 0 ||
		!isFiniteNumber(raw['rate']) ||
		!isFiniteNumber(raw['norm'])
	) {
		return undefined
	}
	const preference = raw['preference']
	const wins = raw['wins']
	if (preference !== undefined && !isFiniteNumber(preference)) {
		return undefined
	}
	if (wins !== undefined && !isFiniteNumber(wins)) {
		return undefined
	}
	return Object.freeze({
		step: raw['step'],
		epoch: raw['epoch'],
		cursor: raw['cursor'],
		loss: raw['loss'],
		tokens: raw['tokens'],
		rate: raw['rate'],
		norm: raw['norm'],
		...(preference === undefined ? {} : { preference }),
		...(wins === undefined ? {} : { wins }),
	})
}

function parseScratchTicketBridgeResponse(raw: unknown): ScratchTicketBridgeResult {
	if (!isRecord(raw)) {
		throw new InferError('Browser ticket bridge returned a non-object result.', {
			code: 'FORMAT',
		})
	}
	const ticket = parseScratchTicketRecord(raw['ticket'])
	if (ticket === undefined || typeof raw['completed'] !== 'boolean') {
		throw new InferError('Browser ticket bridge returned malformed ticket metadata.', {
			code: 'FORMAT',
		})
	}
	if (!isSafeInteger(raw['step']) || raw['step'] < 0) {
		throw new InferError('Browser ticket bridge returned an invalid step count.', {
			code: 'FORMAT',
		})
	}
	const dataset = raw['dataset']
	if (dataset !== undefined && !isStudySha256(dataset)) {
		throw new InferError('Browser ticket bridge returned an invalid dataset digest.', {
			code: 'FORMAT',
		})
	}
	const section = raw['section']
	if (section !== undefined && !isStudySha256(section)) {
		throw new InferError('Browser ticket bridge returned an invalid section digest.', {
			code: 'FORMAT',
		})
	}
	if (!Array.isArray(raw['history'])) {
		throw new InferError('Browser ticket bridge returned a non-array step history.', {
			code: 'FORMAT',
		})
	}
	const history: FinetunerStepEvent[] = []
	for (let index = 0; index < raw['history'].length; index += 1) {
		const parsed = parseScratchStepEvent(raw['history'][index])
		if (parsed === undefined) {
			throw new InferError(`Browser ticket bridge step history entry ${index} is malformed.`, {
				code: 'FORMAT',
				context: { index },
			})
		}
		history.push(parsed)
	}
	return Object.freeze({
		ticket,
		completed: raw['completed'],
		step: raw['step'],
		...(dataset === undefined ? {} : { dataset }),
		...(section === undefined ? {} : { section }),
		history: Object.freeze(history),
	})
}

/** Launches headless Chromium with WebGPU enabled and invokes one probe method on the scratch browser bridge. */
export async function runScratchBrowserProbe(
	method: 'timing' | 'latency',
	request: ScratchTimingProbeRequest | ScratchLatencyProbeRequest,
): Promise<unknown> {
	const vite = await startScratchViteServer()
	const browserHolder: { value?: Browser } = {}
	try {
		const launchOpts = resolveBrowser(resolvePinnedBrowser(), process.platform, process.env)
		const browser = await chromium.launch({
			headless: true,
			...(launchOpts.launchOptions ?? {}),
			args: ['--force_high_performance_gpu'],
		})
		browserHolder.value = browser
		const page = await openScratchPage(
			browser,
			(vite.resolvedUrls?.local[0] ?? '').replace(/\/$/u, ''),
		)
		return await invokeScratchBridge(page, method, request)
	} finally {
		await browserHolder.value?.close().catch(() => undefined)
		await vite.close().catch(() => undefined)
	}
}

/** Runs a WebGPU loss trajectory inside headless Chromium over HTTP-served base weights and returns per-step losses. */
export async function runScratchBrowserAgreement(
	baseBytes: Uint8Array<ArrayBuffer>,
	request: ScratchAgreementBridgeRequest,
): Promise<readonly number[]> {
	const vite = await startScratchViteServer({ baseBytes })
	const browserHolder: { value?: Browser } = {}
	try {
		const launchOpts = resolveBrowser(resolvePinnedBrowser(), process.platform, process.env)
		const browser = await chromium.launch({
			headless: true,
			...(launchOpts.launchOptions ?? {}),
			args: ['--force_high_performance_gpu'],
		})
		browserHolder.value = browser
		const page = await openScratchPage(
			browser,
			(vite.resolvedUrls?.local[0] ?? '').replace(/\/$/u, ''),
		)
		const raw = await invokeScratchBridge(page, 'agreement', request)
		if (!Array.isArray(raw) || raw.length === 0 || !raw.every((value) => isFiniteNumber(value))) {
			throw new InferError(
				'Browser agreement bridge returned malformed non-finite loss trajectory.',
				{ code: 'FORMAT' },
			)
		}
		return Object.freeze([...raw])
	} finally {
		await browserHolder.value?.close().catch(() => undefined)
		await vite.close().catch(() => undefined)
	}
}

function parseScratchGradientTensors(raw: unknown): readonly ScratchGradientTensor[] {
	if (!isArray(raw) || raw.length === 0) {
		throw new InferError(
			'Browser gradient bridge returned a non-array or empty tensor gradient list.',
			{ code: 'FORMAT' },
		)
	}
	const tensors: ScratchGradientTensor[] = []
	for (let index = 0; index < raw.length; index += 1) {
		const entry = raw[index]
		if (!isRecord(entry) || !isString(entry['name']) || entry['name'].length === 0) {
			throw new InferError(
				`Browser gradient bridge tensor entry ${index} is missing a valid name.`,
				{ code: 'FORMAT', context: { index } },
			)
		}
		const values = entry['values']
		if (!isArray(values) || !values.every(isFiniteNumber)) {
			throw new InferError(
				`Browser gradient bridge tensor "${entry['name']}" returned non-finite gradient entries.`,
				{ code: 'FORMAT', context: { index, name: entry['name'] } },
			)
		}
		tensors.push(
			Object.freeze({
				name: entry['name'],
				values: Object.freeze([...values]),
			}),
		)
	}
	return Object.freeze(tensors)
}

/** Reads WebGPU step-1 analytical gradients inside headless Chromium over HTTP-served base weights. */
export async function runScratchBrowserGradient(
	baseBytes: Uint8Array<ArrayBuffer>,
	request: ScratchGradientBridgeRequest,
): Promise<readonly ScratchGradientTensor[]> {
	const vite = await startScratchViteServer({ baseBytes })
	const browserHolder: { value?: Browser } = {}
	try {
		const launchOpts = resolveBrowser(resolvePinnedBrowser(), process.platform, process.env)
		const browser = await chromium.launch({
			headless: true,
			...(launchOpts.launchOptions ?? {}),
			args: ['--force_high_performance_gpu'],
		})
		browserHolder.value = browser
		const page = await openScratchPage(
			browser,
			(vite.resolvedUrls?.local[0] ?? '').replace(/\/$/u, ''),
		)
		const raw = await invokeScratchBridge(page, 'gradient', request)
		return parseScratchGradientTensors(raw)
	} finally {
		await browserHolder.value?.close().catch(() => undefined)
		await vite.close().catch(() => undefined)
	}
}

/** Executes one WebGPU training ticket in headless Chromium with pre-serve feed and post-run dataset/section digest verification. */
export async function runScratchBrowserTicket(options: ScratchBrowserTicketOptions): Promise<{
	readonly result: ScratchTicketBridgeResult
	readonly sectionBytes?: Uint8Array<ArrayBuffer>
}> {
	if (!isCheckpointId(options.request.checkpoint)) {
		throw new InferError(
			`Browser ticket checkpoint id ${JSON.stringify(options.request.checkpoint)} is invalid.`,
			{ code: 'ARGUMENT', context: { checkpoint: options.request.checkpoint } },
		)
	}
	const actualFeedDigest = await digestBytes(options.feedBytes)
	if (actualFeedDigest !== options.expectedFeedDigest) {
		throw new InferError(
			`Feed digest ${actualFeedDigest} disagrees with expected ${options.expectedFeedDigest} before serving.`,
			{
				code: 'BINDING',
				context: { expected: options.expectedFeedDigest, actual: actualFeedDigest },
			},
		)
	}
	const checkpointStore = createFileCheckpointStore({ directory: options.checkpointDir })
	const sectionState: { bytes: Uint8Array<ArrayBuffer> | undefined } = { bytes: undefined }
	const vite = await startScratchViteServer({
		baseBytes: options.baseBytes,
		feedBytes: options.feedBytes,
		checkpointStore,
		section: (bytes) => {
			sectionState.bytes = bytes
		},
	})
	const browserHolder: { value?: Browser } = {}
	try {
		const launchOpts = resolveBrowser(resolvePinnedBrowser(), process.platform, process.env)
		const browser = await chromium.launch({
			headless: true,
			...(launchOpts.launchOptions ?? {}),
			args: ['--force_high_performance_gpu'],
		})
		browserHolder.value = browser
		const page = await openScratchPage(
			browser,
			(vite.resolvedUrls?.local[0] ?? '').replace(/\/$/u, ''),
		)
		const rawResult = await invokeScratchBridge(page, 'ticket', options.request)
		const result = parseScratchTicketBridgeResponse(rawResult)
		if (result.completed) {
			if (result.dataset !== options.expectedDatasetDigest) {
				throw new InferError(
					`Browser ticket dataset digest ${String(result.dataset)} disagrees with expected ${options.expectedDatasetDigest}.`,
					{
						code: 'BINDING',
						context: { expected: options.expectedDatasetDigest, actual: result.dataset },
					},
				)
			}
			if (sectionState.bytes === undefined) {
				throw new InferError(
					'Completed browser ticket did not upload exported section GGUF bytes.',
					{ code: 'FORMAT' },
				)
			}
			const actualSectionDigest = await digestBytes(sectionState.bytes)
			if (result.section === undefined || actualSectionDigest !== result.section) {
				throw new InferError(
					`Uploaded section digest ${actualSectionDigest} disagrees with returned section digest ${String(result.section)}.`,
					{
						code: 'BINDING',
						context: { expected: result.section, actual: actualSectionDigest },
					},
				)
			}
		}
		return Object.freeze({
			result,
			...(sectionState.bytes === undefined ? {} : { sectionBytes: sectionState.bytes }),
		})
	} finally {
		await browserHolder.value?.close().catch(() => undefined)
		await vite.close().catch(() => undefined)
	}
}

/** Measures steady-state WASM decode latency and serial pair-equivalent latency on Node for one rung. */
export async function probeScratchWasmLatency(rung: 1 | 2): Promise<ScratchLatencyProbeResult> {
	const spec = readScratchRungSpec(rung)
	const architecture = buildScratchArchitecture(spec)
	const baseBytes = buildInitialGGUF({
		architecture,
		context: spec.context,
		metadata: buildScratchProbeMetadata(SCRATCH_VOCABULARY),
		seed: 100 + rung,
	})
	const backbone = await createBackbone(new MemorySource(baseBytes), {
		executor: createSerialExecutor(),
		strict: false,
		limit: spec.context,
	})
	try {
		return await measureScratchBackboneLatency(backbone, rung, 'wasm', spec.context)
	} finally {
		await backbone.destroy()
	}
}

function readProcessStreamText(value: unknown): string {
	if (typeof value === 'string') return value
	if (Buffer.isBuffer(value)) return value.toString('utf8')
	return ''
}

function runScratchUnslothDryRun(yamlPath: string): {
	readonly exitCode: number
	readonly stdout: string
	readonly stderr: string
} {
	try {
		const stdout = execFileSync(
			SCRATCH_UNSLOTH_PATH,
			['train', '--dry-run', '--config', yamlPath],
			{
				encoding: 'utf8',
				stdio: ['ignore', 'pipe', 'pipe'],
			},
		)
		return { exitCode: 0, stdout, stderr: '' }
	} catch (error) {
		if (!isRecord(error)) {
			return { exitCode: 1, stdout: '', stderr: String(error) }
		}
		const status = error['status']
		const exitCode = typeof status === 'number' && Number.isInteger(status) ? status : 1
		return {
			exitCode,
			stdout: readProcessStreamText(error['stdout']),
			stderr: readProcessStreamText(error['stderr']),
		}
	}
}

function collectRejectedP2aKeys(
	exitCode: number,
	stdout: string,
	stderr: string,
): readonly string[] {
	const combined = `${stderr}\n${stdout}`
	const lines = combined.split(/\r?\n/u)
	const rejectionCue =
		/\b(?:unknown|unrecognized|unexpected|invalid|unsupported|rejected|ignored|extra|disallowed|forbidden|not\s+permitted|not\s+allowed)\b/iu
	return SCRATCH_P2A_PROBE_KEYS.filter((key) => {
		const pattern = new RegExp(`\\b${key}\\b`, 'u')
		if (exitCode !== 0 && pattern.test(combined)) return true
		return lines.some((line) => pattern.test(line) && rejectionCue.test(line))
	})
}

/** Validates the `P2a` step 1 Unsloth CLI training schema through `unsloth train --dry-run`. */
export function probeScratchP2aSchema(): ScratchP2aSchemaResult {
	const yamlPath = join(TRAIN_WORKSPACE_ROOT, 'tmp', 'claude', 'p2a-schema-check.yaml')
	mkdirSync(dirname(yamlPath), { recursive: true })
	writeFileSync(yamlPath, SCRATCH_P2A_PROBE_YAML, 'utf8')
	try {
		const args = ['train', '--dry-run', '--config', yamlPath]
		const result = runScratchUnslothDryRun(yamlPath)
		const rejectedKeys = collectRejectedP2aKeys(result.exitCode, result.stdout, result.stderr)
		return {
			command: [SCRATCH_UNSLOTH_PATH, ...args],
			exitCode: result.exitCode,
			passed: result.exitCode === 0 && rejectedKeys.length === 0,
			rejectedKeys,
			stdout: result.stdout,
			stderr: result.stderr,
		}
	} finally {
		if (existsSync(yamlPath)) {
			rmSync(yamlPath, { force: true })
		}
	}
}

function readScratchCliFlag(args: readonly string[], flag: string): string | undefined {
	const index = args.indexOf(flag)
	return index >= 0 ? args[index + 1] : undefined
}

function parseScratchRungFlag(raw: string | undefined): 1 | 2 {
	if (raw === '1') return 1
	if (raw === '2') return 2
	throw new InferError(`Invalid --rung value ${JSON.stringify(raw)}; pass --rung 1 or --rung 2.`, {
		code: 'ARGUMENT',
	})
}

function parseScratchIntegerFlag(
	raw: string | undefined,
	fallback: number | undefined,
	flag: string,
	min: number,
): number {
	if (raw === undefined) {
		if (fallback !== undefined) return fallback
		throw new InferError(`Missing required ${flag} argument.`, { code: 'ARGUMENT' })
	}
	const parsed = Number(raw)
	if (!Number.isSafeInteger(parsed) || parsed < min) {
		throw new InferError(
			`Invalid ${flag} value ${JSON.stringify(raw)}; expected integer >= ${min}.`,
			{
				code: 'ARGUMENT',
			},
		)
	}
	return parsed
}

function parseScratchBooleanFlag(
	raw: string | undefined,
	fallback: boolean,
	flag: string,
): boolean {
	if (raw === undefined) return fallback
	if (raw === 'true') return true
	if (raw === 'false') return false
	throw new InferError(`Invalid ${flag} value ${JSON.stringify(raw)}; pass true or false.`, {
		code: 'ARGUMENT',
	})
}

async function runScratchProbeMode(args: readonly string[], mode: string): Promise<unknown> {
	if (mode === 'timing') {
		const rung = parseScratchRungFlag(readScratchCliFlag(args, '--rung'))
		const batch = parseScratchIntegerFlag(
			readScratchCliFlag(args, '--batch'),
			undefined,
			'--batch',
			1,
		)
		const warmup = parseScratchIntegerFlag(
			readScratchCliFlag(args, '--warmup'),
			SCRATCH_TIMING_WARMUP,
			'--warmup',
			0,
		)
		const steps = parseScratchIntegerFlag(
			readScratchCliFlag(args, '--steps'),
			SCRATCH_TIMING_STEPS,
			'--steps',
			1,
		)
		const strict = parseScratchBooleanFlag(readScratchCliFlag(args, '--strict'), false, '--strict')
		const rawSegment = readScratchCliFlag(args, '--segment')
		const segment =
			rawSegment === undefined
				? undefined
				: parseScratchIntegerFlag(rawSegment, undefined, '--segment', 1)
		return runScratchBrowserProbe('timing', {
			rung,
			batch,
			warmup,
			steps,
			strict,
			...(segment === undefined ? {} : { segment }),
		})
	}
	if (mode === 'latency') {
		const rung = parseScratchRungFlag(readScratchCliFlag(args, '--rung'))
		const webgpu = await runScratchBrowserProbe('latency', { rung })
		const wasm = await probeScratchWasmLatency(rung)
		return { rung, webgpu, wasm }
	}
	if (mode === 'p2a-schema') {
		return probeScratchP2aSchema()
	}
	throw new InferError(
		`Unknown --mode ${JSON.stringify(mode)}; pass timing, latency, or p2a-schema.`,
		{ code: 'ARGUMENT' },
	)
}

/** Executes the `studies/scratch/probe.ts` CLI entrypoint (`--mode timing | latency | p2a-schema`). */
export async function executeScratchProbeCommand(args: readonly string[]): Promise<void> {
	const mode = readScratchCliFlag(args, '--mode')
	if (mode === undefined) {
		throw new InferError('Missing required --mode argument (timing, latency, or p2a-schema).', {
			code: 'ARGUMENT',
		})
	}
	const payload = await runScratchProbeMode(args, mode)
	const json = JSON.stringify(payload, null, 2)
	const outPath = readScratchCliFlag(args, '--out')
	if (outPath !== undefined) {
		const resolvedOut = resolve(outPath)
		mkdirSync(dirname(resolvedOut), { recursive: true })
		writeFileSync(resolvedOut, `${json}\n`, 'utf8')
	}
	console.log(json)
}

if (
	process.argv[1] !== undefined &&
	existsSync(process.argv[1]) &&
	resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
	await executeScratchProbeCommand(process.argv.slice(2))
}
