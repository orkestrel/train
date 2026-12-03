// Gate-first D108 probe for Step 7a item 18 (Real-model BF16 LISA re-read under #33).
// Re-runs Step 4's SmolLM2-135M BF16 LISA configuration (blocks: 4, interval: 10, layers 22..29,
// 24 steps, norms: false) on WebGPU under both deterministic RNE (stochastic: false) and #33
// counter-seeded MixHash SR (stochastic: true, seed: seal.seed), and checks the #18 closure bar
// (sliceReword >= 0.650, promptsExact >= 15/16, permitNeg === 0).
// Build first, then run from train's root (or s7a worktree):
//   node --experimental-strip-types studies/generators/rehearseLisa.ts

import type { FinetuneRow } from '@orkestrel/train'
import type { IncomingMessage, ServerResponse } from 'node:http'
import type { Browser, Page } from 'playwright'
import { createReadStream, existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { createServer as createHttpServer } from 'node:http'
import { extname, join, resolve, sep } from 'node:path'
import { isArray, isNumber, isRecord, isString } from '@orkestrel/contract'
import { checkRowProvenance, countFlips } from '@orkestrel/train'
import { chromium } from 'playwright'
import { resolveBrowser, resolvePinnedBrowser } from '../../configs/browsers.ts'
import { resolveOllamaSmolLM2Path, TRAIN_WORKSPACE_ROOT } from '../../tests/setupOllama.ts'
import {
	generateStudyRecordsBundle,
	readStudySealManifest,
	selectStudyHeadroomSlice,
	STUDY_RECORDS_REWORD_MAX_TOKENS,
	STUDY_RECORDS_TRAIN_DOMAINS,
	STUDY_RECORDS_VERDICT_MAX_TOKENS,
} from '../records/index.ts'

const LISA_REWORD_TARGET = 0.65
const LISA_PROMPTS_TARGET = 15
const LISA_LAYERS = Object.freeze([22, 23, 24, 25, 26, 27, 28, 29])
const LISA_TARGETS = Object.freeze(['attn_q', 'attn_v', 'attn_output', 'ffn_down'] as const)
const MIME_TYPES: Readonly<Record<string, string>> = {
	'.js': 'text/javascript; charset=utf-8',
	'.mjs': 'text/javascript; charset=utf-8',
	'.json': 'application/json; charset=utf-8',
	'.html': 'text/html; charset=utf-8',
	'.wasm': 'application/wasm',
}

interface EvaluateOutcome {
	readonly verdictPredictions: readonly string[]
	readonly verdictCorrect: number
	readonly verdictAccuracy: number
	readonly verdictParseableRate: number
	readonly rewordMeanOverlap: number
	readonly promptExact: number
}

interface FinetuneOutcome {
	readonly handle: string
	readonly trainMs: number
	readonly firstLoss: number
	readonly lastLoss: number
}

const REHEARSE_LISA_SCRIPT = `
import * as learn from '@orkestrel/infer'
import * as learnBrowser from '@orkestrel/infer/browser'
import * as train from '@orkestrel/train'

let modelEntry
const sections = new Map()
let nextId = 1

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

async function ensureModel(url, limit) {
	if (modelEntry !== undefined && modelEntry.limit >= limit) return modelEntry
	if (modelEntry !== undefined && modelEntry.backbone !== undefined) {
		await modelEntry.backbone.destroy()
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
	modelEntry = { buf, digest, architecture, tokenizer, weights, memory, limit, backbone: undefined }
	return modelEntry
}

async function ensureForwardBackbone(entry) {
	if (entry.backbone !== undefined) return entry.backbone
	entry.backbone = await learn.createBackbone(new learn.MemorySource(entry.buf), {
		executor: learn.createSerialExecutor(),
		forward: (opts, sig) =>
			learnBrowser.createGraphicsForward(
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

async function runSectionFinetune(req) {
	const entry = await ensureModel(req.modelUrl, req.loop.limit)
	await releaseForwardBackbone(entry)
	const backward = await learnBrowser.createGraphicsBackward({
		context: { memory: entry.memory, strict: false, architecture: entry.architecture, limit: req.loop.limit },
		weights: entry.weights,
		base: entry.digest,
		request: { powerPreference: 'high-performance' },
	})
	try {
		const t0 = performance.now()
		const result = await new train.Finetuner({
			mode: 'section',
			backward,
			tokenizer: entry.tokenizer,
			architecture: entry.architecture,
			base: entry.digest,
			rows: req.rows,
			section: req.section,
			optimizer: req.optimizer,
			loop: req.loop,
		}).execute()
		const trainMs = Math.round(performance.now() - t0)
		const handle = 'sec-' + String(nextId)
		nextId += 1
		sections.set(handle, result.section)
		return {
			handle,
			trainMs,
			firstLoss: result.history[0] ? result.history[0].loss : 0,
			lastLoss: result.history.length > 0 ? result.history[result.history.length - 1].loss : 0,
		}
	} finally {
		await backward.destroy()
	}
}

async function runEvaluate(req) {
	const entry = await ensureModel(req.modelUrl, req.limit)
	const bb = await ensureForwardBackbone(entry)
	await bb.section?.(undefined)
	if (req.handle !== undefined) {
		const sec = sections.get(req.handle)
		if (sec === undefined) throw new Error('Missing GPU section ' + req.handle)
		await bb.section?.(sec)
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
	await bb.section?.(undefined)
	const verdictTotal = (req.verdicts ?? []).length
	return {
		verdictPredictions,
		verdictCorrect,
		verdictAccuracy: verdictTotal === 0 ? 0 : Math.round((verdictCorrect / verdictTotal) * 1_000_000) / 1_000_000,
		verdictParseableRate: verdictTotal === 0 ? 0 : Math.round((verdictParseable / verdictTotal) * 1_000_000) / 1_000_000,
		rewordMeanOverlap: rewordCount === 0 ? 0 : Math.round((rewordOverlapSum / rewordCount) * 1_000_000) / 1_000_000,
		promptExact,
	}
}

async function runClear() {
	if (modelEntry !== undefined) {
		await releaseForwardBackbone(modelEntry)
		modelEntry = undefined
	}
	sections.clear()
	return { ok: true }
}

globalThis.rehearseLisaGpu = {
	async dispatch(req) {
		if (req.op === 'finetune') return runSectionFinetune(req)
		if (req.op === 'evaluate') return runEvaluate(req)
		if (req.op === 'clear') return runClear()
		throw new Error('Unknown rehearseLisaGpu op ' + String(req.op))
	},
}
globalThis.rehearseLisaReady = true
`

function resolveStudyImportMap(): Readonly<Record<string, string>> {
	const entries: Array<[string, string]> = [
		['@orkestrel/train', '/dist/src/core/index.js'],
		['@orkestrel/train/browser', '/dist/src/browser/index.js'],
		['@orkestrel/train/server', '/dist/src/server/index.js'],
	]
	const scopeRoot = join(TRAIN_WORKSPACE_ROOT, 'node_modules', '@orkestrel')
	if (existsSync(scopeRoot)) {
		for (const name of readdirSync(scopeRoot)) {
			if (name === 'train') continue
			try {
				const manifest: unknown = JSON.parse(
					readFileSync(join(scopeRoot, name, 'package.json'), 'utf8'),
				)
				const exported = isRecord(manifest) ? manifest['exports'] : undefined
				if (!isRecord(exported)) continue
				for (const [subpath, entry] of Object.entries(exported)) {
					if (!subpath.startsWith('.')) continue
					const imported = isRecord(entry) ? entry['import'] : entry
					const target = isRecord(imported) ? imported['default'] : imported
					if (typeof target !== 'string' || !target.endsWith('.js')) continue
					const specifier =
						subpath === '.' ? `@orkestrel/${name}` : `@orkestrel/${name}/${subpath.slice(2)}`
					entries.push([
						specifier,
						`/node_modules/@orkestrel/${name}/${target.replace(/^\.\//, '')}`,
					])
				}
			} catch {
				continue
			}
		}
	}
	return Object.fromEntries(entries)
}

function serveModelRange(
	modelPath: string,
	request: IncomingMessage,
	response: ServerResponse,
): void {
	const size = statSync(modelPath).size
	const range = request.headers.range
	const match = range === undefined ? null : /^bytes=(\d+)-(\d*)$/.exec(range)
	if (match === null) {
		response.writeHead(200, {
			'content-type': 'application/octet-stream',
			'content-length': size,
			'accept-ranges': 'bytes',
		})
		if (request.method === 'HEAD') response.end()
		else createReadStream(modelPath).pipe(response)
		return
	}
	const start = Number(match[1])
	const end =
		match[2] === '' || match[2] === undefined ? size - 1 : Math.min(Number(match[2]), size - 1)
	response.writeHead(206, {
		'content-type': 'application/octet-stream',
		'content-length': end - start + 1,
		'content-range': `bytes ${start}-${end}/${size}`,
		'accept-ranges': 'bytes',
	})
	if (request.method === 'HEAD') response.end()
	else createReadStream(modelPath, { start, end }).pipe(response)
}

function serveRehearseRequest(
	modelPath: string,
	pageHtml: string,
	request: IncomingMessage,
	response: ServerResponse,
): void {
	const reqPath = decodeURIComponent((request.url ?? '/').split('?')[0] ?? '/')
	if (reqPath === '/' || reqPath === '/index.html') {
		response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' })
		response.end(pageHtml)
		return
	}
	if (reqPath === '/smollm2.gguf') {
		serveModelRange(modelPath, request, response)
		return
	}
	const file = resolve(TRAIN_WORKSPACE_ROOT, `.${reqPath}`)
	const allowed = [
		resolve(TRAIN_WORKSPACE_ROOT, 'dist'),
		resolve(TRAIN_WORKSPACE_ROOT, 'node_modules'),
	].some((root) => file.startsWith(root + sep))
	if (!allowed || !existsSync(file) || !statSync(file).isFile()) {
		response.statusCode = 404
		response.end('not found')
		return
	}
	response.writeHead(200, {
		'content-type': MIME_TYPES[extname(file)] ?? 'application/octet-stream',
	})
	createReadStream(file).pipe(response)
}

function parseFinetuneOutcome(value: unknown): FinetuneOutcome {
	if (
		!isRecord(value) ||
		!isString(value['handle']) ||
		!isNumber(value['trainMs']) ||
		!isNumber(value['firstLoss']) ||
		!isNumber(value['lastLoss'])
	) {
		throw new Error('Malformed GPU LISA finetune outcome.')
	}
	return {
		handle: value['handle'],
		trainMs: value['trainMs'],
		firstLoss: value['firstLoss'],
		lastLoss: value['lastLoss'],
	}
}

function parseEvaluateOutcome(value: unknown): EvaluateOutcome {
	if (
		!isRecord(value) ||
		!isArray(value['verdictPredictions']) ||
		!isNumber(value['verdictCorrect']) ||
		!isNumber(value['verdictAccuracy']) ||
		!isNumber(value['verdictParseableRate']) ||
		!isNumber(value['rewordMeanOverlap']) ||
		!isNumber(value['promptExact'])
	) {
		throw new Error('Malformed GPU LISA evaluate outcome.')
	}
	return {
		verdictPredictions: value['verdictPredictions'].map((item) => {
			if (!isString(item)) throw new Error('Malformed verdict prediction.')
			return item
		}),
		verdictCorrect: value['verdictCorrect'],
		verdictAccuracy: value['verdictAccuracy'],
		verdictParseableRate: value['verdictParseableRate'],
		rewordMeanOverlap: value['rewordMeanOverlap'],
		promptExact: value['promptExact'],
	}
}

async function dispatchGpu(page: Page, payload: Record<string, unknown>): Promise<unknown> {
	return page.evaluate(`globalThis.rehearseLisaGpu.dispatch(${JSON.stringify(payload)})`)
}

interface LisaEvalRow {
	readonly prompt: string
	readonly label: string
	readonly expected: string
}

interface LisaPromptSpec {
	readonly prompt: string
	readonly target: string
}

async function evaluateLisaRun(
	page: Page,
	modelUrl: string,
	slice: {
		readonly verdict: readonly LisaEvalRow[]
		readonly reword: readonly LisaEvalRow[]
		readonly prompts: readonly LisaPromptSpec[]
	},
	shipmentVerdicts: readonly LisaEvalRow[],
	shipmentRewords: readonly LisaEvalRow[],
	permitVerdicts: readonly LisaEvalRow[],
	handle?: string,
): Promise<{
	readonly sliceVerdict: number
	readonly sliceParseable: number
	readonly sliceReword: number
	readonly promptsExact: number
	readonly shipVerdict: number
	readonly shipReword: number
	readonly permitCorrect: number
	readonly permitPredictions: readonly string[]
}> {
	const sliceOut = parseEvaluateOutcome(
		await dispatchGpu(page, {
			op: 'evaluate',
			modelUrl,
			...(handle === undefined ? {} : { handle }),
			limit: 256,
			verdictMaxTokens: STUDY_RECORDS_VERDICT_MAX_TOKENS,
			rewordMaxTokens: STUDY_RECORDS_REWORD_MAX_TOKENS,
			verdicts: slice.verdict.map((r) => ({ prompt: r.prompt, label: r.label })),
			rewords: slice.reword.map((r) => ({ prompt: r.prompt, expected: r.expected })),
			prompts: slice.prompts.map((p) => ({ prompt: p.prompt, target: p.target })),
		}),
	)
	const shipOut = parseEvaluateOutcome(
		await dispatchGpu(page, {
			op: 'evaluate',
			modelUrl,
			...(handle === undefined ? {} : { handle }),
			limit: 256,
			verdictMaxTokens: STUDY_RECORDS_VERDICT_MAX_TOKENS,
			rewordMaxTokens: STUDY_RECORDS_REWORD_MAX_TOKENS,
			verdicts: shipmentVerdicts.map((r) => ({ prompt: r.prompt, label: r.label })),
			rewords: shipmentRewords.map((r) => ({ prompt: r.prompt, expected: r.expected })),
			prompts: [],
		}),
	)
	const permitOut = parseEvaluateOutcome(
		await dispatchGpu(page, {
			op: 'evaluate',
			modelUrl,
			...(handle === undefined ? {} : { handle }),
			limit: 256,
			verdictMaxTokens: STUDY_RECORDS_VERDICT_MAX_TOKENS,
			rewordMaxTokens: STUDY_RECORDS_REWORD_MAX_TOKENS,
			verdicts: permitVerdicts.map((r) => ({ prompt: r.prompt, label: r.label })),
			rewords: [],
			prompts: [],
		}),
	)
	return {
		sliceVerdict: sliceOut.verdictAccuracy,
		sliceParseable: sliceOut.verdictParseableRate,
		sliceReword: sliceOut.rewordMeanOverlap,
		promptsExact: sliceOut.promptExact,
		shipVerdict: shipOut.verdictAccuracy,
		shipReword: shipOut.rewordMeanOverlap,
		permitCorrect: permitOut.verdictCorrect,
		permitPredictions: permitOut.verdictPredictions,
	}
}

async function main(): Promise<void> {
	const smollm2Path = resolveOllamaSmolLM2Path()
	const recordsDir = join(TRAIN_WORKSPACE_ROOT, 'studies', 'records')
	const seal = readStudySealManifest(recordsDir)
	const bundle = generateStudyRecordsBundle(seal.seed)
	const slice = selectStudyHeadroomSlice(bundle)
	const trainRecords = STUDY_RECORDS_TRAIN_DOMAINS.flatMap((domain) => bundle.rowsByDomain[domain])
	const trainRows: readonly FinetuneRow[] = trainRecords.map((row) => {
		checkRowProvenance(row.provenance)
		return {
			prompt: row.prompt,
			completion: ` ${row.expected}\n`,
			group: row.group,
			label: `${row.task}:${row.label}`,
			provenance: row.provenance,
		}
	})
	const shipmentVerdicts = bundle.rowsByDomain.shipment.filter((row) => row.task === 'verdict')
	const shipmentRewords = bundle.rowsByDomain.shipment.filter((row) => row.task === 'reword')
	const permitVerdicts = bundle.rowsByDomain.permit.filter((row) => row.task === 'verdict')

	const importMap = JSON.stringify({ imports: resolveStudyImportMap() })
	const pageHtml = `<!doctype html><html><head><script type="importmap">${importMap}</script></head><body><script type="module">${REHEARSE_LISA_SCRIPT}</script></body></html>`
	const server = createHttpServer((req, res) =>
		serveRehearseRequest(smollm2Path, pageHtml, req, res),
	)
	await new Promise<void>((ready, fail) => {
		server.once('error', fail)
		server.listen(0, '127.0.0.1', () => ready())
	})
	try {
		const address = server.address()
		if (address === null || typeof address === 'string') {
			throw new Error('Failed to bind local BF16 LISA rehearse server.')
		}
		const origin = `http://127.0.0.1:${address.port}`
		const modelUrl = `${origin}/smollm2.gguf`
		const launchOpts = resolveBrowser(resolvePinnedBrowser(), process.platform, process.env)
		const existingArgs = launchOpts.launchOptions?.args ?? []
		const browser: Browser = await chromium.launch({
			headless: true,
			...(launchOpts.launchOptions ?? {}),
			args: [
				...existingArgs,
				'--force_high_performance_gpu',
				'--enable-unsafe-webgpu',
				'--enable-features=WebGPU',
			],
		})
		try {
			const page: Page = await browser.newPage()
			try {
				await page.goto(`${origin}/`, { waitUntil: 'load' })
				await page.waitForFunction('globalThis.rehearseLisaReady === true', undefined, {
					timeout: 60_000,
				})

				const base = await evaluateLisaRun(
					page,
					modelUrl,
					slice,
					shipmentVerdicts,
					shipmentRewords,
					permitVerdicts,
				)

				const rneFit = parseFinetuneOutcome(
					await dispatchGpu(page, {
						op: 'finetune',
						modelUrl,
						rows: trainRows,
						section: {
							blocks: 4,
							interval: 10,
							layers: [...LISA_LAYERS],
							targets: [...LISA_TARGETS],
							norms: false,
							format: 'BF16',
							stochastic: false,
						},
						optimizer: { rate: 4e-4, warmup: 3, schedule: 'cosine', clip: 1, decay: 0.01 },
						loop: { epochs: 2, batch: 4, steps: 24, segment: 64, limit: 256, seed: seal.seed },
					}),
				)
				const rneEval = await evaluateLisaRun(
					page,
					modelUrl,
					slice,
					shipmentVerdicts,
					shipmentRewords,
					permitVerdicts,
					rneFit.handle,
				)
				const rnePermit = countFlips({
					expected: permitVerdicts.map((r) => r.label),
					before: base.permitPredictions,
					after: rneEval.permitPredictions,
				})

				const srFit = parseFinetuneOutcome(
					await dispatchGpu(page, {
						op: 'finetune',
						modelUrl,
						rows: trainRows,
						section: {
							blocks: 4,
							interval: 10,
							layers: [...LISA_LAYERS],
							targets: [...LISA_TARGETS],
							norms: false,
							format: 'BF16',
							stochastic: true,
							seed: seal.seed,
						},
						optimizer: { rate: 4e-4, warmup: 3, schedule: 'cosine', clip: 1, decay: 0.01 },
						loop: { epochs: 2, batch: 4, steps: 24, segment: 64, limit: 256, seed: seal.seed },
					}),
				)
				const srEval = await evaluateLisaRun(
					page,
					modelUrl,
					slice,
					shipmentVerdicts,
					shipmentRewords,
					permitVerdicts,
					srFit.handle,
				)
				const srPermit = countFlips({
					expected: permitVerdicts.map((r) => r.label),
					before: base.permitPredictions,
					after: srEval.permitPredictions,
				})

				const srMeetsBar =
					srEval.sliceReword >= LISA_REWORD_TARGET &&
					srEval.promptsExact >= LISA_PROMPTS_TARGET &&
					srPermit.negative === 0
				const verdict = srMeetsBar ? 'CLOSED' : 'TRIGGER_TRACK_B'

				console.log(
					JSON.stringify(
						{
							probe: 'BF16 LISA stochastic rounding re-read (#18)',
							targets: {
								sliceRewordMin: LISA_REWORD_TARGET,
								promptsExactMin: LISA_PROMPTS_TARGET,
								permitNegMax: 0,
							},
							base: {
								sliceVerdict: base.sliceVerdict,
								sliceParseable: base.sliceParseable,
								sliceReword: base.sliceReword,
								promptsExact: base.promptsExact,
								shipVerdict: base.shipVerdict,
								shipReword: base.shipReword,
								permitCorrect: base.permitCorrect,
							},
							rne: {
								trainMs: rneFit.trainMs,
								firstLoss: rneFit.firstLoss,
								lastLoss: rneFit.lastLoss,
								sliceVerdict: rneEval.sliceVerdict,
								sliceParseable: rneEval.sliceParseable,
								sliceReword: rneEval.sliceReword,
								promptsExact: rneEval.promptsExact,
								shipVerdict: rneEval.shipVerdict,
								shipReword: rneEval.shipReword,
								permitPos: rnePermit.positive,
								permitNeg: rnePermit.negative,
								permitBound: rnePermit.bound,
							},
							stochastic: {
								seed: seal.seed,
								trainMs: srFit.trainMs,
								firstLoss: srFit.firstLoss,
								lastLoss: srFit.lastLoss,
								sliceVerdict: srEval.sliceVerdict,
								sliceParseable: srEval.sliceParseable,
								sliceReword: srEval.sliceReword,
								promptsExact: srEval.promptsExact,
								shipVerdict: srEval.shipVerdict,
								shipReword: srEval.shipReword,
								permitPos: srPermit.positive,
								permitNeg: srPermit.negative,
								permitBound: srPermit.bound,
							},
							verdict,
						},
						null,
						2,
					),
				)
			} finally {
				await dispatchGpu(page, { op: 'clear' }).catch(() => undefined)
			}
		} finally {
			await browser.close()
		}
	} finally {
		server.close()
	}
}

await main()
