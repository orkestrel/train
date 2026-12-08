import type { Browser, Page } from 'playwright'
import type { ViteDevServer } from 'vite'
import type {
	PipelineBrowserEvalItemResult,
	PipelineBrowserEvalRequest,
	PipelineBrowserEvalResponse,
	PipelineCorpusBundle,
	PipelineScoredArm,
	PipelineScoredTrace,
	PipelineStudyReport,
	PipelineUtteranceCase,
} from './types.ts'
import { isArray, isBoolean, isNumber, isRecord, isString, seededRandom } from '@orkestrel/contract'
import { checkRowProvenance } from '@orkestrel/train'
import { createReadStream, existsSync, readFileSync, statSync } from 'node:fs'
import { createServer as createHttpServer } from 'node:http'
import { dirname, join, resolve } from 'node:path'
import { chromium } from 'playwright'
import { fileURLToPath } from 'node:url'
import { createServer as createViteServer } from 'vite'
import { resolveBrowser, resolvePinnedBrowser } from '../../configs/browsers.ts'
import { resolveOllamaQwen35Path } from '../../tests/setupOllama.ts'
import { STUDY_SHARED_WORKSPACE_ROOT } from '../shared/constants.ts'
import { findStudyHostedMarkers } from '../shared/helpers.ts'
import {
	PIPELINE_THINK_LIMIT,
	PIPELINE_TIER1_GEN_LIMIT,
	PIPELINE_TIER2_GEN_LIMIT,
} from './constants.ts'
import {
	auditPipelineAdmittedAbstainNulls,
	computePipelineNgramOverlap,
	createPipelineReasonBundle,
	evaluatePipelineSubjectConclusion,
	readPipelineCorpusBundle,
	readPipelineStudyReport,
	runPipelinePlantedGroundingControls,
	verifyPipelineArmSplitsMatchTraces,
} from './helpers.ts'

const PIPELINE_RUNNER_HTML = `<!doctype html><html><body><script type="module" src="/studies/pipeline/browser.ts"></script></body></html>`

function parseEvalResponse(raw: unknown): PipelineBrowserEvalResponse {
	if (!isRecord(raw) || !isString(raw['base']) || !isArray(raw['items'])) {
		throw new Error('Malformed PipelineBrowserEvalResponse.')
	}
	const items: PipelineBrowserEvalItemResult[] = raw['items'].map((entry) => {
		if (
			!isRecord(entry) ||
			!isString(entry['id']) ||
			!isString(entry['domain']) ||
			!isNumber(entry['wallMs']) ||
			!isString(entry['thinking']) ||
			!isNumber(entry['thinkingChars']) ||
			!isNumber(entry['thinkTokens']) ||
			!isBoolean(entry['hitThinkLimit']) ||
			!isString(entry['content']) ||
			!isBoolean(entry['truncated']) ||
			!isBoolean(entry['admitted'])
		) {
			throw new Error('Malformed PipelineBrowserEvalItemResult.')
		}
		const valRaw = entry['value']
		const value =
			isRecord(valRaw) && isBoolean(valRaw['abstain'])
				? { ...valRaw, abstain: valRaw['abstain'] }
				: undefined
		return {
			id: entry['id'],
			domain:
				entry['domain'] === 'loan' ||
				entry['domain'] === 'lease' ||
				entry['domain'] === 'shipment' ||
				entry['domain'] === 'permit'
					? entry['domain']
					: 'berth',
			wallMs: entry['wallMs'],
			thinking: entry['thinking'],
			thinkingChars: entry['thinkingChars'],
			thinkTokens: entry['thinkTokens'],
			hitThinkLimit: entry['hitThinkLimit'],
			content: entry['content'],
			truncated: entry['truncated'],
			admitted: entry['admitted'],
			...(value === undefined ? {} : { value }),
			...(isString(entry['fault']) ? { fault: entry['fault'] } : {}),
		}
	})
	return { base: raw['base'], items }
}

/** Verifies `studies/pipeline/corpus.json` and `studies/pipeline/results.json` offline without GPU. */
export async function verifyPipelineStudyOffline(studyDir: string): Promise<{
	readonly corpusRows: number
	readonly reasonChecked: number
	readonly admittedAbstains: number
	readonly metricDiffs: readonly string[]
	readonly ctrlControls: Awaited<ReturnType<typeof runPipelinePlantedGroundingControls>>
}> {
	const corpusRawText = readFileSync(join(studyDir, 'corpus.json'), 'utf8')
	const reportRawText = readFileSync(join(studyDir, 'results.json'), 'utf8')
	if (findStudyHostedMarkers(corpusRawText).length > 0) {
		throw new Error('Hosted markers detected in studies/pipeline/corpus.json.')
	}
	if (findStudyHostedMarkers(reportRawText).length > 0) {
		throw new Error('Hosted markers detected in studies/pipeline/results.json.')
	}

	const corpus: PipelineCorpusBundle = readPipelineCorpusBundle(studyDir)
	const report: PipelineStudyReport = readPipelineStudyReport(studyDir)
	const allCases: readonly PipelineUtteranceCase[] = [
		...corpus.trainRows,
		...corpus.trainCleanAnchors,
		...corpus.evalSeen,
		...corpus.evalUnseen,
	]

	for (const row of allCases) {
		checkRowProvenance(row.provenance)
	}

	const { reason, definitions } = createPipelineReasonBundle()
	const reasonCounter = { checked: 0 }
	for (const row of allCases) {
		const expected = evaluatePipelineSubjectConclusion(row.domain, row.subject, reason, definitions)
		reasonCounter.checked += 1
		if (!row.isAbstain && row.expectedConclusion !== expected) {
			throw new Error(
				`Reason ground truth mismatch on ${row.id}: expected ${expected}, stored ${row.expectedConclusion}.`,
			)
		}
	}

	const seenOverlap = computePipelineNgramOverlap(
		[...corpus.trainRows, ...corpus.trainCleanAnchors].map((c) => c.passage),
		corpus.evalSeen.map((c) => c.passage),
	)
	const unseenOverlap = computePipelineNgramOverlap(
		[...corpus.trainRows, ...corpus.trainCleanAnchors].map((c) => c.passage),
		corpus.evalUnseen.map((c) => c.passage),
	)
	if (
		seenOverlap.exactCollisions !== 0 ||
		seenOverlap.thirteenWordCollisions !== 0 ||
		seenOverlap.eightWordCollisions !== 0 ||
		unseenOverlap.exactCollisions !== 0 ||
		unseenOverlap.thirteenWordCollisions !== 0 ||
		unseenOverlap.eightWordCollisions !== 0
	) {
		throw new Error('Sealed train/eval n-gram overlap detected in studies/pipeline/corpus.json.')
	}

	const arms: ReadonlyArray<readonly [string, PipelineScoredArm]> = [
		['base-direct', report.baseDirect],
		['base-think', report.baseThink],
		['explicit-only-lora', report.explicitOnlyLora],
		['direct-lora', report.directLora],
		['think-lora', report.thinkLora],
		['shuffled-think-control', report.shuffledThinkControl],
		['direct-then-think', report.directThenThink],
		['base-then-think', report.baseThenThink],
	]

	const allTraces: PipelineScoredTrace[] = []
	const metricDiffs: string[] = []
	for (const [armName, arm] of arms) {
		allTraces.push(...arm.seen.traces, ...arm.unseen.traces)
		metricDiffs.push(
			...verifyPipelineArmSplitsMatchTraces(
				armName,
				corpus.evalSeen,
				arm.seen.traces,
				arm.seen,
				arm.seenByStratum,
				arm.seenByDomain,
				'seen',
				reason,
				definitions,
			),
			...verifyPipelineArmSplitsMatchTraces(
				armName,
				corpus.evalUnseen,
				arm.unseen.traces,
				arm.unseen,
				arm.unseenByStratum,
				arm.unseenByDomain,
				'unseen',
				reason,
				definitions,
			),
		)
	}
	if (metricDiffs.length > 0) {
		throw new Error(`Pipeline study metric mismatches: ${metricDiffs.join('; ')}`)
	}

	const abstainAudit = auditPipelineAdmittedAbstainNulls(allTraces)
	if (abstainAudit.violations.length > 0) {
		throw new Error(`Abstain non-null violations: ${abstainAudit.violations.join('; ')}`)
	}

	const ctrlControls = await runPipelinePlantedGroundingControls([
		...corpus.evalSeen,
		...corpus.evalUnseen,
	])
	if (
		ctrlControls.ungroundedRejectedCount !== ctrlControls.ungroundedTestedCount ||
		ctrlControls.nonNullAbstainRejectedCount !== ctrlControls.nonNullAbstainTestedCount ||
		ctrlControls.validAdmittedCount !== ctrlControls.validTestedCount
	) {
		throw new Error('Planted unlabeled grounding control check failed.')
	}

	return {
		corpusRows: allCases.length,
		reasonChecked: reasonCounter.checked,
		admittedAbstains: abstainAudit.admittedAbstainCount,
		metricDiffs,
		ctrlControls,
	}
}

/** Runs live WebGPU direct/think baseline extraction over the sealed `studies/pipeline/corpus.json` in Chromium. */
export async function runLivePipelineBaselineSmoke(studyDir: string): Promise<void> {
	const corpus = readPipelineCorpusBundle(studyDir)
	const qwenPath = resolveOllamaQwen35Path()
	const sampleCases = [...corpus.evalSeen.slice(0, 3), ...corpus.evalUnseen.slice(0, 3)]
	const fileServer = createHttpServer((req, res) => {
		if (req.url !== '/qwen35.gguf') {
			res.statusCode = 404
			res.end('not found')
			return
		}
		const size = statSync(qwenPath).size
		res.writeHead(200, {
			'content-type': 'application/octet-stream',
			'content-length': size,
			'access-control-allow-origin': '*',
		})
		createReadStream(qwenPath).pipe(res)
	})
	await new Promise<void>((ready) => fileServer.listen(0, '127.0.0.1', () => ready()))
	const addr = fileServer.address()
	if (addr === null || typeof addr === 'string') {
		fileServer.close()
		throw new Error('Failed to bind local Qwen3.5 GGUF server.')
	}
	const fileOrigin = `http://127.0.0.1:${addr.port}`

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
				name: 'pipeline-study-html',
				configureServer(server) {
					server.middlewares.use((req, res, next) => {
						if (req.url === '/' || req.url === '/index.html') {
							server.transformIndexHtml(req.url, PIPELINE_RUNNER_HTML).then((html) => {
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

	try {
		const page: Page = await browser.newPage()
		await page.goto(`${viteOrigin}/`, { waitUntil: 'load' })
		await page.waitForFunction('globalThis.pipelineStudyGpuReady === true', undefined, {
			timeout: 60_000,
		})
		const reqPayload: PipelineBrowserEvalRequest = {
			qwenUrl: `${fileOrigin}/qwen35.gguf`,
			evalMode: 'direct',
			contextLimit: 1024,
			generationLimit: PIPELINE_TIER1_GEN_LIMIT,
			thinkLimit: PIPELINE_THINK_LIMIT,
			tasks: sampleCases.map((c) => ({ id: c.id, domain: c.domain, passage: c.passage })),
		}
		const rawReply: unknown = await page.evaluate((payload: PipelineBrowserEvalRequest) => {
			const bridge = Reflect.get(globalThis, 'pipelineStudyGpu')
			const fn =
				typeof bridge === 'object' && bridge !== null
					? Reflect.get(bridge, 'evalAgentBatch')
					: undefined
			if (typeof fn !== 'function') throw new Error('Missing pipelineStudyGpu.evalAgentBatch.')
			return fn.call(bridge, payload)
		}, reqPayload)
		const parsed = parseEvalResponse(rawReply)
		console.log(
			JSON.stringify(
				{
					phase: 'eval-live',
					mode: 'tier1-smoke',
					thinkLimit: PIPELINE_THINK_LIMIT,
					tier2Limit: PIPELINE_TIER2_GEN_LIMIT,
					seedSample: seededRandom(20261208)(),
					base: parsed.base,
					evaluated: parsed.items.length,
					admitted: parsed.items.filter((it) => it.admitted).length,
				},
				null,
				2,
			),
		)
	} finally {
		await browser.close()
		await vite.close()
		fileServer.close()
	}
}

/** Runs the repeatable neuro-symbolic `studies/pipeline/` command (`--phase verify` or `--phase eval-live`). */
export async function executePipelineCommand(args: readonly string[]): Promise<void> {
	const phaseIdx = args.indexOf('--phase')
	const phase = phaseIdx >= 0 ? args[phaseIdx + 1] : 'verify'
	const studyDir = dirname(fileURLToPath(import.meta.url))
	if (phase === 'verify') {
		const summary = await verifyPipelineStudyOffline(studyDir)
		console.log(JSON.stringify({ phase: 'verify', ...summary }, null, 2))
		return
	}
	if (phase === 'eval-live') {
		await runLivePipelineBaselineSmoke(studyDir)
		return
	}
	throw new Error(
		`Unknown pipeline phase ${JSON.stringify(phase)}; pass --phase verify or eval-live.`,
	)
}

if (
	process.argv[1] !== undefined &&
	existsSync(process.argv[1]) &&
	resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
	await executePipelineCommand(process.argv.slice(2))
}
