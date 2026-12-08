import type { Browser, Page } from 'playwright'
import type { ViteDevServer } from 'vite'
import type {
	ExtractionCase,
	ExtractionCorpusBundle,
	ExtractionInferenceRequest,
	ExtractionStudyReport,
	ExtractionVerifySummary,
} from './types.ts'
import { parseJSON, seededRandom } from '@orkestrel/contract'
import { checkRowProvenance } from '@orkestrel/train'
import { createReadStream, existsSync, readFileSync, statSync, writeFileSync } from 'node:fs'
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
	EXTRACTION_BRIDGE_KEY,
	EXTRACTION_BRIDGE_READY_KEY,
	EXTRACTION_BROWSER_HTML,
	EXTRACTION_DIRECT_LIMIT,
	EXTRACTION_THINK_LIMIT,
	EXTRACTION_THINK_TOTAL_LIMIT,
} from './constants.ts'
import { createExtractionReasonBundle } from './factories.ts'
import {
	auditExtractionAdmittedAbstainNulls,
	collectExtractionConditionEntries,
	collectExtractionReportTraces,
	computeExtractionOverlap,
	evaluateExtractionConclusion,
	executeExtractionEvidenceControls,
	normalizeRawExtractionCorpus,
	normalizeRawExtractionReport,
	readExtractionCorpusBundle,
	readExtractionStudyReport,
	verifyExtractionConditionSplits,
} from './helpers.ts'
import { parseExtractionInferenceResponse } from './validators.ts'

/** Verifies `studies/extraction/corpus.json` and `studies/extraction/results.json` offline without GPU. */
export async function verifyExtractionStudyOffline(
	studyDirectory: string,
): Promise<ExtractionVerifySummary> {
	const corpusRawText = readFileSync(join(studyDirectory, 'corpus.json'), 'utf8')
	const reportRawText = readFileSync(join(studyDirectory, 'results.json'), 'utf8')
	if (findStudyHostedMarkers(corpusRawText).length > 0) {
		throw new Error('Hosted markers detected in studies/extraction/corpus.json.')
	}
	if (findStudyHostedMarkers(reportRawText).length > 0) {
		throw new Error('Hosted markers detected in studies/extraction/results.json.')
	}

	const corpus: ExtractionCorpusBundle = readExtractionCorpusBundle(studyDirectory)
	const report: ExtractionStudyReport = readExtractionStudyReport(studyDirectory)
	const allCases: readonly ExtractionCase[] = [
		...corpus.trainRows,
		...corpus.anchorRows,
		...corpus.seenRows,
		...corpus.unseenRows,
	]

	for (const row of allCases) {
		checkRowProvenance(row.provenance)
	}

	const { reason, definitions } = createExtractionReasonBundle()
	const reasonCounter = { checked: 0 }
	for (const row of allCases) {
		const expected = evaluateExtractionConclusion(row.domain, row.subject, reason, definitions)
		reasonCounter.checked += 1
		if (!row.isAbstain && row.expectedConclusion !== expected) {
			throw new Error(
				`Reason ground truth mismatch on ${row.id}: expected ${expected}, stored ${row.expectedConclusion}.`,
			)
		}
	}

	const trainTexts = [...corpus.trainRows, ...corpus.anchorRows].map((entry) => entry.passage)
	const seenOverlap = computeExtractionOverlap(
		trainTexts,
		corpus.seenRows.map((entry) => entry.passage),
	)
	const unseenOverlap = computeExtractionOverlap(
		trainTexts,
		corpus.unseenRows.map((entry) => entry.passage),
	)
	if (
		seenOverlap.exactCollisions !== 0 ||
		seenOverlap.thirteenWordCollisions !== 0 ||
		seenOverlap.eightWordCollisions !== 0 ||
		unseenOverlap.exactCollisions !== 0 ||
		unseenOverlap.thirteenWordCollisions !== 0 ||
		unseenOverlap.eightWordCollisions !== 0
	) {
		throw new Error('Train/eval n-gram overlap detected in studies/extraction/corpus.json.')
	}

	const metricDiffs: string[] = []
	for (const [conditionName, condition] of collectExtractionConditionEntries(report)) {
		metricDiffs.push(
			...verifyExtractionConditionSplits(
				conditionName,
				corpus.seenRows,
				condition.seen.traces,
				condition.seen,
				condition.seenByCue,
				condition.seenByDomain,
				'seen',
				reason,
				definitions,
			),
			...verifyExtractionConditionSplits(
				conditionName,
				corpus.unseenRows,
				condition.unseen.traces,
				condition.unseen,
				condition.unseenByCue,
				condition.unseenByDomain,
				'unseen',
				reason,
				definitions,
			),
		)
	}
	if (metricDiffs.length > 0) {
		throw new Error(`Extraction study metric mismatches: ${metricDiffs.join('; ')}`)
	}

	const abstainAudit = auditExtractionAdmittedAbstainNulls(collectExtractionReportTraces(report))
	if (abstainAudit.violations.length > 0) {
		throw new Error(`Abstain non-null violations: ${abstainAudit.violations.join('; ')}`)
	}

	const evidenceControls = await executeExtractionEvidenceControls([
		...corpus.seenRows,
		...corpus.unseenRows,
	])
	if (
		evidenceControls.ungroundedRejectedCount !== evidenceControls.ungroundedTestedCount ||
		evidenceControls.nonNullAbstainRejectedCount !== evidenceControls.nonNullAbstainTestedCount ||
		evidenceControls.validAdmittedCount !== evidenceControls.validTestedCount
	) {
		throw new Error('Planted source-evidence control check failed.')
	}

	return {
		corpusRows: allCases.length,
		reasonChecked: reasonCounter.checked,
		admittedAbstains: abstainAudit.admittedAbstainCount,
		metricDiffs,
		evidenceControls,
	}
}

/** Executes a live WebGPU direct baseline smoke run over sample rows in Chromium. */
export async function executeLiveExtractionSmoke(studyDirectory: string): Promise<void> {
	const corpus = readExtractionCorpusBundle(studyDirectory)
	const modelPath = resolveOllamaQwen35Path()
	const sampleCases = [...corpus.seenRows.slice(0, 3), ...corpus.unseenRows.slice(0, 3)]
	const fileServer = createHttpServer((req, res) => {
		if (req.url !== '/qwen35.gguf') {
			res.statusCode = 404
			res.end('not found')
			return
		}
		const size = statSync(modelPath).size
		res.writeHead(200, {
			'content-type': 'application/octet-stream',
			'content-length': size,
			'access-control-allow-origin': '*',
		})
		createReadStream(modelPath).pipe(res)
	})
	await new Promise<void>((ready) => fileServer.listen(0, '127.0.0.1', () => ready()))
	const addr = fileServer.address()
	if (addr === null || typeof addr === 'string') {
		fileServer.close()
		throw new Error('Failed to bind local GGUF server.')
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
				name: 'extraction-study-html',
				configureServer(server) {
					server.middlewares.use((req, res, next) => {
						if (req.url === '/' || req.url === '/index.html') {
							server.transformIndexHtml(req.url, EXTRACTION_BROWSER_HTML).then((html) => {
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
		await page.waitForFunction(
			`globalThis[${JSON.stringify(EXTRACTION_BRIDGE_READY_KEY)}] === true`,
			undefined,
			{
				timeout: 60_000,
			},
		)
		const reqBody: ExtractionInferenceRequest = {
			modelURL: `${fileOrigin}/qwen35.gguf`,
			mode: 'direct',
			contextLimit: 1024,
			generationLimit: EXTRACTION_DIRECT_LIMIT,
			thinkLimit: EXTRACTION_THINK_LIMIT,
			tasks: sampleCases.map((entry) => ({
				id: entry.id,
				domain: entry.domain,
				passage: entry.passage,
			})),
		}
		const rawReply: unknown = await page.evaluate(
			({ request, key }: { request: ExtractionInferenceRequest; key: string }) => {
				const bridge = Reflect.get(globalThis, key)
				const evaluateBatch =
					typeof bridge === 'object' && bridge !== null
						? Reflect.get(bridge, 'evaluateBatch')
						: undefined
				if (typeof evaluateBatch !== 'function') {
					throw new Error(`Missing ${key}.evaluateBatch.`)
				}
				return evaluateBatch.call(bridge, request)
			},
			{ request: reqBody, key: EXTRACTION_BRIDGE_KEY },
		)
		const parsed = parseExtractionInferenceResponse(rawReply)
		console.log(
			JSON.stringify(
				{
					phase: 'live',
					mode: 'direct-smoke',
					thinkLimit: EXTRACTION_THINK_LIMIT,
					thinkGenerationLimit: EXTRACTION_THINK_TOTAL_LIMIT,
					seedSample: seededRandom(20261208)(),
					base: parsed.base,
					evaluated: parsed.items.length,
					admitted: parsed.items.filter((item) => item.admitted).length,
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

/** Imports and normalizes archived cue-stress JSON files into `studies/extraction/` and verifies offline. */
export async function importArchivedExtractionStudy(
	studyDirectory: string,
	rawCorpusPath: string,
	rawReportPath: string,
): Promise<ExtractionVerifySummary> {
	const rawCorpus = parseJSON(readFileSync(resolve(rawCorpusPath), 'utf8'))
	const rawReport = parseJSON(readFileSync(resolve(rawReportPath), 'utf8'))
	const corpus = normalizeRawExtractionCorpus(rawCorpus)
	const report = normalizeRawExtractionReport(rawReport, corpus)
	writeFileSync(join(studyDirectory, 'corpus.json'), `${JSON.stringify(corpus, null, '\t')}\n`)
	writeFileSync(join(studyDirectory, 'results.json'), `${JSON.stringify(report, null, '\t')}\n`)
	return verifyExtractionStudyOffline(studyDirectory)
}

/** Reads an optional flag value from command-line arguments. */
export function readExtractionFlag(args: readonly string[], flag: string): string | undefined {
	const idx = args.indexOf(flag)
	return idx >= 0 ? args[idx + 1] : undefined
}

/** Runs the repeatable `studies/extraction/` command (`--phase verify`, `live`, or `import`). */
export async function executeExtractionCommand(args: readonly string[]): Promise<void> {
	const phase = readExtractionFlag(args, '--phase') ?? 'verify'
	const studyDirectory = dirname(fileURLToPath(import.meta.url))
	if (phase === 'verify') {
		const summary = await verifyExtractionStudyOffline(studyDirectory)
		console.log(JSON.stringify({ phase: 'verify', ...summary }, null, 2))
		return
	}
	if (phase === 'live') {
		await executeLiveExtractionSmoke(studyDirectory)
		return
	}
	if (phase === 'import') {
		const rawCorpusPath = readExtractionFlag(args, '--corpus')
		const rawReportPath = readExtractionFlag(args, '--results')
		if (rawCorpusPath === undefined || rawReportPath === undefined) {
			throw new Error('Pass both --corpus <path> and --results <path> with --phase import.')
		}
		const summary = await importArchivedExtractionStudy(
			studyDirectory,
			rawCorpusPath,
			rawReportPath,
		)
		console.log(JSON.stringify({ phase: 'import', ...summary }, null, 2))
		return
	}
	throw new Error(
		`Unknown extraction study phase ${JSON.stringify(phase)}; pass --phase verify, live, or import.`,
	)
}

if (
	process.argv[1] !== undefined &&
	existsSync(process.argv[1]) &&
	resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
	await executeExtractionCommand(process.argv.slice(2))
}
