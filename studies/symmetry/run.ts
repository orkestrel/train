import type { Browser, Page } from 'playwright'
import type { ViteDevServer } from 'vite'
import type { RowProvenance } from '@orkestrel/train'
import type {
	ExtractionFineTuneRequest,
	ExtractionFineTuneResponse,
	ExtractionInferenceRequest,
	ExtractionInferenceResponse,
	ExtractionParaphraseRequest,
	ExtractionParaphraseResponse,
} from '../extraction/index.ts'
import type {
	SymmetryArtifactDigestRecord,
	SymmetryCase,
	SymmetryConditionName,
	SymmetryConditionTraining,
	SymmetryCorpusBundle,
	SymmetryCueKind,
	SymmetryPendingSeed,
	SymmetrySampleParaphrase,
	SymmetryScoredCondition,
	SymmetryStudyReport,
	SymmetryVerifySummary,
} from './types.ts'
import { isArray, isFiniteNumber, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { scanNumbers } from '@orkestrel/interpret'
import { checkRowProvenance } from '@orkestrel/train'
import {
	createReadStream,
	existsSync,
	mkdirSync,
	readFileSync,
	statSync,
	writeFileSync,
} from 'node:fs'
import { createServer as createHttpServer } from 'node:http'
import { dirname, join, resolve } from 'node:path'
import { chromium } from 'playwright'
import { fileURLToPath } from 'node:url'
import { createServer as createViteServer } from 'vite'
import { resolveBrowser, resolvePinnedBrowser } from '../../configs/browsers.ts'
import { resolveOllamaQwen35Path } from '../../tests/setupOllama.ts'
import {
	computeExtractionOverlap,
	evaluateExtractionConclusion,
	EXTRACTION_DIRECT_LIMIT,
	EXTRACTION_THINK_LIMIT,
	EXTRACTION_THINK_TOTAL_LIMIT,
} from '../extraction/index.ts'
import { STUDY_SHARED_WORKSPACE_ROOT } from '../shared/constants.ts'
import {
	computeStudyBytesSHA256,
	computeStudyTextSHA256,
	decodeStudyBase64,
	findStudyHostedMarkers,
	sampleNvidiaVramMiB,
} from '../shared/helpers.ts'
import {
	SYMMETRY_BRIDGE_KEY,
	SYMMETRY_BRIDGE_READY_KEY,
	SYMMETRY_BROWSER_HTML,
	SYMMETRY_CONTEXT_LIMIT,
	SYMMETRY_CUES,
	SYMMETRY_LORA_CONFIG,
	SYMMETRY_MAX_BOW_ACCURACY,
	SYMMETRY_MAX_PARAPHRASE_ROUNDS,
	SYMMETRY_MIN_PARAPHRASE_YIELD,
	SYMMETRY_STUDY_SEED,
	SYMMETRY_STUDY_VERSION,
	SYMMETRY_THRESHOLDS,
	SYMMETRY_TRAIN_LIMIT,
} from './constants.ts'
import { createSymmetryReasonBundle } from './factories.ts'
import {
	auditSymmetryAdmittedAbstainNulls,
	buildSymmetryEvidenceSummary,
	buildSymmetryFinetuneRows,
	buildSymmetryNgramIndex,
	buildSymmetryPendingSeedPrompt,
	buildSymmetryScoredCondition,
	buildSymmetryScoredTraces,
	buildSymmetrySeedsAndAnchors,
	collectSymmetryConditionEntries,
	collectSymmetryReportTraces,
	composeSymmetryEscalationTraces,
	computeSymmetryCueAudit,
	evaluateSymmetryLexicalAudit,
	executeSymmetryEvidenceControls,
	hasSymmetryNgramCollision,
	readSymmetryCorpusBundle,
	readSymmetryInstalledPackages,
	readSymmetryStudyReport,
	verifySymmetryConditionSplits,
	verifySymmetryParaphraseCandidate,
} from './helpers.ts'
import {
	isSymmetryScoredCondition,
	isSymmetryStudyReport,
	parseSymmetryInferenceResponse,
} from './validators.ts'

/** Holds the active Chromium + Vite + HTTP file server harness for WebGPU execution. */
export interface SymmetryBrowserSession {
	readonly fileOrigin: string
	readonly page: Page
	readonly pageErrors: readonly string[]
	readonly paraphraseBatch: (
		request: ExtractionParaphraseRequest,
	) => Promise<ExtractionParaphraseResponse>
	readonly fineTune: (request: ExtractionFineTuneRequest) => Promise<{
		readonly response: ExtractionFineTuneResponse
		readonly peakMemoryBytes: number | null
	}>
	readonly evaluateBatch: (
		request: ExtractionInferenceRequest,
	) => Promise<ExtractionInferenceResponse>
	readonly close: () => Promise<void>
}

/** Validates a WebGPU paraphrase batch response returned from `studies/symmetry/browser.ts`. */
export function parseSymmetryParaphraseResponse(raw: unknown): ExtractionParaphraseResponse {
	if (!isRecord(raw) || !isString(raw['base']) || !isArray(raw['items'])) {
		throw new Error('Malformed SymmetryParaphraseResponse.')
	}
	const items = raw['items'].map((entry) => {
		if (
			!isRecord(entry) ||
			!isString(entry['id']) ||
			!isString(entry['text']) ||
			!isFiniteNumber(entry['tokens']) ||
			!isFiniteNumber(entry['ms'])
		) {
			throw new Error('Malformed SymmetryParaphraseItem.')
		}
		return {
			id: entry['id'],
			text: entry['text'],
			tokens: entry['tokens'],
			ms: entry['ms'],
		}
	})
	return { base: raw['base'], items }
}

/** Validates a WebGPU fine-tuning response returned from `studies/symmetry/browser.ts`. */
export function parseSymmetryFineTuneResponse(raw: unknown): ExtractionFineTuneResponse {
	if (
		!isRecord(raw) ||
		!isString(raw['base']) ||
		!isString(raw['base64']) ||
		!isFiniteNumber(raw['trainMs']) ||
		!isFiniteNumber(raw['firstLoss']) ||
		!isFiniteNumber(raw['lastLoss']) ||
		!isFiniteNumber(raw['maxRowTokens']) ||
		!isArray(raw['held'])
	) {
		throw new Error('Malformed SymmetryFineTuneResponse.')
	}
	const meanStepMs = raw['meanStepMs']
	const meanAccumulateMs = raw['meanAccumulateMs']
	if (
		(meanStepMs !== null && !isFiniteNumber(meanStepMs)) ||
		(meanAccumulateMs !== null && !isFiniteNumber(meanAccumulateMs))
	) {
		throw new Error('Malformed SymmetryFineTuneResponse step telemetry.')
	}
	return {
		base: raw['base'],
		base64: raw['base64'],
		trainMs: raw['trainMs'],
		meanStepMs,
		meanAccumulateMs,
		firstLoss: raw['firstLoss'],
		lastLoss: raw['lastLoss'],
		maxRowTokens: raw['maxRowTokens'],
		held: raw['held'].filter(isFiniteNumber),
	}
}

/** Evaluates a named method on the browser `SYMMETRY_BRIDGE_KEY` object. */
export async function invokeSymmetryBridge(
	page: Page,
	method: 'paraphraseBatch' | 'fineTune' | 'evaluateBatch',
	request: unknown,
): Promise<unknown> {
	return page.evaluate(
		({ req, key, fn }: { req: unknown; key: string; fn: string }) => {
			const bridge = Reflect.get(globalThis, key)
			const target =
				typeof bridge === 'object' && bridge !== null ? Reflect.get(bridge, fn) : undefined
			if (typeof target !== 'function') {
				throw new Error(`Missing ${key}.${fn}.`)
			}
			return target.call(bridge, req)
		},
		{ req: request, key: SYMMETRY_BRIDGE_KEY, fn: method },
	)
}

/** Launches the local GGUF/adapter HTTP server, Vite dev server, and Playwright WebGPU page. */
export async function openSymmetryBrowserSession(
	modelPath: string,
	adapterDirectory: string,
	v2AdapterPath: string | undefined,
): Promise<SymmetryBrowserSession> {
	const fileServer = createHttpServer((req, res) => {
		const routeMap: Readonly<Record<string, string>> = {
			'/qwen35.gguf': modelPath,
			'/adapters/direct.gguf': join(adapterDirectory, 'direct.gguf'),
			'/adapters/think.gguf': join(adapterDirectory, 'think.gguf'),
			'/adapters/shuffledThink.gguf': join(adapterDirectory, 'shuffledThink.gguf'),
			...(v2AdapterPath === undefined ? {} : { '/adapters/v2-direct.gguf': v2AdapterPath }),
		}
		const targetPath = req.url !== undefined ? routeMap[req.url] : undefined
		if (targetPath === undefined || !existsSync(targetPath)) {
			res.statusCode = 404
			res.end('not found')
			return
		}
		const size = statSync(targetPath).size
		res.writeHead(200, {
			'content-type': 'application/octet-stream',
			'content-length': size,
			'access-control-allow-origin': '*',
		})
		createReadStream(targetPath).pipe(res)
	})
	await new Promise<void>((ready) => fileServer.listen(0, '127.0.0.1', () => ready()))
	const addr = fileServer.address()
	if (addr === null || typeof addr === 'string') {
		fileServer.close()
		throw new Error('Failed to bind local symmetry HTTP server.')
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
				name: 'symmetry-study-html',
				configureServer(server) {
					server.middlewares.use((req, res, next) => {
						if (req.url === '/' || req.url === '/index.html') {
							server.transformIndexHtml(req.url, SYMMETRY_BROWSER_HTML).then((html) => {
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
	const pageErrors: string[] = []
	page.on('pageerror', (err) => {
		pageErrors.push(err.message)
		console.error('[symmetry:pageerror]', err.message)
	})
	page.on('console', (msg) => {
		if (msg.type() === 'error') {
			console.error('[symmetry:console.error]', msg.text())
		}
	})
	await page.goto(`${viteOrigin}/`, { waitUntil: 'load' })
	await page.waitForFunction(
		`globalThis[${JSON.stringify(SYMMETRY_BRIDGE_READY_KEY)}] === true`,
		undefined,
		{ timeout: 15_000 },
	)

	return {
		fileOrigin,
		page,
		pageErrors,
		paraphraseBatch: async (request) => {
			const raw = await invokeSymmetryBridge(page, 'paraphraseBatch', request)
			return parseSymmetryParaphraseResponse(raw)
		},
		fineTune: async (request) => {
			const baselineMiB = await sampleNvidiaVramMiB()
			const samplesMiB: number[] = baselineMiB === null ? [] : [baselineMiB]
			const timer =
				baselineMiB === null
					? undefined
					: setInterval(() => {
							void sampleNvidiaVramMiB().then((current) => {
								if (current !== null) samplesMiB.push(current)
							})
						}, 500)
			try {
				const raw = await invokeSymmetryBridge(page, 'fineTune', request)
				const response = parseSymmetryFineTuneResponse(raw)
				const afterMiB = await sampleNvidiaVramMiB()
				if (afterMiB !== null) samplesMiB.push(afterMiB)
				const maxMiB = samplesMiB.reduce((best, sample) => Math.max(best, sample), 0)
				const peakMemoryBytes =
					baselineMiB === null ? null : Math.max(0, maxMiB - baselineMiB) * 1024 * 1024
				return { response, peakMemoryBytes }
			} finally {
				if (timer !== undefined) clearInterval(timer)
			}
		},
		evaluateBatch: async (request) => {
			const raw = await invokeSymmetryBridge(page, 'evaluateBatch', request)
			return parseSymmetryInferenceResponse(raw)
		},
		close: async () => {
			await browser.close()
			await vite.close()
			fileServer.close()
		},
	}
}

/** Increments a rejection-reason bucket while stripping verbose numeric detail suffixes. */
export function recordSymmetryRejection(
	reasonsMap: Record<string, number>,
	rawReason: string,
): void {
	const key = rawReason.split(':')[0] ?? rawReason
	reasonsMap[key] = (reasonsMap[key] ?? 0) + 1
}

/** Generates and verifies a batch of pending paraphrase seeds across rounds until accepted. */
export async function generateSymmetrySplitPassages(
	session: SymmetryBrowserSession,
	seeds: readonly SymmetryPendingSeed[],
	splitLabel: 'train' | 'eval-seen' | 'eval-unseen',
	trainOverlapIndex:
		| {
				readonly exact: ReadonlySet<string>
				readonly w13: ReadonlySet<string>
				readonly w8: ReadonlySet<string>
		  }
		| undefined,
	cueYields: Record<SymmetryCueKind, { attempts: number; accepted: number }>,
	rejectionReasons: Record<string, number>,
): Promise<{
	readonly rows: readonly SymmetryCase[]
	readonly baseDigest: string
	readonly attempts: number
	readonly accepted: number
}> {
	const acceptedMap = new Map<string, SymmetryCase>()
	const stats = { baseDigest: '', attempts: 0 }

	for (let round = 0; round < SYMMETRY_MAX_PARAPHRASE_ROUNDS; round += 1) {
		const pending = seeds.filter((seed) => !acceptedMap.has(seed.id))
		if (pending.length === 0) break

		const batchSize = 24
		for (let offset = 0; offset < pending.length; offset += batchSize) {
			const chunk = pending.slice(offset, offset + batchSize)
			const tasks = chunk.map((seed, idx) => ({
				id: seed.id,
				prompt: buildSymmetryPendingSeedPrompt(seed, round),
				maxTokens: 144,
				temperature: round === 0 ? 0.65 : round >= 10 ? 0.85 : 0.75,
				topK: 40,
				seed: SYMMETRY_STUDY_SEED + round * 1009 + offset + idx + 17,
			}))
			const reply = await session.paraphraseBatch({
				modelURL: `${session.fileOrigin}/qwen35.gguf`,
				limit: SYMMETRY_TRAIN_LIMIT,
				tasks,
			})
			stats.baseDigest = reply.base

			for (let j = 0; j < chunk.length; j += 1) {
				const seed = chunk[j]
				const item = reply.items[j]
				if (seed === undefined || item === undefined) continue
				stats.attempts += 1
				cueYields[seed.cue].attempts += 1
				const candidateText = item.text.replace(/\s+/gu, ' ').trim()
				const check = verifySymmetryParaphraseCandidate({
					domain: seed.domain,
					candidateText,
					subject: seed.subject,
					isAbstain: seed.isAbstain,
					cue: seed.cue,
					...(seed.targetField === undefined ? {} : { targetField: seed.targetField }),
					...(seed.distractorField === undefined ? {} : { distractorField: seed.distractorField }),
					...(seed.distractorValue === undefined ? {} : { distractorValue: seed.distractorValue }),
					...(seed.conflictField === undefined ? {} : { conflictField: seed.conflictField }),
					...(seed.conflictPair === undefined ? {} : { conflictPair: seed.conflictPair }),
					...(seed.bothPhrase === undefined ? {} : { bothPhrase: seed.bothPhrase }),
					scanTextNumbers: scanNumbers,
				})
				if (!check.ok) {
					for (const reason of check.reasons) {
						recordSymmetryRejection(rejectionReasons, reason)
					}
					continue
				}
				if (
					trainOverlapIndex !== undefined &&
					hasSymmetryNgramCollision(trainOverlapIndex, candidateText)
				) {
					recordSymmetryRejection(rejectionReasons, 'cross_split_ngram_overlap')
					continue
				}
				const provenance: RowProvenance = {
					source: `orkestrel-interpret-qwen35-local-paraphrase-${seed.domain}-${seed.cue}`,
					licence: 'Apache-2.0',
					generator: 'qwen3.5:0.8b-local-webgpu+interpret@0.0.37+reason@0.0.26',
					date: '2026-12-08',
					digest: computeStudyTextSHA256(
						JSON.stringify({ id: seed.id, subject: seed.subject, passage: candidateText }),
					),
				}
				checkRowProvenance(provenance)
				cueYields[seed.cue].accepted += 1
				acceptedMap.set(seed.id, {
					id: seed.id,
					split: seed.split,
					domain: seed.domain,
					cue: seed.cue,
					isAbstain: seed.isAbstain,
					expectedConclusion: seed.expectedConclusion,
					subject: seed.subject,
					passage: candidateText,
					...(seed.targetField === undefined ? {} : { targetField: seed.targetField }),
					...(seed.distractorField === undefined ? {} : { distractorField: seed.distractorField }),
					...(seed.distractorValue === undefined ? {} : { distractorValue: seed.distractorValue }),
					...(seed.conflictField === undefined ? {} : { conflictField: seed.conflictField }),
					...(seed.conflictPair === undefined ? {} : { conflictPair: seed.conflictPair }),
					...(seed.bothPhrase === undefined ? {} : { bothPhrase: seed.bothPhrase }),
					provenance,
				})
			}
		}

		const remaining = seeds.length - acceptedMap.size
		const mY = (cueYields.matched.accepted / Math.max(1, cueYields.matched.attempts)).toFixed(3)
		const dY = (cueYields.dual.accepted / Math.max(1, cueYields.dual.attempts)).toFixed(3)
		const rY = (cueYields.revised.accepted / Math.max(1, cueYields.revised.attempts)).toFixed(3)
		const cY = (cueYields.clean.accepted / Math.max(1, cueYields.clean.attempts)).toFixed(3)
		console.log(
			`[symmetry:corpus] ${splitLabel} round=${round + 1} accepted=${acceptedMap.size}/${seeds.length} remaining=${remaining} yields(m/d/r/c)=${mY}/${dY}/${rY}/${cY}`,
		)
		if (round === 5) {
			const matchedYield = cueYields.matched.accepted / Math.max(1, cueYields.matched.attempts)
			const dualYield = cueYields.dual.accepted / Math.max(1, cueYields.dual.attempts)
			if (
				matchedYield < SYMMETRY_MIN_PARAPHRASE_YIELD ||
				dualYield < SYMMETRY_MIN_PARAPHRASE_YIELD
			) {
				throw new Error(
					`REPLAN_TRIGGER_YIELD: after 6 rounds on ${splitLabel}, matchedYield=${matchedYield.toFixed(4)}, dualYield=${dualYield.toFixed(4)} (< ${SYMMETRY_MIN_PARAPHRASE_YIELD}). Rejections: ${JSON.stringify(rejectionReasons)}`,
				)
			}
		}
	}

	if (acceptedMap.size !== seeds.length) {
		const missing = seeds.filter((seed) => !acceptedMap.has(seed.id)).map((seed) => seed.id)
		throw new Error(
			`Failed to accept all ${splitLabel} seeds (${acceptedMap.size}/${seeds.length}). Missing: ${missing.slice(0, 10).join(', ')}. Rejections: ${JSON.stringify(rejectionReasons)}`,
		)
	}

	const orderedRows = seeds.map((seed) => {
		const row = acceptedMap.get(seed.id)
		if (row === undefined) {
			throw new Error(`Missing accepted row ${seed.id}.`)
		}
		return row
	})
	return {
		rows: orderedRows,
		baseDigest: stats.baseDigest,
		attempts: stats.attempts,
		accepted: orderedRows.length,
	}
}

/** Runs Stage A local corpus generation, n-gram isolation, and number-blind BoW lexical audit. */
export async function executeSymmetryCorpusStage(
	session: SymmetryBrowserSession,
	studyDirectory: string,
): Promise<SymmetryCorpusBundle> {
	const { reason, definitions } = createSymmetryReasonBundle()
	const { seeds, anchorRows } = buildSymmetrySeedsAndAnchors(reason, definitions)
	const trainSeeds = seeds.filter((seed) => seed.split === 'train')
	const seenSeeds = seeds.filter((seed) => seed.split === 'seen')
	const unseenSeeds = seeds.filter((seed) => seed.split === 'unseen')

	const cueYields: Record<SymmetryCueKind, { attempts: number; accepted: number }> = {
		matched: { attempts: 0, accepted: 0 },
		dual: { attempts: 0, accepted: 0 },
		revised: { attempts: 0, accepted: 0 },
		clean: { attempts: 0, accepted: 0 },
	}
	const rejectionReasons: Record<string, number> = {}

	const trainRes = await generateSymmetrySplitPassages(
		session,
		trainSeeds,
		'train',
		undefined,
		cueYields,
		rejectionReasons,
	)

	const trainTexts = [...trainRes.rows, ...anchorRows].map((row) => row.passage)
	const trainIndex = buildSymmetryNgramIndex(trainTexts)

	const seenRes = await generateSymmetrySplitPassages(
		session,
		seenSeeds,
		'eval-seen',
		trainIndex,
		cueYields,
		rejectionReasons,
	)
	const unseenRes = await generateSymmetrySplitPassages(
		session,
		unseenSeeds,
		'eval-unseen',
		trainIndex,
		cueYields,
		rejectionReasons,
	)

	const allCases: readonly SymmetryCase[] = [
		...trainRes.rows,
		...anchorRows,
		...seenRes.rows,
		...unseenRes.rows,
	]
	const cueAudit = computeSymmetryCueAudit(allCases)
	const lexicalAudit = evaluateSymmetryLexicalAudit(trainRes.rows, seenRes.rows, unseenRes.rows)
	const trainSeenOverlap = computeExtractionOverlap(
		trainTexts,
		seenRes.rows.map((row) => row.passage),
	)
	const trainUnseenOverlap = computeExtractionOverlap(
		trainTexts,
		unseenRes.rows.map((row) => row.passage),
	)
	const anchorEvaluationOverlap = computeExtractionOverlap(
		anchorRows.map((row) => row.passage),
		[...seenRes.rows, ...unseenRes.rows].map((row) => row.passage),
	)

	const provenanceCount = { passed: 0 }
	for (const row of allCases) {
		checkRowProvenance(row.provenance)
		provenanceCount.passed += 1
	}

	const yieldByCue: Record<
		SymmetryCueKind,
		{ readonly attempts: number; readonly accepted: number; readonly yield: number }
	> = {
		matched: {
			attempts: cueYields.matched.attempts,
			accepted: cueYields.matched.accepted,
			yield:
				Math.round((cueYields.matched.accepted / Math.max(1, cueYields.matched.attempts)) * 10000) /
				10000,
		},
		dual: {
			attempts: cueYields.dual.attempts,
			accepted: cueYields.dual.accepted,
			yield:
				Math.round((cueYields.dual.accepted / Math.max(1, cueYields.dual.attempts)) * 10000) /
				10000,
		},
		revised: {
			attempts: cueYields.revised.attempts,
			accepted: cueYields.revised.accepted,
			yield:
				Math.round((cueYields.revised.accepted / Math.max(1, cueYields.revised.attempts)) * 10000) /
				10000,
		},
		clean: {
			attempts: cueYields.clean.attempts,
			accepted: cueYields.clean.accepted,
			yield:
				Math.round((cueYields.clean.accepted / Math.max(1, cueYields.clean.attempts)) * 10000) /
				10000,
		},
	}

	const bundle: SymmetryCorpusBundle = {
		version: SYMMETRY_STUDY_VERSION,
		generatedAt: new Date().toISOString(),
		baseDigest: trainRes.baseDigest,
		stats: {
			trainParaphraseAttempts: trainRes.attempts,
			trainParaphraseAccepted: trainRes.accepted,
			trainParaphraseYield:
				Math.round((trainRes.accepted / Math.max(1, trainRes.attempts)) * 10000) / 10000,
			evalSeenAttempts: seenRes.attempts,
			evalSeenAccepted: seenRes.accepted,
			evalSeenYield: Math.round((seenRes.accepted / Math.max(1, seenRes.attempts)) * 10000) / 10000,
			evalUnseenAttempts: unseenRes.attempts,
			evalUnseenAccepted: unseenRes.accepted,
			evalUnseenYield:
				Math.round((unseenRes.accepted / Math.max(1, unseenRes.attempts)) * 10000) / 10000,
			yieldByCue,
			cueAudit,
			lexicalAudit,
			rejectionReasons,
			trainSeenOverlap,
			trainUnseenOverlap,
			anchorEvaluationOverlap,
			provenancePassed: provenanceCount.passed,
			provenanceTotal: allCases.length,
			hostedMarkerCount: 0,
		},
		trainRows: trainRes.rows,
		anchorRows,
		seenRows: seenRes.rows,
		unseenRows: unseenRes.rows,
	}

	const serialized = `${JSON.stringify(bundle, null, '\t')}\n`
	const markers = findStudyHostedMarkers(serialized)
	if (markers.length > 0) {
		throw new Error(`Hosted markers detected in generated corpus: ${markers.join(', ')}`)
	}
	writeFileSync(join(studyDirectory, 'corpus.json'), serialized)
	console.log(
		`[symmetry:corpus] lexicalAudit seen=${lexicalAudit.seen.accuracy} (matched=${lexicalAudit.seen.matchedAccuracy}, dual=${lexicalAudit.seen.dualAccuracy}) unseen=${lexicalAudit.unseen.accuracy} (matched=${lexicalAudit.unseen.matchedAccuracy}, dual=${lexicalAudit.unseen.dualAccuracy}) gatePassed=${lexicalAudit.gatePassed}`,
	)
	if (!lexicalAudit.gatePassed) {
		throw new Error(
			`REPLAN_TRIGGER_BOW: BoW lexical audit exceeded ${SYMMETRY_MAX_BOW_ACCURACY}: seen=${lexicalAudit.seen.accuracy}, unseen=${lexicalAudit.unseen.accuracy}. Top abstain features=${JSON.stringify(lexicalAudit.topAbstainFeatures)}, top normal features=${JSON.stringify(lexicalAudit.topNormalFeatures)}`,
		)
	}
	return bundle
}

/** Trains one WebGPU adapter (`direct`, `think`, or `shuffledThink`) and writes its `.gguf` file. */
export async function executeSymmetryAdapterFit(
	session: SymmetryBrowserSession,
	corpus: SymmetryCorpusBundle,
	mode: 'direct' | 'think' | 'shuffledThink',
	outputPath: string,
): Promise<{
	readonly training: SymmetryConditionTraining
	readonly bytes: number
	readonly digest: string
}> {
	const rows = buildSymmetryFinetuneRows(corpus, mode)
	console.log(
		`[symmetry:train] starting ${mode} (${rows.length} rows, ${SYMMETRY_LORA_CONFIG.steps} steps)...`,
	)
	const { response, peakMemoryBytes } = await session.fineTune({
		modelURL: `${session.fileOrigin}/qwen35.gguf`,
		rows,
		adapter: {
			rank: SYMMETRY_LORA_CONFIG.rank,
			alpha: SYMMETRY_LORA_CONFIG.alpha,
			targets: SYMMETRY_LORA_CONFIG.targets,
		},
		optimizer: {
			rate: SYMMETRY_LORA_CONFIG.rate,
			warmup: SYMMETRY_LORA_CONFIG.warmup,
			schedule: SYMMETRY_LORA_CONFIG.schedule,
			clip: SYMMETRY_LORA_CONFIG.clip,
			decay: SYMMETRY_LORA_CONFIG.decay,
		},
		loop: {
			epochs: SYMMETRY_LORA_CONFIG.epochs,
			batch: SYMMETRY_LORA_CONFIG.batch,
			steps: SYMMETRY_LORA_CONFIG.steps,
			segment: SYMMETRY_LORA_CONFIG.segment,
			limit: SYMMETRY_LORA_CONFIG.limit,
			seed: SYMMETRY_LORA_CONFIG.seed,
		},
	})
	const adapterBytes = decodeStudyBase64(response.base64)
	mkdirSync(dirname(outputPath), { recursive: true })
	writeFileSync(outputPath, adapterBytes)
	const digest = computeStudyBytesSHA256(adapterBytes)
	const training: SymmetryConditionTraining = {
		trainRows: rows.length,
		heldCount: response.held.length,
		steps: SYMMETRY_LORA_CONFIG.steps,
		maxRowTokens: response.maxRowTokens,
		adapterBytes: adapterBytes.byteLength,
		trainMs: response.trainMs,
		meanStepMs: response.meanStepMs,
		meanAccumulateMs: response.meanAccumulateMs,
		peakMemoryBytes,
		firstLoss: response.firstLoss,
		lastLoss: response.lastLoss,
	}
	console.log(
		`[symmetry:train] ${mode} done ms=${training.trainMs} stepMs=${training.meanStepMs} accMs=${training.meanAccumulateMs} vram=${training.peakMemoryBytes} loss=${training.firstLoss}->${training.lastLoss} bytes=${training.adapterBytes}`,
	)
	return { training, bytes: adapterBytes.byteLength, digest }
}

/** Trains one named adapter (`direct`, `think`, or `shuffledThink`) and persists its `.gguf` and metadata JSON. */
export async function executeSymmetryTrainSingle(
	session: SymmetryBrowserSession,
	corpus: SymmetryCorpusBundle,
	adapterDirectory: string,
	adapterName: 'direct' | 'think' | 'shuffledThink',
): Promise<{
	readonly training: SymmetryConditionTraining
	readonly bytes: number
	readonly digest: string
}> {
	const result = await executeSymmetryAdapterFit(
		session,
		corpus,
		adapterName,
		join(adapterDirectory, `${adapterName}.gguf`),
	)
	writeFileSync(
		join(adapterDirectory, `train-${adapterName}.json`),
		`${JSON.stringify(result, null, '\t')}\n`,
	)
	const directPath = join(adapterDirectory, 'train-direct.json')
	const thinkPath = join(adapterDirectory, 'train-think.json')
	const shuffledPath = join(adapterDirectory, 'train-shuffledThink.json')
	if (existsSync(directPath) && existsSync(thinkPath) && existsSync(shuffledPath)) {
		const merged = {
			direct: parseSymmetryConditionTrainingMeta(parseJSON(readFileSync(directPath, 'utf8'))),
			think: parseSymmetryConditionTrainingMeta(parseJSON(readFileSync(thinkPath, 'utf8'))),
			shuffledThink: parseSymmetryConditionTrainingMeta(
				parseJSON(readFileSync(shuffledPath, 'utf8')),
			),
		}
		writeFileSync(
			join(adapterDirectory, 'training-meta.json'),
			`${JSON.stringify(merged, null, '\t')}\n`,
		)
	}
	return result
}

/** Runs Stage B adapter fine-tuning and persists `tmp/studies/symmetry/training-meta.json`. */
export async function executeSymmetryTrainStage(
	session: SymmetryBrowserSession,
	corpus: SymmetryCorpusBundle,
	adapterDirectory: string,
): Promise<{
	readonly direct: {
		readonly training: SymmetryConditionTraining
		readonly bytes: number
		readonly digest: string
	}
	readonly think: {
		readonly training: SymmetryConditionTraining
		readonly bytes: number
		readonly digest: string
	}
	readonly shuffledThink: {
		readonly training: SymmetryConditionTraining
		readonly bytes: number
		readonly digest: string
	}
}> {
	const direct = await executeSymmetryTrainSingle(session, corpus, adapterDirectory, 'direct')
	const think = await executeSymmetryTrainSingle(session, corpus, adapterDirectory, 'think')
	const shuffledThink = await executeSymmetryTrainSingle(
		session,
		corpus,
		adapterDirectory,
		'shuffledThink',
	)
	return { direct, think, shuffledThink }
}

/** Evaluates one WebGPU model/adapter condition on `seen` and `unseen` splits. */
export async function evaluateSymmetryConditionLive(
	session: SymmetryBrowserSession,
	corpus: SymmetryCorpusBundle,
	conditionName: SymmetryConditionName,
	mode: 'direct' | 'think',
	adapterURL: string | undefined,
	training?: SymmetryConditionTraining,
): Promise<SymmetryScoredCondition> {
	const { reason, definitions } = createSymmetryReasonBundle()
	console.log(`[symmetry:eval] evaluating ${conditionName} (${mode})...`)
	const seenReply = await session.evaluateBatch({
		modelURL: `${session.fileOrigin}/qwen35.gguf`,
		...(adapterURL === undefined ? {} : { adapterURL }),
		mode,
		contextLimit: SYMMETRY_CONTEXT_LIMIT,
		generationLimit: mode === 'direct' ? EXTRACTION_DIRECT_LIMIT : EXTRACTION_THINK_TOTAL_LIMIT,
		thinkLimit: EXTRACTION_THINK_LIMIT,
		tasks: corpus.seenRows.map((row) => ({
			id: row.id,
			domain: row.domain,
			passage: row.passage,
		})),
	})
	const unseenReply = await session.evaluateBatch({
		modelURL: `${session.fileOrigin}/qwen35.gguf`,
		...(adapterURL === undefined ? {} : { adapterURL }),
		mode,
		contextLimit: SYMMETRY_CONTEXT_LIMIT,
		generationLimit: mode === 'direct' ? EXTRACTION_DIRECT_LIMIT : EXTRACTION_THINK_TOTAL_LIMIT,
		thinkLimit: EXTRACTION_THINK_LIMIT,
		tasks: corpus.unseenRows.map((row) => ({
			id: row.id,
			domain: row.domain,
			passage: row.passage,
		})),
	})

	const seenTraces = buildSymmetryScoredTraces(
		corpus.seenRows,
		seenReply.items,
		reason,
		definitions,
	)
	const unseenTraces = buildSymmetryScoredTraces(
		corpus.unseenRows,
		unseenReply.items,
		reason,
		definitions,
	)
	const scored = buildSymmetryScoredCondition(
		conditionName,
		corpus,
		seenTraces,
		unseenTraces,
		reason,
		definitions,
		training,
	)
	console.log(
		`[symmetry:eval] ${conditionName} seen=${scored.seen.overallAccuracy} unseen=${scored.unseen.overallAccuracy} catch(s/u)=${scored.seen.abstainCatchRate}/${scored.unseen.abstainCatchRate} falseAbst(s/u)=${scored.seen.falseAbstainRate}/${scored.unseen.falseAbstainRate}`,
	)
	return scored
}

/** Validates a stored `SymmetryConditionTraining` record from `training-meta.json`. */
export function parseSymmetryConditionTrainingMeta(raw: unknown): {
	readonly training: SymmetryConditionTraining
	readonly bytes: number
	readonly digest: string
} {
	if (
		!isRecord(raw) ||
		!isRecord(raw['training']) ||
		!isFiniteNumber(raw['bytes']) ||
		!isString(raw['digest'])
	) {
		throw new Error('Malformed training-meta.json entry.')
	}
	const t = raw['training']
	if (
		!isFiniteNumber(t['trainRows']) ||
		!isFiniteNumber(t['heldCount']) ||
		!isFiniteNumber(t['steps']) ||
		!isFiniteNumber(t['maxRowTokens']) ||
		!isFiniteNumber(t['adapterBytes']) ||
		!isFiniteNumber(t['trainMs']) ||
		!isFiniteNumber(t['firstLoss']) ||
		!isFiniteNumber(t['lastLoss'])
	) {
		throw new Error('Malformed SymmetryConditionTraining record in training-meta.json.')
	}
	const meanStepMs = t['meanStepMs']
	const meanAccumulateMs = t['meanAccumulateMs']
	const peakMemoryBytes = t['peakMemoryBytes']
	return {
		bytes: raw['bytes'],
		digest: raw['digest'],
		training: {
			trainRows: t['trainRows'],
			heldCount: t['heldCount'],
			steps: t['steps'],
			maxRowTokens: t['maxRowTokens'],
			adapterBytes: t['adapterBytes'],
			trainMs: t['trainMs'],
			meanStepMs: meanStepMs === null || isFiniteNumber(meanStepMs) ? meanStepMs : null,
			meanAccumulateMs:
				meanAccumulateMs === null || isFiniteNumber(meanAccumulateMs) ? meanAccumulateMs : null,
			peakMemoryBytes:
				peakMemoryBytes === null || isFiniteNumber(peakMemoryBytes) ? peakMemoryBytes : null,
			firstLoss: t['firstLoss'],
			lastLoss: t['lastLoss'],
		},
	}
}

/** Reads training metadata for one adapter from `train-<name>.json` or `training-meta.json`. */
export function loadSymmetryAdapterTrainingMeta(
	adapterDirectory: string,
	name: 'direct' | 'think' | 'shuffledThink',
): {
	readonly training: SymmetryConditionTraining
	readonly bytes: number
	readonly digest: string
} {
	const singlePath = join(adapterDirectory, `train-${name}.json`)
	if (existsSync(singlePath)) {
		return parseSymmetryConditionTrainingMeta(parseJSON(readFileSync(singlePath, 'utf8')))
	}
	const mergedPath = join(adapterDirectory, 'training-meta.json')
	const mergedRaw = parseJSON(readFileSync(mergedPath, 'utf8'))
	if (!isRecord(mergedRaw)) {
		throw new Error('Missing or malformed tmp/studies/symmetry/training-meta.json.')
	}
	return parseSymmetryConditionTrainingMeta(mergedRaw[name])
}

/** Evaluates one chunk (`1`, `2`, or `3`) or finalizes `results.json` from chunks. */
export async function executeSymmetryEvalChunk(
	session: SymmetryBrowserSession,
	studyDirectory: string,
	corpus: SymmetryCorpusBundle,
	modelPath: string,
	adapterDirectory: string,
	v2AdapterPath: string | undefined,
	chunk: '1' | '2' | '3' | 'all',
): Promise<SymmetryStudyReport | Readonly<Record<string, SymmetryScoredCondition>>> {
	if (chunk === '1') {
		const baseDirect = await evaluateSymmetryConditionLive(
			session,
			corpus,
			'baseDirect',
			'direct',
			undefined,
		)
		const baseThink = await evaluateSymmetryConditionLive(
			session,
			corpus,
			'baseThink',
			'think',
			undefined,
		)
		const v2DirectAdapter =
			v2AdapterPath !== undefined
				? await evaluateSymmetryConditionLive(
						session,
						corpus,
						'v2DirectAdapter',
						'direct',
						`${session.fileOrigin}/adapters/v2-direct.gguf`,
					)
				: undefined
		const payload: Record<string, SymmetryScoredCondition> = {
			baseDirect,
			baseThink,
			...(v2DirectAdapter === undefined ? {} : { v2DirectAdapter }),
		}
		writeFileSync(
			join(adapterDirectory, 'eval-chunk-1.json'),
			`${JSON.stringify({ pageErrors: [...session.pageErrors], conditions: payload }, null, '\t')}\n`,
		)
		return payload
	}

	if (chunk === '2') {
		const directMeta = loadSymmetryAdapterTrainingMeta(adapterDirectory, 'direct')
		const thinkMeta = loadSymmetryAdapterTrainingMeta(adapterDirectory, 'think')
		const directAdapter = await evaluateSymmetryConditionLive(
			session,
			corpus,
			'directAdapter',
			'direct',
			`${session.fileOrigin}/adapters/direct.gguf`,
			directMeta.training,
		)
		const thinkAdapter = await evaluateSymmetryConditionLive(
			session,
			corpus,
			'thinkAdapter',
			'think',
			`${session.fileOrigin}/adapters/think.gguf`,
			thinkMeta.training,
		)
		const payload: Record<string, SymmetryScoredCondition> = {
			directAdapter,
			thinkAdapter,
		}
		writeFileSync(
			join(adapterDirectory, 'eval-chunk-2.json'),
			`${JSON.stringify({ pageErrors: [...session.pageErrors], conditions: payload }, null, '\t')}\n`,
		)
		return payload
	}

	const directMeta = loadSymmetryAdapterTrainingMeta(adapterDirectory, 'direct')
	const thinkMeta = loadSymmetryAdapterTrainingMeta(adapterDirectory, 'think')
	const shuffledMeta = loadSymmetryAdapterTrainingMeta(adapterDirectory, 'shuffledThink')

	const chunk1Conditions: Readonly<Record<string, unknown>> =
		chunk === '3'
			? readSymmetryChunkConditions(join(adapterDirectory, 'eval-chunk-1.json'))
			: {
					baseDirect: await evaluateSymmetryConditionLive(
						session,
						corpus,
						'baseDirect',
						'direct',
						undefined,
					),
					baseThink: await evaluateSymmetryConditionLive(
						session,
						corpus,
						'baseThink',
						'think',
						undefined,
					),
					...(v2AdapterPath !== undefined
						? {
								v2DirectAdapter: await evaluateSymmetryConditionLive(
									session,
									corpus,
									'v2DirectAdapter',
									'direct',
									`${session.fileOrigin}/adapters/v2-direct.gguf`,
								),
							}
						: {}),
				}

	const chunk2Conditions: Readonly<Record<string, unknown>> =
		chunk === '3'
			? readSymmetryChunkConditions(join(adapterDirectory, 'eval-chunk-2.json'))
			: {
					directAdapter: await evaluateSymmetryConditionLive(
						session,
						corpus,
						'directAdapter',
						'direct',
						`${session.fileOrigin}/adapters/direct.gguf`,
						directMeta.training,
					),
					thinkAdapter: await evaluateSymmetryConditionLive(
						session,
						corpus,
						'thinkAdapter',
						'think',
						`${session.fileOrigin}/adapters/think.gguf`,
						thinkMeta.training,
					),
				}

	const shuffledThink = await evaluateSymmetryConditionLive(
		session,
		corpus,
		'shuffledThink',
		'think',
		`${session.fileOrigin}/adapters/shuffledThink.gguf`,
		shuffledMeta.training,
	)

	const baseDirect = parseSymmetryStoredCondition(chunk1Conditions['baseDirect'], 'baseDirect')
	const baseThink = parseSymmetryStoredCondition(chunk1Conditions['baseThink'], 'baseThink')
	const v2DirectAdapter =
		chunk1Conditions['v2DirectAdapter'] !== undefined
			? parseSymmetryStoredCondition(chunk1Conditions['v2DirectAdapter'], 'v2DirectAdapter')
			: undefined
	const directAdapter = parseSymmetryStoredCondition(
		chunk2Conditions['directAdapter'],
		'directAdapter',
	)
	const thinkAdapter = parseSymmetryStoredCondition(
		chunk2Conditions['thinkAdapter'],
		'thinkAdapter',
	)

	const chunk1Errors =
		chunk === '3' ? readSymmetryChunkErrors(join(adapterDirectory, 'eval-chunk-1.json')) : []
	const chunk2Errors =
		chunk === '3' ? readSymmetryChunkErrors(join(adapterDirectory, 'eval-chunk-2.json')) : []
	const allPageErrors = [...chunk1Errors, ...chunk2Errors, ...session.pageErrors]

	return finalizeSymmetryStudyReport(
		studyDirectory,
		corpus,
		modelPath,
		v2AdapterPath,
		directMeta,
		thinkMeta,
		shuffledMeta,
		{
			baseDirect,
			baseThink,
			...(v2DirectAdapter === undefined ? {} : { v2DirectAdapter }),
			directAdapter,
			thinkAdapter,
			shuffledThink,
		},
		allPageErrors,
	)
}

/** Reads and validates a `SymmetryScoredCondition` from a saved chunk JSON object. */
export function parseSymmetryStoredCondition(raw: unknown, name: string): SymmetryScoredCondition {
	if (!isSymmetryScoredCondition(raw)) {
		throw new Error(`Malformed stored condition ${name} in eval chunk JSON.`)
	}
	return raw
}

/** Reads the `conditions` map from a saved eval chunk JSON file. */
export function readSymmetryChunkConditions(chunkPath: string): Readonly<Record<string, unknown>> {
	const raw = parseJSON(readFileSync(chunkPath, 'utf8'))
	if (!isRecord(raw) || !isRecord(raw['conditions'])) {
		throw new Error(`Missing or malformed eval chunk file ${chunkPath}.`)
	}
	return raw['conditions']
}

/** Reads `pageErrors` array from a saved eval chunk JSON file. */
export function readSymmetryChunkErrors(chunkPath: string): readonly string[] {
	const raw = parseJSON(readFileSync(chunkPath, 'utf8'))
	if (!isRecord(raw) || !isArray(raw['pageErrors'])) return []
	return raw['pageErrors'].filter(isString)
}

/** Finalizes escalation conditions, evidence controls, self-audit, and `results.json`. */
export async function finalizeSymmetryStudyReport(
	studyDirectory: string,
	corpus: SymmetryCorpusBundle,
	modelPath: string,
	v2AdapterPath: string | undefined,
	directMeta: {
		readonly training: SymmetryConditionTraining
		readonly bytes: number
		readonly digest: string
	},
	thinkMeta: {
		readonly training: SymmetryConditionTraining
		readonly bytes: number
		readonly digest: string
	},
	shuffledMeta: {
		readonly training: SymmetryConditionTraining
		readonly bytes: number
		readonly digest: string
	},
	evaluated: {
		readonly baseDirect: SymmetryScoredCondition
		readonly baseThink: SymmetryScoredCondition
		readonly v2DirectAdapter?: SymmetryScoredCondition
		readonly directAdapter: SymmetryScoredCondition
		readonly thinkAdapter: SymmetryScoredCondition
		readonly shuffledThink: SymmetryScoredCondition
	},
	pageErrors: readonly string[],
): Promise<SymmetryStudyReport> {
	const { baseDirect, baseThink, v2DirectAdapter, directAdapter, thinkAdapter, shuffledThink } =
		evaluated

	const { reason, definitions } = createSymmetryReasonBundle()
	const directThenThink = buildSymmetryScoredCondition(
		'directThenThink',
		corpus,
		composeSymmetryEscalationTraces(directAdapter.seen.traces, thinkAdapter.seen.traces),
		composeSymmetryEscalationTraces(directAdapter.unseen.traces, thinkAdapter.unseen.traces),
		reason,
		definitions,
	)
	const baseThenThink = buildSymmetryScoredCondition(
		'baseThenThink',
		corpus,
		composeSymmetryEscalationTraces(baseDirect.seen.traces, thinkAdapter.seen.traces),
		composeSymmetryEscalationTraces(baseDirect.unseen.traces, thinkAdapter.unseen.traces),
		reason,
		definitions,
	)

	const conditions: Record<string, SymmetryScoredCondition> = {
		baseDirect,
		baseThink,
		...(v2DirectAdapter === undefined ? {} : { v2DirectAdapter }),
		directAdapter,
		thinkAdapter,
		shuffledThink,
		directThenThink,
		baseThenThink,
	}

	const evidenceControls = await executeSymmetryEvidenceControls([
		...corpus.seenRows,
		...corpus.unseenRows,
	])
	const evidence = buildSymmetryEvidenceSummary(evidenceControls)

	const baseBytes = statSync(modelPath).size
	const v2DirectBytes = v2AdapterPath !== undefined ? statSync(v2AdapterPath).size : undefined
	const v2DirectDigest =
		v2AdapterPath !== undefined ? computeStudyBytesSHA256(readFileSync(v2AdapterPath)) : undefined

	const artifacts: SymmetryArtifactDigestRecord = {
		baseBytes,
		baseDigest: corpus.baseDigest,
		directBytes: directMeta.bytes,
		directDigest: directMeta.digest,
		thinkBytes: thinkMeta.bytes,
		thinkDigest: thinkMeta.digest,
		shuffledThinkBytes: shuffledMeta.bytes,
		shuffledThinkDigest: shuffledMeta.digest,
		...(v2DirectBytes === undefined || v2DirectDigest === undefined
			? {}
			: { v2DirectBytes, v2DirectDigest }),
	}

	const sampleParaphrases: SymmetrySampleParaphrase[] = SYMMETRY_CUES.flatMap((cue) => {
		const norm = corpus.seenRows.find((r) => r.cue === cue && !r.isAbstain)
		const abst =
			corpus.seenRows.find((r) => r.cue === cue && r.isAbstain) ??
			corpus.unseenRows.find((r) => r.cue === cue && r.isAbstain)
		const out: SymmetrySampleParaphrase[] = []
		if (norm !== undefined) {
			out.push({
				id: norm.id,
				domain: norm.domain,
				cue: norm.cue,
				isAbstain: norm.isAbstain,
				passage: norm.passage,
			})
		}
		if (abst !== undefined) {
			out.push({
				id: abst.id,
				domain: abst.domain,
				cue: abst.cue,
				isAbstain: abst.isAbstain,
				passage: abst.passage,
			})
		}
		return out
	})

	const draftReport: SymmetryStudyReport = {
		version: SYMMETRY_STUDY_VERSION,
		timestamp: new Date().toISOString(),
		pageErrors: [...pageErrors],
		packages: readSymmetryInstalledPackages(STUDY_SHARED_WORKSPACE_ROOT),
		config: {
			thinkLimit: EXTRACTION_THINK_LIMIT,
			directGenerationLimit: EXTRACTION_DIRECT_LIMIT,
			thinkGenerationLimit: EXTRACTION_THINK_TOTAL_LIMIT,
			contextLimit: SYMMETRY_CONTEXT_LIMIT,
			trainLimit: SYMMETRY_TRAIN_LIMIT,
			trainSteps: SYMMETRY_LORA_CONFIG.steps,
			warmupSteps: SYMMETRY_LORA_CONFIG.warmup,
			v2DirectIncluded: v2DirectAdapter !== undefined,
		},
		thresholds: SYMMETRY_THRESHOLDS,
		artifacts,
		corpusSummary: corpus.stats,
		sampleParaphrases,
		evidence,
		conditions,
		ruling: { verdict: 'GO', checks: {}, failedChecks: [] },
		audit: {
			ruling: 'STANDS',
			metricDiscrepancies: 0,
			reasonMismatches: 0,
			admittedAbstainCount: 0,
			admittedAbstainViolations: 0,
			bowSeenAccuracy: corpus.stats.lexicalAudit.seen.accuracy,
			bowUnseenAccuracy: corpus.stats.lexicalAudit.unseen.accuracy,
			caveats: [],
		},
	}

	const metricDiffs: string[] = []
	for (const [conditionName, condition] of collectSymmetryConditionEntries(draftReport)) {
		metricDiffs.push(
			...verifySymmetryConditionSplits(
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
			...verifySymmetryConditionSplits(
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

	const allCases = [
		...corpus.trainRows,
		...corpus.anchorRows,
		...corpus.seenRows,
		...corpus.unseenRows,
	]
	const reasonMismatchCount = { total: 0 }
	for (const row of allCases) {
		const expected = evaluateExtractionConclusion(row.domain, row.subject, reason, definitions)
		if (!row.isAbstain && row.expectedConclusion !== expected) {
			reasonMismatchCount.total += 1
		}
	}

	const abstainAudit = auditSymmetryAdmittedAbstainNulls(collectSymmetryReportTraces(draftReport))
	const cueAudit = corpus.stats.cueAudit
	const checks: Record<string, boolean> = {
		pageErrorsZero: pageErrors.length === 0,
		provenanceAllValid:
			corpus.stats.provenancePassed === corpus.stats.provenanceTotal &&
			corpus.stats.provenanceTotal === 534,
		hostedMarkersZero: corpus.stats.hostedMarkerCount === 0,
		overlapSeenZero:
			corpus.stats.trainSeenOverlap.exactCollisions === 0 &&
			corpus.stats.trainSeenOverlap.thirteenWordCollisions === 0 &&
			corpus.stats.trainSeenOverlap.eightWordCollisions === 0,
		overlapUnseenZero:
			corpus.stats.trainUnseenOverlap.exactCollisions === 0 &&
			corpus.stats.trainUnseenOverlap.thirteenWordCollisions === 0 &&
			corpus.stats.trainUnseenOverlap.eightWordCollisions === 0,
		bowSymmetricSeenWithinGate:
			corpus.stats.lexicalAudit.seen.accuracy <= SYMMETRY_MAX_BOW_ACCURACY,
		bowSymmetricUnseenWithinGate:
			corpus.stats.lexicalAudit.unseen.accuracy <= SYMMETRY_MAX_BOW_ACCURACY,
		cueInvariantsHold:
			cueAudit.matchedWithMorningAndAfternoon === cueAudit.matchedTotal &&
			cueAudit.matchedConflictOrSupersedeCues === 0 &&
			cueAudit.dualWithDocLabelsAndBothPhrase === cueAudit.dualTotal &&
			cueAudit.dualSupersedingVerbs === 0 &&
			cueAudit.revisedNormalPolarityInversions === 0 &&
			cueAudit.revisedAbstainWithConflictCue === cueAudit.revisedAbstainTotal &&
			cueAudit.cleanWithConflictOrSupersedeCue === 0,
		evidenceControlFullReject:
			evidenceControls.ungroundedRejectedCount === 10 &&
			evidenceControls.nonNullAbstainRejectedCount === 10 &&
			evidenceControls.validAdmittedCount === 10,
		thinkAdapterStrictAdmittedSeen:
			thinkAdapter.seen.admittedCount / thinkAdapter.seen.count >= 0.9,
		thinkAdapterStrictAdmittedUnseen:
			thinkAdapter.unseen.admittedCount / thinkAdapter.unseen.count >= 0.9,
		thinkAdapterTruncatedZero:
			thinkAdapter.seen.truncatedCount === 0 && thinkAdapter.unseen.truncatedCount === 0,
		thinkAdapterNaturalCloseSeen: thinkAdapter.seen.thinkSummary.naturalCloseRate >= 0.9,
		thinkAdapterNaturalCloseUnseen: thinkAdapter.unseen.thinkSummary.naturalCloseRate >= 0.9,
		adapterSizeWithinLimit:
			directMeta.bytes <= 16 * 1024 * 1024 &&
			thinkMeta.bytes <= 16 * 1024 * 1024 &&
			shuffledMeta.bytes <= 16 * 1024 * 1024,
		trainingTelemetryComplete:
			directMeta.training.meanStepMs !== null &&
			directMeta.training.meanAccumulateMs !== null &&
			thinkMeta.training.meanStepMs !== null &&
			thinkMeta.training.meanAccumulateMs !== null &&
			shuffledMeta.training.meanStepMs !== null &&
			shuffledMeta.training.meanAccumulateMs !== null,
		selfAuditZeroDiffs:
			metricDiffs.length === 0 &&
			reasonMismatchCount.total === 0 &&
			abstainAudit.violations.length === 0,
	}

	const failedChecks = Object.entries(checks)
		.filter(([, ok]) => !ok)
		.map(([name]) => name)

	const finalReport: SymmetryStudyReport = {
		...draftReport,
		ruling: {
			verdict: failedChecks.length === 0 ? 'GO' : 'FAIL',
			checks,
			failedChecks,
		},
		audit: {
			ruling: failedChecks.length === 0 ? 'STANDS' : 'FAIL',
			metricDiscrepancies: metricDiffs.length,
			reasonMismatches: reasonMismatchCount.total,
			admittedAbstainCount: abstainAudit.admittedAbstainCount,
			admittedAbstainViolations: abstainAudit.violations.length,
			bowSeenAccuracy: corpus.stats.lexicalAudit.seen.accuracy,
			bowUnseenAccuracy: corpus.stats.lexicalAudit.unseen.accuracy,
			caveats:
				v2DirectAdapter === undefined
					? [
							'tmp/studies/extraction/direct.gguf was absent; evaluated 7 conditions without v2DirectAdapter.',
						]
					: [],
		},
	}

	const serialized = `${JSON.stringify(finalReport, null, '\t')}\n`
	const markers = findStudyHostedMarkers(serialized)
	if (markers.length > 0) {
		throw new Error(`Hosted markers detected in results.json: ${markers.join(', ')}`)
	}
	writeFileSync(join(studyDirectory, 'results.json'), serialized)
	return finalReport
}

/** Verifies `studies/symmetry/corpus.json` and `studies/symmetry/results.json` offline without GPU. */
export async function verifySymmetryStudyOffline(
	studyDirectory: string,
): Promise<SymmetryVerifySummary> {
	const corpusRawText = readFileSync(join(studyDirectory, 'corpus.json'), 'utf8')
	const reportRawText = readFileSync(join(studyDirectory, 'results.json'), 'utf8')
	if (findStudyHostedMarkers(corpusRawText).length > 0) {
		throw new Error('Hosted markers detected in studies/symmetry/corpus.json.')
	}
	if (findStudyHostedMarkers(reportRawText).length > 0) {
		throw new Error('Hosted markers detected in studies/symmetry/results.json.')
	}

	const corpus = readSymmetryCorpusBundle(studyDirectory)
	const report = readSymmetryStudyReport(studyDirectory)
	const allCases: readonly SymmetryCase[] = [
		...corpus.trainRows,
		...corpus.anchorRows,
		...corpus.seenRows,
		...corpus.unseenRows,
	]
	for (const row of allCases) {
		checkRowProvenance(row.provenance)
	}

	const { reason, definitions } = createSymmetryReasonBundle()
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
		throw new Error('Train/eval n-gram overlap detected in studies/symmetry/corpus.json.')
	}

	const lexical = evaluateSymmetryLexicalAudit(corpus.trainRows, corpus.seenRows, corpus.unseenRows)
	if (!lexical.gatePassed) {
		throw new Error(
			`BoW lexical audit gate failed: seen=${lexical.seen.accuracy}, unseen=${lexical.unseen.accuracy}`,
		)
	}

	const metricDiffs: string[] = []
	for (const [conditionName, condition] of collectSymmetryConditionEntries(report)) {
		metricDiffs.push(
			...verifySymmetryConditionSplits(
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
			...verifySymmetryConditionSplits(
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
		throw new Error(`Symmetry study metric mismatches: ${metricDiffs.join('; ')}`)
	}

	const abstainAudit = auditSymmetryAdmittedAbstainNulls(collectSymmetryReportTraces(report))
	if (abstainAudit.violations.length > 0) {
		throw new Error(`Abstain non-null violations: ${abstainAudit.violations.join('; ')}`)
	}

	const evidenceControls = await executeSymmetryEvidenceControls([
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
		bowSeenAccuracy: lexical.seen.accuracy,
		bowUnseenAccuracy: lexical.unseen.accuracy,
		metricDiffs,
		evidenceControls,
	}
}

/** Reads an optional flag value from command-line arguments. */
export function readSymmetryFlag(args: readonly string[], flag: string): string | undefined {
	const idx = args.indexOf(flag)
	return idx >= 0 ? args[idx + 1] : undefined
}

/** Runs the repeatable `studies/symmetry/` command (`--phase corpus|train|eval|run|verify`). */
export async function executeSymmetryCommand(args: readonly string[]): Promise<void> {
	const phase = readSymmetryFlag(args, '--phase') ?? 'verify'
	const studyDirectory = dirname(fileURLToPath(import.meta.url))
	if (phase === 'verify') {
		const summary = await verifySymmetryStudyOffline(studyDirectory)
		console.log(JSON.stringify({ phase: 'verify', ...summary }, null, 2))
		return
	}

	const modelPath = resolveOllamaQwen35Path()
	const adapterDirectory = join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp/studies/symmetry')
	mkdirSync(adapterDirectory, { recursive: true })
	const v2Candidate = join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp/studies/extraction/direct.gguf')
	const v2AdapterPath = existsSync(v2Candidate) ? v2Candidate : undefined

	const session = await openSymmetryBrowserSession(modelPath, adapterDirectory, v2AdapterPath)
	try {
		if (phase === 'corpus') {
			const bundle = await executeSymmetryCorpusStage(session, studyDirectory)
			console.log(
				JSON.stringify(
					{
						phase: 'corpus',
						rows:
							bundle.trainRows.length +
							bundle.anchorRows.length +
							bundle.seenRows.length +
							bundle.unseenRows.length,
						lexicalAudit: bundle.stats.lexicalAudit,
						yieldByCue: bundle.stats.yieldByCue,
					},
					null,
					2,
				),
			)
			return
		}
		if (phase === 'train') {
			const corpus = readSymmetryCorpusBundle(studyDirectory)
			const adapterArg = readSymmetryFlag(args, '--adapter')
			if (adapterArg !== undefined) {
				if (adapterArg !== 'direct' && adapterArg !== 'think' && adapterArg !== 'shuffledThink') {
					throw new Error(
						`Unknown --adapter ${JSON.stringify(adapterArg)}; pass direct, think, or shuffledThink.`,
					)
				}
				const trained = await executeSymmetryTrainSingle(
					session,
					corpus,
					adapterDirectory,
					adapterArg,
				)
				console.log(JSON.stringify({ phase: 'train', adapter: adapterArg, trained }, null, 2))
				return
			}
			const trained = await executeSymmetryTrainStage(session, corpus, adapterDirectory)
			console.log(JSON.stringify({ phase: 'train', trained }, null, 2))
			return
		}
		if (phase === 'eval') {
			const corpus = readSymmetryCorpusBundle(studyDirectory)
			const chunkArg = readSymmetryFlag(args, '--chunk') ?? 'all'
			if (chunkArg !== '1' && chunkArg !== '2' && chunkArg !== '3' && chunkArg !== 'all') {
				throw new Error(`Unknown --chunk ${JSON.stringify(chunkArg)}; pass 1, 2, 3, or all.`)
			}
			const output = await executeSymmetryEvalChunk(
				session,
				studyDirectory,
				corpus,
				modelPath,
				adapterDirectory,
				v2AdapterPath,
				chunkArg,
			)
			if (isSymmetryStudyReport(output)) {
				console.log(
					JSON.stringify(
						{
							phase: 'eval',
							chunk: chunkArg,
							verdict: output.ruling.verdict,
							failedChecks: output.ruling.failedChecks,
							audit: output.audit,
						},
						null,
						2,
					),
				)
			} else {
				console.log(
					JSON.stringify(
						{
							phase: 'eval',
							chunk: chunkArg,
							evaluatedConditions: Object.keys(output),
						},
						null,
						2,
					),
				)
			}
			return
		}
		if (phase === 'run') {
			const corpus = await executeSymmetryCorpusStage(session, studyDirectory)
			await executeSymmetryTrainStage(session, corpus, adapterDirectory)
			const report = await executeSymmetryEvalChunk(
				session,
				studyDirectory,
				corpus,
				modelPath,
				adapterDirectory,
				v2AdapterPath,
				'all',
			)
			if (isSymmetryStudyReport(report)) {
				console.log(
					JSON.stringify(
						{
							phase: 'run',
							verdict: report.ruling.verdict,
							failedChecks: report.ruling.failedChecks,
							audit: report.audit,
						},
						null,
						2,
					),
				)
			}
			return
		}
		throw new Error(
			`Unknown symmetry study phase ${JSON.stringify(phase)}; pass --phase corpus, train, eval, run, or verify.`,
		)
	} finally {
		await session.close()
	}
}

const isEntryPoint =
	process.argv[1] !== undefined &&
	existsSync(process.argv[1]) &&
	resolve(process.argv[1]) === fileURLToPath(import.meta.url)

if (isEntryPoint) {
	await executeSymmetryCommand(process.argv.slice(2))
}
