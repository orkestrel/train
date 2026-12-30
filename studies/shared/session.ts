import type { Browser, Page } from 'playwright'
import type { ViteDevServer } from 'vite'
import type { StudyWebGpuSession, StudyWebGpuSessionOptions } from './types.ts'
import {
	isNonEmptyString,
	isRecord,
	isString,
	optionalGroupOption,
	requiredOption,
	resolveOptionFields,
} from '@orkestrel/contract'
import { InferError } from '@orkestrel/infer'
import { createFileCheckpointStore } from '@orkestrel/train/server'
import { createReadStream, statSync } from 'node:fs'
import { createServer as createHttpServer } from 'node:http'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { createServer as createViteServer } from 'vite'
import { resolveBrowser, resolvePinnedBrowser } from '../../configs/browsers.ts'
import { resolveOllamaQwen35Path, resolveOllamaSmolLM2Path } from '../../tests/setupModels.ts'
import { TRAIN_WORKSPACE_ROOT } from '../../tests/setupServer.ts'
import { STUDY_GPU_BROWSER_HTML, STUDY_HTTP_CHECKPOINT_MAX_BODY_BYTES } from './constants.ts'
import { handleStudyHTTPCheckpointRequest } from './handlers.ts'
import {
	buildStudyModelUrl,
	dispatchStudySharedGpu,
	encodeStudyBase64,
	parseStudyWebGpuCalibrateHeadResult,
	parseStudyWebGpuEmbedOutcome,
	parseStudyWebGpuFinetuneResult,
	parseStudyWebGpuGenerateOutcome,
	parseStudyWebGpuJudgeOutcome,
	parseStudyWebGpuScorePairsOutcome,
	parseStudyWebGpuTrainHeadResult,
	readStudyRequestPathname,
	sampleNvidiaVramMiB,
	sendStudyTextResponse,
} from './helpers.ts'

/**
 * Opens a headless Chromium WebGPU study session hosting local `SmolLM2-135M` and `Qwen3.5-0.8B`
 * GGUF models with `Finetuner`, `InferJudge(readout: true)`, `generate`, and `embed` endpoints.
 */
export async function openStudyWebGpuSession(
	options?: StudyWebGpuSessionOptions,
): Promise<StudyWebGpuSession> {
	const resolved =
		options === undefined
			? { checkpoint: undefined }
			: resolveOptionFields(
					options,
					{
						checkpoint: optionalGroupOption({
							directory: requiredOption(isNonEmptyString),
						}),
					},
					{ door: 'openStudyWebGpuSession' },
				)
	const checkpointDirectory = resolved.checkpoint?.directory
	const checkpointStore =
		checkpointDirectory !== undefined
			? createFileCheckpointStore({ directory: checkpointDirectory })
			: undefined
	const files: Readonly<Record<string, string>> = {
		'/smollm2.gguf': resolveOllamaSmolLM2Path(),
		'/qwen35.gguf': resolveOllamaQwen35Path(),
	}
	const fileServer = createHttpServer((req, res) => {
		const pathname = readStudyRequestPathname(req.url)
		const filePath = Object.hasOwn(files, pathname) ? files[pathname] : undefined
		if (filePath === undefined) {
			sendStudyTextResponse(req, res, 404, 'not found')
			return
		}
		const size = statSync(filePath).size
		res.writeHead(200, {
			'content-type': 'application/octet-stream',
			'content-length': size,
			'access-control-allow-origin': '*',
		})
		const stream = createReadStream(filePath)
		stream.on('error', (error) => {
			if (!res.headersSent) {
				sendStudyTextResponse(req, res, 500, error.message, true)
			} else {
				res.destroy(error)
			}
		})
		stream.pipe(res)
	})
	const opened: {
		fileServer?: ReturnType<typeof createHttpServer>
		vite?: ViteDevServer
		browser?: Browser
		page?: Page
	} = {}
	try {
		await new Promise<void>((resolveReady, rejectReady) => {
			fileServer.once('error', rejectReady)
			fileServer.listen(0, '127.0.0.1', () => {
				fileServer.off('error', rejectReady)
				resolveReady()
			})
		})
		opened.fileServer = fileServer
		const address = fileServer.address()
		if (address === null || typeof address === 'string') {
			throw new Error('Failed to bind local GGUF file server.')
		}
		const fileOrigin = `http://127.0.0.1:${address.port}`
		const vite: ViteDevServer = await createViteServer({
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
							handleStudyHTTPCheckpointRequest(
								req,
								res,
								checkpointStore,
								STUDY_HTTP_CHECKPOINT_MAX_BODY_BYTES,
							).then(
								(handled) => {
									if (!handled) next()
								},
								(error) => {
									sendStudyTextResponse(
										req,
										res,
										500,
										error instanceof Error ? error.message : String(error),
										true,
									)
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
		opened.vite = vite
		const viteOrigin = (vite.resolvedUrls?.local[0] ?? '').replace(/\/$/u, '')
		const launchOpts = resolveBrowser(resolvePinnedBrowser(), process.platform, process.env)
		const browser: Browser = await chromium.launch({
			headless: true,
			...(launchOpts.launchOptions ?? {}),
			args: ['--force_high_performance_gpu'],
		})
		opened.browser = browser
		const page: Page = await browser.newPage()
		opened.page = page
		page.on('pageerror', (error) => {
			console.error('[study-shared:pageerror]', error.message)
		})
		await page.goto(`${viteOrigin}/`, { waitUntil: 'load' })
		await page.waitForFunction('globalThis.studySharedGpuReady === true', undefined, {
			timeout: 60_000,
		})

		return {
			finetune: async (req) => {
				if (req.checkpoint !== undefined && checkpointStore === undefined) {
					throw new InferError(
						'Checkpoint persistence requires opening the session with checkpoint.directory.',
						{ code: 'ARGUMENT' },
					)
				}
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
							...(req.checkpoint === undefined ? {} : { checkpoint: req.checkpoint }),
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
				if (opened.page !== undefined) {
					await dispatchStudySharedGpu(opened.page, { op: 'clear' }).catch(() => undefined)
				}
				if (opened.browser !== undefined) {
					await opened.browser.close().catch(() => undefined)
				}
				if (opened.vite !== undefined) {
					await opened.vite.close().catch(() => undefined)
				}
				if (opened.fileServer !== undefined && opened.fileServer.listening) {
					await new Promise<void>((resolveClosed) =>
						opened.fileServer?.close(() => resolveClosed()),
					)
				}
			},
		}
	} catch (error) {
		if (opened.page !== undefined) {
			await dispatchStudySharedGpu(opened.page, { op: 'clear' }).catch(() => undefined)
		}
		if (opened.browser !== undefined) {
			await opened.browser.close().catch(() => undefined)
		}
		if (opened.vite !== undefined) {
			await opened.vite.close().catch(() => undefined)
		}
		if (opened.fileServer !== undefined && opened.fileServer.listening) {
			await new Promise<void>((resolveClosed) => opened.fileServer?.close(() => resolveClosed()))
		}
		throw error
	}
}
