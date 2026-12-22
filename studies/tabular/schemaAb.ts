import type { ByteSourceInterface } from '@orkestrel/infer'
import type { IncomingMessage, ServerResponse } from 'node:http'
import type { Browser, Page } from 'playwright'
import type { ViteDevServer } from 'vite'
import type { StudyWebGpuGenerateEntry } from '../shared/types.ts'
import type {
	SchemaArm,
	SchemaComparison,
	SchemaConsistency,
	SchemaFamily,
	SchemaOrder,
	SchemaPrompt,
	SchemaReading,
	SchemaVerdict,
} from './schemaAbCases.ts'
import type { TabularGrade } from './types.ts'
import { isFiniteNumber, isRecord, isString } from '@orkestrel/contract'
import {
	createQwen35Format,
	createTokenizer,
	encodeProviderPrompt,
	InferError,
	readGGUF,
} from '@orkestrel/infer'
import { createFileSource, createRangeHandler } from '@orkestrel/infer/server'
import { existsSync, rmSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { pipeline } from 'node:stream/promises'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { chromium } from 'playwright'
import { createServer } from 'vite'
import { resolveBrowser, resolvePinnedBrowser } from '../../configs/browsers.ts'
import {
	appendStudyEvaluationProgress,
	parseStudyWebGpuGenerateEntry,
	readStudyEvaluationProgress,
	writeStudyFileAtomic,
} from '../shared/helpers.ts'
import { isStudySha256 } from '../shared/validators.ts'
import {
	buildSchemaCases,
	buildSchemaExamples,
	buildSchemaPrompts,
	compareSchemaReadings,
	computeSchemaConsistency,
	computeSchemaDigest,
	deriveSchemaVerdict,
	gradeSchemaText,
	scanSchemaSuite,
	SCHEMA_ARMS,
	SCHEMA_FAMILIES,
	SCHEMA_ORDERS,
} from './schemaAbCases.ts'

/** Names the schema of the A/B report. */
export const SCHEMA_AB_REPORT = 'orkestrel.g5-schema-ab/v1'

/** Resolves the workspace root. */
export const SCHEMA_AB_ROOT = resolve(fileURLToPath(new URL('../..', import.meta.url)))

/** Resolves the unadapted `Qwen3.5-4B` base of the sibling `infer` checkout. */
export const SCHEMA_AB_MODEL = resolve(SCHEMA_AB_ROOT, '../infer/tmp/ref/qwen35-4b/model.gguf')

/** Resolves the report file of the evaluation ledger. */
export const SCHEMA_AB_OUTPUT = resolve(
	SCHEMA_AB_ROOT,
	'../../OrkestrelData/docs/v31-g5-schema-ab-report.json',
)

/** Resolves the folder of the resumable completion logs. */
export const SCHEMA_AB_PROGRESS = join(SCHEMA_AB_ROOT, 'tmp/studies/tabular')

/** Fixes the most tokens one completion can draw, in both arms. */
export const SCHEMA_AB_CAP = 320

/** Fixes the seconds after which no further completion starts, below the 600 s cap of a solo device ticket. */
export const SCHEMA_AB_DEADLINE = 510

/** Names the route that serves the model file by byte range. */
export const SCHEMA_AB_ROUTE = '/schema-ab/model.gguf'

/** Holds the page that owns the WebGPU backbone. It binds no adapter and no section patch. */
export const SCHEMA_AB_HTML = `<!doctype html><html><body><script type="module">
import {
	createBackbone,
	createGraphicsForward,
	createHTTPSource,
	createSerialExecutor,
} from '@orkestrel/infer'

const loaded = new Map()

globalThis.schemaAb = {
	async load({ route, limit }) {
		const source = await createHTTPSource(new URL(route, globalThis.location.href))
		const backbone = await createBackbone(source, {
			executor: createSerialExecutor(),
			forward: (options, signal) =>
				createGraphicsForward(
					{ ...options, request: { powerPreference: 'high-performance' } },
					signal,
				),
			strict: false,
			limit,
			prefixes: 2,
		})
		loaded.set('backbone', backbone)
		return {
			digest: backbone.digest,
			adapted: backbone.adapter !== undefined || backbone.patch !== undefined,
		}
	},
	async generate({ id, ids, prefix, cap }) {
		const backbone = loaded.get('backbone')
		const started = performance.now()
		const drawn = []
		for await (const token of backbone.generate(ids, { limit: cap, prefix })) drawn.push(token)
		return {
			id,
			text: backbone.tokenizer.decode(drawn),
			tokens: drawn.length,
			ms: Math.round(performance.now() - started),
		}
	},
	async destroy() {
		const backbone = loaded.get('backbone')
		loaded.clear()
		await backbone?.destroy()
	},
}
globalThis.schemaAbReady = true
</script></body></html>`

/** Configures one run of the A/B. */
export interface SchemaAbOptions {
	readonly model: string
	readonly output: string
	readonly deadline: number
	readonly fresh: boolean
}

/** Holds one encoded conversation. `prefix` counts the leading tokens its whole arm shares. */
export interface SchemaRequest {
	readonly prompt: SchemaPrompt
	readonly ids: readonly number[]
	readonly prefix: number
}

/** Holds the completions a run ended with, and the base they came from. */
export interface SchemaRun {
	readonly digest: string
	readonly entries: ReadonlyMap<string, StudyWebGpuGenerateEntry>
}

/** Holds one row of the report. */
export interface SchemaAbRow {
	readonly id: string
	readonly family: SchemaFamily
	readonly order: SchemaOrder
	readonly arm: SchemaArm
	readonly question: string
	readonly gold: string
	readonly text: string
	readonly tokens: number
	readonly grade: TabularGrade
}

/** Holds the A/B report. */
export interface SchemaAbReport extends SchemaVerdict {
	readonly schema: typeof SCHEMA_AB_REPORT
	readonly generatedAt: string
	readonly model: { readonly path: string; readonly bytes: number; readonly digest: string }
	readonly synthetic: true
	readonly unadaptedBase: true
	readonly decode: {
		readonly strategy: 'greedy'
		readonly cap: number
		readonly limit: number
		readonly examples: number
	}
	readonly suite: {
		readonly digest: string
		readonly cases: number
		readonly pairs: number
		readonly prompts: number
	}
	readonly overall: SchemaComparison
	readonly orders: Readonly<Partial<Record<SchemaOrder, SchemaComparison>>>
	readonly families: Readonly<Partial<Record<SchemaFamily, SchemaComparison>>>
	readonly consistency: Readonly<Record<SchemaArm, SchemaConsistency>>
	readonly elapsed: { readonly generationMs: number; readonly sessionMs: number }
	readonly rows: readonly SchemaAbRow[]
}

/** Computes the count of leading tokens that every sequence shares, short of the end of the shortest. */
export function computeSchemaPrefix(sequences: ReadonlyArray<readonly number[]>): number {
	const [first = []] = sequences
	const shortest = sequences.reduce((least, ids) => Math.min(least, ids.length), first.length)
	const split = first.findIndex((token, index) => sequences.some((ids) => ids[index] !== token))
	return Math.max(0, Math.min(split === -1 ? shortest : split, shortest - 1))
}

/** Encodes every conversation with the tokenizer of the base, with reasoning off in both arms. */
export async function encodeSchemaPrompts(
	source: ByteSourceInterface,
	prompts: readonly SchemaPrompt[],
): Promise<readonly SchemaRequest[]> {
	const header = await readGGUF(source)
	const tokenizer = createTokenizer(header.metadata)
	const format = createQwen35Format()
	const encoded = prompts.map((prompt) => ({
		prompt,
		ids: encodeProviderPrompt(tokenizer, format.render(prompt.messages, { think: false })),
	}))
	return SCHEMA_ARMS.flatMap((arm) => {
		const own = encoded.filter((entry) => entry.prompt.arm === arm)
		const prefix = computeSchemaPrefix(own.map((entry) => entry.ids))
		return own.map((entry) => ({ ...entry, prefix }))
	})
}

/** Serves one byte range of the model file. */
export async function serveSchemaModel(
	handler: (request: Request) => Promise<Response>,
	req: IncomingMessage,
	res: ServerResponse,
): Promise<void> {
	const { range } = req.headers
	const response = await handler(
		new Request(`http://127.0.0.1${SCHEMA_AB_ROUTE}`, {
			method: req.method ?? 'GET',
			headers: range === undefined ? {} : { range },
		}),
	)
	res.writeHead(response.status, Object.fromEntries(response.headers))
	if (response.body === null) {
		res.end()
		return
	}
	await pipeline(response.body, res)
}

/** Starts the loopback server that serves the page, its modules, and the model file. */
export async function startSchemaServer(source: ByteSourceInterface): Promise<ViteDevServer> {
	const handler = createRangeHandler({ source })
	const vite = await createServer({
		configFile: false,
		root: SCHEMA_AB_ROOT,
		optimizeDeps: { noDiscovery: true },
		publicDir: false,
		cacheDir: join(SCHEMA_AB_ROOT, 'tmp/harness-vite'),
		logLevel: 'error',
		plugins: [
			{
				name: 'schema-ab-page',
				configureServer(server) {
					server.middlewares.use((req, res, next) => {
						if (req.url === SCHEMA_AB_ROUTE) {
							serveSchemaModel(handler, req, res).catch(next)
							return
						}
						if (req.url === '/') {
							server.transformIndexHtml(req.url, SCHEMA_AB_HTML).then((html) => {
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
			fs: { allow: [SCHEMA_AB_ROOT] },
			hmr: false,
			watch: null,
		},
	})
	await vite.listen()
	return vite
}

/** Opens the page and waits until its bridge is ready. */
export async function openSchemaPage(browser: Browser, vite: ViteDevServer): Promise<Page> {
	const page = await browser.newPage()
	page.on('pageerror', (error) => {
		console.error('[schema-ab:page]', error.message)
	})
	page.on('console', (message) => {
		if (message.type() === 'error') console.error('[schema-ab:console]', message.text())
	})
	await page.goto(vite.resolvedUrls?.local[0] ?? '', { waitUntil: 'load' })
	await page.waitForFunction('globalThis.schemaAbReady === true', undefined, { timeout: 60_000 })
	return page
}

/** Calls one method of the page bridge. */
export function dispatchSchemaPage(
	page: Page,
	method: 'load' | 'generate' | 'destroy',
	payload: Readonly<Record<string, unknown>>,
): Promise<unknown> {
	return page.evaluate(
		(call) => {
			const bridge: unknown = Reflect.get(globalThis, 'schemaAb')
			const member: unknown =
				typeof bridge === 'object' && bridge !== null ? Reflect.get(bridge, call.method) : undefined
			if (typeof member !== 'function') throw new Error(`Missing schemaAb.${call.method}.`)
			return Reflect.apply(member, bridge, [call.payload])
		},
		{ method, payload },
	)
}

/**
 * Loads the base on the page and completes every conversation the progress log does not hold.
 *
 * @remarks
 * Each completion is logged before the next one starts, and none starts after `deadline` milliseconds
 * on the `performance.now` clock. The log is named for the base and the suite, so it never mixes runs.
 *
 * @throws {InferError} Thrown with code `BINDING` when the page reports an adapter or no digest
 */
export async function completeSchemaRequests(
	page: Page,
	requests: readonly SchemaRequest[],
	limit: number,
	deadline: number,
	options: SchemaAbOptions,
): Promise<SchemaRun> {
	const base = await dispatchSchemaPage(page, 'load', { route: SCHEMA_AB_ROUTE, limit })
	if (!isRecord(base) || !isStudySha256(base['digest']) || base['adapted'] !== false) {
		throw new InferError('The page did not load an unadapted base.', { code: 'BINDING' })
	}
	const { digest } = base
	const suite = computeSchemaDigest(
		requests.map(({ prompt }) => prompt),
		SCHEMA_AB_CAP,
	)
	const path = join(
		SCHEMA_AB_PROGRESS,
		`schema-ab-${digest.slice(0, 16)}-${suite.slice(0, 16)}.ndjson`,
	)
	if (options.fresh) rmSync(path, { force: true })
	const held = readStudyEvaluationProgress(path)
	const remaining = requests.filter(({ prompt }) => !held.has(prompt.id))
	console.log(`[schema-ab] base ${digest}, ${held.size} held, ${remaining.length} to complete`)
	for (const [index, { prompt, ids, prefix }] of remaining.entries()) {
		if (performance.now() >= deadline) break
		const entry = parseStudyWebGpuGenerateEntry(
			await dispatchSchemaPage(page, 'generate', {
				id: prompt.id,
				ids,
				prefix,
				cap: SCHEMA_AB_CAP,
			}),
		)
		appendStudyEvaluationProgress(path, [entry])
		console.log(
			`[schema-ab] ${index + 1}/${remaining.length} ${entry.id} ${gradeSchemaText(prompt, entry.text).outcome} ${entry.tokens} tokens ${entry.ms} ms`,
		)
	}
	return { digest, entries: readStudyEvaluationProgress(path) }
}

/** Runs the conversations in headless Chromium, and releases the backbone, browser, and server at every exit. */
export async function runSchemaRequests(
	source: ByteSourceInterface,
	requests: readonly SchemaRequest[],
	limit: number,
	deadline: number,
	options: SchemaAbOptions,
): Promise<SchemaRun> {
	const vite = await startSchemaServer(source)
	try {
		const launch = resolveBrowser(resolvePinnedBrowser(), process.platform, process.env)
		const browser = await chromium.launch({
			headless: true,
			...(launch.launchOptions ?? {}),
			args: ['--force_high_performance_gpu'],
		})
		try {
			const page = await openSchemaPage(browser, vite)
			try {
				return await completeSchemaRequests(page, requests, limit, deadline, options)
			} finally {
				await dispatchSchemaPage(page, 'destroy', {}).catch((error: unknown) => {
					console.error('[schema-ab] the backbone did not release cleanly:', error)
				})
			}
		} finally {
			await browser.close()
		}
	} finally {
		await vite.close()
	}
}

/** Builds the report of a complete run. */
export function buildSchemaReport(
	readings: readonly SchemaReading[],
	run: SchemaRun,
	facts: Pick<SchemaAbReport, 'model' | 'decode' | 'elapsed'>,
): SchemaAbReport {
	const overall = compareSchemaReadings(readings)
	const prompts = readings.map(({ prompt }) => prompt)
	return {
		schema: SCHEMA_AB_REPORT,
		generatedAt: new Date().toISOString(),
		model: { ...facts.model, digest: run.digest },
		synthetic: true,
		unadaptedBase: true,
		decode: facts.decode,
		...deriveSchemaVerdict(overall),
		suite: {
			digest: computeSchemaDigest(prompts, facts.decode.cap),
			cases: new Set(prompts.map((prompt) => prompt.case.id)).size,
			pairs: overall.pairs,
			prompts: prompts.length,
		},
		overall,
		orders: Object.fromEntries(
			SCHEMA_ORDERS.map((order) => [
				order,
				compareSchemaReadings(readings.filter(({ prompt }) => prompt.order === order)),
			]),
		),
		families: Object.fromEntries(
			SCHEMA_FAMILIES.map((family) => [
				family,
				compareSchemaReadings(readings.filter(({ prompt }) => prompt.case.family === family)),
			]),
		),
		consistency: {
			positional: computeSchemaConsistency(readings, 'positional'),
			roles: computeSchemaConsistency(readings, 'roles'),
		},
		elapsed: facts.elapsed,
		rows: readings.map(({ prompt, text, tokens, grade }) => ({
			id: prompt.id,
			family: prompt.case.family,
			order: prompt.order,
			arm: prompt.arm,
			question: prompt.case.items[prompt.order].question,
			gold: prompt.case.gold.value,
			text,
			tokens,
			grade,
		})),
	}
}

/** Collects the graded readings of the conversations a run completed. */
export function collectSchemaReadings(
	prompts: readonly SchemaPrompt[],
	entries: SchemaRun['entries'],
): readonly SchemaReading[] {
	return prompts.flatMap((prompt) => {
		const entry = entries.get(prompt.id)
		if (entry === undefined) return []
		const { text, tokens } = entry
		const grade = gradeSchemaText(prompt, text)
		return [{ prompt, text, tokens, truncated: tokens >= SCHEMA_AB_CAP, grade }]
	})
}

/**
 * Builds the checked conversations of the suite.
 *
 * @throws {InferError} Thrown with code `ARGUMENT` when a case cannot measure what it claims to
 */
export function buildCheckedPrompts(): readonly SchemaPrompt[] {
	const cases = buildSchemaCases()
	const examples = buildSchemaExamples()
	const faults = scanSchemaSuite([...cases, ...examples.map((example) => example.case)])
	if (faults.length > 0) {
		throw new InferError(`The suite is unsound:\n${faults.join('\n')}`, { code: 'ARGUMENT' })
	}
	return buildSchemaPrompts(cases, examples)
}

/**
 * Executes the A/B and writes its report, or returns `undefined` when the deadline came first.
 *
 * @throws {InferError} Thrown with code `SOURCE` when the model file cannot be read
 */
export async function executeSchemaAb(
	options: SchemaAbOptions,
): Promise<SchemaAbReport | undefined> {
	const started = performance.now()
	const prompts = buildCheckedPrompts()
	const source = await createFileSource(options.model)
	const requests = await encodeSchemaPrompts(source, prompts)
	const longest = requests.reduce((most, { ids }) => Math.max(most, ids.length), 0)
	const limit = longest + SCHEMA_AB_CAP + 1
	console.log(`[schema-ab] ${prompts.length} prompts, longest ${longest} tokens, limit ${limit}`)
	const run = await runSchemaRequests(
		source,
		requests,
		limit,
		started + options.deadline * 1_000,
		options,
	)
	const readings = collectSchemaReadings(prompts, run.entries)
	if (readings.length < prompts.length) {
		console.log(
			`[schema-ab] INCOMPLETE: ${readings.length}/${prompts.length} completions are logged. Run the same command again to resume.`,
		)
		return undefined
	}
	const report = buildSchemaReport(readings, run, {
		model: { path: options.model, bytes: source.size, digest: run.digest },
		decode: {
			strategy: 'greedy',
			cap: SCHEMA_AB_CAP,
			limit,
			examples: buildSchemaExamples().length,
		},
		elapsed: {
			generationMs: prompts.reduce((sum, { id }) => sum + (run.entries.get(id)?.ms ?? 0), 0),
			sessionMs: Math.round(performance.now() - started),
		},
	})
	await writeStudyFileAtomic(options.output, `${JSON.stringify(report, null, '\t')}\n`)
	return report
}

/**
 * Executes the command line.
 *
 * @remarks
 * Exits `0` on a pass, `1` when the gate does not pass, and `2` when the deadline left completions to
 * resume. `--check` proves the suite against its gold and swapped programs, and loads no model.
 *
 * @throws {InferError} Thrown with code `ARGUMENT` for a deadline that is not a positive number
 */
export async function executeSchemaCommand(args: readonly string[]): Promise<void> {
	const { values } = parseArgs({
		args: [...args],
		options: {
			model: { type: 'string', default: SCHEMA_AB_MODEL },
			output: { type: 'string', default: SCHEMA_AB_OUTPUT },
			deadline: { type: 'string', default: String(SCHEMA_AB_DEADLINE) },
			fresh: { type: 'boolean', default: false },
			check: { type: 'boolean', default: false },
		},
	})
	const deadline = Number(values.deadline)
	if (!isFiniteNumber(deadline) || deadline <= 0) {
		throw new InferError('Pass --deadline as a positive number of seconds.', { code: 'ARGUMENT' })
	}
	if (values.check) {
		const prompts = buildCheckedPrompts()
		const pairs = prompts.length / SCHEMA_ARMS.length
		console.log(`[schema-ab] the suite is sound: ${prompts.length} prompts in ${pairs} pairs`)
		return
	}
	const report = await executeSchemaAb({
		model: resolve(values.model),
		output: resolve(values.output),
		deadline,
		fresh: values.fresh,
	})
	if (report === undefined) {
		process.exitCode = 2
		return
	}
	const { overall, orders, consistency, passed, recommendation } = report
	console.log(JSON.stringify({ overall, orders, consistency }, null, 2))
	console.log(`${passed ? 'PASS' : 'FAIL'}: ${recommendation}`)
	if (!passed) process.exitCode = 1
}

if (
	isString(process.argv[1]) &&
	existsSync(process.argv[1]) &&
	resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
	await executeSchemaCommand(process.argv.slice(2))
}
