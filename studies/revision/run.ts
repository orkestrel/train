import type { Browser, Page } from 'playwright'
import type { ViteDevServer } from 'vite'
import type {
	RevisionArm,
	RevisionArmSummary,
	RevisionBundle,
	RevisionDocument,
	RevisionExtraction,
	RevisionFinetuneRequest,
	RevisionFinetuneResponse,
	RevisionGold,
	RevisionInferenceRequest,
	RevisionInferenceResponse,
	RevisionInferenceTask,
	RevisionMcNemar,
	RevisionPair,
	RevisionPhase,
	RevisionReport,
	RevisionScore,
	RevisionTrace,
} from './types.ts'
import { isArray, isFiniteNumber, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { scanNumbers } from '@orkestrel/interpret'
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
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'
import { createServer as createViteServer } from 'vite'
import { resolveBrowser, resolvePinnedBrowser } from '../../configs/browsers.ts'
import { resolveOllamaQwen35Path } from '../../tests/setupOllama.ts'
import { createExtractionReasonBundle } from '../extraction/index.ts'
import { STUDY_SHARED_WORKSPACE_ROOT } from '../shared/constants.ts'
import {
	REVISION_BRIDGE_KEY,
	REVISION_BRIDGE_READY_KEY,
	REVISION_BROWSER_HTML,
	REVISION_COMPARISONS,
	REVISION_CONTEXT_LIMIT,
	REVISION_DIRECT_LIMIT,
	REVISION_RELATIONS,
	REVISION_STUDY_VERSION,
	REVISION_THINK_LIMIT,
	REVISION_THINK_TOTAL_LIMIT,
	REVISION_TRAIN_BATCH,
} from './constants.ts'
import { createRevisionStore } from './factories.ts'
import {
	applyHolmCorrection,
	buildRevisionJoinPrompt,
	buildRevisionPrompt,
	computeRevisionMcNemar,
	computeRevisionTraceConsistency,
	computeRevisionTrainSteps,
	executeRevisionPairs,
	replayRevisionEscalation,
	scoreRevisionTrace,
	selectMissingRevisionTasks,
	selectRevisionMarginThreshold,
	summarizeRevisionArm,
} from './helpers.ts'
import { buildRevisionFinetuneRows, buildRevisionSkeletonCorpus } from './seeders.ts'

/** Selects a balanced cross-relation pair subset (`perRelation` per split where available). */
export function selectBalancedRevisionSubset(
	bundle: RevisionBundle,
	perRelationPerSplit: number,
): readonly RevisionPair[] {
	const goldByPair = new Map<string, RevisionGold>(bundle.gold.map((entry) => [entry.pair, entry]))
	const selected: RevisionPair[] = []
	for (const splitPairs of [bundle.seen, bundle.unseen]) {
		const counts = new Map<string, number>()
		for (const relation of REVISION_RELATIONS) counts.set(relation, 0)
		for (const pair of splitPairs) {
			const relation = goldByPair.get(pair.id)?.relation
			if (relation === undefined) continue
			const taken = counts.get(relation) ?? 0
			if (taken < perRelationPerSplit) {
				counts.set(relation, taken + 1)
				selected.push(pair)
			}
		}
	}
	return Object.freeze(selected)
}

/** Validates raw browser bridge inference payloads returned by Playwright `page.evaluate`. */
export function normalizeRevisionInferenceResponse(raw: unknown): RevisionInferenceResponse {
	if (
		!isRecord(raw) ||
		!isString(raw['digest']) ||
		typeof raw['adaptation'] !== 'number' ||
		!isArray(raw['extractions'])
	) {
		throw new Error('Malformed RevisionInferenceResponse received from browser bridge.')
	}
	return {
		digest: raw['digest'],
		adaptation: raw['adaptation'],
		extractions: raw['extractions'].map((entry) => {
			if (!isRecord(entry) || !isString(entry['id']) || !isRecord(entry['result'])) {
				throw new Error('Malformed RevisionExtraction element from browser bridge.')
			}
			const r = entry['result']
			if (
				!isString(r['raw']) ||
				!isRecord(r['margin']) ||
				!isRecord(r['entropy']) ||
				!isRecord(r['thought']) ||
				typeof r['wall'] !== 'number'
			) {
				throw new Error('Malformed RevisionExtractResult payload from browser bridge.')
			}
			const extracted: RevisionExtraction = {
				id: entry['id'],
				result: {
					raw: r['raw'],
					margin: {
						mean: Number(r['margin']['mean']),
						floor: Number(r['margin']['floor']),
						...(typeof r['margin']['abstain'] === 'number'
							? { abstain: r['margin']['abstain'] }
							: {}),
						...(typeof r['margin']['slot'] === 'number' ? { slot: r['margin']['slot'] } : {}),
					},
					entropy: {
						mean: Number(r['entropy']['mean']),
						peak: Number(r['entropy']['peak']),
						...(typeof r['entropy']['abstain'] === 'number'
							? { abstain: r['entropy']['abstain'] }
							: {}),
						...(typeof r['entropy']['slot'] === 'number' ? { slot: r['entropy']['slot'] } : {}),
					},
					thought: {
						tokens: Number(r['thought']['tokens']),
						closed: Boolean(r['thought']['closed']),
						truncated: Boolean(r['thought']['truncated']),
						sample: String(r['thought']['sample'] ?? ''),
					},
					wall: r['wall'],
				},
			}
			return extracted
		}),
	}
}

/** Validates raw browser bridge fine-tuning payloads returned by Playwright `page.evaluate`. */
export function normalizeRevisionFinetuneResponse(raw: unknown): RevisionFinetuneResponse {
	if (
		!isRecord(raw) ||
		!isString(raw['digest']) ||
		!isString(raw['encoded']) ||
		typeof raw['duration'] !== 'number' ||
		!isRecord(raw['loss']) ||
		typeof raw['tokens'] !== 'number'
	) {
		throw new Error('Malformed RevisionFinetuneResponse received from browser bridge.')
	}
	return {
		digest: raw['digest'],
		encoded: raw['encoded'],
		duration: raw['duration'],
		...(typeof raw['cadence'] === 'number' ? { cadence: raw['cadence'] } : {}),
		loss: {
			initial: Number(raw['loss']['initial']),
			final: Number(raw['loss']['final']),
			validation: isArray(raw['loss']['validation']) ? raw['loss']['validation'].map(Number) : [],
		},
		tokens: raw['tokens'],
	}
}

/** Lists supported execution stages for `studies/revision/run.ts` (`--stage <stage>`). */
export const REVISION_RUN_STAGES = new Set([
	'all',
	'train:direct',
	'train:think',
	'train:dual',
	'train:join',
	'train:shuffled',
	'eval:base',
	'eval:baseDirect',
	'eval:baseThink',
	'eval:inPromptJoin',
	'eval:dev',
	'eval:devDirect',
	'eval:devThink',
	'eval:devDualDirect',
	'eval:devDualThink',
	'eval:direct',
	'eval:directAdapter',
	'eval:think',
	'eval:thinkAdapter',
	'eval:shuffledThink',
	'eval:dual',
	'eval:dualDirect',
	'eval:dualThink',
	'eval:join',
	'eval:joinAdapter',
	'report',
])

/** Records one evaluated arm into the report maps and summary table. */
export function recordRevisionArmResult(
	arm: RevisionArm,
	traces: readonly RevisionTrace[],
	goldByPair: ReadonlyMap<string, RevisionGold>,
	tracesByArm: Partial<Record<RevisionArm, readonly RevisionTrace[]>>,
	scoresByArm: Map<RevisionArm, readonly RevisionScore[]>,
	arms: Partial<Record<RevisionArm, RevisionArmSummary>>,
): void {
	const scored = traces.map((trace) => {
		const gold = goldByPair.get(trace.pair)
		if (gold === undefined) throw new Error(`Missing gold for ${trace.pair}`)
		return scoreRevisionTrace(trace, gold)
	})
	tracesByArm[arm] = traces
	scoresByArm.set(arm, scored)
	arms[arm] = summarizeRevisionArm(arm, scored, traces)
}

/** Resolves dev-split escalation threshold from cached `dev` outputs (`split` or `dual` adapters). */
export async function resolveRevisionThresholdFromDevCaches(
	bundle: RevisionBundle,
	runDir: string,
	fileOrigin: string,
	page: Page | undefined,
	mode: 'split' | 'dual' = 'split',
): Promise<number> {
	const devDirect = await runWebGpuStepArm({
		arm: mode === 'dual' ? 'dualDirect' : 'directAdapter',
		pairs: bundle.dev,
		mode: 'direct',
		adapterPath: mode === 'dual' ? 'dual.gguf' : 'direct.gguf',
		cachePath: join(runDir, mode === 'dual' ? 'dev-dualDirect.json' : 'dev-directAdapter.json'),
		fileOrigin,
		page,
	})
	const devThink = await runWebGpuStepArm({
		arm: mode === 'dual' ? 'dualThink' : 'thinkAdapter',
		pairs: bundle.dev,
		mode: 'think',
		adapterPath: mode === 'dual' ? 'dual.gguf' : 'think.gguf',
		cachePath: join(runDir, mode === 'dual' ? 'dev-dualThink.json' : 'dev-thinkAdapter.json'),
		fileOrigin,
		page,
	})
	return selectRevisionMarginThreshold(devDirect.traces, devThink.traces, bundle.gold)
}

/** Finalizes and writes `report.json` (plus `corpus.json` and `results.json` for `full`). */
export function writeRevisionReportArtifacts(input: {
	readonly phase: RevisionPhase
	readonly digest: string
	readonly bundle: RevisionBundle
	readonly evalPairs: readonly RevisionPair[]
	readonly threshold: number
	readonly arms: Partial<Record<RevisionArm, RevisionArmSummary>>
	readonly scoresByArm: ReadonlyMap<RevisionArm, readonly RevisionScore[]>
	readonly tracesByArm: Partial<Record<RevisionArm, readonly RevisionTrace[]>>
	readonly runDir: string
}): RevisionReport {
	const groups = input.evalPairs.map((pair) => `${pair.domain}:${pair.skeleton}`)
	const rawComparisons: RevisionMcNemar[] = []
	for (const [candidate, baseline] of REVISION_COMPARISONS) {
		const candScores = input.scoresByArm.get(candidate)
		const baseScores = input.scoresByArm.get(baseline)
		if (candScores !== undefined && baseScores !== undefined) {
			rawComparisons.push(
				computeRevisionMcNemar(
					candidate,
					baseline,
					candScores,
					baseScores,
					groups,
					input.bundle.seed,
				),
			)
		}
	}
	const comparisons = applyHolmCorrection(rawComparisons)
	const report: RevisionReport = {
		version: REVISION_STUDY_VERSION,
		phase: input.phase,
		timestamp: new Date().toISOString(),
		digest: input.digest,
		seed: input.bundle.seed,
		threshold: input.threshold,
		arms: input.arms,
		comparisons,
		traces: input.tracesByArm,
	}
	writeFileSync(join(input.runDir, 'report.json'), `${JSON.stringify(report, null, '\t')}\n`)
	if (input.phase === 'full') {
		const studyDir = dirname(fileURLToPath(import.meta.url))
		writeFileSync(join(studyDir, 'corpus.json'), `${JSON.stringify(input.bundle, null, '\t')}\n`)
		writeFileSync(join(studyDir, 'results.json'), `${JSON.stringify(report, null, '\t')}\n`)
	}
	return report
}

/** Builds the deterministic Doc A and Doc B inference tasks for each pair. */
export function buildRevisionStepTasks(
	pairs: readonly RevisionPair[],
): readonly RevisionInferenceTask[] {
	return pairs.flatMap((pair) => [
		{
			id: `${pair.id}::A`,
			domain: pair.domain,
			prompt: buildRevisionPrompt(pair, 'A'),
			text: pair.first.text,
		},
		{
			id: `${pair.id}::B`,
			domain: pair.domain,
			prompt: buildRevisionPrompt(pair, 'B'),
			text: pair.second.text,
		},
	])
}

/** Orders cached extractions by task order and drops identifiers outside the task list. */
export function orderRevisionExtractions(
	tasks: readonly RevisionInferenceTask[],
	byId: ReadonlyMap<string, RevisionExtraction>,
): readonly RevisionExtraction[] {
	return tasks.flatMap((task) => {
		const hit = byId.get(task.id)
		return hit === undefined ? [] : [hit]
	})
}

/** Reports whether a step cache file holds every task result for the pairs. */
export function isRevisionStepCacheComplete(
	cachePath: string,
	pairs: readonly RevisionPair[],
): boolean {
	if (!existsSync(cachePath)) return false
	const cached = normalizeRevisionInferenceResponse(JSON.parse(readFileSync(cachePath, 'utf8')))
	const completedIds = new Set(cached.extractions.map((entry) => entry.id))
	return selectMissingRevisionTasks(buildRevisionStepTasks(pairs), completedIds).length === 0
}

/** Reports whether both dev caches for the split or dual adapters hold every dev task result. */
export function hasRevisionDevCaches(
	bundle: RevisionBundle,
	runDir: string,
	mode: 'split' | 'dual',
): boolean {
	const direct = mode === 'dual' ? 'dev-dualDirect.json' : 'dev-directAdapter.json'
	const think = mode === 'dual' ? 'dev-dualThink.json' : 'dev-thinkAdapter.json'
	return (
		isRevisionStepCacheComplete(join(runDir, direct), bundle.dev) &&
		isRevisionStepCacheComplete(join(runDir, think), bundle.dev)
	)
}

/** Resolves a step cache, running at most one browser batch of missing tasks and persisting the merge. */
export async function resolveRevisionStepCache(input: {
	readonly pairs: readonly RevisionPair[]
	readonly mode: 'direct' | 'think'
	readonly adapterPath?: string
	readonly cachePath: string
	readonly fileOrigin: string
	readonly page: Page | undefined
	readonly chunk?: number
}): Promise<{
	readonly response: RevisionInferenceResponse
	readonly completedPairs: number
	readonly complete: boolean
}> {
	const { pairs, mode, adapterPath, cachePath, fileOrigin, page, chunk } = input
	const tasks = buildRevisionStepTasks(pairs)
	const cached = existsSync(cachePath)
		? normalizeRevisionInferenceResponse(JSON.parse(readFileSync(cachePath, 'utf8')))
		: undefined
	const byId = new Map<string, RevisionExtraction>(
		(cached?.extractions ?? []).map((entry) => [entry.id, entry]),
	)
	const completedIds = new Set(byId.keys())
	const missingAll = selectMissingRevisionTasks(tasks, completedIds)
	if (missingAll.length === 0) {
		return {
			response: {
				digest: cached?.digest ?? '',
				adaptation: cached?.adaptation ?? 0,
				extractions: orderRevisionExtractions(tasks, byId),
			},
			completedPairs: pairs.length,
			complete: true,
		}
	}
	if (page === undefined) {
		throw new Error(
			`Missing ${missingAll.length} cached inference task(s) in ${cachePath} for report stage.`,
		)
	}
	const batch = selectMissingRevisionTasks(tasks, completedIds, chunk)
	const reqBody: RevisionInferenceRequest = {
		model: `${fileOrigin}/qwen35.gguf`,
		...(adapterPath === undefined ? {} : { adapter: `${fileOrigin}/adapters/${adapterPath}` }),
		mode,
		budget: {
			context: REVISION_CONTEXT_LIMIT,
			completion: mode === 'think' ? REVISION_THINK_TOTAL_LIMIT : REVISION_DIRECT_LIMIT,
			thought: REVISION_THINK_LIMIT,
		},
		tasks: batch,
	}
	const rawReply: unknown = await page.evaluate(
		({ request, key }: { request: RevisionInferenceRequest; key: string }) => {
			const bridge = Reflect.get(globalThis, key)
			const evaluate =
				typeof bridge === 'object' && bridge !== null ? Reflect.get(bridge, 'evaluate') : undefined
			if (typeof evaluate !== 'function') throw new Error(`Missing ${key}.evaluate.`)
			return evaluate.call(bridge, request)
		},
		{ request: reqBody, key: REVISION_BRIDGE_KEY },
	)
	const batchResponse = normalizeRevisionInferenceResponse(rawReply)
	for (const entry of batchResponse.extractions) byId.set(entry.id, entry)
	const merged: RevisionInferenceResponse = {
		digest: batchResponse.digest,
		adaptation: cached?.adaptation ?? batchResponse.adaptation,
		extractions: orderRevisionExtractions(tasks, byId),
	}
	mkdirSync(dirname(cachePath), { recursive: true })
	writeFileSync(cachePath, JSON.stringify(merged))
	const finalDone = merged.extractions.length
	return {
		response: merged,
		completedPairs: Math.floor(finalDone / 2),
		complete: finalDone === tasks.length,
	}
}

/** Evaluates a step-by-step arm on WebGPU (with resumable disk checkpoint cache) and replays closed-loop stores. */
export async function runWebGpuStepArm(input: {
	readonly arm: RevisionArm
	readonly pairs: readonly RevisionPair[]
	readonly mode: 'direct' | 'think'
	readonly adapterPath?: string
	readonly overwrite?: boolean
	readonly cachePath: string
	readonly fileOrigin: string
	readonly page: Page | undefined
	readonly chunk?: number
}): Promise<{
	readonly digest: string
	readonly traces: readonly RevisionTrace[]
	readonly completed: number
	readonly total: number
}> {
	const { arm, pairs, mode, adapterPath, overwrite, cachePath, fileOrigin, page, chunk } = input
	const { response, completedPairs, complete } = await resolveRevisionStepCache({
		pairs,
		mode,
		...(adapterPath === undefined ? {} : { adapterPath }),
		cachePath,
		fileOrigin,
		page,
		...(chunk === undefined ? {} : { chunk }),
	})
	if (!complete) {
		console.error(
			`[revision-chunk] ${arm}: ${completedPairs}/${pairs.length} pairs cached (${pairs.length - completedPairs} remaining)`,
		)
		return { digest: response.digest, traces: [], completed: completedPairs, total: pairs.length }
	}
	const byDocKey = new Map(response.extractions.map((entry) => [entry.id, entry.result]))
	const { reason, definitions } = createExtractionReasonBundle()
	const traces = await executeRevisionPairs({
		pairs,
		create: () => createRevisionStore({ overwrite: overwrite ?? false }),
		reason,
		definitions,
		scan: scanNumbers,
		arm,
		adaptation: response.adaptation,
		extract: async (_doc: RevisionDocument, role, pair) => {
			const hit = byDocKey.get(`${pair.id}::${role}`)
			if (hit === undefined) throw new Error(`Missing browser result for ${pair.id}::${role}`)
			return hit
		},
	})
	return { digest: response.digest, traces, completed: pairs.length, total: pairs.length }
}

/** Evaluates a single-call joint arm (`inPromptJoin` or `joinAdapter`) on WebGPU with checkpointing. */
export async function runWebGpuJoinArm(input: {
	readonly arm: 'inPromptJoin' | 'joinAdapter'
	readonly pairs: readonly RevisionPair[]
	readonly adapterFile?: string
	readonly cachePath: string
	readonly fileOrigin: string
	readonly page: Page | undefined
}): Promise<{ readonly digest: string; readonly traces: readonly RevisionTrace[] }> {
	const { arm, pairs, adapterFile, cachePath, fileOrigin, page } = input
	const cached = existsSync(cachePath)
		? normalizeRevisionInferenceResponse(JSON.parse(readFileSync(cachePath, 'utf8')))
		: undefined
	const response =
		cached ??
		(await (async () => {
			if (page === undefined) {
				throw new Error(`Missing cached join inference file ${cachePath} for report stage.`)
			}
			const tasks = pairs.map((pair) => ({
				id: pair.id,
				domain: pair.domain,
				prompt: buildRevisionJoinPrompt(pair),
				text: `${pair.first.text}\n${pair.second.text}`,
			}))
			const reqBody: RevisionInferenceRequest = {
				model: `${fileOrigin}/qwen35.gguf`,
				...(adapterFile === undefined ? {} : { adapter: `${fileOrigin}/adapters/${adapterFile}` }),
				mode: 'direct',
				budget: {
					context: REVISION_CONTEXT_LIMIT,
					completion: REVISION_DIRECT_LIMIT,
					thought: 0,
				},
				tasks,
			}
			const rawReply: unknown = await page.evaluate(
				({ request, key }: { request: RevisionInferenceRequest; key: string }) => {
					const bridge = Reflect.get(globalThis, key)
					const evaluate =
						typeof bridge === 'object' && bridge !== null
							? Reflect.get(bridge, 'evaluate')
							: undefined
					if (typeof evaluate !== 'function') throw new Error(`Missing ${key}.evaluate.`)
					return evaluate.call(bridge, request)
				},
				{ request: reqBody, key: REVISION_BRIDGE_KEY },
			)
			const normalized = normalizeRevisionInferenceResponse(rawReply)
			mkdirSync(dirname(cachePath), { recursive: true })
			writeFileSync(cachePath, JSON.stringify(normalized))
			return normalized
		})())
	const byPairId = new Map(response.extractions.map((entry) => [entry.id, entry.result]))
	const { reason, definitions } = createExtractionReasonBundle()
	const traces = await executeRevisionPairs({
		pairs,
		create: () => createRevisionStore({ overwrite: false }),
		reason,
		definitions,
		scan: scanNumbers,
		arm,
		adaptation: response.adaptation,
		extract: async () => ({ raw: '{}' }),
		join: async (pair) => {
			const hit = byPairId.get(pair.id)
			if (hit === undefined) throw new Error(`Missing join result for ${pair.id}`)
			return hit
		},
	})
	return { digest: response.digest, traces }
}

/** Trains or loads a cached LoRA adapter `.gguf` on WebGPU in Chromium. */
export async function ensureTrainedRevisionAdapter(input: {
	readonly name: string
	readonly rows: RevisionFinetuneRequest['rows']
	readonly outDir: string
	readonly fileOrigin: string
	readonly page: Page
	readonly seed: number
	readonly steps: number
}): Promise<string> {
	const adapterFile = `${input.name}.gguf`
	const fullPath = join(input.outDir, adapterFile)
	const metaPath = join(input.outDir, `${input.name}.meta.json`)
	if (existsSync(fullPath)) {
		if (existsSync(metaPath)) {
			const rawMeta = parseJSON(readFileSync(metaPath, 'utf8'))
			if (
				!isRecord(rawMeta) ||
				!isFiniteNumber(rawMeta['steps']) ||
				!isFiniteNumber(rawMeta['rows']) ||
				rawMeta['steps'] !== input.steps ||
				rawMeta['rows'] !== input.rows.length
			) {
				throw new Error(
					`Cached adapter metadata mismatch for "${input.name}": expected steps=${input.steps}, rows=${input.rows.length}.`,
				)
			}
		}
		return adapterFile
	}
	const reqBody: RevisionFinetuneRequest = {
		model: `${input.fileOrigin}/qwen35.gguf`,
		rows: input.rows,
		adapter: {
			rank: 8,
			alpha: 16,
			targets: [
				'attn_q',
				'attn_k',
				'attn_v',
				'attn_output',
				'attn_qkv',
				'attn_gate',
				'ssm_out',
				'ffn_gate',
				'ffn_up',
				'ffn_down',
			],
		},
		optimizer: { rate: 1.5e-4, warmup: 12, schedule: 'cosine', clip: 1.0, decay: 0.01 },
		loop: {
			epochs: 1,
			batch: REVISION_TRAIN_BATCH,
			steps: input.steps,
			segment: 64,
			limit: REVISION_CONTEXT_LIMIT,
			seed: input.seed,
		},
	}
	const rawReply: unknown = await input.page.evaluate(
		({ request, key }: { request: RevisionFinetuneRequest; key: string }) => {
			const bridge = Reflect.get(globalThis, key)
			const finetune =
				typeof bridge === 'object' && bridge !== null ? Reflect.get(bridge, 'finetune') : undefined
			if (typeof finetune !== 'function') throw new Error(`Missing ${key}.finetune.`)
			return finetune.call(bridge, request)
		},
		{ request: reqBody, key: REVISION_BRIDGE_KEY },
	)
	const parsed = normalizeRevisionFinetuneResponse(rawReply)
	mkdirSync(input.outDir, { recursive: true })
	writeFileSync(fullPath, Buffer.from(parsed.encoded, 'base64'))
	writeFileSync(
		metaPath,
		JSON.stringify(
			{ ...parsed, encoded: undefined, steps: input.steps, rows: input.rows.length },
			null,
			2,
		),
	)
	return adapterFile
}

/** Executes the WebGPU study pipeline (`smoke`, `pilot`, or `full`) over local Qwen3.5-0.8B. */
export async function executeRevisionStudy(
	phase: RevisionPhase,
	stage = 'all',
	tag?: string,
	chunk?: number,
): Promise<RevisionReport> {
	if (!REVISION_RUN_STAGES.has(stage)) {
		throw new Error(`Unknown stage ${JSON.stringify(stage)}.`)
	}
	const chunkOption = chunk === undefined ? {} : { chunk }
	const { reason, definitions, specsByDomain } = createExtractionReasonBundle()
	const bundle = buildRevisionSkeletonCorpus({ reason, definitions, specs: specsByDomain })
	const evalPairs =
		phase === 'smoke'
			? selectBalancedRevisionSubset(bundle, 1)
			: phase === 'pilot'
				? selectBalancedRevisionSubset(bundle, 6)
				: [...bundle.seen, ...bundle.unseen]
	const goldByPair = new Map<string, RevisionGold>(bundle.gold.map((entry) => [entry.pair, entry]))
	const baseDir =
		tag === undefined || tag.length === 0
			? join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp', 'revision-run')
			: join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp', 'revision-run', tag)
	const runDir = join(baseDir, phase)
	const adapterDir = join(baseDir, 'adapters')
	mkdirSync(runDir, { recursive: true })
	mkdirSync(adapterDir, { recursive: true })

	if (stage.startsWith('train:')) {
		const adapterName = stage.slice('train:'.length)
		if (existsSync(join(adapterDir, `${adapterName}.gguf`))) {
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: '',
				seed: bundle.seed,
				threshold: 0,
				arms: {},
				comparisons: [],
				traces: {},
			}
		}
	}

	if (stage === 'report') {
		const arms: Partial<Record<RevisionArm, RevisionArmSummary>> = {}
		const tracesByArm: Partial<Record<RevisionArm, readonly RevisionTrace[]>> = {}
		const scoresByArm = new Map<RevisionArm, readonly RevisionScore[]>()
		const baseDirect = await runWebGpuStepArm({
			arm: 'baseDirect',
			pairs: evalPairs,
			mode: 'direct',
			cachePath: join(runDir, 'baseDirect.json'),
			fileOrigin: '',
			page: undefined,
		})
		recordRevisionArmResult(
			'baseDirect',
			baseDirect.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)
		if (existsSync(join(runDir, 'baseThink.json'))) {
			const baseThink = await runWebGpuStepArm({
				arm: 'baseThink',
				pairs: evalPairs,
				mode: 'think',
				cachePath: join(runDir, 'baseThink.json'),
				fileOrigin: '',
				page: undefined,
			})
			recordRevisionArmResult(
				'baseThink',
				baseThink.traces,
				goldByPair,
				tracesByArm,
				scoresByArm,
				arms,
			)
		}
		if (existsSync(join(runDir, 'inPromptJoin.json'))) {
			const inPromptJoin = await runWebGpuJoinArm({
				arm: 'inPromptJoin',
				pairs: evalPairs,
				cachePath: join(runDir, 'inPromptJoin.json'),
				fileOrigin: '',
				page: undefined,
			})
			recordRevisionArmResult(
				'inPromptJoin',
				inPromptJoin.traces,
				goldByPair,
				tracesByArm,
				scoresByArm,
				arms,
			)
		}
		if (phase === 'smoke') {
			const latestWins = await runWebGpuStepArm({
				arm: 'latestWins',
				pairs: evalPairs,
				mode: 'direct',
				overwrite: true,
				cachePath: join(runDir, 'baseDirect.json'),
				fileOrigin: '',
				page: undefined,
			})
			recordRevisionArmResult(
				'latestWins',
				latestWins.traces,
				goldByPair,
				tracesByArm,
				scoresByArm,
				arms,
			)
			return writeRevisionReportArtifacts({
				phase,
				digest: baseDirect.digest,
				bundle,
				evalPairs,
				threshold: 0,
				arms,
				scoresByArm,
				tracesByArm,
				runDir,
			})
		}
		const hasSplitDev = hasRevisionDevCaches(bundle, runDir, 'split')
		const hasDualDev = hasRevisionDevCaches(bundle, runDir, 'dual')
		const splitThreshold = hasSplitDev
			? await resolveRevisionThresholdFromDevCaches(bundle, runDir, '', undefined, 'split')
			: 0
		const dualThreshold = hasDualDev
			? await resolveRevisionThresholdFromDevCaches(bundle, runDir, '', undefined, 'dual')
			: splitThreshold
		const threshold = hasDualDev ? dualThreshold : splitThreshold
		const directAdapter = await runWebGpuStepArm({
			arm: 'directAdapter',
			pairs: evalPairs,
			mode: 'direct',
			adapterPath: 'direct.gguf',
			cachePath: join(runDir, 'directAdapter.json'),
			fileOrigin: '',
			page: undefined,
		})
		recordRevisionArmResult(
			'directAdapter',
			directAdapter.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)
		const latestWins = await runWebGpuStepArm({
			arm: 'latestWins',
			pairs: evalPairs,
			mode: 'direct',
			adapterPath: 'direct.gguf',
			overwrite: true,
			cachePath: join(runDir, 'directAdapter.json'),
			fileOrigin: '',
			page: undefined,
		})
		recordRevisionArmResult(
			'latestWins',
			latestWins.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)
		const thinkAdapter = await runWebGpuStepArm({
			arm: 'thinkAdapter',
			pairs: evalPairs,
			mode: 'think',
			adapterPath: 'think.gguf',
			cachePath: join(runDir, 'thinkAdapter.json'),
			fileOrigin: '',
			page: undefined,
		})
		recordRevisionArmResult(
			'thinkAdapter',
			thinkAdapter.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)
		const shuffledThink = await runWebGpuStepArm({
			arm: 'shuffledThink',
			pairs: evalPairs,
			mode: 'think',
			adapterPath: 'shuffled.gguf',
			cachePath: join(runDir, 'shuffledThink.json'),
			fileOrigin: '',
			page: undefined,
		})
		recordRevisionArmResult(
			'shuffledThink',
			shuffledThink.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)
		if (hasSplitDev) {
			const directThenThink = replayRevisionEscalation(
				directAdapter.traces,
				thinkAdapter.traces,
				splitThreshold,
				'directThenThink',
			)
			recordRevisionArmResult(
				'directThenThink',
				directThenThink.traces,
				goldByPair,
				tracesByArm,
				scoresByArm,
				arms,
			)
		}
		const dualDirect = await runWebGpuStepArm({
			arm: 'dualDirect',
			pairs: evalPairs,
			mode: 'direct',
			adapterPath: 'dual.gguf',
			cachePath: join(runDir, 'dualDirect.json'),
			fileOrigin: '',
			page: undefined,
		})
		recordRevisionArmResult(
			'dualDirect',
			dualDirect.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)
		const dualThink = await runWebGpuStepArm({
			arm: 'dualThink',
			pairs: evalPairs,
			mode: 'think',
			adapterPath: 'dual.gguf',
			cachePath: join(runDir, 'dualThink.json'),
			fileOrigin: '',
			page: undefined,
		})
		recordRevisionArmResult(
			'dualThink',
			dualThink.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)
		const dualEscalation = replayRevisionEscalation(
			dualDirect.traces,
			dualThink.traces,
			dualThreshold,
			'dualEscalation',
		)
		recordRevisionArmResult(
			'dualEscalation',
			dualEscalation.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)
		if (existsSync(join(runDir, 'joinAdapter.json'))) {
			const joinAdapter = await runWebGpuJoinArm({
				arm: 'joinAdapter',
				pairs: evalPairs,
				adapterFile: 'join.gguf',
				cachePath: join(runDir, 'joinAdapter.json'),
				fileOrigin: '',
				page: undefined,
			})
			recordRevisionArmResult(
				'joinAdapter',
				joinAdapter.traces,
				goldByPair,
				tracesByArm,
				scoresByArm,
				arms,
			)
		}
		return writeRevisionReportArtifacts({
			phase,
			digest: baseDirect.digest,
			bundle,
			evalPairs,
			threshold,
			arms,
			scoresByArm,
			tracesByArm,
			runDir,
		})
	}

	const modelPath = resolveOllamaQwen35Path()

	const fileServer = createHttpServer((req, res) => {
		const urlPath = req.url ?? ''
		if (urlPath === '/qwen35.gguf') {
			const size = statSync(modelPath).size
			res.writeHead(200, {
				'content-type': 'application/octet-stream',
				'content-length': size,
				'access-control-allow-origin': '*',
			})
			createReadStream(modelPath).pipe(res)
			return
		}
		if (urlPath.startsWith('/adapters/')) {
			const adapterName = urlPath.slice('/adapters/'.length)
			const adapterFile = join(adapterDir, adapterName)
			if (existsSync(adapterFile)) {
				const size = statSync(adapterFile).size
				res.writeHead(200, {
					'content-type': 'application/octet-stream',
					'content-length': size,
					'access-control-allow-origin': '*',
				})
				createReadStream(adapterFile).pipe(res)
				return
			}
		}
		res.statusCode = 404
		res.end('not found')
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
				name: 'revision-study-html',
				configureServer(server) {
					server.middlewares.use((req, res, next) => {
						if (req.url === '/favicon.ico') {
							res.statusCode = 204
							res.end()
							return
						}
						if (req.url === '/' || req.url === '/index.html') {
							server.transformIndexHtml(req.url, REVISION_BROWSER_HTML).then((html) => {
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
		page.on('pageerror', (err) => {
			console.error('[revision-browser-pageerror]', err.message)
		})
		page.on('console', (msg) => {
			if (msg.type() === 'error') {
				console.error('[revision-browser-console]', msg.text())
			}
		})
		await page.goto(`${viteOrigin}/`, { waitUntil: 'load' })
		await page.waitForFunction(
			`globalThis[${JSON.stringify(REVISION_BRIDGE_READY_KEY)}] === true`,
			undefined,
			{ timeout: 60_000 },
		)

		const arms: Partial<Record<RevisionArm, RevisionArmSummary>> = {}
		const tracesByArm: Partial<Record<RevisionArm, readonly RevisionTrace[]>> = {}
		const scoresByArm = new Map<RevisionArm, readonly RevisionScore[]>()

		if (stage.startsWith('train:')) {
			const sft = buildRevisionFinetuneRows(bundle, scanNumbers)
			const target = stage.slice('train:'.length)
			const trainSpec =
				target === 'direct'
					? { rows: sft.direct, seedOffset: 0 }
					: target === 'think'
						? { rows: sft.think, seedOffset: 1 }
						: target === 'dual'
							? { rows: sft.dual, seedOffset: 2 }
							: target === 'join'
								? { rows: sft.join, seedOffset: 3 }
								: { rows: sft.shuffled, seedOffset: 4 }
			await ensureTrainedRevisionAdapter({
				name: target,
				rows: trainSpec.rows,
				outDir: adapterDir,
				fileOrigin,
				page,
				seed: bundle.seed + trainSpec.seedOffset,
				steps: computeRevisionTrainSteps(trainSpec.rows),
			})
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: '',
				seed: bundle.seed,
				threshold: 0,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		if (stage === 'eval:baseDirect') {
			const baseDirect = await runWebGpuStepArm({
				arm: 'baseDirect',
				pairs: evalPairs,
				mode: 'direct',
				cachePath: join(runDir, 'baseDirect.json'),
				fileOrigin,
				page,
				...chunkOption,
			})
			if (baseDirect.traces.length === evalPairs.length) {
				recordRevisionArmResult(
					'baseDirect',
					baseDirect.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
			}
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: baseDirect.digest,
				seed: bundle.seed,
				threshold: 0,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		if (stage === 'eval:baseThink') {
			const baseThink = await runWebGpuStepArm({
				arm: 'baseThink',
				pairs: evalPairs,
				mode: 'think',
				cachePath: join(runDir, 'baseThink.json'),
				fileOrigin,
				page,
				...chunkOption,
			})
			if (baseThink.traces.length === evalPairs.length) {
				recordRevisionArmResult(
					'baseThink',
					baseThink.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
			}
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: baseThink.digest,
				seed: bundle.seed,
				threshold: 0,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		if (stage === 'eval:inPromptJoin') {
			const inPromptJoin = await runWebGpuJoinArm({
				arm: 'inPromptJoin',
				pairs: evalPairs,
				cachePath: join(runDir, 'inPromptJoin.json'),
				fileOrigin,
				page,
			})
			recordRevisionArmResult(
				'inPromptJoin',
				inPromptJoin.traces,
				goldByPair,
				tracesByArm,
				scoresByArm,
				arms,
			)
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: inPromptJoin.digest,
				seed: bundle.seed,
				threshold: 0,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		if (stage === 'eval:base' || stage === 'all') {
			const baseDirect = await runWebGpuStepArm({
				arm: 'baseDirect',
				pairs: evalPairs,
				mode: 'direct',
				cachePath: join(runDir, 'baseDirect.json'),
				fileOrigin,
				page,
			})
			recordRevisionArmResult(
				'baseDirect',
				baseDirect.traces,
				goldByPair,
				tracesByArm,
				scoresByArm,
				arms,
			)
			const baseThink = await runWebGpuStepArm({
				arm: 'baseThink',
				pairs: evalPairs,
				mode: 'think',
				cachePath: join(runDir, 'baseThink.json'),
				fileOrigin,
				page,
			})
			recordRevisionArmResult(
				'baseThink',
				baseThink.traces,
				goldByPair,
				tracesByArm,
				scoresByArm,
				arms,
			)
			const inPromptJoin = await runWebGpuJoinArm({
				arm: 'inPromptJoin',
				pairs: evalPairs,
				cachePath: join(runDir, 'inPromptJoin.json'),
				fileOrigin,
				page,
			})
			recordRevisionArmResult(
				'inPromptJoin',
				inPromptJoin.traces,
				goldByPair,
				tracesByArm,
				scoresByArm,
				arms,
			)
			if (phase === 'smoke') {
				const latestWins = await runWebGpuStepArm({
					arm: 'latestWins',
					pairs: evalPairs,
					mode: 'direct',
					overwrite: true,
					cachePath: join(runDir, 'baseDirect.json'),
					fileOrigin,
					page,
				})
				recordRevisionArmResult(
					'latestWins',
					latestWins.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
				return writeRevisionReportArtifacts({
					phase,
					digest: baseDirect.digest,
					bundle,
					evalPairs,
					threshold: 0,
					arms,
					scoresByArm,
					tracesByArm,
					runDir,
				})
			}
			if (stage === 'eval:base') {
				return {
					version: REVISION_STUDY_VERSION,
					phase,
					timestamp: new Date().toISOString(),
					digest: baseDirect.digest,
					seed: bundle.seed,
					threshold: 0,
					arms,
					comparisons: [],
					traces: tracesByArm,
				}
			}
		}

		if (phase === 'smoke') {
			return writeRevisionReportArtifacts({
				phase,
				digest: '',
				bundle,
				evalPairs,
				threshold: 0,
				arms,
				scoresByArm,
				tracesByArm,
				runDir,
			})
		}

		if (stage === 'eval:devDirect') {
			const devDirect = await runWebGpuStepArm({
				arm: 'directAdapter',
				pairs: bundle.dev,
				mode: 'direct',
				adapterPath: 'direct.gguf',
				cachePath: join(runDir, 'dev-directAdapter.json'),
				fileOrigin,
				page,
				...chunkOption,
			})
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: devDirect.digest,
				seed: bundle.seed,
				threshold: 0,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		if (stage === 'eval:devThink') {
			const devThink = await runWebGpuStepArm({
				arm: 'thinkAdapter',
				pairs: bundle.dev,
				mode: 'think',
				adapterPath: 'think.gguf',
				cachePath: join(runDir, 'dev-thinkAdapter.json'),
				fileOrigin,
				page,
				...chunkOption,
			})
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: devThink.digest,
				seed: bundle.seed,
				threshold: 0,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		if (stage === 'eval:devDualDirect') {
			const devDualDirect = await runWebGpuStepArm({
				arm: 'dualDirect',
				pairs: bundle.dev,
				mode: 'direct',
				adapterPath: 'dual.gguf',
				cachePath: join(runDir, 'dev-dualDirect.json'),
				fileOrigin,
				page,
				...chunkOption,
			})
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: devDualDirect.digest,
				seed: bundle.seed,
				threshold: 0,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		if (stage === 'eval:devDualThink') {
			const devDualThink = await runWebGpuStepArm({
				arm: 'dualThink',
				pairs: bundle.dev,
				mode: 'think',
				adapterPath: 'dual.gguf',
				cachePath: join(runDir, 'dev-dualThink.json'),
				fileOrigin,
				page,
				...chunkOption,
			})
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: devDualThink.digest,
				seed: bundle.seed,
				threshold: 0,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		if (stage === 'eval:dev') {
			const threshold = await resolveRevisionThresholdFromDevCaches(
				bundle,
				runDir,
				fileOrigin,
				page,
				'split',
			)
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: '',
				seed: bundle.seed,
				threshold,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		if (stage === 'eval:direct' || stage === 'eval:directAdapter') {
			const directAdapter = await runWebGpuStepArm({
				arm: 'directAdapter',
				pairs: evalPairs,
				mode: 'direct',
				adapterPath: 'direct.gguf',
				cachePath: join(runDir, 'directAdapter.json'),
				fileOrigin,
				page,
				...chunkOption,
			})
			if (directAdapter.traces.length === evalPairs.length) {
				recordRevisionArmResult(
					'directAdapter',
					directAdapter.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
				const latestWins = await runWebGpuStepArm({
					arm: 'latestWins',
					pairs: evalPairs,
					mode: 'direct',
					adapterPath: 'direct.gguf',
					overwrite: true,
					cachePath: join(runDir, 'directAdapter.json'),
					fileOrigin,
					page,
				})
				recordRevisionArmResult(
					'latestWins',
					latestWins.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
			}
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: directAdapter.digest,
				seed: bundle.seed,
				threshold: 0,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		if (stage === 'eval:thinkAdapter') {
			const thinkAdapter = await runWebGpuStepArm({
				arm: 'thinkAdapter',
				pairs: evalPairs,
				mode: 'think',
				adapterPath: 'think.gguf',
				cachePath: join(runDir, 'thinkAdapter.json'),
				fileOrigin,
				page,
				...chunkOption,
			})
			const thinkComplete = thinkAdapter.traces.length === evalPairs.length
			if (thinkComplete) {
				recordRevisionArmResult(
					'thinkAdapter',
					thinkAdapter.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
			}
			const thresholdState = { value: 0 }
			if (
				thinkComplete &&
				isRevisionStepCacheComplete(join(runDir, 'directAdapter.json'), evalPairs) &&
				hasRevisionDevCaches(bundle, runDir, 'split')
			) {
				thresholdState.value = await resolveRevisionThresholdFromDevCaches(
					bundle,
					runDir,
					fileOrigin,
					undefined,
				)
				const directCached = await runWebGpuStepArm({
					arm: 'directAdapter',
					pairs: evalPairs,
					mode: 'direct',
					adapterPath: 'direct.gguf',
					cachePath: join(runDir, 'directAdapter.json'),
					fileOrigin,
					page: undefined,
				})
				const directThenThink = replayRevisionEscalation(
					directCached.traces,
					thinkAdapter.traces,
					thresholdState.value,
					'directThenThink',
				)
				recordRevisionArmResult(
					'directThenThink',
					directThenThink.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
			}
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: thinkAdapter.digest,
				seed: bundle.seed,
				threshold: thresholdState.value,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		if (stage === 'eval:shuffledThink') {
			const shuffledThink = await runWebGpuStepArm({
				arm: 'shuffledThink',
				pairs: evalPairs,
				mode: 'think',
				adapterPath: 'shuffled.gguf',
				cachePath: join(runDir, 'shuffledThink.json'),
				fileOrigin,
				page,
				...chunkOption,
			})
			if (shuffledThink.traces.length === evalPairs.length) {
				recordRevisionArmResult(
					'shuffledThink',
					shuffledThink.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
			}
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: shuffledThink.digest,
				seed: bundle.seed,
				threshold: 0,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		if (stage === 'eval:think') {
			const thinkAdapter = await runWebGpuStepArm({
				arm: 'thinkAdapter',
				pairs: evalPairs,
				mode: 'think',
				adapterPath: 'think.gguf',
				cachePath: join(runDir, 'thinkAdapter.json'),
				fileOrigin,
				page,
				...chunkOption,
			})
			const thinkComplete = thinkAdapter.traces.length === evalPairs.length
			if (thinkComplete) {
				recordRevisionArmResult(
					'thinkAdapter',
					thinkAdapter.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
			}
			const shuffledThink = thinkComplete
				? await runWebGpuStepArm({
						arm: 'shuffledThink',
						pairs: evalPairs,
						mode: 'think',
						adapterPath: 'shuffled.gguf',
						cachePath: join(runDir, 'shuffledThink.json'),
						fileOrigin,
						page,
						...chunkOption,
					})
				: undefined
			if (shuffledThink !== undefined && shuffledThink.traces.length === evalPairs.length) {
				recordRevisionArmResult(
					'shuffledThink',
					shuffledThink.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
			}
			const thresholdState = { value: 0 }
			if (
				thinkComplete &&
				isRevisionStepCacheComplete(join(runDir, 'directAdapter.json'), evalPairs) &&
				hasRevisionDevCaches(bundle, runDir, 'split')
			) {
				thresholdState.value = await resolveRevisionThresholdFromDevCaches(
					bundle,
					runDir,
					fileOrigin,
					undefined,
				)
				const directCached = await runWebGpuStepArm({
					arm: 'directAdapter',
					pairs: evalPairs,
					mode: 'direct',
					adapterPath: 'direct.gguf',
					cachePath: join(runDir, 'directAdapter.json'),
					fileOrigin,
					page: undefined,
				})
				const directThenThink = replayRevisionEscalation(
					directCached.traces,
					thinkAdapter.traces,
					thresholdState.value,
					'directThenThink',
				)
				recordRevisionArmResult(
					'directThenThink',
					directThenThink.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
			}
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: thinkAdapter.digest,
				seed: bundle.seed,
				threshold: thresholdState.value,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		if (stage === 'eval:dualDirect') {
			const dualDirect = await runWebGpuStepArm({
				arm: 'dualDirect',
				pairs: evalPairs,
				mode: 'direct',
				adapterPath: 'dual.gguf',
				cachePath: join(runDir, 'dualDirect.json'),
				fileOrigin,
				page,
				...chunkOption,
			})
			if (dualDirect.traces.length === evalPairs.length) {
				recordRevisionArmResult(
					'dualDirect',
					dualDirect.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
			}
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: dualDirect.digest,
				seed: bundle.seed,
				threshold: 0,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		if (stage === 'eval:dualThink') {
			const dualThink = await runWebGpuStepArm({
				arm: 'dualThink',
				pairs: evalPairs,
				mode: 'think',
				adapterPath: 'dual.gguf',
				cachePath: join(runDir, 'dualThink.json'),
				fileOrigin,
				page,
				...chunkOption,
			})
			const dualThinkComplete = dualThink.traces.length === evalPairs.length
			if (dualThinkComplete) {
				recordRevisionArmResult(
					'dualThink',
					dualThink.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
			}
			const hasDualDev = hasRevisionDevCaches(bundle, runDir, 'dual')
			const hasSplitDev = hasRevisionDevCaches(bundle, runDir, 'split')
			const threshold = hasDualDev
				? await resolveRevisionThresholdFromDevCaches(bundle, runDir, fileOrigin, undefined, 'dual')
				: hasSplitDev
					? await resolveRevisionThresholdFromDevCaches(
							bundle,
							runDir,
							fileOrigin,
							undefined,
							'split',
						)
					: 0
			if (
				dualThinkComplete &&
				isRevisionStepCacheComplete(join(runDir, 'dualDirect.json'), evalPairs)
			) {
				const dualDirect = await runWebGpuStepArm({
					arm: 'dualDirect',
					pairs: evalPairs,
					mode: 'direct',
					adapterPath: 'dual.gguf',
					cachePath: join(runDir, 'dualDirect.json'),
					fileOrigin,
					page: undefined,
				})
				const dualEscalation = replayRevisionEscalation(
					dualDirect.traces,
					dualThink.traces,
					threshold,
					'dualEscalation',
				)
				recordRevisionArmResult(
					'dualEscalation',
					dualEscalation.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
			}
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: dualThink.digest,
				seed: bundle.seed,
				threshold,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		if (stage === 'eval:dual') {
			const dualDirect = await runWebGpuStepArm({
				arm: 'dualDirect',
				pairs: evalPairs,
				mode: 'direct',
				adapterPath: 'dual.gguf',
				cachePath: join(runDir, 'dualDirect.json'),
				fileOrigin,
				page,
				...chunkOption,
			})
			const dualDirectComplete = dualDirect.traces.length === evalPairs.length
			if (dualDirectComplete) {
				recordRevisionArmResult(
					'dualDirect',
					dualDirect.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
			}
			const dualThink = dualDirectComplete
				? await runWebGpuStepArm({
						arm: 'dualThink',
						pairs: evalPairs,
						mode: 'think',
						adapterPath: 'dual.gguf',
						cachePath: join(runDir, 'dualThink.json'),
						fileOrigin,
						page,
						...chunkOption,
					})
				: undefined
			const dualThinkComplete =
				dualThink !== undefined && dualThink.traces.length === evalPairs.length
			if (dualThink !== undefined && dualThinkComplete) {
				recordRevisionArmResult(
					'dualThink',
					dualThink.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
			}
			const hasDualDev = hasRevisionDevCaches(bundle, runDir, 'dual')
			const hasSplitDev = hasRevisionDevCaches(bundle, runDir, 'split')
			const threshold = hasDualDev
				? await resolveRevisionThresholdFromDevCaches(bundle, runDir, fileOrigin, undefined, 'dual')
				: hasSplitDev
					? await resolveRevisionThresholdFromDevCaches(
							bundle,
							runDir,
							fileOrigin,
							undefined,
							'split',
						)
					: 0
			if (dualThink !== undefined && dualThinkComplete) {
				const dualEscalation = replayRevisionEscalation(
					dualDirect.traces,
					dualThink.traces,
					threshold,
					'dualEscalation',
				)
				recordRevisionArmResult(
					'dualEscalation',
					dualEscalation.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
			}
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: dualDirect.digest,
				seed: bundle.seed,
				threshold,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		if (stage === 'eval:join' || stage === 'eval:joinAdapter') {
			const joinAdapter = await runWebGpuJoinArm({
				arm: 'joinAdapter',
				pairs: evalPairs,
				adapterFile: 'join.gguf',
				cachePath: join(runDir, 'joinAdapter.json'),
				fileOrigin,
				page,
			})
			recordRevisionArmResult(
				'joinAdapter',
				joinAdapter.traces,
				goldByPair,
				tracesByArm,
				scoresByArm,
				arms,
			)
			return {
				version: REVISION_STUDY_VERSION,
				phase,
				timestamp: new Date().toISOString(),
				digest: joinAdapter.digest,
				seed: bundle.seed,
				threshold: 0,
				arms,
				comparisons: [],
				traces: tracesByArm,
			}
		}

		const sft = buildRevisionFinetuneRows(bundle, scanNumbers)
		const directFile = await ensureTrainedRevisionAdapter({
			name: 'direct',
			rows: sft.direct,
			outDir: adapterDir,
			fileOrigin,
			page,
			seed: bundle.seed,
			steps: computeRevisionTrainSteps(sft.direct),
		})
		const thinkFile = await ensureTrainedRevisionAdapter({
			name: 'think',
			rows: sft.think,
			outDir: adapterDir,
			fileOrigin,
			page,
			seed: bundle.seed + 1,
			steps: computeRevisionTrainSteps(sft.think),
		})
		const dualFile = await ensureTrainedRevisionAdapter({
			name: 'dual',
			rows: sft.dual,
			outDir: adapterDir,
			fileOrigin,
			page,
			seed: bundle.seed + 2,
			steps: computeRevisionTrainSteps(sft.dual),
		})
		const joinFile = await ensureTrainedRevisionAdapter({
			name: 'join',
			rows: sft.join,
			outDir: adapterDir,
			fileOrigin,
			page,
			seed: bundle.seed + 3,
			steps: computeRevisionTrainSteps(sft.join),
		})
		const shuffledFile = await ensureTrainedRevisionAdapter({
			name: 'shuffled',
			rows: sft.shuffled,
			outDir: adapterDir,
			fileOrigin,
			page,
			seed: bundle.seed + 4,
			steps: computeRevisionTrainSteps(sft.shuffled),
		})
		const threshold = await resolveRevisionThresholdFromDevCaches(bundle, runDir, fileOrigin, page)
		const directAdapter = await runWebGpuStepArm({
			arm: 'directAdapter',
			pairs: evalPairs,
			mode: 'direct',
			adapterPath: directFile,
			cachePath: join(runDir, 'directAdapter.json'),
			fileOrigin,
			page,
		})
		recordRevisionArmResult(
			'directAdapter',
			directAdapter.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)
		const latestWins = await runWebGpuStepArm({
			arm: 'latestWins',
			pairs: evalPairs,
			mode: 'direct',
			adapterPath: directFile,
			overwrite: true,
			cachePath: join(runDir, 'directAdapter.json'),
			fileOrigin,
			page,
		})
		recordRevisionArmResult(
			'latestWins',
			latestWins.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)
		const thinkAdapter = await runWebGpuStepArm({
			arm: 'thinkAdapter',
			pairs: evalPairs,
			mode: 'think',
			adapterPath: thinkFile,
			cachePath: join(runDir, 'thinkAdapter.json'),
			fileOrigin,
			page,
		})
		recordRevisionArmResult(
			'thinkAdapter',
			thinkAdapter.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)
		const shuffledThink = await runWebGpuStepArm({
			arm: 'shuffledThink',
			pairs: evalPairs,
			mode: 'think',
			adapterPath: shuffledFile,
			cachePath: join(runDir, 'shuffledThink.json'),
			fileOrigin,
			page,
		})
		recordRevisionArmResult(
			'shuffledThink',
			shuffledThink.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)
		const directThenThink = replayRevisionEscalation(
			directAdapter.traces,
			thinkAdapter.traces,
			threshold,
			'directThenThink',
		)
		recordRevisionArmResult(
			'directThenThink',
			directThenThink.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)
		const dualDirect = await runWebGpuStepArm({
			arm: 'dualDirect',
			pairs: evalPairs,
			mode: 'direct',
			adapterPath: dualFile,
			cachePath: join(runDir, 'dualDirect.json'),
			fileOrigin,
			page,
		})
		recordRevisionArmResult(
			'dualDirect',
			dualDirect.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)
		const dualThink = await runWebGpuStepArm({
			arm: 'dualThink',
			pairs: evalPairs,
			mode: 'think',
			adapterPath: dualFile,
			cachePath: join(runDir, 'dualThink.json'),
			fileOrigin,
			page,
		})
		recordRevisionArmResult(
			'dualThink',
			dualThink.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)
		const dualEscalation = replayRevisionEscalation(
			dualDirect.traces,
			dualThink.traces,
			threshold,
			'dualEscalation',
		)
		recordRevisionArmResult(
			'dualEscalation',
			dualEscalation.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)
		const joinAdapter = await runWebGpuJoinArm({
			arm: 'joinAdapter',
			pairs: evalPairs,
			adapterFile: joinFile,
			cachePath: join(runDir, 'joinAdapter.json'),
			fileOrigin,
			page,
		})
		recordRevisionArmResult(
			'joinAdapter',
			joinAdapter.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)

		return writeRevisionReportArtifacts({
			phase,
			digest: directAdapter.digest,
			bundle,
			evalPairs,
			threshold,
			arms,
			scoresByArm,
			tracesByArm,
			runDir,
		})
	} finally {
		await browser.close()
		await vite.close()
		fileServer.close()
	}
}

/** Reads an optional flag value from CLI arguments. */
export function readRevisionFlag(args: readonly string[], flag: string): string | undefined {
	const idx = args.indexOf(flag)
	return idx >= 0 ? args[idx + 1] : undefined
}

/** Executes the `studies/revision/run.ts` CLI entrypoint (`--phase smoke | pilot | full` with optional `--stage`). */
export async function executeRevisionCommand(args: readonly string[]): Promise<void> {
	const rawPhase = readRevisionFlag(args, '--phase') ?? 'smoke'
	if (rawPhase !== 'smoke' && rawPhase !== 'pilot' && rawPhase !== 'full') {
		throw new Error(
			`Unknown phase ${JSON.stringify(rawPhase)}; pass --phase smoke, pilot, or full.`,
		)
	}
	const rawStage = readRevisionFlag(args, '--stage') ?? 'all'
	if (!REVISION_RUN_STAGES.has(rawStage)) {
		throw new Error(`Unknown stage ${JSON.stringify(rawStage)}.`)
	}
	const rawTag = readRevisionFlag(args, '--tag')
	const rawChunk = readRevisionFlag(args, '--chunk')
	const chunk = rawChunk === undefined ? undefined : Number(rawChunk)
	if (chunk !== undefined && (!Number.isInteger(chunk) || chunk <= 0)) {
		throw new Error(`Invalid --chunk value ${JSON.stringify(rawChunk)}; pass a positive integer.`)
	}
	const report = await executeRevisionStudy(rawPhase, rawStage, rawTag, chunk)
	const thinkTraces =
		report.traces.dualThink ?? report.traces.thinkAdapter ?? report.traces.baseThink ?? []
	const thinkSteps = thinkTraces.flatMap((trace) => trace.steps)
	const directTraces =
		report.traces.dualDirect ?? report.traces.directAdapter ?? report.traces.baseDirect ?? []
	const directSteps = directTraces.flatMap((trace) => trace.steps)
	const directArm = report.arms.dualDirect ?? report.arms.directAdapter ?? report.arms.baseDirect
	const thinkArm = report.arms.dualThink ?? report.arms.thinkAdapter ?? report.arms.baseThink
	const closedCount = thinkSteps.filter((step) => step.thought.closed).length
	const drawsObserved = directSteps.filter((step) => step.margin.abstain !== undefined).length
	const dualEscalationRate =
		report.traces.dualDirect !== undefined &&
		report.traces.dualThink !== undefined &&
		report.traces.dualDirect.length > 0
			? Math.round(
					(replayRevisionEscalation(
						report.traces.dualDirect,
						report.traces.dualThink,
						report.threshold,
						'dualEscalation',
					).escalated.length /
						report.traces.dualDirect.length) *
						1000,
				) / 1000
			: undefined
	const traceConsistency =
		thinkTraces.length > 0 ? computeRevisionTraceConsistency(thinkTraces) : undefined
	console.log(
		JSON.stringify(
			{
				phase: report.phase,
				stage: rawStage,
				...(rawTag === undefined ? {} : { tag: rawTag }),
				digest: report.digest,
				threshold: report.threshold,
				pairs: Object.values(report.arms)[0]?.total ?? 0,
				arms: report.arms,
				...(dualEscalationRate === undefined ? {} : { dualEscalationRate }),
				...(traceConsistency === undefined ? {} : { traceConsistency }),
				meanDirectDocMs:
					directSteps.length > 0 && directArm !== undefined
						? Math.round(((directArm.extraction * directArm.total) / directSteps.length) * 100) /
							100
						: 0,
				meanThinkDocMs:
					thinkSteps.length > 0 && thinkArm !== undefined
						? Math.round(((thinkArm.extraction * thinkArm.total) / thinkSteps.length) * 100) / 100
						: 0,
				drawsObserved,
				thinkCloseRate: thinkSteps.length > 0 ? closedCount / thinkSteps.length : 0,
			},
			null,
			2,
		),
	)
}

if (
	process.argv[1] !== undefined &&
	existsSync(process.argv[1]) &&
	resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
	await executeRevisionCommand(process.argv.slice(2))
}
