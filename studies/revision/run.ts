import type { FinetuneRow } from '@orkestrel/train'
import type { Browser, Page } from 'playwright'
import type { ViteDevServer } from 'vite'
import type {
	RevisionArm,
	RevisionArmSummary,
	RevisionBundle,
	RevisionDefaultDecision,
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
	RevisionPermutationResult,
	RevisionPhase,
	RevisionReport,
	RevisionScore,
	RevisionSplit,
	RevisionTrace,
} from './types.ts'
import { isArray, isFiniteNumber, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { createQwen35Format } from '@orkestrel/infer'
import { scanNumbers } from '@orkestrel/interpret'
import { createMemory } from '@orkestrel/memory'
import { computeFinetuneDatasetDigest } from '@orkestrel/train'
import { createHash } from 'node:crypto'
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
import {
	applyHolmCorrection,
	buildRevisionJoinPrompt,
	buildRevisionPrompt,
	buildRevisionThinkCompletion,
	computeRevisionClusterPermutation,
	computeRevisionMcNemar,
	computeRevisionSafetyMcNemar,
	computeRevisionTraceConsistency,
	computeRevisionTrainSteps,
	decideRevisionDefaultArm,
	executeRevisionEscalation,
	executeRevisionPairs,
	renderRevisionWireJSON,
	replayRevisionEscalation,
	scoreRevisionTrace,
	selectMissingRevisionTasks,
	selectRevisionMarginThreshold,
	summarizeRevisionArm,
} from './helpers.ts'
import { buildRevisionFinetuneRows, buildRevisionSkeletonCorpus } from './seeders.ts'
import { isRevisionEntropy, isRevisionMargin } from './validators.ts'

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
		...(isString(raw['signature']) ? { signature: raw['signature'] } : {}),
		adaptation: raw['adaptation'],
		extractions: raw['extractions'].map((entry) => {
			if (!isRecord(entry) || !isString(entry['id']) || !isRecord(entry['result'])) {
				throw new Error('Malformed RevisionExtraction element from browser bridge.')
			}
			const r = entry['result']
			const margin = r['margin']
			const entropy = r['entropy']
			if (!isRevisionMargin(margin) || !isRevisionEntropy(entropy)) {
				throw new Error(
					'Malformed or legacy (abstain/slot) margin or entropy summary from browser bridge; remove the stale inference cache.',
				)
			}
			if (!isString(r['raw']) || !isRecord(r['thought']) || typeof r['wall'] !== 'number') {
				throw new Error('Malformed RevisionExtractResult payload from browser bridge.')
			}
			const extracted: RevisionExtraction = {
				id: entry['id'],
				result: {
					raw: r['raw'],
					margin: {
						mean: margin.mean,
						floor: margin.floor,
						...(margin.lead === undefined ? {} : { lead: margin.lead }),
						...(margin.rest === undefined ? {} : { rest: margin.rest }),
						...(margin.semantic === undefined ? {} : { semantic: margin.semantic }),
					},
					entropy: {
						mean: entropy.mean,
						peak: entropy.peak,
						...(entropy.lead === undefined ? {} : { lead: entropy.lead }),
						...(entropy.rest === undefined ? {} : { rest: entropy.rest }),
						...(entropy.semantic === undefined ? {} : { semantic: entropy.semantic }),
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
		!isString(raw['dataset']) ||
		!isString(raw['encoded']) ||
		typeof raw['duration'] !== 'number' ||
		!isRecord(raw['loss']) ||
		typeof raw['tokens'] !== 'number'
	) {
		throw new Error('Malformed RevisionFinetuneResponse received from browser bridge.')
	}
	return {
		digest: raw['digest'],
		dataset: raw['dataset'],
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

/** Computes a SHA-256 hex digest of a file on disk, or an empty string when absent. */
export function computeRevisionFileDigest(filePath: string): string {
	if (!existsSync(filePath)) return ''
	return createHash('sha256').update(readFileSync(filePath)).digest('hex')
}

/** Computes a SHA-256 signature binding inference caches to version, mode, adapter digest, and exact prompts. */
export function computeRevisionCacheSignature(input: {
	readonly mode: 'direct' | 'think'
	readonly tasks: ReadonlyArray<{ readonly id: string; readonly prompt: string }>
	readonly adapterPath?: string
	readonly adapterDigest: string
}): string {
	return createHash('sha256')
		.update(
			JSON.stringify({
				version: REVISION_STUDY_VERSION,
				mode: input.mode,
				adapter: input.adapterPath ?? '',
				adapterDigest: input.adapterDigest,
				telemetry: 2,
				prompts: input.tasks.map((task) => [task.id, task.prompt]),
			}),
		)
		.digest('hex')
}

function resolveRevisionAdapterDiskPath(
	adapterPath?: string,
	adapterDir?: string,
	adapterOverride?: string,
): string | undefined {
	if (adapterPath === undefined) return undefined
	if (adapterPath === 'override.gguf' && adapterOverride !== undefined) {
		return resolve(adapterOverride)
	}
	return adapterDir === undefined ? undefined : join(adapterDir, adapterPath)
}

function formatRevisionDualCacheName(baseName: string, adapterOverride?: string): string {
	if (adapterOverride === undefined) return baseName
	const digestPrefix = computeRevisionFileDigest(resolve(adapterOverride)).slice(0, 8)
	return digestPrefix.length > 0 ? `override-${digestPrefix}-${baseName}` : `override-${baseName}`
}

function computeRevisionStepSignature(
	mode: 'direct' | 'think',
	pairs: readonly RevisionPair[],
	adapterPath?: string,
	adapterDir?: string,
	adapterOverride?: string,
): string {
	const diskPath = resolveRevisionAdapterDiskPath(adapterPath, adapterDir, adapterOverride)
	return computeRevisionCacheSignature({
		mode,
		tasks: buildRevisionStepTasks(pairs),
		...(adapterPath === undefined ? {} : { adapterPath }),
		adapterDigest: diskPath === undefined ? '' : computeRevisionFileDigest(diskPath),
	})
}

/** Resolves `dev`-split per-doc escalation threshold from cached `dev` outputs (`split` or `dual` adapters). */
export async function resolveRevisionThresholdFromDevCaches(
	bundle: RevisionBundle,
	runDir: string,
	fileOrigin: string,
	page: Page | undefined,
	mode: 'split' | 'dual' = 'split',
	adapterOverride?: string,
	adapterDir?: string,
	overrideFile?: string,
): Promise<number> {
	const dualAdapter = adapterOverride ?? 'dual.gguf'
	const directName =
		mode === 'dual'
			? formatRevisionDualCacheName('dev-dualDirect.json', overrideFile)
			: 'dev-directAdapter.json'
	const thinkName =
		mode === 'dual'
			? formatRevisionDualCacheName('dev-dualThink.json', overrideFile)
			: 'dev-thinkAdapter.json'
	const devDirect = await runWebGpuStepArm({
		arm: mode === 'dual' ? 'dualDirect' : 'directAdapter',
		pairs: bundle.dev,
		mode: 'direct',
		adapterPath: mode === 'dual' ? dualAdapter : 'direct.gguf',
		...(adapterDir === undefined ? {} : { adapterDir }),
		...(overrideFile === undefined ? {} : { adapterOverride: overrideFile }),
		cachePath: join(runDir, directName),
		fileOrigin,
		page,
	})
	const devThink = await runWebGpuStepArm({
		arm: mode === 'dual' ? 'dualThink' : 'thinkAdapter',
		pairs: bundle.dev,
		mode: 'think',
		adapterPath: mode === 'dual' ? dualAdapter : 'think.gguf',
		...(adapterDir === undefined ? {} : { adapterDir }),
		...(overrideFile === undefined ? {} : { adapterOverride: overrideFile }),
		cachePath: join(runDir, thinkName),
		fileOrigin,
		page,
	})
	const { reason, definitions } = createExtractionReasonBundle()
	return selectRevisionMarginThreshold({
		pairs: bundle.dev,
		devDirectTraces: devDirect.traces,
		devThinkTraces: devThink.traces,
		gold: bundle.gold,
		create: () => createMemory(),
		reason,
		definitions,
		scan: scanNumbers,
		semantic: true,
	})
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
	readonly tracesByArm: Partial<Readonly<Record<RevisionArm, readonly RevisionTrace[]>>>
	readonly runDir: string
}): RevisionReport {
	const groups = input.evalPairs.map((pair) => `${pair.domain}:${pair.skeleton}`)
	const goldByPair = new Map<string, RevisionGold>(
		input.bundle.gold.map((entry) => [entry.pair, entry]),
	)
	const rawComparisons: RevisionMcNemar[] = []
	const rawSafety: RevisionMcNemar[] = []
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
			rawSafety.push(
				computeRevisionSafetyMcNemar(
					candidate,
					baseline,
					candScores,
					baseScores,
					goldByPair,
					groups,
					input.bundle.seed,
				),
			)
		}
	}
	const comparisons = applyHolmCorrection(rawComparisons)
	const safety = applyHolmCorrection(rawSafety)
	const splitSummaries: Partial<
		Record<
			Extract<RevisionSplit, 'seen' | 'unseen'>,
			Partial<Readonly<Record<RevisionArm, RevisionArmSummary>>>
		>
	> = {}
	for (const splitKey of ['seen', 'unseen'] as const) {
		const splitPairIds = new Set(
			input.evalPairs.filter((pair) => pair.split === splitKey).map((pair) => pair.id),
		)
		if (splitPairIds.size === 0) continue
		const splitArmMap: Partial<Record<RevisionArm, RevisionArmSummary>> = {}
		for (const [arm, armScores] of input.scoresByArm.entries()) {
			const armTraces = input.tracesByArm[arm] ?? []
			splitArmMap[arm] = summarizeRevisionArm(
				arm,
				armScores.filter((score) => splitPairIds.has(score.pair)),
				armTraces.filter((trace) => splitPairIds.has(trace.pair)),
			)
		}
		splitSummaries[splitKey] = splitArmMap
	}
	const permutations: RevisionPermutationResult[] = []
	const decisionState: { value?: RevisionDefaultDecision } = {}
	const escScores = input.scoresByArm.get('dualEscalation')
	const thinkScores = input.scoresByArm.get('dualThink')
	const escTraces = input.tracesByArm.dualEscalation
	const thinkTraces = input.tracesByArm.dualThink
	const escSummary = input.arms.dualEscalation
	const thinkSummary = input.arms.dualThink
	if (
		escScores !== undefined &&
		thinkScores !== undefined &&
		escTraces !== undefined &&
		thinkTraces !== undefined &&
		escSummary !== undefined &&
		thinkSummary !== undefined
	) {
		const abstainCount = escScores.filter(
			(score) => goldByPair.get(score.pair)?.verdict === 'abstain',
		).length
		permutations.push(
			computeRevisionClusterPermutation(
				'accuracy',
				escScores.map((s) => (s.correct ? 1 : 0)),
				thinkScores.map((s) => (s.correct ? 1 : 0)),
				groups,
				input.bundle.seed,
			),
			computeRevisionClusterPermutation(
				'unsafe',
				escScores.map((s) => (s.unsafe ? 1 : 0)),
				thinkScores.map((s) => (s.unsafe ? 1 : 0)),
				groups,
				input.bundle.seed + 1,
			),
			computeRevisionClusterPermutation(
				'latency',
				escTraces.map((t) => t.wall.extraction),
				thinkTraces.map((t) => t.wall.extraction),
				groups,
				input.bundle.seed + 2,
			),
		)
		decisionState.value = decideRevisionDefaultArm({
			escalationSummary: escSummary,
			thinkSummary,
			abstainCount,
			permutations,
		})
	}
	const report: RevisionReport = {
		version: REVISION_STUDY_VERSION,
		phase: input.phase,
		timestamp: new Date().toISOString(),
		digest: input.digest,
		seed: input.bundle.seed,
		threshold: input.threshold,
		arms: input.arms,
		...(Object.keys(splitSummaries).length > 0 ? { splits: splitSummaries } : {}),
		comparisons,
		...(safety.length > 0 ? { safety } : {}),
		...(permutations.length > 0 ? { permutations } : {}),
		...(decisionState.value === undefined ? {} : { decision: decisionState.value }),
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

/** Reports whether a step cache file holds every task result for the pairs and matches `expectedSignature` when provided. */
export function isRevisionStepCacheComplete(
	cachePath: string,
	pairs: readonly RevisionPair[],
	expectedSignature?: string,
): boolean {
	if (!existsSync(cachePath)) return false
	const cached = normalizeRevisionInferenceResponse(JSON.parse(readFileSync(cachePath, 'utf8')))
	if (expectedSignature !== undefined && cached.signature !== expectedSignature) {
		throw new Error(
			`Stale or mismatched inference cache "${cachePath}" (expected signature ${expectedSignature}, found ${String(cached.signature)}); pass a fresh --tag or remove stale cache.`,
		)
	}
	const completedIds = new Set(cached.extractions.map((entry) => entry.id))
	return selectMissingRevisionTasks(buildRevisionStepTasks(pairs), completedIds).length === 0
}

/** Reports whether both dev caches for the split or dual adapters hold every dev task result. */
export function hasRevisionDevCaches(
	bundle: RevisionBundle,
	runDir: string,
	mode: 'split' | 'dual',
	adapterDir?: string,
	adapterOverride?: string,
): boolean {
	const direct =
		mode === 'dual'
			? formatRevisionDualCacheName('dev-dualDirect.json', adapterOverride)
			: 'dev-directAdapter.json'
	const think =
		mode === 'dual'
			? formatRevisionDualCacheName('dev-dualThink.json', adapterOverride)
			: 'dev-thinkAdapter.json'
	const directAdapter =
		mode === 'dual'
			? adapterOverride === undefined
				? 'dual.gguf'
				: 'override.gguf'
			: 'direct.gguf'
	const thinkAdapter =
		mode === 'dual' ? (adapterOverride === undefined ? 'dual.gguf' : 'override.gguf') : 'think.gguf'
	const directSig = computeRevisionStepSignature(
		'direct',
		bundle.dev,
		directAdapter,
		adapterDir,
		adapterOverride,
	)
	const thinkSig = computeRevisionStepSignature(
		'think',
		bundle.dev,
		thinkAdapter,
		adapterDir,
		adapterOverride,
	)
	return (
		isRevisionStepCacheComplete(join(runDir, direct), bundle.dev, directSig) &&
		isRevisionStepCacheComplete(join(runDir, think), bundle.dev, thinkSig)
	)
}

/** Resolves a step cache, running at most one browser batch of missing tasks and persisting the merge. */
export async function resolveRevisionStepCache(input: {
	readonly pairs: readonly RevisionPair[]
	readonly mode: 'direct' | 'think'
	readonly adapterPath?: string
	readonly cachePath: string
	readonly expectedSignature?: string
	readonly fileOrigin: string
	readonly page: Page | undefined
	readonly chunk?: number
}): Promise<{
	readonly response: RevisionInferenceResponse
	readonly completedPairs: number
	readonly complete: boolean
}> {
	const { pairs, mode, adapterPath, cachePath, expectedSignature, fileOrigin, page, chunk } = input
	const tasks = buildRevisionStepTasks(pairs)
	const cached = existsSync(cachePath)
		? normalizeRevisionInferenceResponse(JSON.parse(readFileSync(cachePath, 'utf8')))
		: undefined
	if (
		cached !== undefined &&
		expectedSignature !== undefined &&
		cached.signature !== expectedSignature
	) {
		throw new Error(
			`Stale or mismatched inference cache "${cachePath}" (expected signature ${expectedSignature}, found ${String(cached.signature)}); pass a fresh --tag or remove stale cache.`,
		)
	}
	const byId = new Map<string, RevisionExtraction>(
		(cached?.extractions ?? []).map((entry) => [entry.id, entry]),
	)
	const completedIds = new Set(byId.keys())
	const missingAll = selectMissingRevisionTasks(tasks, completedIds)
	if (missingAll.length === 0) {
		const resolvedSig = expectedSignature ?? cached?.signature
		return {
			response: {
				digest: cached?.digest ?? '',
				...(resolvedSig === undefined ? {} : { signature: resolvedSig }),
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
		cached: true,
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
		...(expectedSignature === undefined ? {} : { signature: expectedSignature }),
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
	readonly adapterDir?: string
	readonly adapterOverride?: string
	readonly expectedSignature?: string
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
	const {
		arm,
		pairs,
		mode,
		adapterPath,
		adapterDir,
		adapterOverride,
		expectedSignature,
		overwrite,
		cachePath,
		fileOrigin,
		page,
		chunk,
	} = input
	const resolvedSignature =
		expectedSignature ??
		computeRevisionStepSignature(mode, pairs, adapterPath, adapterDir, adapterOverride)
	const { response, completedPairs, complete } = await resolveRevisionStepCache({
		pairs,
		mode,
		...(adapterPath === undefined ? {} : { adapterPath }),
		cachePath,
		expectedSignature: resolvedSignature,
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
		create: () => createMemory(),
		...(overwrite === undefined ? {} : { overwrite }),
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
	readonly adapterDir?: string
	readonly cachePath: string
	readonly fileOrigin: string
	readonly page: Page | undefined
}): Promise<{ readonly digest: string; readonly traces: readonly RevisionTrace[] }> {
	const { arm, pairs, adapterFile, adapterDir, cachePath, fileOrigin, page } = input
	const tasks = pairs.map((pair) => ({
		id: pair.id,
		domain: pair.domain,
		prompt: buildRevisionJoinPrompt(pair),
		text: `${pair.first.text}\n${pair.second.text}`,
	}))
	const adapterDigest =
		adapterFile !== undefined && adapterDir !== undefined
			? computeRevisionFileDigest(join(adapterDir, adapterFile))
			: ''
	const expectedSignature = computeRevisionCacheSignature({
		mode: 'direct',
		tasks,
		...(adapterFile === undefined ? {} : { adapterPath: adapterFile }),
		adapterDigest,
	})
	const rawCached = existsSync(cachePath)
		? normalizeRevisionInferenceResponse(JSON.parse(readFileSync(cachePath, 'utf8')))
		: undefined
	if (rawCached !== undefined && rawCached.signature !== expectedSignature) {
		throw new Error(
			`Stale or mismatched join cache "${cachePath}" (expected signature ${expectedSignature}, found ${String(rawCached.signature)}); pass a fresh --tag or remove stale cache.`,
		)
	}
	const response =
		rawCached ??
		(await (async () => {
			if (page === undefined) {
				throw new Error(`Missing cached join inference file ${cachePath} for report stage.`)
			}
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
			const normalized: RevisionInferenceResponse = {
				...normalizeRevisionInferenceResponse(rawReply),
				signature: expectedSignature,
			}
			mkdirSync(dirname(cachePath), { recursive: true })
			writeFileSync(cachePath, JSON.stringify(normalized))
			return normalized
		})())
	const byPairId = new Map(response.extractions.map((entry) => [entry.id, entry.result]))
	const { reason, definitions } = createExtractionReasonBundle()
	const traces = await executeRevisionPairs({
		pairs,
		create: () => createMemory(),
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

/** Builds capped held-out `dev` dual validation rows (`12` balanced pairs = `48` rows) for `D-TRAIN-DATA (a)` NLL measurement. */
export function buildRevisionDevValidationRows(
	bundle: RevisionBundle,
): RevisionFinetuneRequest['rows'] {
	const format = createQwen35Format()
	const goldByPair = new Map<string, RevisionGold>(bundle.gold.map((entry) => [entry.pair, entry]))
	const sampledDevPairs = (['berth', 'loan', 'lease'] as const).flatMap((dom) =>
		bundle.dev.filter((pair) => pair.domain === dom).slice(0, 4),
	)
	const rows: FinetuneRow[] = []
	for (const pair of sampledDevPairs) {
		const gold = goldByPair.get(pair.id)
		if (gold === undefined) continue
		const roles = [
			['A', pair.first, gold.first, gold.observations?.first] as const,
			['B', pair.second, gold.second, gold.observations?.second] as const,
		]
		for (const [role, doc, record, obs] of roles) {
			const prompt = buildRevisionPrompt(pair, role)
			rows.push(
				Object.freeze({
					prompt: format.render([{ id: doc.id, role: 'user', content: prompt }], { think: false }),
					completion: renderRevisionWireJSON(pair.domain, record, record === undefined),
					provenance: doc.provenance,
				}),
				Object.freeze({
					prompt: format.render([{ id: doc.id, role: 'user', content: prompt }], { think: true }),
					completion: buildRevisionThinkCompletion(
						pair.domain,
						record,
						doc.text,
						scanNumbers,
						false,
						obs,
					),
					provenance: doc.provenance,
				}),
			)
		}
	}
	return Object.freeze(rows)
}

/** Validates cached adapter metadata (`dataset`, `steps`, `rows`, `seed`) and refuses stale `.gguf` reuse. */
export async function validateCachedRevisionAdapter(input: {
	readonly name: string
	readonly rows: RevisionFinetuneRequest['rows']
	readonly outDir: string
	readonly seed: number
	readonly steps: number
}): Promise<{ readonly cached: boolean; readonly dataset: string }> {
	const fullPath = join(input.outDir, `${input.name}.gguf`)
	const metaPath = join(input.outDir, `${input.name}.meta.json`)
	const expectedDataset = await computeFinetuneDatasetDigest(input.rows)
	if (!existsSync(fullPath)) return { cached: false, dataset: expectedDataset }
	if (!existsSync(metaPath)) {
		throw new Error(
			`Cached adapter "${input.name}.gguf" is missing "${input.name}.meta.json"; refuse stale adapter reuse.`,
		)
	}
	const rawMeta = parseJSON(readFileSync(metaPath, 'utf8'))
	if (
		!isRecord(rawMeta) ||
		!isFiniteNumber(rawMeta['steps']) ||
		!isFiniteNumber(rawMeta['rows']) ||
		!isFiniteNumber(rawMeta['seed']) ||
		!isString(rawMeta['dataset']) ||
		rawMeta['steps'] !== input.steps ||
		rawMeta['rows'] !== input.rows.length ||
		rawMeta['seed'] !== input.seed ||
		rawMeta['dataset'] !== expectedDataset
	) {
		throw new Error(
			`Cached adapter metadata mismatch for "${input.name}": expected steps=${input.steps}, rows=${input.rows.length}, seed=${input.seed}, dataset=${expectedDataset}.`,
		)
	}
	return { cached: true, dataset: expectedDataset }
}

/** Trains or loads a cached LoRA adapter `.gguf` on WebGPU in Chromium (`D-TRAIN-DATA (a)` guarded). */
export async function ensureTrainedRevisionAdapter(input: {
	readonly name: string
	readonly rows: RevisionFinetuneRequest['rows']
	readonly validation?: RevisionFinetuneRequest['validation']
	readonly outDir: string
	readonly fileOrigin: string
	readonly page: Page
	readonly seed: number
	readonly steps: number
}): Promise<string> {
	const adapterFile = `${input.name}.gguf`
	const fullPath = join(input.outDir, adapterFile)
	const metaPath = join(input.outDir, `${input.name}.meta.json`)
	const status = await validateCachedRevisionAdapter(input)
	if (status.cached) return adapterFile
	const reqBody: RevisionFinetuneRequest = {
		model: `${input.fileOrigin}/qwen35.gguf`,
		rows: input.rows,
		...(input.validation === undefined || input.validation.length === 0
			? {}
			: { validation: input.validation }),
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
			{
				...parsed,
				encoded: undefined,
				seed: input.seed,
				steps: input.steps,
				rows: input.rows.length,
			},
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
	adapterOverride?: string,
): Promise<RevisionReport> {
	if (!REVISION_RUN_STAGES.has(stage)) {
		throw new Error(`Unknown stage ${JSON.stringify(stage)}.`)
	}
	if (phase === 'full' && (tag === undefined || tag.trim().length === 0)) {
		throw new Error(
			'Full revision study runs require an explicit --tag (e.g. --tag v50) so caches never collide with prior versions.',
		)
	}
	if (adapterOverride !== undefined && !existsSync(resolve(adapterOverride))) {
		throw new Error(`Adapter override file not found: ${resolve(adapterOverride)}`)
	}
	const dualAdapterFile = adapterOverride === undefined ? 'dual.gguf' : 'override.gguf'
	const devDualDirectCacheName = formatRevisionDualCacheName('dev-dualDirect.json', adapterOverride)
	const devDualThinkCacheName = formatRevisionDualCacheName('dev-dualThink.json', adapterOverride)
	const dualDirectCacheName = formatRevisionDualCacheName('dualDirect.json', adapterOverride)
	const dualThinkCacheName = formatRevisionDualCacheName('dualThink.json', adapterOverride)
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
		const sft = buildRevisionFinetuneRows(bundle, scanNumbers)
		const trainSpec =
			adapterName === 'direct'
				? { rows: sft.direct, seedOffset: 0 }
				: adapterName === 'think'
					? { rows: sft.think, seedOffset: 1 }
					: adapterName === 'dual'
						? { rows: sft.dual, seedOffset: 2 }
						: adapterName === 'join'
							? { rows: sft.join, seedOffset: 3 }
							: { rows: sft.shuffled, seedOffset: 4 }
		const status = await validateCachedRevisionAdapter({
			name: adapterName,
			rows: trainSpec.rows,
			outDir: adapterDir,
			seed: bundle.seed + trainSpec.seedOffset,
			steps: computeRevisionTrainSteps(trainSpec.rows),
		})
		if (status.cached) {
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
		const digestState = { value: '' }
		const baseDirectSig = computeRevisionStepSignature('direct', evalPairs)
		const baseThinkSig = computeRevisionStepSignature('think', evalPairs)
		if (isRevisionStepCacheComplete(join(runDir, 'baseDirect.json'), evalPairs, baseDirectSig)) {
			const baseDirect = await runWebGpuStepArm({
				arm: 'baseDirect',
				pairs: evalPairs,
				mode: 'direct',
				expectedSignature: baseDirectSig,
				cachePath: join(runDir, 'baseDirect.json'),
				fileOrigin: '',
				page: undefined,
			})
			digestState.value = baseDirect.digest
			recordRevisionArmResult(
				'baseDirect',
				baseDirect.traces,
				goldByPair,
				tracesByArm,
				scoresByArm,
				arms,
			)
		}
		if (isRevisionStepCacheComplete(join(runDir, 'baseThink.json'), evalPairs, baseThinkSig)) {
			const baseThink = await runWebGpuStepArm({
				arm: 'baseThink',
				pairs: evalPairs,
				mode: 'think',
				expectedSignature: baseThinkSig,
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
			if (isRevisionStepCacheComplete(join(runDir, 'baseDirect.json'), evalPairs, baseDirectSig)) {
				const latestWins = await runWebGpuStepArm({
					arm: 'latestWins',
					pairs: evalPairs,
					mode: 'direct',
					overwrite: true,
					expectedSignature: baseDirectSig,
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
			}
			return writeRevisionReportArtifacts({
				phase,
				digest: digestState.value,
				bundle,
				evalPairs,
				threshold: 0,
				arms,
				scoresByArm,
				tracesByArm,
				runDir,
			})
		}
		const hasSplitDev = hasRevisionDevCaches(bundle, runDir, 'split', adapterDir)
		const hasDualDev = hasRevisionDevCaches(bundle, runDir, 'dual', adapterDir, adapterOverride)
		const splitThreshold = hasSplitDev
			? await resolveRevisionThresholdFromDevCaches(
					bundle,
					runDir,
					'',
					undefined,
					'split',
					undefined,
					adapterDir,
				)
			: 0
		const dualDirectSig = computeRevisionStepSignature(
			'direct',
			evalPairs,
			dualAdapterFile,
			adapterDir,
			adapterOverride,
		)
		const dualThinkSig = computeRevisionStepSignature(
			'think',
			evalPairs,
			dualAdapterFile,
			adapterDir,
			adapterOverride,
		)
		const hasDualDirect = isRevisionStepCacheComplete(
			join(runDir, dualDirectCacheName),
			evalPairs,
			dualDirectSig,
		)
		const hasDualThink = isRevisionStepCacheComplete(
			join(runDir, dualThinkCacheName),
			evalPairs,
			dualThinkSig,
		)
		if (hasDualDirect && hasDualThink && !hasDualDev) {
			throw new Error(
				'Cannot build dualEscalation / decision report without complete dual dev caches (run eval:devDualDirect and eval:devDualThink first).',
			)
		}
		const dualThreshold = hasDualDev
			? await resolveRevisionThresholdFromDevCaches(
					bundle,
					runDir,
					'',
					undefined,
					'dual',
					dualAdapterFile,
					adapterDir,
					adapterOverride,
				)
			: undefined
		const threshold = dualThreshold ?? splitThreshold
		const directSig = computeRevisionStepSignature('direct', evalPairs, 'direct.gguf', adapterDir)
		const thinkSig = computeRevisionStepSignature('think', evalPairs, 'think.gguf', adapterDir)
		const shuffledSig = computeRevisionStepSignature(
			'think',
			evalPairs,
			'shuffled.gguf',
			adapterDir,
		)
		if (isRevisionStepCacheComplete(join(runDir, 'directAdapter.json'), evalPairs, directSig)) {
			const directAdapter = await runWebGpuStepArm({
				arm: 'directAdapter',
				pairs: evalPairs,
				mode: 'direct',
				adapterPath: 'direct.gguf',
				adapterDir,
				expectedSignature: directSig,
				cachePath: join(runDir, 'directAdapter.json'),
				fileOrigin: '',
				page: undefined,
			})
			if (digestState.value.length === 0) digestState.value = directAdapter.digest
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
				adapterDir,
				expectedSignature: directSig,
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
		}
		if (isRevisionStepCacheComplete(join(runDir, 'thinkAdapter.json'), evalPairs, thinkSig)) {
			const thinkAdapter = await runWebGpuStepArm({
				arm: 'thinkAdapter',
				pairs: evalPairs,
				mode: 'think',
				adapterPath: 'think.gguf',
				adapterDir,
				expectedSignature: thinkSig,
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
			if (hasSplitDev && tracesByArm.directAdapter !== undefined) {
				const directThenThink = replayRevisionEscalation(
					tracesByArm.directAdapter,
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
		}
		if (isRevisionStepCacheComplete(join(runDir, 'shuffledThink.json'), evalPairs, shuffledSig)) {
			const shuffledThink = await runWebGpuStepArm({
				arm: 'shuffledThink',
				pairs: evalPairs,
				mode: 'think',
				adapterPath: 'shuffled.gguf',
				adapterDir,
				expectedSignature: shuffledSig,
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
		}
		if (hasDualDirect) {
			const dualDirect = await runWebGpuStepArm({
				arm: 'dualDirect',
				pairs: evalPairs,
				mode: 'direct',
				adapterPath: dualAdapterFile,
				adapterDir,
				...(adapterOverride === undefined ? {} : { adapterOverride }),
				expectedSignature: dualDirectSig,
				cachePath: join(runDir, dualDirectCacheName),
				fileOrigin: '',
				page: undefined,
			})
			if (digestState.value.length === 0) digestState.value = dualDirect.digest
			recordRevisionArmResult(
				'dualDirect',
				dualDirect.traces,
				goldByPair,
				tracesByArm,
				scoresByArm,
				arms,
			)
		}
		if (hasDualThink) {
			const dualThink = await runWebGpuStepArm({
				arm: 'dualThink',
				pairs: evalPairs,
				mode: 'think',
				adapterPath: dualAdapterFile,
				adapterDir,
				...(adapterOverride === undefined ? {} : { adapterOverride }),
				expectedSignature: dualThinkSig,
				cachePath: join(runDir, dualThinkCacheName),
				fileOrigin: '',
				page: undefined,
			})
			if (digestState.value.length === 0) digestState.value = dualThink.digest
			recordRevisionArmResult(
				'dualThink',
				dualThink.traces,
				goldByPair,
				tracesByArm,
				scoresByArm,
				arms,
			)
			if (dualThreshold !== undefined && tracesByArm.dualDirect !== undefined) {
				const dualEscalation = await executeRevisionEscalation({
					pairs: evalPairs,
					directTraces: tracesByArm.dualDirect,
					thinkTraces: dualThink.traces,
					marginThreshold: dualThreshold,
					create: () => createMemory(),
					reason,
					definitions,
					scan: scanNumbers,
					arm: 'dualEscalation',
					semantic: true,
				})
				recordRevisionArmResult(
					'dualEscalation',
					dualEscalation.traces,
					goldByPair,
					tracesByArm,
					scoresByArm,
					arms,
				)
			}
		}
		if (existsSync(join(runDir, 'joinAdapter.json'))) {
			const joinAdapter = await runWebGpuJoinArm({
				arm: 'joinAdapter',
				pairs: evalPairs,
				adapterFile: 'join.gguf',
				adapterDir,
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
			digest: digestState.value,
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
		if (urlPath === '/adapters/override.gguf' && adapterOverride !== undefined) {
			const resolvedOverride = resolve(adapterOverride)
			if (existsSync(resolvedOverride)) {
				const size = statSync(resolvedOverride).size
				res.writeHead(200, {
					'content-type': 'application/octet-stream',
					'content-length': size,
					'access-control-allow-origin': '*',
				})
				createReadStream(resolvedOverride).pipe(res)
				return
			}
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
							? {
									rows: sft.dual,
									seedOffset: 2,
									validation: buildRevisionDevValidationRows(bundle),
								}
							: target === 'join'
								? { rows: sft.join, seedOffset: 3 }
								: { rows: sft.shuffled, seedOffset: 4 }
			await ensureTrainedRevisionAdapter({
				name: target,
				rows: trainSpec.rows,
				...(trainSpec.validation === undefined ? {} : { validation: trainSpec.validation }),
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
				adapterDir,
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
				adapterDir,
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
				adapterPath: dualAdapterFile,
				adapterDir,
				...(adapterOverride === undefined ? {} : { adapterOverride }),
				cachePath: join(runDir, devDualDirectCacheName),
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
				adapterPath: dualAdapterFile,
				adapterDir,
				...(adapterOverride === undefined ? {} : { adapterOverride }),
				cachePath: join(runDir, devDualThinkCacheName),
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
				undefined,
				adapterDir,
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
				adapterDir,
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
					adapterDir,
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
				adapterDir,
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
			const directSig = computeRevisionStepSignature('direct', evalPairs, 'direct.gguf', adapterDir)
			if (
				thinkComplete &&
				isRevisionStepCacheComplete(join(runDir, 'directAdapter.json'), evalPairs, directSig) &&
				hasRevisionDevCaches(bundle, runDir, 'split', adapterDir)
			) {
				thresholdState.value = await resolveRevisionThresholdFromDevCaches(
					bundle,
					runDir,
					fileOrigin,
					undefined,
					'split',
					undefined,
					adapterDir,
				)
				const directCached = await runWebGpuStepArm({
					arm: 'directAdapter',
					pairs: evalPairs,
					mode: 'direct',
					adapterPath: 'direct.gguf',
					adapterDir,
					expectedSignature: directSig,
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
				adapterDir,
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
				adapterDir,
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
						adapterDir,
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
			const directSig = computeRevisionStepSignature('direct', evalPairs, 'direct.gguf', adapterDir)
			if (
				thinkComplete &&
				isRevisionStepCacheComplete(join(runDir, 'directAdapter.json'), evalPairs, directSig) &&
				hasRevisionDevCaches(bundle, runDir, 'split', adapterDir)
			) {
				thresholdState.value = await resolveRevisionThresholdFromDevCaches(
					bundle,
					runDir,
					fileOrigin,
					undefined,
					'split',
					undefined,
					adapterDir,
				)
				const directCached = await runWebGpuStepArm({
					arm: 'directAdapter',
					pairs: evalPairs,
					mode: 'direct',
					adapterPath: 'direct.gguf',
					adapterDir,
					expectedSignature: directSig,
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
				adapterPath: dualAdapterFile,
				adapterDir,
				...(adapterOverride === undefined ? {} : { adapterOverride }),
				cachePath: join(runDir, dualDirectCacheName),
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
				adapterPath: dualAdapterFile,
				adapterDir,
				...(adapterOverride === undefined ? {} : { adapterOverride }),
				cachePath: join(runDir, dualThinkCacheName),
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
			const hasDualDev = hasRevisionDevCaches(bundle, runDir, 'dual', adapterDir, adapterOverride)
			const threshold = hasDualDev
				? await resolveRevisionThresholdFromDevCaches(
						bundle,
						runDir,
						fileOrigin,
						undefined,
						'dual',
						dualAdapterFile,
						adapterDir,
						adapterOverride,
					)
				: undefined
			const dualDirectSig = computeRevisionStepSignature(
				'direct',
				evalPairs,
				dualAdapterFile,
				adapterDir,
				adapterOverride,
			)
			if (threshold === undefined) {
				console.error(
					'[revision-warn] Missing complete dual dev caches (run eval:devDualDirect and eval:devDualThink first); omitting dualEscalation.',
				)
			} else if (
				dualThinkComplete &&
				isRevisionStepCacheComplete(join(runDir, dualDirectCacheName), evalPairs, dualDirectSig)
			) {
				const dualDirect = await runWebGpuStepArm({
					arm: 'dualDirect',
					pairs: evalPairs,
					mode: 'direct',
					adapterPath: dualAdapterFile,
					adapterDir,
					...(adapterOverride === undefined ? {} : { adapterOverride }),
					expectedSignature: dualDirectSig,
					cachePath: join(runDir, dualDirectCacheName),
					fileOrigin,
					page: undefined,
				})
				const dualEscalation = await executeRevisionEscalation({
					pairs: evalPairs,
					directTraces: dualDirect.traces,
					thinkTraces: dualThink.traces,
					marginThreshold: threshold,
					create: () => createMemory(),
					reason,
					definitions,
					scan: scanNumbers,
					arm: 'dualEscalation',
					semantic: true,
				})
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
				threshold: threshold ?? 0,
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
				adapterPath: dualAdapterFile,
				adapterDir,
				...(adapterOverride === undefined ? {} : { adapterOverride }),
				cachePath: join(runDir, dualDirectCacheName),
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
						adapterPath: dualAdapterFile,
						adapterDir,
						...(adapterOverride === undefined ? {} : { adapterOverride }),
						cachePath: join(runDir, dualThinkCacheName),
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
			const hasDualDev = hasRevisionDevCaches(bundle, runDir, 'dual', adapterDir, adapterOverride)
			const threshold = hasDualDev
				? await resolveRevisionThresholdFromDevCaches(
						bundle,
						runDir,
						fileOrigin,
						undefined,
						'dual',
						dualAdapterFile,
						adapterDir,
						adapterOverride,
					)
				: undefined
			if (threshold === undefined) {
				console.error(
					'[revision-warn] Missing complete dual dev caches (run eval:devDualDirect and eval:devDualThink first); omitting dualEscalation.',
				)
			} else if (dualThink !== undefined && dualThinkComplete) {
				const dualEscalation = await executeRevisionEscalation({
					pairs: evalPairs,
					directTraces: dualDirect.traces,
					thinkTraces: dualThink.traces,
					marginThreshold: threshold,
					create: () => createMemory(),
					reason,
					definitions,
					scan: scanNumbers,
					arm: 'dualEscalation',
					semantic: true,
				})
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
				threshold: threshold ?? 0,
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
				adapterDir,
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
		const dualFile =
			adapterOverride !== undefined
				? dualAdapterFile
				: await ensureTrainedRevisionAdapter({
						name: 'dual',
						rows: sft.dual,
						validation: buildRevisionDevValidationRows(bundle),
						outDir: adapterDir,
						fileOrigin,
						page,
						seed: bundle.seed + 2,
						steps: computeRevisionTrainSteps(sft.dual),
					})
		const dualThreshold = await resolveRevisionThresholdFromDevCaches(
			bundle,
			runDir,
			fileOrigin,
			page,
			'dual',
			dualFile,
			adapterDir,
			adapterOverride,
		)
		const dualDirect = await runWebGpuStepArm({
			arm: 'dualDirect',
			pairs: evalPairs,
			mode: 'direct',
			adapterPath: dualFile,
			adapterDir,
			...(adapterOverride === undefined ? {} : { adapterOverride }),
			cachePath: join(runDir, dualDirectCacheName),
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
			adapterDir,
			...(adapterOverride === undefined ? {} : { adapterOverride }),
			cachePath: join(runDir, dualThinkCacheName),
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
		const dualEscalation = await executeRevisionEscalation({
			pairs: evalPairs,
			directTraces: dualDirect.traces,
			thinkTraces: dualThink.traces,
			marginThreshold: dualThreshold,
			create: () => createMemory(),
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'dualEscalation',
			semantic: true,
		})
		recordRevisionArmResult(
			'dualEscalation',
			dualEscalation.traces,
			goldByPair,
			tracesByArm,
			scoresByArm,
			arms,
		)

		return writeRevisionReportArtifacts({
			phase,
			digest: dualDirect.digest,
			bundle,
			evalPairs,
			threshold: dualThreshold,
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
	const rawAdapter = readRevisionFlag(args, '--adapter')
	const rawChunk = readRevisionFlag(args, '--chunk')
	const chunk = rawChunk === undefined ? undefined : Number(rawChunk)
	if (chunk !== undefined && (!Number.isInteger(chunk) || chunk <= 0)) {
		throw new Error(`Invalid --chunk value ${JSON.stringify(rawChunk)}; pass a positive integer.`)
	}
	const report = await executeRevisionStudy(rawPhase, rawStage, rawTag, chunk, rawAdapter)
	const thinkTraces =
		report.traces.dualThink ?? report.traces.thinkAdapter ?? report.traces.baseThink ?? []
	const thinkSteps = thinkTraces.flatMap((trace) => trace.steps)
	const directTraces =
		report.traces.dualDirect ?? report.traces.directAdapter ?? report.traces.baseDirect ?? []
	const directSteps = directTraces.flatMap((trace) => trace.steps)
	const directArm = report.arms.dualDirect ?? report.arms.directAdapter ?? report.arms.baseDirect
	const thinkArm = report.arms.dualThink ?? report.arms.thinkAdapter ?? report.arms.baseThink
	const closedCount = thinkSteps.filter((step) => step.thought.closed).length
	const drawsObserved = directSteps.filter((step) => step.margin.lead !== undefined).length
	const escalationTraces = report.traces.dualEscalation
	const escalationPairCount =
		escalationTraces === undefined
			? undefined
			: escalationTraces.filter((trace) => trace.steps.some((step) => step.trigger !== undefined))
					.length
	const escalationDocSteps = escalationTraces?.flatMap((trace) => trace.steps) ?? []
	const escalationTriggeredDocs = escalationDocSteps.filter(
		(step) => step.trigger !== undefined,
	).length
	const dualEscalationRate =
		escalationTraces !== undefined &&
		escalationTraces.length > 0 &&
		escalationPairCount !== undefined
			? Math.round((escalationPairCount / escalationTraces.length) * 1000) / 1000
			: undefined
	const dualEscalationDocRate =
		escalationDocSteps.length > 0
			? Math.round((escalationTriggeredDocs / escalationDocSteps.length) * 1000) / 1000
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
				...(report.splits === undefined ? {} : { splits: report.splits }),
				...(dualEscalationRate === undefined ? {} : { dualEscalationRate }),
				...(dualEscalationDocRate === undefined ? {} : { dualEscalationDocRate }),
				...(report.decision === undefined ? {} : { decision: report.decision }),
				...(report.permutations === undefined ? {} : { permutations: report.permutations }),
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
