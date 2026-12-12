import type { FinetuneRow } from '@orkestrel/train'
import type { IncomingMessage, ServerResponse } from 'node:http'
import type { Browser, Page } from 'playwright'
import type { ViteDevServer } from 'vite'
import type {
	RevisionAbstentionRoute,
	RevisionAdapterCheckOptions,
	RevisionAdapterCheckResult,
	RevisionAdapterTrainOptions,
	RevisionArm,
	RevisionArmRun,
	RevisionBundle,
	RevisionCacheSignatureOptions,
	RevisionCalibrationMode,
	RevisionDocument,
	RevisionEscalationTrigger,
	RevisionExtraction,
	RevisionFileServerHandle,
	RevisionFileServerOptions,
	RevisionFileServerRoutes,
	RevisionFinetuneRequest,
	RevisionFinetuneResponse,
	RevisionGold,
	RevisionInferenceRequest,
	RevisionInferenceResponse,
	RevisionInferenceTask,
	RevisionJoinArm,
	RevisionJoinArmOptions,
	RevisionJoinArmResult,
	RevisionJoinRequestOptions,
	RevisionModelRoute,
	RevisionPair,
	RevisionPhase,
	RevisionReport,
	RevisionReportOptions,
	RevisionStageReportInput,
	RevisionStepArmOptions,
	RevisionStepArmResult,
	RevisionStepCacheOptions,
	RevisionStepCacheResult,
	RevisionStudyContext,
	RevisionStudyContextOptions,
	RevisionTabulatedArms,
	RevisionTrace,
	RevisionTracePair,
	RevisionTrainSpec,
} from './types.ts'
import { isFiniteNumber, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { createQwen35Format, InferError } from '@orkestrel/infer'
import { createFileSource, createRangeHandler } from '@orkestrel/infer/server'
import { scanNumbers } from '@orkestrel/interpret'
import { createMemory } from '@orkestrel/memory'
import { computeFinetuneDatasetDigest } from '@orkestrel/train'
import { createHash } from 'node:crypto'
import { once } from 'node:events'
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
	REVISION_ACTIVE_ARMS,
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
	REVISION_V53_ESCALATION_TRIGGERS,
} from './constants.ts'
import {
	applyHolmCorrection,
	buildRevisionJoinPrompt,
	buildRevisionPrompt,
	buildRevisionThinkCompletion,
	computeRevisionBatchContext,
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
	resolveRevisionCluster,
	scoreRevisionTrace,
	selectMissingRevisionTasks,
	selectRevisionMarginThreshold,
	splitRevisionThinkCompletion,
	summarizeRevisionArm,
} from './helpers.ts'
import { parseRevisionFinetuneResponse, parseRevisionInferenceResponse } from './parsers.ts'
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

/** Pairs one evaluated arm with its digest and traces. */
export function buildRevisionArmRun(
	arm: RevisionArm,
	digest: string,
	traces: readonly RevisionTrace[],
): RevisionArmRun {
	return { arm, digest, traces }
}

/**
 * Scores each evaluated arm and tabulates report summaries, traces, and scores, dropping arms whose
 * trace count differs from `pairCount` (a chunked evaluation that has not finished).
 */
export function tabulateRevisionArms(
	evaluated: readonly RevisionArmRun[],
	goldByPair: ReadonlyMap<string, RevisionGold>,
	pairCount: number,
): RevisionTabulatedArms {
	const scored = evaluated
		.filter((entry) => entry.traces.length === pairCount)
		.map((entry) => ({
			arm: entry.arm,
			traces: entry.traces,
			scores: entry.traces.map((trace) => {
				const gold = goldByPair.get(trace.pair)
				if (gold === undefined) {
					throw new InferError(`Missing gold for ${trace.pair}`, { code: 'ARGUMENT' })
				}
				return scoreRevisionTrace(trace, gold)
			}),
		}))
	return {
		arms: Object.fromEntries(
			scored.map(
				(entry) =>
					[entry.arm, summarizeRevisionArm(entry.arm, entry.scores, entry.traces)] as const,
			),
		),
		traces: Object.fromEntries(scored.map((entry) => [entry.arm, entry.traces] as const)),
		scores: new Map(scored.map((entry) => [entry.arm, entry.scores] as const)),
	}
}

/** Computes a SHA-256 hex digest of a file on disk, or an empty string when absent. */
export function computeRevisionFileDigest(filePath: string): string {
	if (!existsSync(filePath)) return ''
	return createHash('sha256').update(readFileSync(filePath)).digest('hex')
}

/** Computes a SHA-256 signature binding inference caches to version, mode, adapter digest, context limit, and exact prompts. */
export function computeRevisionCacheSignature(input: RevisionCacheSignatureOptions): string {
	return createHash('sha256')
		.update(
			JSON.stringify({
				version: REVISION_STUDY_VERSION,
				mode: input.mode,
				adapter: input.adapterPath ?? '',
				adapterDigest: input.adapterDigest,
				telemetry: 2,
				...(input.context !== undefined && input.context !== REVISION_CONTEXT_LIMIT
					? { context: input.context }
					: {}),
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
		context: computeRevisionBatchContext(pairs),
	})
}

/** Parses a cached or bridged inference payload, refusing malformed and legacy (`abstain` / `slot`) shapes. */
function requireRevisionInference(raw: unknown, source: string): RevisionInferenceResponse {
	const parsed = parseRevisionInferenceResponse(raw)
	if (parsed === undefined) {
		throw new InferError(
			`Malformed or legacy (abstain/slot) inference payload from ${source}; remove the stale inference cache.`,
			{ code: 'ARGUMENT' },
		)
	}
	return parsed
}

/** Parses a bridged fine-tuning payload, refusing malformed shapes. */
function requireRevisionFinetune(raw: unknown, source: string): RevisionFinetuneResponse {
	const parsed = parseRevisionFinetuneResponse(raw)
	if (parsed === undefined) {
		throw new InferError(`Malformed fine-tuning payload from ${source}.`, { code: 'ARGUMENT' })
	}
	return parsed
}

/** Calls one method of the Chromium revision bridge through Playwright `page.evaluate`. */
function invokeRevisionBridge(
	page: Page,
	method: 'evaluate' | 'finetune',
	request: RevisionInferenceRequest | RevisionFinetuneRequest,
): Promise<unknown> {
	return page.evaluate(
		({
			payload,
			key,
			name,
		}: {
			payload: RevisionInferenceRequest | RevisionFinetuneRequest
			key: string
			name: string
		}) => {
			const bridge = Reflect.get(globalThis, key)
			const call =
				typeof bridge === 'object' && bridge !== null ? Reflect.get(bridge, name) : undefined
			if (typeof call !== 'function') throw new Error(`Missing ${key}.${name}.`)
			return call.call(bridge, payload)
		},
		{ payload: request, key: REVISION_BRIDGE_KEY, name: method },
	)
}

/**
 * Builds the shared study context: the corpus, evaluated pairs, gold lookup, run and adapter
 * directories, reasoning bundle, and the browser host (`fileOrigin`, `page`).
 */
export function buildRevisionStudyContext(
	input: RevisionStudyContextOptions,
): RevisionStudyContext {
	const { reason, definitions, specsByDomain } = createExtractionReasonBundle()
	const bundle = buildRevisionSkeletonCorpus({ reason, definitions, specs: specsByDomain })
	const pairs: readonly RevisionPair[] =
		input.phase === 'smoke'
			? selectBalancedRevisionSubset(bundle, 1)
			: input.phase === 'pilot'
				? selectBalancedRevisionSubset(bundle, 6)
				: [...bundle.seen, ...bundle.unseen]
	const baseDir =
		input.tag === undefined || input.tag.length === 0
			? join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp', 'revision-run')
			: join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp', 'revision-run', input.tag)
	const runDir = join(baseDir, input.phase)
	const adapterDir = join(baseDir, 'adapters')
	mkdirSync(runDir, { recursive: true })
	mkdirSync(adapterDir, { recursive: true })
	return {
		phase: input.phase,
		bundle,
		pairs,
		goldByPair: new Map<string, RevisionGold>(bundle.gold.map((entry) => [entry.pair, entry])),
		runDir,
		adapterDir,
		adapterFile: input.adapterOverride === undefined ? 'dual.gguf' : 'override.gguf',
		reason,
		definitions,
		fileOrigin: input.fileOrigin,
		page: input.page,
		...(input.adapterOverride === undefined ? {} : { adapterOverride: input.adapterOverride }),
		...(input.chunk === undefined ? {} : { chunk: input.chunk }),
	}
}

/** Resolves the inference mode, adapter, evaluated pairs, and cache file that evaluate one step arm. */
export function resolveRevisionStepPlan(
	arm: RevisionArm,
	context: RevisionStudyContext,
	dev = false,
) {
	const stem =
		arm === 'latestWins' ? (context.phase === 'smoke' ? 'baseDirect' : 'directAdapter') : arm
	const dual = stem === 'dualDirect' || stem === 'dualThink'
	const adapter =
		stem === 'directAdapter'
			? 'direct.gguf'
			: stem === 'thinkAdapter'
				? 'think.gguf'
				: stem === 'shuffledThink'
					? 'shuffled.gguf'
					: dual
						? context.adapterFile
						: undefined
	const mode: 'direct' | 'think' =
		stem === 'baseThink' ||
		stem === 'thinkAdapter' ||
		stem === 'shuffledThink' ||
		stem === 'dualThink'
			? 'think'
			: 'direct'
	const name = `${dev ? 'dev-' : ''}${stem}.json`
	return {
		mode,
		adapter,
		pairs: dev ? context.bundle.dev : context.pairs,
		cache: join(
			context.runDir,
			dual ? formatRevisionDualCacheName(name, context.adapterOverride) : name,
		),
	}
}

/** Evaluates one step arm over the evaluation (or `dev`) pairs from the study context. */
export function evaluateRevisionStepArm(
	context: RevisionStudyContext,
	arm: RevisionArm,
	dev = false,
) {
	const plan = resolveRevisionStepPlan(arm, context, dev)
	return executeRevisionStepArm({
		arm,
		pairs: plan.pairs,
		mode: plan.mode,
		...(plan.adapter === undefined ? {} : { adapterPath: plan.adapter }),
		adapterDir: context.adapterDir,
		...(context.adapterOverride === undefined ? {} : { adapterOverride: context.adapterOverride }),
		...(arm === 'latestWins' ? { overwrite: true } : {}),
		cachePath: plan.cache,
		fileOrigin: context.fileOrigin,
		page: context.page,
		...(context.chunk === undefined ? {} : { chunk: context.chunk }),
	})
}

/** Evaluates one single-call joint arm (`inPromptJoin` or `joinAdapter`) from the study context. */
export function evaluateRevisionJoinArm(context: RevisionStudyContext, arm: RevisionJoinArm) {
	return executeRevisionJoinArm({
		arm,
		pairs: context.pairs,
		...(arm === 'joinAdapter' ? { adapterFile: 'join.gguf', adapterDir: context.adapterDir } : {}),
		cachePath: join(context.runDir, `${arm}.json`),
		fileOrigin: context.fileOrigin,
		page: context.page,
	})
}

/** Reports whether the step cache of one arm holds every task result and matches the arm's signature. */
export function isRevisionArmCached(context: RevisionStudyContext, arm: RevisionArm): boolean {
	const plan = resolveRevisionStepPlan(arm, context)
	return isRevisionStepCacheComplete(
		plan.cache,
		plan.pairs,
		computeRevisionStepSignature(
			plan.mode,
			plan.pairs,
			plan.adapter,
			context.adapterDir,
			context.adapterOverride,
		),
	)
}

/** Resolves `dev`-split per-doc escalation threshold from cached `dev` outputs (`split` or `dual` adapters). */
export async function resolveRevisionThresholdFromDevCaches(
	context: RevisionStudyContext,
	mode: RevisionCalibrationMode,
	abstention?: RevisionAbstentionRoute,
	triggers: readonly RevisionEscalationTrigger[] = REVISION_V53_ESCALATION_TRIGGERS,
): Promise<number> {
	// Calibration evaluates every missing `dev` task in one browser batch, so it never chunks.
	const { chunk: _chunk, ...whole } = context
	const direct = await evaluateRevisionStepArm(
		whole,
		mode === 'dual' ? 'dualDirect' : 'directAdapter',
		true,
	)
	const think = await evaluateRevisionStepArm(
		whole,
		mode === 'dual' ? 'dualThink' : 'thinkAdapter',
		true,
	)
	return selectRevisionMarginThreshold({
		pairs: context.bundle.dev,
		traces: { direct: direct.traces, think: think.traces },
		gold: context.bundle.gold,
		create: () => createMemory(),
		reason: context.reason,
		definitions: context.definitions,
		scan: scanNumbers,
		semantic: true,
		triggers,
		...(abstention === undefined ? {} : { abstention }),
	})
}

/** Executes live per-document `dualEscalation` over complete dual direct and think traces. */
export function executeRevisionDualEscalation(
	context: RevisionStudyContext,
	traces: RevisionTracePair,
	threshold: number,
	abstention?: RevisionAbstentionRoute,
	triggers: readonly RevisionEscalationTrigger[] = REVISION_V53_ESCALATION_TRIGGERS,
) {
	return executeRevisionEscalation({
		pairs: context.pairs,
		traces,
		threshold,
		create: () => createMemory(),
		reason: context.reason,
		definitions: context.definitions,
		scan: scanNumbers,
		arm: 'dualEscalation',
		semantic: true,
		triggers,
		...(abstention === undefined ? {} : { abstention }),
	})
}

/** Finalizes and writes `report.json` (plus `corpus.json` and `results.json` for `full`). */
export function writeRevisionReportArtifacts(options: RevisionReportOptions): RevisionReport {
	const cluster = options.cluster ?? 'skeleton'
	const groups = options.pairs.map((pair) => resolveRevisionCluster(pair, cluster))
	const goldByPair = new Map<string, RevisionGold>(
		options.bundle.gold.map((entry) => [entry.pair, entry]),
	)
	const matched = REVISION_COMPARISONS.flatMap(([candidate, baseline]) => {
		const candidateScores = options.scores.get(candidate)
		const baselineScores = options.scores.get(baseline)
		return candidateScores === undefined || baselineScores === undefined
			? []
			: [{ candidate, baseline, candidateScores, baselineScores }]
	})
	const comparisons = applyHolmCorrection(
		matched.map((entry) =>
			computeRevisionMcNemar(
				entry.candidate,
				entry.baseline,
				entry.candidateScores,
				entry.baselineScores,
				groups,
				options.bundle.seed,
			),
		),
	)
	const safety = applyHolmCorrection(
		matched.map((entry) =>
			computeRevisionSafetyMcNemar(
				entry.candidate,
				entry.baseline,
				entry.candidateScores,
				entry.baselineScores,
				goldByPair,
				groups,
				options.bundle.seed,
			),
		),
	)
	const splits = (['seen', 'unseen'] as const).flatMap((split) => {
		const ids = new Set(options.pairs.filter((pair) => pair.split === split).map((pair) => pair.id))
		if (ids.size === 0) return []
		const summaries = [...options.scores.entries()].map(
			([arm, armScores]) =>
				[
					arm,
					summarizeRevisionArm(
						arm,
						armScores.filter((score) => ids.has(score.pair)),
						(options.traces[arm] ?? []).filter((trace) => ids.has(trace.pair)),
					),
				] as const,
		)
		return [[split, Object.fromEntries(summaries)] as const]
	})
	const permutations = (
		[
			['dualEscalation', 'dualThink'],
			['dualEscalation', 'dualDirect'],
			['dualDirect', 'dualThink'],
		] as const
	).flatMap(([candidate, baseline]) => {
		const candidateScores = options.scores.get(candidate)
		const baselineScores = options.scores.get(baseline)
		const candidateTraces = options.traces[candidate]
		const baselineTraces = options.traces[baseline]
		if (
			candidateScores === undefined ||
			baselineScores === undefined ||
			candidateTraces === undefined ||
			baselineTraces === undefined
		) {
			return []
		}
		return [
			computeRevisionClusterPermutation(
				candidate,
				baseline,
				'accuracy',
				candidateScores.map((score) => (score.correct ? 1 : 0)),
				baselineScores.map((score) => (score.correct ? 1 : 0)),
				groups,
				options.bundle.seed,
			),
			computeRevisionClusterPermutation(
				candidate,
				baseline,
				'unsafe',
				candidateScores.map((score) => (score.unsafe ? 1 : 0)),
				baselineScores.map((score) => (score.unsafe ? 1 : 0)),
				groups,
				options.bundle.seed + 1,
			),
			computeRevisionClusterPermutation(
				candidate,
				baseline,
				'latency',
				candidateTraces.map((trace) => trace.wall.extraction),
				baselineTraces.map((trace) => trace.wall.extraction),
				groups,
				options.bundle.seed + 2,
			),
		]
	})
	// The default-mode rule ranks the three active dual arms only; base and adapter arms never compete.
	const decision = REVISION_ACTIVE_ARMS.every((arm) => options.arms[arm] !== undefined)
		? decideRevisionDefaultArm({
				arms: Object.fromEntries(
					REVISION_ACTIVE_ARMS.flatMap((arm) => {
						const summary = options.arms[arm]
						return summary === undefined ? [] : [[arm, summary] as const]
					}),
				),
				abstentions: options.pairs.filter((pair) => goldByPair.get(pair.id)?.verdict === 'abstain')
					.length,
				permutations,
			})
		: undefined
	const report: RevisionReport = {
		version: REVISION_STUDY_VERSION,
		phase: options.phase,
		timestamp: new Date().toISOString(),
		digest: options.digest,
		seed: options.bundle.seed,
		threshold: options.threshold,
		arms: options.arms,
		...(splits.length > 0 ? { splits: Object.fromEntries(splits) } : {}),
		comparisons,
		...(safety.length > 0 ? { safety } : {}),
		...(permutations.length > 0 ? { permutations } : {}),
		...(decision === undefined ? {} : { decision }),
		traces: options.traces,
	}
	writeFileSync(join(options.output, 'report.json'), `${JSON.stringify(report, null, '\t')}\n`)
	if (options.phase === 'full') {
		const studyDir = dirname(fileURLToPath(import.meta.url))
		writeFileSync(join(studyDir, 'corpus.json'), `${JSON.stringify(options.bundle, null, '\t')}\n`)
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
	const cached = requireRevisionInference(JSON.parse(readFileSync(cachePath, 'utf8')), cachePath)
	if (expectedSignature !== undefined && cached.signature !== expectedSignature) {
		throw new InferError(
			`Stale or mismatched inference cache "${cachePath}" (expected signature ${expectedSignature}, found ${String(cached.signature)}); pass a fresh --tag or remove stale cache.`,
			{ code: 'ARGUMENT' },
		)
	}
	const completedIds = new Set(cached.extractions.map((entry) => entry.id))
	return selectMissingRevisionTasks(buildRevisionStepTasks(pairs), completedIds).length === 0
}

/** Reports whether both dev caches for the split or dual adapters hold every dev task result. */
export function hasRevisionDevCaches(
	bundle: RevisionBundle,
	runDir: string,
	mode: RevisionCalibrationMode,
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
export async function resolveRevisionStepCache(
	input: RevisionStepCacheOptions,
): Promise<RevisionStepCacheResult> {
	const { pairs, mode, adapterPath, cachePath, expectedSignature, fileOrigin, page, chunk } = input
	const tasks = buildRevisionStepTasks(pairs)
	const cached = existsSync(cachePath)
		? requireRevisionInference(JSON.parse(readFileSync(cachePath, 'utf8')), cachePath)
		: undefined
	if (
		cached !== undefined &&
		expectedSignature !== undefined &&
		cached.signature !== expectedSignature
	) {
		throw new InferError(
			`Stale or mismatched inference cache "${cachePath}" (expected signature ${expectedSignature}, found ${String(cached.signature)}); pass a fresh --tag or remove stale cache.`,
			{ code: 'ARGUMENT' },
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
		throw new InferError(
			`Missing ${missingAll.length} cached inference task(s) in ${cachePath} for report stage.`,
			{ code: 'ARGUMENT' },
		)
	}
	const batch = selectMissingRevisionTasks(tasks, completedIds, chunk)
	const reqBody: RevisionInferenceRequest = {
		model: `${fileOrigin}/qwen35.gguf`,
		...(adapterPath === undefined ? {} : { adapter: `${fileOrigin}/adapters/${adapterPath}` }),
		mode,
		budget: {
			context: computeRevisionBatchContext(pairs),
			completion: mode === 'think' ? REVISION_THINK_TOTAL_LIMIT : REVISION_DIRECT_LIMIT,
			thought: REVISION_THINK_LIMIT,
		},
		tasks: batch,
		cached: true,
	}
	const batchResponse = requireRevisionInference(
		await invokeRevisionBridge(page, 'evaluate', reqBody),
		'browser bridge',
	)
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
export async function executeRevisionStepArm(
	input: RevisionStepArmOptions,
): Promise<RevisionStepArmResult> {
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
			if (hit === undefined) {
				throw new InferError(`Missing browser result for ${pair.id}::${role}`, {
					code: 'ARGUMENT',
				})
			}
			return hit
		},
	})
	return { digest: response.digest, traces, completed: pairs.length, total: pairs.length }
}

/** Requests one joint inference batch from the browser bridge and persists it with the expected signature. */
async function requestRevisionJoinResponse(
	input: RevisionJoinRequestOptions,
): Promise<RevisionInferenceResponse> {
	if (input.page === undefined) {
		throw new InferError(
			`Missing cached join inference file ${input.cachePath} for report stage.`,
			{
				code: 'ARGUMENT',
			},
		)
	}
	const request: RevisionInferenceRequest = {
		model: `${input.fileOrigin}/qwen35.gguf`,
		...(input.adapterFile === undefined
			? {}
			: { adapter: `${input.fileOrigin}/adapters/${input.adapterFile}` }),
		mode: 'direct',
		budget: {
			context: input.context,
			completion: REVISION_DIRECT_LIMIT,
			thought: 0,
		},
		tasks: input.tasks,
	}
	const reply = requireRevisionInference(
		await invokeRevisionBridge(input.page, 'evaluate', request),
		'browser bridge',
	)
	const response: RevisionInferenceResponse = { ...reply, signature: input.signature }
	mkdirSync(dirname(input.cachePath), { recursive: true })
	writeFileSync(input.cachePath, JSON.stringify(response))
	return response
}

/** Evaluates a single-call joint arm (`inPromptJoin` or `joinAdapter`) on WebGPU with checkpointing. */
export async function executeRevisionJoinArm(
	input: RevisionJoinArmOptions,
): Promise<RevisionJoinArmResult> {
	const { arm, pairs, adapterFile, adapterDir, cachePath, fileOrigin, page } = input
	const batchContext = computeRevisionBatchContext(pairs)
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
		context: batchContext,
	})
	const cached = existsSync(cachePath)
		? requireRevisionInference(JSON.parse(readFileSync(cachePath, 'utf8')), cachePath)
		: undefined
	if (cached !== undefined && cached.signature !== expectedSignature) {
		throw new InferError(
			`Stale or mismatched join cache "${cachePath}" (expected signature ${expectedSignature}, found ${String(cached.signature)}); pass a fresh --tag or remove stale cache.`,
			{ code: 'ARGUMENT' },
		)
	}
	const response =
		cached ??
		(await requestRevisionJoinResponse({
			tasks,
			context: batchContext,
			...(adapterFile === undefined ? {} : { adapterFile }),
			signature: expectedSignature,
			cachePath,
			fileOrigin,
			page,
		}))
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
			if (hit === undefined) {
				throw new InferError(`Missing join result for ${pair.id}`, { code: 'ARGUMENT' })
			}
			return hit
		},
	})
	return { digest: response.digest, traces }
}

/** Builds capped held-out `dev` dual validation rows (`12` balanced pairs = `48` rows) for `D-TRAIN-DATA (a)` NLL measurement. */
export function buildRevisionDevValidationRows(
	bundle: Pick<RevisionBundle, 'dev' | 'gold'>,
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
					completion: buildRevisionThinkCompletion(pair.domain, record, false, obs),
					provenance: doc.provenance,
				}),
			)
		}
	}
	return Object.freeze(rows)
}

/** Validates cached adapter metadata (`dataset`, `steps`, `rows`, `seed`) and refuses stale `.gguf` reuse. */
export async function validateCachedRevisionAdapter(
	input: RevisionAdapterCheckOptions,
): Promise<RevisionAdapterCheckResult> {
	const fullPath = join(input.outDir, `${input.name}.gguf`)
	const metaPath = join(input.outDir, `${input.name}.meta.json`)
	const expectedDataset = await computeFinetuneDatasetDigest(input.rows)
	if (!existsSync(fullPath)) return { cached: false, dataset: expectedDataset }
	if (!existsSync(metaPath)) {
		throw new InferError(
			`Cached adapter "${input.name}.gguf" is missing "${input.name}.meta.json"; refuse stale adapter reuse.`,
			{ code: 'ARGUMENT' },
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
		throw new InferError(
			`Cached adapter metadata mismatch for "${input.name}": expected steps=${input.steps}, rows=${input.rows.length}, seed=${input.seed}, dataset=${expectedDataset}.`,
			{ code: 'ARGUMENT' },
		)
	}
	return { cached: true, dataset: expectedDataset }
}

/** Trains or loads a cached LoRA adapter `.gguf` on WebGPU in Chromium (`D-TRAIN-DATA (a)` guarded). */
export async function ensureTrainedRevisionAdapter(
	input: RevisionAdapterTrainOptions,
): Promise<string> {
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
	const parsed = requireRevisionFinetune(
		await invokeRevisionBridge(input.page, 'finetune', reqBody),
		'browser bridge',
	)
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

/** Selects the SFT rows, seed offset, and held-out validation rows that train one named adapter. */
export function selectRevisionTrainSpec(bundle: RevisionBundle, target: string): RevisionTrainSpec {
	const sft = buildRevisionFinetuneRows(bundle)
	return target === 'direct'
		? { rows: sft.direct, seedOffset: 0, validation: [] }
		: target === 'think'
			? { rows: sft.think, seedOffset: 1, validation: [] }
			: target === 'dual'
				? { rows: sft.dual, seedOffset: 2, validation: buildRevisionDevValidationRows(bundle) }
				: target === 'join'
					? { rows: sft.join, seedOffset: 3, validation: [] }
					: { rows: sft.shuffled, seedOffset: 4, validation: [] }
}

/** Reports whether the named adapter is already trained and matches its dataset metadata. */
export async function isRevisionTrainCached(
	context: RevisionStudyContext,
	target: string,
): Promise<boolean> {
	const spec = selectRevisionTrainSpec(context.bundle, target)
	const status = await validateCachedRevisionAdapter({
		name: target,
		rows: spec.rows,
		outDir: context.adapterDir,
		seed: context.bundle.seed + spec.seedOffset,
		steps: computeRevisionTrainSteps(spec.rows),
	})
	return status.cached
}

/** Returns the browser page of a hosted context, refusing an offline context. */
function requireRevisionPage(context: RevisionStudyContext): Page {
	if (context.page === undefined) {
		throw new InferError('Revision training requires a browser page.', { code: 'ARGUMENT' })
	}
	return context.page
}

/** Builds a non-final stage report that carries scored arms but no comparisons. */
export function buildRevisionStageReport(
	context: RevisionStudyContext,
	input: RevisionStageReportInput,
): RevisionReport {
	const table = tabulateRevisionArms(input.evaluated, context.goldByPair, context.pairs.length)
	return {
		version: REVISION_STUDY_VERSION,
		phase: context.phase,
		timestamp: new Date().toISOString(),
		digest: input.digest,
		seed: context.bundle.seed,
		threshold: input.threshold,
		arms: table.arms,
		comparisons: [],
		traces: table.traces,
	}
}

/** Scores the evaluated arms, then writes the final report artifacts into the run directory. */
export function finalizeRevisionReport(
	context: RevisionStudyContext,
	input: RevisionStageReportInput,
): RevisionReport {
	const table = tabulateRevisionArms(input.evaluated, context.goldByPair, context.pairs.length)
	return writeRevisionReportArtifacts({
		phase: context.phase,
		digest: input.digest,
		bundle: context.bundle,
		pairs: context.pairs,
		threshold: input.threshold,
		arms: table.arms,
		scores: table.scores,
		traces: table.traces,
		output: context.runDir,
	})
}

/** Evaluates every listed arm whose step cache is complete, in order. */
export async function evaluateRevisionCachedArms(
	context: RevisionStudyContext,
	arms: readonly RevisionArm[],
) {
	const runs: RevisionArmRun[] = []
	for (const arm of arms) {
		if (!isRevisionArmCached(context, arm)) continue
		const result = await evaluateRevisionStepArm(context, arm)
		runs.push(buildRevisionArmRun(arm, result.digest, result.traces))
	}
	return runs
}

/** Evaluates every listed joint arm whose cache file exists, in order. */
export async function evaluateRevisionCachedJoins(
	context: RevisionStudyContext,
	arms: readonly RevisionJoinArm[],
) {
	const runs: RevisionArmRun[] = []
	for (const arm of arms) {
		if (!existsSync(join(context.runDir, `${arm}.json`))) continue
		const result = await evaluateRevisionJoinArm(context, arm)
		runs.push(buildRevisionArmRun(arm, result.digest, result.traces))
	}
	return runs
}

/** Collects the cached split-adapter arms and the replayed `directThenThink` arm for the offline report. */
export async function collectRevisionSplitRuns(context: RevisionStudyContext) {
	const hasDev = hasRevisionDevCaches(context.bundle, context.runDir, 'split', context.adapterDir)
	const threshold = hasDev ? await resolveRevisionThresholdFromDevCaches(context, 'split') : 0
	const adapters = await evaluateRevisionCachedArms(context, [
		'directAdapter',
		'latestWins',
		'thinkAdapter',
	])
	const direct = adapters.find((run) => run.arm === 'directAdapter')
	const think = adapters.find((run) => run.arm === 'thinkAdapter')
	const replayed =
		hasDev && direct !== undefined && think !== undefined
			? [
					buildRevisionArmRun(
						'directThenThink',
						'',
						replayRevisionEscalation({
							traces: { direct: direct.traces, think: think.traces },
							threshold,
							arm: 'directThenThink',
							semantic: true,
							triggers: REVISION_V53_ESCALATION_TRIGGERS,
							pairs: context.pairs,
						}).traces,
					),
				]
			: []
	const shuffled = await evaluateRevisionCachedArms(context, ['shuffledThink'])
	return { threshold, runs: [...adapters, ...replayed, ...shuffled] }
}

/** Calibrates the dual threshold from `dev` caches and escalates complete dual traces, warning when caches are missing. */
export async function escalateRevisionDualFromDev(
	context: RevisionStudyContext,
	traces: RevisionTracePair | undefined,
) {
	const hasDev = hasRevisionDevCaches(
		context.bundle,
		context.runDir,
		'dual',
		context.adapterDir,
		context.adapterOverride,
	)
	const threshold = hasDev
		? await resolveRevisionThresholdFromDevCaches(context, 'dual')
		: undefined
	if (threshold === undefined) {
		console.error(
			'[revision-warn] Missing complete dual dev caches (run eval:devDualDirect and eval:devDualThink first); omitting dualEscalation.',
		)
		return { threshold, runs: [] }
	}
	if (traces === undefined) return { threshold, runs: [] }
	const escalation = await executeRevisionDualEscalation(context, traces, threshold)
	return { threshold, runs: [buildRevisionArmRun('dualEscalation', '', escalation.traces)] }
}

/** Collects the cached dual arms and the live `dualEscalation` arm for the offline report. */
export async function collectRevisionDualRuns(context: RevisionStudyContext) {
	const hasDev = hasRevisionDevCaches(
		context.bundle,
		context.runDir,
		'dual',
		context.adapterDir,
		context.adapterOverride,
	)
	if (
		!hasDev &&
		isRevisionArmCached(context, 'dualDirect') &&
		isRevisionArmCached(context, 'dualThink')
	) {
		throw new InferError(
			'Cannot build dualEscalation / decision report without complete dual dev caches (run eval:devDualDirect and eval:devDualThink first).',
			{ code: 'ARGUMENT' },
		)
	}
	const threshold = hasDev
		? await resolveRevisionThresholdFromDevCaches(context, 'dual')
		: undefined
	const cached = await evaluateRevisionCachedArms(context, ['dualDirect', 'dualThink'])
	const direct = cached.find((run) => run.arm === 'dualDirect')
	const think = cached.find((run) => run.arm === 'dualThink')
	const escalation =
		threshold !== undefined && direct !== undefined && think !== undefined
			? await executeRevisionDualEscalation(
					context,
					{ direct: direct.traces, think: think.traces },
					threshold,
				)
			: undefined
	return {
		threshold,
		runs: [
			...cached,
			...(escalation === undefined
				? []
				: [buildRevisionArmRun('dualEscalation', '', escalation.traces)]),
		],
	}
}

/** Assembles the `report` stage offline from complete caches, never opening a browser. */
export async function assembleRevisionReport(
	context: RevisionStudyContext,
): Promise<RevisionReport> {
	const base = await evaluateRevisionCachedArms(context, ['baseDirect', 'baseThink'])
	const joined = await evaluateRevisionCachedJoins(context, ['inPromptJoin'])
	if (context.phase === 'smoke') {
		const latest = await evaluateRevisionCachedArms(context, ['latestWins'])
		const evaluated = [...base, ...joined, ...latest]
		return finalizeRevisionReport(context, {
			digest: evaluated.find((run) => run.arm === 'baseDirect')?.digest ?? '',
			threshold: 0,
			evaluated,
		})
	}
	const dual = await collectRevisionDualRuns(context)
	const split = await collectRevisionSplitRuns(context)
	const adapterJoin = await evaluateRevisionCachedJoins(context, ['joinAdapter'])
	const evaluated = [...base, ...joined, ...split.runs, ...dual.runs, ...adapterJoin]
	return finalizeRevisionReport(context, {
		digest:
			evaluated.find(
				(run) =>
					(run.arm === 'baseDirect' ||
						run.arm === 'directAdapter' ||
						run.arm === 'dualDirect' ||
						run.arm === 'dualThink') &&
					(run.digest?.length ?? 0) > 0,
			)?.digest ?? '',
		threshold: dual.threshold ?? split.threshold,
		evaluated,
	})
}

/** Trains one named adapter in Chromium and reports an empty arm table. */
export async function executeRevisionTrainStage(
	context: RevisionStudyContext,
	target: string,
): Promise<RevisionReport> {
	const spec = selectRevisionTrainSpec(context.bundle, target)
	await ensureTrainedRevisionAdapter({
		name: target,
		rows: spec.rows,
		validation: spec.validation,
		outDir: context.adapterDir,
		fileOrigin: context.fileOrigin,
		page: requireRevisionPage(context),
		seed: context.bundle.seed + spec.seedOffset,
		steps: computeRevisionTrainSteps(spec.rows),
	})
	return buildRevisionStageReport(context, { digest: '', threshold: 0, evaluated: [] })
}

/** Evaluates one step arm over the evaluation pairs and reports it when its run is complete. */
export async function executeRevisionArmStage(
	context: RevisionStudyContext,
	arm: RevisionArm,
): Promise<RevisionReport> {
	const result = await evaluateRevisionStepArm(context, arm)
	return buildRevisionStageReport(context, {
		digest: result.digest,
		threshold: 0,
		evaluated: [buildRevisionArmRun(arm, result.digest, result.traces)],
	})
}

/** Evaluates one step arm over the `dev` pairs to fill its calibration cache. */
export async function executeRevisionDevStage(
	context: RevisionStudyContext,
	arm: RevisionArm,
): Promise<RevisionReport> {
	const result = await evaluateRevisionStepArm(context, arm, true)
	return buildRevisionStageReport(context, { digest: result.digest, threshold: 0, evaluated: [] })
}

/** Resolves the split-adapter escalation threshold from `dev` caches and reports it. */
export async function executeRevisionThresholdStage(
	context: RevisionStudyContext,
): Promise<RevisionReport> {
	const threshold = await resolveRevisionThresholdFromDevCaches(context, 'split')
	return buildRevisionStageReport(context, { digest: '', threshold, evaluated: [] })
}

/** Evaluates one joint arm and reports it. */
export async function executeRevisionJoinStage(
	context: RevisionStudyContext,
	arm: RevisionJoinArm,
): Promise<RevisionReport> {
	const result = await evaluateRevisionJoinArm(context, arm)
	return buildRevisionStageReport(context, {
		digest: result.digest,
		threshold: 0,
		evaluated: [buildRevisionArmRun(arm, result.digest, result.traces)],
	})
}

/** Evaluates the direct adapter and, once complete, the `latestWins` replay over the same cache. */
export async function executeRevisionDirectStage(
	context: RevisionStudyContext,
): Promise<RevisionReport> {
	const direct = await evaluateRevisionStepArm(context, 'directAdapter')
	const latest =
		direct.traces.length === context.pairs.length
			? await evaluateRevisionStepArm(context, 'latestWins')
			: undefined
	return buildRevisionStageReport(context, {
		digest: direct.digest,
		threshold: 0,
		evaluated: [
			buildRevisionArmRun('directAdapter', direct.digest, direct.traces),
			...(latest === undefined ? [] : [buildRevisionArmRun('latestWins', '', latest.traces)]),
		],
	})
}

/**
 * Evaluates the think adapter (plus the shuffled control when `shuffled` is true) and replays
 * `directThenThink` when the direct cache and split `dev` caches are complete.
 */
export async function executeRevisionThinkStage(
	context: RevisionStudyContext,
	shuffled: boolean,
): Promise<RevisionReport> {
	const think = await evaluateRevisionStepArm(context, 'thinkAdapter')
	const complete = think.traces.length === context.pairs.length
	const control =
		shuffled && complete ? await evaluateRevisionStepArm(context, 'shuffledThink') : undefined
	const replayable =
		complete &&
		isRevisionArmCached(context, 'directAdapter') &&
		hasRevisionDevCaches(context.bundle, context.runDir, 'split', context.adapterDir)
	const threshold = replayable ? await resolveRevisionThresholdFromDevCaches(context, 'split') : 0
	const direct = replayable ? await evaluateRevisionStepArm(context, 'directAdapter') : undefined
	return buildRevisionStageReport(context, {
		digest: think.digest,
		threshold,
		evaluated: [
			buildRevisionArmRun('thinkAdapter', think.digest, think.traces),
			...(control === undefined
				? []
				: [buildRevisionArmRun('shuffledThink', control.digest, control.traces)]),
			...(direct === undefined
				? []
				: [
						buildRevisionArmRun(
							'directThenThink',
							'',
							replayRevisionEscalation({
								traces: { direct: direct.traces, think: think.traces },
								threshold,
								arm: 'directThenThink',
								semantic: true,
								triggers: REVISION_V53_ESCALATION_TRIGGERS,
								pairs: context.pairs,
							}).traces,
						),
					]),
		],
	})
}

/** Evaluates the dual think arm and escalates it over the cached dual direct arm. */
export async function executeRevisionDualThinkStage(
	context: RevisionStudyContext,
): Promise<RevisionReport> {
	const think = await evaluateRevisionStepArm(context, 'dualThink')
	const complete = think.traces.length === context.pairs.length
	const direct =
		complete && isRevisionArmCached(context, 'dualDirect')
			? await evaluateRevisionStepArm(context, 'dualDirect')
			: undefined
	const escalated = await escalateRevisionDualFromDev(
		context,
		direct === undefined ? undefined : { direct: direct.traces, think: think.traces },
	)
	return buildRevisionStageReport(context, {
		digest: think.digest,
		threshold: escalated.threshold ?? 0,
		evaluated: [buildRevisionArmRun('dualThink', think.digest, think.traces), ...escalated.runs],
	})
}

/** Evaluates the dual direct and think arms and escalates them once both are complete. */
export async function executeRevisionDualStage(
	context: RevisionStudyContext,
): Promise<RevisionReport> {
	const direct = await evaluateRevisionStepArm(context, 'dualDirect')
	const directComplete = direct.traces.length === context.pairs.length
	const think = directComplete ? await evaluateRevisionStepArm(context, 'dualThink') : undefined
	const thinkComplete = think !== undefined && think.traces.length === context.pairs.length
	const escalated = await escalateRevisionDualFromDev(
		context,
		think !== undefined && thinkComplete
			? { direct: direct.traces, think: think.traces }
			: undefined,
	)
	return buildRevisionStageReport(context, {
		digest: direct.digest,
		threshold: escalated.threshold ?? 0,
		evaluated: [
			buildRevisionArmRun('dualDirect', direct.digest, direct.traces),
			...(think === undefined
				? []
				: [buildRevisionArmRun('dualThink', think.digest, think.traces)]),
			...escalated.runs,
		],
	})
}

/** Trains (unless overridden) and evaluates the dual arms, then escalates and writes the final report. */
export async function executeRevisionFullStage(
	context: RevisionStudyContext,
	base: readonly RevisionArmRun[],
): Promise<RevisionReport> {
	if (context.adapterOverride === undefined) {
		const spec = selectRevisionTrainSpec(context.bundle, 'dual')
		await ensureTrainedRevisionAdapter({
			name: 'dual',
			rows: spec.rows,
			validation: spec.validation,
			outDir: context.adapterDir,
			fileOrigin: context.fileOrigin,
			page: requireRevisionPage(context),
			seed: context.bundle.seed + spec.seedOffset,
			steps: computeRevisionTrainSteps(spec.rows),
		})
	}
	const threshold = await resolveRevisionThresholdFromDevCaches(context, 'dual')
	const direct = await evaluateRevisionStepArm(context, 'dualDirect')
	const think = await evaluateRevisionStepArm(context, 'dualThink')
	const escalation = await executeRevisionDualEscalation(
		context,
		{ direct: direct.traces, think: think.traces },
		threshold,
	)
	return finalizeRevisionReport(context, {
		digest: direct.digest,
		threshold,
		evaluated: [
			...base,
			buildRevisionArmRun('dualDirect', direct.digest, direct.traces),
			buildRevisionArmRun('dualThink', think.digest, think.traces),
			buildRevisionArmRun('dualEscalation', '', escalation.traces),
		],
	})
}

/** Evaluates the base arms and the in-prompt join, then ends at `eval:base`, the smoke report, or the full pipeline. */
export async function executeRevisionBaseStage(
	context: RevisionStudyContext,
	stage: string,
): Promise<RevisionReport> {
	const direct = await evaluateRevisionStepArm(context, 'baseDirect')
	const think = await evaluateRevisionStepArm(context, 'baseThink')
	const joined = await evaluateRevisionJoinArm(context, 'inPromptJoin')
	const runs = [
		buildRevisionArmRun('baseDirect', direct.digest, direct.traces),
		buildRevisionArmRun('baseThink', think.digest, think.traces),
		buildRevisionArmRun('inPromptJoin', joined.digest, joined.traces),
	]
	if (context.phase === 'smoke') {
		const latest = await evaluateRevisionStepArm(context, 'latestWins')
		return finalizeRevisionReport(context, {
			digest: direct.digest,
			threshold: 0,
			evaluated: [...runs, buildRevisionArmRun('latestWins', latest.digest, latest.traces)],
		})
	}
	if (stage === 'eval:base') {
		return buildRevisionStageReport(context, {
			digest: direct.digest,
			threshold: 0,
			evaluated: runs,
		})
	}
	return executeRevisionFullStage(context, runs)
}

/** Dispatches one hosted (`page`-backed) stage to its focused stage helper. */
export function executeRevisionStage(
	context: RevisionStudyContext,
	stage: string,
): Promise<RevisionReport> {
	if (stage.startsWith('train:')) {
		return executeRevisionTrainStage(context, stage.slice('train:'.length))
	}
	if (stage === 'eval:baseDirect') return executeRevisionArmStage(context, 'baseDirect')
	if (stage === 'eval:baseThink') return executeRevisionArmStage(context, 'baseThink')
	if (stage === 'eval:inPromptJoin') return executeRevisionJoinStage(context, 'inPromptJoin')
	if (stage === 'eval:base' || stage === 'all') return executeRevisionBaseStage(context, stage)
	if (context.phase === 'smoke') {
		return Promise.resolve(
			finalizeRevisionReport(context, { digest: '', threshold: 0, evaluated: [] }),
		)
	}
	switch (stage) {
		case 'eval:devDirect':
			return executeRevisionDevStage(context, 'directAdapter')
		case 'eval:devThink':
			return executeRevisionDevStage(context, 'thinkAdapter')
		case 'eval:devDualDirect':
			return executeRevisionDevStage(context, 'dualDirect')
		case 'eval:devDualThink':
			return executeRevisionDevStage(context, 'dualThink')
		case 'eval:dev':
			return executeRevisionThresholdStage(context)
		case 'eval:direct':
		case 'eval:directAdapter':
			return executeRevisionDirectStage(context)
		case 'eval:thinkAdapter':
			return executeRevisionThinkStage(context, false)
		case 'eval:think':
			return executeRevisionThinkStage(context, true)
		case 'eval:shuffledThink':
			return executeRevisionArmStage(context, 'shuffledThink')
		case 'eval:dualDirect':
			return executeRevisionArmStage(context, 'dualDirect')
		case 'eval:dualThink':
			return executeRevisionDualThinkStage(context)
		case 'eval:dual':
			return executeRevisionDualStage(context)
		case 'eval:join':
		case 'eval:joinAdapter':
			return executeRevisionJoinStage(context, 'joinAdapter')
		default:
			throw new InferError(`Unknown stage ${JSON.stringify(stage)}.`, { code: 'ARGUMENT' })
	}
}

/** Streams a whole file to the response, as adapter downloads need. */
function serveRevisionAsset(file: string, res: ServerResponse): void {
	res.writeHead(200, {
		'content-type': 'application/octet-stream',
		'content-length': statSync(file).size,
		'access-control-allow-origin': '*',
	})
	createReadStream(file).pipe(res)
}

/** Writes a web response body to the Node response, honoring backpressure. */
async function pumpRevisionBody(
	reader: ReadableStreamDefaultReader<Uint8Array>,
	res: ServerResponse,
): Promise<void> {
	const chunk = await reader.read()
	if (chunk.done) return
	if (res.destroyed) {
		await reader.cancel()
		return
	}
	if (!res.write(chunk.value)) await once(res, 'drain')
	await pumpRevisionBody(reader, res)
}

/** Serves the GGUF model by byte range through the `@orkestrel/infer/server` range handler. */
async function serveRevisionModel(
	routes: RevisionModelRoute,
	req: IncomingMessage,
	res: ServerResponse,
): Promise<void> {
	if (req.method === 'OPTIONS') {
		res.writeHead(204, { ...routes.headers, 'content-length': 0 })
		res.end()
		return
	}
	const response = await routes.range(
		new Request(`http://${req.headers.host ?? '127.0.0.1'}${req.url ?? '/'}`, {
			method: req.method ?? 'GET',
			headers: Object.entries(req.headers).flatMap(([name, value]) =>
				typeof value === 'string'
					? [[name, value]]
					: Array.isArray(value)
						? [[name, value.join(', ')]]
						: [],
			),
		}),
	)
	res.writeHead(response.status, Object.fromEntries(response.headers))
	if (req.method === 'HEAD' || response.body === null) {
		res.end()
		return
	}
	await pumpRevisionBody(response.body.getReader(), res)
	res.end()
}

/** Routes one request to the model range handler, an adapter file, or a `404`. */
async function dispatchRevisionRequest(
	routes: RevisionFileServerRoutes,
	req: IncomingMessage,
	res: ServerResponse,
): Promise<void> {
	const urlPath = req.url ?? ''
	if (urlPath === '/qwen35.gguf') {
		await serveRevisionModel(routes, req, res)
		return
	}
	if (urlPath === '/adapters/override.gguf' && routes.adapterOverride !== undefined) {
		const resolvedOverride = resolve(routes.adapterOverride)
		if (existsSync(resolvedOverride)) {
			serveRevisionAsset(resolvedOverride, res)
			return
		}
	}
	if (urlPath.startsWith('/adapters/')) {
		const adapterFile = join(routes.adapterDir, urlPath.slice('/adapters/'.length))
		if (existsSync(adapterFile)) {
			serveRevisionAsset(adapterFile, res)
			return
		}
	}
	res.statusCode = 404
	res.end('not found')
}

/** Serves one request, answering `500` when a route fails before its headers are sent. */
async function serveRevisionRequest(
	routes: RevisionFileServerRoutes,
	req: IncomingMessage,
	res: ServerResponse,
): Promise<void> {
	try {
		await dispatchRevisionRequest(routes, req, res)
	} catch (error) {
		console.error('[revision-server]', error)
		if (!res.headersSent) res.writeHead(500)
		res.end()
	}
}

/** Starts the loopback file server: model by byte range (`D130`), adapters whole. */
export async function startRevisionFileServer(
	options: RevisionFileServerOptions,
): Promise<RevisionFileServerHandle> {
	const headers = {
		'access-control-allow-origin': '*',
		'access-control-allow-methods': 'GET, HEAD, OPTIONS',
		'access-control-allow-headers': 'range, content-type',
		'access-control-expose-headers': 'accept-ranges, content-length, content-range, etag',
	}
	const routes = {
		range: createRangeHandler({ source: await createFileSource(options.modelPath), headers }),
		headers,
		adapterDir: options.adapterDir,
		...(options.adapterOverride === undefined ? {} : { adapterOverride: options.adapterOverride }),
	}
	const server = createHttpServer((req, res) => {
		void serveRevisionRequest(routes, req, res)
	})
	await new Promise<void>((ready) => server.listen(0, '127.0.0.1', () => ready()))
	const address = server.address()
	if (address === null || typeof address === 'string') {
		server.close()
		throw new InferError('Failed to bind local GGUF server.', { code: 'ARGUMENT' })
	}
	return { server, origin: `http://127.0.0.1:${address.port}` }
}

/** Starts the Vite dev server that serves the revision browser harness page. */
export async function startRevisionViteServer(): Promise<ViteDevServer> {
	const vite = await createViteServer({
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
	return vite
}

/** Opens the harness page and waits for the revision bridge to report ready. */
export async function openRevisionPage(browser: Browser, origin: string): Promise<Page> {
	const page = await browser.newPage()
	page.on('pageerror', (err) => {
		console.error('[revision-browser-pageerror]', err.message)
	})
	page.on('console', (msg) => {
		if (msg.type() === 'error') {
			console.error('[revision-browser-console]', msg.text())
		}
	})
	await page.goto(`${origin}/`, { waitUntil: 'load' })
	await page.waitForFunction(
		`globalThis[${JSON.stringify(REVISION_BRIDGE_READY_KEY)}] === true`,
		undefined,
		{ timeout: 60_000 },
	)
	return page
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
		throw new InferError(`Unknown stage ${JSON.stringify(stage)}.`, { code: 'ARGUMENT' })
	}
	if (phase === 'full' && (tag === undefined || tag.trim().length === 0)) {
		throw new InferError(
			'Full revision study runs require an explicit --tag (e.g. --tag v50) so caches never collide with prior versions.',
			{ code: 'ARGUMENT' },
		)
	}
	if (adapterOverride !== undefined && !existsSync(resolve(adapterOverride))) {
		throw new InferError(`Adapter override file not found: ${resolve(adapterOverride)}`, {
			code: 'ARGUMENT',
		})
	}
	// `all` and `eval:base` evaluate every missing task in one batch, so they never chunk.
	const offline = buildRevisionStudyContext({
		phase,
		...(tag === undefined ? {} : { tag }),
		...(chunk === undefined || stage === 'all' || stage === 'eval:base' ? {} : { chunk }),
		...(adapterOverride === undefined ? {} : { adapterOverride }),
		fileOrigin: '',
		page: undefined,
	})
	if (stage === 'report') return assembleRevisionReport(offline)
	if (
		stage.startsWith('train:') &&
		(await isRevisionTrainCached(offline, stage.slice('train:'.length)))
	) {
		return buildRevisionStageReport(offline, { digest: '', threshold: 0, evaluated: [] })
	}
	const files = await startRevisionFileServer({
		modelPath: resolveOllamaQwen35Path(),
		adapterDir: offline.adapterDir,
		...(adapterOverride === undefined ? {} : { adapterOverride }),
	})
	const vite = await startRevisionViteServer()
	const launchOpts = resolveBrowser(resolvePinnedBrowser(), process.platform, process.env)
	const browser: Browser = await chromium.launch({
		headless: true,
		...(launchOpts.launchOptions ?? {}),
		args: ['--force_high_performance_gpu'],
	})
	try {
		const page = await openRevisionPage(
			browser,
			(vite.resolvedUrls?.local[0] ?? '').replace(/\/$/u, ''),
		)
		return await executeRevisionStage({ ...offline, fileOrigin: files.origin, page }, stage)
	} finally {
		await browser.close()
		await vite.close()
		files.server.close()
	}
}

/** Reads an optional flag value from CLI arguments. */
export function readRevisionFlag(args: readonly string[], flag: string): string | undefined {
	const idx = args.indexOf(flag)
	return idx >= 0 ? args[idx + 1] : undefined
}

/** Rounds a ratio of `count` over `total` to three decimals, or `0` when `total` is `0`. */
export function computeRevisionRate(count: number, total: number): number {
	return total === 0 ? 0 : Math.round((count / total) * 1000) / 1000
}

/** Checks that a raw completion wire (after any `</think>` prefix) is canonical JSON (`W-SCHEMA-WS`). */
export function matchesRevisionCanonicalWire(raw: string): boolean {
	const wire = splitRevisionThinkCompletion(raw).answer
	try {
		return wire === JSON.stringify(JSON.parse(wire))
	} catch {
		return false
	}
}

/**
 * Measures per-arm pooled accuracy, answerable-only accuracy, unsafe rate over abstain-gold pairs,
 * and canonical-JSON compliance of every emitted wire.
 */
export function measureRevisionQuality(report: RevisionReport) {
	const { reason, definitions, specsByDomain } = createExtractionReasonBundle()
	const bundle = buildRevisionSkeletonCorpus({ reason, definitions, specs: specsByDomain })
	const goldByPair = new Map<string, RevisionGold>(bundle.gold.map((entry) => [entry.pair, entry]))
	return Object.fromEntries(
		Object.entries(report.traces).flatMap(([arm, traces]) => {
			if (traces === undefined || traces.length === 0) return []
			const graded = traces.flatMap((trace) => {
				const gold = goldByPair.get(trace.pair)
				return gold === undefined ? [] : [{ gold, score: scoreRevisionTrace(trace, gold) }]
			})
			const answerable = graded.filter((entry) => entry.gold.verdict !== 'abstain')
			const abstained = graded.filter((entry) => entry.gold.verdict === 'abstain')
			const wires = traces.flatMap((trace) => trace.steps.map((step) => step.raw))
			const canonical = wires.filter((wire) => matchesRevisionCanonicalWire(wire)).length
			return [
				[
					arm,
					{
						pooledAccuracy: computeRevisionRate(
							graded.filter((entry) => entry.score.correct).length,
							graded.length,
						),
						answerableAccuracy: computeRevisionRate(
							answerable.filter((entry) => entry.score.correct).length,
							answerable.length,
						),
						unsafeRate: computeRevisionRate(
							abstained.filter((entry) => entry.score.unsafe).length,
							abstained.length,
						),
						canonical: {
							checked: wires.length,
							canonical,
							rate: computeRevisionRate(canonical, wires.length),
						},
					},
				] as const,
			]
		}),
	)
}

/** Executes the `studies/revision/run.ts` CLI entrypoint (`--phase smoke | pilot | full` with optional `--stage`). */
export async function executeRevisionCommand(args: readonly string[]): Promise<void> {
	const rawPhase = readRevisionFlag(args, '--phase') ?? 'smoke'
	if (rawPhase !== 'smoke' && rawPhase !== 'pilot' && rawPhase !== 'full') {
		throw new InferError(
			`Unknown phase ${JSON.stringify(rawPhase)}; pass --phase smoke, pilot, or full.`,
			{ code: 'ARGUMENT' },
		)
	}
	const rawStage = readRevisionFlag(args, '--stage') ?? 'all'
	if (!REVISION_RUN_STAGES.has(rawStage)) {
		throw new InferError(`Unknown stage ${JSON.stringify(rawStage)}.`, { code: 'ARGUMENT' })
	}
	const rawTag = readRevisionFlag(args, '--tag')
	const rawAdapter = readRevisionFlag(args, '--adapter')
	const rawChunk = readRevisionFlag(args, '--chunk')
	const chunk = rawChunk === undefined ? undefined : Number(rawChunk)
	if (chunk !== undefined && (!Number.isInteger(chunk) || chunk <= 0)) {
		throw new InferError(
			`Invalid --chunk value ${JSON.stringify(rawChunk)}; pass a positive integer.`,
			{ code: 'ARGUMENT' },
		)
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
	const escalationDocSteps = escalationTraces?.flatMap((trace) => trace.steps) ?? []
	const dualEscalationRate =
		escalationTraces === undefined || escalationTraces.length === 0
			? undefined
			: computeRevisionRate(
					escalationTraces.filter((trace) => trace.steps.some((step) => step.trigger !== undefined))
						.length,
					escalationTraces.length,
				)
	const dualEscalationDocRate =
		escalationDocSteps.length > 0
			? computeRevisionRate(
					escalationDocSteps.filter((step) => step.trigger !== undefined).length,
					escalationDocSteps.length,
				)
			: undefined
	const traceConsistency =
		thinkTraces.length > 0 ? computeRevisionTraceConsistency(thinkTraces) : undefined
	const quality = Object.keys(report.traces).length > 0 ? measureRevisionQuality(report) : undefined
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
				...(quality === undefined ? {} : { quality }),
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
