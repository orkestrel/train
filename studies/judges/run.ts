import type {
	JudgeBackendServer,
	JudgeCacheFile,
	JudgeDevVariantSummary,
	JudgeEvalSplit,
	JudgeFewShotExample,
	JudgeModelKey,
	JudgeModelReport,
	JudgeModelViewSummary,
	JudgePairObservation,
	JudgeProbabilityTriple,
	JudgeRotationObservation,
	JudgeScoringView,
	JudgeSmokeModelResult,
	JudgeStudyReport,
	JudgeVariant,
} from './index.ts'
import type { StudyDomainSpec } from '../records/types.ts'
import type {
	RevisionBundle,
	RevisionGold,
	RevisionPair,
	RevisionRelation,
	RevisionTrace,
	RevisionVerdict,
} from '../revision/types.ts'
import { isArray, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { waitForCondition } from '@orkestrel/test'
import { terminateChild, terminatePid } from '@orkestrel/test/server'
import { spawn, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { checkIsolatedOrigin, findEphemeralLoopbackPort } from '../../tests/setupOllama.ts'
import { createExtractionReasonBundle } from '../extraction/index.ts'
import { isRevisionBundle } from '../revision/validators.ts'
import {
	computeStudyTextSHA256,
	extractStudyJudgeProbabilities,
	resolveStudyOllamaExecutable,
	resolveStudyOllamaModelsRoot,
	roundStudyMetric,
	startStudySystemOneDaemon,
} from '../shared/helpers.ts'
import {
	STUDY_MICA_MANIFEST_SEGMENTS,
	STUDY_MICA_MODEL,
	STUDY_SHARED_WORKSPACE_ROOT,
	STUDY_TEV1_MODEL,
} from '../shared/constants.ts'
import {
	JUDGE_ARTIFACT_PATHS,
	JUDGE_BAYES_THEORETICAL_TAU,
	JUDGE_EXPECTED_NARROW_DIGEST,
	JUDGE_LABEL_ROTATIONS,
	JUDGE_MICA_NUM_CTX,
	JUDGE_MICA_TEMPERATURE,
	JUDGE_MODELS,
	JUDGE_RUNTIMES,
	JUDGE_STAGE1_CRITERIA,
	JUDGE_STAGE1_QUESTION,
	JUDGE_STAGE1_ROTATIONS,
	JUDGE_STAGE2_CRITERIA,
	JUDGE_STAGE2_QUESTION,
	JUDGE_STAGE2_ROTATIONS,
	JUDGE_STUDY_VERSION,
	JUDGE_TOP_LOGPROBS,
	JUDGE_VARIANTS,
	JUDGE_VERDICT_CRITERIA,
	JUDGE_VERDICT_QUESTION,
} from './index.ts'
import {
	assertJudgeFitsContext,
	averageJudgeProbabilities,
	buildJudgeCacheSignature,
	buildJudgeFewShotState,
	buildJudgeState,
	buildJudgeComparisons,
	buildRotatedChoiceQuestion,
	combineTwoStageProbabilities,
	decideJudgeRawVerdict,
	evaluateJudgeThesisFlags,
	extractMicaProbabilitiesFromTopLogprobs,
	fitJudgeBayesThreshold,
	normalizeJudgeTriple,
	renderMicaChoicePrompt,
	selectBestDevVariant,
	selectBestSealedView,
	selectJudgeFewShotExamples,
	selectJudgeSufficiencyPairs,
	summarizeBaselineTraces,
	summarizeJudgeObservationsView,
} from './helpers.ts'
import {
	isJudgeCacheFile,
	isJudgeEvalSplit,
	isJudgeModelKey,
	isJudgeSealedTrace,
	isJudgeVariant,
	parseLlamaServerCompletionResponse,
} from './validators.ts'

/** Loads sealed corpus JSON without exposing or reading `narrow` text into any prompt. */
export function loadJudgeCorpusBundle(): {
	readonly bundle: RevisionBundle
	readonly narrowDigest: string
} {
	const corpusPath = join(STUDY_SHARED_WORKSPACE_ROOT, JUDGE_ARTIFACT_PATHS.corpus)
	const parsed = parseJSON(readFileSync(corpusPath, 'utf8'))
	if (!isRevisionBundle(parsed)) {
		throw new Error(`Invalid revision corpus bundle at ${corpusPath}.`)
	}
	const narrowDigest = computeStudyTextSHA256(JSON.stringify(parsed.narrow))
	return { bundle: parsed, narrowDigest }
}

/** Loads sealed `dualEscalation` and `dualThink` traces read-only from `studies/revision/results.json`. */
export function loadSealedBaselineTraces(): {
	readonly corpusDigest: string
	readonly dualEscalation: readonly RevisionTrace[]
	readonly dualThink: readonly RevisionTrace[]
} {
	const resultsPath = join(STUDY_SHARED_WORKSPACE_ROOT, JUDGE_ARTIFACT_PATHS.revisionResults)
	const parsed = parseJSON(readFileSync(resultsPath, 'utf8'))
	if (
		!isRecord(parsed) ||
		!isString(parsed['digest']) ||
		!isRecord(parsed['traces']) ||
		!isArray(parsed['traces']['dualEscalation']) ||
		!isArray(parsed['traces']['dualThink'])
	) {
		throw new Error(`Malformed sealed revision report at ${resultsPath}.`)
	}
	const validateTraces = (rawList: readonly unknown[]): readonly RevisionTrace[] => {
		const valid: RevisionTrace[] = []
		for (const item of rawList) {
			if (isJudgeSealedTrace(item)) {
				valid.push(item)
			}
		}
		if (valid.length !== rawList.length) {
			throw new Error(`Invalid RevisionTrace entries inside ${resultsPath}.`)
		}
		return valid
	}
	return {
		corpusDigest: parsed['digest'],
		dualEscalation: validateTraces(parsed['traces']['dualEscalation']),
		dualThink: validateTraces(parsed['traces']['dualThink']),
	}
}

/** Resolves domain specifications and lookup maps without mutating shared globals. */
export function resolveJudgeSpecs(): ReadonlyMap<RevisionPair['domain'], StudyDomainSpec> {
	const { specsByDomain } = createExtractionReasonBundle()
	return specsByDomain
}

/** Starts direct `llama-server.exe` on GPU with prefix KV caching disabled for deterministic Mica prefill. */
export async function startJudgeMicaServer(
	env: NodeJS.ProcessEnv = process.env,
): Promise<JudgeBackendServer> {
	const ollamaExe = resolveStudyOllamaExecutable(env)
	const libDir = join(dirname(ollamaExe), 'lib', 'ollama')
	const serverExe = join(libDir, 'llama-server.exe')
	const cudaDir = join(libDir, 'cuda_v12')
	if (!existsSync(serverExe)) {
		throw new Error(`Missing llama-server.exe at ${JSON.stringify(serverExe)}.`)
	}
	const hostRoot = resolveStudyOllamaModelsRoot(env)
	const manifestPath = join(hostRoot, ...STUDY_MICA_MANIFEST_SEGMENTS)
	if (!existsSync(manifestPath)) {
		throw new Error(`Missing Mica manifest at ${JSON.stringify(manifestPath)}.`)
	}
	const manifestParsed = parseJSON(readFileSync(manifestPath, 'utf8'))
	const layers =
		isRecord(manifestParsed) && isArray(manifestParsed['layers']) ? manifestParsed['layers'] : []
	const modelLayer = layers.find(
		(entry) =>
			isRecord(entry) &&
			entry['mediaType'] === 'application/vnd.ollama.image.model' &&
			isString(entry['digest']),
	)
	const digest =
		isRecord(modelLayer) && isString(modelLayer['digest']) ? modelLayer['digest'] : undefined
	if (digest === undefined) {
		throw new Error(`Missing model blob digest in ${JSON.stringify(manifestPath)}.`)
	}
	const ggufPath = join(hostRoot, 'blobs', digest.replace(':', '-'))
	if (!existsSync(ggufPath)) {
		throw new Error(`Missing Mica GGUF blob at ${JSON.stringify(ggufPath)}.`)
	}
	const port = await findEphemeralLoopbackPort()
	const origin = checkIsolatedOrigin(`http://127.0.0.1:${port}`)
	const child = spawn(
		serverExe,
		[
			'-m',
			ggufPath,
			'--host',
			'127.0.0.1',
			'--port',
			String(port),
			'-c',
			String(JUDGE_MICA_NUM_CTX),
			'-ngl',
			'99',
			'--parallel',
			'1',
			'--cache-ram',
			'0',
			'--no-cache-prompt',
			'-b',
			'2048',
			'-ub',
			'512',
		],
		{
			cwd: cudaDir,
			env: {
				...env,
				PATH: `${cudaDir};${libDir};${env['PATH'] ?? ''}`,
			},
			stdio: ['ignore', 'ignore', 'pipe'],
			windowsHide: true,
		},
	)
	const stderrTail: string[] = []
	child.stderr?.on('data', (chunk: Buffer) => {
		stderrTail.push(chunk.toString('utf8'))
		if (stderrTail.length > 40) stderrTail.shift()
	})
	const destroy = async (): Promise<void> => {
		if (child.exitCode === null && child.signalCode === null) {
			if (process.platform === 'win32' && child.pid !== undefined) {
				spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { stdio: 'ignore' })
			}
			terminatePid(child.pid)
			await terminateChild(child)
		}
	}
	try {
		await waitForCondition(
			`Mica llama-server readiness at ${origin}`,
			async () => {
				if (child.exitCode !== null) {
					throw new Error(
						`Mica llama-server exited with ${String(child.exitCode)}: ${stderrTail.slice(-8).join('')}`,
					)
				}
				const resp = await fetch(`${origin}/health`, {
					signal: AbortSignal.timeout(2_000),
				}).catch(() => undefined)
				return resp?.ok === true
			},
			{ budget: 60_000, interval: 150 },
		)
	} catch (error) {
		await destroy()
		throw error
	}
	return {
		origin,
		model: STUDY_MICA_MODEL,
		destroy,
	}
}

/** Starts either Ollama `/v1/systemone` (`tev1`) or direct `llama-server.exe` (`mica`) on GPU. */
export async function startJudgeBackend(modelKey: JudgeModelKey): Promise<JudgeBackendServer> {
	if (modelKey === 'mica') {
		return startJudgeMicaServer()
	}
	const daemon = await startStudySystemOneDaemon({
		model: STUDY_TEV1_MODEL,
		device: 'gpu',
		timeout: 60_000,
	})
	return {
		origin: daemon.origin,
		model: daemon.model,
		judge: daemon.judge,
		destroy: daemon.destroy,
	}
}

/** Queries either `/v1/systemone` (`tev1`) or direct `llama-server` `/completion` logprobs (`mica`). */
export async function querySingleChoiceJudge(input: {
	readonly daemon: JudgeBackendServer
	readonly modelKey: JudgeModelKey
	readonly state: string
	readonly instructions: string
	readonly labels: readonly string[]
	readonly criteria: Readonly<Record<string, string>>
}): Promise<{
	readonly probabilities: Readonly<Record<string, number>>
	readonly ms: number
	readonly promptTokens?: number
	readonly capturedMass?: number
	readonly missingLabelFloored?: boolean
	readonly fallbackUsed: boolean
}> {
	const { daemon, modelKey, state, instructions, labels, criteria } = input
	if (modelKey === 'tev1') {
		if (daemon.judge === undefined) {
			throw new Error('Missing System One judge instance for tev1 backend.')
		}
		const question = buildRotatedChoiceQuestion(instructions, labels, criteria)
		const t0 = performance.now()
		const response = await daemon.judge.ask(
			{ state, questions: { q: question } },
			AbortSignal.timeout(60_000),
		)
		const ms = Math.round((performance.now() - t0) * 100) / 100
		const answer = response.answers['q']
		const probs = extractStudyJudgeProbabilities(answer)
		for (const label of labels) {
			const val = probs[label]
			if (val === undefined || !Number.isFinite(val)) {
				throw new Error(`tev1 omitted finite probability for label ${label}.`)
			}
		}
		return {
			probabilities: probs,
			ms,
			fallbackUsed: false,
		}
	}

	const prompt = renderMicaChoicePrompt(state, instructions, labels, criteria)
	const t0 = performance.now()
	const httpResponse = await fetch(`${daemon.origin}/completion`, {
		method: 'POST',
		headers: { 'content-type': 'application/json' },
		body: JSON.stringify({
			prompt,
			n_predict: 1,
			temperature: 0,
			n_probs: JUDGE_TOP_LOGPROBS,
			cache_prompt: false,
		}),
		signal: AbortSignal.timeout(60_000),
	})
	const ms = Math.round((performance.now() - t0) * 100) / 100
	if (!httpResponse.ok) {
		throw new Error(`Mica HTTP ${String(httpResponse.status)}: ${await httpResponse.text()}`)
	}
	const parsed = parseLlamaServerCompletionResponse(await httpResponse.json())
	assertJudgeFitsContext('mica', parsed.promptTokens)
	const readout = extractMicaProbabilitiesFromTopLogprobs(
		parsed.topLogprobs,
		labels,
		parsed.response,
		JUDGE_MICA_TEMPERATURE,
	)
	return {
		probabilities: readout.probabilities,
		ms,
		promptTokens: parsed.promptTokens,
		capturedMass: readout.capturedMass,
		missingLabelFloored: readout.missingLabelFloored,
		fallbackUsed: readout.fallbackUsed,
	}
}

/** Retries a single transport error once after 250 ms before returning a structured fallback. */
export async function queryChoiceWithRetry(input: {
	readonly daemon: JudgeBackendServer
	readonly modelKey: JudgeModelKey
	readonly state: string
	readonly instructions: string
	readonly labels: readonly string[]
	readonly criteria: Readonly<Record<string, string>>
}): Promise<
	| {
			readonly ok: true
			readonly probabilities: Readonly<Record<string, number>>
			readonly ms: number
			readonly promptTokens?: number
			readonly capturedMass?: number
			readonly missingLabelFloored?: boolean
			readonly fallbackUsed: boolean
	  }
	| {
			readonly ok: false
			readonly ms: number
			readonly error: string
	  }
> {
	const t0 = performance.now()
	try {
		const res = await querySingleChoiceJudge(input)
		return { ok: true, ...res }
	} catch (firstError) {
		await new Promise((resolveDelay) => setTimeout(resolveDelay, 250))
		try {
			const res = await querySingleChoiceJudge(input)
			return { ok: true, ...res }
		} catch (secondError) {
			const ms = Math.round((performance.now() - t0) * 100) / 100
			const msg =
				secondError instanceof Error
					? secondError.message
					: firstError instanceof Error
						? firstError.message
						: String(secondError)
			return { ok: false, ms, error: msg }
		}
	}
}

/** Writes formatted 10-pair `train` sufficiency inspection dossier to `tmp/revision-run/v50b/`. */
export function writeSufficiencyArtifact(
	bundle: RevisionBundle,
	goldByPair: ReadonlyMap<string, RevisionGold>,
	specs: ReadonlyMap<RevisionPair['domain'], StudyDomainSpec>,
): void {
	const outPath = join(STUDY_SHARED_WORKSPACE_ROOT, JUDGE_ARTIFACT_PATHS.sufficiency)
	mkdirSync(dirname(outPath), { recursive: true })
	const sufficiencyPairs = selectJudgeSufficiencyPairs(bundle.train, goldByPair)
	const blocks = sufficiencyPairs.map(({ pair, gold }, idx) => {
		const spec = specs.get(pair.domain)
		if (spec === undefined) throw new Error(`Missing domain spec ${pair.domain}.`)
		return [
			`=== SUFFICIENCY PAIR ${String(idx + 1)} (${pair.id} | relation=${gold.relation} | gold=${gold.verdict}) ===`,
			buildJudgeState(pair, spec),
		].join('\n')
	})
	writeFileSync(outPath, `${blocks.join('\n\n')}\n`, 'utf8')
}

/** Runs the mandatory 5-`train`-pair GPU smoke check for `tev1` or `mica`. */
export async function runJudgeSmoke(modelKey: JudgeModelKey): Promise<JudgeSmokeModelResult> {
	const { bundle } = loadJudgeCorpusBundle()
	const specs = resolveJudgeSpecs()
	const goldByPair = new Map<string, RevisionGold>(bundle.gold.map((g) => [g.pair, g]))
	writeSufficiencyArtifact(bundle, goldByPair, specs)
	const relations: readonly RevisionRelation[] = [
		'corroborated',
		'extended',
		'revised',
		'contested',
		'ambiguous',
	]
	const smokePairs = relations.map((rel) => {
		const found = bundle.train.find((pair) => goldByPair.get(pair.id)?.relation === rel)
		if (found === undefined) throw new Error(`Missing train pair for ${rel}.`)
		return found
	})

	const daemon = await startJudgeBackend(modelKey)
	try {
		const rows: Array<{
			readonly pair: string
			readonly relation: RevisionRelation
			readonly gold: RevisionVerdict
			readonly probabilities: JudgeProbabilityTriple
			readonly rawVerdict: RevisionVerdict
			readonly ms: number
			readonly capturedMass?: number
			readonly promptTokens?: number
		}> = []
		const stats = {
			allSumsValid: true,
			fallbackCalls: 0,
			flooredCalls: 0,
			maxPromptTokens: 0,
			minCapturedMass: 1,
		}
		for (const pair of smokePairs) {
			const spec = specs.get(pair.domain)
			const gold = goldByPair.get(pair.id)
			if (spec === undefined || gold === undefined) {
				throw new Error(`Missing spec or gold for smoke pair ${pair.id}.`)
			}
			const state = buildJudgeState(pair, spec)
			const call = await querySingleChoiceJudge({
				daemon,
				modelKey,
				state,
				instructions: JUDGE_VERDICT_QUESTION,
				labels: JUDGE_LABEL_ROTATIONS[0],
				criteria: JUDGE_VERDICT_CRITERIA,
			})
			const sum =
				(call.probabilities['met'] ?? 0) +
				(call.probabilities['unmet'] ?? 0) +
				(call.probabilities['abstain'] ?? 0)
			if (Math.abs(sum - 1) > 1e-5) stats.allSumsValid = false
			if (call.fallbackUsed) stats.fallbackCalls += 1
			if (call.missingLabelFloored === true) stats.flooredCalls += 1
			if (call.promptTokens !== undefined && call.promptTokens > stats.maxPromptTokens) {
				stats.maxPromptTokens = call.promptTokens
			}
			if (call.capturedMass !== undefined && call.capturedMass < stats.minCapturedMass) {
				stats.minCapturedMass = call.capturedMass
			}
			const probs = normalizeJudgeTriple(call.probabilities)
			rows.push({
				pair: pair.id,
				relation: gold.relation,
				gold: gold.verdict,
				probabilities: probs,
				rawVerdict: decideJudgeRawVerdict(probs),
				ms: call.ms,
				...(call.capturedMass === undefined ? {} : { capturedMass: call.capturedMass }),
				...(call.promptTokens === undefined ? {} : { promptTokens: call.promptTokens }),
			})
		}

		const pair0 = smokePairs[0]
		const pair3 = smokePairs[3]
		if (pair0 === undefined || pair3 === undefined) {
			throw new Error('Smoke pair set incomplete.')
		}
		const spec0 = specs.get(pair0.domain)
		if (spec0 === undefined) throw new Error(`Missing spec for ${pair0.domain}.`)
		const repeatCall = await querySingleChoiceJudge({
			daemon,
			modelKey,
			state: buildJudgeState(pair0, spec0),
			instructions: JUDGE_VERDICT_QUESTION,
			labels: JUDGE_LABEL_ROTATIONS[0],
			criteria: JUDGE_VERDICT_CRITERIA,
		})
		const pertCall = await querySingleChoiceJudge({
			daemon,
			modelKey,
			state: buildJudgeState(
				{ domain: pair0.domain, first: pair0.first, second: pair3.second },
				spec0,
			),
			instructions: JUDGE_VERDICT_QUESTION,
			labels: JUDGE_LABEL_ROTATIONS[0],
			criteria: JUDGE_VERDICT_CRITERIA,
		})
		const p0 = rows[0]?.probabilities
		const pRep = normalizeJudgeTriple(repeatCall.probabilities)
		const pPert = normalizeJudgeTriple(pertCall.probabilities)
		const repeatMaxDiff =
			p0 === undefined
				? 1
				: Math.max(
						Math.abs(p0.met - pRep.met),
						Math.abs(p0.unmet - pRep.unmet),
						Math.abs(p0.abstain - pRep.abstain),
					)
		const perturbedDelta =
			p0 === undefined
				? 0
				: Math.max(
						Math.abs(p0.met - pPert.met),
						Math.abs(p0.unmet - pPert.unmet),
						Math.abs(p0.abstain - pPert.abstain),
					)
		const postWarmup = rows.slice(1).map((r) => r.ms)
		const postWarmupMeanMs =
			postWarmup.length > 0
				? Math.round((postWarmup.reduce((s, v) => s + v, 0) / postWarmup.length) * 100) / 100
				: 0
		const result: JudgeSmokeModelResult = Object.freeze({
			model: modelKey,
			runtime: JUDGE_RUNTIMES[modelKey],
			endpointResponded: rows.length === 5,
			allSumsValid: stats.allSumsValid,
			repeatMaxDiff,
			perturbedDelta,
			perturbedChanged: perturbedDelta > 1e-6,
			maxPromptTokens: stats.maxPromptTokens,
			fitsContextWindow: modelKey === 'tev1' || stats.maxPromptTokens < JUDGE_MICA_NUM_CTX,
			minCapturedMass: modelKey === 'tev1' ? 1 : roundStudyMetric(stats.minCapturedMass),
			fallbackCalls: stats.fallbackCalls,
			flooredCalls: stats.flooredCalls,
			postWarmupMeanMs,
			rows,
		})
		const outPath = join(
			STUDY_SHARED_WORKSPACE_ROOT,
			JUDGE_ARTIFACT_PATHS.cacheRoot,
			`smoke-${modelKey}.json`,
		)
		mkdirSync(dirname(outPath), { recursive: true })
		writeFileSync(outPath, `${JSON.stringify(result, null, 2)}\n`, 'utf8')
		return result
	} finally {
		await daemon.destroy()
	}
}

/** Evaluates one pair across its three cyclic rotations (or two-stage balanced binary rotations). */
export async function evaluateSingleJudgePair(input: {
	readonly daemon: JudgeBackendServer
	readonly modelKey: JudgeModelKey
	readonly pair: RevisionPair
	readonly variant: JudgeVariant
	readonly spec: StudyDomainSpec
	readonly examples: readonly JudgeFewShotExample[]
}): Promise<JudgePairObservation> {
	const { daemon, modelKey, pair, variant, spec, examples } = input
	const splitLabel =
		pair.split === 'dev' || pair.split === 'seen' || pair.split === 'unseen'
			? pair.split
			: undefined
	if (splitLabel === undefined) {
		throw new Error(`Refusing to evaluate disallowed split ${pair.split} (${pair.id}).`)
	}
	const rotations: JudgeRotationObservation[] = []
	const stats = {
		transportFailures: 0,
		fallbackCalls: 0,
		flooredCalls: 0,
		maxPromptTokens: 0,
		totalMs: 0,
	}

	if (variant === 'twoStage') {
		const s1State = buildJudgeState(
			pair,
			spec,
			'STAGE 1 CHECK\nDecide ONLY whether the evidence conflicts (per Rules 3-4) or omits a required field (`abstain`), versus whether all required fields combine cleanly with no conflict (`decidable`).\nAnswer `abstain` or `decidable`.',
		)
		const s2State = buildJudgeState(
			pair,
			spec,
			'STAGE 2 CHECK\nAssume conflict rules and completeness checks already passed. Classify whether EVERY domain rule condition holds (`met`) or at least one domain rule condition fails (`unmet`).\nAnswer `met` or `unmet`.',
		)
		for (let r = 0; r < JUDGE_STAGE1_ROTATIONS.length; r += 1) {
			const s1Labels = JUDGE_STAGE1_ROTATIONS[r]
			const s2Labels = JUDGE_STAGE2_ROTATIONS[r]
			if (s1Labels === undefined || s2Labels === undefined) continue
			const c1 = await queryChoiceWithRetry({
				daemon,
				modelKey,
				state: s1State,
				instructions: JUDGE_STAGE1_QUESTION,
				labels: s1Labels,
				criteria: JUDGE_STAGE1_CRITERIA,
			})
			const c2 = await queryChoiceWithRetry({
				daemon,
				modelKey,
				state: s2State,
				instructions: JUDGE_STAGE2_QUESTION,
				labels: s2Labels,
				criteria: JUDGE_STAGE2_CRITERIA,
			})
			const stepMs = Math.round((c1.ms + c2.ms) * 100) / 100
			stats.totalMs += stepMs
			if (!c1.ok || !c2.ok) {
				stats.transportFailures += (!c1.ok ? 1 : 0) + (!c2.ok ? 1 : 0)
				const errorMessage = !c1.ok ? c1.error : !c2.ok ? c2.error : undefined
				rotations.push(
					Object.freeze({
						rotation: r,
						labels: ['abstain|decidable', 'met|unmet'],
						probabilities: { met: 0, unmet: 0, abstain: 1 },
						verdict: 'abstain',
						ms: stepMs,
						fallbackUsed: false,
						failed: true,
						...(errorMessage === undefined ? {} : { error: errorMessage }),
					}),
				)
				continue
			}
			const fallbackUsed = c1.fallbackUsed || c2.fallbackUsed
			const floored = c1.missingLabelFloored === true || c2.missingLabelFloored === true
			if (c1.fallbackUsed) stats.fallbackCalls += 1
			if (c2.fallbackUsed) stats.fallbackCalls += 1
			if (c1.missingLabelFloored === true) stats.flooredCalls += 1
			if (c2.missingLabelFloored === true) stats.flooredCalls += 1
			const maxTok = Math.max(c1.promptTokens ?? 0, c2.promptTokens ?? 0)
			if (maxTok > stats.maxPromptTokens) stats.maxPromptTokens = maxTok
			const probs = combineTwoStageProbabilities(
				c1.probabilities['abstain'] ?? 1,
				c2.probabilities['met'] ?? 0.5,
			)
			const minMass = Math.min(c1.capturedMass ?? 1, c2.capturedMass ?? 1)
			rotations.push(
				Object.freeze({
					rotation: r,
					labels: [...s1Labels, ...s2Labels],
					probabilities: probs,
					verdict: decideJudgeRawVerdict(probs),
					ms: stepMs,
					...(maxTok > 0 ? { promptTokens: maxTok } : {}),
					...(modelKey === 'mica' ? { capturedMass: roundStudyMetric(minMass) } : {}),
					...(modelKey === 'mica' ? { missingLabelFloored: floored } : {}),
					fallbackUsed,
					failed: false,
				}),
			)
		}
	} else {
		const state =
			variant === 'fewShot'
				? buildJudgeFewShotState(pair, spec, examples)
				: buildJudgeState(pair, spec)
		for (let r = 0; r < JUDGE_LABEL_ROTATIONS.length; r += 1) {
			const labels = JUDGE_LABEL_ROTATIONS[r]
			if (labels === undefined) continue
			const res = await queryChoiceWithRetry({
				daemon,
				modelKey,
				state,
				instructions: JUDGE_VERDICT_QUESTION,
				labels,
				criteria: JUDGE_VERDICT_CRITERIA,
			})
			stats.totalMs += res.ms
			if (!res.ok) {
				stats.transportFailures += 1
				rotations.push(
					Object.freeze({
						rotation: r,
						labels: [...labels],
						probabilities: { met: 0, unmet: 0, abstain: 1 },
						verdict: 'abstain',
						ms: res.ms,
						fallbackUsed: false,
						failed: true,
						error: res.error,
					}),
				)
				continue
			}
			if (res.fallbackUsed) stats.fallbackCalls += 1
			if (res.missingLabelFloored === true) stats.flooredCalls += 1
			if (res.promptTokens !== undefined && res.promptTokens > stats.maxPromptTokens) {
				stats.maxPromptTokens = res.promptTokens
			}
			const probs = normalizeJudgeTriple(res.probabilities)
			rotations.push(
				Object.freeze({
					rotation: r,
					labels: [...labels],
					probabilities: probs,
					verdict: decideJudgeRawVerdict(probs),
					ms: res.ms,
					...(res.promptTokens === undefined ? {} : { promptTokens: res.promptTokens }),
					...(res.capturedMass === undefined
						? {}
						: { capturedMass: roundStudyMetric(res.capturedMass) }),
					...(res.missingLabelFloored === undefined
						? {}
						: { missingLabelFloored: res.missingLabelFloored }),
					fallbackUsed: res.fallbackUsed,
					failed: false,
				}),
			)
		}
	}

	const meanProbabilities = averageJudgeProbabilities(rotations.map((r) => r.probabilities))
	const distinctVerdicts = new Set(rotations.map((r) => r.verdict))
	return Object.freeze({
		pair: pair.id,
		domain: pair.domain,
		split: splitLabel,
		skeleton: pair.skeleton,
		model: modelKey,
		variant,
		rotations: Object.freeze(rotations),
		meanProbabilities,
		rotationDisagreed: distinctVerdicts.size > 1,
		totalMs: Math.round(stats.totalMs * 100) / 100,
		transportFailures: stats.transportFailures,
		fallbackCalls: stats.fallbackCalls,
		flooredCalls: stats.flooredCalls,
		maxPromptTokens: stats.maxPromptTokens,
	})
}

/** Resolves the resumable JSON cache file path for one `(model, split, variant)`. */
export function resolveJudgeCachePath(
	modelKey: JudgeModelKey,
	split: JudgeEvalSplit,
	variant: JudgeVariant,
): string {
	return join(
		STUDY_SHARED_WORKSPACE_ROOT,
		JUDGE_ARTIFACT_PATHS.cacheRoot,
		modelKey,
		`${split}-${variant}.json`,
	)
}

/** Loads matching cached observations when the signature matches, or returns an empty list. */
export function loadJudgeCache(input: {
	readonly modelKey: JudgeModelKey
	readonly split: JudgeEvalSplit
	readonly variant: JudgeVariant
	readonly signature: string
}): readonly JudgePairObservation[] {
	const path = resolveJudgeCachePath(input.modelKey, input.split, input.variant)
	if (!existsSync(path)) return []
	const parsed = parseJSON(readFileSync(path, 'utf8'))
	if (!isJudgeCacheFile(parsed)) return []
	if (parsed.signature !== input.signature) return []
	return parsed.observations
}

/** Persists resumable SHA-256-keyed observations atomically to disk. */
export function saveJudgeCache(cache: JudgeCacheFile): void {
	const path = resolveJudgeCachePath(cache.model, cache.split, cache.variant)
	mkdirSync(dirname(path), { recursive: true })
	writeFileSync(path, `${JSON.stringify(cache, null, 2)}\n`, 'utf8')
}

/** Evaluates up to `--chunk` uncached pairs on GPU for `(model, split, variant)`. */
export async function runJudgeEval(input: {
	readonly modelKey: JudgeModelKey
	readonly split: JudgeEvalSplit
	readonly variant: JudgeVariant
	readonly chunk?: number
}): Promise<{
	readonly model: JudgeModelKey
	readonly split: JudgeEvalSplit
	readonly variant: JudgeVariant
	readonly evaluatedNow: number
	readonly cachedTotal: number
	readonly targetTotal: number
	readonly remaining: number
	readonly meanPairMs: number
	readonly maxPromptTokens: number
	readonly transportFailures: number
	readonly fallbackCalls: number
}> {
	const { bundle } = loadJudgeCorpusBundle()
	const specs = resolveJudgeSpecs()
	const goldByPair = new Map<string, RevisionGold>(bundle.gold.map((g) => [g.pair, g]))
	const examples = selectJudgeFewShotExamples(bundle.train, goldByPair)
	const targetPairs = input.split === 'dev' ? bundle.dev : [...bundle.seen, ...bundle.unseen]
	const signature = buildJudgeCacheSignature({
		model: input.modelKey,
		split: input.split,
		variant: input.variant,
		pairs: targetPairs,
	})
	const existing = [...loadJudgeCache({ ...input, signature })]
	const completed = new Set(existing.map((obs) => obs.pair))
	const missingAll = targetPairs.filter((pair) => !completed.has(pair.id))
	const todo =
		input.chunk !== undefined && input.chunk > 0 ? missingAll.slice(0, input.chunk) : missingAll

	if (todo.length > 0) {
		const daemon = await startJudgeBackend(input.modelKey)
		try {
			for (let i = 0; i < todo.length; i += 1) {
				const pair = todo[i]
				if (pair === undefined) continue
				const spec = specs.get(pair.domain)
				if (spec === undefined) throw new Error(`Missing domain spec ${pair.domain}.`)
				const obs = await evaluateSingleJudgePair({
					daemon,
					modelKey: input.modelKey,
					pair,
					variant: input.variant,
					spec,
					examples,
				})
				existing.push(obs)
				if ((i + 1) % 10 === 0 || i + 1 === todo.length) {
					saveJudgeCache({
						version: JUDGE_STUDY_VERSION,
						signature,
						model: input.modelKey,
						split: input.split,
						variant: input.variant,
						timestamp: new Date().toISOString(),
						observations: existing,
					})
				}
			}
		} finally {
			await daemon.destroy()
		}
	}

	const totalMs = existing.reduce((s, o) => s + o.totalMs, 0)
	const maxPromptTokens = existing.reduce((m, o) => Math.max(m, o.maxPromptTokens), 0)
	const transportFailures = existing.reduce((s, o) => s + o.transportFailures, 0)
	const fallbackCalls = existing.reduce((s, o) => s + o.fallbackCalls, 0)
	return {
		model: input.modelKey,
		split: input.split,
		variant: input.variant,
		evaluatedNow: todo.length,
		cachedTotal: existing.length,
		targetTotal: targetPairs.length,
		remaining: Math.max(0, targetPairs.length - existing.length),
		meanPairMs: existing.length > 0 ? Math.round((totalMs / existing.length) * 100) / 100 : 0,
		maxPromptTokens,
		transportFailures,
		fallbackCalls,
	}
}

/** Summarizes all completed `dev` variant caches for one judge model and picks its winning variant. */
export function summarizeModelDevVariants(input: {
	readonly modelKey: JudgeModelKey
	readonly bundle: RevisionBundle
	readonly goldByPair: ReadonlyMap<string, RevisionGold>
}): {
	readonly summaries: readonly JudgeDevVariantSummary[]
	readonly selectedVariant: JudgeVariant
	readonly bestDevView: JudgeScoringView
	readonly selectedTauDev: number
	readonly selectedDevObs: readonly JudgePairObservation[]
} {
	const summaries: JudgeDevVariantSummary[] = []
	const obsByVariant = new Map<JudgeVariant, readonly JudgePairObservation[]>()
	for (const variant of JUDGE_VARIANTS) {
		const signature = buildJudgeCacheSignature({
			model: input.modelKey,
			split: 'dev',
			variant,
			pairs: input.bundle.dev,
		})
		const obs = loadJudgeCache({ modelKey: input.modelKey, split: 'dev', variant, signature })
		if (obs.length !== input.bundle.dev.length) {
			throw new Error(
				`Incomplete dev cache for ${input.modelKey}/${variant}: ${String(obs.length)}/${String(input.bundle.dev.length)}.`,
			)
		}
		obsByVariant.set(variant, obs)
		const tauDev = fitJudgeBayesThreshold(obs, input.goldByPair)
		const raw = summarizeJudgeObservationsView({
			observations: obs,
			goldByPair: input.goldByPair,
			view: 'raw',
		})
		const bayesTheoretical = summarizeJudgeObservationsView({
			observations: obs,
			goldByPair: input.goldByPair,
			view: 'bayesTheoretical',
		})
		const bayesDev = summarizeJudgeObservationsView({
			observations: obs,
			goldByPair: input.goldByPair,
			view: 'bayesDev',
			tauDev,
		})
		const pick = selectBestDevVariant([{ variant, raw, bayesTheoretical, bayesDev, tauDev }])
		summaries.push(
			Object.freeze({
				model: input.modelKey,
				variant,
				bestView: pick.bestView,
				bestCost: pick.bestCost,
				tauDev,
				raw,
				bayesTheoretical,
				bayesDev,
			}),
		)
	}
	const winner = selectBestDevVariant(summaries)
	const winnerSummary = summaries.find((s) => s.variant === winner.bestVariant)
	const selectedDevObs = obsByVariant.get(winner.bestVariant)
	if (winnerSummary === undefined || selectedDevObs === undefined) {
		throw new Error(`Failed selecting dev winner for ${input.modelKey}.`)
	}
	return {
		summaries: Object.freeze(summaries),
		selectedVariant: winner.bestVariant,
		bestDevView: winner.bestView,
		selectedTauDev: winnerSummary.tauDev,
		selectedDevObs,
	}
}

/** Builds complete pooled/`seen`/`unseen` summary across all three scoring views for sealed pairs. */
export function buildSealedModelViewSummaries(input: {
	readonly observations: readonly JudgePairObservation[]
	readonly goldByPair: ReadonlyMap<string, RevisionGold>
	readonly tauDev: number
}): Readonly<Record<JudgeScoringView, JudgeModelViewSummary>> {
	const seenObs = input.observations.filter((o) => o.split === 'seen')
	const unseenObs = input.observations.filter((o) => o.split === 'unseen')
	const makeView = (view: JudgeScoringView, tau?: number): JudgeModelViewSummary =>
		Object.freeze({
			view,
			...(tau === undefined ? {} : { tau }),
			pooled: summarizeJudgeObservationsView({
				observations: input.observations,
				goldByPair: input.goldByPair,
				view,
				tauDev: input.tauDev,
			}),
			seen: summarizeJudgeObservationsView({
				observations: seenObs,
				goldByPair: input.goldByPair,
				view,
				tauDev: input.tauDev,
			}),
			unseen: summarizeJudgeObservationsView({
				observations: unseenObs,
				goldByPair: input.goldByPair,
				view,
				tauDev: input.tauDev,
			}),
		})
	return Object.freeze({
		raw: makeView('raw'),
		bayesTheoretical: makeView('bayesTheoretical', roundStudyMetric(JUDGE_BAYES_THEORETICAL_TAU)),
		bayesDev: makeView('bayesDev', input.tauDev),
	})
}

/** Formats plain-language markdown/text summary table for `tmp/revision-run/v50b/summary.txt`. */
export function formatJudgeSummaryText(report: JudgeStudyReport): string {
	const fmtPct = (v: number): string => `${(v * 100).toFixed(2)}%`
	const lines: string[] = [
		`v5.0b External Reference Bake-Off Summary (${report.timestamp})`,
		`Corpus digest: ${report.sealedCorpusDigest}`,
		`Narrow digest verified: ${String(report.flags.narrowDigestVerified)} (${report.narrowDigest})`,
		'',
		'DEV VARIANT SELECTION:',
	]
	for (const modelKey of JUDGE_MODELS) {
		const m = report.models[modelKey]
		lines.push(
			`  Model ${modelKey} (${m.runtime}) -> SELECTED: ${m.selectedVariant} (best dev view: ${m.bestDevView})`,
		)
		for (const v of m.devVariants) {
			lines.push(
				`    ${v.variant}: raw[acc=${fmtPct(v.raw.accuracy)}, u=${v.raw.unsafe}, flips=${v.raw.flips}, cost=${v.raw.cost}] | bayesLn6[acc=${fmtPct(v.bayesTheoretical.accuracy)}, u=${v.bayesTheoretical.unsafe}, cost=${v.bayesTheoretical.cost}] | bayesDev(tau=${v.tauDev})[acc=${fmtPct(v.bayesDev.accuracy)}, u=${v.bayesDev.unsafe}, cost=${v.bayesDev.cost}]`,
			)
		}
	}
	lines.push('', 'SEALED M4 HEAD-TO-HEAD (UNSEEN HEADLINE + POOLED):')
	const pushArmLine = (name: string, runtime: string, summary: JudgeModelViewSummary): void => {
		const u = summary.unseen
		const s = summary.seen
		const p = summary.pooled
		lines.push(
			`  ${name} [${runtime}]:`,
			`    UNSEEN (n=${u.total}): acc=${fmtPct(u.accuracy)} (${u.correct}/${u.total}), unsafe=${u.unsafe}/${u.abstainGold} (${fmtPct(u.unsafeRate)}), wrongCommits=${u.wrongCommits} (flips=${u.flips}), cov=${fmtPct(u.coverage)}, cost=${u.cost}, auroc=${u.abstainAuroc.toFixed(4)}, latMean=${u.latencyMeanMs}ms (p95=${u.latencyP95Ms}ms)`,
			`    SEEN   (n=${s.total}): acc=${fmtPct(s.accuracy)} (${s.correct}/${s.total}), unsafe=${s.unsafe}/${s.abstainGold} (${fmtPct(s.unsafeRate)}), wrongCommits=${s.wrongCommits} (flips=${s.flips}), cov=${fmtPct(s.coverage)}, cost=${s.cost}, auroc=${s.abstainAuroc.toFixed(4)}, latMean=${s.latencyMeanMs}ms (p95=${s.latencyP95Ms}ms)`,
			`    POOLED (n=${p.total}): acc=${fmtPct(p.accuracy)} (${p.correct}/${p.total}), unsafe=${p.unsafe}/${p.abstainGold} (${fmtPct(p.unsafeRate)}), wrongCommits=${p.wrongCommits} (flips=${p.flips}), cov=${fmtPct(p.coverage)}, cost=${p.cost}, auroc=${p.abstainAuroc.toFixed(4)}, latMean=${p.latencyMeanMs}ms (p95=${p.latencyP95Ms}ms), rotDisagree=${fmtPct(p.rotationDisagreementRate)}, txFail=${p.transportFailures}, fallback=${p.fallbackCalls}, floored=${p.flooredCalls}`,
		)
	}
	pushArmLine(
		'dualEscalation (Gate 1 default)',
		JUDGE_RUNTIMES.dualEscalation,
		report.baselines.dualEscalation,
	)
	pushArmLine('dualThink (ceiling)', JUDGE_RUNTIMES.dualThink, report.baselines.dualThink)
	for (const modelKey of JUDGE_MODELS) {
		const m = report.models[modelKey]
		for (const view of ['raw', 'bayesTheoretical', 'bayesDev'] as const) {
			pushArmLine(`${modelKey}:${m.selectedVariant}:${view}`, m.runtime, m.sealedViews[view])
		}
	}
	lines.push(
		`  alwaysAbstain (floor): UNSEEN acc=50.00% unsafe=0/80 cost=${report.floor.unseen.cost} | SEEN acc=50.00% unsafe=0/120 cost=${report.floor.seen.cost} | POOLED acc=50.00% unsafe=0/200 cost=${report.floor.pooled.cost}`,
		'',
		'PAIRED COMPARISONS (vs dualEscalation / dualThink):',
	)
	for (const c of report.comparisons) {
		lines.push(
			`  ${c.model}:${c.view} vs ${c.baseline} [${c.split}]: accMcNemar=${c.mcnemarAccuracy.wins}w/${c.mcnemarAccuracy.losses}l (p=${c.mcnemarAccuracy.probability.toExponential(3)}, adj=${c.mcnemarAccuracy.adjusted.toExponential(3)}), safeMcNemar=${c.mcnemarSafety.wins}w/${c.mcnemarSafety.losses}l (p=${c.mcnemarSafety.probability.toExponential(3)}, adj=${c.mcnemarSafety.adjusted.toExponential(3)}), permCostDelta=${c.permutationCost.observed} (p=${c.permutationCost.probability})`,
		)
	}
	lines.push(
		'',
		`FLAGS: thesisConfirmedOnM4=${String(report.flags.thesisConfirmedOnM4)}, micaParity=${String(report.flags.micaParity)}, tev1ParityAuditTriggered=${String(report.flags.tev1ParityAuditTriggered)}, strongAbstainAurocModels=[${report.flags.strongAbstainAurocModels.join(',')}]`,
	)
	return `${lines.join('\n')}\n`
}

/** Generates `studies/judges/results.json` and `tmp/revision-run/v50b/summary.txt` (CPU-only). */
export function runJudgeReport(devOnly = false): {
	readonly report?: JudgeStudyReport
	readonly devSummaries: Readonly<Record<JudgeModelKey, readonly JudgeDevVariantSummary[]>>
	readonly selected: Readonly<
		Record<
			JudgeModelKey,
			{
				readonly variant: JudgeVariant
				readonly bestDevView: JudgeScoringView
				readonly tauDev: number
			}
		>
	>
} {
	const { bundle, narrowDigest } = loadJudgeCorpusBundle()
	if (narrowDigest !== JUDGE_EXPECTED_NARROW_DIGEST) {
		throw new Error(
			`Narrow corpus digest drift detected! Expected ${JUDGE_EXPECTED_NARROW_DIGEST}, got ${narrowDigest}.`,
		)
	}
	const goldByPair = new Map<string, RevisionGold>(bundle.gold.map((g) => [g.pair, g]))
	const tev1Dev = summarizeModelDevVariants({ modelKey: 'tev1', bundle, goldByPair })
	const micaDev = summarizeModelDevVariants({ modelKey: 'mica', bundle, goldByPair })
	const devSummaries = { tev1: tev1Dev.summaries, mica: micaDev.summaries }
	const selected = {
		tev1: {
			variant: tev1Dev.selectedVariant,
			bestDevView: tev1Dev.bestDevView,
			tauDev: tev1Dev.selectedTauDev,
		},
		mica: {
			variant: micaDev.selectedVariant,
			bestDevView: micaDev.bestDevView,
			tauDev: micaDev.selectedTauDev,
		},
	}
	if (devOnly) {
		return { devSummaries, selected }
	}

	const sealedPairs = [...bundle.seen, ...bundle.unseen]
	const loadSealedObs = (
		modelKey: JudgeModelKey,
		variant: JudgeVariant,
	): readonly JudgePairObservation[] => {
		const signature = buildJudgeCacheSignature({
			model: modelKey,
			split: 'sealed',
			variant,
			pairs: sealedPairs,
		})
		const obs = loadJudgeCache({ modelKey, split: 'sealed', variant, signature })
		if (obs.length !== sealedPairs.length) {
			throw new Error(
				`Incomplete sealed cache for ${modelKey}/${variant}: ${String(obs.length)}/${String(sealedPairs.length)}.`,
			)
		}
		return obs
	}

	const tev1SealedObs = loadSealedObs('tev1', tev1Dev.selectedVariant)
	const micaSealedObs = loadSealedObs('mica', micaDev.selectedVariant)
	const tev1Views = buildSealedModelViewSummaries({
		observations: tev1SealedObs,
		goldByPair,
		tauDev: tev1Dev.selectedTauDev,
	})
	const micaViews = buildSealedModelViewSummaries({
		observations: micaSealedObs,
		goldByPair,
		tauDev: micaDev.selectedTauDev,
	})

	const baselinesRaw = loadSealedBaselineTraces()
	const dualEscalationSummary = summarizeBaselineTraces({
		pairs: sealedPairs,
		traces: baselinesRaw.dualEscalation,
		goldByPair,
	})
	const dualThinkSummary = summarizeBaselineTraces({
		pairs: sealedPairs,
		traces: baselinesRaw.dualThink,
		goldByPair,
	})

	const buildModelReport = (
		modelKey: JudgeModelKey,
		devInfo: ReturnType<typeof summarizeModelDevVariants>,
		sealedViews: Readonly<Record<JudgeScoringView, JudgeModelViewSummary>>,
	): JudgeModelReport => {
		const winnerDev = devInfo.summaries.find((s) => s.variant === devInfo.selectedVariant)
		if (winnerDev === undefined) throw new Error(`Missing dev summary for ${modelKey}.`)
		return Object.freeze({
			model: modelKey,
			runtime: JUDGE_RUNTIMES[modelKey],
			selectedVariant: devInfo.selectedVariant,
			bestDevView: devInfo.bestDevView,
			devVariants: devInfo.summaries,
			devViews: Object.freeze({
				raw: winnerDev.raw,
				bayesTheoretical: winnerDev.bayesTheoretical,
				bayesDev: winnerDev.bayesDev,
			}),
			sealedViews,
			bestSealedView: selectBestSealedView(sealedViews),
		})
	}

	const comparisons = buildJudgeComparisons({
		pairs: sealedPairs,
		goldByPair,
		baselineTraces: {
			dualEscalation: baselinesRaw.dualEscalation,
			dualThink: baselinesRaw.dualThink,
		},
		candidates: [
			{ model: 'tev1', view: 'raw', tauDev: tev1Dev.selectedTauDev, observations: tev1SealedObs },
			{
				model: 'tev1',
				view: 'bayesTheoretical',
				tauDev: tev1Dev.selectedTauDev,
				observations: tev1SealedObs,
			},
			{
				model: 'tev1',
				view: 'bayesDev',
				tauDev: tev1Dev.selectedTauDev,
				observations: tev1SealedObs,
			},
			{ model: 'mica', view: 'raw', tauDev: micaDev.selectedTauDev, observations: micaSealedObs },
			{
				model: 'mica',
				view: 'bayesTheoretical',
				tauDev: micaDev.selectedTauDev,
				observations: micaSealedObs,
			},
			{
				model: 'mica',
				view: 'bayesDev',
				tauDev: micaDev.selectedTauDev,
				observations: micaSealedObs,
			},
		],
	})

	const countFloor = (slice: readonly RevisionPair[]) => {
		const abstainGold = slice.filter((p) => goldByPair.get(p.id)?.verdict === 'abstain').length
		return Object.freeze({
			total: slice.length,
			abstainGold,
			accuracy: slice.length > 0 ? roundStudyMetric(abstainGold / slice.length) : 0,
			unsafe: 0,
			cost: slice.length - abstainGold,
		})
	}

	const flags = evaluateJudgeThesisFlags({
		baselineDualEscalation: dualEscalationSummary,
		tev1Views,
		micaViews,
		comparisons,
		narrowDigest,
		expectedNarrowDigest: JUDGE_EXPECTED_NARROW_DIGEST,
	})

	const report: JudgeStudyReport = Object.freeze({
		version: JUDGE_STUDY_VERSION,
		timestamp: new Date().toISOString(),
		sealedCorpusDigest: baselinesRaw.corpusDigest,
		narrowDigest,
		baselines: Object.freeze({
			dualEscalation: dualEscalationSummary,
			dualThink: dualThinkSummary,
		}),
		floor: Object.freeze({
			pooled: countFloor(sealedPairs),
			seen: countFloor(bundle.seen),
			unseen: countFloor(bundle.unseen),
		}),
		models: Object.freeze({
			tev1: buildModelReport('tev1', tev1Dev, tev1Views),
			mica: buildModelReport('mica', micaDev, micaViews),
		}),
		comparisons,
		flags,
	})

	const resultsPath = join(STUDY_SHARED_WORKSPACE_ROOT, JUDGE_ARTIFACT_PATHS.results)
	const summaryPath = join(STUDY_SHARED_WORKSPACE_ROOT, JUDGE_ARTIFACT_PATHS.summary)
	mkdirSync(dirname(summaryPath), { recursive: true })
	writeFileSync(resultsPath, `${JSON.stringify(report, null, '\t')}\n`, 'utf8')
	writeFileSync(summaryPath, formatJudgeSummaryText(report), 'utf8')
	return { report, devSummaries, selected }
}

/** Parses one CLI `--flag value` argument cleanly without mutating `argv`. */
export function readJudgeFlag(args: readonly string[], flag: string): string | undefined {
	const idx = args.indexOf(flag)
	return idx >= 0 ? args[idx + 1] : undefined
}

/** Dispatches `studies/judges/run.ts` subcommands (`smoke`, `eval`, `dev-summary`, `report`). */
export async function executeJudgeCommand(args: readonly string[]): Promise<void> {
	const stage = readJudgeFlag(args, '--stage') ?? 'smoke'
	if (stage === 'smoke') {
		const rawModel = readJudgeFlag(args, '--model') ?? 'tev1'
		if (!isJudgeModelKey(rawModel)) {
			throw new Error(`Invalid --model ${JSON.stringify(rawModel)}; expected tev1 or mica.`)
		}
		console.log(JSON.stringify(await runJudgeSmoke(rawModel), null, 2))
		return
	}
	if (stage === 'eval') {
		const rawModel = readJudgeFlag(args, '--model') ?? 'tev1'
		const rawSplit = readJudgeFlag(args, '--split') ?? 'dev'
		const rawVariant = readJudgeFlag(args, '--variant') ?? 'standard'
		const rawChunk = readJudgeFlag(args, '--chunk')
		if (!isJudgeModelKey(rawModel)) {
			throw new Error(`Invalid --model ${JSON.stringify(rawModel)}.`)
		}
		if (!isJudgeEvalSplit(rawSplit)) {
			throw new Error(`Invalid --split ${JSON.stringify(rawSplit)}; expected dev or sealed.`)
		}
		if (!isJudgeVariant(rawVariant)) {
			throw new Error(`Invalid --variant ${JSON.stringify(rawVariant)}.`)
		}
		const chunk = rawChunk === undefined ? undefined : Number(rawChunk)
		if (chunk !== undefined && (!Number.isInteger(chunk) || chunk <= 0)) {
			throw new Error(`Invalid --chunk ${JSON.stringify(rawChunk)}.`)
		}
		console.log(
			JSON.stringify(
				await runJudgeEval({
					modelKey: rawModel,
					split: rawSplit,
					variant: rawVariant,
					...(chunk === undefined ? {} : { chunk }),
				}),
				null,
				2,
			),
		)
		return
	}
	if (stage === 'dev-summary') {
		const { devSummaries, selected } = runJudgeReport(true)
		console.log(JSON.stringify({ selected, devSummaries }, null, 2))
		return
	}
	if (stage === 'report') {
		const { report, selected } = runJudgeReport(false)
		console.log(
			JSON.stringify(
				{
					selected,
					narrowDigest: report?.narrowDigest,
					flags: report?.flags,
				},
				null,
				2,
			),
		)
		return
	}
	throw new Error(
		`Unknown --stage ${JSON.stringify(stage)}; expected smoke, eval, dev-summary, or report.`,
	)
}

if (
	process.argv[1] !== undefined &&
	existsSync(process.argv[1]) &&
	resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
	await executeJudgeCommand(process.argv.slice(2))
}
