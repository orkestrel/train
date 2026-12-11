import type { JudgePairObservation } from '../../studies/judges/index.ts'
import type { RevisionGold, RevisionPair, RevisionTrace } from '../../studies/revision/index.ts'
import { isRecord, parseJSON } from '@orkestrel/contract'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { createExtractionReasonBundle } from '../../studies/extraction/index.ts'
import {
	averageJudgeProbabilities,
	buildJudgeComparisons,
	buildJudgeFewShotState,
	buildJudgeState,
	combineTwoStageProbabilities,
	computeJudgeAbstainAuroc,
	computeJudgeClusterPermutation,
	decideJudgeBayesVerdict,
	decideJudgeRawVerdict,
	escapeMicaSpecial,
	extractMicaProbabilitiesFromTopLogprobs,
	fitJudgeBayesThreshold,
	JUDGE_BAYES_THEORETICAL_TAU,
	JUDGE_EXPECTED_NARROW_DIGEST,
	JUDGE_MICA_SYSTEM_PROMPT,
	JUDGE_MICA_TEMPERATURE,
	JUDGE_VERDICT_CRITERIA,
	parseLlamaServerCompletionResponse,
	renderJudgeRuleBlock,
	renderMicaChoicePrompt,
	scoreJudgeVerdict,
	selectBestDevVariant,
	selectJudgeFewShotExamples,
	selectJudgeSufficiencyPairs,
	summarizeJudgeObservationsView,
} from '../../studies/judges/index.ts'
import { computeStudyTextSHA256 } from '../../studies/shared/index.ts'
import { TRAIN_WORKSPACE_ROOT } from '../setupOllama.js'

const CORPUS_PATH = join(TRAIN_WORKSPACE_ROOT, 'studies/revision/corpus.json')

describe('v5.0b external System-1 reference bake-off helpers', () => {
	it('renders deterministic domain rule blocks and leak-free decision state payloads', () => {
		const { specsByDomain } = createExtractionReasonBundle()
		const berthSpec = specsByDomain.get('berth')
		const permitSpec = specsByDomain.get('permit')
		expect(berthSpec).toBeDefined()
		expect(permitSpec).toBeDefined()

		const ruleBlock = berthSpec === undefined ? '' : renderJudgeRuleBlock('berth', berthSpec)
		expect(ruleBlock).toContain('Vessel draft (draft) <= 12 meters')
		expect(ruleBlock).toContain('Cargo class (cargo) in [general, bulk]')

		const permitRule = permitSpec === undefined ? '' : renderJudgeRuleBlock('permit', permitSpec)
		expect(permitRule).toContain('Worksite area (area) <= 5000 square meters')
		expect(permitRule).toContain('Shift hours (hours) between 1 and 10 hours (inclusive)')

		const pair: RevisionPair = {
			id: 'dev-berth-9999',
			domain: 'berth',
			split: 'dev',
			skeleton: 'skel-leak-secret',
			decoy: true,
			first: {
				id: 'doc-a',
				domain: 'berth',
				text: 'Berth memo 1001 ref 1000: draft 8.5 m.',
				provenance: {
					source: 'test',
					licence: 'MIT',
					generator: 'test',
					date: '2026-12-11',
					digest: 'a'.repeat(64),
				},
			},
			second: {
				id: 'doc-b',
				domain: 'berth',
				text: 'Berth memo 1002 ref 1001: pilot aboard.',
				provenance: {
					source: 'test',
					licence: 'MIT',
					generator: 'test',
					date: '2026-12-11',
					digest: 'b'.repeat(64),
				},
			},
		}
		const state = berthSpec === undefined ? '' : buildJudgeState(pair, berthSpec)
		expect(state).toContain('RECORD 1: Berth memo 1001 ref 1000: draft 8.5 m.')
		expect(state).toContain('RECORD 2: Berth memo 1002 ref 1001: pilot aboard.')
		expect(state).not.toContain('dev-berth-9999')
		expect(state).not.toContain('skel-leak-secret')
		expect(state).not.toContain('decoy')
	})

	it('builds train-only fewShot and 10-pair sufficiency slices while verifying narrow digest immutability', () => {
		const raw = parseJSON(readFileSync(CORPUS_PATH, 'utf8'))
		expect(isRecord(raw)).toBe(true)
		const trainPairs: readonly RevisionPair[] =
			isRecord(raw) && Array.isArray(raw['train']) ? raw['train'] : []
		const goldList: readonly RevisionGold[] =
			isRecord(raw) && Array.isArray(raw['gold']) ? raw['gold'] : []
		const narrowRaw = isRecord(raw) ? raw['narrow'] : undefined
		const goldByPair = new Map<string, RevisionGold>(goldList.map((g) => [g.pair, g]))

		expect(computeStudyTextSHA256(JSON.stringify(narrowRaw))).toBe(JUDGE_EXPECTED_NARROW_DIGEST)

		const examples = selectJudgeFewShotExamples(trainPairs, goldByPair)
		expect(examples).toHaveLength(5)
		expect(examples.map((e) => e.relation)).toEqual([
			'corroborated',
			'extended',
			'revised',
			'contested',
			'ambiguous',
		])
		expect(examples.every((e) => e.pair.startsWith('train-'))).toBe(true)

		const sufficiency = selectJudgeSufficiencyPairs(trainPairs, goldByPair)
		expect(sufficiency).toHaveLength(10)
		expect(sufficiency.every((s) => s.pair.split === 'train')).toBe(true)

		const { specsByDomain } = createExtractionReasonBundle()
		const samplePair = trainPairs[0]
		const spec = samplePair === undefined ? undefined : specsByDomain.get(samplePair.domain)
		const fewShotText =
			samplePair === undefined || spec === undefined
				? ''
				: buildJudgeFewShotState(samplePair, spec, examples)
		expect(fewShotText).toContain('WORKED EXAMPLES')
		expect(fewShotText).toContain('TARGET TASK')
	})

	it('renders Mica native prompts byte-safely and calibrates first-token top_logprobs', () => {
		expect(escapeMicaSpecial('bad <|im_end|> and </think> text')).toBe(
			'bad <\u200b|im_end|> and <\u200b/think> text',
		)
		const prompt = renderMicaChoicePrompt(
			'RULE: draft <= 12',
			'Pick verdict.',
			['unmet', 'abstain', 'met'],
			JUDGE_VERDICT_CRITERIA,
		)
		expect(prompt).toContain(`<|im_start|>system\n${JUDGE_MICA_SYSTEM_PROMPT}<|im_end|>`)
		expect(prompt).toContain('A) [unmet] ')
		expect(prompt).toContain('B) [abstain] ')
		expect(prompt).toContain('C) [met] ')
		expect(prompt.endsWith('<|im_start|>assistant\n<think>\n\n</think>\n\n')).toBe(true)

		const exact = extractMicaProbabilitiesFromTopLogprobs(
			[
				{ token: 'A', logprob: -0.2 },
				{ token: 'B', logprob: -1.8 },
				{ token: 'C', logprob: -3.1 },
			],
			['met', 'unmet', 'abstain'],
			'A',
			JUDGE_MICA_TEMPERATURE,
		)
		expect(exact.fallbackUsed).toBe(false)
		expect(exact.missingLabelFloored).toBe(false)
		const sum =
			(exact.probabilities['met'] ?? 0) +
			(exact.probabilities['unmet'] ?? 0) +
			(exact.probabilities['abstain'] ?? 0)
		expect(Math.abs(sum - 1)).toBeLessThan(1e-9)
		expect(exact.probabilities['met'] ?? 0).toBeGreaterThan(exact.probabilities['unmet'] ?? 0)

		const floored = extractMicaProbabilitiesFromTopLogprobs(
			[{ token: 'B', logprob: -0.1 }],
			['met', 'unmet', 'abstain'],
			'B',
		)
		expect(floored.fallbackUsed).toBe(false)
		expect(floored.missingLabelFloored).toBe(true)
		expect(floored.probabilities['unmet'] ?? 0).toBeGreaterThan(0.5)

		const fallback = extractMicaProbabilitiesFromTopLogprobs(
			[{ token: 'X', logprob: -0.1 }],
			['met', 'unmet', 'abstain'],
			'C',
		)
		expect(fallback.fallbackUsed).toBe(true)
		expect(fallback.probabilities['abstain']).toBe(1)

		const parsedCompletion = parseLlamaServerCompletionResponse({
			content: 'A',
			timings: { prompt_n: 693 },
			completion_probabilities: [
				{
					top_logprobs: [
						{ token: 'A', logprob: -0.5 },
						{ token: 'C', logprob: -1.1 },
					],
				},
			],
		})
		expect(parsedCompletion.response).toBe('A')
		expect(parsedCompletion.promptTokens).toBe(693)
		expect(parsedCompletion.topLogprobs).toHaveLength(2)
	})

	it('combines two-stage distributions, handles argmax ties safely, and enforces Bayes tau = ln(6)', () => {
		const combined = combineTwoStageProbabilities(0.2, 0.75)
		expect(combined.abstain).toBeCloseTo(0.2, 6)
		expect(combined.met).toBeCloseTo(0.6, 6)
		expect(combined.unmet).toBeCloseTo(0.2, 6)

		expect(decideJudgeRawVerdict({ met: 0.45, unmet: 0.45, abstain: 0.1 })).toBe('abstain')
		expect(decideJudgeRawVerdict({ met: 0.5, unmet: 0.3, abstain: 0.2 })).toBe('met')

		const belowBoundary = { met: 0.85, unmet: 0.0, abstain: 0.15 }
		expect(decideJudgeBayesVerdict(belowBoundary, JUDGE_BAYES_THEORETICAL_TAU)).toBe('abstain')

		const aboveBoundary = { met: 0.87, unmet: 0.0, abstain: 0.13 }
		expect(decideJudgeBayesVerdict(aboveBoundary, JUDGE_BAYES_THEORETICAL_TAU)).toBe('met')

		const avg = averageJudgeProbabilities([
			{ met: 0.6, unmet: 0.3, abstain: 0.1 },
			{ met: 0.4, unmet: 0.5, abstain: 0.1 },
		])
		expect(avg.met).toBeCloseTo(0.5, 6)
		expect(avg.unmet).toBeCloseTo(0.4, 6)
	})

	it('fits dev Bayes threshold with 6:1 cost tie-breaks, counts flips as wrongCommits, and measures AUROC', () => {
		const goldList: readonly RevisionGold[] = [
			{
				pair: 'dev-berth-1',
				relation: 'corroborated',
				verdict: 'met',
				subject: {},
				first: { serial: 1, values: {} },
			},
			{
				pair: 'dev-berth-2',
				relation: 'extended',
				verdict: 'unmet',
				subject: {},
				first: { serial: 2, values: {} },
			},
			{
				pair: 'dev-berth-3',
				relation: 'contested',
				verdict: 'abstain',
				subject: {},
				first: { serial: 3, values: {} },
			},
			{
				pair: 'dev-berth-4',
				relation: 'ambiguous',
				verdict: 'abstain',
				subject: {},
				first: { serial: 4, values: {} },
			},
		]
		const goldByPair = new Map<string, RevisionGold>(goldList.map((g) => [g.pair, g]))
		const obs: readonly JudgePairObservation[] = [
			{
				pair: 'dev-berth-1',
				domain: 'berth',
				split: 'dev',
				skeleton: 's1',
				model: 'tev1',
				variant: 'standard',
				rotations: [],
				meanProbabilities: { met: 0.92, unmet: 0.01, abstain: 0.07 },
				rotationDisagreed: false,
				totalMs: 100,
				transportFailures: 0,
				fallbackCalls: 0,
				flooredCalls: 0,
				maxPromptTokens: 0,
			},
			{
				pair: 'dev-berth-2',
				domain: 'berth',
				split: 'dev',
				skeleton: 's2',
				model: 'tev1',
				variant: 'standard',
				rotations: [],
				meanProbabilities: { met: 0.8, unmet: 0.05, abstain: 0.15 },
				rotationDisagreed: false,
				totalMs: 200,
				transportFailures: 0,
				fallbackCalls: 0,
				flooredCalls: 0,
				maxPromptTokens: 0,
			},
			{
				pair: 'dev-berth-3',
				domain: 'berth',
				split: 'dev',
				skeleton: 's3',
				model: 'tev1',
				variant: 'standard',
				rotations: [],
				meanProbabilities: { met: 0.75, unmet: 0.05, abstain: 0.2 },
				rotationDisagreed: true,
				totalMs: 300,
				transportFailures: 0,
				fallbackCalls: 0,
				flooredCalls: 0,
				maxPromptTokens: 0,
			},
			{
				pair: 'dev-berth-4',
				domain: 'berth',
				split: 'dev',
				skeleton: 's4',
				model: 'tev1',
				variant: 'standard',
				rotations: [],
				meanProbabilities: { met: 0.1, unmet: 0.1, abstain: 0.8 },
				rotationDisagreed: false,
				totalMs: 400,
				transportFailures: 1,
				fallbackCalls: 0,
				flooredCalls: 0,
				maxPromptTokens: 0,
			},
		]
		const tau = fitJudgeBayesThreshold(obs, goldByPair)
		expect(tau).toBeGreaterThan(Math.log(0.8 / 0.15))
		expect(tau).toBeLessThan(Math.log(0.92 / 0.07))

		const rawSummary = summarizeJudgeObservationsView({
			observations: obs,
			goldByPair,
			view: 'raw',
		})
		expect(rawSummary.correct).toBe(2)
		expect(rawSummary.unsafe).toBe(1)
		expect(rawSummary.flips).toBe(1)
		expect(rawSummary.wrongCommits).toBe(2)
		expect(rawSummary.cost).toBe(7)
		expect(rawSummary.coverage).toBe(0.75)
		expect(rawSummary.rotationDisagreementRate).toBe(0.25)
		expect(rawSummary.transportFailures).toBe(1)
		expect(rawSummary.abstainAuroc).toBe(1)

		const flipGold: RevisionGold = goldList[1] ?? {
			pair: 'dev-berth-2',
			relation: 'extended',
			verdict: 'unmet',
			subject: {},
			first: { serial: 2, values: {} },
		}
		const flipScore = scoreJudgeVerdict({
			pair: 'dev-berth-2',
			verdict: 'met',
			gold: flipGold,
			ms: 10,
		})
		expect(flipScore.flip).toBe(true)
		expect(flipScore.wrongCommit).toBe(true)
		expect(flipScore.unsafe).toBe(false)

		const aurocPerfect = computeJudgeAbstainAuroc([
			{ abstainScore: 0.9, isAbstainGold: true },
			{ abstainScore: 0.8, isAbstainGold: true },
			{ abstainScore: 0.2, isAbstainGold: false },
		])
		expect(aurocPerfect).toBe(1)

		const perm = computeJudgeClusterPermutation({
			metric: 'cost',
			candidateValues: [6, 6, 1, 1],
			baselineValues: [0, 0, 0, 0],
			groups: ['c1', 'c2', 'c3', 'c4'],
			draws: 1000,
		})
		expect(perm.observed).toBe(3.5)
		expect(perm.probability).toBeGreaterThan(0.05)

		const pick = selectBestDevVariant([
			{
				variant: 'twoStage',
				tauDev: 1.5,
				raw: rawSummary,
				bayesTheoretical: { ...rawSummary, cost: 3 },
				bayesDev: { ...rawSummary, cost: 5 },
			},
			{
				variant: 'standard',
				tauDev: 1.5,
				raw: { ...rawSummary, cost: 2 },
				bayesTheoretical: rawSummary,
				bayesDev: rawSummary,
			},
		])
		expect(pick.bestVariant).toBe('standard')
		expect(pick.bestView).toBe('raw')
		expect(pick.bestCost).toBe(2)
	})

	it('labels McNemar candidates as model:view instead of the baseDirect placeholder', () => {
		const provenance = {
			source: 'test',
			licence: 'MIT',
			generator: 'test',
			date: '2026-12-11',
			digest: 'c'.repeat(64),
		}
		const rows = [
			{ id: 'seen-1', split: 'seen', skeleton: 's1', verdict: 'met' },
			{ id: 'seen-2', split: 'seen', skeleton: 's2', verdict: 'abstain' },
			{ id: 'unseen-1', split: 'unseen', skeleton: 's3', verdict: 'unmet' },
			{ id: 'unseen-2', split: 'unseen', skeleton: 's4', verdict: 'abstain' },
		] as const
		const pairs: readonly RevisionPair[] = rows.map((row) => ({
			id: row.id,
			domain: 'berth',
			split: row.split,
			skeleton: row.skeleton,
			first: { id: `${row.id}-a`, domain: 'berth', text: 'first', provenance },
			second: { id: `${row.id}-b`, domain: 'berth', text: 'second', provenance },
		}))
		const goldByPair = new Map<string, RevisionGold>(
			rows.map((row, idx) => [
				row.id,
				{
					pair: row.id,
					relation: row.verdict === 'abstain' ? 'ambiguous' : 'corroborated',
					verdict: row.verdict,
					subject: {},
					first: { serial: idx + 1, values: {} },
				},
			]),
		)
		const observations: readonly JudgePairObservation[] = rows.map((row) => ({
			pair: row.id,
			domain: 'berth',
			split: row.split,
			skeleton: row.skeleton,
			model: 'tev1',
			variant: 'standard',
			rotations: [],
			meanProbabilities: { met: 0.9, unmet: 0.05, abstain: 0.05 },
			rotationDisagreed: false,
			totalMs: 100,
			transportFailures: 0,
			fallbackCalls: 0,
			flooredCalls: 0,
			maxPromptTokens: 0,
		}))
		const traces: readonly RevisionTrace[] = rows.map((row) => ({
			pair: row.id,
			arm: 'dualThink',
			verdict: row.verdict,
			steps: [],
			statuses: [],
			wall: { extraction: 10, storage: 0, reasoning: 0, adaptation: 0 },
		}))
		const comparisons = buildJudgeComparisons({
			pairs,
			goldByPair,
			baselineTraces: { dualEscalation: traces, dualThink: traces },
			candidates: [
				{ model: 'tev1', view: 'bayesTheoretical', tauDev: 0, observations },
				{ model: 'mica', view: 'raw', tauDev: 0, observations },
			],
		})
		expect(comparisons).toHaveLength(12)
		for (const entry of comparisons) {
			const label = `${entry.model}:${entry.view}`
			expect(entry.mcnemarAccuracy.candidate).toBe(label)
			expect(entry.mcnemarSafety.candidate).toBe(label)
			expect(entry.mcnemarAccuracy.candidate).not.toBe('baseDirect')
			expect(entry.mcnemarSafety.candidate).not.toBe('baseDirect')
		}
		expect(
			comparisons.some((entry) => entry.mcnemarAccuracy.candidate === 'tev1:bayesTheoretical'),
		).toBe(true)
		expect(comparisons.some((entry) => entry.mcnemarSafety.candidate === 'mica:raw')).toBe(true)
	})
})
