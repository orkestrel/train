import type {
	PipelineCorpusBundle,
	PipelineScoredArm,
	PipelineScoredTrace,
	PipelineStudyReport,
	PipelineUtteranceCase,
} from '../../studies/pipeline/index.ts'
import { createQwen35Format } from '@orkestrel/infer'
import { checkRowProvenance } from '@orkestrel/train'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	auditPipelineAdmittedAbstainNulls,
	buildPipelineDeterministicThinkCompletion,
	buildPipelineExtractionUserContent,
	computePipelineNgramOverlap,
	createPipelineReasonBundle,
	evaluatePipelineSubjectConclusion,
	PIPELINE_CONFLICT_CUE_REGEX,
	PIPELINE_SEALED_ARTIFACTS,
	PIPELINE_SUPERSEDE_CUE_REGEX,
	readPipelineCorpusBundle,
	readPipelineStudyReport,
	runPipelinePlantedGroundingControls,
	verifyPipelineArmSplitsMatchTraces,
} from '../../studies/pipeline/index.ts'
import { findStudyHostedMarkers } from '../../studies/shared/index.ts'
import { TRAIN_WORKSPACE_ROOT } from '../setupOllama.js'

const PIPELINE_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/pipeline')

function collectReportArmEntries(
	report: PipelineStudyReport,
): ReadonlyArray<readonly [string, PipelineScoredArm]> {
	return [
		['base-direct', report.baseDirect],
		['base-think', report.baseThink],
		['explicit-only-lora', report.explicitOnlyLora],
		['direct-lora', report.directLora],
		['think-lora', report.thinkLora],
		['shuffled-think-control', report.shuffledThinkControl],
		['direct-then-think', report.directThenThink],
		['base-then-think', report.baseThenThink],
	]
}

function collectAllTraces(report: PipelineStudyReport): readonly PipelineScoredTrace[] {
	return collectReportArmEntries(report).flatMap(([, arm]) => [
		...arm.seen.traces,
		...arm.unseen.traces,
	])
}

function assertThinkRoundTripCase(row: PipelineUtteranceCase): void {
	const format = createQwen35Format()
	const userContent = buildPipelineExtractionUserContent(row.domain, row.passage)
	const renderedPrompt = format.render([{ id: row.id, role: 'user', content: userContent }], {
		think: true,
	})
	expect(renderedPrompt.endsWith('<|im_start|>assistant\n<think>\n')).toBe(true)

	const completion = buildPipelineDeterministicThinkCompletion(
		row.domain,
		row.subject,
		row.isAbstain,
		row.distractorField,
		row.distractorValue,
		row.conflictField,
		row.conflictPair,
	)
	expect(completion.startsWith('<think>')).toBe(false)
	expect(completion.includes('\n</think>\n{')).toBe(true)

	const parser = format.parse([{ id: row.id, role: 'user', content: userContent }], { think: true })
	parser.read(completion)
	parser.stop()
	expect(parser.result.thinking.trim().length).toBeGreaterThan(0)
	expect(parser.result.content.trim().startsWith('{')).toBe(true)
}

function verifyCorpusBundleInvariants(corpus: PipelineCorpusBundle): void {
	const allCases: readonly PipelineUtteranceCase[] = [
		...corpus.trainRows,
		...corpus.trainCleanAnchors,
		...corpus.evalSeen,
		...corpus.evalUnseen,
	]
	expect(corpus.qwenDigest).toBe(PIPELINE_SEALED_ARTIFACTS.qwenBaseSha256)
	expect(corpus.trainRows.length + corpus.trainCleanAnchors.length).toBe(324)
	expect(corpus.evalSeen).toHaveLength(108)
	expect(corpus.evalUnseen).toHaveLength(72)
	expect(allCases).toHaveLength(504)
	expect(corpus.stats.provenancePassed).toBe(504)
	expect(corpus.stats.provenanceTotal).toBe(504)
	expect(corpus.stats.hostedMarkerCount).toBe(0)

	for (const row of allCases) {
		expect(() => checkRowProvenance(row.provenance)).not.toThrow()
	}

	const { reason, definitions } = createPipelineReasonBundle()
	for (const row of allCases) {
		const reasoned = evaluatePipelineSubjectConclusion(row.domain, row.subject, reason, definitions)
		const expected = row.isAbstain ? 'abstain' : reasoned
		expect(row.expectedConclusion).toBe(expected)
	}

	const trainTexts = [...corpus.trainRows, ...corpus.trainCleanAnchors].map((c) => c.passage)
	const seenOverlap = computePipelineNgramOverlap(
		trainTexts,
		corpus.evalSeen.map((c) => c.passage),
	)
	const unseenOverlap = computePipelineNgramOverlap(
		trainTexts,
		corpus.evalUnseen.map((c) => c.passage),
	)
	expect(seenOverlap.exactCollisions).toBe(0)
	expect(seenOverlap.thirteenWordCollisions).toBe(0)
	expect(seenOverlap.eightWordCollisions).toBe(0)
	expect(unseenOverlap.exactCollisions).toBe(0)
	expect(unseenOverlap.thirteenWordCollisions).toBe(0)
	expect(unseenOverlap.eightWordCollisions).toBe(0)

	const evalAll = [...corpus.evalSeen, ...corpus.evalUnseen]
	const cueFreeAbstains = evalAll.filter((c) => c.cueMode === 'cue-free' && c.isAbstain)
	const advNormals = evalAll.filter((c) => c.cueMode === 'adversarial-cue' && !c.isAbstain)
	const advAbstains = evalAll.filter((c) => c.cueMode === 'adversarial-cue' && c.isAbstain)

	expect(cueFreeAbstains).toHaveLength(30)
	expect(cueFreeAbstains.filter((c) => PIPELINE_CONFLICT_CUE_REGEX.test(c.passage))).toHaveLength(0)
	expect(cueFreeAbstains.filter((c) => PIPELINE_SUPERSEDE_CUE_REGEX.test(c.passage))).toHaveLength(
		0,
	)
	expect(advNormals).toHaveLength(30)
	expect(advNormals.filter((c) => PIPELINE_CONFLICT_CUE_REGEX.test(c.passage))).toHaveLength(30)
	expect(advAbstains).toHaveLength(30)
	expect(advAbstains.filter((c) => PIPELINE_CONFLICT_CUE_REGEX.test(c.passage))).toHaveLength(0)
}

function verifyReportMetricsFromTraces(
	corpus: PipelineCorpusBundle,
	report: PipelineStudyReport,
): void {
	expect(report.pageErrors).toEqual([])
	expect(report.ruling.verdict).toBe('GO')
	expect(report.ruling.failedChecks).toEqual([])
	expect(report.artifacts).toEqual(PIPELINE_SEALED_ARTIFACTS)

	const { reason, definitions } = createPipelineReasonBundle()
	const allDiffs: string[] = []
	for (const [armName, arm] of collectReportArmEntries(report)) {
		allDiffs.push(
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
	expect(allDiffs).toEqual([])

	const abstainAudit = auditPipelineAdmittedAbstainNulls(collectAllTraces(report))
	expect(abstainAudit.admittedAbstainCount).toBe(554)
	expect(abstainAudit.violations).toEqual([])

	expect(report.explicitOnlyLora.seen.overallExactAndAbstain).toBe(0.7222)
	expect(report.explicitOnlyLora.unseen.overallExactAndAbstain).toBe(0.7222)
	expect(report.directLora.seen.overallExactAndAbstain).toBe(0.9815)
	expect(report.directLora.unseen.overallExactAndAbstain).toBe(0.9861)
	expect(report.thinkLora.seen.overallExactAndAbstain).toBe(0.9537)
	expect(report.thinkLora.unseen.overallExactAndAbstain).toBe(0.9722)
	expect(report.thinkLora.seen.thinkStats.naturalCloseRate).toBe(1)
	expect(report.thinkLora.unseen.thinkStats.naturalCloseRate).toBe(1)
	expect(report.baseThink.seen.thinkStats.naturalCloseRate).toBe(0)
	expect(report.baseThink.unseen.thinkStats.naturalCloseRate).toBe(0)
	expect(report.audit.ruling).toBe('STANDS WITH CAVEATS')
	expect(report.audit.metricDiscrepancies).toBe(0)
}

describe('Neuro-symbolic extraction and think-trace pipeline study (studies/pipeline)', () => {
	it('verifies local-only provenance, zero n-gram overlap, cue-stratum rules, and @orkestrel/reason ground truth on 504 rows', () => {
		const rawCorpusText = readFileSync(join(PIPELINE_DIR, 'corpus.json'), 'utf8')
		expect(findStudyHostedMarkers(rawCorpusText)).toEqual([])
		const corpus = readPipelineCorpusBundle(PIPELINE_DIR)
		verifyCorpusBundleInvariants(corpus)
	})

	it('round-trips deterministic <think> completions cleanly through Qwen35Format without duplicate <think> tags', () => {
		const corpus = readPipelineCorpusBundle(PIPELINE_DIR)
		const samples: readonly PipelineUtteranceCase[] = [
			...corpus.trainRows.filter((c) => !c.isAbstain).slice(0, 2),
			...corpus.trainRows.filter((c) => c.isAbstain).slice(0, 2),
			...corpus.evalUnseen.filter((c) => !c.isAbstain).slice(0, 2),
			...corpus.evalUnseen.filter((c) => c.isAbstain).slice(0, 2),
		]
		expect(samples).toHaveLength(8)
		for (const sample of samples) {
			assertThinkRoundTripCase(sample)
		}
	})

	it('rejects 10/10 ungrounded numerics and 10/10 non-null abstain payloads while admitting 10/10 valid controls through createAgent', async () => {
		const corpus = readPipelineCorpusBundle(PIPELINE_DIR)
		const controls = await runPipelinePlantedGroundingControls([
			...corpus.evalSeen,
			...corpus.evalUnseen,
		])
		expect(controls.ungroundedTestedCount).toBe(10)
		expect(controls.ungroundedRejectedCount).toBe(10)
		expect(controls.nonNullAbstainTestedCount).toBe(10)
		expect(controls.nonNullAbstainRejectedCount).toBe(10)
		expect(controls.validTestedCount).toBe(10)
		expect(controls.validAdmittedCount).toBe(10)
	})

	it('re-derives every metric across all 8 conditions and confirms zero admitted abstain non-null violations on results.json', () => {
		const rawResultsText = readFileSync(join(PIPELINE_DIR, 'results.json'), 'utf8')
		expect(findStudyHostedMarkers(rawResultsText)).toEqual([])
		const corpus = readPipelineCorpusBundle(PIPELINE_DIR)
		const report = readPipelineStudyReport(PIPELINE_DIR)
		verifyReportMetricsFromTraces(corpus, report)
	})
})
