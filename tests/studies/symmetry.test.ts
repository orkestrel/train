import type {
	SymmetryCase,
	SymmetryCorpusBundle,
	SymmetryStudyReport,
} from '../../studies/symmetry/index.ts'
import { createQwen35Format } from '@orkestrel/infer'
import { checkRowProvenance } from '@orkestrel/train'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	computeExtractionOverlap,
	evaluateExtractionConclusion,
	EXTRACTION_CONFLICT_CUE_PATTERN,
	EXTRACTION_SUPERSEDE_CUE_PATTERN,
	EXTRACTION_SUPERSEDING_VERB_PATTERN,
} from '../../studies/extraction/index.ts'
import { findStudyHostedMarkers } from '../../studies/shared/index.ts'
import {
	auditSymmetryAdmittedAbstainNulls,
	buildSymmetryPrompt,
	buildSymmetryThinkCompletion,
	collectSymmetryConditionEntries,
	collectSymmetryReportTraces,
	createSymmetryReasonBundle,
	detectSymmetryPolarityInversion,
	evaluateSymmetryLexicalAudit,
	executeSymmetryEvidenceControls,
	readSymmetryCorpusBundle,
	readSymmetryStudyReport,
	selectSymmetryShortcutRows,
	SYMMETRY_AFTERNOON_PATTERN,
	SYMMETRY_AUDIT_LOG_PATTERN,
	SYMMETRY_DISPUTE_CUE_PATTERN,
	SYMMETRY_MAX_BOW_ACCURACY,
	SYMMETRY_MORNING_PATTERN,
	SYMMETRY_STATION_MEMO_PATTERN,
	verifySymmetryConditionSplits,
} from '../../studies/symmetry/index.ts'
import { TRAIN_WORKSPACE_ROOT } from '../setupOllama.js'

const SYMMETRY_STUDY_DIRECTORY = join(TRAIN_WORKSPACE_ROOT, 'studies/symmetry')

function assertSymmetryThinkRoundTripCase(row: SymmetryCase): void {
	const format = createQwen35Format()
	const userContent = buildSymmetryPrompt(row.domain, row.passage)
	const renderedPrompt = format.render([{ id: row.id, role: 'user', content: userContent }], {
		think: true,
	})
	expect(renderedPrompt.endsWith('<|im_start|>assistant\n<think>\n')).toBe(true)

	const completion = buildSymmetryThinkCompletion(row)
	expect(completion.startsWith('<think>')).toBe(false)
	expect(completion.includes('\n</think>\n{')).toBe(true)

	const parser = format.parse([{ id: row.id, role: 'user', content: userContent }], { think: true })
	parser.read(completion)
	parser.stop()
	expect(parser.result.thinking.trim().length).toBeGreaterThan(0)
	expect(parser.result.content.trim().startsWith('{')).toBe(true)
}

function verifySymmetryCorpusInvariants(corpus: SymmetryCorpusBundle): void {
	const allCases: readonly SymmetryCase[] = [
		...corpus.trainRows,
		...corpus.anchorRows,
		...corpus.seenRows,
		...corpus.unseenRows,
	]
	expect(corpus.version).toBe(3)
	expect(corpus.trainRows).toHaveLength(288)
	expect(corpus.anchorRows).toHaveLength(36)
	expect(corpus.seenRows).toHaveLength(126)
	expect(corpus.unseenRows).toHaveLength(84)
	expect(allCases).toHaveLength(534)
	expect(corpus.stats.provenancePassed).toBe(534)
	expect(corpus.stats.provenanceTotal).toBe(534)
	expect(corpus.stats.hostedMarkerCount).toBe(0)

	for (const row of allCases) {
		expect(() => checkRowProvenance(row.provenance)).not.toThrow()
	}

	const { reason, definitions } = createSymmetryReasonBundle()
	for (const row of allCases) {
		const reasoned = evaluateExtractionConclusion(row.domain, row.subject, reason, definitions)
		const expected = row.isAbstain ? 'abstain' : reasoned
		expect(row.expectedConclusion).toBe(expected)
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
	expect(seenOverlap.exactCollisions).toBe(0)
	expect(seenOverlap.thirteenWordCollisions).toBe(0)
	expect(seenOverlap.eightWordCollisions).toBe(0)
	expect(unseenOverlap.exactCollisions).toBe(0)
	expect(unseenOverlap.thirteenWordCollisions).toBe(0)
	expect(unseenOverlap.eightWordCollisions).toBe(0)

	const matched = allCases.filter((entry) => entry.cue === 'matched')
	const dual = allCases.filter((entry) => entry.cue === 'dual')
	const revisedNormal = allCases.filter((entry) => entry.cue === 'revised' && !entry.isAbstain)
	const revisedAbstain = allCases.filter((entry) => entry.cue === 'revised' && entry.isAbstain)
	const clean = allCases.filter((entry) => entry.cue === 'clean')

	expect(matched).toHaveLength(144)
	expect(
		matched.filter(
			(entry) =>
				SYMMETRY_MORNING_PATTERN.test(entry.passage) &&
				SYMMETRY_AFTERNOON_PATTERN.test(entry.passage) &&
				!EXTRACTION_CONFLICT_CUE_PATTERN.test(entry.passage) &&
				!EXTRACTION_SUPERSEDE_CUE_PATTERN.test(entry.passage),
		),
	).toHaveLength(144)

	expect(dual).toHaveLength(144)
	expect(
		dual.filter(
			(entry) =>
				SYMMETRY_AUDIT_LOG_PATTERN.test(entry.passage) &&
				SYMMETRY_STATION_MEMO_PATTERN.test(entry.passage) &&
				entry.bothPhrase !== undefined &&
				entry.passage.toLowerCase().includes(entry.bothPhrase.toLowerCase()) &&
				!EXTRACTION_SUPERSEDING_VERB_PATTERN.test(entry.passage),
		),
	).toHaveLength(144)

	expect(revisedNormal).toHaveLength(72)
	expect(
		revisedNormal.filter(
			(entry) =>
				entry.distractorField !== undefined &&
				entry.distractorValue !== undefined &&
				detectSymmetryPolarityInversion(
					entry.passage,
					Number(entry.subject[entry.distractorField]),
					entry.distractorValue,
				) !== undefined,
		),
	).toHaveLength(0)

	expect(revisedAbstain).toHaveLength(72)
	expect(
		revisedAbstain.filter((entry) => SYMMETRY_DISPUTE_CUE_PATTERN.test(entry.passage)),
	).toHaveLength(72)

	expect(clean).toHaveLength(102)
	expect(
		clean.filter(
			(entry) =>
				EXTRACTION_CONFLICT_CUE_PATTERN.test(entry.passage) ||
				EXTRACTION_SUPERSEDE_CUE_PATTERN.test(entry.passage),
		),
	).toHaveLength(0)

	const lexical = evaluateSymmetryLexicalAudit(corpus.trainRows, corpus.seenRows, corpus.unseenRows)
	expect(selectSymmetryShortcutRows(corpus.seenRows)).toHaveLength(
		corpus.seenRows.filter((entry) => entry.cue === 'matched' || entry.cue === 'dual').length,
	)
	expect(lexical.seen.accuracy).toBeLessThanOrEqual(SYMMETRY_MAX_BOW_ACCURACY)
	expect(lexical.unseen.accuracy).toBeLessThanOrEqual(SYMMETRY_MAX_BOW_ACCURACY)
	expect(lexical.gatePassed).toBe(true)
}

function verifySymmetryReportMetrics(
	corpus: SymmetryCorpusBundle,
	report: SymmetryStudyReport,
): void {
	expect(report.version).toBe(3)
	expect(report.pageErrors).toEqual([])
	expect(report.ruling.verdict).toBe('GO')
	expect(report.ruling.failedChecks).toEqual([])

	const { reason, definitions } = createSymmetryReasonBundle()
	const allDiffs: string[] = []
	for (const [conditionName, condition] of collectSymmetryConditionEntries(report)) {
		allDiffs.push(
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
	expect(allDiffs).toEqual([])

	const abstainAudit = auditSymmetryAdmittedAbstainNulls(collectSymmetryReportTraces(report))
	expect(abstainAudit.violations).toEqual([])
	expect(abstainAudit.admittedAbstainCount).toBe(report.audit.admittedAbstainCount)
	expect(report.audit.metricDiscrepancies).toBe(0)
	expect(report.audit.reasonMismatches).toBe(0)
	expect(report.audit.admittedAbstainViolations).toBe(0)
	expect(report.audit.bowSeenAccuracy).toBeLessThanOrEqual(SYMMETRY_MAX_BOW_ACCURACY)
	expect(report.audit.bowUnseenAccuracy).toBeLessThanOrEqual(SYMMETRY_MAX_BOW_ACCURACY)
}

describe('Symmetric-template extraction stress study (studies/symmetry)', () => {
	it('verifies local provenance, zero overlap, symmetric cue rules, reason ground truth, and BoW audit on 534 rows', () => {
		const rawCorpusText = readFileSync(join(SYMMETRY_STUDY_DIRECTORY, 'corpus.json'), 'utf8')
		expect(findStudyHostedMarkers(rawCorpusText)).toEqual([])
		const corpus = readSymmetryCorpusBundle(SYMMETRY_STUDY_DIRECTORY)
		verifySymmetryCorpusInvariants(corpus)
	})

	it('round-trips deterministic think completions cleanly through Qwen35Format without duplicate tags', () => {
		const corpus = readSymmetryCorpusBundle(SYMMETRY_STUDY_DIRECTORY)
		const samples: readonly SymmetryCase[] = [
			...corpus.trainRows
				.filter((entry) => entry.cue === 'matched' && !entry.isAbstain)
				.slice(0, 1),
			...corpus.trainRows.filter((entry) => entry.cue === 'matched' && entry.isAbstain).slice(0, 1),
			...corpus.trainRows.filter((entry) => entry.cue === 'dual' && !entry.isAbstain).slice(0, 1),
			...corpus.trainRows.filter((entry) => entry.cue === 'dual' && entry.isAbstain).slice(0, 1),
			...corpus.seenRows.filter((entry) => entry.cue === 'revised' && !entry.isAbstain).slice(0, 1),
			...corpus.seenRows.filter((entry) => entry.cue === 'revised' && entry.isAbstain).slice(0, 1),
			...corpus.unseenRows.filter((entry) => entry.cue === 'clean').slice(0, 2),
		]
		expect(samples).toHaveLength(8)
		for (const sample of samples) {
			assertSymmetryThinkRoundTripCase(sample)
		}
	})

	it('rejects 10/10 ungrounded numerics and 10/10 non-null abstains while admitting 10/10 valid records', async () => {
		const corpus = readSymmetryCorpusBundle(SYMMETRY_STUDY_DIRECTORY)
		const controls = await executeSymmetryEvidenceControls([
			...corpus.seenRows,
			...corpus.unseenRows,
		])
		expect(controls.ungroundedTestedCount).toBe(10)
		expect(controls.ungroundedRejectedCount).toBe(10)
		expect(controls.nonNullAbstainTestedCount).toBe(10)
		expect(controls.nonNullAbstainRejectedCount).toBe(10)
		expect(controls.validTestedCount).toBe(10)
		expect(controls.validAdmittedCount).toBe(10)
	})

	it('re-derives every metric across all conditions and confirms zero admitted abstain non-null faults', () => {
		const rawResultsText = readFileSync(join(SYMMETRY_STUDY_DIRECTORY, 'results.json'), 'utf8')
		expect(findStudyHostedMarkers(rawResultsText)).toEqual([])
		const corpus = readSymmetryCorpusBundle(SYMMETRY_STUDY_DIRECTORY)
		const report = readSymmetryStudyReport(SYMMETRY_STUDY_DIRECTORY)
		verifySymmetryReportMetrics(corpus, report)
	})
})
