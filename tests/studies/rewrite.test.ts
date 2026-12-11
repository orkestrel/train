import { parseJSON } from '@orkestrel/contract'
import { resolveLexicon } from '@orkestrel/interpret'
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	generateStudyRecordsBundle,
	readStudySealedFiles,
	readStudySealManifest,
	scanStudySidePackageImports,
	STUDY_RECORDS_SEED,
	verifyStudySeal,
} from '../../studies/records/index.ts'
import {
	buildRewriteCorpus,
	checkRewriteWrapper,
	createRewriteNarrator,
	isRewriteStudyReport,
	renderRewriteCell,
	REWRITE_CONTROL_CLASSES,
	REWRITE_LEXICONS,
	REWRITE_POOLED_BAR,
	REWRITE_PROBE_CELLS,
	runRewriteCell,
	runRewriteCleanCalibration,
	runRewritePlantedVerifierControls,
	verifyRewriteComposite,
	verifyRewriteText,
} from '../../studies/rewrite/index.ts'
import { findStudyHostedMarkers } from '../../studies/shared/index.ts'
import { TRAIN_WORKSPACE_ROOT } from '../setupOllama.js'

const RECORDS_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/records')
const REWRITE_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/rewrite')
const EXPECTED_ADMITTED = Object.freeze([
	'standard/account:line',
	'standard/account:reasons',
	'plain/account:line',
	'plain/account:reasons',
	'plain/prose:reasons:sentence',
	'plain/prose:reasons:paragraph',
	'concise/account:line',
	'concise/account:reasons',
])

function buildDeterministicSubset(): ReturnType<typeof buildRewriteCorpus> {
	const full = buildRewriteCorpus(STUDY_RECORDS_SEED)
	const domains = ['berth', 'loan', 'lease', 'shipment', 'permit'] as const
	return domains.flatMap((domain) => full.filter((entry) => entry.domain === domain).slice(0, 8))
}

function getRequiredEntry(
	corpus: ReturnType<typeof buildRewriteCorpus>,
	group: string,
): ReturnType<typeof buildRewriteCorpus>[number] {
	const found = corpus.find((entry) => entry.group === group)
	if (found === undefined) throw new Error(`Missing ${group} entry in buildRewriteCorpus().`)
	return found
}

describe('studies/rewrite Wave 3A composite verifier & local SFT/pick study', () => {
	it('keeps sealed records intact, src free of side packages, and rewrite free of hosted markers', () => {
		const seal = readStudySealManifest(RECORDS_DIR)
		expect(verifyStudySeal(seal, readStudySealedFiles(RECORDS_DIR, seal))).toEqual([])
		expect(seal.seed).toBe(STUDY_RECORDS_SEED)
		expect(scanStudySidePackageImports(join(TRAIN_WORKSPACE_ROOT, 'src'))).toEqual([])
		const codeMarkers = readdirSync(REWRITE_DIR)
			.filter((name) => name.endsWith('.ts') || name.endsWith('.json'))
			.flatMap((name) =>
				findStudyHostedMarkers(readFileSync(join(REWRITE_DIR, name), 'utf8')).map(
					(marker) => `${name}: ${marker}`,
				),
			)
		expect(codeMarkers).toEqual([])
	})

	it('rebuilds all 320 sealed subjects with sealed groups and verdict labels', () => {
		const corpus = buildRewriteCorpus()
		const sealed = generateStudyRecordsBundle(STUDY_RECORDS_SEED)
		const verdicts = Object.values(sealed.rowsByDomain)
			.flat()
			.filter((row) => row.task === 'verdict')
		expect(corpus.length).toBe(320)
		expect(corpus.map((entry) => `${entry.group}:${entry.conclusion}`)).toEqual(
			verdicts.map((row) => `${row.group}:${row.label}`),
		)
		expect(corpus.filter((entry) => entry.domain === 'permit').length).toBe(160)
	})

	it('refuses planted structural wrapper faults', () => {
		expect(checkRewriteWrapper('Loan approval holds')).toEqual([])
		expect(checkRewriteWrapper('<think>check</think> Loan approval holds')).toEqual(['think'])
		expect(checkRewriteWrapper('perhaps Loan approval holds')).toEqual(['hedge perhaps'])
		expect(checkRewriteWrapper('x'.repeat(361))).toEqual(['length 361 > 360'])
		expect(
			checkRewriteWrapper('Reword the preceding account into one concise factual sentence'),
		).toEqual(['copy'])
	})

	it('catches directional comparator, cross-field label, and membership polarity faults natively through Narrator.verify', () => {
		const corpus = buildRewriteCorpus()
		const entry = getRequiredEntry(corpus, 'berth-001')
		const narrator = createRewriteNarrator('plain', entry.glossary)
		const lexicon = resolveLexicon(REWRITE_LEXICONS.plain, 'plain')
		const account = narrator.narrate(entry.definition, entry.result)
		const cleanText = renderRewriteCell(account, narrator, 'prose:reasons:sentence')

		const cleanOutcome = verifyRewriteComposite(
			cleanText,
			entry.definition,
			entry.result,
			account,
			narrator,
			entry.subject,
			lexicon,
		)
		expect(cleanOutcome.passed).toBe(true)
		expect(cleanOutcome.clauseFaults).toEqual([])

		const compFault = cleanText.replace('which is at most 12', 'which is above 12')
		const compRaw = verifyRewriteText(
			compFault,
			entry.definition,
			entry.result,
			narrator,
			entry.subject,
		)
		expect(compRaw.passed).toBe(false)
		expect(compRaw.reading.comparisons).toContain('draft')
		const compOutcome = verifyRewriteComposite(
			compFault,
			entry.definition,
			entry.result,
			account,
			narrator,
			entry.subject,
			lexicon,
		)
		expect(compOutcome.rawPassed).toBe(false)
		expect(compOutcome.passed).toBe(false)
		expect(compOutcome.clauseFaults).toEqual([])

		const labelFault = cleanText.replace('Cargo class is general', 'Harbor pilot is general')
		const labelRaw = verifyRewriteText(
			labelFault,
			entry.definition,
			entry.result,
			narrator,
			entry.subject,
		)
		expect(labelRaw.passed).toBe(false)
		const labelOutcome = verifyRewriteComposite(
			labelFault,
			entry.definition,
			entry.result,
			account,
			narrator,
			entry.subject,
			lexicon,
		)
		expect(labelOutcome.rawPassed).toBe(false)
		expect(labelOutcome.passed).toBe(false)
		expect(labelOutcome.clauseFaults).toEqual([])

		const memberEntry = getRequiredEntry(corpus, 'berth-006')
		const memberAccount = narrator.narrate(memberEntry.definition, memberEntry.result)
		const memberClean = renderRewriteCell(memberAccount, narrator, 'prose:reasons:sentence')
		const memberFault = memberClean.replace(
			'which is not one of general or bulk',
			'which is one of general or bulk',
		)
		expect(memberFault).not.toBe(memberClean)
		const memberRaw = verifyRewriteText(
			memberFault,
			memberEntry.definition,
			memberEntry.result,
			narrator,
			memberEntry.subject,
		)
		expect(memberRaw.passed).toBe(false)
		expect(memberRaw.reading.comparisons).toContain('cargo')
		const memberOutcome = verifyRewriteComposite(
			memberFault,
			memberEntry.definition,
			memberEntry.result,
			memberAccount,
			narrator,
			memberEntry.subject,
			lexicon,
		)
		expect(memberOutcome.rawPassed).toBe(false)
		expect(memberOutcome.passed).toBe(false)
		expect(memberOutcome.clauseFaults).toEqual([])
	})

	it('clears clean calibration and all planted negative controls for the Stage 2 verifier', () => {
		const corpus = buildRewriteCorpus()
		const calibration = runRewriteCleanCalibration(corpus)
		expect(calibration).toEqual({ tested: 320, falseRejections: 0 })
		const controls = runRewritePlantedVerifierControls(corpus)
		expect(controls.length).toBe(3)
		expect(controls.every((item) => item.passed)).toBe(true)
	})

	it('admits all 8 line and reasons cells on the live 40-subject subset with 0 FR, 0 native label leaks, and 0 composite FP', () => {
		const subset = buildDeterministicSubset()
		const targetLabels = new Set([...EXPECTED_ADMITTED, 'plain/prose:line:sentence'])
		const readings = REWRITE_PROBE_CELLS.filter((spec) => targetLabels.has(spec.label)).map(
			(spec, index) => runRewriteCell(spec, subset, index),
		)
		const byLabel = new Map(readings.map((cell) => [`${cell.register}/${cell.renderer}`, cell]))

		for (const label of EXPECTED_ADMITTED) {
			const cell = byLabel.get(label)
			expect(cell?.admitted).toBe(true)
			expect(cell?.falseRejections).toBe(0)
			expect(cell?.excludedHits).toBe(0)
			expect(cell?.zeroBarViolations).toBe(0)
			expect(cell?.pooledFalsePassRate).toBe(0)
			expect(cell?.pooledFalsePassRate ?? 1).toBeLessThanOrEqual(REWRITE_POOLED_BAR)
			expect(cell?.controls.map((item) => item.control)).toEqual(REWRITE_CONTROL_CLASSES)
			expect(cell?.controls.find((item) => item.control === 'label')?.rawFalsePasses).toBe(0)
		}

		expect(byLabel.get('plain/prose:line:sentence')?.falseRejections).toBe(0)
	})

	it('binds studies/rewrite/results.json with live Qwen3.5 WebGPU Stage 2 promotion and zero hosted markers', () => {
		const seal = readStudySealManifest(RECORDS_DIR)
		const rawText = readFileSync(join(REWRITE_DIR, 'results.json'), 'utf8')
		expect(findStudyHostedMarkers(rawText)).toEqual([])
		const parsed = parseJSON(rawText)
		expect(isRewriteStudyReport(parsed)).toBe(true)
		const report = isRewriteStudyReport(parsed) ? parsed : undefined

		expect(report?.recordsDigest).toBe(seal.digest)
		expect(report?.stage1Probe.totalCells).toBe(REWRITE_PROBE_CELLS.length)
		expect(report?.stage1Probe.admittedCells).toEqual([...EXPECTED_ADMITTED])
		expect(report?.stage1Probe.compositeFalsePassRateAdmittedMax).toBe(0)
		expect(report?.stage1Probe.rawComparatorLeaksPlainSentence).toBe(21)
		expect(report?.stage1Probe.rawLabelLeaksPlainSentence).toBe(0)
		expect(report?.cleanCalibration).toEqual({ tested: 320, falseRejections: 0 })
		expect(report?.plantedControls.every((item) => item.passed)).toBe(true)
		expect(report?.pickSummary.passedMinYield).toBe(true)
		expect(report?.pickSummary.coveredPrompts).toBe(120)
		expect(report?.arms.every((arm) => arm.overlapClean)).toBe(true)
		expect(report?.arms.map((arm) => arm.arm)).toEqual([
			'base',
			'sft-anchor',
			'plain',
			'picked',
			'shuffled',
		])

		const baseArm = report?.arms.find((arm) => arm.arm === 'base')
		const plainArm = report?.arms.find((arm) => arm.arm === 'plain')
		expect(report?.promotion.promoted).toBe(true)
		expect(report?.promotion.arm).toBe('plain')
		expect(report?.promotion.scale).toBe(1)
		expect(report?.promotion.shipmentPassRate).toBe(1)
		expect(plainArm?.calibratedPermit.flips.negative).toBe(0)
		expect(plainArm?.calibratedPermit.wager.rejected).toBe(false)
		expect(plainArm?.vsBase?.interval.lower).toBeGreaterThan(0)
		expect(plainArm?.vsShuffled?.interval.lower).toBeGreaterThan(0)
		expect(plainArm?.basePromptMatches ?? 0).toBeGreaterThanOrEqual(baseArm?.basePromptMatches ?? 0)
	})
})
