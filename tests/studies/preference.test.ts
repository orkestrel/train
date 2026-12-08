import { parseJSON } from '@orkestrel/contract'
import { parseMatrix, scanMatrixCases } from '@orkestrel/test'
import { buildPreferenceRows, computePreferenceBias, scanRewriteRules } from '@orkestrel/train'
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	buildPreferenceStudyDataset,
	evaluatePreferenceTransition,
	isPreferenceStudyReport,
	PREFERENCE_ARM_NAMES,
	PREFERENCE_MAX_FLIP_RATE,
	PREFERENCE_MAX_POSITION_LEAN,
	PREFERENCE_REPEAT_COUNT,
	PREFERENCE_REPEAT_MIN_RATE,
} from '../../studies/preference/index.ts'
import { REWRITE_INSTRUCTION } from '../../studies/rewrite/index.ts'
import {
	readStudySealedFiles,
	readStudySealManifest,
	scanStudySidePackageImports,
	STUDY_RECORDS_SEED,
	verifyStudySeal,
} from '../../studies/records/index.ts'
import { findStudyHostedMarkers } from '../../studies/shared/index.ts'
import { TRAIN_WORKSPACE_ROOT } from '../setupOllama.js'

const RECORDS_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/records')
const PREFERENCE_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/preference')

describe('studies/preference Wave 3B local subjective judge and preference adapters', () => {
	it('keeps sealed records intact, src free of side packages, and preference free of hosted markers', () => {
		const seal = readStudySealManifest(RECORDS_DIR)
		expect(verifyStudySeal(seal, readStudySealedFiles(RECORDS_DIR, seal))).toEqual([])
		expect(seal.seed).toBe(STUDY_RECORDS_SEED)
		expect(scanStudySidePackageImports(join(TRAIN_WORKSPACE_ROOT, 'src'))).toEqual([])
		const codeMarkers = readdirSync(PREFERENCE_DIR)
			.filter((name) => name.endsWith('.ts') || name.endsWith('.json'))
			.flatMap((name) =>
				findStudyHostedMarkers(readFileSync(join(PREFERENCE_DIR, name), 'utf8')).map(
					(marker) => `${name}: ${marker}`,
				),
			)
		expect(codeMarkers).toEqual([])
	})

	it('constructs 120 train and 40 unseen pairs passing composite verify and rewrite rule checks (with instruction-copy guard)', async () => {
		const dataset = await buildPreferenceStudyDataset(STUDY_RECORDS_SEED)
		expect(dataset.summary.trainPairs).toBe(120)
		expect(dataset.summary.testPairs).toBe(40)
		expect(dataset.summary.keepPrompts).toBe(160)
		expect(dataset.summary.cleanPassed).toBe(320)
		expect(dataset.summary.cleanTotal).toBe(320)
		expect(dataset.summary.overlapClean).toBe(true)
		expect(dataset.summary.repeatConsistencyTotal).toBe(PREFERENCE_REPEAT_COUNT)
		expect(dataset.summary.repeatConsistencyRate).toBeGreaterThanOrEqual(PREFERENCE_REPEAT_MIN_RATE)
		expect(dataset.summary.lengthBaseline).toBeLessThanOrEqual(0.75)

		const balancedRows = buildPreferenceRows(dataset.trainPreferenceRows)
		expect(balancedRows.length).toBe(240)
		const firstLabels = dataset.trainPreferenceRows.filter((row) => row.choice === 'first').length
		expect(firstLabels).toBe(60)
		const balancedFirst = balancedRows.filter((row) => row.label === 'first').length
		expect(balancedFirst).toBe(120)

		const firstEntry = dataset.trainEntries[0]
		const fallbackRef = {
			line: 'placeholder',
			source: 'placeholder',
			cues: [],
			values: [],
		}
		const nonUnitLengthCount = (
			await Promise.all(
				dataset.trainEntries.map(async (entry) => {
					const reading = await scanRewriteRules(entry.chosenText, entry.reference, {
						rules: ['length'],
					})
					return reading.ratio !== 1 ? 1 : 0
				}),
			)
		).reduce<number>((sum, hit) => sum + hit, 0)
		expect(nonUnitLengthCount).toBeGreaterThan(0)

		const numericValue = firstEntry?.reference.values.find((val) => /^\d/u.test(val)) ?? ''
		const duplicatedCandidate = `${firstEntry?.chosenText ?? ''} ${numericValue} ${numericValue}`
		const repeatControl = await scanRewriteRules(
			duplicatedCandidate,
			firstEntry?.reference ?? fallbackRef,
			{ rules: ['repeat'] },
		)
		expect(repeatControl.passed).toBe(false)
		expect(repeatControl.failed).toStrictEqual(['repeat'])

		const bloatedCandidate = `${firstEntry?.chosenText ?? ''} ${'extra '.repeat(80)}`
		const lengthControl = await scanRewriteRules(
			bloatedCandidate,
			firstEntry?.reference ?? fallbackRef,
			{ rules: ['length'] },
		)
		expect(lengthControl.passed).toBe(false)
		expect(lengthControl.failed).toStrictEqual(['length'])

		const parrotedCandidate = `${firstEntry?.chosenText ?? ''} ${REWRITE_INSTRUCTION}`
		const copyControl = await scanRewriteRules(
			parrotedCandidate,
			firstEntry?.reference ?? fallbackRef,
			{ rules: ['copy'] },
		)
		expect(copyControl.passed).toBe(false)
		expect(copyControl.failed).toStrictEqual(['copy'])
	})

	it('binds studies/preference/results.json with live Qwen3.5 WebGPU judge, ORPO/SimPO, and zero hosted markers', () => {
		const seal = readStudySealManifest(RECORDS_DIR)
		const rawText = readFileSync(join(PREFERENCE_DIR, 'results.json'), 'utf8')
		expect(findStudyHostedMarkers(rawText)).toEqual([])
		const parsed = parseJSON(rawText)
		expect(isPreferenceStudyReport(parsed)).toBe(true)
		const report = isPreferenceStudyReport(parsed) ? parsed : undefined

		expect(report?.recordsDigest).toBe(seal.digest)
		expect(report?.dataset.trainPairs).toBe(120)
		expect(report?.dataset.testPairs).toBe(40)
		expect(report?.dataset.cleanPassed).toBe(320)
		expect(report?.dataset.overlapClean).toBe(true)
		expect(report?.head.judge.bias.rate ?? 1).toBeLessThanOrEqual(PREFERENCE_MAX_FLIP_RATE)
		expect(Math.abs(report?.head.judge.bias.lean ?? 1)).toBeLessThanOrEqual(
			PREFERENCE_MAX_POSITION_LEAN,
		)
		expect(report?.head.vsShuffled.interval.lower ?? -1).toBeGreaterThan(0)
		expect(report?.head.vsLengthBaseline.interval.lower ?? -1).toBeGreaterThan(0)
		expect(report?.head.passedBars).toBe(true)

		expect(report?.arms.every((arm) => arm.overlapClean)).toBe(true)
		expect(report?.arms.map((arm) => arm.arm)).toEqual([...PREFERENCE_ARM_NAMES])

		const stack = report?.stack
		const promotedArm =
			stack?.promotedArm === null || stack?.promotedArm === undefined
				? undefined
				: report?.arms.find((arm) => arm.arm === stack.promotedArm)
		expect(stack?.promoted).toBe(true)
		expect(stack?.state).toBe('kept')
		expect(stack?.item11Triggered).toBe(false)
		expect(stack?.stackNegativeFlipsAgainstFStar).toBe(0)
		expect(promotedArm?.calibratedPermit.flips.negative).toBe(0)
		expect(promotedArm?.calibratedPermit.wager.rejected).toBe(false)
		expect(promotedArm?.sealed?.totalNegativeFlips).toBe(0)
		expect(promotedArm?.vsBase.interval.lower ?? -1).toBeGreaterThan(0)
		expect(promotedArm?.vsShuffled?.interval.lower ?? -1).toBeGreaterThan(0)
	})

	it('drives runtime study decisions through preference.md today rules including unsteady preference-6 swaps', () => {
		const matrix = parseMatrix(
			'preference',
			readFileSync(join(TRAIN_WORKSPACE_ROOT, 'tests/fixtures/matrices/preference.md'), 'utf8'),
		)
		const rawText = readFileSync(join(PREFERENCE_DIR, 'results.json'), 'utf8')
		const parsed = parseJSON(rawText)
		expect(isPreferenceStudyReport(parsed)).toBe(true)
		const report = isPreferenceStudyReport(parsed) ? parsed : undefined

		const noisyBias = computePreferenceBias([
			{ forward: 0.9, reverse: 0.9, choice: 'first', lengths: [5, 5] },
			{ forward: 0.1, reverse: 0.1, choice: 'second', lengths: [5, 5] },
			{ forward: 0.9, reverse: 0.1, choice: 'first', lengths: [5, 5] },
		])
		expect(1 - noisyBias.rate).toBeLessThan(PREFERENCE_REPEAT_MIN_RATE)
		expect(
			evaluatePreferenceTransition({
				phase: 'chosen',
				repeat: 1 - noisyBias.rate >= PREFERENCE_REPEAT_MIN_RATE ? 'steady' : 'unsteady',
				head: 'met',
			}),
		).toBe('rejected')

		const todayInputs = [
			{
				label: 'preference-1',
				input: { phase: 'paired', rules: 'pass', provenance: 'local', overlap: 'clean' },
			},
			{
				label: 'preference-2',
				input: { phase: 'paired', rules: 'fail', provenance: 'local', overlap: 'clean' },
			},
			{
				label: 'preference-3',
				input: { phase: 'paired', rules: 'pass', provenance: 'hosted', overlap: 'clean' },
			},
			{
				label: 'preference-4',
				input: { phase: 'paired', rules: 'pass', provenance: 'local', overlap: 'flagged' },
			},
			{ label: 'preference-5', input: { phase: 'chosen', repeat: 'steady', head: 'met' } },
			{ label: 'preference-6', input: { phase: 'chosen', repeat: 'unsteady', head: 'met' } },
			{ label: 'preference-7', input: { phase: 'chosen', repeat: 'steady', head: 'unmet' } },
			{ label: 'preference-8', input: { phase: 'judged' } },
			{ label: 'preference-9', input: { phase: 'fitted', wager: 'safe' } },
			{ label: 'preference-10', input: { phase: 'fitted', wager: 'unsafe' } },
			{ label: 'preference-11', input: { phase: 'scaled', alone: 'zero' } },
			{ label: 'preference-12', input: { phase: 'scaled', alone: 'some' } },
			{ label: 'preference-13', input: { phase: 'sealed', stack: 'zero', orthogonal: 'absent' } },
			{ label: 'preference-14', input: { phase: 'sealed', stack: 'some', orthogonal: 'absent' } },
			{ label: 'preference-17', input: { phase: 'stacked', control: 'beaten' } },
			{ label: 'preference-19', input: { phase: 'stacked', control: 'unbeaten' } },
			{ label: 'preference-21', input: { phase: 'kept' } },
			{ label: 'preference-22', input: { phase: 'rejected' } },
		] as const
		const matrixCases = todayInputs.map((entry) => ({
			label: entry.label,
			subject: {
				rules: 'pass',
				provenance: 'local',
				overlap: 'clean',
				repeat: 'steady',
				head: 'met',
				wager: 'safe',
				alone: 'zero',
				stack: 'zero',
				orthogonal: 'absent',
				control: 'beaten',
				...entry.input,
			},
			observed: { next: evaluatePreferenceTransition(entry.input) },
		}))
		expect(scanMatrixCases(matrix, matrixCases, 'today')).toStrictEqual([])

		const promotedArm = report?.arms.find((arm) => arm.arm === report.stack.promotedArm)
		const phase1 = evaluatePreferenceTransition({
			phase: 'paired',
			rules:
				(report?.dataset.cleanPassed ?? 0) === (report?.dataset.cleanTotal ?? -1) ? 'pass' : 'fail',
			provenance: 'local',
			overlap: report?.dataset.overlapClean ? 'clean' : 'flagged',
		})
		const repeatSteady =
			(report?.dataset.repeatConsistencyRate ?? 0) >= PREFERENCE_REPEAT_MIN_RATE &&
			1 - (report?.head.judge.bias.rate ?? 1) >= PREFERENCE_REPEAT_MIN_RATE &&
			(report?.head.judge.bias.rate ?? 1) <= PREFERENCE_MAX_FLIP_RATE
		const headMet =
			Math.abs(report?.head.judge.bias.lean ?? 1) <= PREFERENCE_MAX_POSITION_LEAN &&
			(report?.head.vsShuffled.interval.lower ?? -1) > 0 &&
			(report?.head.vsShuffled.probability ?? 1) < 0.05 &&
			(report?.head.vsLengthBaseline.interval.lower ?? -1) > 0 &&
			(report?.head.vsLengthBaseline.probability ?? 1) < 0.05
		const phase2 = evaluatePreferenceTransition({
			phase: phase1,
			repeat: repeatSteady ? 'steady' : 'unsteady',
			head: headMet ? 'met' : 'unmet',
		})
		const phase3 = evaluatePreferenceTransition({ phase: phase2 })
		const phase4 = evaluatePreferenceTransition({
			phase: phase3,
			wager: promotedArm?.calibratedPermit.wager.rejected ? 'unsafe' : 'safe',
		})
		const phase5 = evaluatePreferenceTransition({
			phase: phase4,
			alone: (promotedArm?.sealed?.totalNegativeFlips ?? 1) === 0 ? 'zero' : 'some',
		})
		const phase6 = evaluatePreferenceTransition({
			phase: phase5,
			stack: (report?.stack.stackNegativeFlipsAgainstFStar ?? 1) === 0 ? 'zero' : 'some',
			orthogonal: 'absent',
		})
		const phase7 = evaluatePreferenceTransition({
			phase: phase6,
			control:
				(promotedArm?.vsBase.interval.lower ?? -1) > 0 &&
				(promotedArm?.vsShuffled?.interval.lower ?? -1) > 0
					? 'beaten'
					: 'unbeaten',
		})
		expect(phase7).toBe('kept')
	})
})
