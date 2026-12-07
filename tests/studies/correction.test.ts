import { isRecord, parseJSON } from '@orkestrel/contract'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	isCorrectionStudyReport,
	partitionShipmentRows,
	runPlantedCorrectionControls,
} from '../../studies/correction/index.ts'
import { generateStudyRecordsBundle } from '../../studies/records/index.ts'
import { findStudyHostedMarkers } from '../../studies/shared/index.ts'
import { TRAIN_WORKSPACE_ROOT } from '../setupOllama.js'

const CORRECTION_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/correction')
const RECORDS_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/records')
const HOLDOUT_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/holdout')

describe('train #16 live checked self-correction and planted falsification controls', () => {
	it('partitions shipment slices disjointly across S_1, S_2, S_val, and S_final with zero overlap', () => {
		const bundle = generateStudyRecordsBundle()
		const { s1Groups, s2Groups, sValGroups, sFinalGroups } = partitionShipmentRows(
			bundle.rowsByDomain.shipment,
		)
		const combined = [...s1Groups, ...s2Groups, ...sValGroups, ...sFinalGroups]
		expect(combined.length).toBe(40)
		expect(new Set(combined).size).toBe(40)
	})

	it('passes all 4 planted falsification controls through shipped executeCheckedCorrection', async () => {
		const controls = await runPlantedCorrectionControls('a'.repeat(64))
		expect(controls.length).toBe(4)
		for (const control of controls) {
			expect(control.passed).toBe(true)
			expect(control.promotions).toBe(0)
			expect(control.retainedInitialModel).toBe(true)
		}
		expect(controls[1]?.observedCode).toBe('BINDING')
		expect(controls[2]?.observedReason).toBe('empty')
		expect(controls[3]?.name).toBe('recipe-exhaustion-retention')
	})

	it('binds studies/correction/results.json with live Qwen3.5 WebGPU rounds, N=160 permit keep-set, sealed holdout zero-regression, and zero hosted markers', () => {
		const recordsSeal = parseJSON(readFileSync(join(RECORDS_DIR, 'seal.json'), 'utf8'))
		const holdoutSeal = parseJSON(readFileSync(join(HOLDOUT_DIR, 'seal.json'), 'utf8'))
		const expectedDigest = isRecord(recordsSeal) ? recordsSeal['digest'] : undefined
		const expectedHoldoutDigest = isRecord(holdoutSeal) ? holdoutSeal['digest'] : undefined
		const rawText = readFileSync(join(CORRECTION_DIR, 'results.json'), 'utf8')
		expect(findStudyHostedMarkers(rawText)).toEqual([])
		const parsed = parseJSON(rawText)
		expect(isCorrectionStudyReport(parsed)).toBe(true)
		const report = isCorrectionStudyReport(parsed) ? parsed : undefined
		expect(report?.sealRecordsDigest).toBe(expectedDigest)
		expect(report?.slices.permitKeepCount).toBeGreaterThanOrEqual(160)
		expect(report?.rounds.length).toBe(2)
		for (const round of report?.rounds ?? []) {
			expect(round.admittedVerdict + round.admittedReword).toBe(round.admitted)
		}
		expect(report?.plantedControls.length).toBe(4)
		expect(report?.plantedControls.every((c) => c.passed)).toBe(true)
		expect(report?.finalAccepted.promotions).toBeGreaterThanOrEqual(1)
		expect(report?.finalAccepted.permitFinalFlips.negative).toBe(0)
		expect(report?.strategy?.balance).toBe(true)
		expect(report?.strategy?.ratio).toBe(0.85)
		expect(report?.holdout?.sealHoldoutDigest).toBe(expectedHoldoutDigest)
		expect(report?.holdout?.audit.count).toBe(320)
		expect(report?.holdout?.freight.count).toBe(40)
		expect(report?.holdout?.totalNegativeFlips).toBe(0)
	})
})
