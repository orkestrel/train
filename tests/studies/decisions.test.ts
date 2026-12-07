import { LEDGER_CATEGORIES } from '@orkestrel/agent'
import { isRecord, parseJSON } from '@orkestrel/contract'
import { scanSealedOverlap } from '@orkestrel/train'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	DECISION_REGISTER_SEED,
	DECISION_SEALED_DOMAINS,
	DECISION_TRAIN_DOMAINS,
	evaluateKeywordFloorArm,
	generateDecisionRegisterBundle,
	isCompleteDecisionsEvalSuite,
	isDecisionRegisterSealManifest,
	isDecisionsEvalSuiteReport,
} from '../../studies/decisions/index.ts'
import { findStudyHostedMarkers } from '../../studies/shared/index.ts'
import { TRAIN_WORKSPACE_ROOT } from '../setupOllama.js'

const DECISIONS_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/decisions')
const RECORDS_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/records')
const FINQA_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/finqa')
const HOLDOUT_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/holdout')

describe('infer #25 operational register seal and multi-arm evaluations', () => {
	it('reproduces register-train (490) and register-sealed (280) bit-for-bit with zero overlap and zero hosted markers', () => {
		const sealRaw = parseJSON(readFileSync(join(DECISIONS_DIR, 'seal.json'), 'utf8'))
		expect(isDecisionRegisterSealManifest(sealRaw)).toBe(true)
		const seal = isDecisionRegisterSealManifest(sealRaw) ? sealRaw : undefined

		const bundle = generateDecisionRegisterBundle(seal?.seed ?? DECISION_REGISTER_SEED)
		expect(bundle.manifest).toEqual(seal)
		expect(bundle.manifest.domains.train).toEqual(DECISION_TRAIN_DOMAINS)
		expect(bundle.manifest.domains.sealed).toEqual(DECISION_SEALED_DOMAINS)
		expect(bundle.manifest.counts.trainRows).toBe(490)
		expect(bundle.manifest.counts.sealedRows).toBe(280)
		expect(bundle.manifest.counts.sealedCorrections).toBe(68)
		expect(bundle.manifest.counts.sealedHardNegatives).toBeGreaterThanOrEqual(48)

		for (const cat of LEDGER_CATEGORIES) {
			expect(bundle.manifest.counts.trainByCategory[cat]).toBe(70)
		}

		const trainStates = bundle.trainRows.map((row) => row.state)
		const sealedStates = bundle.sealedRows.map((row) => row.state)
		expect(scanSealedOverlap(trainStates, sealedStates, 13).clean).toBe(true)
		expect(findStudyHostedMarkers(JSON.stringify(bundle.manifest))).toEqual([])
	})

	it('demonstrates keyword-floor failure on tagged hard-negative archetypes while preserving correction recall', () => {
		const bundle = generateDecisionRegisterBundle(DECISION_REGISTER_SEED)
		const keywordMetrics = evaluateKeywordFloorArm(bundle.sealedRows)

		expect(keywordMetrics.hardNegativeTotal).toBe(64)
		expect(keywordMetrics.hardNegativeFpr).toBeGreaterThan(0.5)
		expect(keywordMetrics.recall).toBeGreaterThan(0.2)
	})

	it('binds studies/decisions/results.json with complete evalA, evalB, and evalC sealed readings', () => {
		const recordsSeal = parseJSON(readFileSync(join(RECORDS_DIR, 'seal.json'), 'utf8'))
		const decisionsSeal = parseJSON(readFileSync(join(DECISIONS_DIR, 'seal.json'), 'utf8'))
		const finqaSeal = parseJSON(readFileSync(join(FINQA_DIR, 'seal.json'), 'utf8'))
		const recordsDigest = isRecord(recordsSeal) ? recordsSeal['digest'] : undefined
		const decisionsDigest = isRecord(decisionsSeal) ? decisionsSeal['digest'] : undefined
		const finqaDigest = isRecord(finqaSeal) ? finqaSeal['digest'] : undefined
		const holdoutSeal = parseJSON(readFileSync(join(HOLDOUT_DIR, 'seal.json'), 'utf8'))
		const holdoutDigest = isRecord(holdoutSeal) ? holdoutSeal['digest'] : undefined
		const reportRaw = parseJSON(readFileSync(join(DECISIONS_DIR, 'results.json'), 'utf8'))
		expect(isDecisionsEvalSuiteReport(reportRaw)).toBe(true)
		const complete =
			isDecisionsEvalSuiteReport(reportRaw) && isCompleteDecisionsEvalSuite(reportRaw)
				? reportRaw
				: undefined
		expect(complete).toBeDefined()

		expect(complete?.evalA.sealRecordsDigest).toBe(recordsDigest)
		expect(complete?.evalA.sealedRowCount).toBe(200)
		expect(complete?.evalA.qwen35.cvScan.map((entry) => entry.depth)).toEqual([12, 18, 24])
		expect(complete?.evalA.smollm2.cpu15LatencyP50Ms).toBeGreaterThan(0)
		expect(complete?.evalA.qwen35.cpu15LatencyP50Ms).toBeGreaterThan(0)

		expect(complete?.evalB.registerSealDigest).toBe(decisionsDigest)
		expect(complete?.evalB.sealedRowCount).toBe(280)
		expect(complete?.evalB.correctionCount).toBe(68)
		expect(complete?.evalB.hardNegativeCount).toBe(64)
		expect(complete?.evalB.comparisons.smollm2HeadVsTev1.observations).toBe(280)
		expect(complete?.evalB.arms['smollm2-head'].f1 ?? 0).toBeGreaterThan(
			complete?.evalB.arms['shuffled-control'].f1 ?? 1,
		)
		expect(complete?.evalB.arms['qwen35-head'].f1 ?? 0).toBeGreaterThan(
			complete?.evalB.arms['shuffled-control'].f1 ?? 1,
		)
		expect(complete?.evalB.arms['qwen35-lora-head'].f1 ?? 0).toBeGreaterThan(
			complete?.evalB.arms['shuffled-control'].f1 ?? 1,
		)

		expect(complete?.evalC.finqaSealDigest).toBe(finqaDigest)
		expect(complete?.evalC.sealedRowCount).toBe(200)
		expect(complete?.evalC.arms.tev1.latencyP50Ms ?? 0).toBeGreaterThan(0)
		expect(complete?.evalC.comparisons.cleanVsTev1.observations).toBe(200)
		expect(complete?.evalC.comparisons.cleanVsTev1.clusters).toBe(90)

		const recal = complete?.recalibration
		expect(recal).toBeDefined()
		expect(recal?.sealRecordsDigest).toBe(recordsDigest)
		expect(recal?.sealHoldoutDigest).toBe(holdoutDigest)
		expect(recal?.smollm2.permit.weightsPreserved).toBe(true)
		expect(recal?.smollm2.audit.weightsPreserved).toBe(true)
		expect(recal?.qwen35.permit.weightsPreserved).toBe(true)
		expect(recal?.qwen35.audit.weightsPreserved).toBe(true)

		expect(recal?.smollm2.permit.afterEce ?? 1).toBeLessThan(recal?.smollm2.permit.beforeEce ?? 0)
		expect(recal?.smollm2.audit.afterEce ?? 1).toBeLessThan(recal?.smollm2.audit.beforeEce ?? 0)

		expect(recal?.qwen35.permit.afterAccuracy ?? 0).toBeGreaterThan(
			recal?.qwen35.permit.beforeAccuracy ?? 1,
		)
		expect(recal?.qwen35.permit.afterEce ?? 1).toBeLessThan(recal?.qwen35.permit.beforeEce ?? 0)
		expect(recal?.qwen35.permit.afterBrier ?? 1).toBeLessThan(recal?.qwen35.permit.beforeBrier ?? 0)
		expect(recal?.qwen35.permit.afterEce ?? 1).toBeLessThan(recal?.qwen35.permit.shuffledEce ?? 0)

		expect(recal?.qwen35.audit.afterAccuracy ?? 0).toBeGreaterThan(
			recal?.qwen35.audit.beforeAccuracy ?? 1,
		)
		expect(recal?.qwen35.audit.afterEce ?? 1).toBeLessThan(recal?.qwen35.audit.beforeEce ?? 0)
		expect(recal?.qwen35.audit.afterBrier ?? 1).toBeLessThan(recal?.qwen35.audit.beforeBrier ?? 0)
		expect(recal?.qwen35.audit.afterEce ?? 1).toBeLessThan(recal?.qwen35.audit.shuffledEce ?? 0)
		// Before recalibration, T = 0.34187 saturated audit softmax probabilities to exact 0/1 ties (aucBefore = 0.517857);
		// recalibration un-saturates readout probabilities and recovers the underlying frozen-weight ranking.
		expect(recal?.qwen35.audit.aucAfter ?? 0).toBeGreaterThanOrEqual(0.9)
	})
})
