import type { JudgeQuestion } from '@orkestrel/agent'
import type { TrainerRow } from '@src/core'
import { isInferError } from '@orkestrel/infer'
import { createNodeThreadHost } from '@orkestrel/infer/server'
import { captureError, requireValue } from '@orkestrel/test'
import { checkRowProvenance, refitTracedHead, traceHead, Trainer } from '@src/core'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	generateStudyRecordsBundle,
	readStudySealedFiles,
	readStudySealManifest,
	STUDY_RECORDS_TRAIN_DOMAINS,
	verifyStudySeal,
} from '../../../studies/records/index.ts'
import { roundStudyMetric } from '../../../studies/shared/index.ts'
import type { StudyWebGpuSession } from '../../setupModels.js'
import {
	buildStudyFinetuneRows,
	computeTraceIdentityError,
	loadCpuStudyBackbone,
	openStudyWebGpuSession,
	resolveOllamaSmolLM2Path,
	wrapBackboneWithoutPrefixes,
} from '../../setupModels.js'
import { TRAIN_WORKSPACE_ROOT } from '../../setupServer.js'

const RECORDS_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/records')
const SEAL_DIGEST = '12abf9d8b2f5325edfe22a5d25566143bb844750267ea94e7a0cc9d706563ccd'
const VERDICT_QUESTION: JudgeQuestion = Object.freeze({
	form: 'choice',
	instructions: 'Does the subject satisfy the domain rules?',
	criteria: {
		met: 'Every required rule holds for the subject.',
		unmet: 'At least one required rule fails for the subject.',
	},
})

describe('Ollama-free head and section tracing (service:models)', () => {
	const gpuHandles: StudyWebGpuSession[] = []

	beforeAll(async () => {
		gpuHandles.push(await openStudyWebGpuSession())
	}, 90_000)

	afterAll(async () => {
		for (const handle of gpuHandles) {
			await handle.destroy()
		}
	}, 30_000)

	it('proves seal integrity, O(L) traceHead speedup, refitTracedHead on lease, and traceSections block ranking', async () => {
		const [gpu] = gpuHandles
		if (gpu === undefined) throw new Error('WebGPU study session was not started.')
		const seal = readStudySealManifest(RECORDS_DIR)
		const diskFiles = readStudySealedFiles(RECORDS_DIR, seal)
		expect(seal.digest).toBe(SEAL_DIGEST)
		expect(verifyStudySeal(seal, diskFiles)).toEqual([])

		const bundle = generateStudyRecordsBundle(seal.seed)
		const trainRecords = STUDY_RECORDS_TRAIN_DOMAINS.flatMap(
			(domain) => bundle.rowsByDomain[domain],
		)
		const finetuneTrainRows = buildStudyFinetuneRows(trainRecords)
		expect(finetuneTrainRows).toHaveLength(240)

		const hostedErr = captureError(() =>
			checkRowProvenance({
				source: 'hosted-seed',
				licence: 'MIT',
				generator: 'claude-3',
				date: '2026-11-30',
				digest: '0'.repeat(64),
			}),
		)
		expect(isInferError(hostedErr) && hostedErr.code).toBe('ARGUMENT')

		const backbone = await loadCpuStudyBackbone(resolveOllamaSmolLM2Path(), 512)
		try {
			const berthLoanRows: readonly TrainerRow[] = [
				...bundle.rowsByDomain.berth,
				...bundle.rowsByDomain.loan,
			].map((row) => ({ state: row.state, label: row.label, group: row.group }))
			const leaseRows: readonly TrainerRow[] = bundle.rowsByDomain.lease.map((row) => ({
				state: row.state,
				label: row.label,
				group: row.group,
			}))

			const initialHead = await new Trainer({
				backbone,
				depth: 18,
				question: VERDICT_QUESTION,
				folds: 5,
				repeats: 1,
				seed: seal.seed,
				penalties: [0.01, 0.1, 1],
				threads: () => createNodeThreadHost({ size: 4 }),
			}).execute(berthLoanRows)

			const traceState = requireValue(leaseRows[1]).state
			const traceTokens = backbone.tokenizer.encode(traceState)
			expect(traceTokens.length).toBeGreaterThanOrEqual(80)

			const tFast0 = performance.now()
			const fastTrace = await traceHead({
				backbone,
				record: initialHead.record,
				weights: initialHead.weights,
				state: traceState,
			})
			const fastMs = performance.now() - tFast0

			const tSlow0 = performance.now()
			const slowTrace = await traceHead({
				backbone: wrapBackboneWithoutPrefixes(backbone),
				record: initialHead.record,
				weights: initialHead.weights,
				state: traceState,
			})
			const slowMs = performance.now() - tSlow0

			const speedup = slowMs / fastMs
			const fastIdentityErr = computeTraceIdentityError(fastTrace, initialHead.weights)
			const logitDiff = Math.max(
				...fastTrace.labels.map((_, idx) =>
					Math.abs((fastTrace.logits[idx] ?? 0) - (slowTrace.logits[idx] ?? 0)),
				),
			)
			expect(fastIdentityErr).toBeLessThanOrEqual(1e-5)
			expect(logitDiff).toBeLessThanOrEqual(1e-5)
			expect(speedup).toBeGreaterThanOrEqual(30)

			const refit = await refitTracedHead({
				backbone,
				question: VERDICT_QUESTION,
				record: initialHead.record,
				weights: initialHead.weights,
				train: berthLoanRows,
				development: leaseRows,
				weight: 2,
				folds: 5,
				repeats: 1,
				seed: seal.seed,
				penalties: [0.01, 0.1, 1],
				threads: () => createNodeThreadHost({ size: 4 }),
			})
			expect(refit.flips.total).toBe(80)
			expect(refit.traces.length).toBeGreaterThan(0)
			for (const traced of refit.traces) {
				expect(computeTraceIdentityError(traced.trace, initialHead.weights)).toBeLessThanOrEqual(
					1e-5,
				)
			}
			expect(refit.flips.positive).toBeGreaterThan(refit.flips.negative)

			const sectionTrace = await gpu.traceSections({
				modelKey: 'smollm2',
				rows: finetuneTrainRows.slice(0, 4),
				targets: ['attn_output', 'ffn_down'],
				limit: 256,
			})
			expect(sectionTrace.blocks).toHaveLength(backbone.architecture.layers)
			expect(sectionTrace.total).toBeGreaterThan(0)
			expect(sectionTrace.fisher).toBeGreaterThan(0)
			for (const [index, block] of sectionTrace.blocks.slice(1).entries()) {
				expect(block.fisher).toBeLessThanOrEqual(requireValue(sectionTrace.blocks[index]).fisher)
			}
			for (const block of sectionTrace.blocks) {
				expect(block.fisher).toBeGreaterThanOrEqual(
					block.norm * block.norm - 1e-6 * Math.max(1, block.fisher),
				)
				expect(block.coherence).toBeGreaterThanOrEqual(0)
				expect(block.coherence).toBeLessThanOrEqual(1)
			}

			console.info(
				'[finetune:smollm2:trace]',
				JSON.stringify({
					seal: seal.digest,
					traceTokens: traceTokens.length,
					traceFastMs: roundStudyMetric(fastMs),
					traceSlowMs: roundStudyMetric(slowMs),
					traceSpeedup: roundStudyMetric(speedup),
					traceIdentityErr: fastIdentityErr,
					headCvAcc: initialHead.record.metrics.accuracy,
					headCvAuc: initialHead.record.metrics.auc,
					refitTraces: refit.traces.length,
					refitFlips: {
						kept: refit.flips.kept,
						positive: refit.flips.positive,
						negative: refit.flips.negative,
						wrong: refit.flips.wrong,
					},
					topSectionBlocks: sectionTrace.blocks.slice(0, 4).map((block) => ({
						layer: block.layer,
						norm: roundStudyMetric(block.norm),
						fisher: roundStudyMetric(block.fisher),
						coherence: roundStudyMetric(block.coherence),
					})),
				}),
			)
		} finally {
			await backbone.destroy()
		}
	}, 240_000)
})
