import type { TrainerRow, TrainerSettings } from '@src/core'
import {
	Adapter,
	createBackbone,
	createThreadExecutor,
	isInferError,
	MemorySource,
	readAdapter,
} from '@orkestrel/infer'
import { createNodeThreadHost } from '@orkestrel/infer/server'
import { captureProduction, requireValue } from '@orkestrel/test'
import {
	assignFolds,
	calibrateAdapter,
	checkFolds,
	countChanges,
	countFormatChanges,
} from '@src/core'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	generateStudyRecordsBundle,
	readStudySealManifest,
	STUDY_RECORDS_TRAIN_DOMAINS,
} from '../../../studies/records/index.ts'
import { roundStudyMetric } from '../../../studies/shared/index.ts'
import type { StudyWebGpuSession } from '../../setupModels.js'
import {
	buildStudyFinetuneRows,
	evaluateStudyRewordsCpu,
	evaluateStudyVerdictsCpu,
	loadCpuStudyBackbone,
	loadSmolLM2BF16Bytes,
	openStudyWebGpuSession,
	rebindAdapterForBackbone,
	resolveOllamaSmolLM2Path,
	resolveSmolLM2Q4KMPath,
} from '../../setupModels.js'
import { TRAIN_WORKSPACE_ROOT } from '../../setupServer.js'

const RECORDS_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/records')
const CALIBRATION_FOLD_SETTINGS: TrainerSettings = Object.freeze({
	depth: 18,
	labels: ['met', 'unmet'],
	target: undefined,
	folds: 5,
	repeats: 1,
	seed: 20261130,
	penalties: [0.1],
})

describe('Ollama-free held-fold calibration (service:models)', () => {
	const gpuHandles: StudyWebGpuSession[] = []

	beforeAll(async () => {
		gpuHandles.push(await openStudyWebGpuSession())
	}, 90_000)

	afterAll(async () => {
		for (const handle of gpuHandles) {
			await handle.destroy()
		}
	}, 30_000)

	it('calibrates a held-fold adapter with zero copies and zero leaks and records BF16 vs Q8_0 vs Q4_K_M shifts', async () => {
		const [gpu] = gpuHandles
		if (gpu === undefined) throw new Error('WebGPU study session was not started.')
		const seal = readStudySealManifest(RECORDS_DIR)
		const bundle = generateStudyRecordsBundle(seal.seed)
		const trainRecords = STUDY_RECORDS_TRAIN_DOMAINS.flatMap(
			(domain) => bundle.rowsByDomain[domain],
		)
		const finetuneTrainRows = buildStudyFinetuneRows(trainRecords)
		const trainerRows: readonly TrainerRow[] = trainRecords.map((row) => ({
			state: row.state,
			label: row.label,
			group: row.group,
		}))
		const strata = trainRecords.map((row) => (row.label === 'met' ? 0 : 1))
		const groups = trainRecords.map((row) => row.group)
		const assignment = assignFolds(strata, 5, seal.seed, groups)
		expect(() => checkFolds(assignment, strata, CALIBRATION_FOLD_SETTINGS, groups)).not.toThrow()

		const foldFit = await gpu.finetune({
			modelKey: 'smollm2',
			mode: 'adapter',
			rows: finetuneTrainRows,
			adapter: {
				rank: 8,
				alpha: 16,
				targets: ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down'],
			},
			optimizer: { rate: 1.5e-3, warmup: 3, schedule: 'cosine', clip: 1, decay: 0.01 },
			loop: {
				epochs: 2,
				batch: 4,
				steps: 18,
				segment: 64,
				limit: 256,
				seed: seal.seed,
				folds: 5,
				fold: 0,
			},
		})
		const trainedAdapter = new Adapter(await readAdapter(new MemorySource(foldFit.bytes)))

		const heldSet = new Set(foldFit.held)
		const heldGroups = new Set(foldFit.held.map((idx) => requireValue(trainRecords[idx]).group))
		const trainGroups = new Set(
			trainRecords.filter((_, idx) => !heldSet.has(idx)).map((row) => row.group),
		)
		expect([...heldGroups].filter((group) => trainGroups.has(group))).toStrictEqual([])

		const calibrated = await calibrateAdapter({
			adapter: trainedAdapter,
			rows: trainerRows,
			folds: 5,
			fold: 0,
			seed: seal.seed,
			assignment,
			scales: [0, 0.25, 0.5, 0.75, 1.0],
			evaluate: async (scaled, _held, indexes) => {
				const heldRecords = indexes.map((idx) => requireValue(trainRecords[idx]))
				const verdictRows = heldRecords.filter((row) => row.task === 'verdict')
				const rewordRows = heldRecords.filter((row) => row.task === 'reword').slice(0, 8)
				const evalOut = await gpu.evaluate({
					modelKey: 'smollm2',
					handle: foldFit.handle,
					scale: scaled.scale,
					limit: 256,
					verdicts: verdictRows,
					rewords: rewordRows,
				})
				const verdictById = new Map(
					verdictRows.map((row, pos) => [row.id, requireValue(evalOut.verdictPredictions[pos])]),
				)
				const predictions = heldRecords.map((row) =>
					row.task === 'verdict' ? (verdictById.get(row.id) ?? 'unparseable') : row.label,
				)
				return {
					predictions,
					score: roundStudyMetric(0.5 * evalOut.verdictAccuracy + 0.5 * evalOut.rewordMeanOverlap),
				}
			},
		})

		expect(
			Object.is(
				requireValue(calibrated.adapter.pairs[0]).down,
				requireValue(trainedAdapter.pairs[0]).down,
			),
		).toBe(true)
		expect(
			Object.is(
				requireValue(calibrated.adapter.pairs[0]).up,
				requireValue(trainedAdapter.pairs[0]).up,
			),
		).toBe(true)
		expect(calibrated.held).toHaveLength(48)
		expect(calibrated.safe).toBe(true)
		expect(calibrated.flips.negative).toBe(0)
		const baseCandidate = requireValue(calibrated.candidates.find((c) => c.scale === 0))
		expect(calibrated.score).toBeGreaterThan(baseCandidate.score)

		const leakedAssignment = assignment.map((foldIndex, idx) =>
			idx === 1 ? (requireValue(assignment[0]) + 1) % 5 : foldIndex,
		)
		const leakOutcome = await captureProduction(() =>
			calibrateAdapter({
				adapter: trainedAdapter,
				rows: trainerRows,
				folds: 5,
				fold: 0,
				assignment: leakedAssignment,
				scales: [0, 1],
				evaluate: (_scaled, held) => ({ predictions: held.map((row) => row.label) }),
			}),
		)
		expect(leakOutcome.status).toBe('rejected')
		expect(
			leakOutcome.status === 'rejected' &&
				isInferError(leakOutcome.reason) &&
				leakOutcome.reason.code,
		).toBe('ARGUMENT')

		const heldVerdictRows = calibrated.held
			.map((idx) => requireValue(trainRecords[idx]))
			.filter((row) => row.task === 'verdict')
			.slice(0, 8)
		const heldRewordRows = calibrated.held
			.map((idx) => requireValue(trainRecords[idx]))
			.filter((row) => row.task === 'reword')
			.slice(0, 4)

		const bf16Backbone = await createBackbone(new MemorySource(loadSmolLM2BF16Bytes()), {
			executor: createThreadExecutor(createNodeThreadHost()),
			strict: true,
			limit: 512,
		})
		const q80Backbone = await loadCpuStudyBackbone(resolveOllamaSmolLM2Path(), 512)
		const q4kmBackbone = await loadCpuStudyBackbone(resolveSmolLM2Q4KMPath(), 512)
		try {
			const baseBF16 = await evaluateStudyVerdictsCpu(bf16Backbone, heldVerdictRows)
			const baseQ80 = await evaluateStudyVerdictsCpu(q80Backbone, heldVerdictRows)
			const baseQ4KM = await evaluateStudyVerdictsCpu(q4kmBackbone, heldVerdictRows)
			const baseRewordQ80 = await evaluateStudyRewordsCpu(q80Backbone, heldRewordRows)

			await requireValue(bf16Backbone.adapt).call(
				bf16Backbone,
				rebindAdapterForBackbone(calibrated.adapter, bf16Backbone.digest),
			)
			await requireValue(q80Backbone.adapt).call(q80Backbone, calibrated.adapter)
			await requireValue(q4kmBackbone.adapt).call(
				q4kmBackbone,
				rebindAdapterForBackbone(calibrated.adapter, q4kmBackbone.digest),
			)

			const adaptedBF16 = await evaluateStudyVerdictsCpu(bf16Backbone, heldVerdictRows)
			const adaptedQ80 = await evaluateStudyVerdictsCpu(q80Backbone, heldVerdictRows)
			const adaptedQ4KM = await evaluateStudyVerdictsCpu(q4kmBackbone, heldVerdictRows)
			const adaptedRewordQ80 = await evaluateStudyRewordsCpu(q80Backbone, heldRewordRows)

			const formatReport = countFormatChanges({
				reference: 'BF16',
				base: {
					BF16: baseBF16.predictions,
					Q8_0: baseQ80.predictions,
					Q4_K_M: baseQ4KM.predictions,
				},
				adapted: {
					BF16: adaptedBF16.predictions,
					Q8_0: adaptedQ80.predictions,
					Q4_K_M: adaptedQ4KM.predictions,
				},
				expected: heldVerdictRows.map((row) => row.label),
			})
			const pairShift = countChanges({
				before: adaptedBF16.predictions,
				after: adaptedQ80.predictions,
				formats: { before: 'BF16', after: 'Q8_0' },
			})

			expect(formatReport.reference).toBe('BF16')
			expect(formatReport.formats).toHaveLength(2)
			expect(pairShift.total).toBe(heldVerdictRows.length)
			expect(adaptedBF16.accuracy).toBeGreaterThanOrEqual(baseBF16.accuracy)
			expect(adaptedBF16.parseableRate).toBeGreaterThanOrEqual(baseBF16.parseableRate)
			expect(adaptedQ80.accuracy).toBeGreaterThan(baseQ80.accuracy)
			expect(adaptedQ4KM.accuracy).toBeGreaterThan(baseQ4KM.accuracy)
			expect(adaptedRewordQ80.meanOverlap).toBeGreaterThan(baseRewordQ80.meanOverlap)

			console.info(
				'[finetune:smollm2:calibrate]',
				JSON.stringify({
					foldTrainMs: foldFit.trainMs,
					selectedScale: calibrated.scale,
					baseScore: baseCandidate.score,
					selectedScore: calibrated.score,
					flips: {
						positive: calibrated.flips.positive,
						negative: calibrated.flips.negative,
						bound: calibrated.flips.bound,
					},
					candidates: calibrated.candidates.map((c) => ({
						scale: c.scale,
						score: c.score,
						neg: c.flips.negative,
					})),
					formatShifts: {
						baseAcc: {
							BF16: baseBF16.accuracy,
							Q8_0: baseQ80.accuracy,
							Q4_K_M: baseQ4KM.accuracy,
						},
						adaptedAcc: {
							BF16: adaptedBF16.accuracy,
							Q8_0: adaptedQ80.accuracy,
							Q4_K_M: adaptedQ4KM.accuracy,
						},
						rewordQ80: { before: baseRewordQ80.meanOverlap, after: adaptedRewordQ80.meanOverlap },
						bf16VsQ80AdaptedShiftRate: pairShift.rate,
						formats: formatReport.formats.map((entry) => ({
							format: entry.format,
							baseShift: entry.base.rate,
							adaptedShift: entry.adapted?.rate,
							deltaRate: entry.delta?.rate,
						})),
					},
				}),
			)
		} finally {
			await bf16Backbone.destroy()
			await q80Backbone.destroy()
			await q4kmBackbone.destroy()
		}
	}, 300_000)
})
