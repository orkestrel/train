import type { JudgeQuestion } from '@orkestrel/agent'
import type { TrainerRow } from '@src/core'
import { createHead, createInferJudge, MemorySource } from '@orkestrel/infer'
import { createNodeThreadHost } from '@orkestrel/infer/server'
import { requireValue } from '@orkestrel/test'
import {
	admitFinetuneRows,
	calibrateAdapter,
	countFlips,
	Finetuner,
	inferAnswerLabel,
	Trainer,
} from '@src/core'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	generateStudyRecordsBundle,
	readStudySealManifest,
	STUDY_RECORDS_TRAIN_DOMAINS,
} from '../../../studies/records/index.ts'
import { roundStudyMetric } from '../../../studies/shared/index.ts'
import {
	buildStudyFinetuneRows,
	loadCpuStudyBackbone,
	measureHeldTargets,
	resolveOllamaSmolLM2Path,
} from '../../setupModels.js'
import { createThreadBackwardHandle, TRAIN_WORKSPACE_ROOT } from '../../setupServer.js'

const RECORDS_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/records')
const VERDICT_QUESTION: JudgeQuestion = Object.freeze({
	form: 'choice',
	instructions: 'Does the subject satisfy the domain rules?',
	criteria: {
		met: 'Every required rule holds for the subject.',
		unmet: 'At least one required rule fails for the subject.',
	},
})

describe('Ollama-free consumer smoke (service:models)', () => {
	it('proves the consumer smoke: a judged head, a wagered calibration, and an exact zero-scale control', async () => {
		const seal = readStudySealManifest(RECORDS_DIR)
		const bundle = generateStudyRecordsBundle(seal.seed)
		const headRows: readonly TrainerRow[] = bundle.rowsByDomain.berth.map((row) => ({
			state: row.state,
			label: row.label,
			group: row.group,
		}))
		const judgedRecords = bundle.rowsByDomain.lease
			.filter((row) => row.task === 'verdict')
			.slice(0, 6)
		const tuneRecords = STUDY_RECORDS_TRAIN_DOMAINS.flatMap((domain) => bundle.rowsByDomain[domain])
			.filter((row) => row.task === 'verdict')
			.slice(0, 24)
		const tuneRows = buildStudyFinetuneRows(tuneRecords, true)
		const calibrationRows: readonly TrainerRow[] = tuneRecords.map((row) => ({
			state: row.state,
			label: row.label,
			group: row.group,
		}))
		const backbone = await loadCpuStudyBackbone(resolveOllamaSmolLM2Path(), 512)
		try {
			const handle = await createThreadBackwardHandle(
				new Uint8Array(readFileSync(resolveOllamaSmolLM2Path())),
				256,
				4,
			)
			try {
				const adapt = requireValue(backbone.adapt)
				const fitted = await new Trainer({
					backbone,
					depth: 18,
					question: VERDICT_QUESTION,
					folds: 3,
					repeats: 1,
					seed: seal.seed,
					penalties: [0.1],
					threads: () => createNodeThreadHost({ size: 4 }),
				}).execute(headRows)
				const head = await createHead(new MemorySource(fitted.bytes), { backbone })
				const judge = createInferJudge({ backbone, heads: [head] })
				const judgedLabels: Array<string | undefined> = []
				const directLabels: Array<string | undefined> = []
				for (const row of judgedRecords) {
					const result = await judge.ask(
						{ state: row.state, questions: { verdict: VERDICT_QUESTION } },
						new AbortController().signal,
					)
					judgedLabels.push(inferAnswerLabel(requireValue(result.answers['verdict'])))
					const probabilities = head.predict(
						await backbone.embed(backbone.tokenizer.encode(row.state), head.record.depth),
					)
					directLabels.push(head.record.labels[probabilities.indexOf(Math.max(...probabilities))])
				}
				const judgedAccuracy =
					judgedLabels.filter((label, index) => label === judgedRecords[index]?.label).length /
					judgedRecords.length
				const directAccuracy =
					directLabels.filter((label, index) => label === judgedRecords[index]?.label).length /
					judgedRecords.length
				expect(judgedLabels).toHaveLength(judgedRecords.length)
				expect(judgedLabels.every((label) => label === 'met' || label === 'unmet')).toBe(true)
				expect(judgedLabels).toStrictEqual(directLabels)
				expect(judgedAccuracy).toBe(directAccuracy)

				const tuned = await new Finetuner({
					mode: 'adapter',
					backward: handle.backward,
					tokenizer: handle.tokenizer,
					architecture: handle.architecture,
					base: handle.base,
					rows: tuneRows,
					adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] },
					optimizer: { rate: 2e-3, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
					loop: {
						epochs: 1,
						batch: 2,
						steps: 4,
						segment: 64,
						limit: 256,
						seed: 7,
						folds: 3,
						fold: 0,
					},
				}).execute()
				const adapter = requireValue(tuned.adapter)
				const spans = admitFinetuneRows(tuneRows, backbone.tokenizer, 256)
				const heldSpans = tuned.held.map((index) => requireValue(spans[index]))
				expect(heldSpans.length).toBeGreaterThan(0)

				await adapt.call(backbone, undefined)
				const base = await measureHeldTargets(backbone, heldSpans)
				await adapt.call(backbone, adapter.scaled(0))
				const zero = await measureHeldTargets(backbone, heldSpans)
				await adapt.call(backbone, adapter.scaled(1))
				const adapted = await measureHeldTargets(backbone, heldSpans)
				await adapt.call(backbone, undefined)
				const maxAbsDiff = base.logits.reduce((worst, logits, index) => {
					const other = requireValue(zero.logits[index])
					return logits.reduce(
						(inner, value, slot) => Math.max(inner, Math.abs(value - (other[slot] ?? Number.NaN))),
						worst,
					)
				}, 0)
				const targets = heldSpans.map((span) => String(span.tokens[span.prompt]))
				const zeroFlips = countFlips({
					expected: targets,
					before: base.tops.map(String),
					after: zero.tops.map(String),
				})
				expect(maxAbsDiff).toBe(0)
				expect(zero.tops).toStrictEqual(base.tops)
				expect([zeroFlips.negative, zeroFlips.changed]).toStrictEqual([0, 0])
				expect(Number.isFinite(base.loss - adapted.loss)).toBe(true)
				expect(base.loss - adapted.loss).toBeGreaterThan(0)

				const targetLabels = new Map<number, string>(
					spans.map((span, index) => [
						span.tokens[span.prompt] ?? -1,
						requireValue(tuneRecords[index]).label,
					]),
				)
				const calibrated = await calibrateAdapter({
					adapter,
					rows: calibrationRows,
					folds: 3,
					fold: 0,
					seed: 7,
					scales: [0, 1],
					wager: {},
					evaluate: async (scaled, _held, indexes) => {
						await adapt.call(backbone, scaled)
						const reading = await measureHeldTargets(
							backbone,
							indexes.map((index) => requireValue(spans[index])),
						)
						return { predictions: reading.tops.map((top) => targetLabels.get(top) ?? 'other') }
					},
				})
				await adapt.call(backbone, undefined)
				const zeroCandidate = requireValue(calibrated.candidates.find((entry) => entry.scale === 0))
				expect(calibrated.candidates.every((entry) => entry.wager !== undefined)).toBe(true)
				expect([zeroCandidate.wager?.rows, zeroCandidate.wager?.rejected]).toStrictEqual([
					calibrated.held.length,
					false,
				])
				expect(Number.isFinite(calibrated.score)).toBe(true)

				console.info(
					'[finetune:smollm2:smoke]',
					JSON.stringify({
						headAccuracy: judgedAccuracy,
						baseLoss: roundStudyMetric(base.loss),
						adaptedLoss: roundStudyMetric(adapted.loss),
						maxAbsDiff,
						calibratedScale: calibrated.scale,
						wagers: calibrated.candidates.map((entry) => ({
							scale: entry.scale,
							rows: entry.wager?.rows,
							evidence: entry.wager?.evidence,
							rejected: entry.wager?.rejected,
						})),
					}),
				)
			} finally {
				await handle.destroy()
			}
		} finally {
			await backbone.destroy()
		}
	}, 900_000)
})
