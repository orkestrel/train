import type { JudgeAnswer, JudgeQuestion } from '@orkestrel/agent'
import type { ThreadHostInterface } from '@orkestrel/learn'
import type { AdamState, TrainerSettings } from '@src/core'
import { isJudgeError } from '@orkestrel/agent'
import {
	buildHeadGGUF,
	createHead,
	digestBytes,
	isLearnError,
	MemorySource,
	UTF8_ENCODER,
} from '@orkestrel/learn'
import { isNDJSONError } from '@orkestrel/ndjson'
import { captureError, createRecorder } from '@orkestrel/test'
import {
	admitRows,
	assignFolds,
	buildFeatureMatrix,
	buildFitSetup,
	buildHeadWeights,
	buildOperatingTable,
	buildSplits,
	CALIBRATION_PRIOR,
	checkFitJobs,
	checkFitterContext,
	checkFolds,
	checkLabels,
	collectJudgmentRows,
	collectRows,
	computeAccuracy,
	computeAUC,
	computeCalibrationGradient,
	computeClassWeights,
	computeDatasetDigest,
	computeDistributions,
	computeErrors,
	computeGradient,
	computeHeadLogits,
	computeHeadName,
	computeLabelAUCs,
	computeOutputs,
	computeProbabilities,
	computeSigmoid,
	computeStandard,
	encodeStates,
	extractScores,
	FIT_MESSAGE,
	FIT_RATE,
	FIT_SLOTS,
	FIT_STEPS,
	fitCalibration,
	inferAnswerLabel,
	inferRowLabels,
	inferStrata,
	poolOutcomes,
	readFitWeights,
	readTrainerRows,
	renderRowRefusal,
	resolveTrainerSettings,
	selectPenalty,
	stepAdam,
	TRAINER_PENALTIES,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildFitFixture,
	buildJudgment,
	buildSeededGradients,
	CHOICE_QUESTION,
	computeBaselineGradient,
	computeBaselineProbabilities,
	computeCalibrationLoss,
	computeWeightedLoss,
	createInertHost,
	createTableBackbone,
	FIT_CASES,
	FIT_CONTROL_CASE,
	iterateChunks,
	JUDGMENT_CASES,
	NOUL_QUESTION,
	REFUND_QUESTION,
	reverseFitColumns,
	reverseFitRows,
	SEVERITY_QUESTION,
	stepBaselineAdam,
	TABLE_DIGEST,
	TOPIC_QUESTION,
	viewBytes,
	viewWeightBytes,
} from '../../setup.js'

const backbone = createTableBackbone([['a', Float32Array.of(1, 2)]], { layers: 4, limit: 3 })
const settings: TrainerSettings = resolveTrainerSettings({
	backbone,
	depth: 2,
	question: CHOICE_QUESTION,
	folds: 3,
})
const unit = { mean: Float64Array.of(0), scale: Float64Array.of(1) }

describe('resolveTrainerSettings', () => {
	it('applies each default and reads the labels from the question', () => {
		const resolved = resolveTrainerSettings({ backbone, depth: 4, question: NOUL_QUESTION })
		expect(resolved).toStrictEqual({
			depth: 4,
			labels: ['true', 'false'],
			target: undefined,
			folds: 5,
			repeats: 1,
			seed: 0,
			penalties: [...TRAINER_PENALTIES],
		})
	})

	it('keeps the options it receives', () => {
		const resolved = resolveTrainerSettings({
			backbone,
			depth: 1,
			question: NOUL_QUESTION,
			target: 'correction',
			folds: 3,
			repeats: 2,
			seed: 1101,
			penalties: [0.1],
		})
		expect(resolved.target).toBe('correction')
		expect([resolved.folds, resolved.repeats, resolved.seed]).toStrictEqual([3, 2, 1101])
		expect(resolved.penalties).toStrictEqual([0.1])
	})

	it.each([
		['depth 0', { depth: 0 }],
		['a depth past the layers', { depth: 5 }],
		['a fractional depth', { depth: 1.5 }],
		['2 folds', { folds: 2 }],
		['0 repeats', { repeats: 0 }],
		['a fractional seed', { seed: 0.5 }],
		['no penalties', { penalties: [] }],
		['a negative penalty', { penalties: [-1] }],
		['a NaN penalty', { penalties: [Number.NaN] }],
		['a target on a choice', { target: 'alpha' }],
	])('refuses %s with the ARGUMENT code', (_, change) => {
		const options = { backbone, depth: 2, question: CHOICE_QUESTION, ...change }
		const error = captureError(() => resolveTrainerSettings(options))
		expect(isLearnError(error) && error.code === 'ARGUMENT').toBe(true)
	})

	it('refuses a question with an empty candidate key, and a value that is not a judge question', () => {
		const blank = { form: 'choice' as const, criteria: { '': null, other: null } }
		const options = { backbone, depth: 2, question: blank }
		const empty = captureError(() => resolveTrainerSettings(options))
		expect(isLearnError(empty) && empty.code === 'ARGUMENT').toBe(true)
		expect(isLearnError(empty) && empty.message).toMatch(/empty candidate key/)
		const single = { form: 'choice' as const, criteria: { alone: null } }
		const lone = captureError(() =>
			resolveTrainerSettings({ backbone, depth: 2, question: single }),
		)
		expect(isLearnError(lone) && lone.message).toMatch(/not a judge question/)
		const broken: unknown = JSON.parse('{"form":"choice"}')
		const args = [{ backbone, depth: 2, question: broken }]
		const wrong = captureError(() => Reflect.apply(resolveTrainerSettings, undefined, args))
		expect(isLearnError(wrong) && wrong.message).toMatch(/not a judge question/)
	})

	it('admits a threads function and refuses a threads value that is not one', () => {
		const options = { backbone, depth: 2, question: CHOICE_QUESTION }
		const resolved = resolveTrainerSettings({
			...options,
			threads: (): ThreadHostInterface => createInertHost(2, createRecorder().handler),
		})
		expect(resolved.folds).toBe(5)
		const args = [{ ...options, threads: 15 }]
		const error = captureError(() => Reflect.apply(resolveTrainerSettings, undefined, args))
		expect(isLearnError(error) && error.code).toBe('ARGUMENT')
		expect(isLearnError(error) && error.message).toMatch(/threads option is a function/)
	})
})

describe('admitRows', () => {
	it('copies each row', () => {
		const row = { state: 'user: hi', label: 'chatter' }
		const [admitted] = admitRows([row])
		expect(admitted).toStrictEqual(row)
		expect(admitted).not.toBe(row)
	})

	it('refuses an empty list and an entry that is not a row, naming its index', () => {
		expect(() => admitRows([])).toThrow(/no rows/)
		const rows = [
			{ state: 's', label: 'l' },
			{ state: 's', label: 'l', id: 2 },
		]
		expect(() => admitRows(rows)).toThrow(/The row at index 1 carries "id"/)
	})
})

describe('renderRowRefusal', () => {
	const shape = 'a training row is a JSON object of exactly a string "state" and a string "label".'

	it('names a missing member', () => {
		const message = renderRowRefusal({ state: 'user: hi' }, 'Record 3')
		expect(message).toBe(`Record 3 lacks "label"; ${shape}`)
	})

	it('names an extra member and a mistyped one, and refuses a value that is not an object', () => {
		const message = renderRowRefusal({ state: 1, label: 'l', id: 'x' }, 'Record 1')
		const faults = 'carries "id", holds "state" as a value that is not a string'
		expect(message).toBe(`Record 1 ${faults}; ${shape}`)
		expect(renderRowRefusal([1], 'Record 2')).toBe(`Record 2 is not a JSON object; ${shape}`)
	})

	it('caps the extra members it names', () => {
		const value = { state: 's', label: 'l', a: 1, b: 1, c: 1, d: 1, e: 1, f: 1, g: 1 }
		expect(renderRowRefusal(value, 'Record 1')).toContain('"e" and 2 more')
	})
})

describe('encodeStates', () => {
	it('encodes each state and refuses an empty state or one over the limit', () => {
		const { tokenizer } = backbone
		expect(encodeStates([{ state: 'ab', label: 'x' }], tokenizer, 3)).toStrictEqual([[97, 98]])
		expect(() => encodeStates([{ state: '', label: 'x' }], tokenizer, 3)).toThrow(/0 tokens/)
		const long = [
			{ state: 'ok', label: 'x' },
			{ state: 'abcd', label: 'x' },
		]
		expect(() => encodeStates(long, tokenizer, 3)).toThrow(/index 1 encodes to 4 tokens/)
	})

	it('refuses a state past limit times span UTF-8 bytes before encoding it, and encodes one at the bound', () => {
		const { tokenizer } = backbone
		const encoded: string[] = []
		const over = 'a'.repeat(3 * tokenizer.span + 1)
		const error = captureError(() =>
			encodeStates(
				[{ state: over, label: 'x' }],
				{
					span: tokenizer.span,
					encode: (text: string): readonly number[] => {
						encoded.push(text)
						return tokenizer.encode(text)
					},
					decode: (tokens: readonly number[]): string => tokenizer.decode(tokens),
				},
				3,
			),
		)
		expect(isLearnError(error) && error.code).toBe('ARGUMENT')
		expect(isLearnError(error) && error.context).toStrictEqual({
			row: 0,
			limit: 3,
			span: tokenizer.span,
		})
		expect(encoded).toStrictEqual([])
		const at = 'a'.repeat(3 * tokenizer.span)
		expect(() =>
			encodeStates(
				[{ state: at, label: 'x' }],
				{
					span: tokenizer.span,
					encode: (text: string): readonly number[] => {
						encoded.push(text)
						return tokenizer.encode(text)
					},
					decode: (tokens: readonly number[]): string => tokenizer.decode(tokens),
				},
				3,
			),
		).toThrow(/encodes to [0-9]+ tokens/)
		expect(encoded).toStrictEqual([at])
	})
})

describe('inferRowLabels', () => {
	const rows = [
		{ state: 'a', label: 'gamma' },
		{ state: 'b', label: 'alpha' },
	]

	it('maps each row to its head label, or the target to true and the rest to false', () => {
		expect(inferRowLabels(rows, settings)).toStrictEqual([2, 0])
		const question = NOUL_QUESTION
		const noul = resolveTrainerSettings({ backbone, depth: 2, question, target: 'gamma' })
		expect(inferRowLabels(rows, noul)).toStrictEqual([0, 1])
	})

	it('refuses a label the question does not offer', () => {
		const other = [{ state: 'a', label: 'delta' }]
		expect(() => inferRowLabels(other, settings)).toThrow(/"delta", which the question does not/)
	})
})

describe('checkLabels', () => {
	it('passes rows that give each label at least as many rows as folds', () => {
		expect(() => checkLabels([0, 0, 0, 1, 1, 1, 2, 2, 2], settings)).not.toThrow()
	})

	it('refuses a label no row reads', () => {
		const error = captureError(() => checkLabels([0, 0, 0, 1, 1, 1], settings))
		expect(isLearnError(error) && error.context).toStrictEqual({ label: 'gamma' })
	})

	it('refuses a label with fewer rows than folds', () => {
		const error = captureError(() => checkLabels([0, 0, 0, 1, 1, 2, 2, 2], settings))
		expect(isLearnError(error) && error.code).toBe('ARGUMENT')
		expect(isLearnError(error) && error.context).toStrictEqual({ label: 'beta', rows: 2, folds: 3 })
	})
})

describe('inferStrata', () => {
	it('numbers the labels in the order they first appear', () => {
		const rows = ['b', 'a', 'b', 'c', 'a'].map((label) => ({ state: 's', label }))
		expect(inferStrata(rows)).toStrictEqual([0, 1, 0, 2, 1])
	})
})

describe('assignFolds', () => {
	it('lays the strata end to end, so place p takes fold p modulo the folds', () => {
		const assignment = assignFolds([0, 0, 0, 1, 1], 5, 7)
		expect(assignment.slice(0, 3).toSorted()).toStrictEqual([0, 1, 2])
		expect(assignment.slice(3).toSorted()).toStrictEqual([3, 4])
	})

	it('spreads each stratum across the folds within one row', () => {
		const sizes = [17, 10, 53]
		const strata = sizes.flatMap((size, stratum) => Array.from({ length: size }, () => stratum))
		const assignment = assignFolds(strata, 5, 1101)
		const spreads = sizes.map((_, stratum) =>
			[0, 1, 2, 3, 4].map(
				(fold) =>
					assignment.filter((value, row) => value === fold && strata[row] === stratum).length,
			),
		)
		const totals = spreads.map((counts) => counts.reduce((sum, count) => sum + count, 0))
		expect(spreads.every((counts) => Math.max(...counts) - Math.min(...counts) <= 1)).toBe(true)
		expect(totals).toStrictEqual(sizes)
	})

	it('repeats under one seed and moves under another', () => {
		const strata = Array.from({ length: 40 }, () => 0)
		expect(assignFolds(strata, 5, 3)).toStrictEqual(assignFolds(strata, 5, 3))
		expect(assignFolds(strata, 5, 3)).not.toStrictEqual(assignFolds(strata, 5, 4))
	})
})

describe('checkFolds', () => {
	it('refuses an assignment that leaves a label out of a fold', () => {
		const labels = [0, 0, 0, 1, 1, 1, 2, 2, 2]
		expect(() => checkFolds([0, 1, 2, 0, 1, 2, 0, 1, 2], labels, settings)).not.toThrow()
		const error = captureError(() => checkFolds([0, 1, 2, 0, 1, 1, 0, 1, 2], labels, settings))
		expect(isLearnError(error) && error.context).toStrictEqual({ label: 'beta', fold: 2 })
	})
})

describe('buildSplits', () => {
	it('scores each fold on the other folds, and leaves a skipped fold out of every split', () => {
		expect(buildSplits([0, 1, 2, 1], 3, 0)).toStrictEqual([
			{ train: [2], test: [1, 3] },
			{ train: [1, 3], test: [2] },
		])
		expect(buildSplits([0, 1, 0], 2, undefined)).toStrictEqual([
			{ train: [1], test: [0, 2] },
			{ train: [0, 2], test: [1] },
		])
	})
})

describe('collectRows', () => {
	it('collects the entries at the indexes and refuses an index past the end', () => {
		expect(collectRows(['a', 'b', 'c'], [2, 0])).toStrictEqual(['c', 'a'])
		expect(() => collectRows(['a'], [1])).toThrow(/No row sits at index 1/)
	})
})

describe('computeClassWeights', () => {
	it('weights each row inversely to its class count, with a mean of 1', () => {
		const binary = computeClassWeights([0, 0, 0, 1], 2)
		expect(Array.from(binary)).toStrictEqual([4 / 6, 4 / 6, 4 / 6, 2])
		const multi = Array.from(computeClassWeights([0, 1, 1, 2, 2, 2], 3))
		expect(multi).toStrictEqual([2, 1, 1, 6 / 9, 6 / 9, 6 / 9])
		expect(multi.reduce((sum, weight) => sum + weight, 0) / multi.length).toBeCloseTo(1, 12)
	})

	it('refuses a class with no row', () => {
		expect(() => computeClassWeights([0, 0], 2)).toThrow(/Class 1 has no row/)
	})
})

describe('computeOutputs', () => {
	it('fits one logistic output for two labels and one output per label otherwise', () => {
		expect([2, 3, 7].map((classes) => computeOutputs(classes))).toStrictEqual([1, 3, 7])
	})
})

describe('computeStandard', () => {
	it('reads each column mean and population deviation, scaling a constant column by 1', () => {
		const standard = computeStandard([Float32Array.of(1, 5, 0), Float32Array.of(3, 5, 2)])
		expect(Array.from(standard.mean)).toStrictEqual([2, 5, 1])
		expect(Array.from(standard.scale)).toStrictEqual([1, 1, 1])
		const spread = computeStandard([Float32Array.of(0), Float32Array.of(2), Float32Array.of(4)])
		expect(spread.scale[0]).toBeCloseTo(Math.sqrt(8 / 3), 12)
	})
})

describe('buildFeatureMatrix', () => {
	it('standardizes the rows into a row-major and a column-major layout', () => {
		const standard = { mean: Float64Array.of(1, 0), scale: Float64Array.of(2, 1) }
		const matrix = buildFeatureMatrix([Float32Array.of(3, 2), Float32Array.of(7, 4)], standard)
		expect(Array.from(matrix.values)).toStrictEqual([1, 2, 3, 4])
		expect(Array.from(matrix.transpose)).toStrictEqual([1, 3, 2, 4])
		expect([matrix.rows, matrix.columns]).toStrictEqual([2, 2])
	})
})

describe('computeSigmoid', () => {
	it('reads 0.5 at 0, stays finite at the extremes, and mirrors around 0', () => {
		expect(computeSigmoid(0)).toBe(0.5)
		expect(computeSigmoid(-1000)).toBe(0)
		expect(computeSigmoid(1000)).toBe(1)
		expect(computeSigmoid(2) + computeSigmoid(-2)).toBeCloseTo(1, 12)
	})
})

describe('computeProbabilities', () => {
	const matrix = buildFeatureMatrix([Float32Array.of(1), Float32Array.of(-2)], unit)

	it('reads a logistic output per row', () => {
		const probabilities = computeProbabilities(Float64Array.of(1, 0.5), matrix, 1)
		expect(probabilities[0]).toBeCloseTo(1 / (1 + Math.exp(-1.5)), 12)
		expect(probabilities[1]).toBeCloseTo(1 / (1 + Math.exp(1.5)), 12)
	})

	it('reads a softmax per row', () => {
		const probabilities = computeProbabilities(Float64Array.of(1, 0, -1, 0, 0, 0), matrix, 3)
		const total = Math.exp(1) + Math.exp(-1) + 1
		expect(probabilities[0]).toBeCloseTo(Math.exp(1) / total, 12)
		expect(probabilities[1]).toBeCloseTo(Math.exp(-1) / total, 12)
		expect(probabilities[2]).toBeCloseTo(1 / total, 12)
		expect(probabilities.subarray(3).reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 12)
	})

	it.each(FIT_CASES)(
		'matches the one-sum baseline byte for byte over $rows rows, $columns columns, and $outputs outputs',
		(fitCase) => {
			const fixture = buildFitFixture(fitCase)
			const { model, outputs } = fixture
			const probabilities = computeProbabilities(model, fixture.matrix, outputs)
			const baseline = computeBaselineProbabilities(model, fixture.matrix, outputs)
			expect(probabilities.length).toBe(fitCase.rows * fitCase.outputs)
			expect(viewBytes(probabilities)).toStrictEqual(viewBytes(baseline))
		},
	)

	it('moves a last bit when the columns add in reverse, the control on the byte comparison', () => {
		const fixture = buildFitFixture(FIT_CONTROL_CASE)
		const reversed = reverseFitColumns(fixture)
		const forward = computeProbabilities(fixture.model, fixture.matrix, fixture.outputs)
		const backward = computeProbabilities(reversed.model, reversed.matrix, reversed.outputs)
		const gaps = Array.from(forward, (value, row) => Math.abs(value - (backward[row] ?? 0)))
		expect(forward.length).toBe(FIT_CONTROL_CASE.rows)
		expect(Math.max(...gaps)).toBeLessThan(1e-12)
		expect(viewBytes(backward)).not.toStrictEqual(viewBytes(forward))
	})
})

describe('computeErrors and computeGradient', () => {
	it('read hand-computed errors and a gradient that leaves the bias unpenalized', () => {
		const errors = computeErrors(Float64Array.of(0.5, 0.5), [0, 1], Float64Array.of(1, 1), 1)
		expect(Array.from(errors)).toStrictEqual([-0.25, 0.25])
		const matrix = buildFeatureMatrix([Float32Array.of(1), Float32Array.of(3)], unit)
		const gradient = computeGradient(errors, matrix, 1, Float64Array.of(2, 5), 0.1)
		expect(gradient[0]).toBeCloseTo(0.7, 12)
		expect(gradient[1]).toBe(0)
	})

	it.each([
		['a logistic', 1, [0, 1, 1, 0, 1]],
		['a softmax', 3, [0, 2, 1, 1, 2]],
	])('match the finite differences of the loss for %s model', (_title, outputs, labels) => {
		const rows = [
			Float32Array.of(0.4, -1.2),
			Float32Array.of(1.1, 0.3),
			Float32Array.of(-0.7, 0.9),
			Float32Array.of(0.2, 0.2),
			Float32Array.of(-1.5, -0.4),
		]
		const matrix = buildFeatureMatrix(rows, computeStandard(rows))
		const weights = computeClassWeights(labels, outputs === 1 ? 2 : outputs)
		const model = Float64Array.from({ length: outputs * 3 }, (_, index) => Math.sin(index + 1))
		const probabilities = computeProbabilities(model, matrix, outputs)
		const errors = computeErrors(probabilities, labels, weights, outputs)
		const gradient = computeGradient(errors, matrix, outputs, model, 0.3)
		const numeric = Array.from(model, (_, index) => {
			const up = Float64Array.from(model, (value, at) => (at === index ? value + 1e-6 : value))
			const down = Float64Array.from(model, (value, at) => (at === index ? value - 1e-6 : value))
			const rise = computeWeightedLoss(up, matrix, labels, weights, outputs, 0.3)
			const fall = computeWeightedLoss(down, matrix, labels, weights, outputs, 0.3)
			return (rise - fall) / 2e-6
		})
		const gaps = numeric.map((value, index) => Math.abs(value - (gradient[index] ?? 0)))
		expect(Math.max(...gaps)).toBeLessThan(1e-7)
	})

	it.each(FIT_CASES)(
		'compute a gradient byte-equal to the one-sum baseline over $rows rows, $columns columns, and $outputs outputs',
		(fitCase) => {
			const { matrix, model, errors, outputs } = buildFitFixture(fitCase)
			const gradient = computeGradient(errors, matrix, outputs, model, 0.1)
			const baseline = computeBaselineGradient(errors, matrix, outputs, model, 0.1)
			expect(gradient.length).toBe(fitCase.outputs * (fitCase.columns + 1))
			expect(viewBytes(gradient)).toStrictEqual(viewBytes(baseline))
		},
	)

	it('compute a gradient whose last bits move when the rows add in reverse, the control on the byte comparison', () => {
		const fixture = buildFitFixture(FIT_CONTROL_CASE)
		const reversed = reverseFitRows(fixture)
		const { errors, matrix, model, outputs } = fixture
		const forward = computeGradient(errors, matrix, outputs, model, 0)
		const backward = computeGradient(reversed.errors, reversed.matrix, outputs, model, 0)
		const gaps = Array.from(forward, (value, index) => Math.abs(value - (backward[index] ?? 0)))
		expect(forward.length).toBe(FIT_CONTROL_CASE.columns + 1)
		expect(Math.max(...gaps)).toBeLessThan(1e-12)
		expect(viewBytes(backward)).not.toStrictEqual(viewBytes(forward))
	})
})

describe('stepAdam', () => {
	it('moves each parameter by the rate against its gradient on the first step, copying the state', () => {
		const zero = new Float64Array(2)
		const state = { model: zero, first: new Float64Array(2), second: new Float64Array(2) }
		const next = stepAdam(state, Float64Array.of(2, -3), 1, 0.01)
		expect(next.model[0]).toBeCloseTo(-0.01, 8)
		expect(next.model[1]).toBeCloseTo(0.01, 8)
		expect(Array.from(next.first)).toStrictEqual([0.1 * 2, 0.1 * -3])
		expect(Array.from(state.model)).toStrictEqual([0, 0])
	})

	it('keeps the parameters and moments byte-equal to the mapper baseline over every step of a fit', () => {
		const size = 7 * 577
		const gradients = buildSeededGradients(size, FIT_STEPS, 1301)
		const start: AdamState = {
			model: new Float64Array(size),
			first: new Float64Array(size),
			second: new Float64Array(size),
		}
		const stepped = gradients.reduce(
			(state, gradient, index) => stepAdam(state, gradient, index + 1, FIT_RATE),
			start,
		)
		const baseline = gradients.reduce(
			(state, gradient, index) => stepBaselineAdam(state, gradient, index + 1, FIT_RATE),
			start,
		)
		expect(gradients).toHaveLength(FIT_STEPS)
		expect(viewBytes(stepped.model)).toStrictEqual(viewBytes(baseline.model))
		expect(viewBytes(stepped.first)).toStrictEqual(viewBytes(baseline.first))
		expect(viewBytes(stepped.second)).toStrictEqual(viewBytes(baseline.second))
		expect(stepped.model.some((value) => value !== 0)).toBe(true)
	})

	it.each([
		['shorter', 3],
		['longer', 7],
	])('matches the mapper baseline with a gradient %s than the state', (_title, length) => {
		const state = {
			model: Float64Array.of(0.5, -0.25, 1, 2, -3),
			first: Float64Array.of(0.1, 0.2, 0.3, 0.4, 0.5),
			second: Float64Array.of(0.01, 0.02, 0.03, 0.04, 0.05),
		}
		const [gradient = new Float64Array(0)] = buildSeededGradients(length, 1, 1302)
		const stepped = stepAdam(state, gradient, 4, FIT_RATE)
		const baseline = stepBaselineAdam(state, gradient, 4, FIT_RATE)
		expect([stepped.model.length, stepped.first.length]).toStrictEqual([5, length])
		expect(viewBytes(stepped.model)).toStrictEqual(viewBytes(baseline.model))
		expect(viewBytes(stepped.first)).toStrictEqual(viewBytes(baseline.first))
		expect(viewBytes(stepped.second)).toStrictEqual(viewBytes(baseline.second))
	})
})

describe('buildHeadWeights', () => {
	const standard = { mean: Float64Array.of(0.5, 1), scale: Float64Array.of(2, 4) }

	it('writes a logistic model as the first label row and zeros the other', () => {
		const weights = buildHeadWeights(Float64Array.of(1, 2, 3), standard, 2)
		expect(Array.from(weights.matrix)).toStrictEqual([1, 2, 0, 0])
		expect(Array.from(weights.bias)).toStrictEqual([3, 0])
		expect(Array.from(weights.mean)).toStrictEqual([0.5, 1])
		expect(Array.from(weights.scale)).toStrictEqual([2, 4])
	})

	it('writes a softmax model output by output', () => {
		const weights = buildHeadWeights(Float64Array.of(1, 2, 3, 4, 5, 6, 7, 8, 9), standard, 3)
		expect(Array.from(weights.matrix)).toStrictEqual([1, 2, 4, 5, 7, 8])
		expect(Array.from(weights.bias)).toStrictEqual([3, 6, 9])
	})
})

describe('checkFitterContext', () => {
	const features = [Float32Array.of(1, 2), Float32Array.of(3, 4), Float32Array.of(5, 6)]

	it('passes rows of one width with one label per row inside the classes', () => {
		expect(() => checkFitterContext({ features, labels: [0, 1, 2], classes: 3 })).not.toThrow()
	})

	it.each([
		['1 class', { features, labels: [0, 0, 0], classes: 1 }, { classes: 1 }],
		['a fractional class count', { features, labels: [0, 1, 0], classes: 2.5 }, { classes: 2.5 }],
		['no row', { features: [], labels: [], classes: 2 }, { features: 0, labels: 0 }],
		['a missing label', { features, labels: [0, 1], classes: 2 }, { features: 3, labels: 2 }],
		[
			'a narrower feature',
			{ features: [...features, Float32Array.of(7)], labels: [0, 1, 0, 1], classes: 2 },
			{ row: 3, width: 2 },
		],
		['a label past the classes', { features, labels: [0, 2, 1], classes: 2 }, { row: 1 }],
		['a negative label', { features, labels: [0, -1, 1], classes: 2 }, { row: 1 }],
		['a fractional label', { features, labels: [0, 1, 0.5], classes: 2 }, { row: 2 }],
	])('refuses %s with the ARGUMENT code, naming the fault', (_, context, facts) => {
		const error = captureError(() => checkFitterContext(context))
		expect(isLearnError(error) && error.code).toBe('ARGUMENT')
		expect(isLearnError(error) && error.context).toStrictEqual(facts)
	})
})

describe('checkFitJobs', () => {
	const labels = [0, 1, 2, 0, 1, 2]

	it('passes ascending jobs that hold every label, and an empty list', () => {
		expect(() =>
			checkFitJobs(
				[
					{ rows: [0, 1, 2], penalty: 0 },
					{ rows: [1, 3, 4, 5], penalty: 1 },
				],
				labels,
				3,
			),
		).not.toThrow()
		expect(() => checkFitJobs([], labels, 3)).not.toThrow()
	})

	it.each([
		['a negative penalty', { rows: [0, 1, 2], penalty: -1 }, { job: 1 }],
		['an infinite penalty', { rows: [0, 1, 2], penalty: Number.POSITIVE_INFINITY }, { job: 1 }],
		['a NaN penalty', { rows: [0, 1, 2], penalty: Number.NaN }, { job: 1 }],
		['a descending row', { rows: [0, 2, 1], penalty: 0 }, { job: 1, place: 2 }],
		['a repeated row', { rows: [0, 1, 1, 2], penalty: 0 }, { job: 1, place: 2 }],
		['a row past the end', { rows: [0, 1, 2, 6], penalty: 0 }, { job: 1, place: 3 }],
		['a negative row', { rows: [-1, 0, 1, 2], penalty: 0 }, { job: 1, place: 0 }],
		['a fractional row', { rows: [0, 0.5, 1, 2], penalty: 0 }, { job: 1, place: 1 }],
		['no row of a label', { rows: [0, 1, 3, 4], penalty: 0 }, { job: 1, label: 2 }],
		['no row at all', { rows: [], penalty: 0 }, { job: 1, label: 0 }],
	])('refuses a job with %s, naming the job', (_, job, facts) => {
		const error = captureError(() =>
			checkFitJobs([{ rows: [0, 1, 2], penalty: 0 }, job], labels, 3),
		)
		expect(isLearnError(error) && error.code).toBe('ARGUMENT')
		expect(isLearnError(error) && error.context).toStrictEqual(facts)
	})

	it('reads the labels from a typed array as from a list', () => {
		const error = captureError(() =>
			checkFitJobs([{ rows: [0, 1], penalty: 0 }], Int32Array.from(labels), 3),
		)
		expect(isLearnError(error) && error.context).toStrictEqual({ job: 0, label: 2 })
	})
})

describe('buildFitSetup', () => {
	const features = [Float32Array.of(1.5, -2), Float32Array.of(0.25, 8), Float32Array.of(3, 4)]

	it('copies the rows into shared memory and sizes every region for the capacity', () => {
		const setup = buildFitSetup({ features, labels: [0, 1, 1], classes: 2 }, 4)
		expect(Array.from(new Float32Array(setup.features))).toStrictEqual([1.5, -2, 0.25, 8, 3, 4])
		expect(Array.from(new Int32Array(setup.labels))).toStrictEqual([0, 1, 1])
		expect(new Int32Array(setup.control).length).toBe(Object.keys(FIT_SLOTS).length)
		expect(Array.from(new Int32Array(setup.control)).every((slot) => slot === 0)).toBe(true)
		expect([setup.rows, setup.columns, setup.classes, setup.capacity]).toStrictEqual([3, 2, 2, 4])
		expect(setup.stride).toBe(2 + 2 + 1 * 3)
		expect(new Uint8Array(setup.members).length).toBe(4 * 3)
		expect(new Float64Array(setup.penalties).length).toBe(4)
		expect(new Float64Array(setup.results).length).toBe(4 * 7)
		expect(new Uint16Array(setup.message).length).toBe(FIT_MESSAGE)
	})

	it('sizes a softmax result by one model row per label', () => {
		const setup = buildFitSetup({ features, labels: [0, 1, 2], classes: 3 }, 1)
		expect(setup.stride).toBe(2 + 2 + 3 * 3)
	})

	it('keeps no reference to the caller rows', () => {
		const row = Float32Array.of(1, 2)
		const setup = buildFitSetup(
			{ features: [row, Float32Array.of(3, 4)], labels: [0, 1], classes: 2 },
			1,
		)
		row[0] = 9
		expect(new Float32Array(setup.features)[0]).toBe(1)
	})
})

describe('readFitWeights', () => {
	it('reads a job slot as the means, the scales, then the model, as buildHeadWeights builds it', () => {
		const features = [Float32Array.of(0, 0), Float32Array.of(0, 0)]
		const setup = buildFitSetup({ features, labels: [0, 1], classes: 3 }, 2)
		const results = new Float64Array(setup.results)
		const slot = Float64Array.from({ length: setup.stride }, (_, index) => index + 0.5)
		results.set(slot, setup.stride)
		const weights = readFitWeights(results, 1, setup)
		const expected = buildHeadWeights(
			slot.subarray(4),
			{ mean: slot.subarray(0, 2), scale: slot.subarray(2, 4) },
			3,
		)
		expect(viewWeightBytes(weights)).toStrictEqual(viewWeightBytes(expected))
		expect(Array.from(weights.mean)).toStrictEqual([0.5, 1.5])
		expect(Array.from(weights.bias)).toStrictEqual([6.5, 9.5, 12.5])
		results.fill(0)
		expect(Array.from(weights.mean)).toStrictEqual([0.5, 1.5])
	})
})

describe('computeHeadLogits and computeDistributions', () => {
	const weights = {
		matrix: Float32Array.of(1, 0, 0, 1),
		bias: Float32Array.of(0.5, 0),
		mean: Float32Array.of(1, 1),
		scale: Float32Array.of(2, 2),
	}

	it('standardize, then add each weighted element to the bias', () => {
		const logits = computeHeadLogits(weights, [Float32Array.of(3, 5)])
		expect(Array.from(logits)).toStrictEqual([1.5, 2])
	})

	it('calibrate and normalize each row', () => {
		const calibration = { temperature: 2, bias: [0, 0.25] }
		const values = computeDistributions(Float64Array.of(1, 0), 2, calibration, false)
		expect(values[0]).toBeCloseTo(1 / (1 + Math.exp(0.25 - 0.5)), 12)
		expect((values[0] ?? 0) + (values[1] ?? 0)).toBeCloseTo(1, 12)
	})

	it.each([false, true])('match learn head predictions bit for bit, strict %s', async (strict) => {
		const table = createTableBackbone([['a', Float32Array.of(0, 0)]], { layers: 4 })
		const record = {
			base: TABLE_DIGEST,
			depth: 2,
			pooling: 'mean' as const,
			signature: TABLE_DIGEST,
			labels: ['true', 'false'],
			calibration: { temperature: 1.7, bias: [0, -0.4] },
			dataset: TABLE_DIGEST,
			seed: 0,
			metrics: {},
		}
		const source = new MemorySource(buildHeadGGUF(record, weights))
		const head = await createHead(source, { ...table, strict })
		const features = [Float32Array.of(3, 5), Float32Array.of(-2, 0.25)]
		const logits = computeHeadLogits(weights, features)
		const values = computeDistributions(logits, 2, record.calibration, strict)
		expect(Array.from(values)).toStrictEqual(features.flatMap((feature) => head.predict(feature)))
	})
})

describe('poolOutcomes', () => {
	it('reads each row from the split that scored it, and refuses a row no split scored', () => {
		const splits = [
			{ train: [1, 2], test: [0] },
			{ train: [0], test: [1, 2] },
		]
		const outcomes = [Float64Array.of(5, 6), Float64Array.of(7, 8, 9, 10)]
		const pooled = Array.from(poolOutcomes(splits, outcomes, [0, 1, 2], 2))
		expect(pooled).toStrictEqual([5, 6, 7, 8, 9, 10])
		expect(Array.from(poolOutcomes(splits, outcomes, [2], 2))).toStrictEqual([9, 10])
		expect(() => poolOutcomes(splits, outcomes, [3], 2)).toThrow(/Row 3 sits in no fold/)
	})
})

describe('extractScores', () => {
	it('reads one column of row-by-row values', () => {
		expect(extractScores(Float64Array.of(1, 2, 3, 4), 2, 1)).toStrictEqual([2, 4])
	})
})

describe('computeAUC', () => {
	it('reads hand-computed areas, ties counted half', () => {
		expect(computeAUC([0.1, 0.4, 0.35, 0.8], [false, false, true, true])).toBe(0.75)
		expect(computeAUC([0.5, 0.5, 0.2], [true, false, false])).toBe(0.75)
		expect(computeAUC([0.1, 0.2, 0.9], [false, false, true])).toBe(1)
		expect(computeAUC([0.9, 0.2, 0.1], [false, false, true])).toBe(0)
	})

	it('refuses marks with no positive, a score that is not finite, and unequal lengths', () => {
		expect(() => computeAUC([0.1, 0.2], [false, false])).toThrow(/0 and 2/)
		expect(() => computeAUC([Number.NaN, 0.2], [true, false])).toThrow(/finite score/)
		expect(() => computeAUC([0.1], [true, false])).toThrow(/finite score/)
	})
})

describe('computeLabelAUCs', () => {
	it('reads each label against the rest', () => {
		const distributions = Float64Array.of(0.9, 0.1, 0.2, 0.8, 0.6, 0.4)
		expect(computeLabelAUCs(distributions, [0, 1, 1], 2)).toStrictEqual([1, 1])
	})
})

describe('computeAccuracy', () => {
	it('counts the rows whose most probable label is theirs, the first label on a tie', () => {
		expect(computeAccuracy(Float64Array.of(0.9, 0.1, 0.6, 0.4), [0, 1], 2)).toBe(0.5)
		expect(computeAccuracy(Float64Array.of(0.5, 0.5, 0.5, 0.5), [0, 1], 2)).toBe(0.5)
	})
})

describe('selectPenalty', () => {
	it('keeps the highest AUC, the stronger penalty on a tie, and refuses no readings', () => {
		const tied = [
			{ penalty: 0.01, auc: 0.9 },
			{ penalty: 0.1, auc: 0.9 },
			{ penalty: 1, auc: 0.8 },
		]
		const better = [
			{ penalty: 1, auc: 0.5 },
			{ penalty: 0.001, auc: 0.7 },
		]
		expect(selectPenalty(tied)).toBe(0.1)
		expect(selectPenalty(better)).toBe(0.001)
		expect(() => selectPenalty([])).toThrow(/at least one strength/)
	})
})

describe('buildOperatingTable', () => {
	it('reads each positive score as a cutoff, falling, with the rows that reach it', () => {
		const marks = [true, false, true, false, false]
		expect(buildOperatingTable([0.9, 0.8, 0.7, 0.6, 0.2], marks)).toStrictEqual([
			{ cutoff: 0.9, caught: 1, mistaken: 0 },
			{ cutoff: 0.7, caught: 2, mistaken: 1 },
		])
	})

	it('merges tied positive scores into one point', () => {
		const table = buildOperatingTable([0.5, 0.5, 0.5], [true, true, false])
		expect(table).toStrictEqual([{ cutoff: 0.5, caught: 2, mistaken: 1 }])
	})
})

describe('computeCalibrationGradient', () => {
	it('reads a hand-computed gradient', () => {
		const parameters = new Float64Array(2)
		const gradient = computeCalibrationGradient(parameters, Float64Array.of(0, 0), [0], 2)
		expect(Array.from(gradient)).toStrictEqual([0, 0.5])
	})

	it('matches the finite differences of the calibration objective', () => {
		const logits = Float64Array.of(2, -1, 0.5, 0.3, 1.2, -0.7, -2, 0.1, 0.4)
		const labels = [0, 2, 1]
		const parameters = Float64Array.of(0.3, -0.2, 0.6)
		const gradient = computeCalibrationGradient(parameters, logits, labels, 3)
		const numeric = Array.from(parameters, (_, index) => {
			const up = Float64Array.from(parameters, (value, at) => (at === index ? value + 1e-6 : value))
			const down = Float64Array.from(parameters, (value, at) =>
				at === index ? value - 1e-6 : value,
			)
			const rise = computeCalibrationLoss(up, logits, labels, 3, CALIBRATION_PRIOR)
			const fall = computeCalibrationLoss(down, logits, labels, 3, CALIBRATION_PRIOR)
			return (rise - fall) / 2e-6
		})
		const gaps = numeric.map((value, index) => Math.abs(value - (gradient[index] ?? 0)))
		expect(Math.max(...gaps)).toBeLessThan(1e-7)
	})
})

describe('fitCalibration', () => {
	it('recovers a temperature of 2 from rows whose labels follow the logistic of half their logit', () => {
		const grid = [-4, -2, 0, 2, 4]
		const pairs = grid.flatMap((logit) => {
			const positives = Math.round(100 / (1 + Math.exp(-logit / 2)))
			const labels = Array.from({ length: 100 }, (_, index) => (index < positives ? 0 : 1))
			return labels.map((label) => ({ logit, label }))
		})
		const logits = Float64Array.from(pairs.flatMap((pair) => [pair.logit, 0]))
		const calibration = fitCalibration(
			logits,
			pairs.map((pair) => pair.label),
			2,
		)
		expect(Math.abs(calibration.temperature - 2)).toBeLessThan(0.1)
		expect(calibration.bias[0]).toBe(0)
		expect(Math.abs(calibration.bias[1] ?? 1)).toBeLessThan(0.05)
	})

	it('recovers the label frequency from flat logits and keeps a temperature of 1', () => {
		const labels = Array.from({ length: 1000 }, (_, index) => (index < 300 ? 0 : 1))
		const calibration = fitCalibration(new Float64Array(2000), labels, 2)
		const [share = 0] = computeDistributions(Float64Array.of(0, 0), 2, calibration, false)
		expect(calibration.temperature).toBe(1)
		expect(Math.abs(share - 0.3)).toBeLessThan(0.005)
	})
})

describe('computeDatasetDigest', () => {
	it('digests one JSON line per row, in row order', async () => {
		const rows = [
			{ state: 'a', label: 'b' },
			{ state: 'c', label: 'd' },
		]
		const expected = await digestBytes(UTF8_ENCODER.encode('["a","b"]\n["c","d"]'))
		expect(await computeDatasetDigest(rows)).toBe(expected)
		expect(await computeDatasetDigest(rows.toReversed())).not.toBe(expected)
	})
})

describe('computeHeadName', () => {
	it('names a head file by its digest', async () => {
		const bytes = Uint8Array.of(1, 2, 3)
		const name = await computeHeadName(bytes)
		expect(name).toBe(`${await digestBytes(bytes)}.gguf`)
		expect(name).toMatch(/^[0-9a-f]{64}\.gguf$/)
	})
})

describe('readTrainerRows', () => {
	const first = '{"state":"user: hi","label":"chatter"}'
	const second = '{"state":"user: no","label":"correction"}'
	const expected = [
		{ state: 'user: hi', label: 'chatter' },
		{ state: 'user: no', label: 'correction' },
	]

	it('reads rows from one chunk, from split chunks, and from a last line with no line feed', async () => {
		const split = iterateChunks([first.slice(0, 9), `${first.slice(9)}\n\n`, second])
		expect(await readTrainerRows([`${first}\n${second}\n`])).toStrictEqual(expected)
		expect(await readTrainerRows(split)).toStrictEqual(expected)
		expect(await readTrainerRows([`${first}\r\n${second}`])).toStrictEqual(expected)
		expect(await readTrainerRows([''])).toStrictEqual([])
	})

	it('refuses a record that is not a row with the FORMAT code, naming its place', async () => {
		const text = `${first}\n{"state":"s","label":"l","id":1}\n`
		const error: unknown = await readTrainerRows([text]).catch((caught: unknown) => caught)
		expect(isLearnError(error) && error.code).toBe('FORMAT')
		expect(isLearnError(error) && error.message).toMatch(/^Record 2 carries "id"/)
	})

	it('rejects a line that is not JSON with the parser error', async () => {
		const error: unknown = await readTrainerRows(['{"state":\n']).catch((caught: unknown) => caught)
		expect(isNDJSONError(error) && error.code).toBe('SYNTAX')
	})

	it('rejects with the ABORT code when the signal aborts before the read or between chunks', async () => {
		const early: unknown = await readTrainerRows([first], AbortSignal.abort()).catch(
			(caught: unknown) => caught,
		)
		expect(isLearnError(early) && early.code).toBe('ABORT')
		const controller = new AbortController()
		const chunks = iterateChunks([`${first}\n`, `${second}\n`], () => controller.abort())
		const late: unknown = await readTrainerRows(chunks, controller.signal).catch(
			(caught: unknown) => caught,
		)
		expect(isLearnError(late) && late.code).toBe('ABORT')
	})
})

describe('inferAnswerLabel', () => {
	it('reads the option, the level index, or the noul side that holds the greatest probability', () => {
		const choice: JudgeAnswer = {
			form: 'choice',
			probabilities: { refund: 0.2, chatter: 0.1, fact: 0.7 },
		}
		const sorted: JudgeAnswer = {
			form: 'choice',
			probabilities: { chatter: 0.1, fact: 0.7, refund: 0.2 },
		}
		expect(inferAnswerLabel(choice)).toBe('fact')
		expect(inferAnswerLabel(sorted)).toBe('fact')
		expect(inferAnswerLabel({ form: 'score', probabilities: [0.1, 0.6, 0.3] })).toBe('1')
		expect(inferAnswerLabel({ form: 'score', probabilities: [0, 0, 1] })).toBe('2')
		expect(inferAnswerLabel({ form: 'noul', noul: 0.9 })).toBe('true')
		expect(inferAnswerLabel({ form: 'noul', noul: 0.5000001 })).toBe('true')
		expect(inferAnswerLabel({ form: 'noul', noul: 0.4999999 })).toBe('false')
		expect(inferAnswerLabel({ form: 'noul', noul: 0 })).toBe('false')
	})

	it('reads no label when candidates share the greatest probability or none holds it', () => {
		const tie: JudgeAnswer = {
			form: 'choice',
			probabilities: { refund: 0.4, chatter: 0.4, fact: 0.2 },
		}
		expect(inferAnswerLabel(tie)).toBeUndefined()
		expect(inferAnswerLabel({ form: 'score', probabilities: [0.1, 0.45, 0.45] })).toBeUndefined()
		expect(inferAnswerLabel({ form: 'noul', noul: 0.5 })).toBeUndefined()
		expect(inferAnswerLabel({ form: 'noul', noul: Number.NaN })).toBeUndefined()
		expect(inferAnswerLabel({ form: 'score', probabilities: [Number.NaN, 0.5] })).toBeUndefined()
	})

	it("throws agent's PROTOCOL error for a choice of one candidate", () => {
		const single: JudgeAnswer = { form: 'choice', probabilities: { only: 1 } }
		const error = captureError(() => inferAnswerLabel(single))
		expect(isJudgeError(error) && error.code).toBe('PROTOCOL')
	})
})

describe('collectJudgmentRows', () => {
	const judgments = JUDGMENT_CASES.map((judgmentCase) => buildJudgment(judgmentCase))

	it('reads a noul question its key order aside, counting its refusal and its tie', () => {
		expect(collectJudgmentRows(judgments, { question: REFUND_QUESTION })).toStrictEqual({
			rows: [
				{ state: 'user: refund me', label: 'true' },
				{ state: 'user: hello', label: 'false' },
				{ state: 'user: return it', label: 'true' },
			],
			refusals: 1,
			ties: 1,
		})
	})

	it('reads a choice question its key and criteria order aside, counting its tie', () => {
		expect(collectJudgmentRows(judgments, { question: TOPIC_QUESTION })).toStrictEqual({
			rows: [
				{ state: 'user: money back', label: 'refund' },
				{ state: 'user: it is blue', label: 'fact' },
			],
			refusals: 0,
			ties: 1,
		})
	})

	it('reads a score question as level indexes, counting its refusal and its tie', () => {
		expect(collectJudgmentRows(judgments, { question: SEVERITY_QUESTION })).toStrictEqual({
			rows: [
				{ state: 'user: the site is down', label: '2' },
				{ state: 'user: a typo on the page', label: '0' },
			],
			refusals: 1,
			ties: 1,
		})
	})

	it('excludes a record whose question differs in one criterion, and reads that question alone', () => {
		const changed = JUDGMENT_CASES[4]?.question ?? REFUND_QUESTION
		const rows = collectJudgmentRows(judgments, { question: REFUND_QUESTION }).rows
		expect(rows.map((row) => row.state)).not.toContain('user: money back')
		expect(collectJudgmentRows(judgments, { question: changed })).toStrictEqual({
			rows: [{ state: 'user: money back', label: 'true' }],
			refusals: 0,
			ties: 0,
		})
		expect(collectJudgmentRows(judgments, { question: CHOICE_QUESTION })).toStrictEqual({
			rows: [],
			refusals: 0,
			ties: 0,
		})
	})

	it('keeps only the records the filter keeps, before it counts', () => {
		const recorder = createRecorder<readonly [string]>()
		const reviewed = collectJudgmentRows(judgments, {
			question: REFUND_QUESTION,
			filter: (judgment) => {
				recorder.handler(judgment.state)
				return judgment.model === 'reviewer'
			},
		})
		expect(reviewed).toStrictEqual({
			rows: [{ state: 'user: return it', label: 'true' }],
			refusals: 0,
			ties: 0,
		})
		expect(recorder.calls.map(([state]) => state)).toStrictEqual([
			'user: refund me',
			'user: hello',
			'user: nice day',
			'user: thanks',
			'user: return it',
		])
	})

	it('refuses an answer of another form, or a choice key the criteria lack, naming the record', () => {
		const choice = buildJudgment({
			id: 'refund',
			question: REFUND_QUESTION,
			state: 'user: refund me',
			answer: { form: 'choice', probabilities: { true: 0.9, false: 0.1 } },
		})
		const stray = buildJudgment({
			id: 'topic',
			question: TOPIC_QUESTION,
			state: 'user: money back',
			answer: { form: 'choice', probabilities: { refund: 0.8, chatter: 0.1, price: 0.1 } },
		})
		const form = captureError(() =>
			collectJudgmentRows([...judgments, choice], { question: REFUND_QUESTION }),
		)
		const key = captureError(() => collectJudgmentRows([stray], { question: TOPIC_QUESTION }))
		expect(isLearnError(form) && form.code).toBe('ARGUMENT')
		expect(isLearnError(form) && form.context?.['judgment']).toBe(judgments.length)
		expect(isLearnError(form) && form.message).toMatch(/^The judgment at index 13, "refund", /)
		expect(isLearnError(key) && key.code).toBe('ARGUMENT')
		expect(isLearnError(key) && key.message).toMatch(/does not fit its choice question/)
		expect(collectJudgmentRows([choice], { question: TOPIC_QUESTION }).rows).toStrictEqual([])
	})

	it('refuses a value that is not a judge question and a filter that is not a function', () => {
		const narrow: JudgeQuestion = { form: 'choice', criteria: { only: null } }
		const question = captureError(() => collectJudgmentRows(judgments, { question: narrow }))
		const options = { question: REFUND_QUESTION, filter: 'reviewer' }
		const filter = captureError(() => Reflect.apply(collectJudgmentRows, undefined, [[], options]))
		expect(isLearnError(question) && question.code).toBe('ARGUMENT')
		expect(isLearnError(question) && question.message).toMatch(/is not a judge question/)
		expect(isLearnError(filter) && filter.code).toBe('ARGUMENT')
		expect(isLearnError(filter) && filter.message).toMatch(/filter is a function/)
	})

	it('reads an empty list as no rows, and leaves the records unchanged', () => {
		const before = JSON.stringify(judgments)
		collectJudgmentRows(judgments, { question: REFUND_QUESTION })
		expect(collectJudgmentRows([], { question: REFUND_QUESTION })).toStrictEqual({
			rows: [],
			refusals: 0,
			ties: 0,
		})
		expect(JSON.stringify(judgments)).toBe(before)
	})
})
