import { isJudgment, scanJudgmentTies } from '@orkestrel/agent'
import {
	computeMixers,
	createBackbone,
	createSerialExecutor,
	importBase,
	isInferError,
	InferError,
	MemorySource,
	readArchitecture,
	readGGUF,
	readGGUFHeader,
} from '@orkestrel/infer'
import { captureProduction, createRecorder } from '@orkestrel/test'
import { buildFeatureMatrix, FIT_RATE, isCheckpoint, readSafetensorsHeader } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildClusterRows,
	buildFinetuneRows,
	buildFitContext,
	buildFitFixture,
	buildFlatRows,
	buildFoldJobs,
	buildJudgment,
	buildOptionsWithRawSection,
	buildQ80TinyBase,
	buildSampleAdapter,
	buildSampleCheckpoint,
	buildSampleLlamaHFCheckpoint,
	buildSampleSafetensorsBase,
	buildSectionFinetunerOptions,
	buildSeededGradients,
	buildStaticEmbeddingGGUF,
	buildTinyBase,
	buildUnitMatrix,
	buildVirtualStreamingGGUFSource,
	buildVirtualStreamingSafetensorsSource,
	cloneProvenanceCaseWithObserved,
	collectAsyncBytes,
	collectCheckpointStoreMatrixCases,
	computeBaselineGradient,
	computeBaselineProbabilities,
	computeCalibrationLoss,
	computeColumnMeans,
	computeWeightedLoss,
	createControlledThreadHost,
	createFailingCheckpointStore,
	createGatedCheckpointStore,
	createInertHost,
	createKernelBackwardHandle,
	createMemoryCheckpointStore,
	createQuotaCheckpointStore,
	createSingleReadSection,
	createTableBackbone,
	createThrowingIterableArray,
	encodeQ80GGUF,
	extractCode,
	FIT_CASES,
	fitBaselineHead,
	iterateChunks,
	JUDGE_MODEL,
	JUDGMENT_CASES,
	listTableEntries,
	QWEN35_4B_SAMPLE_ARCHITECTURE,
	readSharedBuffer,
	REFUND_QUESTION,
	THROWING_TO_STRING_VALUE,
	wrapFailingExportBackward,
	reverseFitColumns,
	reverseFitRows,
	runCheckpointStoreMatrixCase,
	SEVERITY_QUESTION,
	stepBaselineAdam,
	TABLE_DIGEST,
	TABLE_REFUSAL,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
	TINY_Q80_ARCHITECTURE,
	TINY_QWEN35_EQUAL_ARCHITECTURE,
	TOPIC_ROWS,
	viewBytes,
	viewHeadBytes,
	viewWeightBytes,
	wrapBackbonePrefixes,
	wrapRecordingByteSource,
} from './setup.js'

describe('createTableBackbone', () => {
	it('encodes a state to code points, decodes it back, and embeds a copy of its feature', async () => {
		const feature = Float32Array.of(1, 2, 3)
		const recorder = createRecorder<readonly [string]>()
		const backbone = createTableBackbone([['ab', feature]], { record: recorder.handler })
		const tokens = backbone.tokenizer.encode('ab')
		const embedded = await backbone.embed(tokens, 1)
		expect(tokens).toStrictEqual([97, 98])
		expect(backbone.tokenizer.decode(tokens)).toBe('ab')
		expect(Array.from(embedded)).toStrictEqual([1, 2, 3])
		expect(embedded).not.toBe(feature)
		expect(recorder.calls).toStrictEqual([['ab']])
		expect(backbone.digest).toBe(TABLE_DIGEST)
		expect(backbone.architecture.dimension).toBe(3)
		expect(backbone.architecture.layers).toBe(4)
		expect(backbone.limit).toBe(128)
	})

	it('takes its layers and limit from the options', () => {
		const backbone = createTableBackbone([['a', Float32Array.of(1)]], { layers: 2, limit: 3 })
		expect(backbone.architecture.layers).toBe(2)
		expect(backbone.limit).toBe(3)
	})

	it('refuses a state the table lacks', async () => {
		const backbone = createTableBackbone([['a', Float32Array.of(1)]])
		const error: unknown = await backbone.embed([122], 1).catch((caught: unknown) => caught)
		expect(isInferError(error) && error.code === 'ARGUMENT').toBe(true)
	})

	it('names no end token and gives each token the UTF-8 bytes of its character', () => {
		const { tokenizer } = createTableBackbone([['a', Float32Array.of(1)]])
		const tokens = tokenizer.encode('café')
		expect(tokenizer.ends).toStrictEqual([])
		expect(tokens.map((token) => Array.from(tokenizer.bytes(token)))).toStrictEqual([
			[99],
			[97],
			[102],
			[195, 169],
		])
	})

	it('refuses a prediction and a generation with the FORMAT code, as a table holds no logits', async () => {
		const backbone = createTableBackbone([['a', Float32Array.of(1)]])
		const outcomes = [
			await captureProduction(() => backbone.predict([97])),
			await captureProduction(() => backbone.generate([97])),
		]
		expect(outcomes.map((outcome) => extractCode(outcome))).toStrictEqual(['FORMAT', 'FORMAT'])
		const messages = outcomes.map(
			(outcome) =>
				outcome.status === 'rejected' && isInferError(outcome.reason) && outcome.reason.message,
		)
		expect(messages).toStrictEqual([TABLE_REFUSAL, TABLE_REFUSAL])
	})
})

describe('buildClusterRows', () => {
	it('builds each cluster around its own column with distinct jittered features', () => {
		const clusters: ReadonlyArray<readonly [string, number]> = [
			['alpha', 3],
			['beta', 2],
		]
		const rows = buildClusterRows(clusters, 4, 0.3)
		const alpha = rows.slice(0, 3).map((entry) => Array.from(entry.feature))
		const beta = rows.slice(3).map((entry) => Array.from(entry.feature))
		expect(rows.map((entry) => entry.row)).toStrictEqual([
			{ state: 'alpha 0', label: 'alpha' },
			{ state: 'alpha 1', label: 'alpha' },
			{ state: 'alpha 2', label: 'alpha' },
			{ state: 'beta 0', label: 'beta' },
			{ state: 'beta 1', label: 'beta' },
		])
		expect(rows.every((entry) => entry.feature.length === 4)).toBe(true)
		expect(alpha.every(([first = 0]) => Math.abs(first - 2) <= 0.3)).toBe(true)
		expect(beta.every(([, second = 0]) => Math.abs(second - 2) <= 0.3)).toBe(true)
		expect(beta.every(([first = 0]) => Math.abs(first) <= 0.3)).toBe(true)
		expect(new Set(rows.map((entry) => entry.feature.join(','))).size).toBe(5)
	})
})

describe('buildFlatRows', () => {
	it('gives every row one feature', () => {
		const clusters: ReadonlyArray<readonly [string, number]> = [
			['a', 2],
			['b', 1],
		]
		const rows = buildFlatRows(clusters, 2)
		expect(rows.map((entry) => entry.row.label)).toStrictEqual(['a', 'a', 'b'])
		expect(rows.every((entry) => entry.feature.join(',') === '1,1')).toBe(true)
	})
})

describe('listTableEntries', () => {
	it('pairs each state with its feature', () => {
		const rows = buildFlatRows([['a', 1]], 1)
		expect(listTableEntries(rows)).toStrictEqual([['a 0', rows[0]?.feature]])
	})
})

describe('computeColumnMeans', () => {
	it('averages each column', () => {
		const means = computeColumnMeans([Float32Array.of(1, 4), Float32Array.of(3, 8)])
		expect(means).toStrictEqual([2, 6])
	})
})

describe('computeWeightedLoss', () => {
	const standard = { mean: Float64Array.of(0), scale: Float64Array.of(1) }
	const matrix = buildFeatureMatrix([Float32Array.of(1), Float32Array.of(-1)], standard)

	it('reads ln 2 for a zero logistic model and ln 3 for a zero three-way softmax', () => {
		const weights = Float64Array.of(1, 1)
		const logistic = computeWeightedLoss(new Float64Array(2), matrix, [0, 1], weights, 1, 0)
		const softmax = computeWeightedLoss(new Float64Array(6), matrix, [0, 2], weights, 3, 0)
		expect(logistic).toBeCloseTo(Math.log(2), 12)
		expect(softmax).toBeCloseTo(Math.log(3), 12)
	})

	it('weights each row and adds half the penalty times the squared weights, biases excluded', () => {
		const model = Float64Array.of(2, 5)
		const loss = computeWeightedLoss(model, matrix, [0, 0], Float64Array.of(1, 3), 1, 0.5)
		const cross = (Math.log(1 + Math.exp(-7)) + 3 * Math.log(1 + Math.exp(-3))) / 2
		expect(loss).toBeCloseTo(cross + (0.5 / 2) * 4, 12)
	})
})

describe('computeCalibrationLoss', () => {
	it('reads ln 2 for zero logits and parameters, and adds the prior per row', () => {
		const logits = Float64Array.of(0, 0, 0, 0)
		const flat = computeCalibrationLoss(new Float64Array(2), logits, [0, 1], 2, 1)
		const shifted = computeCalibrationLoss(Float64Array.of(0, 2), logits, [0, 1], 2, 1)
		const spread = Math.log(1 + Math.exp(2))
		expect(flat).toBeCloseTo(Math.log(2), 12)
		expect(shifted).toBeCloseTo((spread + spread - 2) / 2 + (1 / 4) * 4, 12)
	})
})

describe('viewBytes', () => {
	it('views only the array own bytes and tells signed zeros apart', () => {
		const tail = Float32Array.of(1, 2).subarray(1)
		expect(viewBytes(tail)).toStrictEqual(viewBytes(Float32Array.of(2)))
		expect(viewBytes(Float64Array.of(0))).toHaveLength(8)
		expect(viewBytes(Float64Array.of(-0))).not.toStrictEqual(viewBytes(Float64Array.of(0)))
	})
})

describe('buildUnitMatrix', () => {
	it('keeps the features as the values and the width of an empty list', () => {
		const matrix = buildUnitMatrix([Float32Array.of(0.5, -3), Float32Array.of(2, 4)], 2)
		expect(Array.from(matrix.values)).toStrictEqual([0.5, -3, 2, 4])
		expect(Array.from(matrix.transpose)).toStrictEqual([0.5, 2, -3, 4])
		expect([buildUnitMatrix([], 3).rows, buildUnitMatrix([], 3).columns]).toStrictEqual([0, 3])
	})
})

describe('buildFitFixture', () => {
	it('sizes each array from the case and draws the same values under the same seed', () => {
		const fitCase = { rows: 5, columns: 3, outputs: 2, seed: 7 }
		const fixture = buildFitFixture(fitCase)
		const again = buildFitFixture(fitCase)
		const other = buildFitFixture({ ...fitCase, seed: 8 })
		expect(fixture.features).toHaveLength(5)
		expect([fixture.matrix.rows, fixture.matrix.columns]).toStrictEqual([5, 3])
		expect([fixture.model.length, fixture.errors.length]).toStrictEqual([8, 10])
		expect(fixture.outputs).toBe(2)
		expect(Array.from(fixture.matrix.values)).toStrictEqual(
			fixture.features.flatMap((row) => Array.from(row)),
		)
		expect(fixture.features.every((row) => row.every((value) => value >= -2 && value <= 2))).toBe(
			true,
		)
		expect(fixture.model.every((value) => value >= -0.5 && value < 0.5)).toBe(true)
		expect(fixture.errors.every((value) => Math.abs(value) <= 0.1)).toBe(true)
		expect(viewBytes(again.model)).toStrictEqual(viewBytes(fixture.model))
		expect(viewBytes(other.model)).not.toStrictEqual(viewBytes(fixture.model))
	})

	it('builds every listed case, the empty ones included', () => {
		const fixtures = FIT_CASES.map((fitCase) => buildFitFixture(fitCase))
		expect(fixtures.map((fixture) => fixture.matrix.values.length)).toStrictEqual(
			FIT_CASES.map((fitCase) => fitCase.rows * fitCase.columns),
		)
	})
})

describe('buildSeededGradients', () => {
	it('builds one gradient per step from -1 to 1, the same under the same seed', () => {
		const gradients = buildSeededGradients(4, 3, 11)
		expect(gradients.map((gradient) => gradient.length)).toStrictEqual([4, 4, 4])
		expect(gradients.every((gradient) => gradient.every((value) => Math.abs(value) <= 1))).toBe(
			true,
		)
		const [first = new Float64Array(0), second = new Float64Array(0)] = gradients
		expect(buildSeededGradients(4, 3, 11)).toStrictEqual(gradients)
		expect(viewBytes(second)).not.toStrictEqual(viewBytes(first))
	})
})

describe('viewHeadBytes', () => {
	it('views the four weight arrays and then the calibration in double precision', () => {
		const weights = {
			matrix: Float32Array.of(1, 2),
			bias: Float32Array.of(3),
			mean: Float32Array.of(4, 5),
			scale: Float32Array.of(6, 7),
		}
		const views = viewHeadBytes(weights, { temperature: 2, bias: [0, 1] })
		const moved = viewHeadBytes(weights, { temperature: 2, bias: [0, -1] })
		expect(views.map((view) => view.length)).toStrictEqual([8, 4, 8, 8, 24])
		expect(views[4]).toStrictEqual(viewBytes(Float64Array.of(2, 0, 1)))
		expect(moved.slice(0, 4)).toStrictEqual(views.slice(0, 4))
		expect(moved[4]).not.toStrictEqual(views[4])
	})
})

describe('viewWeightBytes', () => {
	it('views the four weight arrays and nothing else', () => {
		const weights = {
			matrix: Float32Array.of(1, 2),
			bias: Float32Array.of(3),
			mean: Float32Array.of(4, 5),
			scale: Float32Array.of(6, 7),
		}
		const views = viewWeightBytes(weights)
		const moved = viewWeightBytes({ ...weights, scale: Float32Array.of(6, 8) })
		expect(views).toStrictEqual(viewHeadBytes(weights, { temperature: 1, bias: [0] }).slice(0, 4))
		expect(moved.slice(0, 3)).toStrictEqual(views.slice(0, 3))
		expect(moved[3]).not.toStrictEqual(views[3])
	})
})

describe('createInertHost', () => {
	it('reports its size and records each call, a start with its setup', async () => {
		const recorder = createRecorder<readonly [string, unknown]>()
		const host = createInertHost(3, recorder.handler)
		const setup = { control: new SharedArrayBuffer(4) }
		await host.start({ source: 'function serveThread() {}' }, setup)
		host.wait(new Int32Array(setup.control), 0, 0, 1)
		await host.destroy()
		expect(host.size).toBe(3)
		expect(recorder.calls).toStrictEqual([
			['start', setup],
			['wait', undefined],
			['destroy', undefined],
		])
	})
})

describe('extractCode', () => {
	it('reads the code of a learn refusal, and nothing from any other outcome', async () => {
		const refusal = new InferError('Refused.', { code: 'THREAD' })
		const refused = await captureProduction(() => Promise.reject(refusal))
		const plain = await captureProduction(() => Promise.reject(new Error('plain')))
		const kept = await captureProduction(() => Promise.resolve(7))
		const codes = [refused, plain, kept].map((outcome) => extractCode(outcome))
		expect(codes).toStrictEqual(['THREAD', undefined, undefined])
	})
})

describe('readSharedBuffer', () => {
	it('reads a shared buffer member and throws on any other value', () => {
		const control = new SharedArrayBuffer(8)
		expect(readSharedBuffer({ control }, 'control')).toBe(control)
		expect(() => readSharedBuffer({ control: new ArrayBuffer(8) }, 'control')).toThrow(/control/)
		expect(() => readSharedBuffer(undefined, 'control')).toThrow(/SharedArrayBuffer/)
	})
})

describe('buildFitContext', () => {
	it('draws seeded features of the case width and labels each row by its index', () => {
		const fitterCase = { rows: 5, columns: 3, classes: 2, folds: 3, seed: 41 }
		const context = buildFitContext(fitterCase)
		const values = context.features.flatMap((feature) => Array.from(feature))
		expect(context.features.map((feature) => feature.length)).toStrictEqual([3, 3, 3, 3, 3])
		expect(context.labels).toStrictEqual([0, 1, 0, 1, 0])
		expect(context.classes).toBe(2)
		expect(values.every((value) => Math.abs(value) <= 2)).toBe(true)
		const reseeded = buildFitContext({ ...fitterCase, seed: 42 })
		expect(buildFitContext(fitterCase)).toStrictEqual(context)
		expect(reseeded.features).not.toStrictEqual(context.features)
	})
})

describe('buildFoldJobs', () => {
	it('leaves out one residue class of rows per fold, penalty by penalty', () => {
		expect(buildFoldJobs(5, 2, [0, 1])).toStrictEqual([
			{ rows: [1, 3], penalty: 0 },
			{ rows: [0, 2, 4], penalty: 0 },
			{ rows: [1, 3], penalty: 1 },
			{ rows: [0, 2, 4], penalty: 1 },
		])
	})
})

describe('TOPIC_ROWS', () => {
	it("holds the guide's rows by category", () => {
		const counts = ['refund', 'chatter', 'fact'].map(
			(label) => TOPIC_ROWS.filter((row) => row.label === label).length,
		)
		expect(counts).toStrictEqual([6, 5, 5])
		expect(TOPIC_ROWS[0]).toStrictEqual({ state: 'user: refund me', label: 'refund' })
	})
})

describe('buildJudgment', () => {
	it('records an answer, or a refusal of every candidate, under the default or the named model', () => {
		const answered = buildJudgment({
			id: 'refund',
			question: REFUND_QUESTION,
			state: 'user: refund me',
			answer: { form: 'noul', noul: 0.9 },
		})
		const refused = buildJudgment({
			id: 'severity',
			question: SEVERITY_QUESTION,
			state: 'user: cannot log in',
			model: 'reviewer',
		})
		expect(answered).toStrictEqual({
			id: 'refund',
			question: REFUND_QUESTION,
			answer: { form: 'noul', noul: 0.9 },
			model: JUDGE_MODEL,
			sources: ['message-1'],
			state: 'user: refund me',
			time: 0,
		})
		expect(refused.refusal).toStrictEqual({ missing: ['0', '1', '2'] })
		expect(refused.answer).toBeUndefined()
		expect(refused.model).toBe('reviewer')
	})

	it("builds every case into a record agent's guard admits, each answer tied to its question", () => {
		const records = JUDGMENT_CASES.map((judgmentCase) => buildJudgment(judgmentCase))
		const answers = records.flatMap((record) =>
			record.answer === undefined ? [] : [scanJudgmentTies(record.question, record.answer)],
		)
		expect(records.every((record) => isJudgment(record))).toBe(true)
		expect(answers.every((faults) => faults.length === 0)).toBe(true)
		expect(records.filter((record) => record.refusal !== undefined)).toHaveLength(2)
	})
})

describe('reverseFitColumns', () => {
	it('reverses each row and each output weights, keeping each bias last', () => {
		const features = [Float32Array.of(1, 2, 3)]
		const fixture = {
			features,
			matrix: buildUnitMatrix(features, 3),
			model: Float64Array.of(1, 2, 3, 9, 4, 5, 6, 8),
			errors: Float64Array.of(0.5, -0.5),
			outputs: 2,
		}
		const reversed = reverseFitColumns(fixture)
		expect(Array.from(reversed.matrix.values)).toStrictEqual([3, 2, 1])
		expect(Array.from(reversed.model)).toStrictEqual([3, 2, 1, 9, 6, 5, 4, 8])
		expect(reversed.errors).toBe(fixture.errors)
		expect(Array.from(reverseFitColumns(reversed).model)).toStrictEqual(Array.from(fixture.model))
	})
})

describe('reverseFitRows', () => {
	it('reverses the rows and each output run of errors, keeping the model', () => {
		const features = [Float32Array.of(1), Float32Array.of(2), Float32Array.of(3)]
		const fixture = {
			features,
			matrix: buildUnitMatrix(features, 1),
			model: Float64Array.of(1, 0, 2, 0),
			errors: Float64Array.of(1, 2, 3, 4, 5, 6),
			outputs: 2,
		}
		const reversed = reverseFitRows(fixture)
		expect(Array.from(reversed.matrix.values)).toStrictEqual([3, 2, 1])
		expect(Array.from(reversed.errors)).toStrictEqual([3, 2, 1, 6, 5, 4])
		expect(reversed.model).toBe(fixture.model)
	})
})

describe('computeBaselineProbabilities', () => {
	const matrix = buildUnitMatrix([Float32Array.of(1), Float32Array.of(-2)], 1)

	it('reads a logistic output per row and a softmax per row', () => {
		const logistic = computeBaselineProbabilities(Float64Array.of(1, 0.5), matrix, 1)
		const softmax = computeBaselineProbabilities(Float64Array.of(1, 0, -1, 0, 0, 0), matrix, 3)
		const total = Math.exp(1) + Math.exp(-1) + 1
		expect(logistic[0]).toBeCloseTo(1 / (1 + Math.exp(-1.5)), 12)
		expect(logistic[1]).toBeCloseTo(1 / (1 + Math.exp(1.5)), 12)
		expect(softmax[0]).toBeCloseTo(Math.exp(1) / total, 12)
		expect(softmax[2]).toBeCloseTo(1 / total, 12)
	})
})

describe('computeBaselineGradient', () => {
	it('reads a hand-computed gradient that leaves the bias unpenalized', () => {
		const matrix = buildUnitMatrix([Float32Array.of(1), Float32Array.of(3)], 1)
		const errors = Float64Array.of(-0.25, 0.25)
		const gradient = computeBaselineGradient(errors, matrix, 1, Float64Array.of(2, 5), 0.1)
		expect(gradient[0]).toBeCloseTo(0.7, 12)
		expect(gradient[1]).toBe(0)
	})
})

describe('stepBaselineAdam', () => {
	it('moves each parameter by the rate against its gradient on the first step', () => {
		const state = {
			model: new Float64Array(2),
			first: new Float64Array(2),
			second: new Float64Array(2),
		}
		const next = stepBaselineAdam(state, Float64Array.of(2, -3), 1, FIT_RATE)
		expect(next.model[0]).toBeCloseTo(-0.01, 8)
		expect(next.model[1]).toBeCloseTo(0.01, 8)
		expect(Array.from(next.first)).toStrictEqual([0.1 * 2, 0.1 * -3])
		expect(next.second[1]).toBeCloseTo(0.001 * 9, 15)
	})
})

describe('fitBaselineHead', () => {
	it('fits a logistic head that ranks the first label above the second, with the other row zero', () => {
		const rows = [2, 1.8, 0, 0.2].map((value) => Float32Array.of(value))
		const head = fitBaselineHead(rows, [0, 0, 1, 1], 2, 0.1)
		expect(head.matrix[0]).toBeGreaterThan(0)
		expect([head.matrix[1], head.bias[1]]).toStrictEqual([0, 0])
		expect(head.mean[0]).toBeCloseTo(1, 6)
		expect(head.scale[0]).toBeCloseTo(Math.sqrt((1 + 0.64 + 1 + 0.64) / 4), 6)
	})
})

describe('iterateChunks', () => {
	it('yields each chunk and reports each one the consumer moved past', async () => {
		const recorder = createRecorder<readonly [number]>()
		const seen: string[] = []
		for await (const chunk of iterateChunks(['a', 'b'], recorder.handler)) seen.push(chunk)
		expect(seen).toStrictEqual(['a', 'b'])
		expect(recorder.calls).toStrictEqual([[0], [1]])
	})
})

describe('buildTinyBase', () => {
	it('builds a base whose metadata reads the tiny architecture and which a backbone loads', async () => {
		const bytes = buildTinyBase()
		expect(readArchitecture(readGGUFHeader(bytes).metadata)).toStrictEqual(TINY_ARCHITECTURE)
		const backbone = await createBackbone(new MemorySource(bytes), {
			executor: createSerialExecutor(),
		})
		try {
			const feature = await backbone.embed(backbone.tokenizer.encode('user: hello'), 2)
			expect(feature.length).toBe(TINY_ARCHITECTURE.dimension)
			expect(feature.every((value) => Number.isFinite(value))).toBe(true)
		} finally {
			await backbone.destroy()
		}
	})

	it('builds a hybrid base of a delta block then an attention block, whose features differ by depth', async () => {
		const bytes = buildTinyBase(TINY_HYBRID_ARCHITECTURE)
		const architecture = readArchitecture(readGGUFHeader(bytes).metadata)
		expect(architecture).toStrictEqual(TINY_HYBRID_ARCHITECTURE)
		expect(computeMixers(architecture)).toStrictEqual(['delta', 'attention'])
		const backbone = await createBackbone(new MemorySource(bytes), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const tokens = backbone.tokenizer.encode('user: hello')
			const features = [await backbone.embed(tokens, 1), await backbone.embed(tokens, 2)]
			const values = features.flatMap((feature) => Array.from(feature))
			expect(features.map((feature) => feature.length)).toStrictEqual([16, 16])
			expect(values.every((value) => Number.isFinite(value))).toBe(true)
			expect(viewBytes(features[0] ?? new Float32Array(0))).not.toStrictEqual(
				viewBytes(features[1] ?? new Float32Array(0)),
			)
		} finally {
			await backbone.destroy()
		}
	})

	it('builds sample adapters, safetensors bases, Q8_0 GGUF bases, and collects async byte streams', async () => {
		const llamaAdapter = buildSampleAdapter(TINY_ARCHITECTURE)
		const qwen4bAdapter = buildSampleAdapter(QWEN35_4B_SAMPLE_ARCHITECTURE)
		expect(llamaAdapter.pairs).toHaveLength(14)
		expect(qwen4bAdapter.pairs).toHaveLength(15)
		expect(TINY_QWEN35_EQUAL_ARCHITECTURE.delta?.keys).toBe(
			TINY_QWEN35_EQUAL_ARCHITECTURE.delta?.values,
		)
		const safetensors = buildSampleSafetensorsBase(TINY_ARCHITECTURE, 'BF16')
		expect(safetensors.byteLength).toBeGreaterThan(8)
		const q80 = buildQ80TinyBase(TINY_Q80_ARCHITECTURE)
		const header = readGGUFHeader(q80)
		expect(header.tensors.some((tensor) => tensor.format === 'Q8_0')).toBe(true)
		expect(encodeQ80GGUF(new Float32Array(32)).byteLength).toBe(34)
		const joined = await collectAsyncBytes(iterateChunks([Uint8Array.of(1, 2), Uint8Array.of(3)]))
		expect(joined).toStrictEqual(Uint8Array.of(1, 2, 3))

		const hf = buildSampleLlamaHFCheckpoint({ ...TINY_ARCHITECTURE, layers: 1 })
		const imported = importBase(hf.weights, hf.tokenizer, hf.config)
		expect(readArchitecture(readGGUFHeader(imported).metadata)).toStrictEqual(hf.architecture)

		const virtualGguf = buildVirtualStreamingGGUFSource(TINY_ARCHITECTURE, 16)
		expect(
			(await readGGUF(virtualGguf)).tensors.some(
				(tensor) => tensor.name === 'untargeted.bulk.weight',
			),
		).toBe(true)
		const virtualSt = buildVirtualStreamingSafetensorsSource(TINY_ARCHITECTURE, 16)
		expect(
			(await readSafetensorsHeader(virtualSt)).tensors.some(
				(tensor) => tensor.name === 'model.embed_tokens.weight',
			),
		).toBe(true)

		const sample = buildSampleCheckpoint({ mode: 'adapter', fold: 1, step: 2 })
		expect(isCheckpoint(sample)).toBe(true)
		const memoryStore = new Map<string, Uint8Array<ArrayBuffer>>()
		const storeCase = await runCheckpointStoreMatrixCase(
			'file',
			() => ({
				store: {
					async save(entry) {
						memoryStore.set(entry.id, entry.bytes)
					},
					async load(id) {
						const found = memoryStore.get(id)
						return found === undefined ? undefined : { id, bytes: found }
					},
					async has(id) {
						return memoryStore.has(id)
					},
					async list() {
						return [...memoryStore.keys()].toSorted()
					},
					async remove(id) {
						memoryStore.delete(id)
					},
					async clear() {
						memoryStore.clear()
					},
				},
				cleanup: () => {
					memoryStore.clear()
				},
			}),
			{ from: 'absent', event: 'save', identifier: 'valid', signal: 'active' },
		)
		expect(storeCase.observed).toStrictEqual({ to: 'stored', outcome: 'saved' })
		expect(cloneProvenanceCaseWithObserved(storeCase, 'outcome', 'ABORT').observed.outcome).toBe(
			'ABORT',
		)
		expect(typeof collectCheckpointStoreMatrixCases).toBe('function')
	})
})

describe('wrapBackbonePrefixes and wrapRecordingByteSource', () => {
	it('delegates and records prefix calls and byte reads cleanly', async () => {
		const realBackbone = await createBackbone(new MemorySource(buildTinyBase()), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const prefixCalls = createRecorder<readonly [number, number | undefined]>()
			const embedCalls = createRecorder<readonly [number]>()
			const wrapped = wrapBackbonePrefixes(realBackbone, {
				mode: 'delegate',
				onEmbed: embedCalls.handler,
				onPrefixes: prefixCalls.handler,
			})
			const omitted = wrapBackbonePrefixes(realBackbone, { mode: 'omit' })
			const tokens = realBackbone.tokenizer.encode('ab')
			const packed = await wrapped.prefixes?.(tokens, { depth: 2 })
			expect(packed?.length).toBe(2 * realBackbone.architecture.dimension)
			expect(prefixCalls.calls).toStrictEqual([[2, 2]])
			expect(omitted.prefixes).toBeUndefined()
			const embedded = await wrapped.embed(tokens, 2)
			expect(embedded.length).toBe(realBackbone.architecture.dimension)
			expect(embedCalls.calls).toStrictEqual([[2]])
		} finally {
			await realBackbone.destroy()
		}
		const reads = createRecorder<readonly [number, number]>()
		const source = wrapRecordingByteSource(
			new MemorySource(Uint8Array.of(10, 20, 30, 40)),
			reads.handler,
		)
		const slice = await source.read(1, 2)
		expect(Array.from(slice)).toStrictEqual([20, 30])
		expect(reads.calls).toStrictEqual([[2, 1]])
	})
})

describe('createFailingCheckpointStore', () => {
	it('rejects every save call while delegating load and clear to the backing store', async () => {
		const store = createFailingCheckpointStore()
		const failed = await captureProduction(() =>
			store.save({ id: 'ckpt-1', bytes: Uint8Array.of(1, 2, 3) }),
		)
		expect(failed.status).toBe('rejected')
		expect(await store.load('ckpt-1')).toBeUndefined()
		await store.clear()
	})
})

describe('createQuotaCheckpointStore', () => {
	it('rejects every save with a QuotaExceededError and leaves the wrapped entries unchanged', async () => {
		const memory = createMemoryCheckpointStore()
		await memory.save({ id: 'ckpt-1', bytes: Uint8Array.of(1, 2, 3) })
		const store = createQuotaCheckpointStore(memory)
		const failed = await captureProduction(() =>
			store.save({ id: 'ckpt-1', bytes: Uint8Array.of(4) }),
		)
		expect(failed).toMatchObject({ status: 'rejected', reason: { name: 'QuotaExceededError' } })
		expect((await store.load('ckpt-1'))?.bytes).toStrictEqual(Uint8Array.of(1, 2, 3))
	})
})

describe('wrapFailingExportBackward', () => {
	it('rejects export while forwarding configure, zero, and destroy to the inner backward engine', async () => {
		const handle = await createKernelBackwardHandle(buildTinyBase())
		const wrapped = wrapFailingExportBackward(handle.backward)
		try {
			await wrapped.configure({ mode: 'adapter', adapter: { rank: 2, alpha: 4 } })
			await wrapped.zero()
			const failed = await captureProduction(() => wrapped.export())
			expect(failed.status).toBe('rejected')
		} finally {
			await wrapped.destroy()
		}
	})
})

describe('createSingleReadSection', () => {
	it('returns each section property once and throws on a second read of any key', () => {
		const section = createSingleReadSection()
		expect(section.blocks).toBe(1)
		expect(section.interval).toBe(2)
		expect(section.targets).toStrictEqual(['ffn_down'])
		expect(section.layers).toStrictEqual([0])
		expect(section.norms).toBe(false)
		expect(section.format).toBe('BF16')
		expect(section.stochastic).toBe(true)
		expect(section.seed).toBe(7)
		expect(() => section.blocks).toThrow('blocks read more than once')
		expect(() => section.interval).toThrow('interval read more than once')
		expect(() => section.targets).toThrow('targets read more than once')
		expect(() => section.layers).toThrow('layers read more than once')
		expect(() => section.norms).toThrow('norms read more than once')
		expect(() => section.format).toThrow('format read more than once')
		expect(() => section.stochastic).toThrow('stochastic read more than once')
		expect(() => section.seed).toThrow('seed read more than once')
	})
})

describe('THROWING_TO_STRING_VALUE', () => {
	it('throws when coerced with String', () => {
		expect(() => String(THROWING_TO_STRING_VALUE)).toThrow('boom')
	})
})

describe('createThrowingIterableArray', () => {
	it('throws the configured message when spread or iterated', () => {
		const values = createThrowingIterableArray([1], 'iter throw')
		expect(Array.isArray(values)).toBe(true)
		expect(() => [...values]).toThrow('iter throw')
	})
})

describe('buildOptionsWithRawSection', () => {
	it('clones FinetunerOptions with raw section without mutating base', async () => {
		const handle = await createKernelBackwardHandle(buildTinyBase())
		try {
			const base = {
				mode: 'section' as const,
				backward: handle.backward,
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
				rows: buildFinetuneRows(2),
			}
			const updated = buildOptionsWithRawSection(base, 'raw-section')
			expect(updated).not.toBe(base)
			expect('section' in base).toBe(false)
			expect(updated.section).toBe('raw-section')
		} finally {
			await handle.destroy()
		}
	})
})

describe('buildSectionFinetunerOptions', () => {
	it('builds section-mode options from a handle, rows, and section settings', async () => {
		const handle = await createKernelBackwardHandle(buildTinyBase())
		try {
			const rows = buildFinetuneRows(2)
			const options = buildSectionFinetunerOptions(handle, rows, {
				blocks: 1,
				interval: 2,
				targets: ['ffn_down'],
				format: 'BF16',
			})
			expect(options.mode).toBe('section')
			expect(options.backward).toBe(handle.backward)
			expect(options.rows).toBe(rows)
			expect(options.section?.format).toBe('BF16')
		} finally {
			await handle.destroy()
		}
	})
})

describe('createControlledThreadHost', () => {
	it('holds start open until released and writes ready and idle atomics slots', async () => {
		const controlled = createControlledThreadHost(2)
		const control = new SharedArrayBuffer(32)
		const pending = controlled.host.start({ source: 'function serveThread() {}' }, { control })
		controlled.markReady()
		controlled.markIdle()
		controlled.releaseStart()
		await pending
		await controlled.host.destroy()
		const view = new Int32Array(control)
		expect(controlled.calls).toStrictEqual(['start', 'destroy'])
		expect(Array.from(view.subarray(0, 6))).toContain(2)
	})
})

describe('createGatedCheckpointStore', () => {
	it('signals save entry and pauses persistence until released', async () => {
		const memory = createMemoryCheckpointStore()
		const gated = createGatedCheckpointStore(memory)
		const pending = gated.store.save({ id: 'step-1', bytes: Uint8Array.of(1, 2) })
		await gated.entered
		expect(await memory.has('step-1')).toBe(false)
		gated.release()
		await pending
		expect(await memory.has('step-1')).toBe(true)
	})
})

describe('buildStaticEmbeddingGGUF', () => {
	it('creates readable F32 and BF16 synthetic embedding GGUF fixtures', async () => {
		for (const format of ['F32', 'BF16'] as const) {
			const header = await readGGUF(new MemorySource(buildStaticEmbeddingGGUF(format)))
			expect(header.tensors[0]?.name).toBe('token_embd.weight')
			expect(header.tensors[0]?.format).toBe(format)
		}
	})
})
