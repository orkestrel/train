import {
	createBackbone,
	createSerialExecutor,
	isLearnError,
	MemorySource,
	readArchitecture,
	readGGUFHeader,
} from '@orkestrel/learn'
import { createRecorder } from '@orkestrel/test'
import { buildFeatureMatrix } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildClusterRows,
	buildFlatRows,
	buildTinyBase,
	computeCalibrationLoss,
	computeColumnMeans,
	computeWeightedLoss,
	createTableBackbone,
	iterateChunks,
	listTableEntries,
	TABLE_DIGEST,
	TINY_ARCHITECTURE,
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
		expect(isLearnError(error) && error.code === 'ARGUMENT').toBe(true)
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
		const backbone = await createBackbone(new MemorySource(bytes), createSerialExecutor())
		try {
			const feature = await backbone.embed(backbone.tokenizer.encode('user: hello'), 2)
			expect(feature.length).toBe(TINY_ARCHITECTURE.dimension)
			expect(feature.every((value) => Number.isFinite(value))).toBe(true)
		} finally {
			await backbone.destroy()
		}
	})
})
