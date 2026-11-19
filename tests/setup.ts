import type { JudgeQuestion } from '@orkestrel/agent'
import type { Architecture, BackboneInterface, Digest, GGUFValue } from '@orkestrel/learn'
import type { FeatureMatrix, TrainerRow } from '@src/core'
import {
	buildByteTable,
	buildGGUF,
	computeElements,
	computeLlamaDimensions,
	GGUF_ALIGNMENT,
	GGUF_KEYS,
	LearnError,
} from '@orkestrel/learn'

/** Pairs a training row with the feature a table backbone returns for its state. */
export interface FeatureRow {
	/** Holds the row. */
	readonly row: TrainerRow
	/** Holds the row's feature. */
	readonly feature: Float32Array
}

/** Configures a table backbone. */
export interface TableBackboneOptions {
	/** Holds the backbone's layer count. Default: 4. */
	readonly layers?: number
	/** Holds the most tokens one embedding admits. Default: 128. */
	readonly limit?: number
	/** Receives each embedded state, before its feature returns. */
	readonly record?: (state: string) => void
}

/** Holds the base digest a table backbone reports. */
export const TABLE_DIGEST: Digest = 'ab'.repeat(32)

/**
 * Holds the tiny decoder the round-trip proofs load: 8 wide, 2 blocks, 2 query heads of 4 lanes over
 * 1 key-value head, a width of 12, and the 256 byte tokens.
 */
export const TINY_ARCHITECTURE: Architecture = Object.freeze({
	dimension: 8,
	layers: 2,
	queries: 2,
	groups: 1,
	width: 12,
	vocabulary: 256,
	theta: 10_000,
	epsilon: Math.fround(1e-5),
})

/** Lists the GGUF suffixes of one decoder block's tensors, in file order. */
export const BLOCK_SUFFIXES: readonly string[] = Object.freeze([
	'attn_norm.weight',
	'attn_q.weight',
	'attn_k.weight',
	'attn_v.weight',
	'attn_output.weight',
	'ffn_norm.weight',
	'ffn_gate.weight',
	'ffn_up.weight',
	'ffn_down.weight',
])

/** Holds a three-way choice over the cluster labels. */
export const CHOICE_QUESTION: JudgeQuestion = Object.freeze({
	form: 'choice',
	instructions: 'Which cluster holds this state?',
	criteria: { alpha: null, beta: null, gamma: null },
})

/** Holds a two-way choice over the first two cluster labels. */
export const PAIR_QUESTION: JudgeQuestion = Object.freeze({
	form: 'choice',
	instructions: 'Which of two clusters holds this state?',
	criteria: { alpha: null, beta: null },
})

/** Holds the noul a rare-class head answers. */
export const NOUL_QUESTION: JudgeQuestion = Object.freeze({
	form: 'noul',
	instructions: 'Does this message correct something said earlier?',
})

/**
 * Creates a backbone over a table of features keyed by state, as an inert boundary stub of learn's
 * backbone: its tokenizer maps each character to its code point, and `embed` returns a copy of the
 * feature of the state the tokens spell.
 *
 * @param entries - Each state and its feature, all of one width
 * @param options - The layer count, the limit, and the embed recorder
 * @returns The backbone
 */
export function createTableBackbone(
	entries: ReadonlyArray<readonly [state: string, feature: Float32Array]>,
	options: TableBackboneOptions = {},
): BackboneInterface {
	const table = new Map(entries)
	const dimension = entries[0]?.[1].length ?? 1
	return {
		architecture: { ...TINY_ARCHITECTURE, dimension, layers: options.layers ?? 4 },
		digest: TABLE_DIGEST,
		tokenizer: {
			encode(text: string): readonly number[] {
				return Array.from(text, (character) => character.codePointAt(0) ?? 0)
			},
			decode(tokens: readonly number[]): string {
				return String.fromCodePoint(...tokens)
			},
		},
		strict: false,
		limit: options.limit ?? 128,
		async embed(tokens: readonly number[]): Promise<Float32Array> {
			const state = String.fromCodePoint(...tokens)
			options.record?.(state)
			const feature = table.get(state)
			if (feature === undefined) {
				throw new LearnError(`The table holds no feature for ${JSON.stringify(state)}.`, {
					code: 'ARGUMENT',
				})
			}
			return Float32Array.from(feature)
		},
		async destroy(): Promise<void> {},
	}
}

/**
 * Builds labelled rows in separable clusters: cluster `k`'s features sit at 2 on column `k` modulo
 * the width, and every value carries a fixed jitter of at most `spread`, so no two rows share a
 * feature.
 *
 * @param clusters - Each cluster's label and row count, in order
 * @param width - The feature width
 * @param spread - The largest jitter
 * @returns The rows, cluster by cluster
 */
export function buildClusterRows(
	clusters: ReadonlyArray<readonly [label: string, count: number]>,
	width: number,
	spread: number,
): readonly FeatureRow[] {
	return clusters.flatMap(([label, count], cluster) =>
		Array.from({ length: count }, (_slot, index) => ({
			row: { state: `${label} ${index}`, label },
			feature: Float32Array.from(
				{ length: width },
				(_, column) =>
					(column === cluster % width ? 2 : 0) +
					spread * Math.sin(1 + (cluster * 31 + index) * 12.9898 + column * 78.233),
			),
		})),
	)
}

/**
 * Builds labelled rows that all share one feature, so no fit can separate them.
 *
 * @param clusters - Each label and row count, in order
 * @param width - The feature width
 * @returns The rows, label by label
 */
export function buildFlatRows(
	clusters: ReadonlyArray<readonly [label: string, count: number]>,
	width: number,
): readonly FeatureRow[] {
	return clusters.flatMap(([label, count]) =>
		Array.from({ length: count }, (_, index) => ({
			row: { state: `${label} ${index}`, label },
			feature: Float32Array.from({ length: width }, () => 1),
		})),
	)
}

/**
 * Lists the table entries of feature rows.
 *
 * @param rows - The feature rows
 * @returns Each row's state and feature
 */
export function listTableEntries(
	rows: readonly FeatureRow[],
): ReadonlyArray<readonly [string, Float32Array]> {
	return rows.map((entry) => [entry.row.state, entry.feature])
}

/**
 * Computes the column means of feature rows by sum then division, a second mechanism beside the
 * trainer's standardization.
 *
 * @param rows - The feature rows
 * @returns Each column's mean
 */
export function computeColumnMeans(rows: readonly Float32Array[]): readonly number[] {
	const width = rows[0]?.length ?? 0
	return Array.from(
		{ length: width },
		(_, column) => rows.reduce((sum, row) => sum + (row[column] ?? 0), 0) / rows.length,
	)
}

/**
 * Computes the mean weighted cross-entropy of a model over standardized rows plus half the L2
 * strength times the squared weights, biases excluded, written from the definitions as a second
 * mechanism beside the trainer's gradient.
 *
 * @param model - The parameters, per output the column weights then the bias
 * @param matrix - The standardized rows
 * @param labels - Each row's label index
 * @param weights - Each row's class weight
 * @param outputs - 1 for a logistic model of label 0, or the label count for a softmax
 * @param penalty - The L2 strength
 * @returns The loss
 */
export function computeWeightedLoss(
	model: Float64Array,
	matrix: FeatureMatrix,
	labels: readonly number[],
	weights: Float64Array,
	outputs: number,
	penalty: number,
): number {
	const stride = matrix.columns + 1
	const losses = labels.map((label, row) => {
		const logits = Array.from({ length: outputs }, (_, output) =>
			Array.from(matrix.values.subarray(row * matrix.columns, (row + 1) * matrix.columns)).reduce(
				(sum, value, column) => sum + (model[output * stride + column] ?? 0) * value,
				model[output * stride + matrix.columns] ?? 0,
			),
		)
		const [first = 0] = logits
		const probability = 1 / (1 + Math.exp(-first))
		const total = logits.reduce((sum, logit) => sum + Math.exp(logit), 0)
		const logistic = -Math.log(label === 0 ? probability : 1 - probability)
		const softmax = Math.log(total) - (logits[label] ?? 0)
		return (weights[row] ?? 0) * (outputs === 1 ? logistic : softmax)
	})
	const squares = Array.from(model).reduce(
		(sum, value, index) => (index % stride === matrix.columns ? sum : sum + value * value),
		0,
	)
	return losses.reduce((sum, loss) => sum + loss, 0) / labels.length + (penalty / 2) * squares
}

/**
 * Computes the calibration objective from its definition: the mean negative log likelihood under
 * `softmax(logit / exp(parameters[0]) + bias)`, with label 0's bias at 0, plus the prior.
 *
 * @param parameters - The log temperature, then each bias after label 0's
 * @param logits - The rows' logits, row by row
 * @param labels - Each row's label index
 * @param classes - The number of labels
 * @param prior - The prior's weight
 * @returns The objective
 */
export function computeCalibrationLoss(
	parameters: Float64Array,
	logits: Float64Array,
	labels: readonly number[],
	classes: number,
	prior: number,
): number {
	const temperature = Math.exp(parameters[0] ?? 0)
	const losses = labels.map((label, row) => {
		const scaled = Array.from(
			logits.subarray(row * classes, (row + 1) * classes),
			(logit, index) => logit / temperature + (index === 0 ? 0 : (parameters[index] ?? 0)),
		)
		return Math.log(scaled.reduce((sum, value) => sum + Math.exp(value), 0)) - (scaled[label] ?? 0)
	})
	const squares = Array.from(parameters).reduce((sum, value) => sum + value * value, 0)
	return (
		losses.reduce((sum, loss) => sum + loss, 0) / labels.length +
		(prior / (2 * labels.length)) * squares
	)
}

/**
 * Yields text chunks in order, calling `after` with each chunk's index once the consumer asks for
 * the next one.
 *
 * @param chunks - The chunks
 * @param after - Receives each consumed chunk's index
 * @returns The chunks, as an async iterable
 */
export async function* iterateChunks(
	chunks: readonly string[],
	after?: (index: number) => void,
): AsyncGenerator<string> {
	for (const [index, chunk] of chunks.entries()) {
		yield chunk
		after?.(index)
	}
}

/**
 * Builds the tiny decoder's GGUF base with learn's `buildGGUF`: F32 tensors of fixed sine values,
 * norm gains near 1, and a byte-level tokenizer with no merges.
 *
 * @returns The base file's bytes
 */
export function buildTinyBase(): Uint8Array<ArrayBuffer> {
	const names: ReadonlyArray<readonly [name: string, suffix: string]> = [
		['token_embd.weight', 'token_embd.weight'],
		...Array.from({ length: TINY_ARCHITECTURE.layers }, (_, layer) =>
			BLOCK_SUFFIXES.map((suffix): readonly [string, string] => [`blk.${layer}.${suffix}`, suffix]),
		).flat(),
		['output_norm.weight', 'output_norm.weight'],
	]
	const tensors = names.map(([name, suffix]) => ({
		name,
		suffix,
		dimensions: computeLlamaDimensions(suffix, TINY_ARCHITECTURE),
	}))
	const sizes = tensors.map((tensor) => computeElements(tensor.dimensions))
	const values = Float32Array.from(
		tensors.flatMap((tensor, index) =>
			Array.from({ length: sizes[index] ?? 0 }, (_, element) =>
				tensor.suffix.endsWith('norm.weight')
					? 1 + 0.1 * Math.sin(element + index)
					: 0.5 * Math.sin(element * 1.7 + index * 3.1),
			),
		),
	)
	const metadata = new Map<string, GGUFValue>([
		[GGUF_KEYS.architecture, { encoding: 'string', value: 'llama' }],
		[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
		[GGUF_KEYS.dimension, { encoding: 'uint32', value: TINY_ARCHITECTURE.dimension }],
		[GGUF_KEYS.layers, { encoding: 'uint32', value: TINY_ARCHITECTURE.layers }],
		[GGUF_KEYS.queries, { encoding: 'uint32', value: TINY_ARCHITECTURE.queries }],
		[GGUF_KEYS.groups, { encoding: 'uint32', value: TINY_ARCHITECTURE.groups }],
		[GGUF_KEYS.width, { encoding: 'uint32', value: TINY_ARCHITECTURE.width }],
		[GGUF_KEYS.theta, { encoding: 'float32', value: TINY_ARCHITECTURE.theta }],
		[GGUF_KEYS.epsilon, { encoding: 'float32', value: TINY_ARCHITECTURE.epsilon }],
		[GGUF_KEYS.model, { encoding: 'string', value: 'gpt2' }],
		[GGUF_KEYS.pre, { encoding: 'string', value: 'gpt-2' }],
		[GGUF_KEYS.tokens, { encoding: 'array', element: 'string', value: buildByteTable() }],
		[GGUF_KEYS.merges, { encoding: 'array', element: 'string', value: [] }],
	])
	return buildGGUF(
		metadata,
		tensors.map((tensor, index) => ({
			name: tensor.name,
			dimensions: tensor.dimensions,
			format: 'F32',
			offset: 4 * sizes.slice(0, index).reduce((sum, size) => sum + size, 0),
		})),
		new Uint8Array(values.buffer),
	)
}
