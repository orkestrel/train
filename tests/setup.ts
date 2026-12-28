import type { JudgeAnswer, JudgeQuestion, Judgment, ScoreQuestion } from '@orkestrel/agent'
import type {
	AdapterInterface,
	AdapterOptions,
	AdapterPair,
	AdapterTarget,
	Architecture,
	ARCHITECTURE_KEYS,
	BackboneInterface,
	BackwardInterface,
	ByteSourceInterface,
	Calibration,
	Digest,
	ExecutorContext,
	GenerationResult,
	GGUFTensor,
	GGUFValue,
	HeadWeights,
	SafetensorsFormat,
	SectionEntry,
	SectionInterface,
	SectionOptions,
	SectionTarget,
	StepReading,
	ThreadHostInterface,
	ThreadSetup,
	TokenizerInterface,
	TokenSpan,
	WeightLayout,
} from '@orkestrel/infer'
import type { MatrixCase, MatrixSubject, MatrixValue } from '@orkestrel/test'
import type {
	AdamState,
	Checkpoint,
	CheckpointEntry,
	CheckpointMode,
	CheckpointStoreInterface,
	CheckpointTarget,
	FeatureMatrix,
	FinetuneRow,
	FinetunerOptions,
	FinetunerSectionOptions,
	FitJob,
	FitterContext,
	RowProvenance,
	SafetensorsWriteEntry,
	TrainerRow,
} from '@src/core'
import { collectQuestionKeys } from '@orkestrel/agent'
import { seededRandom } from '@orkestrel/contract'
import {
	Adapter,
	ADAPTER_TARGET_SPECS,
	ADAPTER_TARGETS,
	alignOffset,
	BLOCK_TENSORS,
	buildByteTable,
	buildGGUF,
	checkSignal,
	compileKernel,
	computeElements,
	computeMixers,
	computeTensorBytes,
	computeTensorDimensions,
	computeWeightLayout,
	createBackbone,
	createKernelBackward,
	createSerialExecutor,
	createTokenizer,
	digestBytes,
	encodeGGUFBigInts,
	encodeGGUFNumbers,
	encodeGGUFString,
	encodeGGUFTensor,
	encodeGGUFValue,
	GGUF_ALIGNMENT,
	GGUF_KEYS,
	GGUF_MAGIC,
	GGUF_VERSION,
	isInferError,
	joinBytes,
	InferError,
	MEMORY_PAGE,
	MemorySource,
	narrowHalf,
	readArchitecture,
	readGGUFHeader,
	readSafetensors,
	renderArchitectureKey,
	Section,
	UTF8_ENCODER,
	widenHalf,
	widenTensor,
	writeWeights,
} from '@orkestrel/infer'
import {
	captureProduction,
	collect,
	createRecorder,
	filterMatrixDistinct,
	requireValue,
} from '@orkestrel/test'
import {
	ADAM_EPSILON,
	ADAM_FIRST,
	ADAM_SECOND,
	buildCheckpointGGUF,
	buildFeatureMatrix,
	buildHeadWeights,
	buildSafetensors,
	calibrateAdapter,
	checkCheckpointId,
	computeClassWeights,
	computeErrors,
	computeLogistic,
	computeOutputs,
	computeStandard,
	encodeSafetensorsValues,
	Finetuner,
	FIT_RATE,
	FIT_SLOTS,
	FIT_STEPS,
	PEFT_BASE_LAYERS_PREFIX,
	PEFT_BASE_QWEN35_PREFIX,
	PEFT_TARGET_SPECS,
	readCheckpointGGUF,
} from '@src/core'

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

/** Sizes and seeds one fitter context. */
export interface FitterCase {
	/** Holds the row count. */
	readonly rows: number
	/** Holds the feature width. */
	readonly columns: number
	/** Holds the label count. */
	readonly classes: number
	/** Holds the fold count its jobs leave out, coprime to the label count. */
	readonly folds: number
	/** Holds the seed of the features. */
	readonly seed: number
}

/** Receives each call an inert host takes: its name and, for a start, the setup it was handed. */
export type InertHostHandler = (call: string, setup: ThreadSetup | undefined) => void

/** Sizes and seeds one fit fixture. */
export interface FitCase {
	/** Holds the row count. */
	readonly rows: number
	/** Holds the column count. */
	readonly columns: number
	/** Holds the output count. */
	readonly outputs: number
	/** Holds the seed of the fixture's values. */
	readonly seed: number
}

/** Holds the seeded inputs of the fit arithmetic. */
export interface FitFixture {
	/** Holds the feature rows the matrix holds unstandardized. */
	readonly features: readonly Float32Array[]
	/** Holds the feature rows under a mean of 0 and a scale of 1. */
	readonly matrix: FeatureMatrix
	/** Holds the parameters, per output the column weights then the bias. */
	readonly model: Float64Array
	/** Holds the errors, `outputs` runs of one value per row. */
	readonly errors: Float64Array
	/** Holds the output count. */
	readonly outputs: number
}

/**
 * Lists the fit fixtures the rewritten arithmetic is held byte-equal on: no row, no column, one row,
 * one column, one output, exact blocks of 4, and rows and columns that leave a remainder.
 */
export const FIT_CASES: readonly FitCase[] = Object.freeze([
	{ rows: 1, columns: 1, outputs: 1, seed: 1201 },
	{ rows: 1, columns: 6, outputs: 7, seed: 1202 },
	{ rows: 3, columns: 3, outputs: 1, seed: 1203 },
	{ rows: 4, columns: 8, outputs: 1, seed: 1204 },
	{ rows: 7, columns: 9, outputs: 3, seed: 1205 },
	{ rows: 13, columns: 6, outputs: 7, seed: 1206 },
	{ rows: 22, columns: 11, outputs: 1, seed: 1207 },
	{ rows: 0, columns: 5, outputs: 3, seed: 1208 },
	{ rows: 5, columns: 0, outputs: 3, seed: 1209 },
])

/**
 * Holds the fixture the reordering controls read: wide and tall enough that reversing the order of
 * a sum's terms moves the last bit of some sum.
 */
export const FIT_CONTROL_CASE: FitCase = Object.freeze({
	rows: 64,
	columns: 96,
	outputs: 1,
	seed: 1210,
})

/**
 * Lists the fitter contexts the threaded fit is held byte-equal on: a logistic fit, a softmax over 7
 * labels, and a softmax over 3, with rows and columns that leave a remainder past each block of 4.
 */
export const FITTER_CASES: readonly FitterCase[] = Object.freeze([
	{ rows: 23, columns: 9, classes: 2, folds: 3, seed: 1301 },
	{ rows: 30, columns: 6, classes: 7, folds: 3, seed: 1302 },
	{ rows: 17, columns: 4, classes: 3, folds: 4, seed: 1303 },
])

/**
 * Holds the context the completion-order control fits: tall enough that a job over every row runs far
 * longer than a job over a dozen.
 */
export const LONG_FITTER_CASE: FitterCase = Object.freeze({
	rows: 1200,
	columns: 48,
	classes: 2,
	folds: 3,
	seed: 1310,
})

/**
 * Holds the context the mid-batch abort proof fits: one job over every row takes 300 steps of about
 * 21.5 million multiply-adds, seconds on one worker, so an abort a few slices in lands while the job
 * runs.
 */
export const ABORT_FITTER_CASE: FitterCase = Object.freeze({
	rows: 2000,
	columns: 768,
	classes: 7,
	folds: 3,
	seed: 1320,
})

/** Lists the worker counts the threaded fit runs at: one, two, three, and seven workers. */
export const THREAD_SIZES: readonly number[] = Object.freeze([1, 2, 3, 7])

/** Lists the L2 strengths the fitter jobs run under: none, a weak one, and a strong one. */
export const FITTER_PENALTIES: readonly number[] = Object.freeze([0, 1e-4, 1])

/** Holds the noul over refunds the integration proofs fit a head for, as the guide's flagship does. */
export const REFUND_QUESTION: JudgeQuestion = Object.freeze({
	form: 'noul',
	instructions: 'Does the customer ask for money back?',
	criteria: { true: 'A refund is asked for.', false: 'No refund is asked for.' },
})

/** Holds the three-way choice over the guide's row categories. */
export const TOPIC_QUESTION: JudgeQuestion = Object.freeze({
	form: 'choice',
	instructions: 'What does the customer write about?',
	criteria: { refund: 'Money back.', chatter: 'Small talk.', fact: 'A fact about the order.' },
})

/** Holds the texts of the guide's flagship rows by category. */
export const TOPIC_TEXTS = Object.freeze({
	refund: ['refund me', 'money back', 'return it', 'pay me back', 'my refund', 'refund now'],
	chatter: ['hello', 'nice day', 'thanks', 'how are you', 'good night'],
	fact: ['it is blue', 'it is big', 'ships today', 'costs ten', 'size m'],
})

/** Holds the guide's flagship rows: 6 refunds, 5 chatter, and 5 facts, as `user:` states. */
export const TOPIC_ROWS: readonly TrainerRow[] = Object.freeze(
	Object.entries(TOPIC_TEXTS).flatMap(([label, states]) =>
		states.map((text) => ({ state: `user: ${text}`, label })),
	),
)

/** Holds the base digest a table backbone reports. */
export const TABLE_DIGEST: Digest = 'ab'.repeat(32)

/** Holds the text a table backbone refuses a prediction and a generation with. */
export const TABLE_REFUSAL =
	'The table backbone holds one feature per state and no output projection, so it predicts no logits and generates no tokens.'

/**
 * Holds the tiny decoder the round-trip proofs load: 8 wide, 2 blocks, 2 query heads of 4 lanes over
 * 1 key-value head, a width of 12, and the 256 byte tokens.
 */
export const TINY_ARCHITECTURE: Architecture = Object.freeze({
	family: 'llama',
	dimension: 8,
	layers: 2,
	queries: 2,
	groups: 1,
	head: 4,
	rotary: 4,
	width: 12,
	vocabulary: 256,
	theta: 10_000,
	epsilon: Math.fround(1e-5),
})

/**
 * Holds the tiny hybrid decoder the hybrid proofs load: 16 wide, a delta block of 1 key head and 2
 * value heads of 8 lanes then an attention block of 2 query heads of 8 lanes over 1 key-value head
 * with 4 of them rotating, a width of 32, and the 256 byte tokens.
 */
export const TINY_HYBRID_ARCHITECTURE: Architecture = Object.freeze({
	family: 'qwen35',
	dimension: 16,
	layers: 2,
	queries: 2,
	groups: 1,
	head: 8,
	rotary: 4,
	width: 32,
	vocabulary: 256,
	theta: 10_000,
	epsilon: Math.fround(1e-6),
	delta: Object.freeze({ interval: 2, keys: 1, values: 2, head: 8, taps: 4 }),
})

/** Describes one depth a hybrid proof fits a head at, by the SHA-256 digests Node reads there. */
export interface HybridHead {
	/** Holds the depth. */
	readonly depth: number
	/** Holds the digest of the strict features of `TOPIC_ROWS` at the depth, joined row by row. */
	readonly features: Digest
	/** Holds the digest of the head's matrix, bias, mean, and scale, joined in that order. */
	readonly weights: Digest
	/** Holds the digest of the head file. */
	readonly file: Digest
}

/**
 * Lists the depths the hybrid proofs fit a head at, one ending on the tiny hybrid base's delta block
 * and one on its attention block, with what a strict serial trainer reads in Node for
 * `TOPIC_QUESTION` over `TOPIC_ROWS` in 3 folds, 2 repeats, and the penalties 0.01 and 1.
 */
export const TINY_HYBRID_HEADS: readonly HybridHead[] = Object.freeze([
	{
		depth: 1,
		features: '9f29745f31eca72d900f190de534a55cd61ad2e4479a3d7faafdef90c9491ba9',
		weights: '786d0e3afcbf70122302999dda61738e864fda5ff1ffa53de6479e2dcfe28b7d',
		file: 'c1fce7cdd4946be7dd8b0838d390e2fac30254e5fc2300dcbb3604f49ce044a6',
	},
	{
		depth: 2,
		features: '031a233d9eb0257dd42a671cb2245782fbda117a5cf98f2cfced9090b1af404e',
		weights: '5d8fa42e4acc7dd7f330b9642790a61e9a0078e8dc6690d1cb2a2aa0856df9eb',
		file: '5c9f837acd1ebb747b029944d19096664bc190c26631ee6ec40ee912560bfd3d',
	},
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

/** Holds a three-level score over how severe a reported issue is. */
export const SEVERITY_QUESTION: JudgeQuestion = Object.freeze<ScoreQuestion>({
	form: 'score',
	instructions: 'How severe is the reported issue?',
	criteria: ['Cosmetic; no impact', 'Degraded, workaround exists', 'Blocking; no workaround'],
})

/** Holds the model a fixture judgment records when its case names none. */
export const JUDGE_MODEL = 'tev1:0.8b'

/** Describes one fixture judgment: its key, its question, its rendered state, and its answer. */
export interface JudgmentCase {
	/** Holds the caller's question key. */
	readonly id: string
	/** Holds the question the record answers. */
	readonly question: JudgeQuestion
	/** Holds the rendered state the judge read. */
	readonly state: string
	/** Holds the answer, or undefined for a refused question. */
	readonly answer?: JudgeAnswer
	/** Holds the recording model. Default: `JUDGE_MODEL`. */
	readonly model?: string
}

/**
 * Lists the recorded judgments the row collector reads, by question:
 *
 * - the refund noul: a `true` answer, a `false` answer under the question with its keys reordered, a
 *   refusal, a tie at 0.5, an answer under the question with its `true` criterion changed, and a
 *   reviewer's `true` answer;
 * - the topic choice: a `refund` answer, a `fact` answer under the question with its keys and its
 *   criteria reordered, and a tie between `refund` and `chatter`;
 * - the severity score: a level 2 answer, a level 0 answer, a tie between levels 1 and 2, and a
 *   refusal.
 */
export const JUDGMENT_CASES: readonly JudgmentCase[] = Object.freeze([
	{
		id: 'refund',
		question: REFUND_QUESTION,
		state: 'user: refund me',
		answer: { form: 'noul', noul: 0.9 },
	},
	{
		id: 'refund',
		question: {
			criteria: { false: 'No refund is asked for.', true: 'A refund is asked for.' },
			instructions: 'Does the customer ask for money back?',
			form: 'noul',
		},
		state: 'user: hello',
		answer: { form: 'noul', noul: 0.2 },
	},
	{ id: 'refund', question: REFUND_QUESTION, state: 'user: nice day' },
	{
		id: 'refund',
		question: REFUND_QUESTION,
		state: 'user: thanks',
		answer: { form: 'noul', noul: 0.5 },
	},
	{
		id: 'refund',
		question: {
			form: 'noul',
			instructions: 'Does the customer ask for money back?',
			criteria: { true: 'A refund or a credit is asked for.', false: 'No refund is asked for.' },
		},
		state: 'user: money back',
		answer: { form: 'noul', noul: 0.9 },
	},
	{
		id: 'refund',
		question: REFUND_QUESTION,
		state: 'user: return it',
		answer: { form: 'noul', noul: 0.95 },
		model: 'reviewer',
	},
	{
		id: 'topic',
		question: TOPIC_QUESTION,
		state: 'user: money back',
		answer: { form: 'choice', probabilities: { refund: 0.8, chatter: 0.1, fact: 0.1 } },
	},
	{
		id: 'topic',
		question: {
			criteria: { fact: 'A fact about the order.', refund: 'Money back.', chatter: 'Small talk.' },
			form: 'choice',
			instructions: 'What does the customer write about?',
		},
		state: 'user: it is blue',
		answer: { form: 'choice', probabilities: { fact: 0.7, refund: 0.2, chatter: 0.1 } },
	},
	{
		id: 'topic',
		question: TOPIC_QUESTION,
		state: 'user: hello',
		answer: { form: 'choice', probabilities: { refund: 0.4, chatter: 0.4, fact: 0.2 } },
	},
	{
		id: 'severity',
		question: SEVERITY_QUESTION,
		state: 'user: the site is down',
		answer: { form: 'score', probabilities: [0.1, 0.2, 0.7] },
	},
	{
		id: 'severity',
		question: SEVERITY_QUESTION,
		state: 'user: a typo on the page',
		answer: { form: 'score', probabilities: [0.6, 0.3, 0.1] },
	},
	{
		id: 'severity',
		question: SEVERITY_QUESTION,
		state: 'user: slow at times',
		answer: { form: 'score', probabilities: [0.1, 0.45, 0.45] },
	},
	{ id: 'severity', question: SEVERITY_QUESTION, state: 'user: cannot log in' },
])

/**
 * Builds a recorded judgment from a case, as a conversation's store holds one: the case's answer, or
 * a refusal listing every candidate key when the case has none, one source, and a storage time of 0.
 *
 * @param judgmentCase - The key, the question, the state, the answer, and the model
 * @returns The record
 */
export function buildJudgment(judgmentCase: JudgmentCase): Judgment {
	const { id, question, state, answer } = judgmentCase
	const base = {
		id,
		question,
		model: judgmentCase.model ?? JUDGE_MODEL,
		sources: ['message-1'],
		state,
		time: 0,
	}
	return answer === undefined
		? { ...base, refusal: { missing: collectQuestionKeys(question) } }
		: { ...base, answer }
}

/**
 * Creates a backbone over a table of features keyed by state, as an inert boundary stub of learn's
 * backbone: its tokenizer maps each character to its code point, names no end-of-generation token,
 * and gives each token its character's UTF-8 bytes, and `embed` returns a copy of the feature of the
 * state the tokens spell. The table holds no output projection, so `predict` rejects with the
 * `FORMAT` code and `TABLE_REFUSAL`, and `generate` throws that refusal when called.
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
			span: 4,
			ends: [],
			specials: new Set(),
			encode(text: string): readonly number[] {
				return Array.from(text, (character) => character.codePointAt(0) ?? 0)
			},
			decode(tokens: readonly number[]): string {
				return String.fromCodePoint(...tokens)
			},
			bytes(token: number): Uint8Array {
				return new TextEncoder().encode(String.fromCodePoint(token))
			},
		},
		strict: false,
		limit: options.limit ?? 128,
		async embed(tokens: readonly number[]): Promise<Float32Array> {
			const state = String.fromCodePoint(...tokens)
			options.record?.(state)
			const feature = table.get(state)
			if (feature === undefined) {
				throw new InferError(`The table holds no feature for ${JSON.stringify(state)}.`, {
					code: 'ARGUMENT',
				})
			}
			return Float32Array.from(feature)
		},
		async predict(): Promise<Float32Array> {
			throw new InferError(TABLE_REFUSAL, { code: 'FORMAT' })
		},
		generate(): AsyncGenerator<number, GenerationResult> {
			throw new InferError(TABLE_REFUSAL, { code: 'FORMAT' })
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
export async function* iterateChunks<T = string>(
	chunks: readonly T[],
	after?: (index: number) => void,
): AsyncGenerator<T> {
	for (const [index, chunk] of chunks.entries()) {
		yield chunk
		after?.(index)
	}
}

/**
 * Builds a tiny decoder's GGUF base with learn's `buildGGUF`: the embedding, each block's tensors
 * as learn's `BLOCK_TENSORS` lists them for the block's mixer, and the final norm, all F32 at offsets
 * aligned to `GGUF_ALIGNMENT`; norm gains near 1, a delta block's `ssm_a` from -0.9 to -0.1 so each
 * state decays, other values of fixed sines; and a byte-level tokenizer with no merges.
 *
 * @param architecture - The decoder's shape. Default: `TINY_ARCHITECTURE`
 * @returns The base file's bytes
 */
export function buildTinyBase(
	architecture: Architecture = TINY_ARCHITECTURE,
): Uint8Array<ArrayBuffer> {
	const { family, delta } = architecture
	const mixers = computeMixers(architecture)
	const names: ReadonlyArray<readonly [name: string, suffix: string]> = [
		['token_embd.weight', 'token_embd.weight'],
		...mixers.flatMap((mixer, layer) =>
			Object.keys(BLOCK_TENSORS[family][mixer]).map((suffix): readonly [string, string] => [
				`blk.${layer}.${suffix}`,
				suffix,
			]),
		),
		['output_norm.weight', 'output_norm.weight'],
	]
	const tensors = names.map(([name, suffix], index) => {
		const dimensions = computeTensorDimensions(suffix, architecture)
		const values = Float32Array.from({ length: computeElements(dimensions) }, (_, element) =>
			suffix.endsWith('norm.weight')
				? 1 + 0.1 * Math.sin(element + index)
				: suffix === 'ssm_a'
					? -0.5 - 0.4 * Math.sin(element + index)
					: 0.5 * Math.sin(element * 1.7 + index * 3.1),
		)
		return { name, dimensions, values }
	})
	const offsets = tensors
		.slice(0, -1)
		.reduce<readonly number[]>(
			(placed, tensor) => [
				...placed,
				alignOffset((placed.at(-1) ?? 0) + tensor.values.byteLength, GGUF_ALIGNMENT),
			],
			[0],
		)
	const ending = tensors.at(-1)
	const data = new Float32Array(((offsets.at(-1) ?? 0) + (ending?.values.byteLength ?? 0)) / 4)
	for (const [index, tensor] of tensors.entries())
		data.set(tensor.values, (offsets[index] ?? 0) / 4)
	const shape: ReadonlyArray<readonly [name: keyof typeof ARCHITECTURE_KEYS, value: number]> = [
		['dimension', architecture.dimension],
		['layers', architecture.layers],
		['queries', architecture.queries],
		['groups', architecture.groups],
		['width', architecture.width],
	]
	const blocks: ReadonlyArray<readonly [name: keyof typeof ARCHITECTURE_KEYS, value: number]> =
		delta === undefined
			? []
			: [
					['head', architecture.head],
					['value', architecture.head],
					['rotary', architecture.rotary],
					['interval', delta.interval],
					['keys', delta.keys],
					['values', delta.values],
					['state', delta.head],
					['inner', delta.values * delta.head],
					['taps', delta.taps],
				]
	const recurrent: ReadonlyArray<readonly [string, GGUFValue]> =
		delta === undefined
			? []
			: [
					[
						renderArchitectureKey(family, 'recurrent'),
						{ encoding: 'array', element: 'bool', value: mixers.map((mixer) => mixer === 'delta') },
					],
				]
	const metadata = new Map<string, GGUFValue>([
		[GGUF_KEYS.architecture, { encoding: 'string', value: family }],
		[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
		...shape.map(([name, value]): readonly [string, GGUFValue] => [
			renderArchitectureKey(family, name),
			{ encoding: 'uint32', value },
		]),
		[renderArchitectureKey(family, 'theta'), { encoding: 'float32', value: architecture.theta }],
		[
			renderArchitectureKey(family, 'epsilon'),
			{ encoding: 'float32', value: architecture.epsilon },
		],
		...blocks.map(([name, value]): readonly [string, GGUFValue] => [
			renderArchitectureKey(family, name),
			{ encoding: 'uint32', value },
		]),
		...recurrent,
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
			offset: offsets[index] ?? 0,
		})),
		new Uint8Array(data.buffer),
	)
}

/**
 * Views the bytes of a float array, so two arrays compare bit for bit, signed zeros and NaN payloads
 * included.
 *
 * @param values - The array
 * @returns A view over the array's own bytes
 */
export function viewBytes(values: Float32Array | Float64Array): Uint8Array {
	return new Uint8Array(values.buffer, values.byteOffset, values.byteLength)
}

/**
 * Builds the matrix of feature rows under a mean of 0 and a scale of 1, so its values are the
 * features widened.
 *
 * @param features - The feature rows
 * @param columns - The feature width, which an empty list cannot carry
 * @returns The matrix
 */
export function buildUnitMatrix(features: readonly Float32Array[], columns: number): FeatureMatrix {
	return buildFeatureMatrix(features, {
		mean: new Float64Array(columns),
		scale: Float64Array.from({ length: columns }, () => 1),
	})
}

/**
 * Builds a fit fixture from a seeded mulberry32 source: features from -2 to 2, parameters from -0.5
 * to 0.5, and errors from -0.5 to 0.5 divided by the row count, drawn in that order.
 *
 * @param fitCase - The fixture's size and seed
 * @returns The fixture
 */
export function buildFitFixture(fitCase: FitCase): FitFixture {
	const random = seededRandom(fitCase.seed)
	const features = Array.from({ length: fitCase.rows }, () =>
		Float32Array.from({ length: fitCase.columns }, () => 4 * random() - 2),
	)
	const model = Float64Array.from(
		{ length: fitCase.outputs * (fitCase.columns + 1) },
		() => random() - 0.5,
	)
	const errors = Float64Array.from(
		{ length: fitCase.outputs * fitCase.rows },
		() => (random() - 0.5) / Math.max(fitCase.rows, 1),
	)
	return {
		features,
		matrix: buildUnitMatrix(features, fitCase.columns),
		model,
		errors,
		outputs: fitCase.outputs,
	}
}

/**
 * Builds one gradient per step from a seeded mulberry32 source, each value from -1 to 1, drawn step
 * by step.
 *
 * @param size - Each gradient's length
 * @param steps - The number of gradients
 * @param seed - The seed of the values
 * @returns The gradients, in step order
 */
export function buildSeededGradients(
	size: number,
	steps: number,
	seed: number,
): readonly Float64Array[] {
	const random = seededRandom(seed)
	return Array.from({ length: steps }, () =>
		Float64Array.from({ length: size }, () => 2 * random() - 1),
	)
}

/**
 * Views the bytes of a head's matrix, bias, mean, and scale, then of its calibration's temperature
 * and biases in double precision, so two fits compare bit for bit.
 *
 * @param weights - The head's weights
 * @param calibration - The head's calibration
 * @returns The five byte views, in that order
 */
export function viewHeadBytes(
	weights: HeadWeights,
	calibration: Calibration,
): readonly Uint8Array[] {
	const fitted = Float64Array.of(calibration.temperature, ...calibration.bias)
	return [weights.matrix, weights.bias, weights.mean, weights.scale, fitted].map((values) =>
		viewBytes(values),
	)
}

/**
 * Views the bytes of a head's matrix, bias, mean, and scale, so two heads compare bit for bit.
 *
 * @param weights - The head's weights
 * @returns The four byte views, in that order
 */
export function viewWeightBytes(weights: HeadWeights): readonly Uint8Array[] {
	return [weights.matrix, weights.bias, weights.mean, weights.scale].map((values) =>
		viewBytes(values),
	)
}

/**
 * Creates a thread host that starts no worker, as an inert boundary stub of learn's
 * `ThreadHostInterface`: `start` resolves at once, `wait` returns at once, and every call reaches the
 * handler.
 *
 * @param size - The worker count the host reports
 * @param record - Receives each call's name, and the setup a start was handed
 * @returns The host
 */
export function createInertHost(size: number, record: InertHostHandler): ThreadHostInterface {
	return {
		size,
		async start(_program, setup): Promise<void> {
			record('start', setup)
		},
		wait(): void {
			record('wait', undefined)
		},
		async destroy(): Promise<void> {
			record('destroy', undefined)
		},
	}
}

/**
 * Extracts the code of the `InferError` a settled outcome was rejected with.
 *
 * @param outcome - The settled outcome
 * @returns The code, or undefined when the outcome fulfilled or rejected with another value
 */
export function extractCode(outcome: Readonly<PromiseSettledResult<unknown>>): string | undefined {
	return outcome.status === 'rejected' && isInferError(outcome.reason)
		? outcome.reason.code
		: undefined
}

/**
 * Reads the shared buffer a record holds under a key, such as a thread setup's features.
 *
 * @param record - The record
 * @param key - The member to read
 * @returns The buffer
 */
export function readSharedBuffer(record: unknown, key: string): SharedArrayBuffer {
	const value: unknown = Reflect.get(Object(record), key)
	if (value instanceof SharedArrayBuffer) return value
	throw new Error(`The record holds no SharedArrayBuffer under ${JSON.stringify(key)}.`)
}

/**
 * Builds a fitter context from a seeded mulberry32 source: features from -2 to 2, drawn row by row,
 * and row `r` labelled `r` modulo the classes.
 *
 * @param fitterCase - The context's size and seed
 * @returns The context
 */
export function buildFitContext(fitterCase: FitterCase): FitterContext {
	const random = seededRandom(fitterCase.seed)
	return {
		features: Array.from({ length: fitterCase.rows }, () =>
			Float32Array.from({ length: fitterCase.columns }, () => 4 * random() - 2),
		),
		labels: Array.from({ length: fitterCase.rows }, (_, row) => row % fitterCase.classes),
		classes: fitterCase.classes,
	}
}

/**
 * Builds one fit job per penalty and fold: fold `f` of `folds` leaves out the rows whose index
 * modulo `folds` is `f`, so a fold count coprime to the label count leaves every label in each job.
 *
 * @param rows - The row count
 * @param folds - The fold count
 * @param penalties - The L2 strengths, in job order
 * @returns The jobs, penalty by penalty and fold by fold
 */
export function buildFoldJobs(
	rows: number,
	folds: number,
	penalties: readonly number[],
): readonly FitJob[] {
	const indexes = Array.from({ length: rows }, (_, row) => row)
	return penalties.flatMap((penalty) =>
		Array.from({ length: folds }, (_, fold) => ({
			rows: indexes.filter((row) => row % folds !== fold),
			penalty,
		})),
	)
}

/**
 * Reverses the column order of a fit fixture's features and of each output's weights, leaving each
 * bias last, so every row's logit adds the same terms in the opposite order.
 *
 * @param fixture - The fixture
 * @returns The reversed fixture
 */
export function reverseFitColumns(fixture: FitFixture): FitFixture {
	const columns = fixture.matrix.columns
	const stride = columns + 1
	const features = fixture.features.map((row) =>
		Float32Array.from(row, (_, column) => row[columns - 1 - column] ?? 0),
	)
	const model = Float64Array.from(fixture.model, (value, index) => {
		const column = index % stride
		return column === columns ? value : (fixture.model[index - column + columns - 1 - column] ?? 0)
	})
	return { ...fixture, features, matrix: buildUnitMatrix(features, columns), model }
}

/**
 * Reverses the row order of a fit fixture's features and of each output's errors, so every column's
 * gradient term adds the same products in the opposite order.
 *
 * @param fixture - The fixture
 * @returns The reversed fixture
 */
export function reverseFitRows(fixture: FitFixture): FitFixture {
	const rows = fixture.matrix.rows
	const features = fixture.features.map(
		(_, row) => fixture.features[rows - 1 - row] ?? new Float32Array(0),
	)
	const errors = Float64Array.from(fixture.errors, (_, index) => {
		const row = index % rows
		return fixture.errors[index - row + rows - 1 - row] ?? 0
	})
	return { ...fixture, features, matrix: buildUnitMatrix(features, fixture.matrix.columns), errors }
}

/**
 * Computes a model's probabilities over standardized rows with one running sum per row and output,
 * the arithmetic train `c49ff16` shipped, kept as the baseline `computeProbabilities` is byte-equal
 * to.
 *
 * @param model - The parameters, `outputs * (columns + 1)` values
 * @param matrix - The standardized rows
 * @param outputs - The number of outputs
 * @returns The probabilities, row by row
 */
export function computeBaselineProbabilities(
	model: Float64Array,
	matrix: FeatureMatrix,
	outputs: number,
): Float64Array {
	const { rows, columns, values } = matrix
	const stride = columns + 1
	const logits = new Float64Array(rows * outputs)
	for (let row = 0; row < rows; row += 1) {
		for (let output = 0; output < outputs; output += 1) {
			let sum = model[output * stride + columns] ?? 0
			for (let column = 0; column < columns; column += 1) {
				sum += (model[output * stride + column] ?? 0) * (values[row * columns + column] ?? 0)
			}
			logits[row * outputs + output] = sum
		}
	}
	if (outputs === 1) return Float64Array.from(logits, (logit) => computeLogistic(logit))
	const probabilities = new Float64Array(rows * outputs)
	for (let row = 0; row < rows; row += 1) {
		let peak = Number.NEGATIVE_INFINITY
		for (let output = 0; output < outputs; output += 1) {
			peak = Math.max(peak, logits[row * outputs + output] ?? 0)
		}
		let mass = 0
		for (let output = 0; output < outputs; output += 1) {
			mass += Math.exp((logits[row * outputs + output] ?? 0) - peak)
		}
		for (let output = 0; output < outputs; output += 1) {
			probabilities[row * outputs + output] =
				Math.exp((logits[row * outputs + output] ?? 0) - peak) / mass
		}
	}
	return probabilities
}

/**
 * Computes the gradient of the mean weighted cross-entropy plus an L2 penalty with one running sum
 * per output and column, the arithmetic train `c49ff16` shipped, kept as the baseline
 * `computeGradient` is byte-equal to.
 *
 * @param errors - The errors, output by output
 * @param matrix - The standardized rows
 * @param outputs - The number of outputs
 * @param model - The parameters the penalty reads
 * @param penalty - The L2 strength
 * @returns The gradient, laid out as the model
 */
export function computeBaselineGradient(
	errors: Float64Array,
	matrix: FeatureMatrix,
	outputs: number,
	model: Float64Array,
	penalty: number,
): Float64Array {
	const { rows, columns, transpose } = matrix
	const stride = columns + 1
	const gradient = new Float64Array(outputs * stride)
	for (let output = 0; output < outputs; output += 1) {
		for (let column = 0; column < columns; column += 1) {
			let sum = 0
			for (let row = 0; row < rows; row += 1) {
				sum += (errors[output * rows + row] ?? 0) * (transpose[column * rows + row] ?? 0)
			}
			gradient[output * stride + column] = sum + penalty * (model[output * stride + column] ?? 0)
		}
		let bias = 0
		for (let row = 0; row < rows; row += 1) bias += errors[output * rows + row] ?? 0
		gradient[output * stride + columns] = bias
	}
	return gradient
}

/**
 * Takes one Adam step through `Float64Array.from` and its mapper, the arithmetic train `c49ff16`
 * shipped, kept as the baseline `stepAdam` is byte-equal to.
 *
 * @param state - The parameters and moments before the step
 * @param gradient - The gradient at the parameters
 * @param step - The step's number, from 1
 * @param rate - The learning rate
 * @returns The state after the step
 */
export function stepBaselineAdam(
	state: AdamState,
	gradient: Float64Array,
	step: number,
	rate: number,
): AdamState {
	const powers = { first: 1, second: 1, base1: ADAM_FIRST.decay, base2: ADAM_SECOND.decay }
	if (Number.isSafeInteger(step) && step >= 0) {
		for (let remaining = step; remaining > 0; remaining = Math.floor(remaining / 2)) {
			if (remaining % 2 === 1) {
				powers.first *= powers.base1
				powers.second *= powers.base2
			}
			powers.base1 *= powers.base1
			powers.base2 *= powers.base2
		}
	} else {
		powers.first = Math.pow(ADAM_FIRST.decay, step)
		powers.second = Math.pow(ADAM_SECOND.decay, step)
	}
	const firstScale = 1 - powers.first
	const secondScale = 1 - powers.second
	const first = Float64Array.from(
		gradient,
		(value, index) => ADAM_FIRST.decay * (state.first[index] ?? 0) + ADAM_FIRST.gain * value,
	)
	const second = Float64Array.from(
		gradient,
		(value, index) =>
			ADAM_SECOND.decay * (state.second[index] ?? 0) + ADAM_SECOND.gain * value * value,
	)
	const model = Float64Array.from(
		state.model,
		(value, index) =>
			value -
			(rate * ((first[index] ?? 0) / firstScale)) /
				(Math.sqrt((second[index] ?? 0) / secondScale) + ADAM_EPSILON),
	)
	return { model, first, second }
}

/**
 * Fits one head as the trainer's fit does, through the baseline arithmetic: standardized on the
 * rows, with inverse-frequency class weights, by `FIT_STEPS` full-batch Adam steps at `FIT_RATE`
 * from zero.
 *
 * @param rows - The feature rows the head fits on
 * @param labels - Each row's label index
 * @param classes - The number of labels
 * @param penalty - The L2 strength
 * @returns The head weights
 */
export function fitBaselineHead(
	rows: readonly Float32Array[],
	labels: readonly number[],
	classes: number,
	penalty: number,
): HeadWeights {
	const standard = computeStandard(rows)
	const matrix = buildFeatureMatrix(rows, standard)
	const outputs = computeOutputs(classes)
	const weights = computeClassWeights(labels, classes)
	const size = outputs * (matrix.columns + 1)
	const start: AdamState = {
		model: new Float64Array(size),
		first: new Float64Array(size),
		second: new Float64Array(size),
	}
	const steps = Array.from({ length: FIT_STEPS }, (_, index) => index + 1)
	const fitted = steps.reduce((state, step) => {
		const probabilities = computeBaselineProbabilities(state.model, matrix, outputs)
		const errors = computeErrors(probabilities, labels, weights, outputs)
		const gradient = computeBaselineGradient(errors, matrix, outputs, state.model, penalty)
		return stepBaselineAdam(state, gradient, step, FIT_RATE)
	}, start)
	return buildHeadWeights(fitted.model, standard, classes)
}

/**
 * Holds a tiny equal-head Qwen3.5 architecture (`keys === values`) modeling 0.8B and 2B identity
 * head permutation.
 */
export const TINY_QWEN35_EQUAL_ARCHITECTURE: Architecture = Object.freeze({
	family: 'qwen35',
	dimension: 16,
	layers: 2,
	queries: 2,
	groups: 1,
	head: 8,
	rotary: 4,
	width: 32,
	vocabulary: 256,
	theta: 10_000,
	epsilon: Math.fround(1e-6),
	delta: Object.freeze({ interval: 2, keys: 2, values: 2, head: 4, taps: 4 }),
})

/**
 * Holds a compact Qwen3.5 4B head-ratio architecture (`keys = 16, values = 32`) for fast
 * rectangular rank-4 bijection and permutation proofs.
 */
export const QWEN35_4B_SAMPLE_ARCHITECTURE: Architecture = Object.freeze({
	family: 'qwen35',
	dimension: 32,
	layers: 2,
	queries: 2,
	groups: 1,
	head: 8,
	rotary: 4,
	width: 48,
	vocabulary: 256,
	theta: 10_000,
	epsilon: Math.fround(1e-6),
	delta: Object.freeze({ interval: 2, keys: 16, values: 32, head: 4, taps: 4 }),
})

/**
 * Holds a tiny Llama architecture whose linear widths are multiples of 32 so `Q8_0` quantization
 * applies cleanly to every 2D weight tensor.
 */
export const TINY_Q80_ARCHITECTURE: Architecture = Object.freeze({
	family: 'llama',
	dimension: 32,
	layers: 2,
	queries: 4,
	groups: 2,
	head: 8,
	rotary: 8,
	width: 64,
	vocabulary: 256,
	theta: 10_000,
	epsilon: Math.fround(1e-5),
})

/**
 * Holds a tiny Llama architecture whose matrix columns are divisible by 256 so `Q4_K` superblock
 * re-quantization runs end to end in unit tests.
 */
export const TINY_Q4K_ARCHITECTURE: Architecture = Object.freeze({
	family: 'llama',
	dimension: 256,
	layers: 1,
	queries: 4,
	groups: 2,
	head: 64,
	rotary: 64,
	width: 256,
	vocabulary: 256,
	theta: 10_000,
	epsilon: Math.fround(1e-5),
})

/** Computes the cosine similarity between two equal-length numeric vectors in double precision. */
export function computeCosine(left: ArrayLike<number>, right: ArrayLike<number>): number {
	let dot = 0
	let normLeft = 0
	let normRight = 0
	for (let index = 0; index < left.length; index += 1) {
		const a = left[index] ?? 0
		const b = right[index] ?? 0
		dot += a * b
		normLeft += a * a
		normRight += b * b
	}
	const denominator = Math.sqrt(normLeft) * Math.sqrt(normRight)
	return denominator === 0 ? 0 : dot / denominator
}

/**
 * Builds a deterministic seeded `Adapter` matching every eligible target (or a requested subset)
 * across an `Architecture`.
 */
export function buildSampleAdapter(
	architecture: Architecture,
	options: {
		readonly rank?: number
		readonly alpha?: number
		readonly seed?: number
		readonly base?: Digest
		readonly scale?: number
		readonly targets?: readonly AdapterTarget[]
	} = {},
): AdapterInterface {
	const rank = options.rank ?? 4
	const alpha = options.alpha ?? rank * 2
	const random = seededRandom(options.seed ?? 4201)
	const mixers = computeMixers(architecture)
	const pairs: AdapterPair[] = []
	for (let layer = 0; layer < architecture.layers; layer += 1) {
		const mixer = mixers[layer]
		const eligible = ADAPTER_TARGETS.filter((target) => {
			if (options.targets !== undefined && !options.targets.includes(target)) return false
			const spec = ADAPTER_TARGET_SPECS[target]
			if (!(PEFT_TARGET_SPECS[target]?.families.includes(architecture.family) ?? false))
				return false
			if (spec.group === 'attention' && mixer !== 'attention') return false
			if (spec.group === 'delta' && mixer !== 'delta') return false
			return true
		})
		for (const target of eligible) {
			const [columns, rows] = computeTensorDimensions(`${target}.weight`, architecture)
			if (columns === undefined || rows === undefined) continue
			const spec = ADAPTER_TARGET_SPECS[target]
			const down = Float32Array.from({ length: rank * columns }, () =>
				Math.fround((random() - 0.5) * 0.4),
			)
			const up = Float32Array.from({ length: rows * rank }, () =>
				Math.fround((random() - 0.5) * 0.4),
			)
			pairs.push({
				name: `blk.${layer}.${target}.weight`,
				layer,
				group: spec.group,
				slot: spec.slot,
				target,
				columns,
				rows,
				rank,
				alpha,
				down,
				up,
			})
		}
	}
	return new Adapter({
		digest: '1'.repeat(64),
		family: architecture.family,
		alpha,
		...(options.base === undefined ? {} : { base: options.base }),
		...(options.scale === undefined ? {} : { scale: options.scale }),
		pairs,
	})
}

/**
 * Builds a deterministic base safetensors checkpoint matching an `Architecture` and base dtype,
 * including an untargeted `model.embed_tokens.weight` tensor.
 */
export function buildSampleSafetensorsBase(
	architecture: Architecture,
	format: SafetensorsFormat = 'F32',
	seed = 5101,
): Uint8Array<ArrayBuffer> {
	const random = seededRandom(seed)
	const mixers = computeMixers(architecture)
	const prefix =
		architecture.family === 'qwen35' ? PEFT_BASE_QWEN35_PREFIX : PEFT_BASE_LAYERS_PREFIX
	const entries: SafetensorsWriteEntry[] = [
		{
			name: 'model.embed_tokens.weight',
			format,
			shape: [8, architecture.dimension],
			bytes: encodeSafetensorsValues(
				Float32Array.from({ length: 8 * architecture.dimension }, () =>
					Math.fround((random() - 0.5) * 0.5),
				),
				format,
			),
		},
	]
	for (let layer = 0; layer < architecture.layers; layer += 1) {
		const mixer = mixers[layer]
		for (const target of ADAPTER_TARGETS) {
			const spec = ADAPTER_TARGET_SPECS[target]
			const peft = PEFT_TARGET_SPECS[target]
			if (peft === undefined || !peft.families.includes(architecture.family)) continue
			if (spec.group === 'attention' && mixer !== 'attention') continue
			if (spec.group === 'delta' && mixer !== 'delta') continue
			const [columns, rows] = computeTensorDimensions(`${target}.weight`, architecture)
			if (columns === undefined || rows === undefined) continue
			const values = Float32Array.from({ length: rows * columns }, () =>
				Math.fround((random() - 0.5) * 0.5),
			)
			entries.push({
				name: `${prefix}${layer}.${peft.module}.weight`,
				format,
				shape: [rows, columns],
				bytes: encodeSafetensorsValues(values, format),
			})
		}
	}
	return buildSafetensors(entries, { format: 'pt' })
}

/**
 * Encodes one single-precision tensor into GGUF on-disk `Q8_0` blocks (2-byte IEEE 754 F16 scale
 * followed by 32 signed int8 quants per 32-element block).
 */
export function encodeQ80GGUF(values: Float32Array): Uint8Array<ArrayBuffer> {
	const blocks = values.length / 32
	const out = new Uint8Array(blocks * 34)
	const view = new DataView(out.buffer)
	const scaleScratch = new Float32Array(1)
	const scaleWord = new Uint32Array(scaleScratch.buffer)
	for (let block = 0; block < blocks; block += 1) {
		const start = block * 32
		const slice = values.subarray(start, start + 32)
		const peak = slice.reduce((best, value) => Math.max(best, Math.abs(value)), 0)
		const rawScale = peak / 127
		scaleScratch[0] = rawScale
		const halfBits = narrowHalf(scaleWord[0] ?? 0)
		const scale = widenHalf(halfBits)
		const blockOffset = block * 34
		view.setUint16(blockOffset, halfBits, true)
		const inverse = scale === 0 ? 0 : 1 / scale
		for (let lane = 0; lane < 32; lane += 1) {
			const scaled = Math.round((slice[lane] ?? 0) * inverse)
			const clamped = Math.max(-128, Math.min(127, scaled))
			out[blockOffset + 2 + lane] = clamped & 0xff
		}
	}
	return out
}

/**
 * Builds a tiny GGUF base whose 2D weight matrices are quantized to `Q8_0` while 1D norm tensors
 * remain `F32`, so `mergeGGUF` can be verified against mixed `Q8_0` + `F32`/`BF16` outputs.
 */
export function buildQ80TinyBase(
	architecture: Architecture = TINY_Q80_ARCHITECTURE,
): Uint8Array<ArrayBuffer> {
	const f32Bytes = buildTinyBase(architecture)
	const header = readGGUFHeader(f32Bytes)
	const encodedTensors: Array<{ readonly tensor: GGUFTensor; readonly bytes: Uint8Array }> = []
	let offset = 0
	for (let index = 0; index < header.tensors.length; index += 1) {
		const tensor = header.tensors[index]
		if (tensor === undefined) continue
		const rawStart = header.offset + tensor.offset
		const count = computeElements(tensor.dimensions)
		const rawBytes = f32Bytes.subarray(rawStart, rawStart + count * 4)
		const [columns, rows] = tensor.dimensions
		const quantize =
			tensor.dimensions.length === 2 &&
			columns !== undefined &&
			rows !== undefined &&
			columns % 32 === 0 &&
			tensor.name.startsWith('blk.')
		const bytes = quantize ? encodeQ80GGUF(widenTensor(rawBytes, 'F32')) : rawBytes
		encodedTensors.push({
			tensor: {
				name: tensor.name,
				dimensions: tensor.dimensions,
				format: quantize ? 'Q8_0' : tensor.format,
				offset,
			},
			bytes,
		})
		offset = alignOffset(offset + bytes.byteLength, GGUF_ALIGNMENT)
	}
	const data = new Uint8Array(offset)
	for (const item of encodedTensors) {
		data.set(item.bytes, item.tensor.offset)
	}
	return buildGGUF(
		header.metadata,
		encodedTensors.map((item) => item.tensor),
		data,
	)
}

/** Collects every chunk of an async byte iterable into one contiguous `Uint8Array`. */
export async function collectAsyncBytes(
	chunks: AsyncIterable<Uint8Array>,
): Promise<Uint8Array<ArrayBuffer>> {
	return joinBytes(await collect(chunks))
}

/** Holds one complete Hugging Face Llama checkpoint fixture ready for `@orkestrel/infer`'s `importBase`. */
export interface SampleLlamaHFCheckpoint {
	/** Holds the matching Llama architecture with `vocabulary = 257`. */
	readonly architecture: Architecture
	/** Holds the serialized `config.json` text. */
	readonly config: string
	/** Holds the serialized `tokenizer.json` text. */
	readonly tokenizer: string
	/** Holds the ordered safetensors entries in Hugging Face split-half layout. */
	readonly entries: readonly SafetensorsWriteEntry[]
	/** Holds the serialized `model.safetensors` bytes. */
	readonly weights: Uint8Array<ArrayBuffer>
}

/**
 * Builds a complete Hugging Face Llama checkpoint (`model.safetensors`, `config.json`, and
 * `tokenizer.json`) accepted by `@orkestrel/infer`'s `importBase` for semantic rotary equivalence
 * proofs.
 */
export function buildSampleLlamaHFCheckpoint(
	architecture: Architecture = TINY_ARCHITECTURE,
	format: SafetensorsFormat = 'F32',
	seed = 6101,
): SampleLlamaHFCheckpoint {
	const random = seededRandom(seed)
	const vocabTokens = ['<|endoftext|>', ...buildByteTable()]
	const vocabulary = vocabTokens.length
	const resolved: Architecture = { ...architecture, vocabulary }
	const { dimension, layers, queries, groups, head, width, theta, epsilon } = resolved
	const entries: SafetensorsWriteEntry[] = [
		{
			name: 'model.embed_tokens.weight',
			format,
			shape: [vocabulary, dimension],
			bytes: encodeSafetensorsValues(
				Float32Array.from({ length: vocabulary * dimension }, () =>
					Math.fround((random() - 0.5) * 0.5),
				),
				format,
			),
		},
	]
	for (let layer = 0; layer < layers; layer += 1) {
		const layerSpecs: ReadonlyArray<readonly [string, readonly number[], boolean]> = [
			[`model.layers.${layer}.input_layernorm.weight`, [dimension], true],
			[`model.layers.${layer}.self_attn.q_proj.weight`, [queries * head, dimension], false],
			[`model.layers.${layer}.self_attn.k_proj.weight`, [groups * head, dimension], false],
			[`model.layers.${layer}.self_attn.v_proj.weight`, [groups * head, dimension], false],
			[`model.layers.${layer}.self_attn.o_proj.weight`, [dimension, queries * head], false],
			[`model.layers.${layer}.post_attention_layernorm.weight`, [dimension], true],
			[`model.layers.${layer}.mlp.gate_proj.weight`, [width, dimension], false],
			[`model.layers.${layer}.mlp.up_proj.weight`, [width, dimension], false],
			[`model.layers.${layer}.mlp.down_proj.weight`, [dimension, width], false],
		]
		for (const [name, shape, isNorm] of layerSpecs) {
			const count = computeElements(shape)
			const values = Float32Array.from({ length: count }, (_, index) =>
				isNorm
					? Math.fround(1 + 0.1 * Math.sin(index + layer))
					: Math.fround((random() - 0.5) * 0.5),
			)
			entries.push({
				name,
				format: isNorm ? 'F32' : format,
				shape,
				bytes: encodeSafetensorsValues(values, isNorm ? 'F32' : format),
			})
		}
	}
	entries.push({
		name: 'model.norm.weight',
		format: 'F32',
		shape: [dimension],
		bytes: encodeSafetensorsValues(
			Float32Array.from({ length: dimension }, (_, index) =>
				Math.fround(1 + 0.05 * Math.cos(index)),
			),
			'F32',
		),
	})
	const config = JSON.stringify({
		architectures: ['LlamaForCausalLM'],
		model_type: 'llama',
		hidden_act: 'silu',
		hidden_size: dimension,
		intermediate_size: width,
		num_attention_heads: queries,
		num_key_value_heads: groups,
		num_hidden_layers: layers,
		vocab_size: vocabulary,
		rope_theta: theta,
		rms_norm_eps: epsilon,
		max_position_embeddings: 64,
		bos_token_id: 0,
		eos_token_id: 0,
		rope_scaling: null,
		attention_bias: false,
		tie_word_embeddings: true,
	})
	const tokenizer = JSON.stringify({
		version: '1.0',
		truncation: null,
		padding: null,
		added_tokens: [
			{
				id: 0,
				content: '<|endoftext|>',
				single_word: false,
				lstrip: false,
				rstrip: false,
				normalized: false,
				special: true,
			},
		],
		normalizer: null,
		pre_tokenizer: {
			type: 'Sequence',
			pretokenizers: [
				{ type: 'Digits', individual_digits: true },
				{ type: 'ByteLevel', add_prefix_space: false, trim_offsets: true, use_regex: true },
			],
		},
		post_processor: null,
		decoder: { type: 'ByteLevel', add_prefix_space: true, trim_offsets: true, use_regex: true },
		model: {
			type: 'BPE',
			dropout: null,
			unk_token: null,
			continuing_subword_prefix: null,
			end_of_word_suffix: null,
			fuse_unk: false,
			byte_fallback: false,
			ignore_merges: false,
			vocab: Object.fromEntries(vocabTokens.map((token, id) => [token, id])),
			merges: [],
		},
	})
	return {
		architecture: resolved,
		config,
		tokenizer,
		entries,
		weights: buildSafetensors(entries, { format: 'pt' }),
	}
}

/**
 * Builds a virtual 0.8B-scale GGUF `ByteSourceInterface` whose header declares real tiny tensors
 * followed by one large untargeted `F32` bulk tensor served from a single reusable 1 MiB slab.
 */
export function buildVirtualStreamingGGUFSource(
	architecture: Architecture = TINY_ARCHITECTURE,
	fillerRows = 200_000,
): ByteSourceInterface {
	const smallBytes = buildTinyBase(architecture)
	const header = readGGUFHeader(smallBytes)
	const smallData = smallBytes.subarray(header.offset)
	const lastTensor = header.tensors.at(-1)
	const bulkOffset =
		lastTensor === undefined
			? 0
			: alignOffset(lastTensor.offset + computeTensorBytes(lastTensor), GGUF_ALIGNMENT)
	const bulkTensor: GGUFTensor = {
		name: 'untargeted.bulk.weight',
		dimensions: [1024, fillerRows],
		format: 'F32',
		offset: bulkOffset,
	}
	const allTensors: readonly GGUFTensor[] = [...header.tensors, bulkTensor]
	const headerRaw = joinBytes([
		encodeGGUFNumbers('uint32', [GGUF_MAGIC, GGUF_VERSION]),
		encodeGGUFBigInts('uint64', [BigInt(allTensors.length), BigInt(header.metadata.size)]),
		...Array.from(header.metadata, ([key, value]) =>
			joinBytes([encodeGGUFString(key), encodeGGUFValue(value)]),
		),
		...allTensors.map((tensor) => encodeGGUFTensor(tensor)),
	])
	const headerPadded = alignOffset(headerRaw.length, GGUF_ALIGNMENT)
	const headerPad = new Uint8Array(headerPadded - headerRaw.length)
	const bulkLeadPad = new Uint8Array(Math.max(0, bulkOffset - smallData.byteLength))
	const prefix = joinBytes([headerRaw, headerPad, smallData, bulkLeadPad])
	const bulkBytes = computeTensorBytes(bulkTensor)
	const slab = new Uint8Array(1_048_576)
	return {
		size: prefix.byteLength + bulkBytes,
		async read(offset: number, length: number): Promise<Uint8Array<ArrayBuffer>> {
			if (offset + length <= prefix.byteLength) {
				return new Uint8Array(prefix.subarray(offset, offset + length))
			}
			if (offset >= prefix.byteLength && length <= slab.byteLength) {
				return slab.subarray(0, length)
			}
			const out = new Uint8Array(length)
			if (offset < prefix.byteLength) {
				const slice = prefix.subarray(offset, Math.min(prefix.byteLength, offset + length))
				out.set(slice, 0)
			}
			return out
		},
	}
}

/**
 * Builds a virtual 0.8B-scale safetensors `ByteSourceInterface` whose header declares real tiny
 * layer tensors followed by one large untargeted `model.embed_tokens.weight` tensor served from a
 * single reusable 1 MiB slab.
 */
export function buildVirtualStreamingSafetensorsSource(
	architecture: Architecture = TINY_ARCHITECTURE,
	fillerRows = 200_000,
): ByteSourceInterface {
	const smallBytes = buildSampleSafetensorsBase(architecture, 'F32')
	const [tensors, dataStart] = readSafetensors(smallBytes)
	const layerTensors = tensors.filter((tensor) => tensor.name !== 'model.embed_tokens.weight')
	const smallChunks: Uint8Array[] = []
	const headerEntries: Array<readonly [string, unknown]> = [['__metadata__', { format: 'pt' }]]
	let offset = 0
	for (let index = 0; index < layerTensors.length; index += 1) {
		const tensor = layerTensors[index]
		if (tensor === undefined) continue
		const byteLength = computeTensorBytes(tensor)
		smallChunks.push(
			smallBytes.subarray(dataStart + tensor.offset, dataStart + tensor.offset + byteLength),
		)
		headerEntries.push([
			tensor.name,
			{
				dtype: tensor.format,
				shape: tensor.dimensions.toReversed(),
				data_offsets: [offset, offset + byteLength],
			},
		])
		offset += byteLength
	}
	const bulkBytes = fillerRows * 1024 * 4
	headerEntries.push([
		'model.embed_tokens.weight',
		{ dtype: 'F32', shape: [fillerRows, 1024], data_offsets: [offset, offset + bulkBytes] },
	])
	const headerBytes = UTF8_ENCODER.encode(JSON.stringify(Object.fromEntries(headerEntries)))
	const lengthPrefix = new Uint8Array(8)
	new DataView(lengthPrefix.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true)
	const prefix = joinBytes([lengthPrefix, headerBytes, ...smallChunks])
	const slab = new Uint8Array(1_048_576)
	return {
		size: prefix.byteLength + bulkBytes,
		async read(readOffset: number, length: number): Promise<Uint8Array<ArrayBuffer>> {
			if (readOffset + length <= prefix.byteLength) {
				return new Uint8Array(prefix.subarray(readOffset, readOffset + length))
			}
			if (readOffset >= prefix.byteLength && length <= slab.byteLength) {
				return slab.subarray(0, length)
			}
			const out = new Uint8Array(length)
			if (readOffset < prefix.byteLength) {
				const slice = prefix.subarray(readOffset, Math.min(prefix.byteLength, readOffset + length))
				out.set(slice, 0)
			}
			return out
		},
	}
}

/** Clones a `MatrixCase` with one observed outcome overwritten for negative-control testing. */
export function cloneProvenanceCaseWithObserved(
	entry: MatrixCase,
	key: string,
	value: MatrixValue,
): MatrixCase {
	return {
		...entry,
		observed: { ...entry.observed, [key]: value },
	}
}

/** Lists every `from` and `to` store presence state modeled in the checkpoint matrix. */
export const CHECKPOINT_MATRIX_PRESENCES: ReadonlyArray<'absent' | 'stored'> = Object.freeze([
	'absent',
	'stored',
])

/** Lists every store `event` modeled in the checkpoint matrix. */
export const CHECKPOINT_MATRIX_EVENTS: ReadonlyArray<
	'save' | 'load' | 'has' | 'list' | 'remove' | 'clear'
> = Object.freeze(['save', 'load', 'has', 'list', 'remove', 'clear'])

/** Lists every `identifier` condition value modeled in the checkpoint matrix. */
export const CHECKPOINT_MATRIX_IDENTIFIERS: ReadonlyArray<
	'valid' | 'empty' | 'traversal' | 'slash' | 'unsafe'
> = Object.freeze(['valid', 'empty', 'traversal', 'slash', 'unsafe'])

/** Lists every `signal` condition value modeled in the checkpoint matrix. */
export const CHECKPOINT_MATRIX_SIGNALS: ReadonlyArray<'active' | 'aborted'> = Object.freeze([
	'active',
	'aborted',
])

/** Builds a valid sample training checkpoint for adapter or section mode with optional fold. */
export function buildSampleCheckpoint(
	options: {
		readonly mode?: CheckpointMode
		readonly fold?: number
		readonly step?: number
		readonly seed?: number
	} = {},
): Checkpoint {
	const mode = options.mode ?? 'adapter'
	const step = options.step ?? 0
	const seed = options.seed ?? 17
	const targetNames =
		mode === 'adapter'
			? ['blk.0.attn_q.lora_a', 'blk.0.attn_q.lora_b']
			: ['blk.1.ffn_gate.weight', 'blk.1.ffn_down.weight']
	const targets: readonly CheckpointTarget[] = targetNames.map((name, targetIndex) => {
		const rows = 2
		const columns = 3
		const length = rows * columns
		return {
			name,
			rows,
			columns,
			parameters: Float32Array.from({ length }, (_, index) =>
				Math.fround(0.1 * (targetIndex + 1) * (index + 1)),
			),
			first: new Float32Array(length),
			second: new Float32Array(length),
		}
	})
	return {
		mode,
		base: 'a'.repeat(64),
		dataset: 'b'.repeat(64),
		step,
		epoch: 0,
		cursor: step * 2,
		seed,
		rng: seed >>> 0,
		...(options.fold === undefined ? {} : { fold: options.fold }),
		config: { rate: 0.01, rank: mode === 'adapter' ? 2 : 0, beta1: 0.9, beta2: 0.999 },
		targets,
	}
}

/** Runs one store lifecycle matrix case against a freshly seeded `CheckpointStoreInterface`. */
export async function runCheckpointStoreMatrixCase(
	backend: 'file' | 'indexeddb',
	createStore: () => {
		readonly store: CheckpointStoreInterface
		readonly cleanup: () => Promise<void> | void
	},
	options: {
		readonly from: 'absent' | 'stored'
		readonly event: 'save' | 'load' | 'has' | 'list' | 'remove' | 'clear'
		readonly identifier: 'valid' | 'empty' | 'traversal' | 'slash' | 'unsafe'
		readonly signal: 'active' | 'aborted'
	},
): Promise<MatrixCase> {
	const idByState: Readonly<Record<string, string>> = {
		valid: 'ckpt-run-1',
		empty: '',
		traversal: '../parent',
		slash: 'nested/ckpt',
		unsafe: 'bad:id',
	}
	const targetId = idByState[options.identifier] ?? 'ckpt-run-1'
	const validId = 'ckpt-run-1'
	const bytes = buildCheckpointGGUF(buildSampleCheckpoint({ mode: 'adapter', step: 1 }))
	const handle = createStore()
	try {
		if (options.from === 'stored') {
			await handle.store.save({ id: validId, bytes })
		}
		const signal = options.signal === 'aborted' ? AbortSignal.abort() : undefined
		const settled = await captureProduction(async (): Promise<string> => {
			if (options.event === 'save') {
				await handle.store.save({ id: targetId, bytes }, signal)
				return 'saved'
			}
			if (options.event === 'load') {
				const loaded = await handle.store.load(targetId, signal)
				return loaded === undefined ? 'missing' : 'loaded'
			}
			if (options.event === 'has') {
				const present = await handle.store.has(targetId, signal)
				return present ? 'present' : 'absent'
			}
			if (options.event === 'remove') {
				await handle.store.remove(targetId, signal)
				return 'removed'
			}
			if (options.event === 'list') {
				await handle.store.list(signal)
				return 'listed'
			}
			await handle.store.clear(signal)
			return 'cleared'
		})
		const outcome =
			settled.status === 'fulfilled'
				? settled.value
				: isInferError(settled.reason)
					? settled.reason.code
					: 'unexpected'
		const to = (await handle.store.has(validId)) ? 'stored' : 'absent'
		return {
			label: `store/${backend}/${options.from}/${options.event}/${options.identifier}/${options.signal}`,
			subject: {
				surface: 'store',
				backend,
				from: options.from,
				event: options.event,
				identifier: options.identifier,
				signal: options.signal,
			},
			observed: { to, outcome },
		}
	} finally {
		await handle.cleanup()
	}
}

/** Collects deduplicated `MatrixCase` records across every store lifecycle combination. */
export async function collectCheckpointStoreMatrixCases(
	backend: 'file' | 'indexeddb',
	createStore: () => {
		readonly store: CheckpointStoreInterface
		readonly cleanup: () => Promise<void> | void
	},
): Promise<readonly MatrixCase[]> {
	const combinations = CHECKPOINT_MATRIX_PRESENCES.flatMap((from) =>
		CHECKPOINT_MATRIX_EVENTS.flatMap((event) =>
			CHECKPOINT_MATRIX_IDENTIFIERS.flatMap((identifier) =>
				CHECKPOINT_MATRIX_SIGNALS.map((signal) => ({
					from,
					event,
					identifier,
					signal,
				})),
			),
		),
	)
	const cases: MatrixCase[] = []
	for (const entry of combinations) {
		cases.push(await runCheckpointStoreMatrixCase(backend, createStore, entry))
	}
	return filterMatrixDistinct(cases)
}

/** Configures a delegating `BackboneInterface` wrapper for single-pass prefix parity and negative controls. */
export interface WrappedBackboneOptions {
	/** Selects how `prefixes` behaves: delegate, omit, drop `1/(t+1)` divisor, swap depth to `1`, or truncate. */
	readonly mode?: 'delegate' | 'omit' | 'dropDivisor' | 'swapDepth' | 'short'
	/** Receives the token count on every `embed` call. */
	readonly onEmbed?: (tokens: number) => void
	/** Receives the token count and depth on every `prefixes` call. */
	readonly onPrefixes?: (tokens: number, depth: number | undefined) => void
}

/** Wraps a real `BackboneInterface` to record `embed`/`prefixes` calls or inject prefix negative controls. */
export function wrapBackbonePrefixes(
	inner: BackboneInterface,
	options: WrappedBackboneOptions = {},
): BackboneInterface {
	const mode = options.mode ?? 'delegate'
	if (mode === 'omit') {
		return {
			architecture: inner.architecture,
			digest: inner.digest,
			tokenizer: inner.tokenizer,
			strict: inner.strict,
			limit: inner.limit,
			async embed(tokens, depth, signal) {
				options.onEmbed?.(tokens.length)
				return inner.embed(tokens, depth, signal)
			},
			predict(sequence, signal) {
				return inner.predict(sequence, signal)
			},
			generate(sequence, generationOptions, signal) {
				return inner.generate(sequence, generationOptions, signal)
			},
			destroy() {
				return inner.destroy()
			},
		}
	}
	return {
		architecture: inner.architecture,
		digest: inner.digest,
		tokenizer: inner.tokenizer,
		strict: inner.strict,
		limit: inner.limit,
		async embed(tokens, depth, signal) {
			options.onEmbed?.(tokens.length)
			return inner.embed(tokens, depth, signal)
		},
		predict(sequence, signal) {
			return inner.predict(sequence, signal)
		},
		generate(sequence, generationOptions, signal) {
			return inner.generate(sequence, generationOptions, signal)
		},
		destroy() {
			return inner.destroy()
		},
		async prefixes(tokens, prefixOptions) {
			options.onPrefixes?.(tokens.length, prefixOptions?.depth)
			if (mode === 'short') return new Float32Array(inner.architecture.dimension)
			const delegate = inner.prefixes
			if (delegate === undefined) {
				throw new InferError('The wrapped backbone exposes no prefixes method.', {
					code: 'UNSUPPORTED',
				})
			}
			if (mode === 'swapDepth') {
				return delegate.call(inner, tokens, { ...prefixOptions, depth: 1 })
			}
			const clean = await delegate.call(inner, tokens, prefixOptions)
			if (mode === 'delegate') return clean
			const dimension = inner.architecture.dimension
			const broken = new Float32Array(clean.length)
			for (let pos = 0; pos < tokens.length; pos += 1) {
				for (let col = 0; col < dimension; col += 1) {
					broken[pos * dimension + col] = (clean[pos * dimension + col] ?? 0) * (pos + 1)
				}
			}
			return broken
		},
	}
}

/** Wraps a `ByteSourceInterface` to record every slice length read during streaming operations. */
export function wrapRecordingByteSource(
	inner: ByteSourceInterface,
	onRead: (length: number, offset: number) => void,
): ByteSourceInterface {
	return {
		size: inner.size,
		async read(offset, length, signal) {
			onRead(length, offset)
			return inner.read(offset, length, signal)
		},
	}
}

/** Creates an in-memory `CheckpointStoreInterface` for host-independent fine-tuner resume tests. */
export function createMemoryCheckpointStore(): CheckpointStoreInterface & {
	readonly entries: Map<string, Uint8Array<ArrayBuffer>>
} {
	const entries = new Map<string, Uint8Array<ArrayBuffer>>()
	return {
		entries,
		async save(input, signal) {
			checkSignal(signal, 'The checkpoint save')
			checkCheckpointId(input.id)
			const copy = new Uint8Array(input.bytes.byteLength)
			copy.set(input.bytes)
			entries.set(input.id, copy)
		},
		async load(id, signal): Promise<CheckpointEntry | undefined> {
			checkSignal(signal, 'The checkpoint load')
			checkCheckpointId(id)
			const stored = entries.get(id)
			if (stored === undefined) return undefined
			const copy = new Uint8Array(stored.byteLength)
			copy.set(stored)
			return { id, bytes: copy }
		},
		async has(id, signal) {
			checkSignal(signal, 'The checkpoint check')
			checkCheckpointId(id)
			return entries.has(id)
		},
		async list(signal) {
			checkSignal(signal, 'The checkpoint list')
			return [...entries.keys()].toSorted()
		},
		async remove(id, signal) {
			checkSignal(signal, 'The checkpoint remove')
			checkCheckpointId(id)
			entries.delete(id)
		},
		async clear(signal) {
			checkSignal(signal, 'The checkpoint clear')
			entries.clear()
		},
	}
}

/** Holds a valid local-origin `RowProvenance` record for fine-tuning tests. */
export const FINETUNE_LOCAL_PROVENANCE: RowProvenance = Object.freeze({
	source: 'local-unit-fixture',
	licence: 'MIT',
	generator: 'orkestrel-test-local',
	date: '2026-12-01',
	digest: '1'.repeat(64),
})

/** Builds deterministic prompt-completion fine-tuning rows for tiny base models. */
export function buildFinetuneRows(count = 6): readonly FinetuneRow[] {
	const samples: readonly FinetuneRow[] = [
		{
			prompt: 'ask: refund one\nans:',
			completion: ' admit',
			group: 'g1',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		},
		{
			prompt: 'ask: refund two\nans:',
			completion: ' admit',
			group: 'g1',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		},
		{
			prompt: 'ask: hello three\nans:',
			completion: ' refuse',
			group: 'g2',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		},
		{
			prompt: 'ask: hello four\nans:',
			completion: ' refuse',
			group: 'g2',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		},
		{
			prompt: 'ask: receipt five\nans:',
			completion: ' admit',
			group: 'g3',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		},
		{
			prompt: 'ask: weather six\nans:',
			completion: ' refuse',
			group: 'g3',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		},
		{
			prompt: 'ask: cancel seven\nans:',
			completion: ' admit',
			group: 'g4',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		},
		{
			prompt: 'ask: chatter eight\nans:',
			completion: ' refuse',
			group: 'g4',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		},
	]
	return samples.slice(0, Math.min(count, samples.length))
}

/** Holds a live `KernelBackward` alongside its base metadata, context, weights, and teardown hook. */
export interface BackwardTestHandle {
	readonly backward: BackwardInterface
	readonly context: ExecutorContext
	readonly weights: WeightLayout
	readonly architecture: Architecture
	readonly tokenizer: TokenizerInterface
	readonly base: Digest
	readonly destroy: () => Promise<void>
}

/** Creates a live `KernelBackward` over raw GGUF base bytes with deterministic strict mode. */
export async function createKernelBackwardHandle(
	baseBytes: Uint8Array<ArrayBuffer>,
	limit = 64,
): Promise<BackwardTestHandle> {
	const header = readGGUFHeader(baseBytes)
	const architecture = readArchitecture(header.metadata)
	const weights = computeWeightLayout(architecture, limit, header.tensors)
	const executor = createSerialExecutor()
	const pages = Math.ceil(weights.length / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({
		initial: pages,
		maximum: pages,
		shared: executor.shared,
	})
	writeWeights(memory, baseBytes, header, weights)
	const module = compileKernel(true, executor.shared)
	const context: ExecutorContext = {
		memory,
		strict: true,
		architecture,
		limit,
		...(module === undefined ? {} : { module }),
	}
	await executor.start(context)
	const base = await digestBytes(baseBytes)
	const tokenizer = createTokenizer(header.metadata)
	const backward = createKernelBackward({ context, weights, executor, base })
	return {
		backward,
		context,
		weights,
		architecture,
		tokenizer,
		base,
		destroy: async () => {
			await backward.destroy()
			await executor.destroy()
		},
	}
}

/**
 * Builds a full-rank seeded tiny decoder GGUF base for convergence and parity tests, writing the
 * `expert_count` and `expert_used_count` keys when the architecture declares `moe`.
 */
export function buildSeededTinyBase(
	architecture: Architecture = TINY_ARCHITECTURE,
	seed = 7301,
): Uint8Array<ArrayBuffer> {
	const random = seededRandom(seed)
	const { family, delta } = architecture
	const mixers = computeMixers(architecture)
	const names: ReadonlyArray<readonly [name: string, suffix: string]> = [
		['token_embd.weight', 'token_embd.weight'],
		...mixers.flatMap((mixer, layer) =>
			Object.keys(BLOCK_TENSORS[family][mixer]).map((suffix): readonly [string, string] => [
				`blk.${layer}.${suffix}`,
				suffix,
			]),
		),
		['output_norm.weight', 'output_norm.weight'],
	]
	const tensors = names.map(([name, suffix]) => {
		const dimensions = computeTensorDimensions(suffix, architecture)
		const values = Float32Array.from({ length: computeElements(dimensions) }, () =>
			suffix.endsWith('norm.weight')
				? Math.fround(0.95 + 0.1 * random())
				: suffix === 'ssm_a'
					? Math.fround(-0.8 + 0.6 * random())
					: suffix === 'token_embd.weight'
						? Math.fround((random() - 0.5) * 1.4)
						: Math.fround((random() - 0.5) * 0.4),
		)
		return { name, dimensions, values }
	})
	const offsets = tensors
		.slice(0, -1)
		.reduce<readonly number[]>(
			(placed, tensor) => [
				...placed,
				alignOffset((placed.at(-1) ?? 0) + tensor.values.byteLength, GGUF_ALIGNMENT),
			],
			[0],
		)
	const ending = tensors.at(-1)
	const data = new Float32Array(((offsets.at(-1) ?? 0) + (ending?.values.byteLength ?? 0)) / 4)
	for (const [index, tensor] of tensors.entries()) {
		data.set(tensor.values, (offsets[index] ?? 0) / 4)
	}
	const shape: ReadonlyArray<readonly [name: keyof typeof ARCHITECTURE_KEYS, value: number]> = [
		['dimension', architecture.dimension],
		['layers', architecture.layers],
		['queries', architecture.queries],
		['groups', architecture.groups],
		['width', architecture.width],
	]
	const blocks: ReadonlyArray<readonly [name: keyof typeof ARCHITECTURE_KEYS, value: number]> =
		delta === undefined
			? []
			: [
					['head', architecture.head],
					['value', architecture.head],
					['rotary', architecture.rotary],
					['interval', delta.interval],
					['keys', delta.keys],
					['values', delta.values],
					['state', delta.head],
					['inner', delta.values * delta.head],
					['taps', delta.taps],
				]
	const routed: ReadonlyArray<readonly [name: keyof typeof ARCHITECTURE_KEYS, value: number]> =
		architecture.moe === undefined
			? []
			: [
					['experts', architecture.moe.experts],
					['active', architecture.moe.active],
				]
	const recurrent: ReadonlyArray<readonly [string, GGUFValue]> =
		delta === undefined
			? []
			: [
					[
						renderArchitectureKey(family, 'recurrent'),
						{ encoding: 'array', element: 'bool', value: mixers.map((mixer) => mixer === 'delta') },
					],
				]
	const metadata = new Map<string, GGUFValue>([
		[GGUF_KEYS.architecture, { encoding: 'string', value: family }],
		[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
		...shape.map(([name, value]): readonly [string, GGUFValue] => [
			renderArchitectureKey(family, name),
			{ encoding: 'uint32', value },
		]),
		[renderArchitectureKey(family, 'theta'), { encoding: 'float32', value: architecture.theta }],
		[
			renderArchitectureKey(family, 'epsilon'),
			{ encoding: 'float32', value: architecture.epsilon },
		],
		...[...blocks, ...routed].map(([name, value]): readonly [string, GGUFValue] => [
			renderArchitectureKey(family, name),
			{ encoding: 'uint32', value },
		]),
		...recurrent,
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
			offset: offsets[index] ?? 0,
		})),
		new Uint8Array(data.buffer),
	)
}

/** Builds a deterministic `SectionInterface` covering 2D weights, 1D norms, and optional output head. */
export function buildSampleSection(
	architecture: Architecture,
	options: {
		readonly base?: Digest
		readonly includeNorms?: boolean
		readonly includeOutput?: boolean
		readonly includeRecurrent?: boolean
		readonly seed?: number
	} = {},
): SectionInterface {
	const includeNorms = options.includeNorms ?? true
	const random = seededRandom(options.seed ?? 6101)
	const specs: Array<{
		readonly name: string
		readonly layer?: number
		readonly target: SectionTarget
		readonly rows: number
		readonly columns: number
		readonly scale: number
	}> = []
	const mixers = computeMixers(architecture)
	const firstLayer = 0
	const mixer = mixers[firstLayer] ?? 'attention'
	if (mixer === 'attention') {
		const qRows = architecture.queries * architecture.head
		const kRows = architecture.groups * architecture.head
		specs.push(
			{
				name: `blk.${firstLayer}.attn_q.weight`,
				layer: firstLayer,
				target: 'attn_q',
				rows: qRows,
				columns: architecture.dimension,
				scale: 0.08,
			},
			{
				name: `blk.${firstLayer}.attn_k.weight`,
				layer: firstLayer,
				target: 'attn_k',
				rows: kRows,
				columns: architecture.dimension,
				scale: 0.08,
			},
			{
				name: `blk.${firstLayer}.ffn_up.weight`,
				layer: firstLayer,
				target: 'ffn_up',
				rows: architecture.width,
				columns: architecture.dimension,
				scale: 0.08,
			},
		)
		if (includeNorms) {
			specs.push({
				name: `blk.${firstLayer}.attn_norm.weight`,
				layer: firstLayer,
				target: 'attn_norm',
				rows: 1,
				columns: architecture.dimension,
				scale: 0.25,
			})
		}
	} else {
		const delta = architecture.delta
		const keys = delta?.keys ?? architecture.groups
		const values = delta?.values ?? architecture.queries
		const deltaHead = delta?.head ?? architecture.head
		const qkvRows = (2 * keys + values) * deltaHead
		specs.push(
			{
				name: `blk.${firstLayer}.attn_qkv.weight`,
				layer: firstLayer,
				target: 'attn_qkv',
				rows: qkvRows,
				columns: architecture.dimension,
				scale: 0.08,
			},
			{
				name: `blk.${firstLayer}.ssm_out.weight`,
				layer: firstLayer,
				target: 'ssm_out',
				rows: architecture.dimension,
				columns: values * deltaHead,
				scale: 0.08,
			},
		)
		if (includeNorms) {
			specs.push({
				name: `blk.${firstLayer}.attn_norm.weight`,
				layer: firstLayer,
				target: 'attn_norm',
				rows: 1,
				columns: architecture.dimension,
				scale: 0.25,
			})
		}
		if (options.includeRecurrent === true) {
			const taps = delta?.taps ?? 4
			specs.push(
				{
					name: `blk.${firstLayer}.ssm_a`,
					layer: firstLayer,
					target: 'ssm_a',
					rows: 1,
					columns: values,
					scale: 0.25,
				},
				{
					name: `blk.${firstLayer}.ssm_conv1d.weight`,
					layer: firstLayer,
					target: 'ssm_conv1d',
					rows: qkvRows,
					columns: taps,
					scale: 0.1,
				},
			)
		}
	}
	if (options.includeOutput === true) {
		specs.push({
			name: 'output.weight',
			target: 'output',
			rows: architecture.vocabulary,
			columns: architecture.dimension,
			scale: 0.05,
		})
	}
	const entries: SectionEntry[] = specs.map((spec) => ({
		name: spec.name,
		...(spec.layer === undefined ? {} : { layer: spec.layer }),
		target: spec.target,
		rows: spec.rows,
		columns: spec.columns,
		values: Float32Array.from({ length: spec.rows * spec.columns }, () =>
			Math.fround((random() - 0.5) * 2 * spec.scale),
		),
	}))
	return new Section({
		digest: '0'.repeat(64),
		family: architecture.family,
		base: options.base ?? '0'.repeat(64),
		entries,
	})
}

/** Holds a 32-dimension tiny llama architecture used for 20-step convergence and cross-host parity. */
export const CONVERGENCE_LLAMA_ARCHITECTURE: Architecture = Object.freeze({
	...TINY_ARCHITECTURE,
	dimension: 32,
	width: 64,
	queries: 4,
	groups: 2,
	head: 8,
	rotary: 8,
})

/** Holds a 32-dimension tiny qwen35 hybrid architecture used for 20-step convergence and cross-host parity. */
export const CONVERGENCE_QWEN35_ARCHITECTURE: Architecture = Object.freeze({
	...TINY_HYBRID_ARCHITECTURE,
	dimension: 32,
	width: 64,
	queries: 4,
	groups: 2,
	head: 8,
	rotary: 4,
	delta: Object.freeze({
		interval: 2,
		keys: 2,
		values: 4,
		head: 8,
		taps: 4,
	}),
})

/** Flattens all float parameters of an adapter or section into one vector for cosine comparisons. */
export function flattenArtifactParameters(
	artifact: AdapterInterface | SectionInterface,
): Float32Array {
	const arrays =
		'pairs' in artifact
			? artifact.pairs.flatMap((pair) => [pair.down, pair.up])
			: artifact.entries.map((entry) => entry.values)
	const total = arrays.reduce((sum, values) => sum + values.length, 0)
	const out = new Float32Array(total)
	arrays.reduce((offset, values) => {
		out.set(values, offset)
		return offset + values.length
	}, 0)
	return out
}

/** Lists `surface` values governed by `trainer.md`. */
export const TRAINER_MATRIX_SURFACES = Object.freeze(['finetune', 'calibrate'] as const)
/** Lists `mode` values governed by `trainer.md`. */
export const TRAINER_MATRIX_MODES = Object.freeze(['adapter', 'section'] as const)
/** Lists `rotation` values governed by `trainer.md`. */
export const TRAINER_MATRIX_ROTATIONS = Object.freeze(['static', 'lisa'] as const)
/** Lists `host` values governed by `trainer.md`. */
export const TRAINER_MATRIX_HOSTS = Object.freeze(['cpu', 'webgpu'] as const)
/** Lists `resume` values governed by `trainer.md`. */
export const TRAINER_MATRIX_RESUMES = Object.freeze([
	'fresh',
	'matching',
	'base',
	'dataset',
] as const)
/** Lists `provenance` values governed by `trainer.md`. */
export const TRAINER_MATRIX_PROVENANCES = Object.freeze(['clean', 'hosted'] as const)
/** Lists `calibration` values governed by `trainer.md`. */
export const TRAINER_MATRIX_CALIBRATIONS = Object.freeze(['safe', 'unsafe'] as const)
/** Lists `signal` values governed by `trainer.md`. */
export const TRAINER_MATRIX_SIGNALS = Object.freeze(['active', 'aborted', 'destroyed'] as const)

/** Defines spoken-prose grounding rules audited against `trainer.md`. */
export const TRAINER_MATRIX_SPOKEN_RULES: ReadonlyArray<
	readonly [pattern: RegExp, fields: readonly string[]]
> = Object.freeze([
	[/\bLISA\b|\bstatic\b/u, ['rotation']],
	[/\bhosted-model provenance\b|\bclean provenance\b/iu, ['provenance']],
	[/\bbase or dataset digest\b|\bmatching\b|\bfresh\b/iu, ['resume']],
	[/\babort signal\b|\bsignal is active\b|\bdestroyed\b/iu, ['signal']],
	[/\bzero-flip\b|\bevery candidate\b/iu, ['calibration']],
])

/** Defines spoken-prose grounding rules audited against `preference.md`. */
export const PREFERENCE_SPOKEN_RULES: ReadonlyArray<
	readonly [pattern: RegExp, fields: readonly string[]]
> = Object.freeze([
	[/\brewrite rule\b|\bevery rule\b/iu, ['rules']],
	[/\bclean origin\b|\bhosted-model\b/iu, ['provenance']],
	[/\bno sealed overlap\b|\boverlapping sealed\b/iu, ['overlap']],
	[/\bswapped repeat consistency\b/iu, ['repeat']],
	[/\bbias and control bars\b|\bbias or control bar\b/iu, ['head']],
	[/\bkeep-set wager\b/iu, ['wager']],
	[/\bstandalone adapter\b/iu, ['alone']],
	[/\bexact stack\b|\bexact additive stack\b/iu, ['stack']],
	[/\borthogonalized merge\b/iu, ['orthogonal']],
	[/\bshuffled control arm\b/iu, ['control']],
])

/** Carries a precomputed 2-step checkpoint and 4-step uninterrupted reference for one `(mode, rotation)` pair. */
export interface TrainerMatrixSeed {
	/** Holds the step-2 GGUF checkpoint bytes. */
	readonly checkpoint: Uint8Array<ArrayBuffer>
	/** Holds the uninterrupted 4-step output bytes. */
	readonly reference: Uint8Array<ArrayBuffer>
}

/** Configures `collectTrainerMatrixCases` across CPU or WebGPU backward hosts. */
export interface TrainerMatrixCollectOptions {
	/** Holds the backward execution host (`'cpu'` or `'webgpu'`). Default: `'cpu'`. */
	readonly host?: 'cpu' | 'webgpu'
	/** Creates a live backward handle over `baseBytes`. Default: `createKernelBackwardHandle`. */
	readonly createHandle?: (baseBytes: Uint8Array<ArrayBuffer>) => Promise<BackwardTestHandle>
	/** Whether to include `calibrateAdapter` cells (`trainer-14`..`trainer-17`). Default: `true`. */
	readonly includeCalibrate?: boolean
}

/** Builds mode and section/adapter options for one `trainer.md` finetune cell. */
export function buildTrainerMatrixModeOptions(
	mode: 'adapter' | 'section',
	rotation: 'static' | 'lisa',
): Partial<FinetunerOptions> {
	return mode === 'adapter'
		? {
				adapter: { rank: 2, alpha: 4, targets: ['attn_q'] },
				...(rotation === 'lisa'
					? { section: { blocks: 1, interval: 2, targets: ['ffn_down'] } }
					: {}),
			}
		: {
				section:
					rotation === 'lisa'
						? { blocks: 1, interval: 2, targets: ['ffn_down'], norms: true }
						: { layers: [0], targets: ['ffn_down'], norms: true },
			}
}

/** Computes the step-2 checkpoint and uninterrupted 4-step reference bytes on the supplied backward handle. */
export async function buildTrainerMatrixSeed(options: {
	readonly mode: 'adapter' | 'section'
	readonly rotation: 'static' | 'lisa'
	readonly handle: BackwardTestHandle
	readonly rows: readonly FinetuneRow[]
}): Promise<TrainerMatrixSeed> {
	const modeOptions = buildTrainerMatrixModeOptions(options.mode, options.rotation)
	const refRun = await new Finetuner({
		mode: options.mode,
		backward: options.handle.backward,
		tokenizer: options.handle.tokenizer,
		architecture: options.handle.architecture,
		base: options.handle.base,
		rows: options.rows,
		...modeOptions,
		optimizer: { rate: 0.01, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
		loop: { epochs: 4, batch: 2, steps: 4, seed: 13 },
	}).execute()

	const store = createMemoryCheckpointStore()
	const seedFinetuner = new Finetuner({
		mode: options.mode,
		backward: options.handle.backward,
		tokenizer: options.handle.tokenizer,
		architecture: options.handle.architecture,
		base: options.handle.base,
		rows: options.rows,
		...modeOptions,
		optimizer: { rate: 0.01, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
		loop: { epochs: 4, batch: 2, steps: 4, seed: 13 },
		checkpoint: { store, id: 'matrix-ckpt', every: 2 },
	})
	const stopAtTwo = new AbortController()
	seedFinetuner.emitter.on('checkpoint', (event) => {
		if (event.step === 2) stopAtTwo.abort()
	})
	await captureProduction(() => seedFinetuner.execute(stopAtTwo.signal))
	const stored = requireValue(await store.load('matrix-ckpt'))
	return { checkpoint: stored.bytes, reference: refRun.bytes }
}

/** Runs one live `Finetuner` matrix cell for `trainer.md` on the selected host (`cpu` or `webgpu`). */
export async function runTrainerFinetuneMatrixCase(options: {
	readonly mode: 'adapter' | 'section'
	readonly rotation: 'static' | 'lisa'
	readonly host: 'cpu' | 'webgpu'
	readonly resume: 'fresh' | 'matching' | 'base' | 'dataset'
	readonly provenance: 'clean' | 'hosted'
	readonly signal: 'active' | 'aborted' | 'destroyed'
	readonly handle?: BackwardTestHandle
	readonly createHandle?: (baseBytes: Uint8Array<ArrayBuffer>) => Promise<BackwardTestHandle>
	readonly seed?: TrainerMatrixSeed
}): Promise<MatrixCase> {
	const baseBytes = buildTinyBase()
	const factory = options.createHandle ?? createKernelBackwardHandle
	const ownedHandle = options.handle === undefined ? await factory(baseBytes) : undefined
	const handle = options.handle ?? requireValue(ownedHandle)
	const cleanRows = buildFinetuneRows(4)
	const rows =
		options.provenance === 'hosted'
			? [
					{
						prompt: 'q:',
						completion: ' a',
						provenance: { ...FINETUNE_LOCAL_PROVENANCE, generator: 'gpt-4o' },
					},
				]
			: cleanRows
	const subject: MatrixSubject = {
		surface: 'finetune',
		mode: options.mode,
		rotation: options.rotation,
		host: options.host,
		resume: options.resume,
		provenance: options.provenance,
		signal: options.signal,
	}
	const label = `finetune/${options.mode}/${options.rotation}/${options.host}/${options.resume}/${options.provenance}/${options.signal}`
	const modeOptions = buildTrainerMatrixModeOptions(options.mode, options.rotation)

	try {
		const store = createMemoryCheckpointStore()
		const needsSeed =
			options.resume !== 'fresh' &&
			!(options.mode === 'adapter' && options.rotation === 'lisa') &&
			options.provenance === 'clean'
		const seed = needsSeed
			? (options.seed ??
				(await buildTrainerMatrixSeed({
					mode: options.mode,
					rotation: options.rotation,
					handle,
					rows: cleanRows,
				})))
			: undefined
		if (seed !== undefined) {
			const checkpointBytes =
				options.resume === 'base'
					? buildCheckpointGGUF({
							...(await readCheckpointGGUF(new MemorySource(seed.checkpoint))),
							base: 'f'.repeat(64),
						})
					: seed.checkpoint
			await store.save({ id: 'matrix-ckpt', bytes: checkpointBytes })
		}

		const runRows =
			options.resume === 'dataset' && options.provenance === 'clean' ? buildFinetuneRows(6) : rows

		if (options.signal === 'destroyed' && ownedHandle !== undefined) {
			await ownedHandle.backward.destroy()
		}

		const controller = new AbortController()
		const settled = await captureProduction(async () => {
			const finetuner = new Finetuner({
				mode: options.mode,
				backward: handle.backward,
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
				rows: runRows,
				...modeOptions,
				optimizer: { rate: 0.01, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
				loop: { epochs: 4, batch: 2, steps: 4, seed: 13 },
				...(options.resume === 'fresh'
					? {}
					: { checkpoint: { store, id: 'matrix-ckpt', every: 2, resume: true } }),
			})
			if (options.signal === 'aborted') {
				finetuner.emitter.on('step', () => {
					controller.abort()
				})
			}
			return finetuner.execute(controller.signal)
		})

		const outcome =
			settled.status === 'rejected'
				? isInferError(settled.reason)
					? settled.reason.code
					: 'unexpected'
				: options.resume === 'matching'
					? seed !== undefined &&
						settled.value.bytes.byteLength === seed.reference.byteLength &&
						settled.value.bytes.every((byte, index) => byte === seed.reference[index])
						? 'resumed'
						: 'drifted'
					: 'converged'

		return { label, subject, observed: { outcome } }
	} finally {
		if (ownedHandle !== undefined) {
			await ownedHandle.destroy()
		}
	}
}

/** Runs one live `calibrateAdapter` matrix cell for `trainer.md`. */
export async function runTrainerCalibrateMatrixCase(options: {
	readonly calibration: 'safe' | 'unsafe'
	readonly signal: 'active' | 'aborted' | 'destroyed'
}): Promise<MatrixCase> {
	const adapter = buildSampleAdapter(TINY_ARCHITECTURE, { rank: 2, alpha: 4 })
	const backbone = await createBackbone(new MemorySource(buildTinyBase()), {
		executor: createSerialExecutor(),
		strict: true,
	})
	const rows = [
		{ state: 'user: refund one', label: 'a', group: 'g1' },
		{ state: 'user: refund two', label: 'b', group: 'g1' },
		{ state: 'user: chatter one', label: 'a', group: 'g2' },
		{ state: 'user: chatter two', label: 'b', group: 'g2' },
	]
	try {
		if (options.signal === 'destroyed') await backbone.destroy()
		const controller = new AbortController()
		const calls = createRecorder<readonly [number]>()
		const settled = await captureProduction(() =>
			calibrateAdapter({
				adapter,
				rows,
				folds: 2,
				scales: [0.5, 1],
				baseline: ['a', 'b'],
				signal: controller.signal,
				evaluate: async (scaled, held) => {
					calls.handler(scaled.scale)
					if (options.signal === 'destroyed') {
						await backbone.predict([1, 2])
					}
					if (options.signal === 'aborted' && calls.count === 1) {
						controller.abort()
					}
					if (options.calibration === 'safe') {
						return {
							predictions: scaled.scale === 0.5 ? held.map((row) => row.label) : ['b', 'a'],
						}
					}
					return { predictions: ['b', 'a'] }
				},
			}),
		)
		const outcome =
			settled.status === 'rejected'
				? isInferError(settled.reason)
					? settled.reason.code
					: 'unexpected'
				: settled.value.safe
					? 'safe'
					: 'fallback'
		return {
			label: `calibrate/${options.calibration}/${options.signal}`,
			subject: {
				surface: 'calibrate',
				calibration: options.calibration,
				signal: options.signal,
			},
			observed: { outcome },
		}
	} finally {
		await backbone.destroy()
	}
}

/** Collects deduplicated live `MatrixCase` records covering `trainer.md` on the selected host. */
export async function collectTrainerMatrixCases(
	options: TrainerMatrixCollectOptions = {},
): Promise<readonly MatrixCase[]> {
	const host = options.host ?? 'cpu'
	const factory = options.createHandle ?? createKernelBackwardHandle
	const includeCalibrate = options.includeCalibrate ?? true
	const baseBytes = buildTinyBase()
	const cleanRows = buildFinetuneRows(4)
	const activeHandle = await factory(baseBytes)
	const destroyedHandle = await factory(baseBytes)
	try {
		await destroyedHandle.backward.destroy()
		const seeds = new Map<string, TrainerMatrixSeed>()
		for (const [mode, rotation] of [
			['adapter', 'static'] as const,
			['section', 'static'] as const,
			['section', 'lisa'] as const,
		]) {
			seeds.set(
				`${mode}:${rotation}`,
				await buildTrainerMatrixSeed({ mode, rotation, handle: activeHandle, rows: cleanRows }),
			)
		}
		const finetuneCombos = TRAINER_MATRIX_MODES.flatMap((mode) =>
			TRAINER_MATRIX_ROTATIONS.flatMap((rotation) =>
				TRAINER_MATRIX_RESUMES.flatMap((resume) =>
					TRAINER_MATRIX_PROVENANCES.flatMap((provenance) =>
						TRAINER_MATRIX_SIGNALS.map((signal) => ({
							mode,
							rotation,
							host,
							resume,
							provenance,
							signal,
						})),
					),
				),
			),
		)
		const cases: MatrixCase[] = []
		for (const combo of finetuneCombos) {
			const seed = seeds.get(`${combo.mode}:${combo.rotation}`)
			cases.push(
				await runTrainerFinetuneMatrixCase({
					...combo,
					handle: combo.signal === 'destroyed' ? destroyedHandle : activeHandle,
					...(seed === undefined ? {} : { seed }),
				}),
			)
		}
		if (includeCalibrate) {
			const calibrateCombos = TRAINER_MATRIX_CALIBRATIONS.flatMap((calibration) =>
				TRAINER_MATRIX_SIGNALS.map((signal) => ({ calibration, signal })),
			)
			for (const combo of calibrateCombos) {
				cases.push(await runTrainerCalibrateMatrixCase(combo))
			}
		}
		return filterMatrixDistinct(cases)
	} finally {
		await destroyedHandle.destroy()
		await activeHandle.destroy()
	}
}

/** Creates an in-memory checkpoint store whose `save` method always rejects. */
export function createFailingCheckpointStore(): CheckpointStoreInterface {
	const baseStore = createMemoryCheckpointStore()
	return {
		...baseStore,
		save(): Promise<void> {
			return Promise.reject(new Error('save failed'))
		},
	}
}

/** Wraps a checkpoint store so every `save` rejects with a `QuotaExceededError`, as a full origin does. */
export function createQuotaCheckpointStore(
	baseStore: CheckpointStoreInterface,
): CheckpointStoreInterface {
	return {
		...baseStore,
		save(): Promise<void> {
			return Promise.reject(new DOMException('The quota has been exceeded.', 'QuotaExceededError'))
		},
	}
}

/** Wraps a `BackwardInterface` so `export` always rejects while forwarding every other method. */
export function wrapFailingExportBackward(inner: BackwardInterface): BackwardInterface {
	return {
		configure: (plan) => inner.configure(plan),
		zero: () => inner.zero(),
		accumulate: (example, signal) => inner.accumulate(example, signal),
		batch: (examples, signal) => inner.batch(examples, signal),
		step: (update, signal) => inner.step(update, signal),
		measure: (update, signal) => inner.measure(update, signal),
		snapshot: (signal) => inner.snapshot(signal),
		restore: (states, signal) => inner.restore(states, signal),
		export(): Promise<AdapterOptions | SectionOptions> {
			return Promise.reject(new Error('export failed'))
		},
		destroy: () => inner.destroy(),
	}
}

/** Wraps a `BackwardInterface` so `batch` accumulates spans sequentially for parity checks. */
export function createSequentialBatchProxy(inner: BackwardInterface): BackwardInterface {
	return {
		configure: (plan) => inner.configure(plan),
		zero: () => inner.zero(),
		accumulate: (example, signal) => inner.accumulate(example, signal),
		async batch(
			examples: readonly TokenSpan[],
			signal?: AbortSignal,
		): Promise<readonly StepReading[]> {
			const readings: StepReading[] = []
			for (const example of examples) {
				readings.push(await inner.accumulate(example, signal))
			}
			return readings
		},
		step: (update, signal) => inner.step(update, signal),
		measure: (update, signal) => inner.measure(update, signal),
		snapshot: (signal) => inner.snapshot(signal),
		restore: (states, signal) => inner.restore(states, signal),
		export: (signal) => inner.export(signal),
		destroy: () => inner.destroy(),
	}
}

/** Wraps a `BackwardInterface` and counts `accumulate` vs `batch` calls. */
export function createCountingBatchProxy(
	inner: BackwardInterface,
	counts: { accumulate: number; batch: number },
): BackwardInterface {
	return {
		configure: (plan) => inner.configure(plan),
		zero: () => inner.zero(),
		accumulate(example, signal) {
			counts.accumulate += 1
			return inner.accumulate(example, signal)
		},
		batch(examples, signal) {
			counts.batch += 1
			return inner.batch(examples, signal)
		},
		step: (update, signal) => inner.step(update, signal),
		measure: (update, signal) => inner.measure(update, signal),
		snapshot: (signal) => inner.snapshot(signal),
		restore: (states, signal) => inner.restore(states, signal),
		export: (signal) => inner.export(signal),
		destroy: () => inner.destroy(),
	}
}

/** Creates a `FinetunerSectionOptions` object whose own option getters each throw if read twice. */
export function createSingleReadSection(): FinetunerSectionOptions {
	const reads = createRecorder<readonly [string]>()
	const section: FinetunerSectionOptions = {}
	const values: Readonly<Record<keyof FinetunerSectionOptions, unknown>> = {
		blocks: 1,
		interval: 2,
		targets: ['ffn_down'],
		layers: [0],
		norms: false,
		format: 'BF16',
		stochastic: true,
		seed: 7,
	}
	for (const [key, value] of Object.entries(values)) {
		Object.defineProperty(section, key, {
			enumerable: true,
			get(): unknown {
				reads.handler(key)
				if (reads.calls.filter(([seen]) => seen === key).length > 1) {
					throw new Error(`${key} read more than once`)
				}
				return value
			},
		})
	}
	return section
}

/** Provides an object whose `toString()` throws an `Error` for testing argument coercion safety. */
export const THROWING_TO_STRING_VALUE = Object.freeze({
	toString(): string {
		throw new Error('boom')
	},
})

/** Creates a shallow copy of an array whose `Symbol.iterator` getter throws when spread or iterated. */
export function createThrowingIterableArray<T>(
	values: readonly T[],
	message: string,
): readonly T[] {
	const copy: T[] = [...values]
	Object.defineProperty(copy, Symbol.iterator, {
		configurable: true,
		get(): never {
			throw new Error(message)
		},
	})
	return copy
}

/** Returns a shallow clone of `options` with an arbitrary unvalidated `section` value attached. */
export function buildOptionsWithRawSection(
	base: FinetunerOptions,
	section: unknown,
): FinetunerOptions {
	const copy: FinetunerOptions = { ...base }
	Reflect.set(copy, 'section', section)
	return copy
}

/** Builds section-mode `FinetunerOptions` for one backward handle, row list, and section config. */
export function buildSectionFinetunerOptions(
	handle: Awaited<ReturnType<typeof createKernelBackwardHandle>>,
	rows: readonly FinetuneRow[],
	section: FinetunerSectionOptions,
	backward?: BackwardInterface,
): FinetunerOptions {
	return {
		mode: 'section',
		backward: backward ?? handle.backward,
		tokenizer: handle.tokenizer,
		architecture: handle.architecture,
		base: handle.base,
		rows,
		section,
		optimizer: { rate: 0.015, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
		loop: { epochs: 4, batch: 2, steps: 4, seed: 59 },
	}
}

/**
 * Holds the tiny routed decoder the 3D expert proofs load: 16 wide, 2 blocks, 2 query heads of 8
 * lanes over 1 key-value head, 4 experts of width 16 with 2 active per token, and the 256 byte tokens.
 */
export const TINY_MOE_ARCHITECTURE: Architecture = Object.freeze({
	family: 'granitemoe',
	dimension: 16,
	layers: 2,
	queries: 2,
	groups: 1,
	head: 8,
	rotary: 8,
	width: 16,
	vocabulary: 256,
	theta: 10_000,
	epsilon: Math.fround(1e-5),
	moe: Object.freeze({ experts: 4, active: 2 }),
})

/**
 * Builds a deterministic seeded `Adapter` with one pair per requested target on every layer, giving
 * each 3D expert target an expert-major `[experts, rank, columns]` `down` and `[experts, rows, rank]`
 * `up` and its `experts` count. Default targets: the three stacked expert projections.
 */
export function buildStackedAdapter(
	architecture: Architecture,
	options: {
		readonly rank?: number
		readonly alpha?: number
		readonly seed?: number
		readonly targets?: readonly AdapterTarget[]
	} = {},
): AdapterInterface {
	const rank = options.rank ?? 2
	const alpha = options.alpha ?? rank * 2
	const random = seededRandom(options.seed ?? 4301)
	const targets: readonly AdapterTarget[] = options.targets ?? [
		'ffn_gate_exps',
		'ffn_up_exps',
		'ffn_down_exps',
	]
	const layers = Array.from({ length: architecture.layers }, (_, layer) => layer)
	const pairs = layers.flatMap((layer) =>
		targets.map((target): AdapterPair => {
			const extents = computeTensorDimensions(`${target}.weight`, architecture)
			const [columns = 1, rows = 1, experts] = extents
			const spec = ADAPTER_TARGET_SPECS[target]
			return {
				name: `blk.${layer}.${target}.weight`,
				layer,
				group: spec.group,
				slot: spec.slot,
				target,
				columns,
				rows,
				rank,
				alpha,
				down: Float32Array.from({ length: (experts ?? 1) * rank * columns }, () =>
					Math.fround((random() - 0.5) * 0.4),
				),
				up: Float32Array.from({ length: (experts ?? 1) * rows * rank }, () =>
					Math.fround((random() - 0.5) * 0.4),
				),
				...(experts === undefined ? {} : { experts }),
			}
		}),
	)
	return new Adapter({ digest: '1'.repeat(64), family: architecture.family, alpha, pairs })
}

/** Extracts one expert's 2D LoRA pair from a 3D expert pair as views over its `down` and `up` slices. */
export function extractExpertPair(pair: AdapterPair, expert: number): AdapterPair {
	const { name, layer, group, slot, target, columns, rows, rank, alpha } = pair
	return {
		name,
		layer,
		group,
		slot,
		target,
		columns,
		rows,
		rank,
		alpha,
		down: pair.down.subarray(expert * rank * columns, (expert + 1) * rank * columns),
		up: pair.up.subarray(expert * rows * rank, (expert + 1) * rows * rank),
	}
}

/**
 * Builds a deterministic seeded `SectionInterface` replacing block 0's 1D `ffn_norm` gain and its
 * three 3D expert stacks, each stack carrying its `experts` count.
 */
export function buildStackedSection(architecture: Architecture, seed = 4401): SectionInterface {
	const random = seededRandom(seed)
	const targets: readonly SectionTarget[] = [
		'ffn_norm',
		'ffn_gate_exps',
		'ffn_up_exps',
		'ffn_down_exps',
	]
	const entries = targets.map((target): SectionEntry => {
		const [columns = 1, rows = 1, experts] = computeTensorDimensions(
			`${target}.weight`,
			architecture,
		)
		return {
			name: `blk.0.${target}.weight`,
			layer: 0,
			target,
			rows,
			columns,
			values: Float32Array.from({ length: (experts ?? 1) * rows * columns }, () =>
				Math.fround(1 + (random() - 0.5) * 0.5),
			),
			...(experts === undefined ? {} : { experts }),
		}
	})
	return new Section({ digest: '3'.repeat(64), family: architecture.family, entries })
}

/** Creates a `ThreadHostInterface` boundary stub whose start completion and atomics slots are driven explicitly. */
export function createControlledThreadHost(size: number): {
	readonly host: ThreadHostInterface
	readonly calls: readonly string[]
	releaseStart(): void
	markReady(): void
	markIdle(): void
} {
	const calls: string[] = []
	const controls = new Set<Int32Array>()
	const startGate = Promise.withResolvers<void>()
	return {
		calls,
		releaseStart(): void {
			startGate.resolve()
		},
		markReady(): void {
			for (const control of controls) Atomics.store(control, FIT_SLOTS.ready, size)
		},
		markIdle(): void {
			for (const control of controls) {
				Atomics.store(control, FIT_SLOTS.idle, size)
				Atomics.notify(control, FIT_SLOTS.idle)
			}
		},
		host: {
			size,
			async start(_program, setup): Promise<void> {
				calls.push('start')
				controls.add(new Int32Array(readSharedBuffer(setup, 'control')))
				await startGate.promise
			},
			wait(): void {
				calls.push('wait')
			},
			async destroy(): Promise<void> {
				calls.push('destroy')
			},
		},
	}
}

/** Wraps a `CheckpointStoreInterface` so `save` signals entry and pauses until `release` is called. */
export function createGatedCheckpointStore(baseStore: CheckpointStoreInterface): {
	readonly store: CheckpointStoreInterface
	readonly entered: Promise<void>
	release(): void
} {
	const enteredGate = Promise.withResolvers<void>()
	const releaseGate = Promise.withResolvers<void>()
	return {
		entered: enteredGate.promise,
		release(): void {
			releaseGate.resolve()
		},
		store: {
			...baseStore,
			async save(entry, signal): Promise<void> {
				enteredGate.resolve()
				await releaseGate.promise
				await baseStore.save(entry, signal)
			},
		},
	}
}

/** Builds a synthetic GGUF carrying a 2-cluster anisotropic `token_embd.weight` in `F32` or `BF16`. */
export function buildStaticEmbeddingGGUF(format: 'F32' | 'BF16'): Uint8Array {
	const words = [
		'valve',
		'pump',
		'pipe',
		'pressure',
		'flow',
		'sensor',
		'ledger',
		'invoice',
		'audit',
		'budget',
		'credit',
		'balance',
		'note',
		'memo',
		'page',
		'list',
	]
	const baseTokens = buildByteTable()
	const tokens = [...baseTokens, ...words]
	const width = 16
	const vocab = tokens.length
	const raw = new Float32Array(vocab * width)
	const prng = seededRandom(77)
	const rowState = { r: 0 }
	while (rowState.r < vocab) {
		const wordIdx = rowState.r - baseTokens.length
		const cluster = wordIdx >= 0 && wordIdx < 6 ? 1 : wordIdx >= 6 && wordIdx < 12 ? -1 : 0
		const colState = { c: 0 }
		while (colState.c < width) {
			const common = 8.0
			const semantic =
				colState.c === 0 ? cluster * 3.0 : colState.c === 1 ? (wordIdx % 2 === 0 ? 0.8 : -0.8) : 0
			const drift = colState.c === 2 ? cluster * 2.0 : 0
			const noise = (prng() - 0.5) * 0.25
			raw[rowState.r * width + colState.c] = common + semantic + drift + noise
			colState.c += 1
		}
		rowState.r += 1
	}
	const byteData =
		format === 'F32'
			? new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength)
			: new Uint8Array(raw.length * 2)
	if (format === 'BF16') {
		const scratch = new DataView(new ArrayBuffer(4))
		const view = new DataView(byteData.buffer, byteData.byteOffset, byteData.byteLength)
		const idxState = { i: 0 }
		while (idxState.i < raw.length) {
			scratch.setFloat32(0, raw[idxState.i] ?? 0, true)
			const bits = scratch.getUint32(0, true)
			const rounded = (bits + 0x7fff + ((bits >>> 16) & 1)) >>> 16
			view.setUint16(idxState.i * 2, rounded, true)
			idxState.i += 1
		}
	}
	const metadata = new Map<string, GGUFValue>([
		[GGUF_KEYS.architecture, { encoding: 'string', value: 'llama' }],
		[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
		[GGUF_KEYS.model, { encoding: 'string', value: 'gpt2' }],
		[GGUF_KEYS.pre, { encoding: 'string', value: 'gpt-2' }],
		[GGUF_KEYS.tokens, { encoding: 'array', element: 'string', value: tokens }],
		[GGUF_KEYS.merges, { encoding: 'array', element: 'string', value: [] }],
	])
	return buildGGUF(
		metadata,
		[{ name: 'token_embd.weight', dimensions: [width, vocab], format, offset: 0 }],
		byteData,
	)
}
