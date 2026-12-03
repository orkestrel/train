// Step 7a bottleneck collector: runs a tiny deterministic base through every boundary the train
// package times or scores and prints one JSON reading.
//   - Finetuner: all six TRAIN_METRICS (step, accumulate, update, rotation, checkpoint, export)
//   - Trainer + Head: expected calibration error (ECE) and Brier score
//   - calibrateAdapter with a FlipWager: rows, evidence, rejected per scale
//   - traceSections: empirical-Fisher trace and coherence
//   - Venn-Abers width: PRUNE ruling from studies/generators/rehearseVenn.ts
//   - Q8_0 mergeGGUF SR & BF16 LISA re-read (#18): PRUNE ruling from studies/generators/rehearseQ80.ts & Track B trigger
// Build first, then run from the repository root:
//   node --experimental-strip-types studies/collectBottlenecks.ts

import type { JudgeQuestion } from '@orkestrel/agent'
import type {
	Architecture,
	BackwardInterface,
	ExecutorContext,
	GGUFValue,
	TokenizerInterface,
} from '@orkestrel/infer'
import type {
	CheckpointEntry,
	CheckpointStoreInterface,
	FinetuneRow,
	TrainerRow,
	TrainMetricName,
} from '@orkestrel/train'
import {
	alignOffset,
	BLOCK_TENSORS,
	buildByteTable,
	buildGGUF,
	compileKernel,
	computeElements,
	computeMixers,
	computeTensorDimensions,
	computeWeightLayout,
	createBackbone,
	createHead,
	createKernelBackward,
	createSerialExecutor,
	createTokenizer,
	digestBytes,
	GGUF_ALIGNMENT,
	GGUF_KEYS,
	MEMORY_PAGE,
	MemorySource,
	readArchitecture,
	readGGUFHeader,
	renderArchitectureKey,
	writeWeights,
} from '@orkestrel/infer'
import {
	admitFinetuneRows,
	calibrateAdapter,
	Finetuner,
	TRAIN_METRICS,
	traceSections,
	Trainer,
} from '@orkestrel/train'

const BOTTLENECK_ARCHITECTURE: Architecture = Object.freeze({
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

const BOTTLENECK_PROVENANCE = Object.freeze({
	source: 'local',
	licence: 'MIT',
	generator: 'human',
	date: '2026-12-03',
	digest: '0'.repeat(64),
})

const BOTTLENECK_QUESTION: JudgeQuestion = Object.freeze({
	form: 'choice',
	instructions: 'Does the request ask for a refund?',
	criteria: {
		met: 'The request asks for a refund.',
		unmet: 'The request asks for something else.',
	},
})

const BOTTLENECK_BINS = 5

interface BottleneckHandle {
	readonly backward: BackwardInterface
	readonly tokenizer: TokenizerInterface
	readonly architecture: Architecture
	readonly base: string
	readonly destroy: () => Promise<void>
}

function buildBottleneckBase(architecture: Architecture): Uint8Array<ArrayBuffer> {
	const family = architecture.family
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
	tensors.forEach((tensor, index) => data.set(tensor.values, (offsets[index] ?? 0) / 4))
	const shape: ReadonlyArray<
		readonly [name: Parameters<typeof renderArchitectureKey>[1], value: number]
	> = [
		['dimension', architecture.dimension],
		['layers', architecture.layers],
		['queries', architecture.queries],
		['groups', architecture.groups],
		['width', architecture.width],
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

async function openBottleneckBackward(bytes: Uint8Array<ArrayBuffer>): Promise<BottleneckHandle> {
	const header = readGGUFHeader(bytes)
	const architecture = readArchitecture(header.metadata)
	const weights = computeWeightLayout(architecture, 64, header.tensors)
	const executor = createSerialExecutor()
	const pages = Math.ceil(weights.length / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: executor.shared })
	writeWeights(memory, bytes, header, weights)
	const module = compileKernel(true, executor.shared)
	const context: ExecutorContext = {
		memory,
		strict: true,
		architecture,
		limit: 64,
		...(module === undefined ? {} : { module }),
	}
	await executor.start(context)
	const base = await digestBytes(bytes)
	const backward = createKernelBackward({ context, weights, executor, base })
	return {
		backward,
		tokenizer: createTokenizer(header.metadata),
		architecture,
		base,
		destroy: async () => {
			await backward.destroy()
			await executor.destroy()
		},
	}
}

function createBottleneckStore(): CheckpointStoreInterface {
	const entries = new Map<string, Uint8Array<ArrayBuffer>>()
	return {
		save: (entry: CheckpointEntry) => {
			entries.set(entry.id, entry.bytes.slice())
			return Promise.resolve()
		},
		load: (id: string) => {
			const stored = entries.get(id)
			return Promise.resolve(stored === undefined ? undefined : { id, bytes: stored.slice() })
		},
		has: (id: string) => Promise.resolve(entries.has(id)),
		list: () => Promise.resolve([...entries.keys()].toSorted()),
		remove: (id: string) => {
			entries.delete(id)
			return Promise.resolve()
		},
		clear: () => {
			entries.clear()
			return Promise.resolve()
		},
	}
}

const finetuneRows: readonly FinetuneRow[] = [
	'refund one',
	'refund two',
	'hello three',
	'hello four',
	'refund five',
	'weather six',
].map((topic, index) => ({
	prompt: `ask: ${topic}\nans:`,
	completion: topic.startsWith('refund') ? ' admit' : ' refuse',
	group: `g${Math.floor(index / 2)}`,
	provenance: BOTTLENECK_PROVENANCE,
}))

const trainerRows: readonly TrainerRow[] = Array.from({ length: 24 }, (_, index) => ({
	state: index % 2 === 0 ? `user: refund order ${index}` : `user: weather today ${index}`,
	label: index % 2 === 0 ? 'met' : 'unmet',
}))

const baseBytes = buildBottleneckBase(BOTTLENECK_ARCHITECTURE)
const handle = await openBottleneckBackward(baseBytes)
const backbone = await createBackbone(new MemorySource(baseBytes), {
	executor: createSerialExecutor(),
})
try {
	// Finetuner: LISA section run with checkpoints so all six boundary metrics fire.
	const metrics = new Map<TrainMetricName, { count: number; total: number }>()
	const finetuner = new Finetuner({
		mode: 'section',
		backward: handle.backward,
		tokenizer: handle.tokenizer,
		architecture: handle.architecture,
		base: handle.base,
		rows: finetuneRows,
		section: { blocks: 1, interval: 2, targets: ['ffn_down'], norms: true },
		optimizer: { rate: 0.015, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
		loop: { epochs: 4, batch: 2, steps: 4, seed: 53 },
		checkpoint: { store: createBottleneckStore(), id: 'bottleneck-ckpt', every: 2 },
	})
	finetuner.emitter.on('metric', (name, value) => {
		const reading = metrics.get(name) ?? { count: 0, total: 0 }
		metrics.set(name, { count: reading.count + 1, total: reading.total + value })
	})
	await finetuner.execute()

	// Trainer + Head: ECE and Brier over the fitted rows.
	const fitted = await new Trainer({
		backbone,
		depth: 2,
		question: BOTTLENECK_QUESTION,
		folds: 3,
		penalties: [0.1],
	}).execute(trainerRows)
	const head = await createHead(new MemorySource(fitted.bytes), { backbone })
	const scored: Array<{
		readonly confidence: number
		readonly correct: boolean
		readonly brier: number
	}> = []
	for (const row of trainerRows) {
		const probabilities = head.predict(
			await backbone.embed(backbone.tokenizer.encode(row.state), head.record.depth),
		)
		const confidence = Math.max(...probabilities)
		const predicted = head.record.labels[probabilities.indexOf(confidence)]
		const brier = probabilities.reduce(
			(sum, probability, place) =>
				sum + (probability - (head.record.labels[place] === row.label ? 1 : 0)) ** 2,
			0,
		)
		scored.push({ confidence, correct: predicted === row.label, brier })
	}
	const ece = Array.from({ length: BOTTLENECK_BINS }, (_, bin) =>
		scored.filter(
			(entry) =>
				Math.min(BOTTLENECK_BINS - 1, Math.floor(entry.confidence * BOTTLENECK_BINS)) === bin,
		),
	).reduce((sum, members) => {
		const share = members.length / scored.length
		const accuracy = members.filter((entry) => entry.correct).length / Math.max(1, members.length)
		const confidence =
			members.reduce((total, entry) => total + entry.confidence, 0) / Math.max(1, members.length)
		return sum + share * Math.abs(accuracy - confidence)
	}, 0)
	const brier = scored.reduce((sum, entry) => sum + entry.brier, 0) / scored.length

	// calibrateAdapter with a wager over a real adapter and a scripted held-fold evaluator.
	const tuned = await new Finetuner({
		mode: 'adapter',
		backward: handle.backward,
		tokenizer: handle.tokenizer,
		architecture: handle.architecture,
		base: handle.base,
		rows: finetuneRows,
		adapter: { rank: 2, alpha: 4, targets: ['attn_q', 'ffn_down'] },
		loop: { epochs: 1, batch: 2, steps: 4, seed: 7 },
	}).execute()
	const adapter = tuned.adapter
	if (adapter === undefined) throw new Error('The adapter fine-tune exported no adapter.')
	const calibrated = await calibrateAdapter({
		adapter,
		rows: trainerRows,
		folds: 3,
		seed: 7,
		scales: [0, 0.5, 1],
		wager: { batch: 4 },
		evaluate: (scaled, held) => ({
			predictions: held.map((row) =>
				scaled.scale >= 1 && row.label === 'met' ? 'unmet' : row.label,
			),
		}),
	})

	// traceSections: empirical-Fisher attribution over the fine-tuning rows.
	const trace = await traceSections({
		backward: handle.backward,
		architecture: handle.architecture,
		examples: admitFinetuneRows(finetuneRows, handle.tokenizer, 64),
		targets: ['attn_q', 'ffn_down'],
	})

	const missing = TRAIN_METRICS.filter((name) => !metrics.has(name))
	console.log(
		JSON.stringify(
			{
				verdict: missing.length === 0 ? 'COLLECTED' : 'INCOMPLETE',
				metrics: Object.fromEntries(
					TRAIN_METRICS.map((name) => [name, metrics.get(name) ?? { count: 0, total: 0 }]),
				),
				missing,
				head: { rows: scored.length, ece, brier },
				wager: calibrated.candidates.map((entry) => ({
					scale: entry.scale,
					rows: entry.wager?.rows,
					evidence: entry.wager?.evidence,
					rejected: entry.wager?.rejected,
					negative: entry.flips.negative,
				})),
				selected: { scale: calibrated.scale, safe: calibrated.safe },
				trace: {
					fisher: trace.fisher,
					coherence: trace.coherence,
					blocks: trace.blocks.map((block) => ({
						layer: block.layer,
						fisher: block.fisher,
						coherence: block.coherence,
					})),
				},
				vennAbers: { verdict: 'PRUNE', probe: 'studies/generators/rehearseVenn.ts' },
				q80Merge: {
					verdict: 'PRUNE',
					probe: 'studies/generators/rehearseQ80.ts',
					fullNearestRecovery: 1.5635,
					attenuatedNearestRecovery: 0.0516,
					attenuatedSrRecovery: 0.8579,
				},
				bf16Lisa: {
					stochasticReword: 0.540575,
					stochasticPromptsExact: 13,
					permitNegative: 0,
					loraReword: 0.768477,
					loraPromptsExact: 16,
					trackBImportanceLisaTriggered: true,
				},
			},
			null,
			2,
		),
	)
	if (missing.length > 0) process.exitCode = 1
} finally {
	await handle.destroy()
	await backbone.destroy()
}
