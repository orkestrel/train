// Rehearses Q8_0 nearest against counter-seeded stochastic rounding over synthetic deltas and SmolLM2-135M merges.

import type { AdapterInterface, AdapterPair, BackboneInterface, GGUFTensor } from '@orkestrel/infer'
import type { FinetuneRow } from '@orkestrel/train'
import { open } from 'node:fs/promises'
import { join } from 'node:path'
import { isString, seededRandom } from '@orkestrel/contract'
import {
	Adapter,
	alignOffset,
	checkAdapterBinding,
	computeDither,
	computeTensorBytes,
	createBackbone,
	createThreadExecutor,
	encodeGGUFBigInts,
	encodeGGUFNumbers,
	encodeGGUFTensor,
	GGUF_ALIGNMENT,
	GGUF_BLOCKS,
	GGUF_KEYS,
	GGUF_MAGIC,
	GGUF_VERSION,
	joinBytes,
	MemorySource,
	narrowHalf,
	readAdapter,
	readArchitecture,
	readGGUF,
	resolveAlignment,
	widenHalf,
	widenTensor,
} from '@orkestrel/infer'
import { createFileSource, createNodeThreadHost } from '@orkestrel/infer/server'
import { createScratch } from '@orkestrel/test/server'
import {
	addLoRAStrip,
	checkRowProvenance,
	encodeQ80Values,
	MERGE_CHUNK_BYTES,
	MERGE_ROW_STRIP,
	mergeGGUF,
	writeByteSink,
} from '@orkestrel/train'
import { buildFileByteSink } from '@orkestrel/train/server'
import { resolveOllamaSmolLM2Path, TRAIN_WORKSPACE_ROOT } from '../../tests/setupOllama.ts'
import {
	generateStudyRecordsBundle,
	readStudySealManifest,
	selectStudyHeadroomSlice,
	STUDY_RECORDS_TRAIN_DOMAINS,
} from '../records/index.ts'
import { executeWebGPUPage } from './helpers.ts'

const SYNTHETIC_BLOCKS = 128
const Q80_ELEMENTS = GGUF_BLOCKS.Q8_0.elements
const Q80_BYTES = GGUF_BLOCKS.Q8_0.bytes
const SYNTHETIC_COUNT = SYNTHETIC_BLOCKS * Q80_ELEMENTS
const SYNTHETIC_DELTA_RATIO = 0.003
const SYNTHETIC_SEEDS = 8
const PRUNE_RECOVERY_FLOOR = 0.95

interface AdapterFitBrowserInput {
	readonly url: string
	readonly rows: readonly FinetuneRow[]
	readonly seed: number
}

interface PromptScore {
	readonly meanNLL: number
	readonly exact: number
}

interface SplitComparison {
	readonly f32MeanNLL: number
	readonly f32Exact: number
	readonly q80NearestMeanNLL: number
	readonly q80NearestExact: number
	readonly q80StochasticMeanNLL: number
	readonly q80StochasticExact: number
	readonly gainF32: number
	readonly gainNearest: number
	readonly gainStochastic: number
	readonly nearestRecovery: number
	readonly stochasticRecovery: number
	readonly nearestLowerNLLThanF32: boolean
}

async function executeBrowserAdapterFit(input: AdapterFitBrowserInput): Promise<string> {
	const infer = await import('@orkestrel/infer')
	const inferBrowser = await import('@orkestrel/infer/browser')
	const train = await import('@orkestrel/train')

	const modelBytes = new Uint8Array(await (await fetch(input.url)).arrayBuffer())
	const digest = await infer.digestBytes(modelBytes)
	const header = infer.readGGUFHeader(modelBytes)
	const architecture = infer.readArchitecture(header.metadata)
	const tokenizer = infer.createTokenizer(header.metadata)
	const weights = infer.computeWeightLayout(architecture, 256, header.tensors)
	const pages = Math.ceil(weights.length / infer.MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	infer.writeWeights(memory, modelBytes, header, weights)
	const backward = await inferBrowser.createGraphicsBackward({
		context: { memory, strict: false, architecture, limit: 256 },
		weights,
		base: digest,
		request: { powerPreference: 'high-performance' },
	})
	try {
		const result = await new train.Finetuner({
			mode: 'adapter',
			backward,
			tokenizer,
			architecture,
			base: digest,
			rows: input.rows,
			adapter: {
				rank: 8,
				alpha: 16,
				targets: ['attn_q', 'attn_v', 'attn_output', 'ffn_down'],
			},
			optimizer: { rate: 1.5e-3, warmup: 2, schedule: 'cosine', clip: 1, decay: 0.01 },
			loop: { epochs: 1, batch: 4, steps: 10, segment: 64, limit: 256, seed: input.seed },
		}).execute()
		const chunkSize = 0x8000
		const chunkCount = Math.ceil(result.bytes.byteLength / chunkSize)
		const parts = Array.from({ length: chunkCount }, (_, chunkIndex) => {
			const start = chunkIndex * chunkSize
			return String.fromCharCode(
				...result.bytes.subarray(start, Math.min(start + chunkSize, result.bytes.byteLength)),
			)
		})
		return btoa(parts.join(''))
	} finally {
		await backward.destroy()
	}
}

function encodeQ80Stochastic(
	values: Float32Array,
	seed: number,
	step: number,
	tensor: number,
	offset = 0,
): Uint8Array<ArrayBuffer> {
	if (values.length % Q80_ELEMENTS !== 0) {
		throw new Error(`Expected multiple of ${Q80_ELEMENTS} values, received ${values.length}.`)
	}
	const blocks = values.length / Q80_ELEMENTS
	const output = new Uint8Array(blocks * Q80_BYTES)
	const view = new DataView(output.buffer)
	const scratch = new Float32Array(1)
	const scratchBits = new Uint32Array(scratch.buffer)
	for (let block = 0; block < blocks; block += 1) {
		const valueOffset = block * Q80_ELEMENTS
		let absoluteMax = 0
		for (let index = 0; index < Q80_ELEMENTS; index += 1) {
			const magnitude = Math.abs(values[valueOffset + index] ?? 0)
			if (magnitude > absoluteMax) absoluteMax = magnitude
		}
		const rawScale = Math.fround(absoluteMax / 127)
		scratch[0] = rawScale > 65_504 ? 65_504 : rawScale
		const halfBits = narrowHalf(scratchBits[0] ?? 0)
		const halfScale = widenHalf(halfBits)
		const outOffset = block * Q80_BYTES
		view.setUint16(outOffset, halfBits, true)
		for (let index = 0; index < Q80_ELEMENTS; index += 1) {
			const value = values[valueOffset + index] ?? 0
			const scaled = halfScale === 0 ? 0 : value / halfScale
			const nearest = Math.max(-128, Math.min(127, Math.round(scaled)))
			if (
				halfScale === 0 ||
				scaled === 0 ||
				Math.fround(nearest * halfScale) === Math.fround(value)
			) {
				view.setInt8(outOffset + 2 + index, nearest)
			} else {
				const low = Math.floor(scaled)
				const fraction = scaled - low
				const uniform =
					computeDither(seed, step, tensor, offset + valueOffset + index) / 4_294_967_296
				const quantized = Math.max(-128, Math.min(127, uniform < fraction ? low + 1 : low))
				view.setInt8(outOffset + 2 + index, quantized)
			}
		}
	}
	return output
}

function computeSyntheticDeltaScore(
	recovered: Float32Array | Float64Array,
	baseQ80: Float32Array,
	delta: Float32Array,
	deltaSquaredNorm: number,
	subtractBase: boolean,
): { readonly recovery: number; readonly cosine: number } {
	let dotProduct = 0
	let recoveredSquared = 0
	for (let index = 0; index < SYNTHETIC_COUNT; index += 1) {
		const recoveredDelta = (recovered[index] ?? 0) - (subtractBase ? (baseQ80[index] ?? 0) : 0)
		const deltaValue = delta[index] ?? 0
		dotProduct += recoveredDelta * deltaValue
		recoveredSquared += recoveredDelta * recoveredDelta
	}
	return {
		recovery: dotProduct / deltaSquaredNorm,
		cosine: recoveredSquared > 0 ? dotProduct / Math.sqrt(recoveredSquared * deltaSquaredNorm) : 0,
	}
}

function measureSyntheticSurvival(): {
	readonly zeroDeltaChangedBytes: number
	readonly rmsDelta: number
	readonly nearestRecovery: number
	readonly nearestCosine: number
	readonly singleSeedStochasticRecovery: number
	readonly singleSeedStochasticCosine: number
	readonly multiSeedMeanStochasticRecovery: number
	readonly multiSeedMeanStochasticCosine: number
} {
	const random = seededRandom(20261203)
	const raw = new Float32Array(SYNTHETIC_COUNT)
	for (let index = 0; index < SYNTHETIC_COUNT; index += 1) {
		const firstUniform = Math.max(1e-6, random())
		const secondUniform = random()
		raw[index] =
			0.04 * Math.sqrt(-2 * Math.log(firstUniform)) * Math.cos(2 * Math.PI * secondUniform)
	}
	const baseQ80Bytes = encodeQ80Values(raw)
	const baseQ80 = widenTensor(baseQ80Bytes, 'Q8_0')

	const zeroNearest = encodeQ80Values(baseQ80)
	const zeroStochastic = encodeQ80Stochastic(baseQ80, 17, 1, 0, 0)
	let zeroDeltaChangedBytes = 0
	for (let index = 0; index < zeroNearest.byteLength; index += 1) {
		if (zeroNearest[index] !== zeroStochastic[index]) zeroDeltaChangedBytes += 1
	}

	let baseSquaredSum = 0
	for (let index = 0; index < SYNTHETIC_COUNT; index += 1) {
		const value = baseQ80[index] ?? 0
		baseSquaredSum += value * value
	}
	const baseRMS = Math.sqrt(baseSquaredSum / SYNTHETIC_COUNT)
	const delta = new Float32Array(SYNTHETIC_COUNT)
	const updated = new Float32Array(SYNTHETIC_COUNT)
	let deltaSquaredNorm = 0
	for (let index = 0; index < SYNTHETIC_COUNT; index += 1) {
		const deltaValue = SYNTHETIC_DELTA_RATIO * baseRMS * (random() * 2 - 1) * Math.sqrt(3)
		delta[index] = deltaValue
		updated[index] = (baseQ80[index] ?? 0) + deltaValue
		deltaSquaredNorm += deltaValue * deltaValue
	}

	const nearestDecoded = widenTensor(encodeQ80Values(updated), 'Q8_0')
	const singleStochasticDecoded = widenTensor(encodeQ80Stochastic(updated, 101, 0, 0, 0), 'Q8_0')
	const seedDecoded = Array.from({ length: SYNTHETIC_SEEDS }, (_, seedIndex) =>
		widenTensor(encodeQ80Stochastic(updated, 101 + seedIndex * 13, 0, 0, 0), 'Q8_0'),
	)
	const meanStochasticDelta = new Float64Array(SYNTHETIC_COUNT)
	for (let index = 0; index < SYNTHETIC_COUNT; index += 1) {
		const baseValue = baseQ80[index] ?? 0
		const seedSum = seedDecoded.reduce(
			(sum, decoded) => sum + ((decoded[index] ?? 0) - baseValue),
			0,
		)
		meanStochasticDelta[index] = seedSum / SYNTHETIC_SEEDS
	}

	const nearest = computeSyntheticDeltaScore(nearestDecoded, baseQ80, delta, deltaSquaredNorm, true)
	const singleStochastic = computeSyntheticDeltaScore(
		singleStochasticDecoded,
		baseQ80,
		delta,
		deltaSquaredNorm,
		true,
	)
	const multiStochastic = computeSyntheticDeltaScore(
		meanStochasticDelta,
		baseQ80,
		delta,
		deltaSquaredNorm,
		false,
	)
	return {
		zeroDeltaChangedBytes,
		rmsDelta: Math.sqrt(deltaSquaredNorm / SYNTHETIC_COUNT),
		nearestRecovery: nearest.recovery,
		nearestCosine: nearest.cosine,
		singleSeedStochasticRecovery: singleStochastic.recovery,
		singleSeedStochasticCosine: singleStochastic.cosine,
		multiSeedMeanStochasticRecovery: multiStochastic.recovery,
		multiSeedMeanStochasticCosine: multiStochastic.cosine,
	}
}

async function executeWebGPUAdapterFit(
	smollm2Path: string,
	rows: readonly FinetuneRow[],
	seed: number,
): Promise<Uint8Array<ArrayBuffer>> {
	const encoded = await executeWebGPUPage(smollm2Path, (page, modelURL) =>
		page.evaluate(executeBrowserAdapterFit, { url: modelURL, rows, seed }),
	)
	if (!isString(encoded)) throw new Error('Expected base64 adapter bytes from WebGPU fit.')
	const raw = Buffer.from(encoded, 'base64')
	return new Uint8Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength))
}

async function writeStreamToPath(
	targetPath: string,
	stream: AsyncIterable<Uint8Array<ArrayBuffer>>,
): Promise<void> {
	const handle = await open(targetPath, 'w')
	try {
		await writeByteSink(stream, buildFileByteSink(handle))
	} finally {
		await handle.close()
	}
}

async function* mergeGGUFQ80Stochastic(options: {
	readonly sourcePath: string
	readonly adapter: AdapterInterface
	readonly scale: number
	readonly seed: number
}): AsyncGenerator<Uint8Array<ArrayBuffer>, void, void> {
	const source = await createFileSource(options.sourcePath)
	const header = await readGGUF(source)
	const architecture = readArchitecture(header.metadata)
	checkAdapterBinding(options.adapter, architecture)
	const alignment = resolveAlignment(header.metadata.get(GGUF_KEYS.alignment)) ?? GGUF_ALIGNMENT
	const byName = new Map<string, AdapterPair>(
		options.adapter.pairs.map((pair) => [pair.name, pair]),
	)
	const outTensors = header.tensors.reduce<{
		readonly offset: number
		readonly tensors: readonly GGUFTensor[]
	}>(
		(state, tensor) => {
			const targeted = options.scale !== 0 && byName.has(tensor.name)
			const nextTensor: GGUFTensor = {
				name: tensor.name,
				dimensions: tensor.dimensions,
				format: targeted ? 'Q8_0' : tensor.format,
				offset: state.offset,
			}
			return {
				offset: alignOffset(state.offset + computeTensorBytes(nextTensor), alignment),
				tensors: [...state.tensors, nextTensor],
			}
		},
		{ offset: 0, tensors: [] },
	).tensors
	const sourceTensorSection = joinBytes(header.tensors.map((tensor) => encodeGGUFTensor(tensor)))
	const tailStart = Math.max(24, header.offset - sourceTensorSection.byteLength - alignment)
	const tail = await source.read(tailStart, header.offset - tailStart)
	const maxCandidate = tail.byteLength - sourceTensorSection.byteLength
	const matchedCandidate = Array.from({ length: maxCandidate + 1 }, (_, index) => index).find(
		(candidate) => {
			if (
				alignOffset(tailStart + candidate + sourceTensorSection.byteLength, alignment) !==
				header.offset
			) {
				return false
			}
			for (let index = 0; index < sourceTensorSection.byteLength; index += 1) {
				if (tail[candidate + index] !== sourceTensorSection[index]) return false
			}
			return true
		},
	)
	if (matchedCandidate === undefined) {
		throw new Error('Failed to locate GGUF header metadata boundary.')
	}
	const metadataEnd = tailStart + matchedCandidate
	yield joinBytes([
		encodeGGUFNumbers('uint32', [GGUF_MAGIC, GGUF_VERSION]),
		encodeGGUFBigInts('uint64', [BigInt(outTensors.length), BigInt(header.metadata.size)]),
	])
	for (let position = 24; position < metadataEnd; position += MERGE_CHUNK_BYTES) {
		yield await source.read(position, Math.min(MERGE_CHUNK_BYTES, metadataEnd - position))
	}
	const outputTensorSection = joinBytes(outTensors.map((tensor) => encodeGGUFTensor(tensor)))
	yield outputTensorSection
	const headerLength = metadataEnd + outputTensorSection.byteLength
	const headerPadded = alignOffset(headerLength, alignment)
	if (headerPadded > headerLength) yield new Uint8Array(headerPadded - headerLength)
	for (const [index, sourceTensor] of header.tensors.entries()) {
		const outputTensor = outTensors[index]
		if (outputTensor === undefined) continue
		const pair = options.scale === 0 ? undefined : byName.get(sourceTensor.name)
		const outputBytes = computeTensorBytes(outputTensor)
		if (pair === undefined) {
			const sourceBytes = computeTensorBytes(sourceTensor)
			for (let position = 0; position < sourceBytes; position += MERGE_CHUNK_BYTES) {
				yield await source.read(
					header.offset + sourceTensor.offset + position,
					Math.min(MERGE_CHUNK_BYTES, sourceBytes - position),
				)
			}
		} else {
			const columns = pair.columns
			const rows = pair.rows
			const factor = options.scale * (pair.alpha / pair.rank)
			const block = GGUF_BLOCKS[sourceTensor.format]
			const rowBytes = (columns / block.elements) * block.bytes
			for (let rowStart = 0; rowStart < rows; rowStart += MERGE_ROW_STRIP) {
				const rowCount = Math.min(MERGE_ROW_STRIP, rows - rowStart)
				const baseStrip = widenTensor(
					await source.read(
						header.offset + sourceTensor.offset + rowStart * rowBytes,
						rowCount * rowBytes,
					),
					sourceTensor.format,
				)
				const merged = addLoRAStrip(baseStrip, pair, rowStart, rowCount, factor)
				yield encodeQ80Stochastic(merged, options.seed, 0, index, rowStart * columns)
			}
		}
		const padding = alignOffset(outputBytes, alignment) - outputBytes
		if (padding > 0) yield new Uint8Array(padding)
	}
}

async function computePromptNLL(
	backbone: BackboneInterface,
	prompts: ReadonlyArray<{ readonly prompt: string; readonly target: string }>,
): Promise<PromptScore> {
	const scores: Array<{ readonly nll: number; readonly exact: boolean }> = []
	for (const spec of prompts) {
		const promptIds = backbone.tokenizer.encode(spec.prompt)
		const fullIds = backbone.tokenizer.encode(spec.prompt + spec.target)
		const target = fullIds[promptIds.length]
		if (target === undefined) continue
		const logits = await backbone.predict(promptIds)
		const maxLogit = logits.reduce(
			(best, value) => (value > best ? value : best),
			Number.NEGATIVE_INFINITY,
		)
		const bestIndex = logits.reduce(
			(bestPosition, value, index, values) =>
				value > (values[bestPosition] ?? Number.NEGATIVE_INFINITY) ? index : bestPosition,
			0,
		)
		const sumExp = logits.reduce((sum, value) => sum + Math.exp(value - maxLogit), 0)
		const targetLogit = logits[target] ?? maxLogit
		scores.push({
			nll: -(targetLogit - maxLogit - Math.log(sumExp)),
			exact: bestIndex === target,
		})
	}
	const nllSum = scores.reduce((sum, entry) => sum + entry.nll, 0)
	const exactCount = scores.filter((entry) => entry.exact).length
	return {
		meanNLL: scores.length > 0 ? nllSum / scores.length : 0,
		exact: exactCount,
	}
}

async function computeGGUFFileScore(
	ggufPath: string,
	prompts: ReadonlyArray<{ readonly prompt: string; readonly target: string }>,
): Promise<PromptScore> {
	const backbone = await createBackbone(await createFileSource(ggufPath), {
		executor: createThreadExecutor(createNodeThreadHost()),
		strict: true,
		limit: 256,
	})
	try {
		return await computePromptNLL(backbone, prompts)
	} finally {
		await backbone.destroy()
	}
}

async function computeMergedSplitComparison(
	f32Path: string,
	q80NearestPath: string,
	q80StochasticPath: string,
	splitSet: ReadonlyArray<{ readonly prompt: string; readonly target: string }>,
	baseScore: PromptScore,
): Promise<SplitComparison> {
	const f32Score = await computeGGUFFileScore(f32Path, splitSet)
	const nearestScore = await computeGGUFFileScore(q80NearestPath, splitSet)
	const stochasticScore = await computeGGUFFileScore(q80StochasticPath, splitSet)
	const gainF32 = baseScore.meanNLL - f32Score.meanNLL
	const gainNearest = baseScore.meanNLL - nearestScore.meanNLL
	const gainStochastic = baseScore.meanNLL - stochasticScore.meanNLL
	return {
		f32MeanNLL: f32Score.meanNLL,
		f32Exact: f32Score.exact,
		q80NearestMeanNLL: nearestScore.meanNLL,
		q80NearestExact: nearestScore.exact,
		q80StochasticMeanNLL: stochasticScore.meanNLL,
		q80StochasticExact: stochasticScore.exact,
		gainF32,
		gainNearest,
		gainStochastic,
		nearestRecovery: gainF32 > 0 ? gainNearest / gainF32 : Number.NaN,
		stochasticRecovery: gainF32 > 0 ? gainStochastic / gainF32 : Number.NaN,
		nearestLowerNLLThanF32: nearestScore.meanNLL <= f32Score.meanNLL,
	}
}

async function measureRealSmolLM2(
	synthetic: ReturnType<typeof measureSyntheticSurvival>,
): Promise<void> {
	const smollm2Path = resolveOllamaSmolLM2Path()
	const recordsDirectory = join(TRAIN_WORKSPACE_ROOT, 'studies', 'records')
	const seal = readStudySealManifest(recordsDirectory)
	const bundle = generateStudyRecordsBundle(seal.seed)
	const slice = selectStudyHeadroomSlice(bundle)
	const trainRecords = STUDY_RECORDS_TRAIN_DOMAINS.flatMap((domain) => bundle.rowsByDomain[domain])
	const trainRows: readonly FinetuneRow[] = trainRecords.map((row) => {
		checkRowProvenance(row.provenance)
		return {
			prompt: row.prompt,
			completion: ` ${row.expected}\n`,
			group: row.group,
			label: `${row.task}:${row.label}`,
			provenance: row.provenance,
		}
	})

	const scratch = createScratch()
	try {
		const adapterBytes = await executeWebGPUAdapterFit(smollm2Path, trainRows, seal.seed)
		const trainedAdapter = new Adapter(await readAdapter(new MemorySource(adapterBytes)))

		const overallSet = [
			...slice.verdict.map((row) => ({ prompt: row.prompt, target: ` ${row.expected}` })),
			...slice.prompts.slice(0, 8).map((spec) => ({ prompt: spec.prompt, target: spec.target })),
		]
		const heldOutSet = slice.verdict
			.filter((row) => row.domain === 'shipment' || row.domain === 'permit')
			.map((row) => ({ prompt: row.prompt, target: ` ${row.expected}` }))

		const baseOverall = await computeGGUFFileScore(smollm2Path, overallSet)
		const baseHeldOut = await computeGGUFFileScore(smollm2Path, heldOutSet)

		const regimes: ReadonlyArray<{ readonly name: string; readonly scale: number }> = [
			{ name: 'full', scale: 1 },
			{ name: 'attenuated_0.05x', scale: 0.05 },
		]
		const regimeLog: Array<{
			readonly name: string
			readonly overall: SplitComparison
			readonly heldOut: SplitComparison
		}> = []

		for (const regime of regimes) {
			const f32Path = join(scratch.path, `smollm2-${regime.name}-f32.gguf`)
			const q80NearestPath = join(scratch.path, `smollm2-${regime.name}-q80-near.gguf`)
			const q80StochasticPath = join(scratch.path, `smollm2-${regime.name}-q80-sr.gguf`)

			await writeStreamToPath(
				f32Path,
				mergeGGUF({
					source: await createFileSource(smollm2Path),
					adapter: trainedAdapter,
					scale: regime.scale,
					format: 'F32',
				}),
			)
			await writeStreamToPath(
				q80NearestPath,
				mergeGGUF({
					source: await createFileSource(smollm2Path),
					adapter: trainedAdapter,
					scale: regime.scale,
					format: 'Q8_0',
				}),
			)
			await writeStreamToPath(
				q80StochasticPath,
				mergeGGUFQ80Stochastic({
					sourcePath: smollm2Path,
					adapter: trainedAdapter,
					scale: regime.scale,
					seed: 7,
				}),
			)

			regimeLog.push({
				name: regime.name,
				overall: await computeMergedSplitComparison(
					f32Path,
					q80NearestPath,
					q80StochasticPath,
					overallSet,
					baseOverall,
				),
				heldOut: await computeMergedSplitComparison(
					f32Path,
					q80NearestPath,
					q80StochasticPath,
					heldOutSet,
					baseHeldOut,
				),
			})
		}

		const fullRegime = regimeLog.find((entry) => entry.name === 'full')
		const fullOverallRecovery = fullRegime?.overall.nearestRecovery ?? Number.NaN
		const fullHeldRecovery = fullRegime?.heldOut.nearestRecovery ?? Number.NaN
		const fullStochasticRecovery = fullRegime?.overall.stochasticRecovery ?? Number.NaN
		const fullGainF32 = fullRegime?.overall.gainF32 ?? Number.NaN
		const heldGainF32 = fullRegime?.heldOut.gainF32 ?? Number.NaN

		const verdict =
			!Number.isFinite(fullOverallRecovery) ||
			!Number.isFinite(fullHeldRecovery) ||
			fullGainF32 <= 0 ||
			heldGainF32 <= 0
				? 'INVALID_GAIN'
				: fullOverallRecovery >= PRUNE_RECOVERY_FLOOR && fullHeldRecovery >= PRUNE_RECOVERY_FLOOR
					? 'PRUNE'
					: fullStochasticRecovery > fullOverallRecovery
						? 'GO'
						: 'AMBIGUOUS'

		const realResults = {
			baseOverall,
			baseHeldOut,
			overallCount: overallSet.length,
			heldOutCount: heldOutSet.length,
			...Object.fromEntries(
				regimeLog.map((entry) => [entry.name, { overall: entry.overall, heldOut: entry.heldOut }]),
			),
		}

		console.log(
			JSON.stringify(
				{
					probe: 'Q8_0 stochastic rounding (#18)',
					synthetic,
					realSmolLM2: realResults,
					pruneRecoveryFloor: PRUNE_RECOVERY_FLOOR,
					verdict,
				},
				null,
				2,
			),
		)
	} finally {
		scratch.destroy()
	}
}

const synthetic = measureSyntheticSurvival()
await measureRealSmolLM2(synthetic)
