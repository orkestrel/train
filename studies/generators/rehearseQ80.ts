// Gate-first D108 probe for Step 7a item 18 (Seeded stochastic rounding in Q8_0 mergeGGUF).
// Measures synthetic <0.5% section merge survival + zero-delta preservation, and real SmolLM2-135M
// Q8_0 nearest vs MixHash stochastic merge recovery against an exact F32 merge baseline across
// both overall and held-out (shipment + permit) splits.
// Build first, then run from train's root (or s7a worktree):
//   node --experimental-strip-types studies/generators/rehearseQ80.ts

import type { AdapterInterface, AdapterPair, BackboneInterface, GGUFTensor } from '@orkestrel/infer'
import type { FinetuneRow } from '@orkestrel/train'
import type { IncomingMessage, ServerResponse } from 'node:http'
import type { Browser, Page } from 'playwright'
import { createReadStream, existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { open } from 'node:fs/promises'
import { createServer as createHttpServer } from 'node:http'
import { extname, join, resolve, sep } from 'node:path'
import { isRecord, isString, seededRandom } from '@orkestrel/contract'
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
import { chromium } from 'playwright'
import { resolveBrowser, resolvePinnedBrowser } from '../../configs/browsers.ts'
import { resolveOllamaSmolLM2Path, TRAIN_WORKSPACE_ROOT } from '../../tests/setupOllama.ts'
import {
	generateStudyRecordsBundle,
	readStudySealManifest,
	selectStudyHeadroomSlice,
	STUDY_RECORDS_TRAIN_DOMAINS,
} from '../records/index.ts'

const SYNTHETIC_BLOCKS = 128
const Q80_ELEMENTS = GGUF_BLOCKS.Q8_0.elements
const Q80_BYTES = GGUF_BLOCKS.Q8_0.bytes
const SYNTHETIC_COUNT = SYNTHETIC_BLOCKS * Q80_ELEMENTS
const SYNTHETIC_DELTA_RATIO = 0.003
const SYNTHETIC_SEEDS = 8
const PRUNE_RECOVERY_FLOOR = 0.95
const MIME_TYPES: Readonly<Record<string, string>> = {
	'.js': 'text/javascript; charset=utf-8',
	'.mjs': 'text/javascript; charset=utf-8',
	'.json': 'application/json; charset=utf-8',
	'.html': 'text/html; charset=utf-8',
	'.wasm': 'application/wasm',
}

const REHEARSE_GPU_SCRIPT = `
import * as learn from '@orkestrel/infer'
import * as learnBrowser from '@orkestrel/infer/browser'
import * as train from '@orkestrel/train'

function encodeBase64(bytes) {
	const chunkSize = 0x8000
	const parts = []
	for (let i = 0; i < bytes.byteLength; i += chunkSize) {
		parts.push(String.fromCharCode(...bytes.subarray(i, Math.min(i + chunkSize, bytes.byteLength))))
	}
	return btoa(parts.join(''))
}

globalThis.runRehearseFit = async (req) => {
	const buf = new Uint8Array(await (await fetch(req.url)).arrayBuffer())
	const digest = await learn.digestBytes(buf)
	const header = learn.readGGUFHeader(buf)
	const architecture = learn.readArchitecture(header.metadata)
	const tokenizer = learn.createTokenizer(header.metadata)
	const weights = learn.computeWeightLayout(architecture, 256, header.tensors)
	const pages = Math.ceil(weights.length / learn.MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	learn.writeWeights(memory, buf, header, weights)
	const backward = await learnBrowser.createGraphicsBackward({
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
			rows: req.rows,
			adapter: {
				rank: 8,
				alpha: 16,
				targets: ['attn_q', 'attn_v', 'attn_output', 'ffn_down'],
			},
			optimizer: { rate: 1.5e-3, warmup: 2, schedule: 'cosine', clip: 1, decay: 0.01 },
			loop: { epochs: 1, batch: 4, steps: 10, segment: 64, limit: 256, seed: req.seed },
		}).execute()
		return encodeBase64(result.bytes)
	} finally {
		await backward.destroy()
	}
}
globalThis.rehearseReady = true
`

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
	const out = new Uint8Array(blocks * Q80_BYTES)
	const view = new DataView(out.buffer)
	const scratch = new Float32Array(1)
	const scratchBits = new Uint32Array(scratch.buffer)
	for (let block = 0; block < blocks; block += 1) {
		const valueOffset = block * Q80_ELEMENTS
		let amax = 0
		for (let index = 0; index < Q80_ELEMENTS; index += 1) {
			const mag = Math.abs(values[valueOffset + index] ?? 0)
			if (mag > amax) amax = mag
		}
		const rawScale = Math.fround(amax / 127)
		scratch[0] = rawScale > 65_504 ? 65_504 : rawScale
		const dBits = narrowHalf(scratchBits[0] ?? 0)
		const halfScale = widenHalf(dBits)
		const outOffset = block * Q80_BYTES
		view.setUint16(outOffset, dBits, true)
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
				const frac = scaled - low
				const u = computeDither(seed, step, tensor, offset + valueOffset + index) / 4_294_967_296
				const quantized = Math.max(-128, Math.min(127, u < frac ? low + 1 : low))
				view.setInt8(outOffset + 2 + index, quantized)
			}
		}
	}
	return out
}

function scoreSyntheticDelta(
	recovered: Float32Array | Float64Array,
	baseQ80: Float32Array,
	delta: Float32Array,
	deltaNormSq: number,
	subtractBase: boolean,
): { readonly recovery: number; readonly cosine: number } {
	let dot = 0
	let recSq = 0
	for (let i = 0; i < SYNTHETIC_COUNT; i += 1) {
		const r = (recovered[i] ?? 0) - (subtractBase ? (baseQ80[i] ?? 0) : 0)
		const d = delta[i] ?? 0
		dot += r * d
		recSq += r * r
	}
	return {
		recovery: dot / deltaNormSq,
		cosine: recSq > 0 ? dot / Math.sqrt(recSq * deltaNormSq) : 0,
	}
}

function measureSyntheticSurvival(): {
	readonly zeroDeltaChangedBytes: number
	readonly rmsDelta: number
	readonly nearestRecovery: number
	readonly nearestCosine: number
	readonly singleSeedSrRecovery: number
	readonly singleSeedSrCosine: number
	readonly multiSeedMeanSrRecovery: number
	readonly multiSeedMeanSrCosine: number
} {
	const rng = seededRandom(20261203)
	const raw = new Float32Array(SYNTHETIC_COUNT)
	for (let i = 0; i < SYNTHETIC_COUNT; i += 1) {
		const u1 = Math.max(1e-6, rng())
		const u2 = rng()
		raw[i] = 0.04 * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2)
	}
	const baseQ80Bytes = encodeQ80Values(raw)
	const baseQ80 = widenTensor(baseQ80Bytes, 'Q8_0')

	const zeroNearest = encodeQ80Values(baseQ80)
	const zeroSr = encodeQ80Stochastic(baseQ80, 17, 1, 0, 0)
	let zeroDeltaChangedBytes = 0
	for (let i = 0; i < zeroNearest.byteLength; i += 1) {
		if (zeroNearest[i] !== zeroSr[i]) zeroDeltaChangedBytes += 1
	}

	let baseSqSum = 0
	for (let i = 0; i < SYNTHETIC_COUNT; i += 1) {
		const v = baseQ80[i] ?? 0
		baseSqSum += v * v
	}
	const baseRms = Math.sqrt(baseSqSum / SYNTHETIC_COUNT)
	const delta = new Float32Array(SYNTHETIC_COUNT)
	const updated = new Float32Array(SYNTHETIC_COUNT)
	let deltaNormSq = 0
	for (let i = 0; i < SYNTHETIC_COUNT; i += 1) {
		const d = SYNTHETIC_DELTA_RATIO * baseRms * (rng() * 2 - 1) * Math.sqrt(3)
		delta[i] = d
		updated[i] = (baseQ80[i] ?? 0) + d
		deltaNormSq += d * d
	}

	const nearestDecoded = widenTensor(encodeQ80Values(updated), 'Q8_0')
	const singleSrDecoded = widenTensor(encodeQ80Stochastic(updated, 101, 0, 0, 0), 'Q8_0')
	const meanSrDelta = new Float64Array(SYNTHETIC_COUNT)
	for (let s = 0; s < SYNTHETIC_SEEDS; s += 1) {
		const decoded = widenTensor(encodeQ80Stochastic(updated, 101 + s * 13, 0, 0, 0), 'Q8_0')
		for (let i = 0; i < SYNTHETIC_COUNT; i += 1) {
			meanSrDelta[i] =
				(meanSrDelta[i] ?? 0) + ((decoded[i] ?? 0) - (baseQ80[i] ?? 0)) / SYNTHETIC_SEEDS
		}
	}

	const nearest = scoreSyntheticDelta(nearestDecoded, baseQ80, delta, deltaNormSq, true)
	const singleSr = scoreSyntheticDelta(singleSrDecoded, baseQ80, delta, deltaNormSq, true)
	const multiSr = scoreSyntheticDelta(meanSrDelta, baseQ80, delta, deltaNormSq, false)
	return {
		zeroDeltaChangedBytes,
		rmsDelta: Math.sqrt(deltaNormSq / SYNTHETIC_COUNT),
		nearestRecovery: nearest.recovery,
		nearestCosine: nearest.cosine,
		singleSeedSrRecovery: singleSr.recovery,
		singleSeedSrCosine: singleSr.cosine,
		multiSeedMeanSrRecovery: multiSr.recovery,
		multiSeedMeanSrCosine: multiSr.cosine,
	}
}

function resolveStudyImportMap(): Readonly<Record<string, string>> {
	const entries: Array<[string, string]> = [
		['@orkestrel/train', '/dist/src/core/index.js'],
		['@orkestrel/train/browser', '/dist/src/browser/index.js'],
		['@orkestrel/train/server', '/dist/src/server/index.js'],
	]
	const scopeRoot = join(TRAIN_WORKSPACE_ROOT, 'node_modules', '@orkestrel')
	if (existsSync(scopeRoot)) {
		for (const name of readdirSync(scopeRoot)) {
			if (name === 'train') continue
			try {
				const manifest: unknown = JSON.parse(
					readFileSync(join(scopeRoot, name, 'package.json'), 'utf8'),
				)
				const exported = isRecord(manifest) ? manifest['exports'] : undefined
				if (!isRecord(exported)) continue
				for (const [subpath, entry] of Object.entries(exported)) {
					if (!subpath.startsWith('.')) continue
					const imported = isRecord(entry) ? entry['import'] : entry
					const target = isRecord(imported) ? imported['default'] : imported
					if (typeof target !== 'string' || !target.endsWith('.js')) continue
					const specifier =
						subpath === '.' ? `@orkestrel/${name}` : `@orkestrel/${name}/${subpath.slice(2)}`
					entries.push([
						specifier,
						`/node_modules/@orkestrel/${name}/${target.replace(/^\.\//, '')}`,
					])
				}
			} catch {
				continue
			}
		}
	}
	return Object.fromEntries(entries)
}

function serveModelRange(
	modelPath: string,
	request: IncomingMessage,
	response: ServerResponse,
): void {
	const size = statSync(modelPath).size
	const range = request.headers.range
	const match = range === undefined ? null : /^bytes=(\d+)-(\d*)$/.exec(range)
	if (match === null) {
		response.writeHead(200, {
			'content-type': 'application/octet-stream',
			'content-length': size,
			'accept-ranges': 'bytes',
		})
		if (request.method === 'HEAD') response.end()
		else createReadStream(modelPath).pipe(response)
		return
	}
	const start = Number(match[1])
	const end =
		match[2] === '' || match[2] === undefined ? size - 1 : Math.min(Number(match[2]), size - 1)
	response.writeHead(206, {
		'content-type': 'application/octet-stream',
		'content-length': end - start + 1,
		'content-range': `bytes ${start}-${end}/${size}`,
		'accept-ranges': 'bytes',
	})
	if (request.method === 'HEAD') response.end()
	else createReadStream(modelPath, { start, end }).pipe(response)
}

function serveRehearseRequest(
	modelPath: string,
	pageHtml: string,
	request: IncomingMessage,
	response: ServerResponse,
): void {
	const reqPath = decodeURIComponent((request.url ?? '/').split('?')[0] ?? '/')
	if (reqPath === '/' || reqPath === '/index.html') {
		response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' })
		response.end(pageHtml)
		return
	}
	if (reqPath === '/smollm2.gguf') {
		serveModelRange(modelPath, request, response)
		return
	}
	const file = resolve(TRAIN_WORKSPACE_ROOT, `.${reqPath}`)
	const allowed = [
		resolve(TRAIN_WORKSPACE_ROOT, 'dist'),
		resolve(TRAIN_WORKSPACE_ROOT, 'node_modules'),
	].some((root) => file.startsWith(root + sep))
	if (!allowed || !existsSync(file) || !statSync(file).isFile()) {
		response.statusCode = 404
		response.end('not found')
		return
	}
	response.writeHead(200, {
		'content-type': MIME_TYPES[extname(file)] ?? 'application/octet-stream',
	})
	createReadStream(file).pipe(response)
}

async function runWebGpuAdapterFit(
	smollm2Path: string,
	rows: readonly FinetuneRow[],
	seed: number,
): Promise<Uint8Array<ArrayBuffer>> {
	const importMap = JSON.stringify({ imports: resolveStudyImportMap() })
	const pageHtml = `<!doctype html><html><head><script type="importmap">${importMap}</script></head><body><script type="module">${REHEARSE_GPU_SCRIPT}</script></body></html>`
	const server = createHttpServer((req, res) =>
		serveRehearseRequest(smollm2Path, pageHtml, req, res),
	)
	await new Promise<void>((ready, fail) => {
		server.once('error', fail)
		server.listen(0, '127.0.0.1', () => ready())
	})
	try {
		const address = server.address()
		if (address === null || typeof address === 'string') {
			throw new Error('Failed to bind local rehearse server.')
		}
		const origin = `http://127.0.0.1:${address.port}`
		const launchOpts = resolveBrowser(resolvePinnedBrowser(), process.platform, process.env)
		const existingArgs = launchOpts.launchOptions?.args ?? []
		const browser: Browser = await chromium.launch({
			headless: true,
			...(launchOpts.launchOptions ?? {}),
			args: [
				...existingArgs,
				'--force_high_performance_gpu',
				'--enable-unsafe-webgpu',
				'--enable-features=WebGPU',
			],
		})
		try {
			const page: Page = await browser.newPage()
			await page.goto(`${origin}/`, { waitUntil: 'load' })
			await page.waitForFunction('globalThis.rehearseReady === true', undefined, {
				timeout: 60_000,
			})
			const encoded: unknown = await page.evaluate(
				`globalThis.runRehearseFit(${JSON.stringify({ url: `${origin}/smollm2.gguf`, rows, seed })})`,
			)
			if (!isString(encoded)) throw new Error('Expected base64 adapter bytes from WebGPU fit.')
			const raw = Buffer.from(encoded, 'base64')
			return new Uint8Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength))
		} finally {
			await browser.close()
		}
	} finally {
		server.close()
	}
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
	const rawAlign = header.metadata.get(GGUF_KEYS.alignment)
	const alignment =
		typeof rawAlign === 'number' && Number.isSafeInteger(rawAlign) && rawAlign > 0
			? rawAlign
			: GGUF_ALIGNMENT
	const byName = new Map<string, AdapterPair>(options.adapter.pairs.map((p) => [p.name, p]))
	const outTensors: GGUFTensor[] = []
	let outOffset = 0
	for (let i = 0; i < header.tensors.length; i += 1) {
		const tensor = header.tensors[i]
		if (tensor === undefined) continue
		const isTargeted = options.scale !== 0 && byName.has(tensor.name)
		const next: GGUFTensor = {
			name: tensor.name,
			dimensions: tensor.dimensions,
			format: isTargeted ? 'Q8_0' : tensor.format,
			offset: outOffset,
		}
		outTensors.push(next)
		outOffset = alignOffset(outOffset + computeTensorBytes(next), alignment)
	}
	const srcTensorSection = joinBytes(header.tensors.map((tensor) => encodeGGUFTensor(tensor)))
	const tailStart = Math.max(24, header.offset - srcTensorSection.byteLength - alignment)
	const tail = await source.read(tailStart, header.offset - tailStart)
	const maxCandidate = tail.byteLength - srcTensorSection.byteLength
	const matchedCandidate = Array.from({ length: maxCandidate + 1 }, (_, i) => i).find(
		(candidate) => {
			if (
				alignOffset(tailStart + candidate + srcTensorSection.byteLength, alignment) !==
				header.offset
			) {
				return false
			}
			for (let i = 0; i < srcTensorSection.byteLength; i += 1) {
				if (tail[candidate + i] !== srcTensorSection[i]) return false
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
	for (let pos = 24; pos < metadataEnd; pos += MERGE_CHUNK_BYTES) {
		yield await source.read(pos, Math.min(MERGE_CHUNK_BYTES, metadataEnd - pos))
	}
	const outTensorSection = joinBytes(outTensors.map((tensor) => encodeGGUFTensor(tensor)))
	yield outTensorSection
	const headerLength = metadataEnd + outTensorSection.byteLength
	const headerPadded = alignOffset(headerLength, alignment)
	if (headerPadded > headerLength) yield new Uint8Array(headerPadded - headerLength)
	for (let index = 0; index < header.tensors.length; index += 1) {
		const srcTensor = header.tensors[index]
		const outTensor = outTensors[index]
		if (srcTensor === undefined || outTensor === undefined) continue
		const pair = options.scale === 0 ? undefined : byName.get(srcTensor.name)
		const outBytes = computeTensorBytes(outTensor)
		if (pair === undefined) {
			const srcBytes = computeTensorBytes(srcTensor)
			for (let pos = 0; pos < srcBytes; pos += MERGE_CHUNK_BYTES) {
				yield await source.read(
					header.offset + srcTensor.offset + pos,
					Math.min(MERGE_CHUNK_BYTES, srcBytes - pos),
				)
			}
		} else {
			const columns = pair.columns
			const rows = pair.rows
			const factor = options.scale * (pair.alpha / pair.rank)
			const block = GGUF_BLOCKS[srcTensor.format]
			const rowBytes = (columns / block.elements) * block.bytes
			for (let rowStart = 0; rowStart < rows; rowStart += MERGE_ROW_STRIP) {
				const rowCount = Math.min(MERGE_ROW_STRIP, rows - rowStart)
				const baseStrip = widenTensor(
					await source.read(
						header.offset + srcTensor.offset + rowStart * rowBytes,
						rowCount * rowBytes,
					),
					srcTensor.format,
				)
				const merged = addLoRAStrip(baseStrip, pair, rowStart, rowCount, factor)
				yield encodeQ80Stochastic(merged, options.seed, 0, index, rowStart * columns)
			}
		}
		const pad = alignOffset(outBytes, alignment) - outBytes
		if (pad > 0) yield new Uint8Array(pad)
	}
}

async function evaluatePromptNLL(
	backbone: BackboneInterface,
	prompts: ReadonlyArray<{ readonly prompt: string; readonly target: string }>,
): Promise<{ readonly meanNLL: number; readonly exact: number }> {
	let nllSum = 0
	let exact = 0
	let scored = 0
	for (let idx = 0; idx < prompts.length; idx += 1) {
		const spec = prompts[idx]
		if (spec === undefined) continue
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
			(bestIdx, value, i, arr) =>
				value > (arr[bestIdx] ?? Number.NEGATIVE_INFINITY) ? i : bestIdx,
			0,
		)
		if (bestIndex === target) exact += 1
		const sumExp = logits.reduce((acc, value) => acc + Math.exp(value - maxLogit), 0)
		const targetLogit = logits[target] ?? maxLogit
		nllSum += -(targetLogit - maxLogit - Math.log(sumExp))
		scored += 1
	}
	return {
		meanNLL: scored > 0 ? nllSum / scored : 0,
		exact,
	}
}

async function scoreGGUFFile(
	ggufPath: string,
	prompts: ReadonlyArray<{ readonly prompt: string; readonly target: string }>,
): Promise<{ readonly meanNLL: number; readonly exact: number }> {
	const backbone = await createBackbone(await createFileSource(ggufPath), {
		executor: createThreadExecutor(createNodeThreadHost()),
		strict: true,
		limit: 256,
	})
	try {
		return await evaluatePromptNLL(backbone, prompts)
	} finally {
		await backbone.destroy()
	}
}

async function measureRealSmolLM2(
	synthetic: ReturnType<typeof measureSyntheticSurvival>,
): Promise<void> {
	const smollm2Path = resolveOllamaSmolLM2Path()
	const recordsDir = join(TRAIN_WORKSPACE_ROOT, 'studies', 'records')
	const seal = readStudySealManifest(recordsDir)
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
		const adapterBytes = await runWebGpuAdapterFit(smollm2Path, trainRows, seal.seed)
		const trainedAdapter = new Adapter(await readAdapter(new MemorySource(adapterBytes)))

		const overallSet = [
			...slice.verdict.map((v) => ({ prompt: v.prompt, target: ` ${v.expected}` })),
			...slice.prompts.slice(0, 8).map((p) => ({ prompt: p.prompt, target: p.target })),
		]
		const heldOutSet = slice.verdict
			.filter((v) => v.domain === 'shipment' || v.domain === 'permit')
			.map((v) => ({ prompt: v.prompt, target: ` ${v.expected}` }))

		const baseOverall = await scoreGGUFFile(smollm2Path, overallSet)
		const baseHeldOut = await scoreGGUFFile(smollm2Path, heldOutSet)

		const regimes: ReadonlyArray<{ readonly name: string; readonly scale: number }> = [
			{ name: 'full', scale: 1 },
			{ name: 'attenuated_0.05x', scale: 0.05 },
		]
		const realResults: Record<string, unknown> = {
			baseOverall,
			baseHeldOut,
			overallCount: overallSet.length,
			heldOutCount: heldOutSet.length,
		}

		for (const regime of regimes) {
			const f32Path = join(scratch.path, `smollm2-${regime.name}-f32.gguf`)
			const q80NearPath = join(scratch.path, `smollm2-${regime.name}-q80-near.gguf`)
			const q80SrPath = join(scratch.path, `smollm2-${regime.name}-q80-sr.gguf`)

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
				q80NearPath,
				mergeGGUF({
					source: await createFileSource(smollm2Path),
					adapter: trainedAdapter,
					scale: regime.scale,
					format: 'Q8_0',
				}),
			)
			await writeStreamToPath(
				q80SrPath,
				mergeGGUFQ80Stochastic({
					sourcePath: smollm2Path,
					adapter: trainedAdapter,
					scale: regime.scale,
					seed: 7,
				}),
			)

			const scoreSplit = async (
				splitSet: ReadonlyArray<{ readonly prompt: string; readonly target: string }>,
				baseScore: { readonly meanNLL: number; readonly exact: number },
			) => {
				const f32Score = await scoreGGUFFile(f32Path, splitSet)
				const nearScore = await scoreGGUFFile(q80NearPath, splitSet)
				const srScore = await scoreGGUFFile(q80SrPath, splitSet)
				const gainF32 = baseScore.meanNLL - f32Score.meanNLL
				const gainNear = baseScore.meanNLL - nearScore.meanNLL
				const gainSr = baseScore.meanNLL - srScore.meanNLL
				return {
					f32MeanNLL: f32Score.meanNLL,
					f32Exact: f32Score.exact,
					q80NearestMeanNLL: nearScore.meanNLL,
					q80NearestExact: nearScore.exact,
					q80SrMeanNLL: srScore.meanNLL,
					q80SrExact: srScore.exact,
					gainF32,
					gainNear,
					gainSr,
					nearestRecovery: gainF32 > 0 ? gainNear / gainF32 : Number.NaN,
					srRecovery: gainF32 > 0 ? gainSr / gainF32 : Number.NaN,
					nearestLowerNLLThanF32: nearScore.meanNLL <= f32Score.meanNLL,
				}
			}

			realResults[regime.name] = {
				overall: await scoreSplit(overallSet, baseOverall),
				heldOut: await scoreSplit(heldOutSet, baseHeldOut),
			}
		}

		const fullStats = realResults['full']
		const fullOverall =
			isRecord(fullStats) && isRecord(fullStats['overall']) ? fullStats['overall'] : {}
		const fullHeld =
			isRecord(fullStats) && isRecord(fullStats['heldOut']) ? fullStats['heldOut'] : {}
		const fullOverallRec =
			typeof fullOverall['nearestRecovery'] === 'number'
				? fullOverall['nearestRecovery']
				: Number.NaN
		const fullHeldRec =
			typeof fullHeld['nearestRecovery'] === 'number' ? fullHeld['nearestRecovery'] : Number.NaN
		const fullSrRec =
			typeof fullOverall['srRecovery'] === 'number' ? fullOverall['srRecovery'] : Number.NaN
		const fullGainF32 =
			typeof fullOverall['gainF32'] === 'number' ? fullOverall['gainF32'] : Number.NaN
		const heldGainF32 = typeof fullHeld['gainF32'] === 'number' ? fullHeld['gainF32'] : Number.NaN

		const verdict =
			!Number.isFinite(fullOverallRec) ||
			!Number.isFinite(fullHeldRec) ||
			fullGainF32 <= 0 ||
			heldGainF32 <= 0
				? 'INVALID_GAIN'
				: fullOverallRec >= PRUNE_RECOVERY_FLOOR && fullHeldRec >= PRUNE_RECOVERY_FLOOR
					? 'PRUNE'
					: fullSrRec > fullOverallRec
						? 'GO'
						: 'AMBIGUOUS'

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
