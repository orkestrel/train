import type { AdapterTarget } from '@orkestrel/infer'
import type {
	StudyResumeArtifactState,
	StudyResumeCheckpointState,
	StudyResumeProgressState,
} from './types.ts'

/** Lists the HTTP route prefix mounting `/scratch-checkpoint` persistence endpoints. */
export const STUDY_HTTP_CHECKPOINT_PREFIX = '/scratch-checkpoint'

/** Validates a single decimal HTTP `Content-Length` header string. */
export const STUDY_HTTP_CONTENT_LENGTH_PATTERN: RegExp = Object.freeze(/^[0-9]+$/u)

/** Lists canonical checkpoint states modeled by {@link resolveStudyResumePlan}. */
export const STUDY_RESUME_CHECKPOINT_STATES: readonly StudyResumeCheckpointState[] = Object.freeze([
	'absent',
	'partial',
	'final',
])

/** Lists canonical artifact integrity states modeled by {@link resolveStudyResumePlan}. */
export const STUDY_RESUME_ARTIFACT_STATES: readonly StudyResumeArtifactState[] = Object.freeze([
	'absent',
	'valid',
	'corrupt',
	'mismatched',
])

/** Lists canonical evaluation progress log states modeled by {@link resolveStudyResumePlan}. */
export const STUDY_RESUME_PROGRESS_STATES: readonly StudyResumeProgressState[] = Object.freeze([
	'absent',
	'partial',
	'complete',
	'truncatedTail',
	'corruptInterior',
])

/** Lists the canonical LoRA projection targets used across `Qwen3.5-0.8B` studies. */
export const STUDY_QWEN35_LORA_TARGETS: readonly AdapterTarget[] = Object.freeze([
	'attn_qkv',
	'ssm_out',
	'attn_q',
	'attn_v',
	'attn_output',
	'ffn_down',
])

/** Names the `tev1:0.8b` library model served over Ollama `/v1/systemone`. */
export const STUDY_TEV1_MODEL = 'tev1:0.8b'

/** Lists path segments from `OLLAMA_MODELS` to the `tev1:0.8b` v1 manifest file. */
export const STUDY_TEV1_MANIFEST_SEGMENTS: readonly string[] = Object.freeze([
	'manifests',
	'registry.ollama.ai',
	'library',
	'tev1',
	'0.8b',
])

/** Lists path segments from `OLLAMA_MODELS` to the `tev1:0.8b` v2 manifest file. */
export const STUDY_TEV1_MANIFEST_V2_SEGMENTS: readonly string[] = Object.freeze([
	'manifests-v2',
	'ollama.com',
	'library',
	'tev1',
	'0.8b',
])

/** Names the `hf.co/sky7350/Mica-v0.1-4B:Q4_K_M` model served by Ollama. */
export const STUDY_MICA_MODEL = 'hf.co/sky7350/Mica-v0.1-4B:Q4_K_M'

/** Lists path segments from `OLLAMA_MODELS` to the `Mica-v0.1-4B:Q4_K_M` manifest file. */
export const STUDY_MICA_MANIFEST_SEGMENTS: readonly string[] = Object.freeze([
	'manifests',
	'hf.co',
	'sky7350',
	'Mica-v0.1-4B',
	'Q4_K_M',
])

/** Lists execution devices supported by `startStudySystemOneDaemon`. */
export const STUDY_SYSTEMONE_DEVICES = Object.freeze(['cpu', 'gpu'] as const)

/** Holds the default bin count used when computing binned Expected Calibration Error. */
export const STUDY_CALIBRATION_BINS = 5

/** Holds the default maximum checkpoint HTTP PUT body limit (`256 MiB`, sufficient for 4B LoRA + AdamW state). */
export const STUDY_HTTP_CHECKPOINT_MAX_BODY_BYTES = 256 * 1024 * 1024

/** Serves the in-page WebGPU runner HTML driving `Finetuner`, `InferJudge(readout)`, `generate`, and `embed`. */
export const STUDY_GPU_BROWSER_HTML = `<!doctype html><html><body><script type="module">
import * as infer from '@orkestrel/infer'
import * as train from '@src/core'
import { createStudyHTTPCheckpointStore } from '/studies/shared/factories.ts'

const models = new Map()
const artifacts = new Map()
let nextArtifactId = 1

function encodeBase64(bytes) {
	const chunkSize = 0x8000
	const parts = []
	for (let i = 0; i < bytes.byteLength; i += chunkSize) {
		parts.push(String.fromCharCode(...bytes.subarray(i, Math.min(i + chunkSize, bytes.byteLength))))
	}
	return btoa(parts.join(''))
}

function decodeBase64(text) {
	const bin = atob(text)
	const out = new Uint8Array(bin.length)
	for (let i = 0; i < bin.length; i += 1) out[i] = bin.charCodeAt(i)
	return out
}

async function ensureModel(key, url, limit) {
	const cached = models.get(key)
	if (cached !== undefined && cached.limit >= limit) return cached
	if (cached !== undefined && cached.backbone !== undefined) {
		await cached.backbone.destroy()
	}
	const buf = new Uint8Array(await (await fetch(url)).arrayBuffer())
	const digest = await infer.digestBytes(buf)
	const header = infer.readGGUFHeader(buf)
	const architecture = infer.readArchitecture(header.metadata)
	const tokenizer = infer.createTokenizer(header.metadata)
	const weights = infer.computeWeightLayout(architecture, limit, header.tensors)
	const pages = Math.ceil(weights.length / infer.MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	infer.writeWeights(memory, buf, header, weights)
	const entry = { buf, digest, architecture, tokenizer, weights, memory, limit, backbone: undefined, strict: false }
	models.set(key, entry)
	return entry
}

async function ensureForwardBackbone(entry, strict) {
	if (entry.backbone !== undefined && entry.strict === strict) return entry.backbone
	if (entry.backbone !== undefined) {
		await entry.backbone.destroy()
		entry.backbone = undefined
	}
	entry.backbone = await infer.createBackbone(new infer.MemorySource(entry.buf), {
		executor: infer.createSerialExecutor(),
		forward: (opts, sig) =>
			infer.createGraphicsForward(
				{ ...opts, request: { powerPreference: 'high-performance' } },
				sig,
			),
		strict,
		limit: entry.limit,
	})
	entry.strict = strict
	return entry.backbone
}

async function releaseForwardBackbone(entry) {
	if (entry.backbone !== undefined) {
		const bb = entry.backbone
		entry.backbone = undefined
		await bb.destroy()
	}
}

async function applyHandle(backbone, handle, scale) {
	await backbone.adapt?.(undefined)
	await backbone.section?.(undefined)
	if (handle === undefined) return
	const stored = artifacts.get(handle)
	if (stored === undefined) throw new Error('Missing GPU artifact ' + handle)
	if (stored.mode === 'adapter' && stored.adapter !== undefined) {
		const target = scale === undefined ? stored.adapter : stored.adapter.scaled(scale)
		await backbone.adapt?.(target)
	} else if (stored.mode === 'section' && stored.section !== undefined) {
		await backbone.section?.(stored.section)
	}
}

async function runFinetune(req) {
	const entry = await ensureModel(req.modelKey, req.modelUrl, req.loop.limit)
	await releaseForwardBackbone(entry)
	const backward = await infer.createGraphicsBackward({
		context: { memory: entry.memory, strict: false, architecture: entry.architecture, limit: req.loop.limit },
		weights: entry.weights,
		base: entry.digest,
		request: { powerPreference: 'high-performance' },
	})
	try {
		const stepStats = { total: 0, count: 0 }
		const accStats = { total: 0, count: 0 }
		const t0 = performance.now()
		const finetuner = new train.Finetuner({
			mode: req.mode,
			backward,
			tokenizer: entry.tokenizer,
			architecture: entry.architecture,
			base: entry.digest,
			rows: req.rows,
			...(req.adapter === undefined ? {} : { adapter: req.adapter }),
			...(req.section === undefined ? {} : { section: req.section }),
			...(req.preference === undefined ? {} : { preference: req.preference }),
			...(req.checkpoint === undefined
				? {}
				: {
						checkpoint: {
							store: createStudyHTTPCheckpointStore(),
							id: req.checkpoint.id,
							every: req.checkpoint.every,
							resume: req.checkpoint.resume,
						},
					}),
			optimizer: req.optimizer,
			loop: req.loop,
		})
		const startState = { resumed: false }
		finetuner.emitter.on('start', (event) => {
			startState.resumed = event.resumed
		})
		finetuner.emitter.on('checkpoint', (event) => {
			console.log('[study-shared:checkpoint] id=' + event.id + ' step=' + event.step + ' bytes=' + event.bytes)
		})
		finetuner.emitter.on('metric', (name, value) => {
			if (name === 'step' && Number.isFinite(value)) {
				stepStats.total += value
				stepStats.count += 1
			} else if (name === 'accumulate' && Number.isFinite(value)) {
				accStats.total += value
				accStats.count += 1
			}
		})
		const result = await finetuner.execute()
		const trainMs = Math.round(performance.now() - t0)
		const handle = 'art-' + String(nextArtifactId)
		nextArtifactId += 1
		artifacts.set(handle, {
			mode: req.mode,
			adapter: result.adapter,
			section: result.section,
		})
		const prefSteps = result.history.filter((h) => typeof h.preference === 'number' && Number.isFinite(h.preference))
		const winSteps = result.history.filter((h) => typeof h.wins === 'number' && Number.isFinite(h.wins))
		return {
			base: result.adapter?.base ?? result.section?.base ?? entry.digest,
			handle,
			base64: encodeBase64(result.bytes),
			trainMs,
			peakVramBytes: null,
			meanStepMs: stepStats.count > 0 ? Math.round((stepStats.total / stepStats.count) * 1000) / 1000 : null,
			meanAccumulateMs: accStats.count > 0 ? Math.round((accStats.total / accStats.count) * 1000) / 1000 : null,
			...(startState.resumed || result.history.length === 0 ? {} : { firstLoss: result.history[0].loss }),
			...(result.history.length === 0 ? {} : { lastLoss: result.history[result.history.length - 1].loss }),
			step: result.step,
			resumed: startState.resumed,
			...(prefSteps.length > 0
				? {
						firstPreferenceLoss: prefSteps[0].preference,
						lastPreferenceLoss: prefSteps[prefSteps.length - 1].preference,
					}
				: {}),
			...(winSteps.length > 0
				? {
						meanStepWinRate: winSteps.reduce((sum, s) => sum + s.wins, 0) / winSteps.length,
					}
				: {}),
			held: [...result.held],
		}
	} finally {
		await backward.destroy()
	}
}

async function runRegisterAdapter(req) {
	const bytes = decodeBase64(req.base64)
	const adapter = new infer.Adapter(await infer.readAdapter(new infer.MemorySource(bytes)))
	const handle = 'art-' + String(nextArtifactId)
	nextArtifactId += 1
	artifacts.set(handle, { mode: 'adapter', adapter, section: undefined })
	return { handle }
}

function extractJudgeAnswer(res, errorPrefix, itemId) {
	const answer = res.answers['q']
	if (answer === undefined) {
		throw new Error(errorPrefix + itemId)
	}
	const probs =
		answer.form === 'noul' && typeof answer.noul === 'number' && Number.isFinite(answer.noul)
			? { true: answer.noul, false: 1 - answer.noul }
			: (answer.probabilities ?? {})
	const entries = Object.entries(probs)
	let winner = ''
	let best = Number.NEGATIVE_INFINITY
	for (const [k, v] of entries) {
		if (v > best) {
			best = v
			winner = k
		}
	}
	return { winner, probs }
}

async function runJudgeReadout(req) {
	const entry = await ensureModel(req.modelKey, req.modelUrl, req.limit)
	const bb = await ensureForwardBackbone(entry, req.strict === true)
	await applyHandle(bb, req.handle, req.scale)
	const judge = infer.createInferJudge({ backbone: bb, readout: true })
	const items = []
	const tStart = performance.now()
	try {
		for (const item of req.items) {
			const t0 = performance.now()
			const res = await judge.ask(
				{ state: item.state, questions: { q: item.question } },
				new AbortController().signal,
			)
			const { winner, probs } = extractJudgeAnswer(res, 'InferJudge returned no answer for item ', item.id)
			items.push({
				id: item.id,
				winner,
				probabilities: probs,
				ms: Math.round((performance.now() - t0) * 1000) / 1000,
			})
		}
		return {
			base: bb.digest,
			totalMs: Math.round((performance.now() - tStart) * 1000) / 1000,
			items,
		}
	} finally {
		await bb.adapt?.(undefined)
		await bb.section?.(undefined)
	}
}

async function runGenerate(req) {
	const entry = await ensureModel(req.modelKey, req.modelUrl, req.limit)
	const bb = await ensureForwardBackbone(entry, req.strict === true)
	await applyHandle(bb, req.handle, req.scale)
	const items = []
	const tStart = performance.now()
	try {
		for (const item of req.items) {
			const t0 = performance.now()
			const ids = bb.tokenizer.encode(item.prompt)
			const sampler =
				item.temperature !== undefined && item.temperature > 0
					? infer.createSampler({
							temperature: item.temperature,
							...(item.topK === undefined ? {} : { topK: item.topK }),
							...(item.seed === undefined ? {} : { seed: item.seed }),
						})
					: undefined
			const outIds = []
			const stopRe = item.stopPattern === undefined ? undefined : new RegExp(item.stopPattern, 'i')
			for await (const tok of bb.generate(ids, {
				limit: item.maxTokens,
				...(sampler === undefined ? {} : { sampler }),
			})) {
				outIds.push(tok)
				if (outIds.length >= item.maxTokens) break
				if (stopRe !== undefined && stopRe.test(bb.tokenizer.decode(outIds))) break
			}
			items.push({
				id: item.id,
				text: bb.tokenizer.decode(outIds),
				tokens: outIds.length,
				ms: Math.round((performance.now() - t0) * 1000) / 1000,
			})
		}
		return {
			base: bb.digest,
			totalMs: Math.round((performance.now() - tStart) * 1000) / 1000,
			items,
		}
	} finally {
		await bb.adapt?.(undefined)
		await bb.section?.(undefined)
	}
}

async function runEmbed(req) {
	const entry = await ensureModel(req.modelKey, req.modelUrl, req.limit)
	const bb = await ensureForwardBackbone(entry, false)
	await applyHandle(bb, req.handle, undefined)
	const vectors = []
	const tStart = performance.now()
	try {
		for (const state of req.states) {
			const ids = bb.tokenizer.encode(state)
			const vec = await bb.embed(ids, req.depth)
			vectors.push(Array.from(vec))
		}
		return {
			base: bb.digest,
			totalMs: Math.round((performance.now() - tStart) * 1000) / 1000,
			vectors,
		}
	} finally {
		await bb.adapt?.(undefined)
		await bb.section?.(undefined)
	}
}

async function runTrainHead(req) {
	const entry = await ensureModel(req.modelKey, req.modelUrl, req.limit)
	const bb = await ensureForwardBackbone(entry, false)
	await applyHandle(bb, req.handle, req.scale)
	const t0 = performance.now()
	try {
		const trainer = new train.Trainer({
			backbone: bb,
			depth: req.depth,
			question: req.question,
			...(req.target === undefined ? {} : { target: req.target }),
			...(req.folds === undefined ? {} : { folds: req.folds }),
			...(req.repeats === undefined ? {} : { repeats: req.repeats }),
			...(req.seed === undefined ? {} : { seed: req.seed }),
			...(req.penalties === undefined ? {} : { penalties: req.penalties }),
		})
		const result = await trainer.execute(req.rows)
		const trainMs = Math.round(performance.now() - t0)
		return {
			base: bb.digest,
			base64: encodeBase64(result.bytes),
			record: result.record,
			labels: result.labels,
			selection: result.selection,
			held: [...result.held],
			trainMs,
		}
	} finally {
		await bb.adapt?.(undefined)
		await bb.section?.(undefined)
	}
}

async function runCalibrateHead(req) {
	const entry = await ensureModel(req.modelKey, req.modelUrl, req.limit)
	const bb = await ensureForwardBackbone(entry, false)
	await applyHandle(bb, req.handle, req.scale)
	const t0 = performance.now()
	try {
		const headBytes = decodeBase64(req.headBase64)
		const header = infer.readGGUFHeader(headBytes)
		const record = infer.readHeadRecord(header.metadata)
		const weights = infer.readHeadWeights(headBytes, header, record.labels.length)
		const result = await train.calibrateHead({
			backbone: bb,
			question: req.question,
			record,
			weights,
			rows: req.rows,
			...(req.target === undefined ? {} : { target: req.target }),
		})
		const calibrateMs = Math.round(performance.now() - t0)
		return {
			base: bb.digest,
			base64: encodeBase64(result.bytes),
			record: result.record,
			before: result.before,
			calibration: result.calibration,
			labels: result.labels,
			calibrateMs,
		}
	} finally {
		await bb.adapt?.(undefined)
		await bb.section?.(undefined)
	}
}

async function runEvalHead(req) {
	const entry = await ensureModel(req.modelKey, req.modelUrl, req.limit)
	const bb = await ensureForwardBackbone(entry, req.strict === true)
	await applyHandle(bb, req.handle, req.scale)
	const head = await infer.createHead(new infer.MemorySource(decodeBase64(req.headBase64)), {
		backbone: bb,
	})
	const judge = infer.createInferJudge({ backbone: bb, heads: [head] })
	const items = []
	const tStart = performance.now()
	try {
		for (const item of req.items) {
			const t0 = performance.now()
			const res = await judge.ask(
				{ state: item.state, questions: { q: item.question } },
				new AbortController().signal,
			)
			const { winner, probs } = extractJudgeAnswer(res, 'InferJudge head returned no answer for item ', item.id)
			items.push({
				id: item.id,
				winner,
				probabilities: probs,
				ms: Math.round((performance.now() - t0) * 1000) / 1000,
			})
		}
		return {
			base: bb.digest,
			totalMs: Math.round((performance.now() - tStart) * 1000) / 1000,
			items,
		}
	} finally {
		await bb.adapt?.(undefined)
		await bb.section?.(undefined)
	}
}

async function computeCompletionNll(bb, promptIds, completionIds, limit) {
	if (promptIds.length === 0 || completionIds.length === 0) {
		throw new Error('Pair scoring requires non-empty prompt and completion tokens.')
	}
	const fullIds = [...promptIds, ...completionIds]
	if (fullIds.length > limit) {
		throw new Error('Pair scoring sequence length ' + String(fullIds.length) + ' exceeds limit ' + String(limit))
	}
	let nllSum = 0
	for (let pos = promptIds.length; pos < fullIds.length; pos += 1) {
		const logits = await bb.predict(fullIds.slice(0, pos))
		const targetId = fullIds[pos]
		let maxLogit = Number.NEGATIVE_INFINITY
		for (let i = 0; i < logits.length; i += 1) {
			if (logits[i] > maxLogit) maxLogit = logits[i]
		}
		let sumExp = 0
		for (let i = 0; i < logits.length; i += 1) {
			sumExp += Math.exp(logits[i] - maxLogit)
		}
		const nll = -(logits[targetId] - maxLogit - Math.log(sumExp))
		nllSum += nll
	}
	return nllSum / completionIds.length
}

async function runScorePairs(req) {
	const entry = await ensureModel(req.modelKey, req.modelUrl, req.limit)
	const bb = await ensureForwardBackbone(entry, req.strict === true)
	await applyHandle(bb, req.handle, req.scale)
	const items = []
	const tStart = performance.now()
	try {
		for (const item of req.items) {
			const t0 = performance.now()
			const promptIds = bb.tokenizer.encode(item.prompt)
			const chosenIds = bb.tokenizer.encode(item.chosen)
			const rejectedIds = bb.tokenizer.encode(item.rejected)
			const chosenNll = await computeCompletionNll(bb, promptIds, chosenIds, req.limit)
			const rejectedNll = await computeCompletionNll(bb, promptIds, rejectedIds, req.limit)
			const margin = rejectedNll - chosenNll
			items.push({
				id: item.id,
				chosenNll,
				rejectedNll,
				chosenTokens: chosenIds.length,
				rejectedTokens: rejectedIds.length,
				margin,
				won: chosenNll < rejectedNll,
				ms: Math.round((performance.now() - t0) * 1000) / 1000,
			})
		}
		return {
			base: bb.digest,
			totalMs: Math.round((performance.now() - tStart) * 1000) / 1000,
			items,
		}
	} finally {
		await bb.adapt?.(undefined)
		await bb.section?.(undefined)
	}
}

async function runClear() {
	for (const entry of models.values()) {
		await releaseForwardBackbone(entry)
	}
	models.clear()
	artifacts.clear()
	return { ok: true }
}

globalThis.studySharedGpu = {
	async dispatch(req) {
		if (req.op === 'finetune') return runFinetune(req)
		if (req.op === 'registerAdapter') return runRegisterAdapter(req)
		if (req.op === 'trainHead') return runTrainHead(req)
		if (req.op === 'calibrateHead') return runCalibrateHead(req)
		if (req.op === 'evalHead') return runEvalHead(req)
		if (req.op === 'judgeReadout') return runJudgeReadout(req)
		if (req.op === 'generate') return runGenerate(req)
		if (req.op === 'scorePairs') return runScorePairs(req)
		if (req.op === 'embed') return runEmbed(req)
		if (req.op === 'clear') return runClear()
		throw new Error('Unknown studySharedGpu op ' + String(req.op))
	},
}
globalThis.studySharedGpuReady = true
</script></body></html>`
