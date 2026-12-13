import type { BackwardInterface, Digest, TokenSpan } from '@orkestrel/infer'
import type { CheckpointEntry, CheckpointStoreInterface } from '@orkestrel/train'
import type {
	ScratchAgreementBridgeRequest,
	ScratchBrowserBridgeInterface,
	ScratchGradientBridgeRequest,
	ScratchGradientTensor,
	ScratchLatencyProbeRequest,
	ScratchLatencyProbeResult,
	ScratchTicketBridgeRequest,
	ScratchTicketBridgeResult,
	ScratchTimingProbeRequest,
	ScratchTimingProbeResult,
} from './types.ts'
import { isString } from '@orkestrel/contract'
import {
	BACKWARD_SEGMENT,
	checkSignal,
	computeMemoryLayout,
	computeWeightLayout,
	createBackbone,
	createGraphicsBackward,
	createGraphicsForward,
	createSerialExecutor,
	digestBytes,
	InferError,
	MEMORY_PAGE,
	MemorySource,
	readArchitecture,
	readGGUFHeader,
	writeWeights,
} from '@orkestrel/infer'
import { buildInitialGGUF, checkCheckpointId } from '@orkestrel/train'
import {
	SCRATCH_BRIDGE_KEY,
	SCRATCH_BRIDGE_READY_KEY,
	SCRATCH_LLAMA_TARGETS,
	SCRATCH_VOCABULARY,
} from './constants.ts'
import { readScratchStepGradient, runScratchLossTrajectory } from './gates.ts'
import {
	buildScratchArchitecture,
	buildScratchProbeMetadata,
	buildScratchRandomTokens,
	computeScratchMedian,
	computeScratchParameterCount,
	computeScratchTokenFlops,
	measureScratchBackboneLatency,
	readScratchRungSpec,
} from './helpers.ts'
import { parseScratchFeedRows, runScratchTicket } from './ticket.ts'

function buildScratchTimingSpans(
	rung: 1 | 2,
	context: number,
	batch: number,
): readonly TokenSpan[] {
	const spans: TokenSpan[] = []
	for (let rowIndex = 0; rowIndex < batch; rowIndex += 1) {
		const tail = buildScratchRandomTokens(
			context - 1,
			SCRATCH_VOCABULARY,
			1000 + rung * 100 + rowIndex,
		)
		const tokens = new Uint32Array(context)
		tokens[0] = SCRATCH_VOCABULARY - 2
		for (let pos = 0; pos < tail.length; pos += 1) {
			tokens[pos + 1] = tail[pos] ?? 0
		}
		spans.push({ tokens, prompt: 1 })
	}
	return spans
}

async function runScratchBackwardStep(
	backward: BackwardInterface,
	spans: readonly TokenSpan[],
	step: number,
	batch: number,
): Promise<void> {
	await backward.zero()
	for (const span of spans) {
		await backward.accumulate(span)
	}
	await backward.step({
		step,
		rate: 3e-4,
		decay: 0.01,
		first: 0.9,
		second: 0.999,
		epsilon: 1e-8,
		clip: 1,
		scale: 1 / batch,
	})
}

async function fetchScratchStore(
	url: string,
	init: RequestInit,
	label: string,
	signal?: AbortSignal,
): Promise<Response> {
	checkSignal(signal, label)
	try {
		const response = await fetch(url, {
			...init,
			...(signal === undefined ? {} : { signal }),
		})
		checkSignal(signal, label)
		return response
	} catch (error) {
		checkSignal(signal, label)
		throw error
	}
}

async function fetchScratchAssetBytes(path: string): Promise<Uint8Array<ArrayBuffer>> {
	const response = await fetch(path)
	if (!response.ok) {
		throw new InferError(`Failed to fetch scratch asset ${path} (${response.status}).`, {
			code: 'SOURCE',
			context: { path, status: response.status },
		})
	}
	return new Uint8Array(await response.arrayBuffer())
}

async function fetchScratchAssetText(path: string): Promise<string> {
	const response = await fetch(path)
	if (!response.ok) {
		throw new InferError(`Failed to fetch scratch asset ${path} (${response.status}).`, {
			code: 'SOURCE',
			context: { path, status: response.status },
		})
	}
	return response.text()
}

async function postScratchSectionBytes(bytes: Uint8Array<ArrayBuffer>): Promise<Digest> {
	const sectionDigest = await digestBytes(bytes)
	const response = await fetch('/scratch-section', {
		method: 'POST',
		headers: { 'content-type': 'application/octet-stream' },
		body: bytes,
	})
	if (!response.ok) {
		throw new InferError(`Failed to upload scratch section bytes (${response.status}).`, {
			code: 'SOURCE',
			context: { status: response.status },
		})
	}
	return sectionDigest
}

/**
 * Creates a fetch-backed {@link CheckpointStoreInterface} communicating with the local scratch Vite HTTP endpoints.
 *
 * @param baseUrl - Origin prefix for checkpoint HTTP requests (pass `''` for same-origin requests)
 * @returns Asynchronous checkpoint store delegating persistence to `/scratch-checkpoint`
 *
 * @example
 * ```ts
 * const store = createScratchHttpCheckpointStore('')
 * ```
 */
export function createScratchHttpCheckpointStore(baseUrl: string): CheckpointStoreInterface {
	const prefix = baseUrl.replace(/\/+$/u, '')
	return {
		async save(entry: CheckpointEntry, signal?: AbortSignal): Promise<void> {
			checkSignal(signal, 'The checkpoint save')
			checkCheckpointId(entry.id)
			const response = await fetchScratchStore(
				`${prefix}/scratch-checkpoint/${encodeURIComponent(entry.id)}`,
				{
					method: 'PUT',
					headers: { 'content-type': 'application/octet-stream' },
					body: entry.bytes,
				},
				'The checkpoint save',
				signal,
			)
			if (!response.ok) {
				throw new InferError(`Failed to save checkpoint "${entry.id}" (${response.status}).`, {
					code: 'SOURCE',
					context: { id: entry.id, status: response.status },
				})
			}
		},
		async load(id: string, signal?: AbortSignal): Promise<CheckpointEntry | undefined> {
			checkSignal(signal, 'The checkpoint load')
			checkCheckpointId(id)
			const response = await fetchScratchStore(
				`${prefix}/scratch-checkpoint/${encodeURIComponent(id)}`,
				{ method: 'GET' },
				'The checkpoint load',
				signal,
			)
			if (response.status === 404) {
				return undefined
			}
			if (!response.ok) {
				throw new InferError(`Failed to load checkpoint "${id}" (${response.status}).`, {
					code: 'SOURCE',
					context: { id, status: response.status },
				})
			}
			const bytes = new Uint8Array(await response.arrayBuffer())
			checkSignal(signal, 'The checkpoint load')
			return { id, bytes }
		},
		async has(id: string, signal?: AbortSignal): Promise<boolean> {
			checkSignal(signal, 'The checkpoint check')
			checkCheckpointId(id)
			const response = await fetchScratchStore(
				`${prefix}/scratch-checkpoint/${encodeURIComponent(id)}`,
				{ method: 'HEAD' },
				'The checkpoint check',
				signal,
			)
			if (response.status === 404) {
				return false
			}
			if (response.ok) {
				return true
			}
			throw new InferError(`Failed to check checkpoint "${id}" (${response.status}).`, {
				code: 'SOURCE',
				context: { id, status: response.status },
			})
		},
		async list(signal?: AbortSignal): Promise<readonly string[]> {
			const response = await fetchScratchStore(
				`${prefix}/scratch-checkpoint`,
				{ method: 'GET' },
				'The checkpoint list',
				signal,
			)
			if (!response.ok) {
				throw new InferError(`Failed to list checkpoints (${response.status}).`, {
					code: 'SOURCE',
					context: { status: response.status },
				})
			}
			const parsed: unknown = await response.json()
			if (!Array.isArray(parsed) || !parsed.every(isString)) {
				throw new InferError('Checkpoint list endpoint returned a malformed identifier array.', {
					code: 'FORMAT',
				})
			}
			return Object.freeze([...parsed])
		},
		async remove(id: string, signal?: AbortSignal): Promise<void> {
			checkSignal(signal, 'The checkpoint removal')
			checkCheckpointId(id)
			const response = await fetchScratchStore(
				`${prefix}/scratch-checkpoint/${encodeURIComponent(id)}`,
				{ method: 'DELETE' },
				'The checkpoint removal',
				signal,
			)
			if (!response.ok && response.status !== 404) {
				throw new InferError(`Failed to remove checkpoint "${id}" (${response.status}).`, {
					code: 'SOURCE',
					context: { id, status: response.status },
				})
			}
		},
		async clear(signal?: AbortSignal): Promise<void> {
			const response = await fetchScratchStore(
				`${prefix}/scratch-checkpoint`,
				{ method: 'DELETE' },
				'The checkpoint clear',
				signal,
			)
			if (!response.ok) {
				throw new InferError(`Failed to clear checkpoints (${response.status}).`, {
					code: 'SOURCE',
					context: { status: response.status },
				})
			}
		},
	}
}

/** Measures WebGPU section training throughput and memory/limit telemetry for one rung and batch configuration. */
export async function probeScratchWebGPUTiming(
	request: ScratchTimingProbeRequest,
): Promise<ScratchTimingProbeResult> {
	if (!Number.isSafeInteger(request.batch) || request.batch < 1) {
		throw new InferError(`Timing batch size ${request.batch} must be a positive safe integer.`, {
			code: 'ARGUMENT',
			context: { batch: request.batch },
		})
	}
	if (!Number.isSafeInteger(request.warmup) || request.warmup < 0) {
		throw new InferError(`Timing warmup steps ${request.warmup} must be non-negative.`, {
			code: 'ARGUMENT',
			context: { warmup: request.warmup },
		})
	}
	if (!Number.isSafeInteger(request.steps) || request.steps < 1) {
		throw new InferError(`Timing step count ${request.steps} must be a positive safe integer.`, {
			code: 'ARGUMENT',
			context: { steps: request.steps },
		})
	}
	if (
		request.segment !== undefined &&
		(!Number.isSafeInteger(request.segment) || request.segment < 1)
	) {
		throw new InferError(
			`Timing segment width ${request.segment} must be a positive safe integer.`,
			{
				code: 'ARGUMENT',
				context: { segment: request.segment },
			},
		)
	}
	const segment = request.segment ?? BACKWARD_SEGMENT
	const spec = readScratchRungSpec(request.rung)
	const architecture = buildScratchArchitecture(spec)
	const baseBytes = buildInitialGGUF({
		architecture,
		context: spec.context,
		metadata: buildScratchProbeMetadata(SCRATCH_VOCABULARY),
		seed: 100 + request.rung,
	})
	const header = readGGUFHeader(baseBytes)
	const base = await digestBytes(baseBytes)
	const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
	if (adapter === null) {
		throw new InferError('WebGPU high-performance adapter is unavailable.', {
			code: 'DEVICE',
		})
	}
	const limits = {
		buffer: adapter.limits.maxBufferSize,
		binding: adapter.limits.maxStorageBufferBindingSize,
	}
	const shaderF16 = adapter.features.has('shader-f16')
	const weights = computeWeightLayout(architecture, spec.context, header.tensors)
	const pages = Math.ceil(weights.length / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	writeWeights(memory, baseBytes, header, weights)

	const backward = await createGraphicsBackward({
		context: {
			memory,
			strict: request.strict,
			architecture,
			limit: spec.context,
		},
		weights,
		base,
		request: { powerPreference: 'high-performance' },
	})
	try {
		await backward.configure({
			mode: 'section',
			segment,
			section: {
				layers: Array.from({ length: architecture.layers }, (_, index) => index),
				targets: [...SCRATCH_LLAMA_TARGETS],
				norms: true,
				format: 'F32',
			},
		})
		const spans = buildScratchTimingSpans(request.rung, spec.context, request.batch)
		for (let warmupIndex = 0; warmupIndex < request.warmup; warmupIndex += 1) {
			await runScratchBackwardStep(backward, spans, warmupIndex + 1, request.batch)
		}
		const timedMs: number[] = []
		for (let stepIndex = 0; stepIndex < request.steps; stepIndex += 1) {
			const startedAt = performance.now()
			await runScratchBackwardStep(backward, spans, request.warmup + stepIndex + 1, request.batch)
			timedMs.push(performance.now() - startedAt)
		}
		const medianStepMs = computeScratchMedian(timedMs)
		const tokensPerStep = request.batch * spec.context
		const rate = tokensPerStep / (medianStepMs / 1000)
		const flops = (rate * computeScratchTokenFlops(architecture, spec.context)) / 1e12
		const memoryBytes =
			weights.length +
			computeScratchParameterCount(architecture) * 16 +
			computeMemoryLayout(architecture, spec.context).weights
		const totalSeconds = timedMs.reduce((sum, value) => sum + value, 0) / 1000
		return {
			timing: {
				rung: request.rung,
				backend: 'webgpu',
				context: spec.context,
				batch: request.batch,
				tokens: tokensPerStep,
				warmup: request.warmup,
				steps: request.steps,
				rate,
				flops,
				memory: memoryBytes,
				limits,
			},
			segment,
			shaderF16,
			medianStepMs,
			totalSeconds,
			stepCount: request.steps,
		}
	} finally {
		await backward.destroy()
	}
}

/** Measures steady-state WebGPU decode latency and serial pair-equivalent latency for one rung. */
export async function probeScratchWebGPULatency(
	request: ScratchLatencyProbeRequest,
): Promise<ScratchLatencyProbeResult> {
	const spec = readScratchRungSpec(request.rung)
	const architecture = buildScratchArchitecture(spec)
	const baseBytes = buildInitialGGUF({
		architecture,
		context: spec.context,
		metadata: buildScratchProbeMetadata(SCRATCH_VOCABULARY),
		seed: 100 + request.rung,
	})
	const backbone = await createBackbone(new MemorySource(baseBytes), {
		executor: createSerialExecutor(),
		forward: (opts, signal) =>
			createGraphicsForward({ ...opts, request: { powerPreference: 'high-performance' } }, signal),
		strict: false,
		limit: spec.context,
	})
	try {
		return await measureScratchBackboneLatency(backbone, request.rung, 'webgpu', spec.context)
	} finally {
		await backbone.destroy()
	}
}

/** Executes one WebGPU training ticket inside Chromium using the HTTP asset and checkpoint endpoints. */
export async function runScratchWebGPUTicket(
	request: ScratchTicketBridgeRequest,
): Promise<ScratchTicketBridgeResult> {
	const baseBytes = await fetchScratchAssetBytes('/scratch-asset/base.gguf')
	const actualBaseDigest = await digestBytes(baseBytes)
	if (actualBaseDigest !== request.base) {
		throw new InferError(
			`Served base.gguf digest ${actualBaseDigest} disagrees with expected ${request.base}.`,
			{ code: 'BINDING', context: { expected: request.base, actual: actualBaseDigest } },
		)
	}
	const feedText = await fetchScratchAssetText('/scratch-asset/feed.jsonl')
	const rows = parseScratchFeedRows(feedText, request.provenance)
	if (rows === undefined) {
		throw new InferError(
			'Failed to parse /scratch-asset/feed.jsonl into valid FinetuneRow records.',
			{ code: 'FORMAT' },
		)
	}
	const run = await runScratchTicket({
		rung: request.rung,
		lineage: request.lineage,
		arm: request.arm,
		backend: 'webgpu',
		baseBytes,
		base: request.base,
		rows,
		totalSteps: request.total,
		checkpointStore: createScratchHttpCheckpointStore(''),
		checkpointId: request.checkpoint,
		checkpointEvery: request.plan.every,
		budgetSeconds: request.plan.budget,
		batch: request.plan.batch,
		segment: request.plan.segment,
		rate: request.plan.rate,
		warmup: request.plan.warmup,
		decay: request.plan.decay,
		first: request.plan.first,
		second: request.plan.second,
		clip: request.plan.clip,
		schedule: request.plan.schedule,
		seed: request.seed,
		ticketNumber: request.ticket,
		date: request.date,
	})
	const sectionDigest =
		run.sectionBytes === undefined ? undefined : await postScratchSectionBytes(run.sectionBytes)
	return Object.freeze({
		ticket: run.ticket,
		completed: run.completed,
		step: run.step,
		...(run.dataset === undefined ? {} : { dataset: run.dataset }),
		...(sectionDigest === undefined ? {} : { section: sectionDigest }),
		history: run.history,
	})
}

/** Runs a strict `F32` WebGPU section loss trajectory over fixed token spans for cross-engine agreement. */
export async function probeScratchWebGPUAgreement(
	request: ScratchAgreementBridgeRequest,
): Promise<readonly number[]> {
	const baseBytes = await fetchScratchAssetBytes('/scratch-asset/base.gguf')
	const actualBaseDigest = await digestBytes(baseBytes)
	if (actualBaseDigest !== request.base) {
		throw new InferError(
			`Served base.gguf digest ${actualBaseDigest} disagrees with expected ${request.base}.`,
			{ code: 'BINDING', context: { expected: request.base, actual: actualBaseDigest } },
		)
	}
	const header = readGGUFHeader(baseBytes)
	const architecture = readArchitecture(header.metadata)
	const limit = Math.max(request.segment, ...request.spans.map((span) => span.length), 2)
	const weights = computeWeightLayout(architecture, limit, header.tensors)
	const pages = Math.ceil(weights.length / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	writeWeights(memory, baseBytes, header, weights)
	const backward = await createGraphicsBackward({
		context: {
			memory,
			strict: true,
			architecture,
			limit,
		},
		weights,
		base: request.base,
		request: { powerPreference: 'high-performance' },
	})
	try {
		const spans: readonly TokenSpan[] = request.spans.map((span) => ({
			tokens: Uint32Array.from(span),
			prompt: 1,
		}))
		return await runScratchLossTrajectory({
			backward,
			spans,
			limit,
			configure: true,
			steps: request.steps,
			...(request.batch === undefined ? {} : { batch: request.batch }),
			segment: request.segment,
			rate: request.rate,
			decay: request.decay,
			first: request.first,
			second: request.second,
			clip: request.clip,
		})
	} finally {
		await backward.destroy()
	}
}

/** Reads strict `F32` WebGPU step-1 analytical gradients over fixed token spans for cross-engine parity checks. */
export async function probeScratchWebGPUGradient(
	request: ScratchGradientBridgeRequest,
): Promise<readonly ScratchGradientTensor[]> {
	const baseBytes = await fetchScratchAssetBytes('/scratch-asset/base.gguf')
	const actualBaseDigest = await digestBytes(baseBytes)
	if (actualBaseDigest !== request.base) {
		throw new InferError(
			`Served base.gguf digest ${actualBaseDigest} disagrees with expected ${request.base}.`,
			{ code: 'BINDING', context: { expected: request.base, actual: actualBaseDigest } },
		)
	}
	const header = readGGUFHeader(baseBytes)
	const architecture = readArchitecture(header.metadata)
	const limit = Math.max(request.segment, ...request.spans.map((span) => span.length), 2)
	const weights = computeWeightLayout(architecture, limit, header.tensors)
	const pages = Math.ceil(weights.length / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	writeWeights(memory, baseBytes, header, weights)
	const backward = await createGraphicsBackward({
		context: {
			memory,
			strict: true,
			architecture,
			limit,
		},
		weights,
		base: request.base,
		request: { powerPreference: 'high-performance' },
	})
	try {
		const spans: readonly TokenSpan[] = request.spans.map((span) => ({
			tokens: Uint32Array.from(span),
			prompt: 1,
		}))
		return await readScratchStepGradient({
			backward,
			spans,
			segment: request.segment,
		})
	} finally {
		await backward.destroy()
	}
}

const SCRATCH_BRIDGE: ScratchBrowserBridgeInterface = {
	timing: probeScratchWebGPUTiming,
	latency: probeScratchWebGPULatency,
	ticket: runScratchWebGPUTicket,
	agreement: probeScratchWebGPUAgreement,
	gradient: probeScratchWebGPUGradient,
}

Reflect.set(globalThis, SCRATCH_BRIDGE_KEY, SCRATCH_BRIDGE)
Reflect.set(globalThis, SCRATCH_BRIDGE_READY_KEY, true)
