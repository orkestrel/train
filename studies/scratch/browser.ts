import type { BackwardInterface, TokenSpan } from '@orkestrel/infer'
import type {
	ScratchBrowserBridgeInterface,
	ScratchLatencyProbeRequest,
	ScratchLatencyProbeResult,
	ScratchTimingProbeRequest,
	ScratchTimingProbeResult,
} from './types.ts'
import {
	BACKWARD_SEGMENT,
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
	readGGUFHeader,
	writeWeights,
} from '@orkestrel/infer'
import { buildInitialGGUF } from '@orkestrel/train'
import {
	SCRATCH_BRIDGE_KEY,
	SCRATCH_BRIDGE_READY_KEY,
	SCRATCH_LLAMA_TARGETS,
	SCRATCH_VOCABULARY,
} from './constants.ts'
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

const SCRATCH_BRIDGE: ScratchBrowserBridgeInterface = {
	timing: probeScratchWebGPUTiming,
	latency: probeScratchWebGPULatency,
}

Reflect.set(globalThis, SCRATCH_BRIDGE_KEY, SCRATCH_BRIDGE)
Reflect.set(globalThis, SCRATCH_BRIDGE_READY_KEY, true)
