import type { BackboneInterface } from '@orkestrel/infer'
import type {
	ScratchFoldInput,
	ScratchFoldParityInput,
	ScratchFoldResult,
	ScratchParity,
	ScratchSeal,
} from './types.ts'
import {
	computeTopK,
	createBackbone,
	createSerialExecutor,
	digestBytes,
	InferError,
	joinBytes,
	MemorySource,
	readGGUFHeader,
} from '@orkestrel/infer'
import { mergeGGUF, readSectionGGUF } from '@orkestrel/train'
import { SCRATCH_VOCABULARY } from './constants.ts'
import { checkScratchFoldedWeights, computeScratchSequenceLoss } from './helpers.ts'

const DEFAULT_BACKBONE_LIMIT = 128

function checkNonNegativeInteger(value: number, label: string, minimum: number): void {
	if (!Number.isSafeInteger(value) || value < minimum) {
		throw new InferError(`${label} must be an integer >= ${minimum}, received ${value}.`, {
			code: 'ARGUMENT',
			context: { label, value, minimum },
		})
	}
}

function computeMaxAbsLogitDelta(left: Float32Array, right: Float32Array): number {
	if (left.length !== right.length) {
		throw new InferError(
			`Logits length mismatch: expected ${left.length}, received ${right.length}.`,
			{ code: 'ARGUMENT', context: { left: left.length, right: right.length } },
		)
	}
	const state = { maxDelta: 0 }
	for (let index = 0; index < left.length; index += 1) {
		const leftValue = left[index] ?? 0
		const rightValue = right[index] ?? 0
		const diff = Math.abs(leftValue - rightValue)
		if (Number.isNaN(diff)) {
			return Number.NaN
		}
		if (diff > state.maxDelta) {
			state.maxDelta = diff
		}
	}
	return state.maxDelta
}

async function measureWindowParities(
	referenceBackbone: BackboneInterface,
	foldedBackbone: BackboneInterface,
	windows: ReadonlyArray<readonly number[]>,
): Promise<{
	readonly maxLogit: number
	readonly meanLossDelta: number
	readonly identical: boolean
}> {
	const state = { maxLogit: 0, totalLossDelta: 0, identical: true }
	for (let index = 0; index < windows.length; index += 1) {
		const window = windows[index]
		if (window === undefined) continue
		const referenceLoss = await computeScratchSequenceLoss(referenceBackbone, window)
		const candidateLoss = await computeScratchSequenceLoss(foldedBackbone, window)
		state.totalLossDelta += Math.abs(referenceLoss - candidateLoss)

		const referenceLogits = await referenceBackbone.predict(window)
		const candidateLogits = await foldedBackbone.predict(window)
		const logitDelta = computeMaxAbsLogitDelta(referenceLogits, candidateLogits)
		if (
			Number.isNaN(logitDelta) ||
			(!Number.isNaN(state.maxLogit) && logitDelta > state.maxLogit)
		) {
			state.maxLogit = logitDelta
		}
		if ((computeTopK(referenceLogits, 1)[0] ?? 0) !== (computeTopK(candidateLogits, 1)[0] ?? 0)) {
			state.identical = false
		}
	}
	return {
		maxLogit: state.maxLogit,
		meanLossDelta: state.totalLossDelta / windows.length,
		identical: state.identical,
	}
}

/**
 * Folds a trained tied section patch into a standalone `F32` GGUF rung seal and computes its digest.
 *
 * @param input - Base GGUF bytes, section patch bytes, and lineage metadata
 * @returns Folded standalone `F32` GGUF bytes and immutable `ScratchSeal` record
 */
export async function foldScratchSeal(input: ScratchFoldInput): Promise<ScratchFoldResult> {
	if (input.baseBytes.byteLength === 0) {
		throw new InferError('Folding a scratch seal requires non-empty base GGUF bytes.', {
			code: 'ARGUMENT',
			context: { byteLength: input.baseBytes.byteLength },
		})
	}
	if (input.sectionBytes.byteLength === 0) {
		throw new InferError('Folding a scratch seal requires non-empty section GGUF bytes.', {
			code: 'ARGUMENT',
			context: { byteLength: input.sectionBytes.byteLength },
		})
	}
	checkNonNegativeInteger(input.rung, 'rung', 1)
	checkNonNegativeInteger(input.lineage, 'lineage', 1)
	checkNonNegativeInteger(input.steps, 'steps', 0)
	checkNonNegativeInteger(input.tokens, 'tokens', 0)

	const baseHeader = readGGUFHeader(input.baseBytes)
	if (baseHeader.tensors.some((tensor) => tensor.name === 'output.weight')) {
		throw new InferError(
			'Folding a scratch seal refuses an untied base GGUF containing output.weight.',
			{
				code: 'ARGUMENT',
				context: { base: input.base },
			},
		)
	}

	const section = await readSectionGGUF(new MemorySource(input.sectionBytes), { base: input.base })
	if (section.entries.some((entry) => entry.name === 'output.weight')) {
		throw new InferError('Folding a scratch seal refuses a section containing output.weight.', {
			code: 'ARGUMENT',
			context: { base: input.base },
		})
	}

	const chunks: Array<Uint8Array<ArrayBuffer>> = []
	for await (const chunk of mergeGGUF({
		source: new MemorySource(input.baseBytes),
		section,
		format: 'F32',
		base: input.base,
	})) {
		chunks.push(chunk)
	}
	const bytes = joinBytes(chunks)

	const foldedHeader = readGGUFHeader(bytes)
	const hasEmbedding = foldedHeader.tensors.some((tensor) => tensor.name === 'token_embd.weight')
	const hasOutput = foldedHeader.tensors.some((tensor) => tensor.name === 'output.weight')
	if (!hasEmbedding || hasOutput) {
		throw new InferError(
			'Folded scratch seal GGUF must remain tied with token_embd.weight and without output.weight.',
			{ code: 'FORMAT', context: { hasEmbedding, hasOutput, base: input.base } },
		)
	}
	checkScratchFoldedWeights(input.baseBytes, section, bytes)

	const digest = await digestBytes(bytes)
	const seal: ScratchSeal = {
		digest,
		rung: input.rung,
		lineage: input.lineage,
		arm: input.arm,
		backend: input.backend,
		base: input.base,
		weights: input.weights,
		manifest: input.manifest,
		steps: input.steps,
		tokens: input.tokens,
		tied: true,
		size: bytes.byteLength,
	}
	return { bytes, seal }
}

/**
 * Measures strict `F32` logit, loss, and greedy-decode parity between a patched base and its folded seal.
 *
 * @param input - Base bytes, section patch bytes, folded seal bytes, and probe token windows
 * @returns Measured `ScratchParity` record across all probe windows
 */
export async function measureScratchFoldParity(
	input: ScratchFoldParityInput,
): Promise<ScratchParity> {
	if (input.baseBytes.byteLength === 0) {
		throw new InferError('Measuring fold parity requires non-empty base GGUF bytes.', {
			code: 'ARGUMENT',
			context: { byteLength: input.baseBytes.byteLength },
		})
	}
	if (input.sectionBytes.byteLength === 0) {
		throw new InferError('Measuring fold parity requires non-empty section GGUF bytes.', {
			code: 'ARGUMENT',
			context: { byteLength: input.sectionBytes.byteLength },
		})
	}
	if (input.foldedBytes.byteLength === 0) {
		throw new InferError('Measuring fold parity requires non-empty folded GGUF bytes.', {
			code: 'ARGUMENT',
			context: { byteLength: input.foldedBytes.byteLength },
		})
	}
	if (input.windows.length < 1) {
		throw new InferError('Measuring fold parity requires at least one probe window.', {
			code: 'ARGUMENT',
			context: { windows: input.windows.length },
		})
	}
	const maxWindowState = { length: 0 }
	for (let index = 0; index < input.windows.length; index += 1) {
		const window = input.windows[index]
		if (window === undefined || window.length < 2) {
			throw new InferError(
				`Probe window at index ${index} must contain at least 2 tokens, received ${window?.length ?? 0}.`,
				{ code: 'ARGUMENT', context: { index, length: window?.length ?? 0 } },
			)
		}
		if (window.length > maxWindowState.length) {
			maxWindowState.length = window.length
		}
	}

	const section = await readSectionGGUF(new MemorySource(input.sectionBytes), { base: input.base })
	const forwardOption = input.forward === undefined ? {} : { forward: input.forward }
	const limitOption =
		maxWindowState.length > DEFAULT_BACKBONE_LIMIT ? { limit: maxWindowState.length } : {}

	const referenceBackbone = await createBackbone(new MemorySource(input.baseBytes), {
		executor: createSerialExecutor(),
		strict: true,
		patch: section,
		...forwardOption,
		...limitOption,
	})
	try {
		const foldedBackbone = await createBackbone(new MemorySource(input.foldedBytes), {
			executor: createSerialExecutor(),
			strict: true,
			...forwardOption,
			...limitOption,
		})
		try {
			if (
				referenceBackbone.architecture.vocabulary !== SCRATCH_VOCABULARY ||
				foldedBackbone.architecture.vocabulary !== SCRATCH_VOCABULARY
			) {
				throw new InferError(
					`Fold parity requires vocabulary ${SCRATCH_VOCABULARY}, received reference ${referenceBackbone.architecture.vocabulary} and folded ${foldedBackbone.architecture.vocabulary}.`,
					{
						code: 'ARGUMENT',
						context: {
							expected: SCRATCH_VOCABULARY,
							reference: referenceBackbone.architecture.vocabulary,
							folded: foldedBackbone.architecture.vocabulary,
						},
					},
				)
			}

			const { maxLogit, meanLossDelta, identical } = await measureWindowParities(
				referenceBackbone,
				foldedBackbone,
				input.windows,
			)

			return {
				transform: 'fold',
				reference: input.reference,
				candidate: input.candidate,
				backend: input.backend,
				windows: input.windows.length,
				logit: maxLogit,
				loss: meanLossDelta,
				identical,
				strict: true,
			}
		} finally {
			await foldedBackbone.destroy()
		}
	} finally {
		await referenceBackbone.destroy()
	}
}
