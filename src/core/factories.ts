import type { QueueInterface } from '@orkestrel/queue'
import type {
	FinetunerInterface,
	FinetunerOptions,
	MinHashIndexInterface,
	MinHashIndexOptions,
	OverlapIndexInterface,
	OverlapIndexOptions,
	TrainQueueJob,
	TrainQueueOptions,
	TrainQueueResource,
	TrainQueueResult,
} from './types.js'
import { pickDefined } from '@orkestrel/contract'
import { checkSignal, joinBytes, InferError } from '@orkestrel/infer'
import { createWorker } from '@orkestrel/worker'
import { Finetuner } from './finetuners/Finetuner.js'
import { MinHashIndex } from './indexes/MinHashIndex.js'
import { OverlapIndex } from './indexes/OverlapIndex.js'
import {
	buildCheckpointGGUF,
	calibrateAdapter,
	checkCheckpointId,
	mergeGGUF,
	mergeSafetensors,
	traceHead,
	traceSections,
	writeByteSink,
} from './helpers.js'

/**
 * Creates a cross-host `Finetuner` driving LoRA adapter fine-tuning or static surgical / LISA
 * full-rank section retraining over a `BackwardInterface`.
 *
 * @param options - The finetuner configuration
 * @returns The `FinetunerInterface` instance
 *
 * @example
 * ```ts
 * const finetuner = createFinetuner({
 * 	mode: 'adapter',
 * 	backward,
 * 	tokenizer: backbone.tokenizer,
 * 	architecture: backbone.architecture,
 * 	base: backbone.digest,
 * 	rows,
 * 	adapter: { rank: 4, alpha: 8 },
 * })
 * const result = await finetuner.execute()
 * ```
 */
export function createFinetuner(options: FinetunerOptions): FinetunerInterface {
	return new Finetuner(options)
}

/**
 * Creates an incremental contiguous normalized word-window overlap index (`OverlapIndex`).
 *
 * @param options - Optional overlap window configuration (`window`, default `OVERLAP_WINDOW`)
 * @returns An `OverlapIndexInterface` instance
 *
 * @example
 * ```ts
 * const index = createOverlapIndex({ window: 13 })
 * index.count // 0
 * ```
 */
export function createOverlapIndex(options?: OverlapIndexOptions): OverlapIndexInterface {
	return new OverlapIndex(options)
}

/**
 * Creates an incremental locality-sensitive MinHash near-duplicate index (`MinHashIndex`).
 *
 * @param options - Optional MinHash signature, LSH band count, and Jaccard threshold settings
 * @returns A `MinHashIndexInterface` instance
 *
 * @example
 * ```ts
 * const index = createMinHashIndex({ threshold: 0.8 })
 * index.count // 0
 * ```
 */
export function createMinHashIndex(options?: MinHashIndexOptions): MinHashIndexInterface {
	return new MinHashIndex(options)
}

/**
 * Creates a resource-backed background training queue over `@orkestrel/worker`'s `createWorker`
 * composing pooled `{ backbone, backward }` resources for fine-tuning, adapter calibration, head
 * and section tracing, checkpoint export, and streaming GGUF or safetensors merges.
 *
 * @remarks
 * Operates strictly at the outer job-queue boundary (never inside inner SIMD or token loops),
 * working identically in Node and offline browsers. Every job honors both the queue attempt
 * `context.signal` and any per-job `signal` through `AbortSignal.any`, and `@orkestrel/worker`
 * releases every leased resource in a `finally` block on completion, error, or cancellation.
 * Calling `destroy()` tears down the queue, then the pool, and finally the emitter behind one
 * idempotent barrier.
 *
 * @param options - The resource pool, concurrency, retry, timeout, store, and emitter hooks
 * @returns A `QueueInterface` accepting `TrainQueueJob` payloads and resolving `TrainQueueResult`
 *
 * @example
 * ```ts
 * const queue = createTrainQueue({
 * 	pool: { create: async () => ({ backbone, backward }) },
 * 	concurrency: 1,
 * })
 * const out = await queue.enqueue({ job: 'calibrate', options: calibrationOptions })
 * await queue.destroy()
 * ```
 */
export function createTrainQueue(
	options: TrainQueueOptions,
): QueueInterface<TrainQueueJob, TrainQueueResult> {
	return createWorker<TrainQueueJob, TrainQueueResource, TrainQueueResult>({
		pool: options.pool,
		...pickDefined({
			concurrency: options.concurrency,
			retries: options.retries,
			timeout: options.timeout,
			store: options.store,
			on: options.on,
			error: options.error,
		}),
		handler: async (input, resource, context) => {
			const effective =
				input.signal === undefined
					? context.signal
					: AbortSignal.any([context.signal, input.signal])
			checkSignal(effective, `The ${input.job} job`)
			if (input.job === 'finetune') {
				if (resource.backward === undefined) {
					throw new InferError(
						'The pooled training resource lacks a backward engine required for a finetune job.',
						{ code: 'ARGUMENT', context: { job: input.job } },
					)
				}
				const finetuner = new Finetuner({ ...input.options, backward: resource.backward })
				const result = await finetuner.execute(effective)
				return { job: 'finetune', result }
			}
			if (input.job === 'calibrate') {
				const result = await calibrateAdapter({ ...input.options, signal: effective })
				return { job: 'calibrate', result }
			}
			if (input.job === 'trace') {
				const backbone = input.options.backbone ?? resource.backbone
				if (backbone === undefined) {
					throw new InferError(
						'The pooled training resource lacks a backbone required for a trace job.',
						{ code: 'ARGUMENT', context: { job: input.job } },
					)
				}
				const result = await traceHead({ ...input.options, backbone, signal: effective })
				return { job: 'trace', result }
			}
			if (input.job === 'sections') {
				if (resource.backward === undefined) {
					throw new InferError(
						'The pooled training resource lacks a backward engine required for a sections job.',
						{ code: 'ARGUMENT', context: { job: input.job } },
					)
				}
				const result = await traceSections({
					...input.options,
					backward: resource.backward,
					signal: effective,
				})
				return { job: 'sections', result }
			}
			if (input.job === 'checkpoint') {
				checkCheckpointId(input.id)
				const bytes = buildCheckpointGGUF(input.checkpoint)
				checkSignal(effective, 'The checkpoint job')
				if (input.store !== undefined) {
					await input.store.save({ id: input.id, bytes }, effective)
				}
				return { job: 'checkpoint', id: input.id, bytes }
			}
			if (input.job === 'mergeGGUF') {
				const stream = mergeGGUF({ ...input.options, signal: effective })
				if (input.sink !== undefined) {
					await writeByteSink(stream, input.sink, effective)
					return { job: 'mergeGGUF', bytes: new Uint8Array(0) }
				}
				const chunks: Array<Uint8Array<ArrayBuffer>> = []
				for await (const chunk of stream) {
					checkSignal(effective, 'The mergeGGUF job')
					chunks.push(chunk)
				}
				return { job: 'mergeGGUF', bytes: joinBytes(chunks) }
			}
			const stream = mergeSafetensors({ ...input.options, signal: effective })
			if (input.sink !== undefined) {
				await writeByteSink(stream, input.sink, effective)
				return { job: 'mergeSafetensors', bytes: new Uint8Array(0) }
			}
			const chunks: Array<Uint8Array<ArrayBuffer>> = []
			for await (const chunk of stream) {
				checkSignal(effective, 'The mergeSafetensors job')
				chunks.push(chunk)
			}
			return { job: 'mergeSafetensors', bytes: joinBytes(chunks) }
		},
	})
}
