import type { FinetuneRow } from '@src/core'
import {
	Adapter,
	createBackbone,
	createSerialExecutor,
	MemorySource,
	readAdapter,
	readSection,
	Section,
} from '@orkestrel/infer'
import { createFileSource } from '@orkestrel/infer/server'
import { requireValue } from '@orkestrel/test'
import { createScratch } from '@orkestrel/test/server'
import {
	buildAdapterGGUF,
	buildSectionGGUF,
	combineAdapters,
	countFlips,
	diffWeights,
	mergeSafetensors,
	readSafetensorsHeader,
} from '@src/core'
import { writeMergedFile } from '@src/server'
import { rmSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	generateStudyRecordsBundle,
	readStudySealManifest,
	selectStudyHeadroomSlice,
	STUDY_RECORDS_KEEP_BOUND_CAP,
	STUDY_RECORDS_KEEP_FLOOR,
	STUDY_RECORDS_TRAIN_DOMAINS,
} from '../../studies/records/index.ts'
import { roundStudyMetric } from '../../studies/shared/index.ts'
import { computeCosine } from '../setup.js'
import type { StudyWebGpuSession } from '../setupModels.js'
import {
	buildStudyFinetuneRows,
	findTopTokenId,
	loadCpuStudyBackbone,
	measureMergeGGUFStream,
	openStudyWebGpuSession,
	resolveOllamaQwen35Path,
	resolveOllamaSmolLM2Path,
	resolveSmolLM2BF16Dir,
	verifyPEFTRoundTrip,
} from '../setupModels.js'
import { computeFileSHA256, startIsolatedOllama, verifyLlamaServerParity } from '../setupStudy.js'
import { TRAIN_WORKSPACE_ROOT } from '../setupServer.js'

const RECORDS_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/records')
const MERGE_RSS_DELTA_CEILING = 250 * 1024 * 1024
const QWEN35_Q80_SIZE_CEILING = 825 * 1024 * 1024

describe('sealed fine-tuning pipeline and four-runtime interop (opt-in study)', () => {
	const daemonHandles: Array<Awaited<ReturnType<typeof startIsolatedOllama>>> = []
	const gpuHandles: StudyWebGpuSession[] = []

	beforeAll(async () => {
		daemonHandles.push(await startIsolatedOllama())
		gpuHandles.push(await openStudyWebGpuSession())
	}, 90_000)

	afterAll(async () => {
		for (const handle of daemonHandles) await handle.destroy()
		for (const handle of gpuHandles) await handle.destroy()
	}, 30_000)

	it('beats headroom on sealed SmolLM2-135M q8_0 adapter and section fits with four-runtime interop', async () => {
		const [daemon] = daemonHandles
		const [gpu] = gpuHandles
		if (daemon === undefined || gpu === undefined) {
			throw new Error('Isolated Ollama daemon or WebGPU session was not started.')
		}
		const seal = readStudySealManifest(RECORDS_DIR)
		const bundle = generateStudyRecordsBundle(seal.seed)
		const slice = selectStudyHeadroomSlice(bundle)

		const trainRecords = STUDY_RECORDS_TRAIN_DOMAINS.flatMap(
			(domain) => bundle.rowsByDomain[domain],
		)
		const finetuneRows = buildStudyFinetuneRows(trainRecords)
		const shipmentVerdicts = bundle.rowsByDomain.shipment.filter((row) => row.task === 'verdict')
		const shipmentRewords = bundle.rowsByDomain.shipment.filter((row) => row.task === 'reword')
		const permitVerdicts = bundle.rowsByDomain.permit.filter((row) => row.task === 'verdict')
		expect(shipmentRewords).toHaveLength(40)
		expect(permitVerdicts.length).toBeGreaterThanOrEqual(STUDY_RECORDS_KEEP_FLOOR)

		const baseShaBefore = await computeFileSHA256(resolveOllamaSmolLM2Path())
		const baseSlice = await gpu.evaluate({
			modelKey: 'smollm2',
			limit: 256,
			verdicts: slice.verdict,
			rewords: slice.reword,
			prompts: slice.prompts,
		})
		const baseShip = await gpu.evaluate({
			modelKey: 'smollm2',
			limit: 256,
			verdicts: shipmentVerdicts,
			rewords: shipmentRewords,
		})
		const basePermit = await gpu.evaluate({
			modelKey: 'smollm2',
			limit: 256,
			verdicts: permitVerdicts,
		})
		console.info(
			'[finetune:smollm2:base]',
			JSON.stringify({
				sliceVerdict: baseSlice.verdictAccuracy,
				sliceParseable: baseSlice.verdictParseableRate,
				sliceReword: baseSlice.rewordMeanOverlap,
				promptsExact: baseSlice.promptExact,
				shipVerdict: baseShip.verdictAccuracy,
				shipReword: baseShip.rewordMeanOverlap,
				permitCorrect: basePermit.verdictCorrect,
			}),
		)

		// 1. Live mode: 'adapter' (rank-8 LoRA) trained strictly on berth+loan+lease (240 rows).
		const adapterRun = await gpu.finetune({
			modelKey: 'smollm2',
			mode: 'adapter',
			rows: finetuneRows,
			adapter: {
				rank: 8,
				alpha: 16,
				targets: ['attn_q', 'attn_v', 'attn_output', 'ffn_down'],
			},
			optimizer: { rate: 1.5e-3, warmup: 3, schedule: 'cosine', clip: 1, decay: 0.01 },
			loop: { epochs: 2, batch: 4, steps: 20, segment: 64, limit: 256, seed: seal.seed },
		})
		const trainedAdapter = new Adapter(await readAdapter(new MemorySource(adapterRun.bytes)))

		const adapterSlice = await gpu.evaluate({
			modelKey: 'smollm2',
			handle: adapterRun.handle,
			limit: 256,
			verdicts: slice.verdict,
			rewords: slice.reword,
			prompts: slice.prompts,
		})
		const adapterShip = await gpu.evaluate({
			modelKey: 'smollm2',
			handle: adapterRun.handle,
			limit: 256,
			verdicts: shipmentVerdicts,
			rewords: shipmentRewords,
		})
		const adapterPermit = await gpu.evaluate({
			modelKey: 'smollm2',
			handle: adapterRun.handle,
			limit: 256,
			verdicts: permitVerdicts,
		})
		const adapterPermitFlips = countFlips({
			expected: permitVerdicts.map((row) => row.label),
			before: basePermit.verdictPredictions,
			after: adapterPermit.verdictPredictions,
		})
		console.info(
			'[finetune:smollm2:adapter]',
			JSON.stringify({
				trainMs: adapterRun.trainMs,
				sliceVerdict: adapterSlice.verdictAccuracy,
				sliceParseable: adapterSlice.verdictParseableRate,
				shipVerdict: adapterShip.verdictAccuracy,
				sliceReword: adapterSlice.rewordMeanOverlap,
				shipReword: adapterShip.rewordMeanOverlap,
				permitPos: adapterPermitFlips.positive,
				permitNeg: adapterPermitFlips.negative,
				permitBound: adapterPermitFlips.bound,
				promptsExact: adapterSlice.promptExact,
			}),
		)

		expect(adapterSlice.verdictAccuracy).toBeGreaterThan(baseSlice.verdictAccuracy)
		expect(adapterSlice.verdictAccuracy).toBeGreaterThanOrEqual(0.5)
		expect(adapterSlice.verdictParseableRate).toBeGreaterThanOrEqual(0.95)
		expect(adapterShip.verdictAccuracy).toBeGreaterThan(baseShip.verdictAccuracy)
		expect(adapterShip.verdictAccuracy).toBeGreaterThanOrEqual(0.5)
		expect(adapterSlice.rewordMeanOverlap).toBeGreaterThan(baseSlice.rewordMeanOverlap)
		expect(adapterSlice.rewordMeanOverlap).toBeGreaterThanOrEqual(0.55)
		expect(adapterShip.rewordMeanOverlap).toBeGreaterThan(baseShip.rewordMeanOverlap)
		expect(adapterShip.rewordMeanOverlap).toBeGreaterThanOrEqual(0.55)
		expect(adapterPermitFlips.total).toBeGreaterThanOrEqual(STUDY_RECORDS_KEEP_FLOOR)
		expect(adapterPermitFlips.negative).toBe(0)
		expect(adapterPermitFlips.bound).toBeLessThanOrEqual(STUDY_RECORDS_KEEP_BOUND_CAP)
		expect(adapterSlice.promptExact).toBeGreaterThanOrEqual(baseSlice.promptExact - 1)

		// 2. Live mode: 'section' (LISA rotating blocks, norms: false) trained strictly on berth+loan+lease.
		const sectionRun = await gpu.finetune({
			modelKey: 'smollm2',
			mode: 'section',
			rows: finetuneRows,
			section: {
				blocks: 4,
				interval: 10,
				layers: [22, 23, 24, 25, 26, 27, 28, 29],
				targets: ['attn_q', 'attn_v', 'attn_output', 'ffn_down'],
				norms: false,
				format: 'BF16',
			},
			optimizer: { rate: 4e-4, warmup: 3, schedule: 'cosine', clip: 1, decay: 0.01 },
			loop: { epochs: 2, batch: 4, steps: 24, segment: 64, limit: 256, seed: seal.seed },
		})
		const trainedSection = new Section(await readSection(new MemorySource(sectionRun.bytes)))

		const sectionSlice = await gpu.evaluate({
			modelKey: 'smollm2',
			handle: sectionRun.handle,
			limit: 256,
			verdicts: slice.verdict,
			rewords: slice.reword,
			prompts: slice.prompts,
		})
		const sectionShip = await gpu.evaluate({
			modelKey: 'smollm2',
			handle: sectionRun.handle,
			limit: 256,
			verdicts: shipmentVerdicts,
			rewords: shipmentRewords,
		})
		const sectionPermit = await gpu.evaluate({
			modelKey: 'smollm2',
			handle: sectionRun.handle,
			limit: 256,
			verdicts: permitVerdicts,
		})
		const sectionPermitFlips = countFlips({
			expected: permitVerdicts.map((row) => row.label),
			before: basePermit.verdictPredictions,
			after: sectionPermit.verdictPredictions,
		})
		console.info(
			'[finetune:smollm2:section]',
			JSON.stringify({
				trainMs: sectionRun.trainMs,
				sliceVerdict: sectionSlice.verdictAccuracy,
				sliceParseable: sectionSlice.verdictParseableRate,
				shipVerdict: sectionShip.verdictAccuracy,
				sliceReword: sectionSlice.rewordMeanOverlap,
				shipReword: sectionShip.rewordMeanOverlap,
				permitPos: sectionPermitFlips.positive,
				permitNeg: sectionPermitFlips.negative,
				permitBound: sectionPermitFlips.bound,
				promptsExact: sectionSlice.promptExact,
			}),
		)

		expect(sectionSlice.verdictAccuracy).toBeGreaterThan(baseSlice.verdictAccuracy)
		expect(sectionSlice.verdictAccuracy).toBeGreaterThanOrEqual(0.5)
		expect(sectionSlice.verdictParseableRate).toBeGreaterThanOrEqual(0.95)
		expect(sectionShip.verdictAccuracy).toBeGreaterThan(baseShip.verdictAccuracy)
		expect(sectionShip.verdictAccuracy).toBeGreaterThanOrEqual(0.5)
		expect(sectionSlice.rewordMeanOverlap).toBeGreaterThan(baseSlice.rewordMeanOverlap)
		expect(sectionSlice.rewordMeanOverlap).toBeGreaterThanOrEqual(0.55)
		expect(sectionShip.rewordMeanOverlap).toBeGreaterThan(baseShip.rewordMeanOverlap)
		expect(sectionShip.rewordMeanOverlap).toBeGreaterThanOrEqual(0.55)
		expect(sectionPermitFlips.total).toBeGreaterThanOrEqual(STUDY_RECORDS_KEEP_FLOOR)
		expect(sectionPermitFlips.negative).toBe(0)
		expect(sectionPermitFlips.bound).toBeLessThanOrEqual(STUDY_RECORDS_KEEP_BOUND_CAP)
		expect(sectionSlice.promptExact).toBeGreaterThanOrEqual(baseSlice.promptExact - 1)

		expect(await computeFileSHA256(resolveOllamaSmolLM2Path())).toBe(baseShaBefore)
		await gpu.clear()

		// 3. Four-runtime interop: CPU strict @orkestrel/infer, llama-server.exe --lora, ollama.exe 0.40.19, PEFT + Safetensors + diffWeights + combineAdapters.
		const backbone = await loadCpuStudyBackbone(resolveOllamaSmolLM2Path(), 512)
		const scratch = createScratch()
		try {
			const interopPrompts: readonly string[] = [
				...slice.prompts.map((spec) => spec.prompt),
				...bundle.rowsByDomain.berth.slice(0, 4).map((row) => row.prompt),
			]
			const llamaParity = await verifyLlamaServerParity(
				backbone,
				trainedAdapter,
				resolveOllamaSmolLM2Path(),
				adapterRun.bytes,
				interopPrompts,
			)
			expect(llamaParity.agreement).toBeGreaterThanOrEqual(0.95)
			expect(llamaParity.meanTop1LogprobDiff).toBeLessThanOrEqual(5e-2)
			expect(llamaParity.maxTop1LogprobDiff).toBeLessThanOrEqual(
				Math.max(8e-2, llamaParity.baseMaxTop1LogprobDiff + 5e-2),
			)
			expect(llamaParity.meanAdapterDeltaDiff).toBeLessThanOrEqual(5e-2)
			expect(llamaParity.maxAdapterExcessDiff).toBeLessThanOrEqual(5e-2)
			expect(llamaParity.scaleZeroMatchesBase).toBe(true)

			const mergedQ80Path = join(scratch.path, 'smollm2-adapter-q80.gguf')
			const mergedSectionPath = join(scratch.path, 'smollm2-section-bf16.gguf')
			const q80Merge = await measureMergeGGUFStream(resolveOllamaSmolLM2Path(), mergedQ80Path, {
				adapter: trainedAdapter,
				format: 'Q8_0',
			})
			expect(q80Merge.sizeRatio).toBeLessThanOrEqual(1.02)
			expect(q80Merge.rssDelta).toBeLessThan(MERGE_RSS_DELTA_CEILING)

			const sectionMerge = await measureMergeGGUFStream(
				resolveOllamaSmolLM2Path(),
				mergedSectionPath,
				{
					section: trainedSection,
					format: 'BF16',
				},
			)
			expect(sectionMerge.rssDelta).toBeLessThan(MERGE_RSS_DELTA_CEILING)

			const ollamaPrompt = requireValue(slice.prompts[4]).prompt
			const q80Digest = await daemon.uploadBlob(mergedQ80Path)
			await daemon.createModel('s4-smollm2-adapter-q80:latest', q80Digest)
			const ollamaQ80Text = await daemon.generate('s4-smollm2-adapter-q80:latest', ollamaPrompt, 1)

			const sectionDigest = await daemon.uploadBlob(mergedSectionPath)
			await daemon.createModel('s4-smollm2-section-bf16:latest', sectionDigest)
			const ollamaSectionText = await daemon.generate(
				's4-smollm2-section-bf16:latest',
				ollamaPrompt,
				1,
			)

			const q80MergedBackbone = await createBackbone(await createFileSource(mergedQ80Path), {
				executor: createSerialExecutor(),
				strict: true,
				limit: 512,
			})
			const sectionMergedBackbone = await createBackbone(
				await createFileSource(mergedSectionPath),
				{
					executor: createSerialExecutor(),
					strict: true,
					limit: 512,
				},
			)
			try {
				const ollamaTokens = backbone.tokenizer.encode(ollamaPrompt)
				await requireValue(backbone.adapt).call(backbone, trainedAdapter)
				const dynAdapterLogits = await backbone.predict(ollamaTokens)
				const q80Logits = await q80MergedBackbone.predict(ollamaTokens)
				const q80Cosine = computeCosine(dynAdapterLogits, q80Logits)
				const learnAdapterTopText = backbone.tokenizer.decode([findTopTokenId(dynAdapterLogits)])
				expect(q80Cosine).toBeGreaterThanOrEqual(0.995)
				expect(ollamaQ80Text).toBe(learnAdapterTopText)

				await requireValue(backbone.adapt).call(backbone, undefined)
				await requireValue(backbone.section).call(backbone, trainedSection)
				const dynSectionLogits = await backbone.predict(ollamaTokens)
				const mergedSectionLogits = await sectionMergedBackbone.predict(ollamaTokens)
				const sectionCosine = computeCosine(dynSectionLogits, mergedSectionLogits)
				const learnSectionTopText = backbone.tokenizer.decode([findTopTokenId(dynSectionLogits)])
				expect(sectionCosine).toBeGreaterThanOrEqual(0.999)
				expect(ollamaSectionText).toBe(learnSectionTopText)
				await requireValue(backbone.section).call(backbone, undefined)

				const peftRoundTrip = await verifyPEFTRoundTrip(
					adapterRun.bytes,
					backbone.architecture,
					backbone.digest,
				)
				expect(peftRoundTrip.pairs).toBe(trainedAdapter.pairs.length)
				expect(peftRoundTrip.maxByteDiff).toBe(0)
				const reloadedSection = await readSection(
					new MemorySource(buildSectionGGUF(trainedSection, 'BF16')),
				)
				expect(reloadedSection.entries).toHaveLength(trainedSection.entries.length)

				const mergedSfPath = join(scratch.path, 'smollm2-section.safetensors')
				const baseSfPath = join(resolveSmolLM2BF16Dir(), 'model.safetensors')
				await writeMergedFile(
					mergedSfPath,
					mergeSafetensors({
						source: await createFileSource(baseSfPath),
						section: trainedSection,
						architecture: backbone.architecture,
					}),
				)
				const baseSfHeader = await readSafetensorsHeader(await createFileSource(baseSfPath))
				const mergedSfHeader = await readSafetensorsHeader(await createFileSource(mergedSfPath))
				expect(mergedSfHeader.tensors).toHaveLength(baseSfHeader.tensors.length)
				expect(statSync(mergedSfPath).size - mergedSfHeader.offset).toBe(
					statSync(baseSfPath).size - baseSfHeader.offset,
				)

				const weightDiff = await diffWeights({
					before: await createFileSource(resolveOllamaSmolLM2Path()),
					after: await createFileSource(mergedSectionPath),
				})
				const sectionNames = new Set(trainedSection.entries.map((entry) => entry.name))
				const frozenTensors = weightDiff.tensors.filter((tensor) => !sectionNames.has(tensor.name))
				const touchedTensors = weightDiff.tensors.filter((tensor) => sectionNames.has(tensor.name))
				expect(frozenTensors.length).toBeGreaterThan(0)
				expect(frozenTensors.every((tensor) => tensor.exact && tensor.bytes === 0)).toBe(true)
				expect(touchedTensors.length).toBe(sectionNames.size)
				expect(touchedTensors.some((tensor) => !tensor.exact && tensor.frobenius > 0)).toBe(true)

				const secondAdapterRun = await gpu.finetune({
					modelKey: 'smollm2',
					mode: 'adapter',
					rows: finetuneRows,
					adapter: {
						rank: 4,
						alpha: 8,
						targets: ['attn_q', 'attn_v', 'ffn_down'],
					},
					optimizer: { rate: 1e-3, warmup: 2, schedule: 'cosine', clip: 1, decay: 0.01 },
					loop: { epochs: 1, batch: 4, steps: 8, segment: 64, limit: 256, seed: seal.seed + 7 },
				})
				const secondAdapter = new Adapter(
					await readAdapter(new MemorySource(secondAdapterRun.bytes)),
				)
				const combined = await combineAdapters(
					[
						{ adapter: trainedAdapter, weight: 0.8 },
						{ adapter: secondAdapter, weight: 0.2 },
					],
					{ base: backbone.digest },
				)
				const combinedHandle = await gpu.registerAdapter(buildAdapterGGUF(combined))
				const combinedShip = await gpu.evaluate({
					modelKey: 'smollm2',
					handle: combinedHandle,
					limit: 256,
					verdicts: shipmentVerdicts,
					rewords: shipmentRewords,
				})
				const combinedFlips = countFlips({
					expected: shipmentVerdicts.map((row) => row.label),
					before: baseShip.verdictPredictions,
					after: combinedShip.verdictPredictions,
				})
				expect(combinedFlips.positive).toBeGreaterThan(0)
				expect(combinedFlips.negative).toBe(0)
				expect(combinedShip.verdictAccuracy).toBeGreaterThan(baseShip.verdictAccuracy)
				expect(combinedShip.rewordMeanOverlap).toBeGreaterThan(baseShip.rewordMeanOverlap)

				console.info(
					'[finetune:smollm2]',
					JSON.stringify({
						adapterTrainMs: adapterRun.trainMs,
						sectionTrainMs: sectionRun.trainMs,
						base: {
							sliceVerdict: baseSlice.verdictAccuracy,
							sliceParseable: baseSlice.verdictParseableRate,
							sliceReword: baseSlice.rewordMeanOverlap,
							promptsExact: baseSlice.promptExact,
							shipVerdict: baseShip.verdictAccuracy,
							shipReword: baseShip.rewordMeanOverlap,
							permitCorrect: basePermit.verdictCorrect,
						},
						adapter: {
							sliceVerdict: adapterSlice.verdictAccuracy,
							sliceParseable: adapterSlice.verdictParseableRate,
							shipVerdict: adapterShip.verdictAccuracy,
							sliceReword: adapterSlice.rewordMeanOverlap,
							shipReword: adapterShip.rewordMeanOverlap,
							permitPos: adapterPermitFlips.positive,
							permitNeg: adapterPermitFlips.negative,
							permitBound: adapterPermitFlips.bound,
							promptsExact: adapterSlice.promptExact,
						},
						section: {
							sliceVerdict: sectionSlice.verdictAccuracy,
							sliceParseable: sectionSlice.verdictParseableRate,
							shipVerdict: sectionShip.verdictAccuracy,
							sliceReword: sectionSlice.rewordMeanOverlap,
							shipReword: sectionShip.rewordMeanOverlap,
							permitPos: sectionPermitFlips.positive,
							permitNeg: sectionPermitFlips.negative,
							permitBound: sectionPermitFlips.bound,
							promptsExact: sectionSlice.promptExact,
						},
						llamaParity,
						q80Merge: {
							sizeRatio: q80Merge.sizeRatio,
							rssDeltaMiB: roundStudyMetric(q80Merge.rssDelta / (1024 * 1024)),
							cosine: roundStudyMetric(q80Cosine),
						},
						sectionCosine: roundStudyMetric(sectionCosine),
						peftRoundTrip,
						diffWeights: {
							unchanged: weightDiff.unchanged,
							changed: weightDiff.changed,
							frobenius: roundStudyMetric(weightDiff.frobenius),
						},
						combinedShip: {
							verdict: combinedShip.verdictAccuracy,
							reword: combinedShip.rewordMeanOverlap,
						},
					}),
				)
			} finally {
				await q80MergedBackbone.destroy()
				await sectionMergedBackbone.destroy()
				rmSync(mergedQ80Path, { force: true })
				rmSync(mergedSectionPath, { force: true })
			}
		} finally {
			await gpu.clear()
			await backbone.destroy()
			scratch.destroy()
		}
	}, 600_000)

	it('beats headroom on sealed Qwen3.5-0.8B q8_0 adapter and section fits with zero permit flips and four-runtime interop', async () => {
		const [daemon] = daemonHandles
		const [gpu] = gpuHandles
		if (daemon === undefined || gpu === undefined) {
			throw new Error('Isolated Ollama daemon or WebGPU session was not started.')
		}
		await gpu.clear()
		const seal = readStudySealManifest(RECORDS_DIR)
		const bundle = generateStudyRecordsBundle(seal.seed)
		const slice = selectStudyHeadroomSlice(bundle)

		const trainRecords = STUDY_RECORDS_TRAIN_DOMAINS.flatMap(
			(domain) => bundle.rowsByDomain[domain],
		)
		const trainVerdictRows = buildStudyFinetuneRows(
			trainRecords.filter((row) => row.task === 'verdict'),
			true,
		)
		const trainRewordRows = buildStudyFinetuneRows(
			trainRecords.filter((row) => row.task === 'reword'),
		)
		const shipmentVerdicts = bundle.rowsByDomain.shipment.filter((row) => row.task === 'verdict')
		const shipmentRewords = bundle.rowsByDomain.shipment.filter((row) => row.task === 'reword')
		const permitVerdicts = bundle.rowsByDomain.permit.filter((row) => row.task === 'verdict')
		expect(shipmentRewords).toHaveLength(40)
		expect(permitVerdicts.length).toBeGreaterThanOrEqual(STUDY_RECORDS_KEEP_FLOOR)

		const baseShaBefore = await computeFileSHA256(resolveOllamaQwen35Path())
		const baseSlice = await gpu.evaluate({
			modelKey: 'qwen35',
			limit: 256,
			verdicts: slice.verdict,
			rewords: slice.reword,
			prompts: slice.prompts,
		})
		const baseShip = await gpu.evaluate({
			modelKey: 'qwen35',
			limit: 256,
			verdicts: shipmentVerdicts,
			rewords: shipmentRewords,
		})
		const basePermit = await gpu.evaluate({
			modelKey: 'qwen35',
			limit: 256,
			verdicts: permitVerdicts,
		})
		console.info(
			'[finetune:qwen35:base]',
			JSON.stringify({
				sliceVerdict: baseSlice.verdictAccuracy,
				sliceReword: baseSlice.rewordMeanOverlap,
				promptsExact: baseSlice.promptExact,
				shipVerdict: baseShip.verdictAccuracy,
				shipReword: baseShip.rewordMeanOverlap,
				permitCorrect: basePermit.verdictCorrect,
				permitTotal: permitVerdicts.length,
			}),
		)

		// 1. Live mode: 'adapter' composing decoupled verdict + reword LoRAs through combineAdapters into one unified GGUF.
		const verdictRun = await gpu.finetune({
			modelKey: 'qwen35',
			mode: 'adapter',
			rows: trainVerdictRows,
			adapter: {
				rank: 8,
				alpha: 16,
				targets: ['attn_qkv', 'ssm_out', 'attn_q', 'attn_v', 'attn_output', 'ffn_down'],
			},
			optimizer: { rate: 2e-4, warmup: 3, schedule: 'cosine', clip: 1, decay: 0.01 },
			loop: { epochs: 4, batch: 4, steps: 32, segment: 64, limit: 256, seed: seal.seed },
		})
		console.info(
			'[finetune:qwen35:verdictFit]',
			JSON.stringify({ trainMs: verdictRun.trainMs, lastLoss: verdictRun.lastLoss }),
		)
		const rewordRun = await gpu.finetune({
			modelKey: 'qwen35',
			mode: 'adapter',
			rows: trainRewordRows,
			adapter: {
				rank: 8,
				alpha: 16,
				targets: ['attn_qkv', 'ssm_out', 'attn_q', 'attn_v', 'attn_output', 'ffn_down'],
			},
			optimizer: { rate: 4e-4, warmup: 2, schedule: 'cosine', clip: 1, decay: 0.01 },
			loop: { epochs: 2, batch: 4, steps: 8, segment: 64, limit: 256, seed: seal.seed + 1 },
		})
		console.info(
			'[finetune:qwen35:rewordFit]',
			JSON.stringify({ trainMs: rewordRun.trainMs, lastLoss: rewordRun.lastLoss }),
		)

		const verdictAdapter = new Adapter(await readAdapter(new MemorySource(verdictRun.bytes)))
		const rewordAdapter = new Adapter(await readAdapter(new MemorySource(rewordRun.bytes)))
		const trainedAdapter = await combineAdapters(
			[
				{ adapter: verdictAdapter, weight: 1.0 },
				{ adapter: rewordAdapter, weight: 0.65 },
			],
			{ base: requireValue(verdictAdapter.base) },
		)
		const trainedAdapterBytes = buildAdapterGGUF(trainedAdapter)
		const unifiedHandle = await gpu.registerAdapter(trainedAdapterBytes)

		const adapterSlice = await gpu.evaluate({
			modelKey: 'qwen35',
			handle: unifiedHandle,
			limit: 256,
			verdicts: slice.verdict,
			rewords: slice.reword,
			prompts: slice.prompts,
		})
		const adapterShip = await gpu.evaluate({
			modelKey: 'qwen35',
			handle: unifiedHandle,
			limit: 256,
			verdicts: shipmentVerdicts,
			rewords: shipmentRewords,
		})
		const adapterPermit = await gpu.evaluate({
			modelKey: 'qwen35',
			handle: unifiedHandle,
			limit: 256,
			verdicts: permitVerdicts,
		})
		const adapterPermitFlips = countFlips({
			expected: permitVerdicts.map((row) => row.label),
			before: basePermit.verdictPredictions,
			after: adapterPermit.verdictPredictions,
		})
		console.info(
			'[finetune:qwen35:adapter]',
			JSON.stringify({
				verdictTrainMs: verdictRun.trainMs,
				rewordTrainMs: rewordRun.trainMs,
				sliceVerdict: adapterSlice.verdictAccuracy,
				shipVerdict: adapterShip.verdictAccuracy,
				sliceReword: adapterSlice.rewordMeanOverlap,
				shipReword: adapterShip.rewordMeanOverlap,
				permitPos: adapterPermitFlips.positive,
				permitNeg: adapterPermitFlips.negative,
				permitBound: adapterPermitFlips.bound,
				promptsExact: adapterSlice.promptExact,
			}),
		)

		expect(adapterSlice.verdictAccuracy).toBeGreaterThan(baseSlice.verdictAccuracy)
		expect(adapterSlice.verdictAccuracy).toBeGreaterThanOrEqual(0.8)
		expect(adapterShip.verdictAccuracy).toBeGreaterThan(baseShip.verdictAccuracy)
		expect(adapterShip.verdictAccuracy).toBeGreaterThanOrEqual(0.8)
		expect(adapterSlice.rewordMeanOverlap).toBeGreaterThan(baseSlice.rewordMeanOverlap)
		expect(adapterSlice.rewordMeanOverlap).toBeGreaterThanOrEqual(0.8)
		expect(adapterShip.rewordMeanOverlap).toBeGreaterThan(baseShip.rewordMeanOverlap)
		expect(adapterShip.rewordMeanOverlap).toBeGreaterThanOrEqual(0.8)
		expect(adapterPermitFlips.total).toBeGreaterThanOrEqual(STUDY_RECORDS_KEEP_FLOOR)
		expect(adapterPermitFlips.negative).toBe(0)
		expect(adapterPermitFlips.bound).toBeLessThanOrEqual(STUDY_RECORDS_KEEP_BOUND_CAP)
		expect(adapterSlice.promptExact).toBeGreaterThanOrEqual(baseSlice.promptExact - 1)

		// 2. Live mode: 'section' (layer 0 + all 6 attention blocks, norms: false, Q8_0, 4:1 mixed verdict+reword) trained strictly on berth+loan+lease.
		const sectionMixedRows: readonly FinetuneRow[] = [
			...trainVerdictRows,
			...trainVerdictRows,
			...trainVerdictRows,
			...trainVerdictRows,
			...trainRewordRows,
		]
		const sectionRun = await gpu.finetune({
			modelKey: 'qwen35',
			mode: 'section',
			rows: sectionMixedRows,
			section: {
				layers: [0, 3, 7, 11, 15, 19, 23],
				targets: ['attn_qkv', 'ssm_out', 'attn_q', 'attn_v', 'attn_output', 'ffn_down'],
				norms: false,
				format: 'Q8_0',
			},
			optimizer: { rate: 1.2e-5, warmup: 4, schedule: 'cosine', clip: 1, decay: 0.01 },
			loop: { epochs: 4, batch: 4, steps: 40, segment: 64, limit: 256, seed: seal.seed },
		})
		const trainedSection = new Section(await readSection(new MemorySource(sectionRun.bytes)))

		const sectionSlice = await gpu.evaluate({
			modelKey: 'qwen35',
			handle: sectionRun.handle,
			limit: 256,
			verdicts: slice.verdict,
			rewords: slice.reword,
			prompts: slice.prompts,
		})
		const sectionShip = await gpu.evaluate({
			modelKey: 'qwen35',
			handle: sectionRun.handle,
			limit: 256,
			verdicts: shipmentVerdicts,
			rewords: shipmentRewords,
		})
		const sectionPermit = await gpu.evaluate({
			modelKey: 'qwen35',
			handle: sectionRun.handle,
			limit: 256,
			verdicts: permitVerdicts,
		})
		const sectionPermitFlips = countFlips({
			expected: permitVerdicts.map((row) => row.label),
			before: basePermit.verdictPredictions,
			after: sectionPermit.verdictPredictions,
		})
		console.info(
			'[finetune:qwen35:section]',
			JSON.stringify({
				sectionTrainMs: sectionRun.trainMs,
				sliceVerdict: sectionSlice.verdictAccuracy,
				shipVerdict: sectionShip.verdictAccuracy,
				sliceReword: sectionSlice.rewordMeanOverlap,
				shipReword: sectionShip.rewordMeanOverlap,
				permitPos: sectionPermitFlips.positive,
				permitNeg: sectionPermitFlips.negative,
				permitBound: sectionPermitFlips.bound,
				promptsExact: sectionSlice.promptExact,
			}),
		)

		expect(sectionSlice.verdictAccuracy).toBeGreaterThan(baseSlice.verdictAccuracy)
		expect(sectionShip.verdictAccuracy).toBeGreaterThan(baseShip.verdictAccuracy)
		expect(sectionSlice.rewordMeanOverlap).toBeGreaterThan(baseSlice.rewordMeanOverlap)
		expect(sectionShip.rewordMeanOverlap).toBeGreaterThan(baseShip.rewordMeanOverlap)
		expect(sectionPermitFlips.total).toBeGreaterThanOrEqual(STUDY_RECORDS_KEEP_FLOOR)
		expect(sectionPermitFlips.negative).toBe(0)
		expect(sectionPermitFlips.bound).toBeLessThanOrEqual(STUDY_RECORDS_KEEP_BOUND_CAP)
		expect(sectionSlice.promptExact).toBeGreaterThanOrEqual(baseSlice.promptExact - 1)

		expect(await computeFileSHA256(resolveOllamaQwen35Path())).toBe(baseShaBefore)
		await gpu.clear()

		// 3. Four-runtime interop: CPU strict @orkestrel/infer, llama-server.exe --lora, ollama.exe 0.40.19 Q8_0 + section, PEFT bit-exact.
		const backbone = await loadCpuStudyBackbone(resolveOllamaQwen35Path(), 512)
		const scratch = createScratch()
		try {
			const interopPrompts: readonly string[] = [
				...slice.prompts.map((spec) => spec.prompt),
				...bundle.rowsByDomain.berth.slice(0, 4).map((row) => row.prompt),
			]
			const llamaParity = await verifyLlamaServerParity(
				backbone,
				trainedAdapter,
				resolveOllamaQwen35Path(),
				trainedAdapterBytes,
				interopPrompts,
			)
			expect(llamaParity.agreement).toBeGreaterThanOrEqual(0.95)
			expect(llamaParity.meanTop1LogprobDiff).toBeLessThanOrEqual(5e-2)
			expect(llamaParity.maxTop1LogprobDiff).toBeLessThanOrEqual(
				Math.max(8e-2, llamaParity.baseMaxTop1LogprobDiff + 5e-2),
			)
			expect(llamaParity.meanAdapterDeltaDiff).toBeLessThanOrEqual(5e-2)
			expect(llamaParity.maxAdapterExcessDiff).toBeLessThanOrEqual(5e-2)
			expect(llamaParity.scaleZeroMatchesBase).toBe(true)

			const mergedQ80Path = join(scratch.path, 'qwen35-adapter-q80.gguf')
			const mergedSectionPath = join(scratch.path, 'qwen35-section-q80.gguf')
			const q80Merge = await measureMergeGGUFStream(resolveOllamaQwen35Path(), mergedQ80Path, {
				adapter: trainedAdapter,
				format: 'Q8_0',
			})
			expect(q80Merge.sizeRatio).toBeLessThanOrEqual(1.02)
			expect(q80Merge.bytes).toBeLessThanOrEqual(QWEN35_Q80_SIZE_CEILING)
			expect(q80Merge.rssDelta).toBeLessThan(MERGE_RSS_DELTA_CEILING)

			const sectionMerge = await measureMergeGGUFStream(
				resolveOllamaQwen35Path(),
				mergedSectionPath,
				{
					section: trainedSection,
					format: 'Q8_0',
				},
			)
			expect(sectionMerge.sizeRatio).toBeLessThanOrEqual(1.02)
			expect(sectionMerge.rssDelta).toBeLessThan(MERGE_RSS_DELTA_CEILING)

			const ollamaPrompt = requireValue(slice.prompts[4]).prompt
			const q80Digest = await daemon.uploadBlob(mergedQ80Path)
			await daemon.createModel('s4-qwen35-adapter-q80:latest', q80Digest)
			const ollamaQ80Text = await daemon.generate('s4-qwen35-adapter-q80:latest', ollamaPrompt, 1)

			const sectionDigest = await daemon.uploadBlob(mergedSectionPath)
			await daemon.createModel('s4-qwen35-section-q80:latest', sectionDigest)
			const ollamaSectionText = await daemon.generate(
				's4-qwen35-section-q80:latest',
				ollamaPrompt,
				1,
			)

			const q80MergedBackbone = await createBackbone(await createFileSource(mergedQ80Path), {
				executor: createSerialExecutor(),
				strict: true,
				limit: 512,
			})
			const sectionMergedBackbone = await createBackbone(
				await createFileSource(mergedSectionPath),
				{
					executor: createSerialExecutor(),
					strict: true,
					limit: 512,
				},
			)
			try {
				const ollamaTokens = backbone.tokenizer.encode(ollamaPrompt)
				await requireValue(backbone.adapt).call(backbone, trainedAdapter)
				const dynAdapterLogits = await backbone.predict(ollamaTokens)
				const q80Logits = await q80MergedBackbone.predict(ollamaTokens)
				const q80Cosine = computeCosine(dynAdapterLogits, q80Logits)
				const learnAdapterTopText = backbone.tokenizer.decode([findTopTokenId(dynAdapterLogits)])
				expect(q80Cosine).toBeGreaterThanOrEqual(0.999)
				expect(ollamaQ80Text).toBe(learnAdapterTopText)

				await requireValue(backbone.adapt).call(backbone, undefined)
				await requireValue(backbone.section).call(backbone, trainedSection)
				const dynSectionLogits = await backbone.predict(ollamaTokens)
				const mergedSectionLogits = await sectionMergedBackbone.predict(ollamaTokens)
				const sectionCosine = computeCosine(dynSectionLogits, mergedSectionLogits)
				const learnSectionTopText = backbone.tokenizer.decode([findTopTokenId(dynSectionLogits)])
				expect(sectionCosine).toBeGreaterThanOrEqual(0.999)
				expect(ollamaSectionText).toBe(learnSectionTopText)
				await requireValue(backbone.section).call(backbone, undefined)

				const peftRoundTrip = await verifyPEFTRoundTrip(
					trainedAdapterBytes,
					backbone.architecture,
					backbone.digest,
				)
				expect(peftRoundTrip.pairs).toBe(trainedAdapter.pairs.length)
				expect(peftRoundTrip.maxByteDiff).toBe(0)

				const weightDiff = await diffWeights({
					before: await createFileSource(resolveOllamaQwen35Path()),
					after: await createFileSource(mergedSectionPath),
				})
				const sectionNames = new Set(trainedSection.entries.map((entry) => entry.name))
				const frozenTensors = weightDiff.tensors.filter((tensor) => !sectionNames.has(tensor.name))
				expect(frozenTensors.length).toBeGreaterThan(0)
				expect(frozenTensors.every((tensor) => tensor.exact && tensor.bytes === 0)).toBe(true)

				expect(buildAdapterGGUF(trainedAdapter)).toStrictEqual(trainedAdapterBytes)

				console.info(
					'[finetune:qwen35]',
					JSON.stringify({
						verdictTrainMs: verdictRun.trainMs,
						rewordTrainMs: rewordRun.trainMs,
						sectionTrainMs: sectionRun.trainMs,
						base: {
							sliceVerdict: baseSlice.verdictAccuracy,
							sliceReword: baseSlice.rewordMeanOverlap,
							promptsExact: baseSlice.promptExact,
							shipVerdict: baseShip.verdictAccuracy,
							shipReword: baseShip.rewordMeanOverlap,
							permitCorrect: basePermit.verdictCorrect,
						},
						adapter: {
							sliceVerdict: adapterSlice.verdictAccuracy,
							shipVerdict: adapterShip.verdictAccuracy,
							sliceReword: adapterSlice.rewordMeanOverlap,
							shipReword: adapterShip.rewordMeanOverlap,
							permitPos: adapterPermitFlips.positive,
							permitNeg: adapterPermitFlips.negative,
							permitBound: adapterPermitFlips.bound,
							promptsExact: adapterSlice.promptExact,
						},
						section: {
							sliceVerdict: sectionSlice.verdictAccuracy,
							shipVerdict: sectionShip.verdictAccuracy,
							sliceReword: sectionSlice.rewordMeanOverlap,
							shipReword: sectionShip.rewordMeanOverlap,
							permitPos: sectionPermitFlips.positive,
							permitNeg: sectionPermitFlips.negative,
							permitBound: sectionPermitFlips.bound,
							promptsExact: sectionSlice.promptExact,
						},
						llamaParity,
						q80Merge: {
							sizeRatio: q80Merge.sizeRatio,
							sizeMiB: roundStudyMetric(q80Merge.bytes / (1024 * 1024)),
							rssDeltaMiB: roundStudyMetric(q80Merge.rssDelta / (1024 * 1024)),
							cosine: roundStudyMetric(q80Cosine),
						},
						sectionMerge: {
							sizeRatio: sectionMerge.sizeRatio,
							cosine: roundStudyMetric(sectionCosine),
						},
						peftRoundTrip,
						diffWeights: {
							unchanged: weightDiff.unchanged,
							changed: weightDiff.changed,
							frobenius: roundStudyMetric(weightDiff.frobenius),
						},
					}),
				)
			} finally {
				await q80MergedBackbone.destroy()
				await sectionMergedBackbone.destroy()
				rmSync(mergedQ80Path, { force: true })
				rmSync(mergedSectionPath, { force: true })
			}
		} finally {
			await gpu.clear()
			await backbone.destroy()
			scratch.destroy()
		}
	}, 2_400_000)
})
