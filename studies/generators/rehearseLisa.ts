// Rehearses SmolLM2-135M BF16 LISA on WebGPU comparing round-to-nearest-even against seeded stochastic rounding.

import type { FinetuneRow } from '@orkestrel/train'
import { join } from 'node:path'
import { isArray, isNumber, isRecord, isString } from '@orkestrel/contract'
import { checkRowProvenance, countFlips } from '@orkestrel/train'
import { resolveOllamaSmolLM2Path, TRAIN_WORKSPACE_ROOT } from '../../tests/setupOllama.ts'
import {
	generateStudyRecordsBundle,
	readStudySealManifest,
	selectStudyHeadroomSlice,
	STUDY_RECORDS_REWORD_MAX_TOKENS,
	STUDY_RECORDS_TRAIN_DOMAINS,
	STUDY_RECORDS_VERDICT_MAX_TOKENS,
} from '../records/index.ts'
import { executeWebGPUPage } from './helpers.ts'

const LISA_REWORD_TARGET = 0.65
const LISA_PROMPTS_TARGET = 15
const LISA_LAYERS = Object.freeze([22, 23, 24, 25, 26, 27, 28, 29])
const LISA_TARGETS = Object.freeze(['attn_q', 'attn_v', 'attn_output', 'ffn_down'] as const)

interface LisaVerdictRow {
	readonly prompt: string
	readonly label: string
}

interface LisaRewordRow {
	readonly prompt: string
	readonly expected: string
}

interface LisaPromptSpec {
	readonly prompt: string
	readonly target: string
}

interface LisaSplitInput {
	readonly verdicts: readonly LisaVerdictRow[]
	readonly rewords: readonly LisaRewordRow[]
	readonly prompts: readonly LisaPromptSpec[]
}

interface LisaArmConfig {
	readonly name: 'deterministic' | 'stochastic'
	readonly stochastic: boolean
	readonly seed?: number
}

interface LisaBrowserInput {
	readonly modelURL: string
	readonly limit: number
	readonly verdictMaxTokens: number
	readonly rewordMaxTokens: number
	readonly trainRows: readonly FinetuneRow[]
	readonly layers: readonly number[]
	readonly targets: ReadonlyArray<'attn_q' | 'attn_v' | 'attn_output' | 'ffn_down'>
	readonly seed: number
	readonly slice: LisaSplitInput
	readonly shipment: LisaSplitInput
	readonly permit: LisaSplitInput
	readonly arms: readonly LisaArmConfig[]
}

interface EvaluateOutcome {
	readonly verdictPredictions: readonly string[]
	readonly verdictCorrect: number
	readonly verdictAccuracy: number
	readonly verdictParseableRate: number
	readonly rewordMeanOverlap: number
	readonly promptExact: number
}

interface SplitEvaluationSummary {
	readonly sliceVerdict: number
	readonly sliceParseable: number
	readonly sliceReword: number
	readonly promptsExact: number
	readonly shipVerdict: number
	readonly shipReword: number
	readonly permitCorrect: number
	readonly permitPredictions: readonly string[]
}

interface FinetuneOutcome {
	readonly trainMs: number
	readonly firstLoss: number
	readonly lastLoss: number
}

interface ArmRehearsalOutcome {
	readonly name: string
	readonly fit: FinetuneOutcome
	readonly evaluation: SplitEvaluationSummary
}

interface BrowserLisaOutput {
	readonly base: SplitEvaluationSummary
	readonly arms: readonly ArmRehearsalOutcome[]
}

function readEvaluateOutcome(value: unknown): EvaluateOutcome {
	if (
		!isRecord(value) ||
		!isArray(value['verdictPredictions']) ||
		!isNumber(value['verdictCorrect']) ||
		!isNumber(value['verdictAccuracy']) ||
		!isNumber(value['verdictParseableRate']) ||
		!isNumber(value['rewordMeanOverlap']) ||
		!isNumber(value['promptExact'])
	) {
		throw new Error('Malformed GPU LISA evaluate outcome.')
	}
	return {
		verdictPredictions: value['verdictPredictions'].map((entry) => {
			if (!isString(entry)) throw new Error('Malformed verdict prediction.')
			return entry
		}),
		verdictCorrect: value['verdictCorrect'],
		verdictAccuracy: value['verdictAccuracy'],
		verdictParseableRate: value['verdictParseableRate'],
		rewordMeanOverlap: value['rewordMeanOverlap'],
		promptExact: value['promptExact'],
	}
}

function readSplitEvaluationSummary(value: unknown): SplitEvaluationSummary {
	if (!isRecord(value)) throw new Error('Malformed GPU LISA split summary.')
	const sliceOut = readEvaluateOutcome(value['slice'])
	const shipOut = readEvaluateOutcome(value['shipment'])
	const permitOut = readEvaluateOutcome(value['permit'])
	return {
		sliceVerdict: sliceOut.verdictAccuracy,
		sliceParseable: sliceOut.verdictParseableRate,
		sliceReword: sliceOut.rewordMeanOverlap,
		promptsExact: sliceOut.promptExact,
		shipVerdict: shipOut.verdictAccuracy,
		shipReword: shipOut.rewordMeanOverlap,
		permitCorrect: permitOut.verdictCorrect,
		permitPredictions: permitOut.verdictPredictions,
	}
}

function readFinetuneOutcome(value: unknown): FinetuneOutcome {
	if (
		!isRecord(value) ||
		!isNumber(value['trainMs']) ||
		!isNumber(value['firstLoss']) ||
		!isNumber(value['lastLoss'])
	) {
		throw new Error('Malformed GPU LISA finetune outcome.')
	}
	return {
		trainMs: value['trainMs'],
		firstLoss: value['firstLoss'],
		lastLoss: value['lastLoss'],
	}
}

function readBrowserLisaOutput(value: unknown): BrowserLisaOutput {
	if (!isRecord(value) || !isArray(value['arms'])) {
		throw new Error('Malformed GPU LISA browser output.')
	}
	return {
		base: readSplitEvaluationSummary(value['base']),
		arms: value['arms'].map((entry) => {
			if (!isRecord(entry) || !isString(entry['name'])) {
				throw new Error('Malformed GPU LISA arm entry.')
			}
			return {
				name: entry['name'],
				fit: readFinetuneOutcome(entry['fit']),
				evaluation: readSplitEvaluationSummary(entry['evaluation']),
			}
		}),
	}
}

async function executeBrowserLisaRehearsal(input: LisaBrowserInput): Promise<unknown> {
	const infer = await import('@orkestrel/infer')
	const inferBrowser = await import('@orkestrel/infer/browser')
	const train = await import('@orkestrel/train')

	const modelBytes = new Uint8Array(await (await fetch(input.modelURL)).arrayBuffer())
	const digest = await infer.digestBytes(modelBytes)
	const header = infer.readGGUFHeader(modelBytes)
	const architecture = infer.readArchitecture(header.metadata)
	const tokenizer = infer.createTokenizer(header.metadata)
	const weights = infer.computeWeightLayout(architecture, input.limit, header.tensors)
	const pages = Math.ceil(weights.length / infer.MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	infer.writeWeights(memory, modelBytes, header, weights)

	const splits = [
		{ key: 'slice', split: input.slice },
		{ key: 'shipment', split: input.shipment },
		{ key: 'permit', split: input.permit },
	] as const

	const runPlan: ReadonlyArray<LisaArmConfig | undefined> = [undefined, ...input.arms]
	const recorded: Array<{
		readonly arm: LisaArmConfig | undefined
		readonly fit: FinetuneOutcome | undefined
		readonly evaluation: Record<string, EvaluateOutcome>
	}> = []

	for (const arm of runPlan) {
		const fitOutcome =
			arm === undefined
				? undefined
				: await (async () => {
						const backward = await inferBrowser.createGraphicsBackward({
							context: { memory, strict: false, architecture, limit: input.limit },
							weights,
							base: digest,
							request: { powerPreference: 'high-performance' },
						})
						try {
							const begun = performance.now()
							const result = await new train.Finetuner({
								mode: 'section',
								backward,
								tokenizer,
								architecture,
								base: digest,
								rows: input.trainRows,
								section: {
									blocks: 4,
									interval: 10,
									layers: [...input.layers],
									targets: [...input.targets],
									norms: false,
									format: 'BF16',
									stochastic: arm.stochastic,
									...(arm.seed === undefined ? {} : { seed: arm.seed }),
								},
								optimizer: { rate: 4e-4, warmup: 3, schedule: 'cosine', clip: 1, decay: 0.01 },
								loop: {
									epochs: 2,
									batch: 4,
									steps: 24,
									segment: 64,
									limit: input.limit,
									seed: input.seed,
								},
							}).execute()
							const trainMs = Math.round(performance.now() - begun)
							return {
								section: result.section,
								fit: {
									trainMs,
									firstLoss: result.history[0]?.loss ?? 0,
									lastLoss: result.history.at(-1)?.loss ?? 0,
								},
							}
						} finally {
							await backward.destroy()
						}
					})()

		const backbone = await infer.createBackbone(new infer.MemorySource(modelBytes), {
			executor: infer.createSerialExecutor(),
			forward: (forwardOptions, signal) =>
				inferBrowser.createGraphicsForward(
					{ ...forwardOptions, request: { powerPreference: 'high-performance' } },
					signal,
				),
			strict: false,
			limit: input.limit,
		})
		try {
			await backbone.section?.(fitOutcome?.section)
			const splitEntries: Array<readonly [string, EvaluateOutcome]> = []
			for (const { key, split } of splits) {
				const verdictLog: Array<{
					readonly predicted: string
					readonly parseable: boolean
					readonly correct: boolean
				}> = []
				for (const row of split.verdicts) {
					const ids = backbone.tokenizer.encode(row.prompt)
					const logits = await backbone.predict(ids)
					const bestToken = logits.reduce(
						(bestIndex, value, index, values) =>
							value > (values[bestIndex] ?? Number.NEGATIVE_INFINITY) ? index : bestIndex,
						0,
					)
					const firstMatch = /^[A-Za-z]+/.exec(backbone.tokenizer.decode([bestToken]).trim())
					const firstCandidate = firstMatch?.[0]?.toLowerCase()
					const initialParsed =
						firstCandidate === 'met' || firstCandidate === 'unmet' ? firstCandidate : undefined
					const parsed =
						initialParsed ??
						(await (async () => {
							const generated: number[] = []
							for await (const token of backbone.generate(ids, { limit: input.verdictMaxTokens })) {
								generated.push(token)
								const decoded = backbone.tokenizer.decode(generated)
								if (
									/^\s*(?:met|unmet)[^A-Za-z]/i.test(decoded) ||
									generated.length >= input.verdictMaxTokens
								) {
									break
								}
							}
							const match = /^[A-Za-z]+/.exec(backbone.tokenizer.decode(generated).trim())
							const candidate = match?.[0]?.toLowerCase()
							return candidate === 'met' || candidate === 'unmet' ? candidate : undefined
						})())
					verdictLog.push({
						predicted: parsed ?? 'unparseable',
						parseable: parsed !== undefined,
						correct: parsed === row.label,
					})
				}
				const rewordOverlaps: number[] = []
				for (const row of split.rewords) {
					const ids = backbone.tokenizer.encode(row.prompt)
					const generated: number[] = []
					for await (const token of backbone.generate(ids, { limit: input.rewordMaxTokens })) {
						generated.push(token)
						if (generated.length >= input.rewordMaxTokens) break
					}
					const predictedWords = new Set(
						backbone.tokenizer
							.decode(generated)
							.toLowerCase()
							.match(/[a-z0-9]+/g) ?? [],
					)
					const expectedWords = new Set(row.expected.toLowerCase().match(/[a-z0-9]+/g) ?? [])
					const shared = [...predictedWords].filter((word) => expectedWords.has(word)).length
					const overlap =
						predictedWords.size === 0 || expectedWords.size === 0
							? 0
							: Math.round(
									((2 * shared) / (predictedWords.size + expectedWords.size)) * 1_000_000,
								) / 1_000_000
					rewordOverlaps.push(overlap)
				}
				const promptMatches: boolean[] = []
				for (const spec of split.prompts) {
					const promptIds = backbone.tokenizer.encode(spec.prompt)
					const fullIds = backbone.tokenizer.encode(spec.prompt + spec.target)
					const targetToken = fullIds[promptIds.length]
					const logits = await backbone.predict(promptIds)
					const bestToken = logits.reduce(
						(bestIndex, value, index, values) =>
							value > (values[bestIndex] ?? Number.NEGATIVE_INFINITY) ? index : bestIndex,
						0,
					)
					promptMatches.push(bestToken === targetToken)
				}
				const verdictTotal = verdictLog.length
				const verdictCorrect = verdictLog.filter((entry) => entry.correct).length
				const verdictParseable = verdictLog.filter((entry) => entry.parseable).length
				const rewordSum = rewordOverlaps.reduce((sum, overlap) => sum + overlap, 0)
				splitEntries.push([
					key,
					{
						verdictPredictions: verdictLog.map((entry) => entry.predicted),
						verdictCorrect,
						verdictAccuracy:
							verdictTotal === 0
								? 0
								: Math.round((verdictCorrect / verdictTotal) * 1_000_000) / 1_000_000,
						verdictParseableRate:
							verdictTotal === 0
								? 0
								: Math.round((verdictParseable / verdictTotal) * 1_000_000) / 1_000_000,
						rewordMeanOverlap:
							rewordOverlaps.length === 0
								? 0
								: Math.round((rewordSum / rewordOverlaps.length) * 1_000_000) / 1_000_000,
						promptExact: promptMatches.filter(Boolean).length,
					},
				])
			}
			await backbone.section?.(undefined)
			recorded.push({
				arm,
				fit: fitOutcome?.fit,
				evaluation: Object.fromEntries(splitEntries),
			})
		} finally {
			await backbone.destroy()
		}
	}

	const baseEntry = recorded.find((entry) => entry.arm === undefined)
	const armEntries = recorded.flatMap((entry) =>
		entry.arm === undefined || entry.fit === undefined
			? []
			: [{ name: entry.arm.name, fit: entry.fit, evaluation: entry.evaluation }],
	)
	return { base: baseEntry?.evaluation, arms: armEntries }
}

async function main(): Promise<void> {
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
	const shipmentVerdicts = bundle.rowsByDomain.shipment.filter((row) => row.task === 'verdict')
	const shipmentRewords = bundle.rowsByDomain.shipment.filter((row) => row.task === 'reword')
	const permitVerdicts = bundle.rowsByDomain.permit.filter((row) => row.task === 'verdict')

	const rawOutput = await executeWebGPUPage(smollm2Path, (page, modelURL) => {
		const browserInput: LisaBrowserInput = {
			modelURL,
			limit: 256,
			verdictMaxTokens: STUDY_RECORDS_VERDICT_MAX_TOKENS,
			rewordMaxTokens: STUDY_RECORDS_REWORD_MAX_TOKENS,
			trainRows,
			layers: [...LISA_LAYERS],
			targets: [...LISA_TARGETS],
			seed: seal.seed,
			slice: {
				verdicts: slice.verdict.map((row) => ({ prompt: row.prompt, label: row.label })),
				rewords: slice.reword.map((row) => ({ prompt: row.prompt, expected: row.expected })),
				prompts: slice.prompts.map((spec) => ({ prompt: spec.prompt, target: spec.target })),
			},
			shipment: {
				verdicts: shipmentVerdicts.map((row) => ({ prompt: row.prompt, label: row.label })),
				rewords: shipmentRewords.map((row) => ({ prompt: row.prompt, expected: row.expected })),
				prompts: [],
			},
			permit: {
				verdicts: permitVerdicts.map((row) => ({ prompt: row.prompt, label: row.label })),
				rewords: [],
				prompts: [],
			},
			arms: [
				{ name: 'deterministic', stochastic: false },
				{ name: 'stochastic', stochastic: true, seed: seal.seed },
			],
		}
		return page.evaluate(executeBrowserLisaRehearsal, browserInput)
	})

	const output = readBrowserLisaOutput(rawOutput)
	const deterministicArm = output.arms.find((arm) => arm.name === 'deterministic')
	const stochasticArm = output.arms.find((arm) => arm.name === 'stochastic')
	if (deterministicArm === undefined || stochasticArm === undefined) {
		throw new Error('Missing expected LISA rehearsal arm output.')
	}
	const deterministicPermit = countFlips({
		expected: permitVerdicts.map((row) => row.label),
		before: output.base.permitPredictions,
		after: deterministicArm.evaluation.permitPredictions,
	})
	const stochasticPermit = countFlips({
		expected: permitVerdicts.map((row) => row.label),
		before: output.base.permitPredictions,
		after: stochasticArm.evaluation.permitPredictions,
	})
	const meetsBar =
		stochasticArm.evaluation.sliceReword >= LISA_REWORD_TARGET &&
		stochasticArm.evaluation.promptsExact >= LISA_PROMPTS_TARGET &&
		stochasticPermit.negative === 0
	const verdict = meetsBar ? 'CLOSED' : 'TRIGGER_TRACK_B'

	console.log(
		JSON.stringify(
			{
				probe: 'BF16 LISA stochastic rounding re-read (#18)',
				targets: {
					sliceRewordMin: LISA_REWORD_TARGET,
					promptsExactMin: LISA_PROMPTS_TARGET,
					permitNegMax: 0,
				},
				base: {
					sliceVerdict: output.base.sliceVerdict,
					sliceParseable: output.base.sliceParseable,
					sliceReword: output.base.sliceReword,
					promptsExact: output.base.promptsExact,
					shipVerdict: output.base.shipVerdict,
					shipReword: output.base.shipReword,
					permitCorrect: output.base.permitCorrect,
				},
				deterministic: {
					trainMs: deterministicArm.fit.trainMs,
					firstLoss: deterministicArm.fit.firstLoss,
					lastLoss: deterministicArm.fit.lastLoss,
					sliceVerdict: deterministicArm.evaluation.sliceVerdict,
					sliceParseable: deterministicArm.evaluation.sliceParseable,
					sliceReword: deterministicArm.evaluation.sliceReword,
					promptsExact: deterministicArm.evaluation.promptsExact,
					shipVerdict: deterministicArm.evaluation.shipVerdict,
					shipReword: deterministicArm.evaluation.shipReword,
					permitPos: deterministicPermit.positive,
					permitNeg: deterministicPermit.negative,
					permitBound: deterministicPermit.bound,
				},
				stochastic: {
					seed: seal.seed,
					trainMs: stochasticArm.fit.trainMs,
					firstLoss: stochasticArm.fit.firstLoss,
					lastLoss: stochasticArm.fit.lastLoss,
					sliceVerdict: stochasticArm.evaluation.sliceVerdict,
					sliceParseable: stochasticArm.evaluation.sliceParseable,
					sliceReword: stochasticArm.evaluation.sliceReword,
					promptsExact: stochasticArm.evaluation.promptsExact,
					shipVerdict: stochasticArm.evaluation.shipVerdict,
					shipReword: stochasticArm.evaluation.shipReword,
					permitPos: stochasticPermit.positive,
					permitNeg: stochasticPermit.negative,
					permitBound: stochasticPermit.bound,
				},
				verdict,
			},
			null,
			2,
		),
	)
}

await main()
