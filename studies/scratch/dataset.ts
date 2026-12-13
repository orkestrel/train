import type { TokenizerInterface } from '@orkestrel/infer'
import type { RowProvenance } from '@orkestrel/train'
import type { RevisionLayoutPairResult } from '../revision/types.ts'
import type {
	ScratchManifest,
	ScratchShard,
	ScratchTier1Example,
	ScratchTier1TimingProbe,
	ScratchTokenizer,
	ScratchWindowSlice,
} from './types.ts'
import { seededRandom } from '@orkestrel/contract'
import {
	createTokenizer,
	digestBytes,
	InferError,
	tokenizerToMetadata,
	UTF8_ENCODER,
} from '@orkestrel/infer'
import {
	buildTokenizerJSON,
	checkRowProvenance,
	computeFinetuneDatasetDigest,
} from '@orkestrel/train'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { EXTRACTION_DOMAINS } from '../extraction/constants.ts'
import { createExtractionReasonBundle } from '../extraction/factories.ts'
import { buildRevisionFillerNarrator, buildRevisionLayoutPair } from '../revision/seeders.ts'
import { STUDY_SHARED_WORKSPACE_ROOT } from '../shared/constants.ts'
import {
	SCRATCH_EXPOSURE_LIMIT,
	SCRATCH_RUNGS,
	SCRATCH_SEEDS,
	SCRATCH_SPECIALS,
	SCRATCH_TIER1_DEV_TOKENS,
	SCRATCH_TIER1_SEEDS,
	SCRATCH_TIER1_TRAIN_LAYOUTS,
	SCRATCH_TIER_TOKENS,
	SCRATCH_TOKENIZER_PAIRS,
	SCRATCH_VOCABULARY,
} from './constants.ts'
import {
	auditScratchLexicon,
	buildScratchFeedLines,
	buildScratchSubjectKey,
	buildScratchTier1Plans,
	checkScratchPromptBoundary,
	checkScratchShardLeakage,
	computeScratchMaxExposures,
	generateScratchTier1Examples,
	renderScratchPairExample,
	sliceScratchWindows,
	splitScratchExamplePromptCompletion,
} from './corpus.ts'
import { buildScratchTokenizerConfig } from './helpers.ts'

const SCRATCH_BATCH_SIZE = 500
const SCRATCH_PROVENANCE_DATE = '2026-12-13'
const SCRATCH_TIME_PROBE_PAIRS = 100
const SCRATCH_DETERMINISM_PAIRS = 20
const SCRATCH_DEV_RETRY_LIMIT = 1000

function readScratchDatasetFlag(args: readonly string[], flag: string): string | undefined {
	const index = args.indexOf(flag)
	return index >= 0 ? args[index + 1] : undefined
}

function parseScratchDatasetIntegerFlag(
	raw: string | undefined,
	fallback: number,
	flag: string,
	minimum: number,
): number {
	if (raw === undefined) {
		return fallback
	}
	const parsed = Number(raw)
	if (!Number.isSafeInteger(parsed) || parsed < minimum) {
		throw new InferError(
			`Invalid ${flag} value ${JSON.stringify(raw)}; expected integer >= ${minimum}.`,
			{ code: 'ARGUMENT', context: { flag, raw, minimum } },
		)
	}
	return parsed
}

function assertAllTrainCellsCovered(
	plans: ReadonlyArray<{ readonly layout: string; readonly domain: string }>,
): void {
	const expectedCells = SCRATCH_TIER1_TRAIN_LAYOUTS.length * EXTRACTION_DOMAINS.length
	const covered = new Set(plans.map((plan) => `${plan.layout}:${plan.domain}`))
	if (covered.size < expectedCells) {
		throw new InferError(
			`Tokenizer training sample covers ${covered.size} of ${expectedCells} Tier-1 layout-domain cells.`,
			{ code: 'ARGUMENT', context: { covered: covered.size, expectedCells } },
		)
	}
}

function assertNoSpecialLiterals(texts: readonly string[]): void {
	for (let index = 0; index < texts.length; index += 1) {
		const text = texts[index]
		if (text === undefined) continue
		if (text.includes(SCRATCH_SPECIALS.bos) || text.includes(SCRATCH_SPECIALS.eos)) {
			throw new InferError(
				`Training text at index ${index} contains a reserved special token literal.`,
				{ code: 'FORMAT', context: { index } },
			)
		}
	}
}

function assertPromptBoundariesAndFidelity(
	texts: readonly string[],
	tokenizer: TokenizerInterface,
): number {
	let roundTripExact = 0
	for (let index = 0; index < texts.length; index += 1) {
		const text = texts[index]
		if (text === undefined) continue
		if (!checkScratchPromptBoundary(text, tokenizer)) {
			throw new InferError(
				`Example at index ${index} failed prompt-completion token prefix boundary check.`,
				{ code: 'FORMAT', context: { index } },
			)
		}
		const encoded = tokenizer.encode(text)
		const decoded = tokenizer.decode(encoded)
		if (decoded === text) {
			roundTripExact += 1
		}
	}
	return roundTripExact / texts.length
}

function shuffleScratchSlices(
	slices: readonly ScratchWindowSlice[],
	seed: number,
): readonly ScratchWindowSlice[] {
	const copy = [...slices]
	const random = seededRandom(seed)
	for (let index = copy.length - 1; index > 0; index -= 1) {
		const swapIndex = Math.floor(random() * (index + 1))
		const current = copy[index]
		const target = copy[swapIndex]
		if (current !== undefined && target !== undefined) {
			copy[index] = target
			copy[swapIndex] = current
		}
	}
	return Object.freeze(copy)
}

function scheduleLineageSlices(
	trainSlices: readonly ScratchWindowSlice[],
	targetTokens: number,
	seed: number,
	maxTokens?: number,
): readonly ScratchWindowSlice[] {
	const selected: ScratchWindowSlice[] = []
	const state = { tokens: 0, pass: 0 }
	while (state.tokens < targetTokens) {
		const passSlices = shuffleScratchSlices(trainSlices, (seed + state.pass * 101) >>> 0)
		for (const slice of passSlices) {
			if (
				selected.length > 0 &&
				maxTokens !== undefined &&
				state.tokens + slice.tokens + 1 > maxTokens
			) {
				return Object.freeze(selected)
			}
			selected.push(slice)
			state.tokens += slice.tokens + 1
			if (state.tokens >= targetTokens) {
				break
			}
		}
		state.pass += 1
	}
	return Object.freeze(selected)
}

function writeJsonFile(filePath: string, value: unknown): string {
	const content = `${JSON.stringify(value, null, 2)}\n`
	writeFileSync(filePath, content, 'utf8')
	return content
}

function buildNdjsonLines(examples: readonly ScratchTier1Example[]): string {
	return `${examples.map((example) => JSON.stringify({ text: example.text, documents: example.documents, provenance: example.provenance })).join('\n')}\n`
}

/**
 * Probes 100-pair Tier-1 generation latency, prompt-boundary safety, real `1024`-vocab token density, lexicon, and 20-pair determinism.
 *
 * @param options - Optional train and dev token targets used to scale build estimates
 * @returns Measured `ScratchTier1TimingProbe` report
 */
export async function probeScratchTier1Timing(options?: {
	readonly trainTokens?: number
	readonly devTokens?: number
}): Promise<ScratchTier1TimingProbe> {
	const trainTarget = options?.trainTokens ?? SCRATCH_TIER_TOKENS[1] ?? 12_000_000
	const devTarget = options?.devTokens ?? SCRATCH_TIER1_DEV_TOKENS
	const bundle = createExtractionReasonBundle()
	const startedAt = performance.now()
	const generated = await generateScratchTier1Examples({
		split: 'train',
		count: SCRATCH_TIME_PROBE_PAIRS,
		bundle,
	})
	const elapsedSeconds = (performance.now() - startedAt) / 1000
	assertAllTrainCellsCovered(generated.plans)
	assertNoSpecialLiterals(generated.texts)

	const tokenizerJson = buildTokenizerJSON({
		texts: generated.texts,
		vocabulary: SCRATCH_VOCABULARY,
		specials: [SCRATCH_SPECIALS.bos, SCRATCH_SPECIALS.eos],
	})
	const tokenizer = createTokenizer(
		tokenizerToMetadata(tokenizerJson, buildScratchTokenizerConfig()),
	)
	const fidelity = assertPromptBoundariesAndFidelity(generated.texts, tokenizer)
	if (fidelity !== 1) {
		throw new InferError(
			`Expected 1.0 decode-encode round-trip fidelity on 100-pair probe, received ${fidelity}.`,
			{ code: 'FORMAT', context: { fidelity } },
		)
	}

	const tokenStats = { totalStreamTokens: 0, maxCompletionTokens: 0 }
	for (const text of generated.texts) {
		const fullTokens = tokenizer.encode(text).length + 2
		tokenStats.totalStreamTokens += fullTokens
		const [, completion] = splitScratchExamplePromptCompletion(text)
		const completionTokens = tokenizer.encode(completion).length + 1
		if (completionTokens > tokenStats.maxCompletionTokens) {
			tokenStats.maxCompletionTokens = completionTokens
		}
	}
	const tokensPerPair = tokenStats.totalStreamTokens / SCRATCH_TIME_PROBE_PAIRS
	const lexicon = auditScratchLexicon(generated.texts)

	const runOne = await generateScratchTier1Examples({
		split: 'train',
		count: SCRATCH_DETERMINISM_PAIRS,
		bundle,
		seed: SCRATCH_TIER1_SEEDS.train,
		offset: 0,
	})
	const runTwo = await generateScratchTier1Examples({
		split: 'train',
		count: SCRATCH_DETERMINISM_PAIRS,
		bundle,
		seed: SCRATCH_TIER1_SEEDS.train,
		offset: 0,
	})
	const digestOne = await digestBytes(UTF8_ENCODER.encode(JSON.stringify(runOne.texts)))
	const digestTwo = await digestBytes(UTF8_ENCODER.encode(JSON.stringify(runTwo.texts)))
	const deterministicDigestMatch = digestOne === digestTwo
	if (!deterministicDigestMatch) {
		throw new InferError('20-pair Tier-1 determinism check failed with mismatched digests.', {
			code: 'FORMAT',
			context: { digestOne, digestTwo },
		})
	}

	const pairsPerSecond = SCRATCH_TIME_PROBE_PAIRS / Math.max(elapsedSeconds, 1e-9)
	const estimatedTrainPairsFor12M = Math.ceil(trainTarget / tokensPerPair)
	const estimatedDevPairsFor500K = Math.ceil(devTarget / tokensPerPair)
	const estimatedBuildMinutes =
		(estimatedTrainPairsFor12M + estimatedDevPairsFor500K) / pairsPerSecond / 60

	return Object.freeze({
		pairs: SCRATCH_TIME_PROBE_PAIRS,
		elapsedSeconds,
		pairsPerSecond,
		tokensPerPair,
		maxCompletionTokens: tokenStats.maxCompletionTokens,
		lexicon,
		deterministicDigestMatch,
		sampleDigest: digestOne,
		estimatedTrainPairsFor12M,
		estimatedDevPairsFor500K,
		estimatedBuildMinutes,
	})
}

/**
 * Generates Tier-1 train and dev shards, trains the `1024`-token `smollm` BPE tokenizer strictly on train bodies, enforces two-regime leakage gates, and writes 3 lineage manifests and dual feeds.
 *
 * @param options - Optional output directory, train/dev token budgets, and tokenizer pair sample size
 * @returns Built tokenizer record, shard records, leakage summaries, and 3 lineage manifests
 */
export async function buildScratchTier1Dataset(options?: {
	readonly dir?: string
	readonly trainTokens?: number
	readonly devTokens?: number
	readonly tokenizerPairs?: number
}): Promise<{
	readonly dir: string
	readonly tokenizer: ScratchTokenizer
	readonly shards: readonly ScratchShard[]
	readonly leakage: {
		readonly unseen: ReturnType<typeof checkScratchShardLeakage>
		readonly seen: ReturnType<typeof checkScratchShardLeakage>
	}
	readonly manifests: readonly ScratchManifest[]
}> {
	const outDir = resolve(options?.dir ?? join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp', 'scratch-tier1'))
	const trainTargetTokens = options?.trainTokens ?? SCRATCH_TIER_TOKENS[1] ?? 12_000_000
	const devTargetTokens = options?.devTokens ?? SCRATCH_TIER1_DEV_TOKENS
	const tokenizerPairCount = options?.tokenizerPairs ?? SCRATCH_TOKENIZER_PAIRS
	mkdirSync(outDir, { recursive: true })

	const rung1 = SCRATCH_RUNGS[0]
	if (rung1 === undefined) {
		throw new InferError('Missing rung 1 specification in SCRATCH_RUNGS.', { code: 'ARGUMENT' })
	}
	const bundle = createExtractionReasonBundle()

	const initialTrain = await generateScratchTier1Examples({
		split: 'train',
		count: tokenizerPairCount,
		bundle,
		seed: SCRATCH_TIER1_SEEDS.train,
		offset: 0,
	})
	assertAllTrainCellsCovered(initialTrain.plans)
	assertNoSpecialLiterals(initialTrain.texts)

	const tokenizerJson = buildTokenizerJSON({
		texts: initialTrain.texts,
		vocabulary: SCRATCH_VOCABULARY,
		specials: [SCRATCH_SPECIALS.bos, SCRATCH_SPECIALS.eos],
	})
	const tokenizerConfigJson = buildScratchTokenizerConfig()
	const tokenizer = createTokenizer(tokenizerToMetadata(tokenizerJson, tokenizerConfigJson))
	const fidelity = assertPromptBoundariesAndFidelity(initialTrain.texts, tokenizer)
	if (fidelity !== 1) {
		throw new InferError(
			`Tokenizer failed 1.0 round-trip fidelity on train corpus (fidelity=${fidelity}).`,
			{ code: 'FORMAT', context: { fidelity } },
		)
	}

	writeFileSync(join(outDir, 'tokenizer.json'), `${tokenizerJson}\n`, 'utf8')
	writeFileSync(join(outDir, 'tokenizer_config.json'), `${tokenizerConfigJson}\n`, 'utf8')
	const tokenizerDigest = await digestBytes(UTF8_ENCODER.encode(tokenizerJson))
	const tokenizerLexicon = auditScratchLexicon(initialTrain.texts)
	const tokenizerSourceDigest = await digestBytes(
		UTF8_ENCODER.encode(JSON.stringify(initialTrain.texts)),
	)

	const trainTexts: string[] = [...initialTrain.texts]
	const trainDocuments: string[] = [...initialTrain.documents]
	const trainExamples: ScratchTier1Example[] = [...initialTrain.examples]
	const trainResults: RevisionLayoutPairResult[] = [...initialTrain.results]
	const trainSubjectKeys = new Set<string>(
		initialTrain.results.map((entry) => buildScratchSubjectKey(entry)),
	)
	const trainState = { tokens: 0, batchIndex: 1, maxCompletionTokens: 0 }
	for (const text of initialTrain.texts) {
		trainState.tokens += tokenizer.encode(text).length + 1
		const completionTokens = tokenizer.encode(splitScratchExamplePromptCompletion(text)[1]).length
		if (completionTokens > trainState.maxCompletionTokens) {
			trainState.maxCompletionTokens = completionTokens
		}
	}

	while (trainState.tokens < trainTargetTokens) {
		const remainingTokens = trainTargetTokens - trainState.tokens
		const avgTokensPerPair = Math.max(1, trainState.tokens / trainTexts.length)
		const estimatedRemainingPairs = Math.max(
			1,
			Math.min(SCRATCH_BATCH_SIZE, Math.ceil((remainingTokens * 1.05) / avgTokensPerPair)),
		)
		const batch = await generateScratchTier1Examples({
			split: 'train',
			count: estimatedRemainingPairs,
			bundle,
			seed: (SCRATCH_TIER1_SEEDS.train + trainState.batchIndex * 2) >>> 0,
			offset: trainTexts.length,
		})
		assertNoSpecialLiterals(batch.texts)
		const batchFidelity = assertPromptBoundariesAndFidelity(batch.texts, tokenizer)
		if (batchFidelity !== 1) {
			throw new InferError(`Train batch failed 1.0 round-trip fidelity (${batchFidelity}).`, {
				code: 'FORMAT',
			})
		}
		for (let index = 0; index < batch.texts.length; index += 1) {
			const text = batch.texts[index]
			const example = batch.examples[index]
			const result = batch.results[index]
			if (text === undefined || example === undefined || result === undefined) continue
			trainTexts.push(text)
			trainDocuments.push(...example.documents)
			trainExamples.push(example)
			trainResults.push(result)
			trainSubjectKeys.add(buildScratchSubjectKey(result))
			trainState.tokens += tokenizer.encode(text).length + 1
			const completionTokens = tokenizer.encode(splitScratchExamplePromptCompletion(text)[1]).length
			if (completionTokens > trainState.maxCompletionTokens) {
				trainState.maxCompletionTokens = completionTokens
			}
			if (trainState.tokens >= trainTargetTokens) {
				break
			}
		}
		trainState.batchIndex += 1
	}

	const devSeenTexts: string[] = []
	const devSeenDocuments: string[] = []
	const devSeenResults: RevisionLayoutPairResult[] = []
	const devUnseenTexts: string[] = []
	const devUnseenDocuments: string[] = []
	const devUnseenResults: RevisionLayoutPairResult[] = []
	const devExamples: ScratchTier1Example[] = []
	const devSubjectKeys = new Set<string>()
	const devRandom = seededRandom(SCRATCH_TIER1_SEEDS.dev)
	const narrator = buildRevisionFillerNarrator()
	const devState = { tokens: 0, slotIndex: 0, serialOffset: 0 }

	while (devState.tokens < devTargetTokens || devSeenTexts.length !== devUnseenTexts.length) {
		const isSeenSlot = devState.slotIndex % 2 === 0
		const basePlan = buildScratchTier1Plans('dev', 1, devState.slotIndex)[0]
		if (basePlan === undefined) {
			throw new InferError('Failed to build dev pair plan.', { code: 'ARGUMENT' })
		}
		const attemptState = { accepted: false }
		for (let retry = 0; retry < SCRATCH_DEV_RETRY_LIMIT; retry += 1) {
			const candidatePlan = {
				...basePlan,
				index: 400_000 + devState.serialOffset,
				spin: devState.serialOffset,
			}
			devState.serialOffset += 1
			const result = await buildRevisionLayoutPair(
				candidatePlan,
				bundle.reason,
				bundle.definitions,
				narrator,
				devRandom,
			)
			const subjectKey = buildScratchSubjectKey(result)
			if (trainSubjectKeys.has(subjectKey) || devSubjectKeys.has(subjectKey)) {
				continue
			}
			const text = renderScratchPairExample(result)
			assertNoSpecialLiterals([text])
			const fidelityScore = assertPromptBoundariesAndFidelity([text], tokenizer)
			if (fidelityScore !== 1) {
				throw new InferError(`Dev example failed 1.0 round-trip fidelity (${fidelityScore}).`, {
					code: 'FORMAT',
				})
			}
			const pairDigest = await digestBytes(UTF8_ENCODER.encode(text))
			const pairProvenance: RowProvenance = Object.freeze({
				source: `orkestrel-scratch-tier1-dev-${result.pair.domain}`,
				licence: 'MIT',
				generator: 'orkestrel-scratch-tier1',
				date: SCRATCH_PROVENANCE_DATE,
				digest: pairDigest,
			})
			checkRowProvenance(pairProvenance)
			const docs = Object.freeze([result.pair.first.text, result.pair.second.text])
			const example: ScratchTier1Example = Object.freeze({
				text,
				documents: docs,
				provenance: pairProvenance,
			})
			devSubjectKeys.add(subjectKey)
			devExamples.push(example)
			if (isSeenSlot) {
				devSeenTexts.push(text)
				devSeenDocuments.push(...docs)
				devSeenResults.push(result)
			} else {
				devUnseenTexts.push(text)
				devUnseenDocuments.push(...docs)
				devUnseenResults.push(result)
			}
			devState.tokens += tokenizer.encode(text).length + 1
			const devCompletionTokens = tokenizer.encode(
				splitScratchExamplePromptCompletion(text)[1],
			).length
			if (devCompletionTokens > trainState.maxCompletionTokens) {
				trainState.maxCompletionTokens = devCompletionTokens
			}
			attemptState.accepted = true
			break
		}
		if (!attemptState.accepted) {
			throw new InferError(
				`Unable to draw non-colliding dev pair for ${basePlan.layout}:${basePlan.domain} after ${SCRATCH_DEV_RETRY_LIMIT} attempts.`,
				{ code: 'FORMAT' },
			)
		}
		devState.slotIndex += 1
	}

	const unseenLeakage = checkScratchShardLeakage(trainTexts, devUnseenTexts, 'unseen', {
		trainDocuments,
		targetDocuments: devUnseenDocuments,
		trainResults,
		targetResults: devUnseenResults,
	})
	const seenLeakage = checkScratchShardLeakage(trainTexts, devSeenTexts, 'seen', {
		trainDocuments,
		targetDocuments: devSeenDocuments,
		trainResults,
		targetResults: devSeenResults,
	})

	const trainNdjson = buildNdjsonLines(trainExamples)
	const devNdjson = buildNdjsonLines(devExamples)
	writeFileSync(join(outDir, 'train-shard.ndjson'), trainNdjson, 'utf8')
	writeFileSync(join(outDir, 'dev-shard.ndjson'), devNdjson, 'utf8')

	const trainShardDigest = await digestBytes(UTF8_ENCODER.encode(trainNdjson))
	const devShardDigest = await digestBytes(UTF8_ENCODER.encode(devNdjson))
	const trainShardProvenance: RowProvenance = Object.freeze({
		source: 'orkestrel-scratch-tier1-train',
		licence: 'MIT',
		generator: 'orkestrel-scratch-tier1',
		date: SCRATCH_PROVENANCE_DATE,
		digest: trainShardDigest,
	})
	const devShardProvenance: RowProvenance = Object.freeze({
		source: 'orkestrel-scratch-tier1-dev',
		licence: 'MIT',
		generator: 'orkestrel-scratch-tier1',
		date: SCRATCH_PROVENANCE_DATE,
		digest: devShardDigest,
	})
	checkRowProvenance(trainShardProvenance)
	checkRowProvenance(devShardProvenance)

	const trainShard: ScratchShard = Object.freeze({
		digest: trainShardDigest,
		tier: 1,
		split: 'train',
		tokens: trainState.tokens,
		documents: trainExamples.length,
		tokenizer: tokenizerDigest,
		provenance: trainShardProvenance,
	})
	const devShard: ScratchShard = Object.freeze({
		digest: devShardDigest,
		tier: 1,
		split: 'dev',
		tokens: devState.tokens,
		documents: devExamples.length,
		tokenizer: tokenizerDigest,
		provenance: devShardProvenance,
	})
	const shards: readonly ScratchShard[] = Object.freeze([trainShard, devShard])
	writeJsonFile(join(outDir, 'shards.json'), shards)

	const tokenizerRecord: ScratchTokenizer = Object.freeze({
		digest: tokenizerDigest,
		vocabulary: SCRATCH_VOCABULARY,
		words: tokenizerLexicon.words,
		ratio: tokenizerLexicon.ratio,
		tiers: Object.freeze([1]),
		sources: Object.freeze([tokenizerSourceDigest]),
		fidelity: 1,
	})
	writeJsonFile(join(outDir, 'tokenizer-record.json'), tokenizerRecord)

	const trainSlices = sliceScratchWindows({
		texts: trainTexts,
		shard: trainShard.digest,
		context: rung1.context,
		tokenizer,
	})
	const firstSliceTokens = (trainSlices[0]?.tokens ?? 0) + 1
	const manifestTargetTokens =
		trainTargetTokens >= Math.ceil(rung1.tokens / SCRATCH_EXPOSURE_LIMIT)
			? rung1.tokens
			: Math.min(
					rung1.tokens,
					trainShard.tokens * SCRATCH_EXPOSURE_LIMIT,
					Math.max(
						firstSliceTokens,
						Math.floor((trainShard.tokens * rung1.tokens) / (SCRATCH_TIER_TOKENS[1] ?? 12_000_000)),
					),
				)

	const maxFeedTokens = trainShard.tokens * SCRATCH_EXPOSURE_LIMIT
	const manifests: ScratchManifest[] = []
	for (const seed of SCRATCH_SEEDS) {
		const lineageSlices = scheduleLineageSlices(
			trainSlices,
			manifestTargetTokens,
			seed,
			maxFeedTokens,
		)
		const feed = buildScratchFeedLines(lineageSlices, tokenizer, rung1.context)
		computeScratchMaxExposures(feed.tokens, trainShard.tokens)
		const feedText = `${feed.lines.join('\n')}\n`
		const feedFileName = `lineage-${seed}-feed.jsonl`
		writeFileSync(join(outDir, feedFileName), feedText, 'utf8')
		const feedDigest = await digestBytes(UTF8_ENCODER.encode(feedText))
		const datasetDigest = await computeFinetuneDatasetDigest(feed.rows)
		const manifestPayload = {
			rung: rung1.rung,
			arm: 'direct' as const,
			seed,
			context: rung1.context,
			shards: Object.freeze([trainShard.digest]),
			replay: Object.freeze([]),
			share: 0,
			windows: feed.windows.length,
			tokens: feed.tokens,
			feed: feedDigest,
			dataset: datasetDigest,
		}
		const manifestDigest = await digestBytes(UTF8_ENCODER.encode(JSON.stringify(manifestPayload)))
		const manifest: ScratchManifest = Object.freeze({
			digest: manifestDigest,
			...manifestPayload,
		})
		writeJsonFile(join(outDir, `lineage-${seed}-manifest.json`), manifest)
		manifests.push(manifest)
	}

	writeJsonFile(join(outDir, 'manifests.json'), manifests)
	writeJsonFile(join(outDir, 'leakage.json'), { unseen: unseenLeakage, seen: seenLeakage })
	writeJsonFile(join(outDir, 'tier1-meta.json'), {
		maxCompletionTokens: trainState.maxCompletionTokens,
		trainPairs: trainExamples.length,
		devPairs: devExamples.length,
		devSeenPairs: devSeenTexts.length,
		devUnseenPairs: devUnseenTexts.length,
		trainSubjectKeys: [...trainSubjectKeys].sort(),
		devSubjectKeys: [...devSubjectKeys].sort(),
	})

	return Object.freeze({
		dir: outDir,
		tokenizer: tokenizerRecord,
		shards,
		leakage: Object.freeze({ unseen: unseenLeakage, seen: seenLeakage }),
		manifests: Object.freeze(manifests),
	})
}

/**
 * Executes the `studies/scratch/dataset.ts` CLI entrypoint (`--mode time-100 | build-tier1`).
 *
 * @param args - Command-line arguments following the script path
 */
export async function executeScratchDatasetCommand(args: readonly string[]): Promise<void> {
	const mode = readScratchDatasetFlag(args, '--mode')
	if (mode !== 'time-100' && mode !== 'build-tier1') {
		throw new InferError(
			`Missing or invalid --mode ${JSON.stringify(mode)}; pass --mode time-100 or --mode build-tier1.`,
			{ code: 'ARGUMENT' },
		)
	}
	const trainTokens = parseScratchDatasetIntegerFlag(
		readScratchDatasetFlag(args, '--train-tokens'),
		SCRATCH_TIER_TOKENS[1] ?? 12_000_000,
		'--train-tokens',
		1,
	)
	const devTokens = parseScratchDatasetIntegerFlag(
		readScratchDatasetFlag(args, '--dev-tokens'),
		SCRATCH_TIER1_DEV_TOKENS,
		'--dev-tokens',
		1,
	)
	const dirFlag = readScratchDatasetFlag(args, '--dir')
	const payload =
		mode === 'time-100'
			? await probeScratchTier1Timing({ trainTokens, devTokens })
			: await buildScratchTier1Dataset({
					...(dirFlag === undefined ? {} : { dir: dirFlag }),
					trainTokens,
					devTokens,
				})
	const json = JSON.stringify(payload, null, 2)
	const outPath = readScratchDatasetFlag(args, '--out')
	if (outPath !== undefined) {
		const resolvedOut = resolve(outPath)
		mkdirSync(dirname(resolvedOut), { recursive: true })
		writeFileSync(resolvedOut, `${json}\n`, 'utf8')
	}
	console.log(json)
}

if (
	process.argv[1] !== undefined &&
	existsSync(process.argv[1]) &&
	resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
	await executeScratchDatasetCommand(process.argv.slice(2))
}
