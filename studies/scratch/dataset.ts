import type { TokenizerInterface } from '@orkestrel/infer'
import type { RowProvenance } from '@orkestrel/train'
import type { RevisionLayoutPairResult } from '../revision/types.ts'
import type {
	ScratchLeakageResult,
	ScratchManifest,
	ScratchRung,
	ScratchShard,
	ScratchTier1Example,
	ScratchTier1TimingProbe,
	ScratchTokenizer,
	ScratchWindowSlice,
} from './types.ts'
import { isRecord, parseJSON, seededRandom } from '@orkestrel/contract'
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
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { EXTRACTION_DOMAINS } from '../extraction/constants.ts'
import { createExtractionReasonBundle } from '../extraction/factories.ts'
import { REVISION_SCHEMA_HINTS } from '../revision/constants.ts'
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
	SCRATCH_VERDICT_MARKER,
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
} from './corpus.ts'
import { buildScratchTokenizerConfig, splitScratchExamplePromptCompletion } from './helpers.ts'

const SCRATCH_BATCH_SIZE = 500
const SCRATCH_PROVENANCE_DATE = '2026-12-13'
const SCRATCH_TIME_PROBE_PAIRS = 100
const SCRATCH_DETERMINISM_PAIRS = 20
const SCRATCH_DEV_RETRY_LIMIT = 1000

function readScratchDatasetFlag(args: readonly string[], flag: string): string | undefined {
	const index = args.indexOf(flag)
	return index >= 0 ? args[index + 1] : undefined
}

function parseOptionalScratchDatasetIntegerFlag(
	args: readonly string[],
	flag: string,
	minimum: number,
): number | undefined {
	const index = args.indexOf(flag)
	if (index < 0) {
		return undefined
	}
	const raw = args[index + 1]
	const parsed = Number(raw)
	if (
		raw === undefined ||
		raw.trim().length === 0 ||
		!Number.isSafeInteger(parsed) ||
		parsed < minimum
	) {
		throw new InferError(
			`Invalid ${flag} value ${JSON.stringify(raw)}; expected integer >= ${minimum}.`,
			{ code: 'ARGUMENT', context: { flag, raw, minimum } },
		)
	}
	return parsed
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

function readRequiredTier1File(filePath: string, label: string): string {
	if (!existsSync(filePath)) {
		throw new InferError(`Missing required Tier-1 artifact "${label}" at ${filePath}.`, {
			code: 'SOURCE',
			context: { label, filePath },
		})
	}
	return readFileSync(filePath, 'utf8')
}

function readShardNdjsonEntries(filePath: string): {
	readonly texts: readonly string[]
	readonly documents: readonly string[]
} {
	const raw = readRequiredTier1File(filePath, 'shard-ndjson')
	const lines = raw.split('\n')
	const texts: string[] = []
	const documents: string[] = []
	for (let index = 0; index < lines.length; index += 1) {
		const line = lines[index]?.trim() ?? ''
		if (line.length === 0) continue
		const parsed = parseJSON(line)
		if (
			!isRecord(parsed) ||
			typeof parsed['text'] !== 'string' ||
			!Array.isArray(parsed['documents'])
		) {
			throw new InferError(`Invalid Tier-1 shard NDJSON entry at line ${index + 1}.`, {
				code: 'FORMAT',
				context: { filePath, line: index + 1 },
			})
		}
		texts.push(parsed['text'])
		for (const doc of parsed['documents']) {
			if (typeof doc === 'string') {
				documents.push(doc)
			}
		}
	}
	return Object.freeze({
		texts: Object.freeze(texts),
		documents: Object.freeze(documents),
	})
}

function extractScratchSubjectKeyFromRenderedText(text: string): string | undefined {
	const firstLineEnd = text.indexOf('\n')
	const firstLine = firstLineEnd >= 0 ? text.slice(0, firstLineEnd) : text
	const domain = EXTRACTION_DOMAINS.find(
		(candidate) => firstLine === `Schema: ${REVISION_SCHEMA_HINTS[candidate]}`,
	)
	if (domain === undefined) {
		return undefined
	}
	const [, completion] = splitScratchExamplePromptCompletion(text)
	const verdictIndex = completion.indexOf(SCRATCH_VERDICT_MARKER)
	const jsonLine = (verdictIndex >= 0 ? completion.slice(0, verdictIndex) : completion).trim()
	const decoded = jsonLine.length > 0 ? parseJSON(jsonLine) : undefined
	if (!isRecord(decoded) || decoded['abstain'] === true) {
		return undefined
	}
	const excluded = new Set(['abstain', 'serial', 'reference'])
	const entries = Object.keys(decoded)
		.filter((key) => !excluded.has(key))
		.sort()
		.map((key) => [key, decoded[key]] as const)
	if (entries.length === 0) {
		return undefined
	}
	return `${domain}:${JSON.stringify(entries)}`
}

async function writeScratchLineageFeedsAndManifests(options: {
	readonly outDir: string
	readonly trainTexts: readonly string[]
	readonly trainShard: ScratchShard
	readonly trainReferenceTokens: number
	readonly tokenizer: TokenizerInterface
	readonly rung1: ScratchRung
	readonly expectedFirstDigest?: string
	readonly tokens?: number
	readonly windows?: number
}): Promise<readonly ScratchManifest[]> {
	const { outDir, trainTexts, trainShard, trainReferenceTokens, tokenizer, rung1 } = options
	const maxFeedTokens = trainShard.tokens * SCRATCH_EXPOSURE_LIMIT
	if (options.tokens !== undefined) {
		if (
			!Number.isSafeInteger(options.tokens) ||
			options.tokens < 1 ||
			options.tokens > maxFeedTokens
		) {
			throw new InferError(
				`Feed token override must be a positive safe integer <= ${maxFeedTokens}, received ${options.tokens}.`,
				{
					code: 'ARGUMENT',
					context: { tokens: options.tokens, maxFeedTokens },
				},
			)
		}
	}
	if (options.windows !== undefined) {
		if (!Number.isSafeInteger(options.windows) || options.windows < 1) {
			throw new InferError(
				`Feed window limit must be a positive safe integer, received ${options.windows}.`,
				{
					code: 'ARGUMENT',
					context: { windows: options.windows },
				},
			)
		}
	}
	const trainSlices = sliceScratchWindows({
		texts: trainTexts,
		shard: trainShard.digest,
		context: rung1.context,
		tokenizer,
	})
	const firstSliceTokens = (trainSlices[0]?.tokens ?? 0) + 1
	const manifestTargetTokens =
		options.tokens !== undefined
			? options.tokens
			: trainReferenceTokens >= Math.ceil(rung1.tokens / SCRATCH_EXPOSURE_LIMIT)
				? rung1.tokens
				: Math.min(
						rung1.tokens,
						maxFeedTokens,
						Math.max(
							firstSliceTokens,
							Math.floor(
								(trainShard.tokens * rung1.tokens) / (SCRATCH_TIER_TOKENS[1] ?? 12_000_000),
							),
						),
					)

	const sliceFeedCache = new Map<string, { readonly line: string; readonly fullCount: number }>()
	const manifests: ScratchManifest[] = []
	for (const seed of SCRATCH_SEEDS) {
		const scheduledSlices = scheduleLineageSlices(
			trainSlices,
			manifestTargetTokens,
			seed,
			maxFeedTokens,
		)
		if (options.windows !== undefined && scheduledSlices.length < options.windows) {
			throw new InferError(
				`Scheduled ${scheduledSlices.length} windows for seed ${seed}, fewer than required ${options.windows} windows.`,
				{
					code: 'FORMAT',
					context: { seed, required: options.windows, actual: scheduledSlices.length },
				},
			)
		}
		const lineageSlices =
			options.windows === undefined ? scheduledSlices : scheduledSlices.slice(0, options.windows)
		const feed = buildScratchFeedLines(
			lineageSlices,
			tokenizer,
			rung1.context,
			undefined,
			sliceFeedCache,
		)
		computeScratchMaxExposures(feed.tokens, trainShard.tokens)
		const feedText = `${feed.lines.join('\n')}\n`
		const feedFileName = `lineage-${seed}-feed.jsonl`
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
		if (
			seed === SCRATCH_SEEDS[0] &&
			options.expectedFirstDigest !== undefined &&
			manifestDigest !== options.expectedFirstDigest
		) {
			throw new InferError(
				`Resumed lineage-1 manifest digest ${manifestDigest} disagrees with on-disk ${options.expectedFirstDigest}.`,
				{ code: 'FORMAT' },
			)
		}
		const manifest: ScratchManifest = Object.freeze({
			digest: manifestDigest,
			...manifestPayload,
		})
		writeFileSync(join(outDir, feedFileName), feedText, 'utf8')
		writeJsonFile(join(outDir, `lineage-${seed}-manifest.json`), manifest)
		manifests.push(manifest)
	}
	writeJsonFile(join(outDir, 'manifests.json'), manifests)
	return Object.freeze(manifests)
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

	const manifests = await writeScratchLineageFeedsAndManifests({
		outDir,
		trainTexts,
		trainShard,
		trainReferenceTokens: trainTargetTokens,
		tokenizer,
		rung1,
	})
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
		manifests,
	})
}

function parseScratchTokenizerRecord(raw: unknown): ScratchTokenizer {
	if (
		!isRecord(raw) ||
		typeof raw['digest'] !== 'string' ||
		typeof raw['vocabulary'] !== 'number' ||
		typeof raw['words'] !== 'number' ||
		typeof raw['ratio'] !== 'number' ||
		!Array.isArray(raw['tiers']) ||
		!Array.isArray(raw['sources']) ||
		typeof raw['fidelity'] !== 'number'
	) {
		throw new InferError('Invalid tokenizer-record.json in Tier-1 directory.', { code: 'FORMAT' })
	}
	const rawTiers = raw['tiers']
	const rawSources = raw['sources']
	if (
		!rawTiers.every((item): item is number => typeof item === 'number') ||
		!rawSources.every((item): item is string => typeof item === 'string')
	) {
		throw new InferError('Invalid tiers or sources entries in tokenizer-record.json.', {
			code: 'FORMAT',
		})
	}
	return Object.freeze({
		digest: raw['digest'],
		vocabulary: raw['vocabulary'],
		words: raw['words'],
		ratio: raw['ratio'],
		tiers: Object.freeze([...rawTiers]),
		sources: Object.freeze([...rawSources]),
		fidelity: raw['fidelity'],
	})
}

function parseScratchShardList(raw: unknown): readonly ScratchShard[] {
	if (!Array.isArray(raw) || raw.length < 2) {
		throw new InferError('Invalid shards.json in Tier-1 directory.', { code: 'FORMAT' })
	}
	const parsed: ScratchShard[] = []
	for (const entry of raw) {
		if (
			!isRecord(entry) ||
			typeof entry['digest'] !== 'string' ||
			typeof entry['tier'] !== 'number' ||
			(entry['split'] !== 'train' && entry['split'] !== 'dev') ||
			typeof entry['tokens'] !== 'number' ||
			typeof entry['documents'] !== 'number' ||
			typeof entry['tokenizer'] !== 'string' ||
			!isRecord(entry['provenance']) ||
			typeof entry['provenance']['source'] !== 'string' ||
			typeof entry['provenance']['licence'] !== 'string' ||
			typeof entry['provenance']['generator'] !== 'string' ||
			typeof entry['provenance']['date'] !== 'string' ||
			typeof entry['provenance']['digest'] !== 'string'
		) {
			throw new InferError('Invalid shard entry in shards.json.', { code: 'FORMAT' })
		}
		const provenance: RowProvenance = Object.freeze({
			source: entry['provenance']['source'],
			licence: entry['provenance']['licence'],
			generator: entry['provenance']['generator'],
			date: entry['provenance']['date'],
			digest: entry['provenance']['digest'],
		})
		checkRowProvenance(provenance)
		parsed.push(
			Object.freeze({
				digest: entry['digest'],
				tier: entry['tier'],
				split: entry['split'],
				tokens: entry['tokens'],
				documents: entry['documents'],
				tokenizer: entry['tokenizer'],
				provenance,
			}),
		)
	}
	return Object.freeze(parsed)
}

/**
 * Collects completion token cap, split pair counts, and sorted subject keys from built Tier-1 shards and writes `tier1-meta.json` and `leakage.json`.
 *
 * @param dir - Directory containing built Tier-1 tokenizer and shard NDJSON files
 * @returns Built sidecar metadata and two-regime leakage summary
 */
export function refreshScratchTier1Meta(dir?: string): {
	readonly dir: string
	readonly maxCompletionTokens: number
	readonly trainPairs: number
	readonly devPairs: number
	readonly devSeenPairs: number
	readonly devUnseenPairs: number
	readonly trainSubjectKeys: readonly string[]
	readonly devSubjectKeys: readonly string[]
	readonly leakage: {
		readonly unseen: ScratchLeakageResult
		readonly seen: ScratchLeakageResult
	}
} {
	const outDir = resolve(dir ?? join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp', 'scratch-tier1'))
	const tokenizerJson = readRequiredTier1File(
		join(outDir, 'tokenizer.json'),
		'tokenizer.json',
	).trimEnd()
	const tokenizerConfigJson = readRequiredTier1File(
		join(outDir, 'tokenizer_config.json'),
		'tokenizer_config.json',
	).trimEnd()
	const tokenizer = createTokenizer(tokenizerToMetadata(tokenizerJson, tokenizerConfigJson))
	const trainEntries = readShardNdjsonEntries(join(outDir, 'train-shard.ndjson'))
	const devEntries = readShardNdjsonEntries(join(outDir, 'dev-shard.ndjson'))
	const completionState = { maxTokens: 0 }
	const trainSubjectKeys = new Set<string>()
	for (const text of trainEntries.texts) {
		const completionTokens = tokenizer.encode(splitScratchExamplePromptCompletion(text)[1]).length
		if (completionTokens > completionState.maxTokens) {
			completionState.maxTokens = completionTokens
		}
		const subjectKey = extractScratchSubjectKeyFromRenderedText(text)
		if (subjectKey !== undefined) {
			trainSubjectKeys.add(subjectKey)
		}
	}

	const devSeenTexts: string[] = []
	const devSeenDocuments: string[] = []
	const devUnseenTexts: string[] = []
	const devUnseenDocuments: string[] = []
	const devSubjectKeys = new Set<string>()
	for (let index = 0; index < devEntries.texts.length; index += 1) {
		const text = devEntries.texts[index]
		if (text === undefined) continue
		const completionTokens = tokenizer.encode(splitScratchExamplePromptCompletion(text)[1]).length
		if (completionTokens > completionState.maxTokens) {
			completionState.maxTokens = completionTokens
		}
		const subjectKey = extractScratchSubjectKeyFromRenderedText(text)
		if (subjectKey !== undefined) {
			devSubjectKeys.add(subjectKey)
		}
		const firstDoc = devEntries.documents[index * 2]
		const secondDoc = devEntries.documents[index * 2 + 1]
		if (index % 2 === 0) {
			devSeenTexts.push(text)
			if (firstDoc !== undefined) devSeenDocuments.push(firstDoc)
			if (secondDoc !== undefined) devSeenDocuments.push(secondDoc)
		} else {
			devUnseenTexts.push(text)
			if (firstDoc !== undefined) devUnseenDocuments.push(firstDoc)
			if (secondDoc !== undefined) devUnseenDocuments.push(secondDoc)
		}
	}

	const unseenLeakage = checkScratchShardLeakage(trainEntries.texts, devUnseenTexts, 'unseen', {
		trainDocuments: trainEntries.documents,
		targetDocuments: devUnseenDocuments,
	})
	const seenLeakage = checkScratchShardLeakage(trainEntries.texts, devSeenTexts, 'seen', {
		trainDocuments: trainEntries.documents,
		targetDocuments: devSeenDocuments,
	})

	const sortedTrainKeys = [...trainSubjectKeys].sort()
	const sortedDevKeys = [...devSubjectKeys].sort()
	const metaPayload = {
		maxCompletionTokens: completionState.maxTokens,
		trainPairs: trainEntries.texts.length,
		devPairs: devEntries.texts.length,
		devSeenPairs: devSeenTexts.length,
		devUnseenPairs: devUnseenTexts.length,
		trainSubjectKeys: sortedTrainKeys,
		devSubjectKeys: sortedDevKeys,
	}
	writeJsonFile(join(outDir, 'leakage.json'), { unseen: unseenLeakage, seen: seenLeakage })
	writeJsonFile(join(outDir, 'tier1-meta.json'), metaPayload)
	return Object.freeze({
		dir: outDir,
		...metaPayload,
		leakage: Object.freeze({ unseen: unseenLeakage, seen: seenLeakage }),
	})
}

/**
 * Resumes Tier-1 build from existing `train-shard.ndjson` and `dev-shard.ndjson` artifacts to write leakage audit, `tier1-meta.json`, and all 3 lineage manifests/feeds using the shared slice cache.
 *
 * @param dir - Directory containing built Tier-1 tokenizer and shard NDJSON files
 * @param options - Optional feed token ceiling and window count overrides
 * @returns Built tokenizer record, shard records, leakage summaries, and 3 lineage manifests
 */
export async function buildScratchTier1FeedsFromShards(
	dir?: string,
	options?: {
		readonly tokens?: number
		readonly windows?: number
	},
): Promise<{
	readonly dir: string
	readonly tokenizer: ScratchTokenizer
	readonly shards: readonly ScratchShard[]
	readonly leakage: {
		readonly unseen: ScratchLeakageResult
		readonly seen: ScratchLeakageResult
	}
	readonly manifests: readonly ScratchManifest[]
}> {
	const outDir = resolve(dir ?? join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp', 'scratch-tier1'))
	const rung1 = SCRATCH_RUNGS[0]
	if (rung1 === undefined) {
		throw new InferError('Missing rung 1 specification in SCRATCH_RUNGS.', { code: 'ARGUMENT' })
	}

	const tokenizerJson = readRequiredTier1File(
		join(outDir, 'tokenizer.json'),
		'tokenizer.json',
	).trimEnd()
	const tokenizerConfigJson = readRequiredTier1File(
		join(outDir, 'tokenizer_config.json'),
		'tokenizer_config.json',
	).trimEnd()
	const tokenizer = createTokenizer(tokenizerToMetadata(tokenizerJson, tokenizerConfigJson))
	const tokenizerRecord = parseScratchTokenizerRecord(
		parseJSON(
			readRequiredTier1File(join(outDir, 'tokenizer-record.json'), 'tokenizer-record.json'),
		),
	)
	const tokenizerDigest = await digestBytes(UTF8_ENCODER.encode(tokenizerJson))
	if (tokenizerRecord.digest !== tokenizerDigest) {
		throw new InferError('Tokenizer file digest disagrees with tokenizer-record.json.', {
			code: 'FORMAT',
		})
	}
	const shards = parseScratchShardList(
		parseJSON(readRequiredTier1File(join(outDir, 'shards.json'), 'shards.json')),
	)
	const trainShard = shards.find((entry) => entry.split === 'train')
	if (trainShard === undefined) {
		throw new InferError('Missing train shard entry in shards.json.', { code: 'FORMAT' })
	}

	const existingLineage1Path = join(outDir, 'lineage-1-manifest.json')
	const existingLineage1Parsed = existsSync(existingLineage1Path)
		? parseJSON(readFileSync(existingLineage1Path, 'utf8'))
		: undefined
	const existingLineage1Digest =
		isRecord(existingLineage1Parsed) && typeof existingLineage1Parsed['digest'] === 'string'
			? existingLineage1Parsed['digest']
			: undefined

	const trainEntries = readShardNdjsonEntries(join(outDir, 'train-shard.ndjson'))
	const { leakage } = refreshScratchTier1Meta(outDir)

	const manifests = await writeScratchLineageFeedsAndManifests({
		outDir,
		trainTexts: trainEntries.texts,
		trainShard,
		trainReferenceTokens: trainShard.tokens,
		tokenizer,
		rung1,
		...(existingLineage1Digest === undefined
			? {}
			: { expectedFirstDigest: existingLineage1Digest }),
		...(options?.tokens === undefined ? {} : { tokens: options.tokens }),
		...(options?.windows === undefined ? {} : { windows: options.windows }),
	})

	return Object.freeze({
		dir: outDir,
		tokenizer: tokenizerRecord,
		shards,
		leakage,
		manifests,
	})
}

function summarizeScratchTier1Meta(dirFlag: string | undefined): {
	readonly dir: string
	readonly maxCompletionTokens: number
	readonly trainPairs: number
	readonly devPairs: number
	readonly devSeenPairs: number
	readonly devUnseenPairs: number
	readonly trainSubjectKeys: number
	readonly devSubjectKeys: number
	readonly leakage: {
		readonly unseen: ScratchLeakageResult
		readonly seen: ScratchLeakageResult
	}
} {
	const refreshed = refreshScratchTier1Meta(dirFlag)
	return Object.freeze({
		dir: refreshed.dir,
		maxCompletionTokens: refreshed.maxCompletionTokens,
		trainPairs: refreshed.trainPairs,
		devPairs: refreshed.devPairs,
		devSeenPairs: refreshed.devSeenPairs,
		devUnseenPairs: refreshed.devUnseenPairs,
		trainSubjectKeys: refreshed.trainSubjectKeys.length,
		devSubjectKeys: refreshed.devSubjectKeys.length,
		leakage: refreshed.leakage,
	})
}

/**
 * Executes the `studies/scratch/dataset.ts` CLI entrypoint (`--mode time-100 | build-tier1 | build-tier1-feeds | refresh-meta`).
 *
 * @param args - Command-line arguments following the script path
 */
export async function executeScratchDatasetCommand(args: readonly string[]): Promise<void> {
	const mode = readScratchDatasetFlag(args, '--mode')
	if (
		mode !== 'time-100' &&
		mode !== 'build-tier1' &&
		mode !== 'build-tier1-feeds' &&
		mode !== 'refresh-meta'
	) {
		throw new InferError(
			`Missing or invalid --mode ${JSON.stringify(mode)}; pass --mode time-100, --mode build-tier1, --mode build-tier1-feeds, or --mode refresh-meta.`,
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
	const tokensFlag = parseOptionalScratchDatasetIntegerFlag(args, '--tokens', 1)
	const windowsFlag = parseOptionalScratchDatasetIntegerFlag(args, '--windows', 1)
	const feedOptions =
		tokensFlag === undefined && windowsFlag === undefined
			? undefined
			: {
					...(tokensFlag === undefined ? {} : { tokens: tokensFlag }),
					...(windowsFlag === undefined ? {} : { windows: windowsFlag }),
				}
	const payload =
		mode === 'time-100'
			? await probeScratchTier1Timing({ trainTokens, devTokens })
			: mode === 'refresh-meta'
				? summarizeScratchTier1Meta(dirFlag)
				: mode === 'build-tier1-feeds'
					? await buildScratchTier1FeedsFromShards(dirFlag, feedOptions)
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
