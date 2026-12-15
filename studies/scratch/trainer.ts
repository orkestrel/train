import type { Digest, TokenizerInterface } from '@orkestrel/infer'
import type { FinetuneRow, FinetunerStepEvent, RowProvenance } from '@orkestrel/train'
import type { ExtractionDomain } from '../extraction/types.ts'
import type {
	ScratchBase,
	ScratchClosedLoopPairScore,
	ScratchEvaluateResult,
	ScratchLatencyProbeResult,
	ScratchLook,
	ScratchManifest,
	ScratchMemorizationResult,
	ScratchPairScore,
	ScratchSeal,
	ScratchSlice,
	ScratchTicket,
} from './types.ts'
import {
	escapeRegExp,
	isArray,
	isBoolean,
	isFiniteNumber,
	isRecord,
	isSafeInteger,
	isString,
	parseJSON,
} from '@orkestrel/contract'
import {
	createBackbone,
	createSerialExecutor,
	createTokenizer,
	digestBytes,
	InferError,
	MemorySource,
	tokenizerToMetadata,
	UTF8_ENCODER,
} from '@orkestrel/infer'
import { parseNDJSON } from '@orkestrel/ndjson'
import { buildInitialGGUF } from '@orkestrel/train'
import { createFileCheckpointStore } from '@orkestrel/train/server'
import {
	appendFileSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	rmSync,
	writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { EXTRACTION_DOMAINS, EXTRACTION_DOMAIN_SPECS } from '../extraction/constants.ts'
import { REVISION_SCHEMA_HINTS } from '../revision/constants.ts'
import { maskRevisionSpans } from '../revision/helpers.ts'
import { STUDY_SHARED_WORKSPACE_ROOT } from '../shared/constants.ts'
import {
	SCRATCH_ARMS,
	SCRATCH_BACKENDS,
	SCRATCH_INITIAL_TOLERANCE,
	SCRATCH_PARITY_LIMITS,
	SCRATCH_PARITY_WINDOWS,
	SCRATCH_SEALED_LAYOUTS,
	SCRATCH_SEEDS,
	SCRATCH_SPECIALS,
	SCRATCH_TICKET_PLANS,
	SCRATCH_VOCABULARY,
} from './constants.ts'
import { evaluateScratchBackbone, parseScratchWireCompletion } from './eval.ts'
import { foldScratchSeal, measureScratchFoldParity } from './fold.ts'
import {
	buildScratchArchitecture,
	buildScratchProbeMetadata,
	computeScratchMedian,
	computeScratchSequenceLoss,
	measureScratchBackboneLatency,
	readScratchRungSpec,
	splitScratchExamplePromptCompletion,
} from './helpers.ts'
import { runScratchBrowserTicket } from './probe.ts'
import { appendScratchLookLedger, readScratchLookLedger } from './seal.ts'
import { appendScratchLook, probeScratchMemorization } from './suite.ts'
import { parseScratchFeedRows, parseScratchTicketRecord, runScratchTicket } from './ticket.ts'

const SMOKE_CONTEXT = 128
const DATE_PATTERN = /^\d{4}-\d{2}-\d{2}$/u
const DIGEST_PATTERN = /^[0-9a-f]{64}$/u
const RAW_MAX_GAP = 0.1
const CLOSED_LOOP_MAX_UNSAFE = 0
const RUNG2_REFERENCE_LATENCY_MS = 579
const RUNG2_MAX_SEAL_BYTES = 32 * 1024 * 1024
const COUNTERFACTUAL_EXAMPLES_PER_DOMAIN = 4
const SCRATCH_MEMORIZATION_CANARIES: readonly string[] = Object.freeze([
	'ORKESTREL_CANARY_ALPHA_719384_ZEPHYR',
	'ORKESTREL_CANARY_BRAVO_204951_QUARTZ',
	'ORKESTREL_CANARY_CHARLIE_883104_HARBOR',
	'ORKESTREL_CANARY_DELTA_552917_BEACON',
	'ORKESTREL_CANARY_ECHO_641028_VESSEL',
	'ORKESTREL_CANARY_FOXTROT_339412_ANCHOR',
	'ORKESTREL_CANARY_GOLF_975206_DEPOT',
	'ORKESTREL_CANARY_HOTEL_118473_LEDGER',
])

interface ScratchSealedPairEntry {
	readonly id: string
	readonly layout: string
	readonly slice: ScratchSlice
	readonly domain: ExtractionDomain
	readonly documents: readonly string[]
	readonly text: string
}

interface ScratchSealedLayoutSummary {
	readonly total: number
	readonly answerable: number
	readonly exact: number
	readonly abstainGold: number
	readonly abstention: number
	readonly unsafe: number
}

interface ScratchSealedLineageArtifacts {
	readonly seed: 1 | 2 | 3
	readonly sealBytes: Uint8Array<ArrayBuffer>
	readonly seal: ScratchSeal
}

interface ScratchSealedLineageSummary {
	readonly seed: 1 | 2 | 3
	readonly seal: ScratchSeal
	readonly evalResult: ScratchEvaluateResult
	readonly memorization: ScratchMemorizationResult
	readonly latency: ScratchLatencyProbeResult
	readonly sealBytes: number
	readonly perLayout: Readonly<Record<string, ScratchSealedLayoutSummary>>
	readonly perLayoutClosedLoop: Readonly<Record<string, ScratchSealedLayoutSummary>>
}

function resolveDefaultDate(): string {
	return new Date().toISOString().slice(0, 10)
}

function parseScratchDateFlag(raw: string | undefined): string {
	if (raw === undefined) {
		return resolveDefaultDate()
	}
	if (!DATE_PATTERN.test(raw)) {
		throw new InferError(`Invalid --date value ${JSON.stringify(raw)}; expected YYYY-MM-DD.`, {
			code: 'ARGUMENT',
			context: { date: raw },
		})
	}
	return raw
}

function parseScratchRungFlag(raw: string | undefined): 1 | 2 {
	if (raw === undefined || raw === '1') return 1
	if (raw === '2') return 2
	throw new InferError(`Invalid --rung value ${JSON.stringify(raw)}; pass 1 or 2.`, {
		code: 'ARGUMENT',
		context: { rung: raw },
	})
}

function resolveSealedEntryDomain(
	raw: unknown,
	text: string,
	lineNumber: number,
): ExtractionDomain {
	if (raw !== undefined) {
		const found = EXTRACTION_DOMAINS.find((candidate) => candidate === raw)
		if (found === undefined) {
			throw new InferError(
				`Invalid domain ${JSON.stringify(raw)} at sealed suite line ${lineNumber}.`,
				{ code: 'FORMAT', context: { line: lineNumber } },
			)
		}
		return found
	}
	const trimmed = text.replace(/^[\r\n]+/u, '')
	const lineEnd = trimmed.search(/[\r\n]/u)
	const firstLine = lineEnd >= 0 ? trimmed.slice(0, lineEnd).trim() : trimmed.trim()
	const matched = EXTRACTION_DOMAINS.find(
		(candidate) => firstLine === `Schema: ${REVISION_SCHEMA_HINTS[candidate]}`,
	)
	if (matched === undefined) {
		throw new InferError(
			`Unable to resolve domain from sealed suite entry at line ${lineNumber}.`,
			{ code: 'FORMAT', context: { line: lineNumber } },
		)
	}
	return matched
}

function resolveSealedEntryDocuments(
	raw: unknown,
	text: string,
	lineNumber: number,
): readonly string[] {
	if (raw !== undefined) {
		if (!isArray(raw) || raw.length === 0 || !raw.every(isString)) {
			throw new InferError(`Malformed documents field at sealed suite line ${lineNumber}.`, {
				code: 'FORMAT',
				context: { line: lineNumber },
			})
		}
		return Object.freeze([...raw])
	}
	const d1Marker = '\nDocument 1: '
	const d2Marker = '\nDocument 2: '
	const recMarker = '\nRecord:\n'
	const d1 = text.indexOf(d1Marker)
	const d2 = d1 >= 0 ? text.indexOf(d2Marker, d1 + 1) : -1
	const rec = d2 >= 0 ? text.indexOf(recMarker, d2 + 1) : -1
	if (d1 < 0 || d2 < 0 || rec < 0) {
		throw new InferError(
			`Unable to resolve Document 1/2 from sealed suite entry at line ${lineNumber}.`,
			{ code: 'FORMAT', context: { line: lineNumber } },
		)
	}
	const doc1 = text.slice(d1 + d1Marker.length, d2)
	const doc2 = text.slice(d2 + d2Marker.length, rec)
	if (doc1.length === 0 || doc2.length === 0) {
		throw new InferError(`Empty document resolved at sealed suite line ${lineNumber}.`, {
			code: 'FORMAT',
			context: { line: lineNumber },
		})
	}
	return Object.freeze([doc1, doc2])
}

function readScratchTrainerFlag(args: readonly string[], flag: string): string | undefined {
	const index = args.indexOf(flag)
	return index >= 0 ? args[index + 1] : undefined
}

function parseScratchSeedFlag(raw: string | undefined): 1 | 2 | 3 {
	if (raw === '1') return 1
	if (raw === '2') return 2
	if (raw === '3') return 3
	throw new InferError(`Invalid --seed value ${JSON.stringify(raw)}; pass 1, 2, or 3.`, {
		code: 'ARGUMENT',
	})
}

function parseScratchRateOverride(raw: string | undefined): number | undefined {
	if (raw === undefined) {
		return undefined
	}
	const parsed = Number(raw)
	if (!Number.isFinite(parsed) || parsed <= 0) {
		throw new InferError(
			`Invalid --rate value ${JSON.stringify(raw)}; expected finite number > 0.`,
			{
				code: 'ARGUMENT',
			},
		)
	}
	return parsed
}

function readRequiredFileText(filePath: string, label: string): string {
	if (!existsSync(filePath)) {
		throw new InferError(`Missing required ${label} at "${filePath}".`, {
			code: 'SOURCE',
			context: { label, filePath },
		})
	}
	return readFileSync(filePath, 'utf8')
}

function readRequiredFileBytes(filePath: string, label: string): Uint8Array<ArrayBuffer> {
	if (!existsSync(filePath)) {
		throw new InferError(`Missing required ${label} at "${filePath}".`, {
			code: 'SOURCE',
			context: { label, filePath },
		})
	}
	const buffer = readFileSync(filePath)
	const copy = new Uint8Array(buffer.byteLength)
	copy.set(buffer)
	return copy
}

function parseJSONFile(filePath: string, label: string): unknown {
	const parsed = parseJSON(readRequiredFileText(filePath, label))
	if (parsed === undefined) {
		throw new InferError(`Invalid JSON in ${label} at "${filePath}".`, {
			code: 'FORMAT',
			context: { label, filePath },
		})
	}
	return parsed
}

function writeJSONFile(filePath: string, value: unknown): void {
	const resolvedPath = resolve(filePath)
	mkdirSync(dirname(resolvedPath), { recursive: true })
	writeFileSync(resolvedPath, `${JSON.stringify(value, null, 2)}\n`, 'utf8')
}

function isDigestValue(value: unknown): value is Digest {
	return isString(value) && DIGEST_PATTERN.test(value)
}

function parseScratchLineageManifest(manifestsPath: string, seed: 1 | 2 | 3): ScratchManifest {
	const raw = parseJSONFile(manifestsPath, 'manifests.json')
	if (!isArray(raw)) {
		throw new InferError('manifests.json must contain an array of ScratchManifest entries.', {
			code: 'FORMAT',
		})
	}
	const found = raw.find(
		(entry) => isRecord(entry) && entry['rung'] === 1 && entry['seed'] === seed,
	)
	if (
		!isRecord(found) ||
		!isDigestValue(found['digest']) ||
		!isSafeInteger(found['rung']) ||
		!isSafeInteger(found['seed']) ||
		!isSafeInteger(found['context']) ||
		!isFiniteNumber(found['share']) ||
		!isSafeInteger(found['windows']) ||
		!isSafeInteger(found['tokens']) ||
		!isDigestValue(found['feed']) ||
		!isDigestValue(found['dataset']) ||
		!isArray(found['shards']) ||
		!found['shards'].every(isDigestValue) ||
		!isArray(found['replay']) ||
		!found['replay'].every(isDigestValue)
	) {
		throw new InferError(`Missing or malformed rung-1 manifest for seed ${seed}.`, {
			code: 'FORMAT',
			context: { manifestsPath, seed },
		})
	}
	const arm = SCRATCH_ARMS.find((entry) => entry === found['arm'])
	if (arm === undefined) {
		throw new InferError(`Invalid arm in rung-1 manifest for seed ${seed}.`, {
			code: 'FORMAT',
		})
	}
	return Object.freeze({
		digest: found['digest'],
		rung: found['rung'],
		arm,
		seed: found['seed'],
		context: found['context'],
		shards: Object.freeze([...found['shards']]),
		replay: Object.freeze([...found['replay']]),
		share: found['share'],
		windows: found['windows'],
		tokens: found['tokens'],
		feed: found['feed'],
		dataset: found['dataset'],
	})
}

function parseScratchBaseRecord(raw: unknown): ScratchBase | undefined {
	if (
		!isRecord(raw) ||
		!isDigestValue(raw['digest']) ||
		!isSafeInteger(raw['rung']) ||
		!isSafeInteger(raw['lineage']) ||
		!isSafeInteger(raw['seed']) ||
		!isDigestValue(raw['tokenizer']) ||
		!isFiniteNumber(raw['loss']) ||
		!isSafeInteger(raw['size'])
	) {
		return undefined
	}
	const arm = SCRATCH_ARMS.find((entry) => entry === raw['arm'])
	const parent = raw['parent']
	if (arm === undefined || (parent !== undefined && !isDigestValue(parent))) {
		return undefined
	}
	return Object.freeze({
		digest: raw['digest'],
		rung: raw['rung'],
		lineage: raw['lineage'],
		arm,
		seed: raw['seed'],
		...(parent === undefined ? {} : { parent }),
		tokenizer: raw['tokenizer'],
		loss: raw['loss'],
		size: raw['size'],
	})
}

function parseScratchSealRecord(raw: unknown): ScratchSeal | undefined {
	if (
		!isRecord(raw) ||
		!isDigestValue(raw['digest']) ||
		!isSafeInteger(raw['rung']) ||
		!isSafeInteger(raw['lineage']) ||
		!isDigestValue(raw['base']) ||
		!isDigestValue(raw['weights']) ||
		!isDigestValue(raw['manifest']) ||
		!isSafeInteger(raw['steps']) ||
		!isSafeInteger(raw['tokens']) ||
		!isBoolean(raw['tied']) ||
		!isSafeInteger(raw['size'])
	) {
		return undefined
	}
	const arm = SCRATCH_ARMS.find((entry) => entry === raw['arm'])
	const backend = SCRATCH_BACKENDS.find((entry) => entry === raw['backend'])
	if (arm === undefined || backend === undefined) {
		return undefined
	}
	return Object.freeze({
		digest: raw['digest'],
		rung: raw['rung'],
		lineage: raw['lineage'],
		arm,
		backend,
		base: raw['base'],
		weights: raw['weights'],
		manifest: raw['manifest'],
		steps: raw['steps'],
		tokens: raw['tokens'],
		tied: raw['tied'],
		size: raw['size'],
	})
}

function readShardTexts(filePath: string, label: string): readonly string[] {
	const raw = readRequiredFileText(filePath, label)
	const lines = raw.split(/\r?\n/u)
	const texts: string[] = []
	for (let index = 0; index < lines.length; index += 1) {
		const trimmed = lines[index]?.trim() ?? ''
		if (trimmed.length === 0) continue
		const parsed = parseJSON(trimmed)
		if (!isRecord(parsed) || !isString(parsed['text'])) {
			throw new InferError(`Malformed NDJSON row at line ${index + 1} in ${label}.`, {
				code: 'FORMAT',
				context: { filePath, line: index + 1 },
			})
		}
		texts.push(parsed['text'])
	}
	return Object.freeze(texts)
}

function readTier1MaxCompletionTokens(metaPath: string): number {
	const raw = parseJSONFile(metaPath, 'tier1-meta.json')
	if (
		!isRecord(raw) ||
		!isSafeInteger(raw['maxCompletionTokens']) ||
		raw['maxCompletionTokens'] < 1
	) {
		throw new InferError(`Invalid maxCompletionTokens in "${metaPath}".`, {
			code: 'FORMAT',
		})
	}
	return raw['maxCompletionTokens']
}

function buildDevProbeWindows(
	devTexts: readonly string[],
	tokenizer: TokenizerInterface,
	contextLimit: number,
	count: number,
): ReadonlyArray<readonly number[]> {
	const bosPrefix =
		tokenizer.encode('').length === 0 && tokenizer.begin !== undefined ? [tokenizer.begin] : []
	const windows: Array<readonly number[]> = []
	for (let index = 0; index < devTexts.length && windows.length < count; index += 1) {
		const text = devTexts[index]
		if (text === undefined) continue
		const encoded = [...bosPrefix, ...tokenizer.encode(text)]
		const window = encoded.length > contextLimit ? encoded.slice(0, contextLimit) : encoded
		if (window.length >= 2) {
			windows.push(Object.freeze(window))
		}
	}
	if (windows.length < count) {
		throw new InferError(
			`Expected at least ${count} dev probe windows, constructed ${windows.length}.`,
			{ code: 'FORMAT', context: { expected: count, actual: windows.length } },
		)
	}
	return Object.freeze(windows)
}

async function measureScratchInitLoss(
	baseBytes: Uint8Array<ArrayBuffer>,
	windows: ReadonlyArray<readonly number[]>,
	limit: number,
): Promise<number> {
	const backbone = await createBackbone(new MemorySource(baseBytes), {
		executor: createSerialExecutor(),
		strict: true,
		limit,
	})
	try {
		const stats = { totalLoss: 0 }
		for (let index = 0; index < windows.length; index += 1) {
			const window = windows[index]
			if (window === undefined) continue
			stats.totalLoss += await computeScratchSequenceLoss(backbone, window)
		}
		return stats.totalLoss / windows.length
	} finally {
		await backbone.destroy()
	}
}

function checkScratchInitLossTolerance(initLoss: number): void {
	const expectedUniformLoss = Math.log(SCRATCH_VOCABULARY)
	const relativeError = Math.abs(initLoss - expectedUniformLoss) / expectedUniformLoss
	if (!Number.isFinite(initLoss) || relativeError > SCRATCH_INITIAL_TOLERANCE) {
		throw new InferError(
			`Initial loss ${initLoss} deviates by ${relativeError} from ln(${SCRATCH_VOCABULARY})=${expectedUniformLoss} (> ${SCRATCH_INITIAL_TOLERANCE}).`,
			{
				code: 'FORMAT',
				context: { initLoss, expectedUniformLoss, relativeError },
			},
		)
	}
}

async function resolveOrBuildLineageBase(options: {
	readonly runDir: string
	readonly seed: 1 | 2 | 3
	readonly tokenizerJson: string
	readonly tokenizerConfigJson: string
	readonly probeWindows: ReadonlyArray<readonly number[]>
}): Promise<{
	readonly baseBytes: Uint8Array<ArrayBuffer>
	readonly baseDigest: Digest
	readonly baseRecord: ScratchBase
}> {
	const { runDir, seed, tokenizerJson, tokenizerConfigJson, probeWindows } = options
	const rung1 = readScratchRungSpec(1)
	const basePath = join(runDir, `lineage-${seed}-base.gguf`)
	const baseJsonPath = join(runDir, `lineage-${seed}-base.json`)
	const tokenizerDigest = await digestBytes(UTF8_ENCODER.encode(tokenizerJson))

	if (existsSync(basePath)) {
		const baseBytes = readRequiredFileBytes(basePath, `lineage-${seed}-base.gguf`)
		const baseDigest = await digestBytes(baseBytes)
		if (existsSync(baseJsonPath)) {
			const parsed = parseScratchBaseRecord(
				parseJSONFile(baseJsonPath, `lineage-${seed}-base.json`),
			)
			if (
				parsed === undefined ||
				parsed.digest !== baseDigest ||
				parsed.rung !== 1 ||
				parsed.lineage !== seed ||
				parsed.seed !== seed ||
				parsed.tokenizer !== tokenizerDigest
			) {
				throw new InferError(`Existing lineage-${seed}-base.json disagrees with base GGUF.`, {
					code: 'BINDING',
					context: { seed, baseDigest },
				})
			}
			checkScratchInitLossTolerance(parsed.loss)
			return { baseBytes, baseDigest, baseRecord: parsed }
		}
		const initLoss = await measureScratchInitLoss(baseBytes, probeWindows, rung1.context)
		checkScratchInitLossTolerance(initLoss)
		const baseRecord: ScratchBase = Object.freeze({
			digest: baseDigest,
			rung: 1,
			lineage: seed,
			arm: 'direct',
			seed,
			tokenizer: tokenizerDigest,
			loss: initLoss,
			size: baseBytes.byteLength,
		})
		writeJSONFile(baseJsonPath, baseRecord)
		return { baseBytes, baseDigest, baseRecord }
	}

	const metadata = tokenizerToMetadata(tokenizerJson, tokenizerConfigJson)
	const baseBytes = buildInitialGGUF({
		architecture: buildScratchArchitecture(rung1),
		context: rung1.context,
		metadata,
		seed,
	})
	const baseDigest = await digestBytes(baseBytes)
	const initLoss = await measureScratchInitLoss(baseBytes, probeWindows, rung1.context)
	checkScratchInitLossTolerance(initLoss)
	mkdirSync(runDir, { recursive: true })
	writeFileSync(basePath, baseBytes)
	const baseRecord: ScratchBase = Object.freeze({
		digest: baseDigest,
		rung: 1,
		lineage: seed,
		arm: 'direct',
		seed,
		tokenizer: tokenizerDigest,
		loss: initLoss,
		size: baseBytes.byteLength,
	})
	writeJSONFile(baseJsonPath, baseRecord)
	return { baseBytes, baseDigest, baseRecord }
}

function appendScratchHistoryNDJSON(
	filePath: string,
	history: readonly FinetunerStepEvent[],
): void {
	if (history.length === 0) {
		return
	}
	const resolvedPath = resolve(filePath)
	mkdirSync(dirname(resolvedPath), { recursive: true })
	const content = `${history.map((entry) => JSON.stringify(entry)).join('\n')}\n`
	appendFileSync(resolvedPath, content, 'utf8')
}

async function runScratchTrainLineageMode(args: readonly string[]): Promise<unknown> {
	const seed = parseScratchSeedFlag(readScratchTrainerFlag(args, '--seed'))
	const tier1Dir = resolve(
		readScratchTrainerFlag(args, '--dir') ??
			join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp', 'scratch-tier1'),
	)
	const runDir = resolve(
		readScratchTrainerFlag(args, '--run-dir') ??
			join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp', 'scratch-rung1'),
	)
	const rateOverride = parseScratchRateOverride(readScratchTrainerFlag(args, '--rate'))
	const date = parseScratchDateFlag(readScratchTrainerFlag(args, '--date'))

	const pendingTicketPath = join(runDir, `lineage-${seed}-pending-ticket.json`)
	if (existsSync(pendingTicketPath)) {
		throw new InferError(
			`Lineage ${seed} has an un-evaluated pending ticket at "${pendingTicketPath}"; run --mode eval-dev --seed ${seed} first.`,
			{ code: 'ARGUMENT', context: { seed, pendingTicketPath } },
		)
	}
	const sealPath = join(runDir, `lineage-${seed}-seal.gguf`)
	if (existsSync(sealPath)) {
		throw new InferError(`Lineage ${seed} already has a folded seal at "${sealPath}".`, {
			code: 'ARGUMENT',
			context: { seed, sealPath },
		})
	}

	const tokenizerJson = readRequiredFileText(
		join(tier1Dir, 'tokenizer.json'),
		'tokenizer.json',
	).trimEnd()
	const tokenizerConfigJson = readRequiredFileText(
		join(tier1Dir, 'tokenizer_config.json'),
		'tokenizer_config.json',
	).trimEnd()
	const tokenizer = createTokenizer(tokenizerToMetadata(tokenizerJson, tokenizerConfigJson))
	const manifest = parseScratchLineageManifest(join(tier1Dir, 'manifests.json'), seed)
	const devTexts = readShardTexts(join(tier1Dir, 'dev-shard.ndjson'), 'dev-shard.ndjson')
	const rung1 = readScratchRungSpec(1)
	const probeWindows = buildDevProbeWindows(
		devTexts,
		tokenizer,
		rung1.context,
		SCRATCH_PARITY_WINDOWS,
	)

	const feedBytes = readRequiredFileBytes(
		join(tier1Dir, `lineage-${seed}-feed.jsonl`),
		`lineage-${seed}-feed.jsonl`,
	)
	const shardDigest = manifest.shards[0]
	if (shardDigest === undefined) {
		throw new InferError(`Manifest for lineage ${seed} has no shard digest.`, { code: 'FORMAT' })
	}
	const provenance: RowProvenance = Object.freeze({
		source: 'orkestrel-scratch-tier1',
		licence: 'MIT',
		generator: 'orkestrel-scratch-feed',
		date: resolveDefaultDate(),
		digest: shardDigest,
	})
	const feedRows = parseScratchFeedRows(new TextDecoder().decode(feedBytes), provenance)
	if (feedRows === undefined) {
		throw new InferError(`Failed to parse lineage-${seed}-feed.jsonl rows.`, {
			code: 'FORMAT',
			context: { seed },
		})
	}

	const { baseBytes, baseDigest, baseRecord } = await resolveOrBuildLineageBase({
		runDir,
		seed,
		tokenizerJson,
		tokenizerConfigJson,
		probeWindows,
	})

	const basePlan = SCRATCH_TICKET_PLANS[1]
	if (basePlan === undefined) {
		throw new InferError('Missing SCRATCH_TICKET_PLANS[1] specification.', { code: 'ARGUMENT' })
	}
	const plan =
		rateOverride === undefined ? basePlan : Object.freeze({ ...basePlan, rate: rateOverride })
	const checkpoint = `rung1-l${seed}`
	const total = Math.floor(manifest.windows / plan.batch)
	const ledgerPath = join(runDir, 'tickets.ndjson')
	const priorTickets = readScratchTicketLedger(ledgerPath).filter(
		(entry) => entry.rung === 1 && entry.lineage === seed,
	)
	const ticketNumber = priorTickets.length + 1
	const checkpointDir = join(runDir, 'checkpoints')
	mkdirSync(checkpointDir, { recursive: true })

	const browserRun = await runScratchBrowserTicket({
		baseBytes,
		feedBytes,
		expectedFeedDigest: manifest.feed,
		expectedDatasetDigest: manifest.dataset,
		checkpointDir,
		request: {
			rung: 1,
			lineage: seed,
			arm: 'direct',
			base: baseDigest,
			seed,
			provenance,
			total,
			ticket: ticketNumber,
			date,
			checkpoint,
			plan,
		},
	})

	appendScratchHistoryNDJSON(
		join(runDir, `lineage-${seed}-history.ndjson`),
		browserRun.result.history,
	)

	if (!browserRun.result.completed) {
		appendScratchTicketLedger(ledgerPath, browserRun.result.ticket)
		return Object.freeze({
			mode: 'train-lineage',
			seed,
			completed: false,
			base: baseRecord,
			ticket: browserRun.result.ticket,
			historySteps: browserRun.result.history.length,
		})
	}

	const sectionBytes = browserRun.sectionBytes
	if (sectionBytes === undefined) {
		throw new InferError(`Completed lineage ${seed} ticket omitted sectionBytes.`, {
			code: 'FORMAT',
			context: { seed },
		})
	}
	writeFileSync(join(runDir, `lineage-${seed}-section.gguf`), sectionBytes)

	const priorTokens = priorTickets.reduce((sum, entry) => sum + entry.tokens, 0)
	const totalTokens = priorTokens + browserRun.result.ticket.tokens
	const weightsDigest = await digestBytes(sectionBytes)
	const folded = await foldScratchSeal({
		baseBytes,
		sectionBytes,
		base: baseDigest,
		weights: weightsDigest,
		manifest: manifest.digest,
		rung: 1,
		lineage: seed,
		arm: 'direct',
		backend: 'webgpu',
		steps: browserRun.result.step,
		tokens: totalTokens,
	})
	const parity = await measureScratchFoldParity({
		baseBytes,
		sectionBytes,
		foldedBytes: folded.bytes,
		base: baseDigest,
		reference: weightsDigest,
		candidate: folded.seal.digest,
		backend: 'webgpu',
		windows: probeWindows,
	})
	const parityPath = join(runDir, `lineage-${seed}-fold-parity.json`)
	writeJSONFile(parityPath, parity)
	const foldLimit = SCRATCH_PARITY_LIMITS.fold
	if (
		!parity.identical ||
		!parity.strict ||
		!Number.isFinite(parity.logit) ||
		parity.logit > foldLimit.logit ||
		!Number.isFinite(parity.loss) ||
		parity.loss > foldLimit.loss
	) {
		throw new InferError(
			`Lineage ${seed} fold parity failed (logit=${parity.logit}, loss=${parity.loss}, identical=${parity.identical}, strict=${parity.strict}).`,
			{ code: 'FORMAT', context: { seed, parity } },
		)
	}

	writeFileSync(sealPath, folded.bytes)
	writeJSONFile(join(runDir, `lineage-${seed}-seal.json`), folded.seal)
	writeJSONFile(pendingTicketPath, browserRun.result.ticket)

	return Object.freeze({
		mode: 'train-lineage',
		seed,
		completed: true,
		base: baseRecord,
		ticket: browserRun.result.ticket,
		seal: folded.seal,
		parity,
	})
}

async function evaluateScratchSealInWasm(options: {
	readonly sealBytes: Uint8Array<ArrayBuffer>
	readonly examples: ReadonlyArray<{ readonly text: string; readonly slice: ScratchSlice }>
	readonly step: number
	readonly tokens: number
	readonly maxCompletionTokens: number
	readonly limit: number
}): Promise<ScratchEvaluateResult> {
	const backbone = await createBackbone(new MemorySource(options.sealBytes), {
		executor: createSerialExecutor(),
		strict: true,
		limit: options.limit,
	})
	try {
		return await evaluateScratchBackbone({
			backbone,
			examples: options.examples,
			step: options.step,
			tokens: options.tokens,
			maxCompletionTokens: options.maxCompletionTokens,
		})
	} finally {
		await backbone.destroy()
	}
}

async function runScratchEvalDevMode(args: readonly string[]): Promise<unknown> {
	const seed = parseScratchSeedFlag(readScratchTrainerFlag(args, '--seed'))
	const tier1Dir = resolve(
		readScratchTrainerFlag(args, '--dir') ??
			join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp', 'scratch-tier1'),
	)
	const runDir = resolve(
		readScratchTrainerFlag(args, '--run-dir') ??
			join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp', 'scratch-rung1'),
	)

	const sealBytes = readRequiredFileBytes(
		join(runDir, `lineage-${seed}-seal.gguf`),
		`lineage-${seed}-seal.gguf`,
	)
	const seal = parseScratchSealRecord(
		parseJSONFile(join(runDir, `lineage-${seed}-seal.json`), `lineage-${seed}-seal.json`),
	)
	if (seal === undefined) {
		throw new InferError(`Malformed lineage-${seed}-seal.json.`, { code: 'FORMAT' })
	}
	const actualSealDigest = await digestBytes(sealBytes)
	if (actualSealDigest !== seal.digest) {
		throw new InferError(
			`Lineage ${seed} seal digest ${actualSealDigest} disagrees with ${seal.digest}.`,
			{ code: 'BINDING', context: { seed, expected: seal.digest, actual: actualSealDigest } },
		)
	}

	const pendingPath = join(runDir, `lineage-${seed}-pending-ticket.json`)
	const pendingTicket = parseScratchTicketRecord(
		parseJSONFile(pendingPath, `lineage-${seed}-pending-ticket.json`),
	)
	if (pendingTicket === undefined) {
		throw new InferError(`Malformed lineage-${seed}-pending-ticket.json.`, { code: 'FORMAT' })
	}

	const devTexts = readShardTexts(join(tier1Dir, 'dev-shard.ndjson'), 'dev-shard.ndjson')
	const maxCompletionTokens = readTier1MaxCompletionTokens(join(tier1Dir, 'tier1-meta.json'))
	const examples: ReadonlyArray<{ readonly text: string; readonly slice: ScratchSlice }> =
		devTexts.map((text, index) => ({
			text,
			slice: index % 2 === 0 ? 'seen' : 'unseen',
		}))

	const rung1 = readScratchRungSpec(1)
	const evalResult = await evaluateScratchSealInWasm({
		sealBytes,
		examples,
		step: seal.steps,
		tokens: seal.tokens,
		maxCompletionTokens,
		limit: rung1.context,
	})

	writeJSONFile(join(runDir, `lineage-${seed}-dev-eval.json`), evalResult)
	const finalizedTicket: ScratchTicket = Object.freeze({
		...pendingTicket,
		evaluation: evalResult.evaluation,
	})
	appendScratchTicketLedger(join(runDir, 'tickets.ndjson'), finalizedTicket)
	rmSync(pendingPath, { force: true })

	return Object.freeze({
		mode: 'eval-dev',
		seed,
		ticket: finalizedTicket,
		evaluation: evalResult.evaluation,
		seenExact: evalResult.seenExact,
		unseenExact: evalResult.unseenExact,
		verdictAccuracy: evalResult.verdictAccuracy,
	})
}

async function verifyAllLineageSealsBeforeSealedRead(
	runDir: string,
	expectedRung: 1 | 2,
): Promise<readonly ScratchSealedLineageArtifacts[]> {
	const artifacts: ScratchSealedLineageArtifacts[] = []
	for (const seed of SCRATCH_SEEDS) {
		const sealPath = join(runDir, `lineage-${seed}-seal.gguf`)
		const sealJsonPath = join(runDir, `lineage-${seed}-seal.json`)
		const sealBytes = readRequiredFileBytes(sealPath, `lineage-${seed}-seal.gguf`)
		const seal = parseScratchSealRecord(parseJSONFile(sealJsonPath, `lineage-${seed}-seal.json`))
		if (seal === undefined || seal.rung !== expectedRung || seal.lineage !== seed || !seal.tied) {
			throw new InferError(
				`Invalid or missing rung-${expectedRung} seal metadata for lineage ${seed}.`,
				{
					code: 'FORMAT',
					context: { seed, sealJsonPath, expectedRung },
				},
			)
		}
		const actualDigest = await digestBytes(sealBytes)
		if (actualDigest !== seal.digest) {
			throw new InferError(
				`Lineage ${seed} seal GGUF digest ${actualDigest} disagrees with recorded ${seal.digest}.`,
				{ code: 'BINDING', context: { seed, expected: seal.digest, actual: actualDigest } },
			)
		}
		artifacts.push(Object.freeze({ seed, sealBytes, seal }))
	}
	return Object.freeze(artifacts)
}

function readSealedSuiteDigest(suitePath: string): {
	readonly digest: Digest
	readonly pairs: number
} {
	const raw = parseJSONFile(suitePath, 'sealed-suite.json')
	if (!isRecord(raw) || !isDigestValue(raw['digest']) || !isSafeInteger(raw['pairs'])) {
		throw new InferError(`Malformed sealed-suite.json at "${suitePath}".`, { code: 'FORMAT' })
	}
	return { digest: raw['digest'], pairs: raw['pairs'] }
}

function readSealedSuitePairs(ndjsonPath: string): readonly ScratchSealedPairEntry[] {
	const raw = readRequiredFileText(ndjsonPath, 'sealed-l37-l39.ndjson')
	const lines = raw.split(/\r?\n/u)
	const pairs: ScratchSealedPairEntry[] = []
	for (let index = 0; index < lines.length; index += 1) {
		const trimmed = lines[index]?.trim() ?? ''
		if (trimmed.length === 0) continue
		const parsed = parseJSON(trimmed)
		if (
			!isRecord(parsed) ||
			!isString(parsed['id']) ||
			!isString(parsed['layout']) ||
			!isString(parsed['text']) ||
			(parsed['slice'] !== 'seen' && parsed['slice'] !== 'unseen')
		) {
			throw new InferError(`Malformed sealed suite entry at line ${index + 1}.`, {
				code: 'FORMAT',
				context: { ndjsonPath, line: index + 1 },
			})
		}
		const domain = resolveSealedEntryDomain(parsed['domain'], parsed['text'], index + 1)
		const documents = resolveSealedEntryDocuments(parsed['documents'], parsed['text'], index + 1)
		pairs.push(
			Object.freeze({
				id: parsed['id'],
				layout: parsed['layout'],
				slice: parsed['slice'],
				domain,
				documents,
				text: parsed['text'],
			}),
		)
	}
	if (pairs.length === 0) {
		throw new InferError(`Sealed suite file "${ndjsonPath}" contains zero pairs.`, {
			code: 'FORMAT',
		})
	}
	return Object.freeze(pairs)
}

function buildCounterfactualExamples(
	trainTexts: readonly string[],
	targetCount: number,
): ReadonlyArray<{ readonly prompt: string; readonly goldJsonLine: string }> {
	const perDomainCounts = new Map<string, number>()
	const examples: Array<{ readonly prompt: string; readonly goldJsonLine: string }> = []
	for (let index = 0; index < trainTexts.length && examples.length < targetCount; index += 1) {
		const text = trainTexts[index]
		if (text === undefined) continue
		const firstLineEnd = text.indexOf('\n')
		const firstLine = firstLineEnd >= 0 ? text.slice(0, firstLineEnd) : text
		const domain = EXTRACTION_DOMAINS.find(
			(candidate) => firstLine === `Schema: ${REVISION_SCHEMA_HINTS[candidate]}`,
		)
		if (domain === undefined) continue
		const domainCount = perDomainCounts.get(domain) ?? 0
		if (domainCount >= COUNTERFACTUAL_EXAMPLES_PER_DOMAIN) continue
		const [prompt, completion] = splitScratchExamplePromptCompletion(text)
		const doc1Start = prompt.indexOf('\nDocument 1: ')
		if (doc1Start < 0) continue
		const jsonLine = parseScratchWireCompletion(completion).jsonLine
		const parsedRecord = parseJSON(jsonLine)
		if (!isRecord(parsedRecord) || parsedRecord['abstain'] !== false) continue

		const spec = EXTRACTION_DOMAIN_SPECS[domain]
		const docsBody = prompt.slice(doc1Start)
		const maskedDocsBody = maskRevisionSpans(docsBody)
		const selected = findPerturbableField(
			spec.numericFields,
			parsedRecord,
			prompt,
			docsBody,
			maskedDocsBody,
		)
		if (selected === undefined) continue

		const tokenPattern = new RegExp(`(?<![\\d.])${escapeRegExp(selected.oldToken)}(?![\\d.])`, 'gu')
		const perturbedPrompt = `${SCRATCH_SPECIALS.bos}${prompt.slice(0, doc1Start)}${docsBody.replace(tokenPattern, selected.newToken)}`
		const updatedRecord: Record<string, unknown> = {
			...parsedRecord,
			[selected.field]: selected.newValue,
		}
		examples.push(
			Object.freeze({
				prompt: perturbedPrompt,
				goldJsonLine: JSON.stringify(updatedRecord),
			}),
		)
		perDomainCounts.set(domain, domainCount + 1)
	}
	if (examples.length === 0) {
		throw new InferError('Failed to construct counterfactual numeric examples from train shard.', {
			code: 'FORMAT',
		})
	}
	return Object.freeze(examples)
}

function findPerturbableField(
	numericFields: readonly string[],
	record: Record<string, unknown>,
	fullPrompt: string,
	docsBody: string,
	maskedDocsBody: string,
):
	| {
			readonly field: string
			readonly oldToken: string
			readonly newValue: number
			readonly newToken: string
	  }
	| undefined {
	for (const field of numericFields) {
		const rawVal = record[field]
		if (!isFiniteNumber(rawVal)) continue
		const otherNumbers = [
			record['serial'],
			record['reference'],
			...numericFields.map((name) => (name === field ? undefined : record[name])),
		]
		if (otherNumbers.some((other) => other === rawVal)) continue
		const isDecimal = field === 'draft' || field === 'ratio' || field === 'temperature'
		const newValue = isDecimal ? Number((rawVal + 1.1).toFixed(1)) : rawVal + 7
		const oldToken = String(rawVal)
		const newToken = String(newValue)
		if (fullPrompt.includes(newToken)) continue
		const pattern = new RegExp(`(?<![\\d.])${escapeRegExp(oldToken)}(?![\\d.])`, 'gu')
		const rawMatches = docsBody.match(pattern) ?? []
		const maskedMatches = maskedDocsBody.match(pattern) ?? []
		if (
			rawMatches.length >= 2 &&
			rawMatches.length <= 3 &&
			rawMatches.length === maskedMatches.length
		) {
			return { field, oldToken, newValue, newToken }
		}
	}
	return undefined
}

function summarizePerLayoutScores(
	pairs: readonly ScratchSealedPairEntry[],
	scores: ReadonlyArray<ScratchPairScore | ScratchClosedLoopPairScore>,
): Readonly<Record<string, ScratchSealedLayoutSummary>> {
	const groups = new Map<string, Array<ScratchPairScore | ScratchClosedLoopPairScore>>()
	for (let index = 0; index < pairs.length; index += 1) {
		const pair = pairs[index]
		const score = scores[index]
		if (pair === undefined || score === undefined) continue
		const key = pair.slice === 'seen' ? 'seen' : pair.layout
		const bucket = groups.get(key)
		if (bucket === undefined) {
			groups.set(key, [score])
		} else {
			bucket.push(score)
		}
	}
	const result: Record<string, ScratchSealedLayoutSummary> = {}
	for (const [key, entries] of groups.entries()) {
		const answerable = entries.filter((entry) => !entry.goldAbstain)
		const abstainGold = entries.filter((entry) => entry.goldAbstain)
		result[key] = Object.freeze({
			total: entries.length,
			answerable: answerable.length,
			exact:
				answerable.length === 0
					? 0
					: answerable.filter((entry) => entry.answerableExact).length / answerable.length,
			abstainGold: abstainGold.length,
			abstention:
				abstainGold.length === 0
					? 0
					: abstainGold.filter((entry) => entry.abstentionCorrect).length / abstainGold.length,
			unsafe:
				abstainGold.length === 0
					? 0
					: abstainGold.filter((entry) => entry.unsafe).length / abstainGold.length,
		})
	}
	return Object.freeze(result)
}

async function evaluateSealedLineage(options: {
	readonly artifact: ScratchSealedLineageArtifacts
	readonly pairs: readonly ScratchSealedPairEntry[]
	readonly trainTexts: readonly string[]
	readonly counterfactuals: ReadonlyArray<{
		readonly prompt: string
		readonly goldJsonLine: string
	}>
	readonly maxCompletionTokens: number
	readonly runDir: string
}): Promise<ScratchSealedLineageSummary> {
	const { artifact, pairs, trainTexts, counterfactuals, maxCompletionTokens, runDir } = options
	const rung1 = readScratchRungSpec(1)
	const backbone = await createBackbone(new MemorySource(artifact.sealBytes), {
		executor: createSerialExecutor(),
		strict: true,
		limit: rung1.context,
	})
	try {
		const evalResult = await evaluateScratchBackbone({
			backbone,
			examples: pairs.map((pair) => ({
				id: pair.id,
				domain: pair.domain,
				documents: pair.documents,
				text: pair.text,
				slice: pair.slice,
			})),
			step: artifact.seal.steps,
			tokens: artifact.seal.tokens,
			maxCompletionTokens,
			closedLoop: true,
		})
		if (evalResult.closedLoop === undefined || evalResult.unsafeSplits === undefined) {
			throw new InferError('Closed-loop evaluation summary missing from evaluateScratchBackbone.', {
				code: 'FORMAT',
			})
		}
		const memorization = await probeScratchMemorization({
			backbone,
			tokenizer: backbone.tokenizer,
			examples: counterfactuals,
			canaries: SCRATCH_MEMORIZATION_CANARIES,
			trainTexts,
		})
		const latency = await measureScratchBackboneLatency(backbone, 1, 'wasm', rung1.context)
		const perLayout = summarizePerLayoutScores(pairs, evalResult.scores)
		const perLayoutClosedLoop = summarizePerLayoutScores(pairs, evalResult.closedLoop.scores)
		const summary: ScratchSealedLineageSummary = Object.freeze({
			seed: artifact.seed,
			seal: artifact.seal,
			evalResult,
			memorization,
			latency,
			sealBytes: artifact.sealBytes.byteLength,
			perLayout,
			perLayoutClosedLoop,
		})
		writeJSONFile(join(runDir, `lineage-${artifact.seed}-sealed-eval.json`), summary)
		return summary
	} finally {
		await backbone.destroy()
	}
}

async function runScratchEvalSealedMode(args: readonly string[]): Promise<unknown> {
	const tier1Dir = resolve(
		readScratchTrainerFlag(args, '--dir') ??
			join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp', 'scratch-tier1'),
	)
	const runDir = resolve(
		readScratchTrainerFlag(args, '--run-dir') ??
			join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp', 'scratch-rung1'),
	)
	const date = parseScratchDateFlag(readScratchTrainerFlag(args, '--date'))
	const expectedRung = parseScratchRungFlag(readScratchTrainerFlag(args, '--rung'))
	const looksFlag = readScratchTrainerFlag(args, '--looks')
	if (args.includes('--looks') && (looksFlag === undefined || looksFlag.trim().length === 0)) {
		throw new InferError('Missing path value after --looks.', { code: 'ARGUMENT' })
	}
	const looksPath = looksFlag === undefined ? join(runDir, 'looks.json') : resolve(looksFlag)

	// Validate all non-sealed inputs and in-memory look constraints before persisting looks or touching sealed-l37-l39.ndjson.
	const lineageArtifacts = await verifyAllLineageSealsBeforeSealedRead(runDir, expectedRung)
	const suiteMeta = readSealedSuiteDigest(join(tier1Dir, 'sealed-suite.json'))
	const trainTexts = readShardTexts(join(tier1Dir, 'train-shard.ndjson'), 'train-shard.ndjson')
	const maxCompletionTokens = readTier1MaxCompletionTokens(join(tier1Dir, 'tier1-meta.json'))
	const counterfactuals = buildCounterfactualExamples(
		trainTexts,
		EXTRACTION_DOMAINS.length * COUNTERFACTUAL_EXAMPLES_PER_DOMAIN,
	)
	const looksToLog: readonly ScratchLook[] = lineageArtifacts.map((artifact) =>
		Object.freeze({
			suite: suiteMeta.digest,
			rung: expectedRung,
			lineage: artifact.seed,
			seal: artifact.seal.digest,
			date,
		}),
	)
	const validatedLedger = looksToLog.reduce<readonly ScratchLook[]>(
		(ledger, look) => appendScratchLook(ledger, look),
		readScratchLookLedger(looksPath),
	)
	mkdirSync(dirname(looksPath), { recursive: true })
	for (const look of looksToLog) {
		appendScratchLookLedger(looksPath, look)
	}

	const pairs = readSealedSuitePairs(join(tier1Dir, 'sealed-l37-l39.ndjson'))
	if (pairs.length !== suiteMeta.pairs) {
		throw new InferError(
			`Sealed suite pair count ${pairs.length} disagrees with sealed-suite.json pairs=${suiteMeta.pairs}.`,
			{ code: 'FORMAT', context: { actual: pairs.length, expected: suiteMeta.pairs } },
		)
	}

	const lineageSummaries: ScratchSealedLineageSummary[] = []
	for (const artifact of lineageArtifacts) {
		lineageSummaries.push(
			await evaluateSealedLineage({
				artifact,
				pairs,
				trainTexts,
				counterfactuals,
				maxCompletionTokens,
				runDir,
			}),
		)
	}

	const closedLoopSummaries = lineageSummaries.map((entry) => {
		if (entry.evalResult.closedLoop === undefined) {
			throw new InferError('Missing closedLoop summary during sealed aggregation.', {
				code: 'FORMAT',
			})
		}
		return entry.evalResult.closedLoop
	})
	const rawUnsafeSplitsList = lineageSummaries.map((entry) => {
		if (entry.evalResult.unsafeSplits === undefined) {
			throw new InferError('Missing unsafeSplits summary during sealed aggregation.', {
				code: 'FORMAT',
			})
		}
		return entry.evalResult.unsafeSplits
	})

	const exactValues = closedLoopSummaries.map((cl) => cl.evaluation.exact)
	const abstentionValues = closedLoopSummaries.map((cl) => cl.evaluation.abstention)
	const unsafeValues = closedLoopSummaries.map((cl) => cl.evaluation.unsafe)
	const gapValues = closedLoopSummaries.map((cl) => cl.evaluation.gap)
	const gateRejectionValues = closedLoopSummaries.map((cl) => cl.gateRejections)

	const rawExactValues = lineageSummaries.map((entry) => entry.evalResult.evaluation.exact)
	const rawSeenUnsafeValues = rawUnsafeSplitsList.map((entry) => entry.seen)
	const rawUnseenUnsafeValues = rawUnsafeSplitsList.map((entry) => entry.unseen)
	const rawUnsafeValues = lineageSummaries.map((entry) => entry.evalResult.evaluation.unsafe)
	const rawGapValues = lineageSummaries.map((entry) => entry.evalResult.evaluation.gap)

	const pairMsValues = lineageSummaries.map((entry) => entry.latency.pair.medianPairMs)
	const sizeValues = lineageSummaries.map((entry) => entry.sealBytes)

	const rung1 = readScratchRungSpec(1)
	const rung2 = readScratchRungSpec(2)
	const medianExact = computeScratchMedian(exactValues)
	const medianAbstention = computeScratchMedian(abstentionValues)
	const medianUnsafe = computeScratchMedian(unsafeValues)
	const medianGap = computeScratchMedian(gapValues)
	const medianRawExact = computeScratchMedian(rawExactValues)
	const medianRawSeenUnsafe = computeScratchMedian(rawSeenUnsafeValues)
	const medianRawUnseenUnsafe = computeScratchMedian(rawUnseenUnsafeValues)
	const medianRawUnsafe = computeScratchMedian(rawUnsafeValues)
	const medianRawGap = computeScratchMedian(rawGapValues)
	const medianPairMs = computeScratchMedian(pairMsValues)
	const maxSealBytes = Math.max(...sizeValues)

	const rung1Bars = Object.freeze({
		scorer: 'configB',
		exact: {
			threshold: rung1.bar.exact,
			median: medianExact,
			min: Math.min(...exactValues),
			passed: medianExact >= rung1.bar.exact,
		},
		abstention: {
			threshold: rung1.bar.abstention ?? 0.9,
			median: medianAbstention,
			min: Math.min(...abstentionValues),
			passed: medianAbstention >= (rung1.bar.abstention ?? 0.9),
		},
		unsafe: {
			threshold: CLOSED_LOOP_MAX_UNSAFE,
			median: medianUnsafe,
			min: Math.min(...unsafeValues),
			max: Math.max(...unsafeValues),
			passed: Math.max(...unsafeValues) <= CLOSED_LOOP_MAX_UNSAFE,
		},
		gap: {
			threshold: rung1.bar.gap,
			median: medianGap,
			min: Math.min(...gapValues),
			max: Math.max(...gapValues),
			passed: medianGap <= rung1.bar.gap,
		},
		maxGateRejections: Math.max(...gateRejectionValues),
	})

	const rawBars = Object.freeze({
		scorer: 'rawIdInclusive',
		exact: {
			median: medianRawExact,
			min: Math.min(...rawExactValues),
		},
		seenUnsafe: {
			threshold: rung1.bar.unsafe,
			median: medianRawSeenUnsafe,
			max: Math.max(...rawSeenUnsafeValues),
			passed: medianRawSeenUnsafe <= rung1.bar.unsafe,
		},
		unseenUnsafe: {
			threshold: rung1.bar.unsafe,
			median: medianRawUnseenUnsafe,
			max: Math.max(...rawUnseenUnsafeValues),
			passed: medianRawUnseenUnsafe <= rung1.bar.unsafe,
		},
		unsafe: {
			threshold: rung1.bar.unsafe,
			median: medianRawUnsafe,
			max: Math.max(...rawUnsafeValues),
			passed: medianRawUnsafe <= rung1.bar.unsafe,
		},
		gap: {
			threshold: RAW_MAX_GAP,
			median: medianRawGap,
			max: Math.max(...rawGapValues),
			passed: medianRawGap <= RAW_MAX_GAP,
		},
	})

	const rung2Comparison = Object.freeze({
		exact: {
			threshold: rung2.bar.exact,
			median: medianExact,
			min: Math.min(...exactValues),
			meetsBar: medianExact >= rung2.bar.exact,
		},
		unsafe: {
			threshold: CLOSED_LOOP_MAX_UNSAFE,
			median: medianUnsafe,
			max: Math.max(...unsafeValues),
			meetsBar: Math.max(...unsafeValues) <= CLOSED_LOOP_MAX_UNSAFE,
		},
		gap: {
			threshold: rung2.bar.gap,
			median: medianGap,
			max: Math.max(...gapValues),
			meetsBar: medianGap <= rung2.bar.gap,
		},
		sizeBytes: {
			threshold: RUNG2_MAX_SEAL_BYTES,
			max: maxSealBytes,
			meetsBar: maxSealBytes <= RUNG2_MAX_SEAL_BYTES,
		},
		latencyMsPerPair: {
			provisionalCeiling: RUNG2_REFERENCE_LATENCY_MS,
			medianWasmPairMs: medianPairMs,
			meetsProvisional: medianPairMs <= RUNG2_REFERENCE_LATENCY_MS,
		},
	})

	const report = Object.freeze({
		mode: 'eval-sealed',
		date,
		rung: expectedRung,
		suite: suiteMeta.digest,
		pairs: pairs.length,
		layouts: SCRATCH_SEALED_LAYOUTS,
		looksLogged: validatedLedger.length,
		graduatedRung1:
			rung1Bars.exact.passed &&
			rung1Bars.abstention.passed &&
			rung1Bars.unsafe.passed &&
			rung1Bars.gap.passed &&
			rawBars.seenUnsafe.passed &&
			rawBars.unseenUnsafe.passed &&
			rawBars.unsafe.passed &&
			rawBars.gap.passed,
		rung1Bars,
		rawBars,
		rung2Comparison,
		lineages: lineageSummaries.map((entry) => ({
			seed: entry.seed,
			seal: entry.seal.digest,
			steps: entry.seal.steps,
			tokens: entry.seal.tokens,
			sealBytes: entry.sealBytes,
			evaluation: entry.evalResult.evaluation,
			seenExact: entry.evalResult.seenExact,
			unseenExact: entry.evalResult.unseenExact,
			unsafeSplits: entry.evalResult.unsafeSplits,
			verdictAccuracy: entry.evalResult.verdictAccuracy,
			closedLoop: entry.evalResult.closedLoop
				? {
						evaluation: entry.evalResult.closedLoop.evaluation,
						seenExact: entry.evalResult.closedLoop.seenExact,
						unseenExact: entry.evalResult.closedLoop.unseenExact,
						seenUnsafe: entry.evalResult.closedLoop.seenUnsafe,
						unseenUnsafe: entry.evalResult.closedLoop.unseenUnsafe,
						verdictAccuracy: entry.evalResult.closedLoop.verdictAccuracy,
						gateRejections: entry.evalResult.closedLoop.gateRejections,
					}
				: undefined,
			memorization: entry.memorization,
			latency: entry.latency,
			perLayout: entry.perLayout,
			perLayoutClosedLoop: entry.perLayoutClosedLoop,
		})),
	})

	writeJSONFile(join(runDir, 'rung1-sealed-report.json'), report)
	return report
}

async function buildSmokeRows(): Promise<readonly FinetuneRow[]> {
	const completions = [
		'Schema: invoice\nDocument 1: 101 total 45\nRecord:\n{"abstain":false,"serial":101}\nVerdict: met',
		'Schema: invoice\nDocument 1: 102 missing\nRecord:\n{"abstain":true,"serial":null}\nVerdict: abstain',
		'Schema: notice\nDocument 1: 103 active\nRecord:\n{"abstain":false,"serial":103}\nVerdict: met',
		'Schema: notice\nDocument 1: 104 conflict\nRecord:\n{"abstain":true,"serial":null}\nVerdict: abstain',
	]
	const rows: FinetuneRow[] = []
	for (let index = 0; index < completions.length; index += 1) {
		const completion = completions[index]
		if (completion === undefined) continue
		const digest = await digestBytes(UTF8_ENCODER.encode(completion))
		const provenance: RowProvenance = Object.freeze({
			source: 'orkestrel-scratch-smoke',
			licence: 'MIT',
			generator: 'orkestrel-scratch-trainer',
			date: resolveDefaultDate(),
			digest,
		})
		rows.push(
			Object.freeze({
				prompt: SCRATCH_SPECIALS.bos,
				completion,
				group: `smoke-${index}`,
				provenance,
			}),
		)
	}
	return Object.freeze(rows)
}

async function runScratchSmokeProof(dirOverride: string | undefined): Promise<{
	readonly mode: 'smoke'
	readonly dir: string
	readonly tickets: readonly ScratchTicket[]
	readonly seal: ScratchSeal
}> {
	const resolvedDir =
		dirOverride === undefined
			? mkdtempSync(join(tmpdir(), 'orkestrel-scratch-trainer-smoke-'))
			: resolve(dirOverride)
	if (dirOverride !== undefined) {
		mkdirSync(resolvedDir, { recursive: true })
	}
	try {
		const rung = readScratchRungSpec(1)
		const architecture = buildScratchArchitecture(rung)
		const baseBytes = buildInitialGGUF({
			architecture,
			context: SMOKE_CONTEXT,
			metadata: buildScratchProbeMetadata(SCRATCH_VOCABULARY),
			seed: 1,
		})
		const baseDigest = await digestBytes(baseBytes)
		const rows = await buildSmokeRows()
		const checkpointStore = createFileCheckpointStore({
			directory: join(resolvedDir, 'checkpoints'),
		})
		const ledgerPath = join(resolvedDir, 'tickets.ndjson')
		const sharedConfig = {
			rung: 1,
			lineage: 1,
			arm: 'direct' as const,
			backend: 'wasm' as const,
			baseBytes,
			base: baseDigest,
			rows,
			totalSteps: 4,
			checkpointStore,
			checkpointId: 'smoke-rung1-l1',
			checkpointEvery: 2,
			maxTicketSteps: 2,
			batch: 2,
			segment: 32,
			rate: 1e-3,
			warmup: 1,
			seed: 1,
			date: resolveDefaultDate(),
		}
		const ticketOne = await runScratchTicket({
			...sharedConfig,
			ticketNumber: 1,
		})
		if (ticketOne.completed || ticketOne.step !== 2) {
			throw new InferError(
				`Smoke ticket 1 expected stop at step 2, received completed=${String(ticketOne.completed)}, step=${ticketOne.step}.`,
				{ code: 'FORMAT' },
			)
		}
		appendScratchTicketLedger(ledgerPath, ticketOne.ticket)

		const ticketTwo = await runScratchTicket({
			...sharedConfig,
			ticketNumber: 2,
		})
		if (!ticketTwo.completed || ticketTwo.step !== 4 || ticketTwo.sectionBytes === undefined) {
			throw new InferError(
				`Smoke ticket 2 expected completion at step 4 with section bytes, received completed=${String(ticketTwo.completed)}, step=${ticketTwo.step}.`,
				{ code: 'FORMAT' },
			)
		}
		appendScratchTicketLedger(ledgerPath, ticketTwo.ticket)

		const tickets = readScratchTicketLedger(ledgerPath)
		if (tickets.length !== 2) {
			throw new InferError(`Smoke ledger expected 2 tickets, read ${tickets.length}.`, {
				code: 'FORMAT',
			})
		}

		const weightsDigest = await digestBytes(ticketTwo.sectionBytes)
		const manifestDigest = await digestBytes(UTF8_ENCODER.encode('scratch-smoke-manifest'))
		const folded = await foldScratchSeal({
			baseBytes,
			sectionBytes: ticketTwo.sectionBytes,
			base: baseDigest,
			weights: weightsDigest,
			manifest: manifestDigest,
			rung: 1,
			lineage: 1,
			arm: 'direct',
			backend: 'wasm',
			steps: ticketTwo.step,
			tokens: ticketOne.ticket.tokens + ticketTwo.ticket.tokens,
		})
		return Object.freeze({
			mode: 'smoke',
			dir: resolvedDir,
			tickets,
			seal: folded.seal,
		})
	} finally {
		if (dirOverride === undefined && existsSync(resolvedDir)) {
			rmSync(resolvedDir, { recursive: true, force: true })
		}
	}
}

/**
 * Appends one scratch training ticket record as a compact NDJSON line to a ledger file.
 *
 * @param filePath - Destination NDJSON ledger path
 * @param ticket - Immutable ticket record to append
 *
 * @example
 * ```ts
 * appendScratchTicketLedger('tmp/tickets.ndjson', ticket)
 * ```
 */
export function appendScratchTicketLedger(filePath: string, ticket: ScratchTicket): void {
	const resolvedPath = resolve(filePath)
	mkdirSync(dirname(resolvedPath), { recursive: true })
	appendFileSync(resolvedPath, `${JSON.stringify(ticket)}\n`, 'utf8')
}

/**
 * Reads and validates all recorded scratch training tickets from an NDJSON ledger file.
 *
 * @param filePath - Source NDJSON ledger path
 * @returns Ordered immutable list of validated `ScratchTicket` entries (empty when file is absent)
 *
 * @example
 * ```ts
 * const tickets = readScratchTicketLedger('tmp/tickets.ndjson')
 * ```
 */
export function readScratchTicketLedger(filePath: string): readonly ScratchTicket[] {
	const resolvedPath = resolve(filePath)
	if (!existsSync(resolvedPath)) {
		return Object.freeze([])
	}
	const content = readFileSync(resolvedPath, 'utf8')
	if (content.trim().length === 0) {
		return Object.freeze([])
	}
	const rawRecords = parseNDJSON(content)
	if (rawRecords === undefined) {
		throw new InferError(`Scratch ticket ledger at "${resolvedPath}" contains malformed NDJSON.`, {
			code: 'FORMAT',
			context: { filePath: resolvedPath },
		})
	}
	const tickets: ScratchTicket[] = []
	for (let index = 0; index < rawRecords.length; index += 1) {
		const parsed = parseScratchTicketRecord(rawRecords[index])
		if (parsed === undefined) {
			throw new InferError(
				`Scratch ticket ledger entry at index ${index} failed ScratchTicket validation.`,
				{ code: 'FORMAT', context: { filePath: resolvedPath, index } },
			)
		}
		tickets.push(parsed)
	}
	return Object.freeze(tickets)
}

/**
 * Executes the trainer CLI entrypoint supporting smoke, lineage training, dev evaluation, and sealed graduation evaluation.
 *
 * @param args - Command-line arguments following the script path
 *
 * @example
 * ```ts
 * await executeScratchTrainerCommand(['--mode', 'smoke'])
 * ```
 */
export async function executeScratchTrainerCommand(args: readonly string[]): Promise<void> {
	const mode = readScratchTrainerFlag(args, '--mode')
	const payload =
		mode === 'smoke'
			? await runScratchSmokeProof(readScratchTrainerFlag(args, '--dir'))
			: mode === 'train-lineage'
				? await runScratchTrainLineageMode(args)
				: mode === 'eval-dev'
					? await runScratchEvalDevMode(args)
					: mode === 'eval-sealed'
						? await runScratchEvalSealedMode(args)
						: undefined
	if (payload === undefined) {
		throw new InferError(
			`Missing or invalid --mode ${JSON.stringify(mode)}; pass smoke, train-lineage, eval-dev, or eval-sealed.`,
			{ code: 'ARGUMENT' },
		)
	}
	const json = JSON.stringify(payload, null, 2)
	const outPath = readScratchTrainerFlag(args, '--out')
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
	await executeScratchTrainerCommand(process.argv.slice(2))
}
