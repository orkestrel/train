import type { ScratchLeakageResult, ScratchLook, ScratchSuiteBuildResult } from './types.ts'
import { isArray, isRecord, isSafeInteger, isString } from '@orkestrel/contract'
import { InferError } from '@orkestrel/infer'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { STUDY_SHARED_WORKSPACE_ROOT } from '../shared/constants.ts'
import { SCRATCH_OVERLAP_WINDOWS, SCRATCH_SEALED_SEED, SCRATCH_SUITE_PAIRS } from './constants.ts'
import { appendScratchLook, buildScratchSealedSuite } from './suite.ts'

function readScratchSealFlag(args: readonly string[], flag: string): string | undefined {
	const index = args.indexOf(flag)
	return index >= 0 ? args[index + 1] : undefined
}

function parseScratchSealIntegerFlag(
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

function isScratchLookEntry(value: unknown): value is ScratchLook {
	if (!isRecord(value)) {
		return false
	}
	return (
		isString(value['suite']) &&
		value['suite'].length > 0 &&
		isSafeInteger(value['rung']) &&
		value['rung'] >= 1 &&
		isSafeInteger(value['lineage']) &&
		value['lineage'] >= 1 &&
		isString(value['seal']) &&
		value['seal'].length > 0 &&
		isString(value['date']) &&
		value['date'].length > 0
	)
}

function readScratchShardNdjson(filePath: string): {
	readonly texts: readonly string[]
	readonly documents: readonly string[]
} {
	if (!existsSync(filePath)) {
		throw new InferError(`Missing Tier-1 shard file "${filePath}".`, {
			code: 'SOURCE',
			context: { filePath },
		})
	}
	const raw = readFileSync(filePath, 'utf8')
	const lines = raw
		.split(/\r?\n/u)
		.map((line) => line.trim())
		.filter((line) => line.length > 0)
	const texts: string[] = []
	const documents: string[] = []
	for (let index = 0; index < lines.length; index += 1) {
		const line = lines[index]
		if (line === undefined) continue
		const parsed: unknown = JSON.parse(line)
		if (
			!isRecord(parsed) ||
			!isString(parsed['text']) ||
			!isArray(parsed['documents']) ||
			!parsed['documents'].every(isString)
		) {
			throw new InferError(`Malformed NDJSON row at line ${index + 1} in "${filePath}".`, {
				code: 'FORMAT',
				context: { filePath, line: index + 1 },
			})
		}
		texts.push(parsed['text'])
		documents.push(...parsed['documents'])
	}
	return {
		texts: Object.freeze(texts),
		documents: Object.freeze(documents),
	}
}

function readScratchTier1Meta(filePath: string): {
	readonly trainSubjectKeys: ReadonlySet<string>
	readonly devSubjectKeys: ReadonlySet<string>
} {
	if (!existsSync(filePath)) {
		throw new InferError(`Missing Tier-1 metadata file "${filePath}".`, {
			code: 'SOURCE',
			context: { filePath },
		})
	}
	const parsed: unknown = JSON.parse(readFileSync(filePath, 'utf8'))
	if (
		!isRecord(parsed) ||
		!isArray(parsed['trainSubjectKeys']) ||
		!parsed['trainSubjectKeys'].every(isString) ||
		!isArray(parsed['devSubjectKeys']) ||
		!parsed['devSubjectKeys'].every(isString)
	) {
		throw new InferError(`Malformed Tier-1 metadata in "${filePath}".`, {
			code: 'FORMAT',
			context: { filePath },
		})
	}
	return {
		trainSubjectKeys: new Set(parsed['trainSubjectKeys']),
		devSubjectKeys: new Set(parsed['devSubjectKeys']),
	}
}

function writeJsonFile(filePath: string, value: unknown): void {
	mkdirSync(dirname(filePath), { recursive: true })
	writeFileSync(filePath, `${JSON.stringify(value, null, 2)}\n`, 'utf8')
}

/**
 * Reads a persisted look ledger JSON file, returning an empty list when absent.
 *
 * @param ledgerPath - Path to the look ledger JSON file
 * @returns Frozen array of `ScratchLook` entries
 */
export function readScratchLookLedger(ledgerPath: string): readonly ScratchLook[] {
	const resolved = resolve(ledgerPath)
	if (!existsSync(resolved)) {
		return Object.freeze([])
	}
	const parsed: unknown = JSON.parse(readFileSync(resolved, 'utf8'))
	if (!isArray(parsed) || !parsed.every(isScratchLookEntry)) {
		throw new InferError(`Malformed look ledger in "${resolved}".`, {
			code: 'FORMAT',
			context: { ledgerPath: resolved },
		})
	}
	return Object.freeze(parsed.map((entry) => Object.freeze({ ...entry })))
}

/**
 * Appends a sealed-suite read to a persisted look ledger JSON file after enforcing look and rung rules.
 *
 * @param ledgerPath - Path to the look ledger JSON file
 * @param look - Look record to append
 * @returns Frozen updated `ScratchLook` array persisted to `ledgerPath`
 */
export function appendScratchLookLedger(
	ledgerPath: string,
	look: ScratchLook,
): readonly ScratchLook[] {
	const resolved = resolve(ledgerPath)
	const current = readScratchLookLedger(resolved)
	const updated = appendScratchLook(current, look)
	writeJsonFile(resolved, updated)
	return updated
}

/**
 * Loads a built Tier-1 directory, builds the sealed evaluation suite (`L37`–`L39` + seen slice), and writes `sealed-l37-l39.ndjson`, `sealed-suite.json`, and `sealed-leakage.json`.
 *
 * @param options - Optional Tier-1 directory, per-layout pair counts, seed, and seal date
 * @returns Built suite result alongside resolved artifact output paths
 */
export async function buildScratchSealedArtifacts(options?: {
	readonly dir?: string
	readonly pairsPerLayout?: number
	readonly seenPairs?: number
	readonly seed?: number
	readonly date?: string
}): Promise<
	ScratchSuiteBuildResult & {
		readonly dir: string
		readonly suitePath: string
		readonly ndjsonPath: string
		readonly leakagePath: string
	}
> {
	const dir = resolve(options?.dir ?? join(STUDY_SHARED_WORKSPACE_ROOT, 'tmp', 'scratch-tier1'))
	const trainShard = readScratchShardNdjson(join(dir, 'train-shard.ndjson'))
	const devShard = readScratchShardNdjson(join(dir, 'dev-shard.ndjson'))
	const meta = readScratchTier1Meta(join(dir, 'tier1-meta.json'))

	const result = await buildScratchSealedSuite({
		trainTexts: trainShard.texts,
		devTexts: devShard.texts,
		trainDocuments: trainShard.documents,
		devDocuments: devShard.documents,
		trainSubjectKeys: meta.trainSubjectKeys,
		devSubjectKeys: meta.devSubjectKeys,
		...(options?.pairsPerLayout === undefined ? {} : { pairsPerLayout: options.pairsPerLayout }),
		...(options?.seenPairs === undefined ? {} : { seenPairs: options.seenPairs }),
		...(options?.seed === undefined ? {} : { seed: options.seed }),
		...(options?.date === undefined ? {} : { date: options.date }),
	})

	const ndjsonPath = join(dir, 'sealed-l37-l39.ndjson')
	const suitePath = join(dir, 'sealed-suite.json')
	const leakagePath = join(dir, 'sealed-leakage.json')

	const ndjsonContent = `${result.pairs.map((pair) => JSON.stringify(pair)).join('\n')}\n`
	writeFileSync(ndjsonPath, ndjsonContent, 'utf8')
	writeJsonFile(suitePath, result.suite)

	const unseenLeakage: ScratchLeakageResult = Object.freeze({
		slice: 'unseen',
		clean:
			result.suite.overlap.exact === 0 &&
			(result.suite.overlap.windows[SCRATCH_OVERLAP_WINDOWS[0]] ?? 0) === 0 &&
			(result.suite.overlap.windows[SCRATCH_OVERLAP_WINDOWS[1]] ?? 0) === 0,
		exact: result.suite.overlap.exact,
		overlap8: result.suite.overlap.windows[SCRATCH_OVERLAP_WINDOWS[0]] ?? 0,
		overlap13: result.suite.overlap.windows[SCRATCH_OVERLAP_WINDOWS[1]] ?? 0,
	})
	writeJsonFile(leakagePath, { unseen: unseenLeakage, seen: result.seenLeakage })

	return Object.freeze({
		...result,
		dir,
		suitePath,
		ndjsonPath,
		leakagePath,
	})
}

/**
 * Executes the `studies/scratch/seal.ts` CLI entrypoint (`--mode build`).
 *
 * @param args - Command-line arguments following the script path
 */
export async function executeScratchSealCommand(args: readonly string[]): Promise<void> {
	const mode = readScratchSealFlag(args, '--mode')
	if (mode !== 'build') {
		throw new InferError(`Missing or invalid --mode ${JSON.stringify(mode)}; pass --mode build.`, {
			code: 'ARGUMENT',
			context: { mode },
		})
	}
	const dirFlag = readScratchSealFlag(args, '--dir')
	const pairsPerLayout = parseScratchSealIntegerFlag(
		readScratchSealFlag(args, '--pairs-per-layout'),
		SCRATCH_SUITE_PAIRS,
		'--pairs-per-layout',
		1,
	)
	const seenPairs = parseScratchSealIntegerFlag(
		readScratchSealFlag(args, '--seen-pairs'),
		SCRATCH_SUITE_PAIRS,
		'--seen-pairs',
		0,
	)
	const seed = parseScratchSealIntegerFlag(
		readScratchSealFlag(args, '--seed'),
		SCRATCH_SEALED_SEED,
		'--seed',
		0,
	)
	const dateFlag = readScratchSealFlag(args, '--date')

	const built = await buildScratchSealedArtifacts({
		...(dirFlag === undefined ? {} : { dir: dirFlag }),
		pairsPerLayout,
		seenPairs,
		seed,
		...(dateFlag === undefined ? {} : { date: dateFlag }),
	})

	const summary = {
		dir: built.dir,
		suite: built.suite,
		seenLeakage: built.seenLeakage,
		pairs: built.pairs.length,
		suitePath: built.suitePath,
		ndjsonPath: built.ndjsonPath,
		leakagePath: built.leakagePath,
	}
	const json = JSON.stringify(summary, null, 2)
	const outPath = readScratchSealFlag(args, '--out')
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
	await executeScratchSealCommand(process.argv.slice(2))
}
