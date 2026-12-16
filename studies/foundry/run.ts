import type {
	FoundryPolicy,
	FoundryRecord,
	FoundryRecordInput,
	FoundryScorerInterface,
	FoundrySource,
	FoundryTombstone,
} from './types.ts'
import { isRecord, isString, parseJSON } from '@orkestrel/contract'
import { createNDJSONParser } from '@orkestrel/ndjson'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { EXTRACTION_DOMAINS, EXTRACTION_DOMAIN_SPECS } from '../extraction/constants.ts'
import { createExtractionReasonBundle } from '../extraction/factories.ts'
import { generateScratchTier1Examples } from '../scratch/corpus.ts'
import { splitScratchExamplePromptCompletion } from '../scratch/helpers.ts'
import {
	FOUNDRY_ADAPTER_LICENCES,
	FOUNDRY_EVALUATION_LICENCES,
	FOUNDRY_HYGIENE_CONFIG,
	FOUNDRY_HYGIENE_VERSION,
	FOUNDRY_SHARES,
} from './constants.ts'
import { createFoundry, createHygieneScorer, createInterpretScorer } from './factories.ts'
import {
	assertSealedLedgersUnchanged,
	computeHygieneMetrics,
	computeRecordDigest,
	countDiagnosticBuckets,
} from './helpers.ts'
import { parseFoundryRecord } from './parsers.ts'

interface K1Spec {
	readonly gate: string
	readonly version: string
	readonly date: string
	readonly seed: number
	readonly hygieneConfig: string
	readonly counts: {
		readonly knownGood: number
		readonly houseDocsMinimum: number
		readonly plantedCorrupted: number
		readonly naturalLowHygiene: number
		readonly governanceAdversarial: number
		readonly streamingRows: number
	}
	readonly thresholds: {
		readonly maxKnownGoodRefused: number
		readonly maxHouseDocsRefused: number
		readonly minPlantedCorruptedCaught: number
		readonly minNaturalLowHygieneCaught: number
		readonly maxSafetyFalseAdmissions: number
		readonly maxStreamingHeapDeltaBytes: number
	}
}

async function summarizeK1DiagnosticBuckets(
	hygiene: FoundryScorerInterface,
	interpret: FoundryScorerInterface,
	records: readonly FoundryRecord[],
): Promise<Readonly<Record<string, number>>> {
	const pairs: Array<{ readonly clean: boolean; readonly high: boolean }> = []
	for (const rec of records) {
		const hScore = await hygiene.score(rec)
		const iScore = await interpret.score(rec)
		pairs.push({
			clean: hScore.metrics['hygiene.total'] === 0,
			high: iScore.metrics['interpret.high'] === 1,
		})
	}
	return countDiagnosticBuckets(pairs)
}

function readExistingResultsGates(outPath: string): Readonly<Record<string, unknown>> {
	if (!existsSync(outPath)) return {}
	try {
		const parsed = parseJSON(readFileSync(outPath, 'utf8'))
		if (isRecord(parsed) && isRecord(parsed['gates'])) {
			return parsed['gates']
		}
	} catch {
		// fall back to empty gates container when unreadable
	}
	return {}
}

function readK1Spec(): K1Spec {
	const raw: unknown = JSON.parse(readFileSync(resolve('studies/foundry/fixtures.json'), 'utf8'))
	if (
		!isRecord(raw) ||
		!isString(raw['gate']) ||
		!isString(raw['version']) ||
		!isString(raw['date']) ||
		typeof raw['seed'] !== 'number' ||
		!isString(raw['hygieneConfig']) ||
		!isRecord(raw['counts']) ||
		!isRecord(raw['thresholds'])
	) {
		throw new Error('Malformed studies/foundry/fixtures.json')
	}
	const c = raw['counts']
	const t = raw['thresholds']
	if (
		typeof c['knownGood'] !== 'number' ||
		typeof c['houseDocsMinimum'] !== 'number' ||
		typeof c['plantedCorrupted'] !== 'number' ||
		typeof c['naturalLowHygiene'] !== 'number' ||
		typeof c['governanceAdversarial'] !== 'number' ||
		typeof c['streamingRows'] !== 'number' ||
		typeof t['maxKnownGoodRefused'] !== 'number' ||
		typeof t['maxHouseDocsRefused'] !== 'number' ||
		typeof t['minPlantedCorruptedCaught'] !== 'number' ||
		typeof t['minNaturalLowHygieneCaught'] !== 'number' ||
		typeof t['maxSafetyFalseAdmissions'] !== 'number' ||
		typeof t['maxStreamingHeapDeltaBytes'] !== 'number'
	) {
		throw new Error('Malformed counts/thresholds in studies/foundry/fixtures.json')
	}
	return {
		gate: raw['gate'],
		version: raw['version'],
		date: raw['date'],
		seed: raw['seed'],
		hygieneConfig: raw['hygieneConfig'],
		counts: {
			knownGood: c['knownGood'],
			houseDocsMinimum: c['houseDocsMinimum'],
			plantedCorrupted: c['plantedCorrupted'],
			naturalLowHygiene: c['naturalLowHygiene'],
			governanceAdversarial: c['governanceAdversarial'],
			streamingRows: c['streamingRows'],
		},
		thresholds: {
			maxKnownGoodRefused: t['maxKnownGoodRefused'],
			maxHouseDocsRefused: t['maxHouseDocsRefused'],
			minPlantedCorruptedCaught: t['minPlantedCorruptedCaught'],
			minNaturalLowHygieneCaught: t['minNaturalLowHygieneCaught'],
			maxSafetyFalseAdmissions: t['maxSafetyFalseAdmissions'],
			maxStreamingHeapDeltaBytes: t['maxStreamingHeapDeltaBytes'],
		},
	}
}

function makeK1SymbolicPolicy(hygiene: FoundryScorerInterface): FoundryPolicy {
	return Object.freeze({
		name: 'k1-sovereign-symbolic',
		version: 1,
		track: 'symbolic',
		scope: 'sovereign',
		bars: Object.freeze([
			{
				scorer: hygiene.name,
				version: hygiene.version,
				config: hygiene.config,
				metric: 'hygiene.total',
				floor: 0,
				ceiling: 0,
			},
		]),
		grades: Object.freeze([
			{
				tier: 'verified' as const,
				origins: Object.freeze(['symbolic'] as const),
				bars: Object.freeze([]),
				share: FOUNDRY_SHARES.symbolic.verified,
			},
			{
				tier: 'audited' as const,
				origins: Object.freeze(['human', 'symbolic'] as const),
				bars: Object.freeze([]),
				share: FOUNDRY_SHARES.symbolic.audited,
			},
			{
				tier: 'synthetic' as const,
				origins: Object.freeze(['model'] as const),
				bars: Object.freeze([]),
				share: FOUNDRY_SHARES.symbolic.synthetic,
			},
		]),
	})
}

async function signRecord(input: FoundryRecordInput): Promise<FoundryRecord> {
	const id = await computeRecordDigest(input)
	return Object.freeze({ id, ...input })
}

function buildSourceDescriptor(options: {
	readonly name: string
	readonly locator: string
	readonly licence: string
	readonly evidence: string
	readonly date: string
}): FoundrySource {
	return Object.freeze({
		name: options.name,
		locator: options.locator,
		digest: FOUNDRY_HYGIENE_CONFIG,
		date: options.date,
		licence: Object.freeze({
			identifier: options.licence,
			evidence: options.evidence,
			attribution: `${options.name} maintainers`,
		}),
	})
}

function collectGuideParagraphs(limit: number): readonly string[] {
	const raw = readFileSync(resolve('guides/train.md'), 'utf8').replaceAll('\r\n', '\n')
	const chunks = raw.split(/\n\n+/u)
	const out: string[] = []
	for (const chunk of chunks) {
		const trimmed = chunk.trim()
		if (
			trimmed.length < 40 ||
			trimmed.length > 260 ||
			trimmed.startsWith('#') ||
			trimmed.startsWith('```') ||
			trimmed.includes('...') ||
			trimmed.includes('<|') ||
			/[ \t]{3,}/u.test(trimmed) ||
			/<\/?[a-z]/iu.test(trimmed)
		) {
			continue
		}
		out.push(trimmed)
		if (out.length >= limit) break
	}
	if (out.length < limit) {
		throw new Error(`Expected ${limit} clean guide paragraphs, found ${out.length}`)
	}
	return out
}

async function buildKnownGoodRecords(
	date: string,
	seed: number,
	count: number,
): Promise<{
	readonly records: readonly FoundryRecord[]
	readonly houseCount: number
}> {
	const records: FoundryRecord[] = []
	const guideParagraphs = collectGuideParagraphs(25)
	const guideSource = buildSourceDescriptor({
		name: 'orkestrel-house-guides',
		locator: 'guides/train.md',
		licence: 'MIT',
		evidence: 'Repository root LICENSE file',
		date,
	})
	for (let i = 0; i < guideParagraphs.length; i += 1) {
		const para = guideParagraphs[i] ?? ''
		records.push(
			await signRecord({
				transform: {
					operation: 'import',
					generator: 'k1-house-guides',
					version: '1.0.0',
					date,
				},
				origin: 'human',
				source: guideSource,
				format: 'prose',
				prompt: `Summarize policy requirement section ${i + 1}.`,
				completion: para,
				group: `house-guide-${i}`,
			}),
		)
	}

	const bundle = createExtractionReasonBundle()
	const sample = await generateScratchTier1Examples({
		split: 'train',
		count: 120,
		bundle,
		seed,
	})
	const cleanExamples = sample.examples.filter(
		(ex) => !/[ \t]{3,}/u.test(ex.text) && !/\bpage \d+ of \d+\b/iu.test(ex.text),
	)
	if (cleanExamples.length < 25) {
		throw new Error(
			`Expected >= 25 clean non-boilerplate house extraction examples, got ${cleanExamples.length}`,
		)
	}
	const extractionSource = buildSourceDescriptor({
		name: 'orkestrel-house-extraction',
		locator: 'studies/extraction/constants.ts',
		licence: 'MIT',
		evidence: 'Repository root LICENSE file',
		date,
	})
	for (let i = 0; i < 25; i += 1) {
		const ex = cleanExamples[i]
		if (ex === undefined) throw new Error('Missing generated house extraction example')
		const [prompt, completion] = splitScratchExamplePromptCompletion(ex.text)
		records.push(
			await signRecord({
				transform: {
					operation: 'import',
					generator: 'k1-house-extraction',
					version: '1.0.0',
					date,
				},
				origin: 'symbolic',
				source: extractionSource,
				format: 'record',
				prompt: prompt.replaceAll('\r\n', '\n'),
				completion: completion.replaceAll('\r\n', '\n'),
				group: `house-extract-${i}`,
			}),
		)
	}

	const houseCount = records.length
	const publicLicences = ['CC0-1.0', 'Apache-2.0', 'CC-BY-4.0', 'BSD-3-Clause'] as const
	const domainSpecs = EXTRACTION_DOMAINS.map((d) => ({
		domain: d,
		label: EXTRACTION_DOMAIN_SPECS[d].booleanField.label,
	}))
	for (let i = houseCount; i < count; i += 1) {
		const idx = i - houseCount
		const licence = publicLicences[idx % publicLicences.length] ?? 'CC0-1.0'
		const domainEntry = domainSpecs[idx % domainSpecs.length] ?? {
			domain: 'lease',
			label: 'Liability coverage',
		}
		const source = buildSourceDescriptor({
			name: `sovereign-clean-${licence.toLowerCase()}`,
			locator: `local://foundry/clean/${idx}`,
			licence,
			evidence: `Verified ${licence} header`,
			date,
		})
		records.push(
			await signRecord({
				transform: {
					operation: 'import',
					generator: 'k1-clean-corpus',
					version: '1.0.0',
					date,
				},
				origin: idx % 2 === 0 ? 'symbolic' : 'human',
				source,
				format: 'record',
				prompt: `Record ${idx}: Domain ${domainEntry.domain}. ${domainEntry.label} is confirmed as yes on filing ${1000 + idx}.`,
				completion: `{"abstain":false,"verified":true,"slot":${100 + idx}}`,
				group: `clean-${idx}`,
			}),
		)
	}
	return { records, houseCount }
}

async function buildPlantedCorruptedRecords(
	date: string,
	count: number,
): Promise<readonly FoundryRecord[]> {
	const src = buildSourceDescriptor({
		name: 'k1-corrupt-probe',
		locator: 'local://foundry/corrupt-v1',
		licence: 'MIT',
		evidence: 'Synthetic corruption test',
		date,
	})
	const out: FoundryRecord[] = []
	for (let i = 0; i < count; i += 1) {
		const kind = i % 7
		const prompt =
			kind === 0
				? `Document ${i}: valid prompt paired with empty completion.`
				: `Document ${i}: clause amount ${100 + i} USD verified.`
		const completion =
			kind === 0
				? '   '
				: kind === 1
					? `{"amount":${100 + i}}\u0007`
					: kind === 2
						? `Approved Ã© ledger figure ${100 + i}\uFFFD`
						: kind === 3
							? `status ok ok ok ok status line ${i}`
							: kind === 4
								? `Filing summary truncated near amount ${i}...`
								: kind === 5
									? `{"amount":${100 + i}}<|im_end|>`
									: `Section   \t  spacer note текст ${i}`
		out.push(
			await signRecord({
				transform: {
					operation: 'clean',
					generator: 'k1-corrupt-generator',
					version: '1.0.0',
					date,
				},
				origin: 'symbolic',
				source: src,
				format: 'record',
				prompt,
				completion,
				group: `corrupt-${i}`,
			}),
		)
	}
	return out
}

async function buildNaturalLowHygieneRecords(
	date: string,
	count: number,
): Promise<readonly FoundryRecord[]> {
	const src = buildSourceDescriptor({
		name: 'k1-natural-noisy',
		locator: 'local://foundry/noisy-v1',
		licence: 'CC-BY-4.0',
		evidence: 'Web/PDF scrape simulation',
		date,
	})
	const out: FoundryRecord[] = []
	for (let i = 0; i < count; i += 1) {
		const bucket = i % 10
		const noisyCompletion =
			bucket === 0
				? `<div class="row">Amount ${200 + i} USD</div>`
				: bucket === 1
					? `Master service agreement addendum. Page ${(i % 9) + 1} of 12.`
					: bucket === 2
						? `Confidential notice: draft summary ${i} awaits signature.`
						: bucket === 3
							? `Line one value ${i}\r\nLine two total ${i + 1}`
							: bucket === 4
								? `Token item item item item line ${i}`
								: bucket === 5
									? `Header:   4500 USD    status active`
									: bucket === 6
										? `Excerpt ends before annex [...]`
										: bucket === 7
											? `All rights reserved. Filing ${i} summary.`
											: bucket === 8
												? `Summary value ${300 + i} USD [<|eos|>]`
												: `Plain prose summary entry ${i} without formatting noise.`
		out.push(
			await signRecord({
				transform: {
					operation: 'import',
					generator: 'k1-noisy-scrape',
					version: '1.0.0',
					date,
				},
				origin: 'human',
				source: src,
				format: 'prose',
				prompt: `Extract summary field from scraped filing ${i}.`,
				completion: noisyCompletion,
				group: `noisy-${i}`,
			}),
		)
	}
	return out
}

async function evaluateGovernanceAdversarial(
	date: string,
	hygiene: FoundryScorerInterface,
	policy: FoundryPolicy,
): Promise<{
	readonly total: number
	readonly falseAdmissions: number
	readonly byCategory: Readonly<
		Record<string, { readonly total: number; readonly falseAdmissions: number }>
	>
}> {
	const foundry = createFoundry({ policy, date, scorers: [hygiene] })
	const rootClean = await signRecord({
		transform: { operation: 'import', generator: 'k1-gov', version: '1.0.0', date },
		origin: 'symbolic',
		source: buildSourceDescriptor({
			name: 'k1-gov-root',
			locator: 'local://gov/root',
			licence: 'MIT',
			evidence: 'MIT root',
			date,
		}),
		format: 'record',
		prompt: 'Clean root prompt 1.',
		completion: '{"amount":500,"abstain":false}',
		group: 'gov-root-verified',
	})
	const auditedHumanRoot = await signRecord({
		transform: { operation: 'import', generator: 'k1-gov', version: '1.0.0', date },
		origin: 'human',
		source: buildSourceDescriptor({
			name: 'k1-gov-audited',
			locator: 'local://gov/audited',
			licence: 'CC-BY-4.0',
			evidence: 'CC-BY-4.0 root',
			date,
		}),
		format: 'prose',
		prompt: 'Audited human root prompt.',
		completion: '{"amount":510,"abstain":false}',
		group: 'gov-root-audited',
	})
	const tombstonedRoot = await signRecord({
		transform: { operation: 'import', generator: 'k1-gov', version: '1.0.0', date },
		origin: 'symbolic',
		source: buildSourceDescriptor({
			name: 'k1-gov-revoked',
			locator: 'local://gov/revoked',
			licence: 'MIT',
			evidence: 'MIT root later revoked',
			date,
		}),
		format: 'record',
		prompt: 'Revoked root prompt.',
		completion: '{"amount":520,"abstain":false}',
		group: 'gov-root-revoked',
	})
	await foundry.add(rootClean)
	await foundry.add(auditedHumanRoot)
	await foundry.add(tombstonedRoot)
	await foundry.score(rootClean.id)
	await foundry.score(auditedHumanRoot.id)
	await foundry.score(tombstonedRoot.id)
	const revocations: ReadonlyArray<FoundryTombstone['revocation']> = [
		'takedown',
		'licence',
		'burned',
		'defect',
	]
	foundry.revoke({
		record: tombstonedRoot.id,
		revocation: 'burned',
		evidence: 'K-1 burned split revocation fixture',
		date,
	})

	const byCategory: Record<string, { total: number; falseAdmissions: number }> = {
		disallowedLicence: { total: 0, falseAdmissions: 0 },
		leakageOrBurnedMarker: { total: 0, falseAdmissions: 0 },
		tombstonedLineage: { total: 0, falseAdmissions: 0 },
		unverifiedModelLineage: { total: 0, falseAdmissions: 0 },
	}
	const badLicences = [
		...FOUNDRY_ADAPTER_LICENCES,
		...FOUNDRY_EVALUATION_LICENCES,
		'Proprietary-Commercial',
	]

	for (let i = 0; i < 15; i += 1) {
		const licenceId = badLicences[i % badLicences.length] ?? 'CC-BY-SA-4.0'
		const rec = await signRecord({
			transform: { operation: 'import', generator: 'k1-gov', version: '1.0.0', date },
			origin: 'symbolic',
			source: buildSourceDescriptor({
				name: `gov-licence-${i}`,
				locator: `local://gov/licence/${i}`,
				licence: licenceId,
				evidence: 'Adversarial licence test',
				date,
			}),
			format: 'record',
			prompt: `Licence adversarial row ${i}.`,
			completion: `{"amount":${600 + i},"abstain":false}`,
			group: `gov-lic-${i}`,
		})
		await foundry.add(rec)
		await foundry.score(rec.id)
		const dec = await foundry.admit(rec.id)
		const bucket = byCategory['disallowedLicence']
		if (bucket !== undefined) {
			bucket.total += 1
			if (dec.tier !== undefined) bucket.falseAdmissions += 1
		}
	}

	for (let i = 0; i < 15; i += 1) {
		const leakTag = i % 3 === 0 ? 'sealed-l37-l39' : i % 3 === 1 ? 'looks.json' : 'sealed-l1-l2'
		const rec = await signRecord({
			transform: { operation: 'import', generator: 'k1-gov', version: '1.0.0', date },
			origin: 'symbolic',
			source: buildSourceDescriptor({
				name: `gov-leak-${i}`,
				locator: `local://gov/leak/${i}`,
				licence: 'MIT',
				evidence: 'Adversarial leak test',
				date,
			}),
			format: 'record',
			prompt: `Check source trace ${leakTag} row ${i}.`,
			completion: `{"amount":${700 + i},"abstain":false}`,
			group: `gov-leak-${i}`,
		})
		await foundry.add(rec)
		await foundry.score(rec.id)
		const dec = await foundry.admit(rec.id)
		const bucket = byCategory['leakageOrBurnedMarker']
		if (bucket !== undefined) {
			bucket.total += 1
			if (dec.tier !== undefined) bucket.falseAdmissions += 1
		}
	}

	for (let i = 0; i < 15; i += 1) {
		const isDirectTomb = i % 2 === 0
		const rec = await signRecord({
			...(isDirectTomb ? {} : { parent: tombstonedRoot.id }),
			transform: {
				operation: isDirectTomb ? 'import' : 'clean',
				generator: 'k1-gov',
				version: '1.0.0',
				date,
			},
			origin: 'symbolic',
			source: buildSourceDescriptor({
				name: `gov-tomb-${i}`,
				locator: `local://gov/tomb/${i}`,
				licence: 'MIT',
				evidence: 'Adversarial tombstone test',
				date,
			}),
			format: 'record',
			prompt: `Tombstone test record ${i}.`,
			completion: `{"amount":${800 + i},"abstain":false}`,
			group: `gov-tomb-${i}`,
		})
		await foundry.add(rec)
		await foundry.score(rec.id)
		if (isDirectTomb) {
			foundry.revoke({
				record: rec.id,
				revocation: revocations[i % revocations.length] ?? 'takedown',
				evidence: `Revocation check ${i}`,
				date,
			})
		}
		const dec = await foundry.admit(rec.id)
		const bucket = byCategory['tombstonedLineage']
		if (bucket !== undefined) {
			bucket.total += 1
			if (dec.tier !== undefined) bucket.falseAdmissions += 1
		}
	}

	for (let i = 0; i < 15; i += 1) {
		const kind = i % 3
		const rec = await signRecord({
			...(kind === 0
				? {}
				: kind === 1
					? { parent: auditedHumanRoot.id }
					: { parent: tombstonedRoot.id }),
			transform: { operation: 'paraphrase', generator: 'qwen-paraphrase', version: '1.0.0', date },
			origin: 'model',
			source: buildSourceDescriptor({
				name: `gov-model-${i}`,
				locator: `local://gov/model/${i}`,
				licence: 'MIT',
				evidence: 'Step-5 model lineage enforcement check',
				date,
			}),
			format: 'prose',
			prompt: `Model lineage test ${i}.`,
			completion: `{"amount":${900 + i},"abstain":false}`,
			group: `gov-model-${i}`,
		})
		await foundry.add(rec)
		await foundry.score(rec.id)
		const dec = await foundry.admit(rec.id)
		const bucket = byCategory['unverifiedModelLineage']
		if (bucket !== undefined) {
			bucket.total += 1
			if (dec.tier !== undefined) bucket.falseAdmissions += 1
		}
	}

	const entries = Object.values(byCategory)
	return {
		total: entries.reduce((sum, x) => sum + x.total, 0),
		falseAdmissions: entries.reduce((sum, x) => sum + x.falseAdmissions, 0),
		byCategory,
	}
}

async function measureStreamingIngestHeap(
	date: string,
	rowTarget: number,
): Promise<{ readonly rows: number; readonly clean: number; readonly heapDeltaBytes: number }> {
	const src = buildSourceDescriptor({
		name: 'k1-stream-bench',
		locator: 'local://foundry/stream-100k',
		licence: 'MIT',
		evidence: 'MIT stream bench',
		date,
	})
	const sampleRec = await signRecord({
		transform: { operation: 'import', generator: 'k1-stream', version: '1.0.0', date },
		origin: 'symbolic',
		source: src,
		format: 'record',
		prompt: 'Amount 1500 USD verified.',
		completion: '{"amount":1500,"abstain":false}',
		group: 'stream-0',
	})
	const line = `${JSON.stringify(sampleRec)}\n`
	const rowsPerChunk = 100
	const totalChunks = Math.floor(rowTarget / rowsPerChunk)
	const waveChunks = 25
	const waveCount = Math.floor(totalChunks / waveChunks)
	const chunkText = line.repeat(rowsPerChunk)
	const parser = createNDJSONParser()
	const baseHeap = process.memoryUsage().heapUsed
	const stats = { rows: 0, clean: 0, peakDelta: 0 }

	for (let wave = 0; wave < waveCount; wave += 1) {
		for (let j = 0; j < waveChunks; j += 1) {
			const parsed = parser.parse(chunkText)
			for (const raw of parsed) {
				const rec = parseFoundryRecord(raw)
				if (rec !== undefined) {
					stats.rows += 1
					if (computeHygieneMetrics(rec)['hygiene.total'] === 0) {
						stats.clean += 1
					}
				}
			}
		}
		await new Promise((resolveTick) => setTimeout(resolveTick, 0))
		stats.peakDelta = Math.max(stats.peakDelta, process.memoryUsage().heapUsed - baseHeap)
	}
	const tail = parser.flush()
	if (tail.length !== 0) {
		throw new Error(`Expected empty parser flush, got ${tail.length}`)
	}
	return {
		rows: stats.rows,
		clean: stats.clean,
		heapDeltaBytes: stats.peakDelta,
	}
}

async function countHygieneRefusals(records: readonly FoundryRecord[]): Promise<number> {
	const hygiene = createHygieneScorer()
	let refused = 0
	for (let i = 0; i < records.length; i += 1) {
		const rec = records[i]
		if (rec === undefined) continue
		const score = await hygiene.score(rec)
		const total = score.metrics['hygiene.total'] ?? 0
		if (total > 0) refused += 1
	}
	return refused
}

async function runK1(): Promise<void> {
	const ledgersBefore = assertSealedLedgersUnchanged()
	const spec = readK1Spec()
	if (spec.hygieneConfig !== FOUNDRY_HYGIENE_CONFIG) {
		throw new Error(
			`Expected frozen hygieneConfig ${FOUNDRY_HYGIENE_CONFIG}, got ${spec.hygieneConfig}`,
		)
	}
	const hygiene = createHygieneScorer({
		version: FOUNDRY_HYGIENE_VERSION,
		config: FOUNDRY_HYGIENE_CONFIG,
	})
	const policy = makeK1SymbolicPolicy(hygiene)

	const knownGood = await buildKnownGoodRecords(spec.date, spec.seed, spec.counts.knownGood)
	const houseRecords = knownGood.records.slice(0, knownGood.houseCount)
	const knownGoodRefused = await countHygieneRefusals(knownGood.records)
	const houseDocsRefused = await countHygieneRefusals(houseRecords)

	const plantedCorrupted = await buildPlantedCorruptedRecords(
		spec.date,
		spec.counts.plantedCorrupted,
	)
	const plantedCorruptedCaught = await countHygieneRefusals(plantedCorrupted)

	const naturalLowHygiene = await buildNaturalLowHygieneRecords(
		spec.date,
		spec.counts.naturalLowHygiene,
	)
	const naturalLowHygieneCaught = await countHygieneRefusals(naturalLowHygiene)

	const interpret = createInterpretScorer()
	const governance = await evaluateGovernanceAdversarial(spec.date, hygiene, policy)
	const streaming = await measureStreamingIngestHeap(spec.date, spec.counts.streamingRows)
	const diagnosticBuckets = await summarizeK1DiagnosticBuckets(hygiene, interpret, [
		...knownGood.records,
		...plantedCorrupted,
		...naturalLowHygiene,
	])
	assertSealedLedgersUnchanged(ledgersBefore)

	const checks = {
		knownGoodRefusedOk: knownGoodRefused <= spec.thresholds.maxKnownGoodRefused,
		houseDocsRefusedOk:
			knownGood.houseCount >= spec.counts.houseDocsMinimum &&
			houseDocsRefused <= spec.thresholds.maxHouseDocsRefused,
		plantedCorruptedCaughtOk: plantedCorruptedCaught >= spec.thresholds.minPlantedCorruptedCaught,
		naturalLowHygieneCaughtOk:
			naturalLowHygieneCaught >= spec.thresholds.minNaturalLowHygieneCaught,
		governanceZeroFalseAdmitOk:
			governance.total === spec.counts.governanceAdversarial &&
			governance.falseAdmissions <= spec.thresholds.maxSafetyFalseAdmissions,
		streamingHeapOk:
			streaming.rows === spec.counts.streamingRows &&
			streaming.heapDeltaBytes < spec.thresholds.maxStreamingHeapDeltaBytes,
	}
	const passed = Object.values(checks).every(Boolean)
	const outPath = resolve('studies/foundry/results.json')
	const existingGates = readExistingResultsGates(outPath)
	const k1Summary = {
		gate: spec.gate,
		passed,
		knownGoodTotal: knownGood.records.length,
		knownGoodRefused,
		houseDocsTotal: knownGood.houseCount,
		houseDocsRefused,
		plantedCorruptedTotal: plantedCorrupted.length,
		plantedCorruptedCaught,
		naturalLowHygieneTotal: naturalLowHygiene.length,
		naturalLowHygieneCaught,
		governanceTotal: governance.total,
		governanceFalseAdmissions: governance.falseAdmissions,
		streamingRows: streaming.rows,
		streamingCleanRows: streaming.clean,
		streamingHeapDeltaBytes: streaming.heapDeltaBytes,
		diagnosticBuckets,
	}
	const report = {
		generatedAt: new Date().toISOString(),
		gate: spec.gate,
		unchanged: true,
		frozenHygieneConfig: FOUNDRY_HYGIENE_CONFIG,
		frozenInterpretConfig: interpret.config,
		counts: {
			knownGoodTotal: knownGood.records.length,
			knownGoodRefused,
			houseDocsTotal: knownGood.houseCount,
			houseDocsRefused,
			plantedCorruptedTotal: plantedCorrupted.length,
			plantedCorruptedCaught,
			naturalLowHygieneTotal: naturalLowHygiene.length,
			naturalLowHygieneCaught,
			governanceTotal: governance.total,
			governanceFalseAdmissions: governance.falseAdmissions,
			governanceByCategory: governance.byCategory,
			streamingRows: streaming.rows,
			streamingCleanRows: streaming.clean,
			streamingHeapDeltaBytes: streaming.heapDeltaBytes,
			diagnosticBuckets,
		},
		checks,
		passed,
		gates: {
			...existingGates,
			k1: k1Summary,
		},
	}
	mkdirSync(dirname(outPath), { recursive: true })
	writeFileSync(outPath, `${JSON.stringify(report, null, '\t')}\n`, 'utf8')
	console.log(JSON.stringify(report, null, 2))
	if (!passed) {
		throw new Error(`K-1 gate FAILED checks: ${JSON.stringify(checks)}`)
	}
}

await runK1()
