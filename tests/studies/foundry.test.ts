import type { TokenizerInterface } from '@orkestrel/infer'
import type {
	FoundryPolicy,
	FoundryRecord,
	FoundryRecordInput,
	FoundryScorerInterface,
} from '../../studies/foundry/index.ts'
import { createNDJSONParser } from '@orkestrel/ndjson'
import { checkRowProvenance } from '@orkestrel/train'
import { describe, expect, it } from 'vitest'
import {
	buildChunk,
	buildFoundryManifest,
	buildReceipt,
	collectLineage,
	computeAdmission,
	computeHygieneMetrics,
	computePolicyDigest,
	computeRecordDigest,
	createFoundry,
	createHygieneScorer,
	createTokenScorer,
	describeFinding,
	filterAdmitted,
	FOUNDRY_CONTRACTS,
	FOUNDRY_ID_WIDTH,
	FOUNDRY_LOOK_LIMIT,
	FOUNDRY_SHARES,
	FoundryError,
	inferLicenceScope,
	isFoundryAdmission,
	isFoundryChunk,
	isFoundryError,
	isFoundryFormat,
	isFoundryHygiene,
	isFoundryManifest,
	isFoundryObservation,
	isFoundryOperation,
	isFoundryOrigin,
	isFoundryPolicy,
	isFoundryReceipt,
	isFoundryRecord,
	isFoundryRevocation,
	isFoundryScope,
	isFoundryTier,
	isFoundryTombstone,
	isFoundryTrack,
	matchesFoundryScope,
	parseFoundryManifest,
	parseFoundryObservation,
	parseFoundryPolicy,
	parseFoundryReceipt,
	parseFoundryRecord,
	parseFoundryTombstone,
	recordToProvenance,
	recordToRow,
	renderAttribution,
	renderRecordId,
	scanHygiene,
} from '../../studies/foundry/index.ts'

const DIGEST_A = 'a'.repeat(64)
const DIGEST_B = 'b'.repeat(64)
const DIGEST_C = 'c'.repeat(64)
const DIGEST_D = 'd'.repeat(64)

function createMockTokenizer(): TokenizerInterface {
	return {
		span: 16,
		ends: Object.freeze([2]),
		specials: new Set<number>([1, 2]),
		encode(text: string): readonly number[] {
			const words = text.trim().split(/\s+/u).filter(Boolean)
			return words.map((_w, index) => (index % 1000) + 1)
		},
		decode(tokens: readonly number[]): string {
			return tokens.map((token) => `w${token}`).join(' ')
		},
		bytes(token: number): Uint8Array {
			return Uint8Array.of(token & 0xff)
		},
	}
}

async function makeSignedRecord(
	overrides: Partial<FoundryRecordInput> = {},
): Promise<FoundryRecord> {
	const input: FoundryRecordInput = {
		...(overrides.parent !== undefined ? { parent: overrides.parent } : {}),
		transform: overrides.transform ?? {
			operation: 'import',
			generator: 'foundry-test-gen',
			version: '1.0.0',
			date: '2026-12-14',
		},
		origin: overrides.origin ?? 'symbolic',
		source: overrides.source ?? {
			name: 'synthetic-contracts',
			locator: 'local://synthetic-contracts/v1',
			digest: DIGEST_A,
			date: '2026-12-14',
			licence: {
				identifier: 'MIT',
				evidence: 'Verified generated test fixture',
				attribution: 'Orkestrel Foundry Test',
			},
		},
		format: overrides.format ?? 'record',
		...(overrides.prompt !== undefined
			? { prompt: overrides.prompt }
			: { prompt: 'Doc: amount 120 USD.' }),
		completion: overrides.completion ?? '{"amount":120,"abstain":false}',
		...(overrides.group !== undefined ? { group: overrides.group } : { group: 'group-1' }),
	}
	const id = await computeRecordDigest(input)
	return Object.freeze({ id, ...input })
}

function makeSymbolicPolicy(hygiene: FoundryScorerInterface): FoundryPolicy {
	const cleanBar = {
		scorer: hygiene.name,
		version: hygiene.version,
		config: hygiene.config,
		metric: 'hygiene.total',
		floor: 0,
		ceiling: 0,
	}
	return Object.freeze({
		name: 'sovereign-symbolic-v1',
		version: 1,
		track: 'symbolic',
		scope: 'sovereign',
		bars: Object.freeze([cleanBar]),
		grades: Object.freeze([
			{
				tier: 'verified' as const,
				origins: Object.freeze(['symbolic'] as const),
				bars: Object.freeze([]),
				share: FOUNDRY_SHARES.symbolic.verified,
			},
			{
				tier: 'audited' as const,
				origins: Object.freeze(['human'] as const),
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

function tallyChunkRecords(
	parsedRows: ReadonlyArray<Record<string, unknown>>,
	summary: { count: number; clean: number },
): void {
	for (const raw of parsedRows) {
		const rec = parseFoundryRecord(raw)
		if (rec === undefined) continue
		summary.count += 1
		if (computeHygieneMetrics(rec)['hygiene.total'] === 0) {
			summary.clean += 1
		}
	}
}

describe('Foundry F-2 contracts, hygiene, lineage, admission, and streaming ingest', () => {
	it('brands FoundryError distinctly from plain or spoofing Error instances', () => {
		const branded = new FoundryError('Digest verification failed.', {
			code: 'DIGEST',
			context: { id: DIGEST_A },
		})
		expect(isFoundryError(branded)).toBe(true)
		expect(branded.code).toBe('DIGEST')

		const plain = new Error('Plain lookalike')
		expect(isFoundryError(plain)).toBe(false)
		expect(isFoundryError({ code: 'DIGEST', message: 'spoof' })).toBe(false)
	})

	it('validates enum literals, records, policies, and parsers consistently', async () => {
		expect(isFoundryTrack('symbolic')).toBe(true)
		expect(isFoundryTrack('invalid')).toBe(false)
		expect(isFoundryScope('sovereign')).toBe(true)
		expect(isFoundryOrigin('human')).toBe(true)
		expect(isFoundryOperation('paraphrase')).toBe(true)
		expect(isFoundryFormat('table')).toBe(true)
		expect(isFoundryTier('verified')).toBe(true)
		expect(isFoundryHygiene('mojibake')).toBe(true)
		expect(isFoundryRevocation('tombstone' in FOUNDRY_CONTRACTS ? 'burned' : 'burned')).toBe(true)

		const rec = await makeSignedRecord()
		expect(isFoundryRecord(rec)).toBe(true)
		expect(parseFoundryRecord(JSON.stringify(rec))).toEqual(rec)
		expect(parseFoundryRecord('{"not":"valid"}')).toBeUndefined()
		expect(renderRecordId(rec.id)).toHaveLength(FOUNDRY_ID_WIDTH)

		const hygiene = createHygieneScorer()
		const policy = makeSymbolicPolicy(hygiene)
		expect(isFoundryPolicy(policy)).toBe(true)
		expect(parseFoundryPolicy(policy)).toEqual(policy)

		const tokScorer = createTokenScorer(createMockTokenizer())
		const tokenScore = await tokScorer.score(rec)
		expect(tokenScore.metrics['tokens.total']).toBeGreaterThan(0)
	})

	it('detects all hygiene dimensions accurately with scanHygiene and HygieneScorer', async () => {
		expect(scanHygiene('   ').map((f) => f.code)).toEqual(['empty'])

		const dirty =
			'Bad\uFFFDtext\u0007<b>tag</b> All rights reserved repeat repeat repeat repeat   space \u4E2D <|bos|> sealed-l37 tail...'
		const findings = scanHygiene(dirty)
		const codes = new Set(findings.map((entry) => entry.code))
		for (const expectedCode of [
			'mojibake',
			'control',
			'markup',
			'boilerplate',
			'repetition',
			'truncation',
			'spacing',
			'foreign',
			'marker',
			'leak',
		]) {
			expect(codes.has(expectedCode)).toBe(true)
		}
		const first = findings[0]
		expect(first).toBeDefined()
		if (first === undefined) throw new Error('Expected at least one hygiene finding')
		expect(describeFinding(first)).toContain(first.code)

		const scorer = createHygieneScorer()
		const cleanRec = await makeSignedRecord({
			prompt: 'Invoice #104 issued 2026-12-10 total 450 USD.',
			completion: '{"total":450,"abstain":false}',
		})
		const metrics = computeHygieneMetrics(cleanRec)
		expect(metrics['hygiene.total']).toBe(0)
		expect(scorer.score(cleanRec)).toEqual({ metrics, findings: [] })
	})

	it('enforces SPDX scopes, ancestor lineage integrity, and inherited tombstones', async () => {
		expect(inferLicenceScope('MIT')).toBe('sovereign')
		expect(inferLicenceScope('CC-BY-SA-4.0')).toBe('adapter')
		expect(inferLicenceScope('CC-BY-NC-4.0')).toBe('evaluation')
		expect(inferLicenceScope('Unknown-Proprietary')).toBeUndefined()

		expect(matchesFoundryScope('sovereign', 'sovereign')).toBe(true)
		expect(matchesFoundryScope('adapter', 'sovereign')).toBe(false)
		expect(matchesFoundryScope('adapter', 'adapter')).toBe(true)

		const root = await makeSignedRecord()
		const child = await makeSignedRecord({
			parent: root.id,
			transform: {
				operation: 'clean',
				generator: 'foundry-cleaner',
				version: '1.0.0',
				date: '2026-12-14',
			},
			completion: '{"amount":120,"abstain":false,"verified":true}',
		})
		const copyleftChild = await makeSignedRecord({
			origin: 'model',
			source: {
				name: 'copyleft-corpus',
				locator: 'local://copyleft/v1',
				digest: DIGEST_B,
				date: '2026-12-14',
				licence: { identifier: 'CC-BY-SA-4.0', evidence: 'Repo LICENSE file' },
			},
			group: 'group-2',
		})

		const hygiene = createHygieneScorer()
		const policy = makeSymbolicPolicy(hygiene)
		const foundry = createFoundry({ policy, date: '2026-12-14', scorers: [hygiene] })

		expect(await foundry.add(root)).toBe(true)
		expect(await foundry.add(root)).toBe(false)
		expect(await foundry.add(child)).toBe(true)
		expect(await foundry.add(copyleftChild)).toBe(true)

		const unreadDecision = await foundry.admit(child.id)
		expect(unreadDecision.tier).toBeUndefined()
		expect(unreadDecision.reasons.some((r) => r.cause === 'unread')).toBe(true)
		expect(isFoundryAdmission(unreadDecision)).toBe(true)

		await foundry.score(root.id)
		const childObs = await foundry.score(child.id)
		expect(isFoundryObservation(childObs[0])).toBe(true)
		expect(parseFoundryObservation(childObs[0])).toEqual(childObs[0])

		const childAdmitted = await foundry.admit(child.id)
		expect(childAdmitted.tier).toBe('verified')

		const copyleftDecision = await foundry.admit(copyleftChild.id)
		expect(copyleftDecision.tier).toBeUndefined()
		expect(copyleftDecision.reasons.some((r) => r.cause === 'licence')).toBe(true)

		const line = collectLineage(child.id, (id) => foundry.record(id))
		expect(line.map((r) => r.id)).toEqual([root.id, child.id])

		const tombstone = {
			record: root.id,
			revocation: 'defect' as const,
			evidence: 'Synthetic corruption test',
			date: '2026-12-14',
		}
		expect(isFoundryTombstone(tombstone)).toBe(true)
		expect(parseFoundryTombstone(tombstone)).toEqual(tombstone)
		expect(foundry.revoke(tombstone)).toBe(true)

		const revokedDecision = await foundry.admit(child.id)
		expect(revokedDecision.tier).toBeUndefined()
		expect(revokedDecision.reasons.some((r) => r.cause === 'tombstone')).toBe(true)

		const directMap = new Map([[root.id, childAdmitted]])
		expect(filterAdmitted([root, child], directMap)).toEqual([root])

		const offlineDecision = computeAdmission(child, policy, {
			ancestors: [root],
			observations: childObs,
			tombstones: [],
		})
		expect(offlineDecision.tier).toBe('verified')
	})

	it('assembles quota-compliant chunks, manifests, provenance, CSV attribution, and enforced look receipts', async () => {
		const hygiene = createHygieneScorer()
		const policy = makeSymbolicPolicy(hygiene)
		const policyDigest = await computePolicyDigest(policy)
		const recA = await makeSignedRecord({ group: 'cluster-1' })
		const recB = await makeSignedRecord({
			completion: '{"amount":250,"abstain":false}',
			group: 'cluster-2',
		})

		const prov = recordToProvenance(recA)
		checkRowProvenance(prov)
		expect(recordToRow(recA).group).toBe('cluster-1')
		expect(renderAttribution([recA, recB])).toContain('synthetic-contracts')

		const chunk = await buildChunk(
			[
				{ record: recA.id, tier: 'verified', tokens: 64, group: 'cluster-1' },
				{ record: recB.id, tier: 'verified', tokens: 64, group: 'cluster-2' },
			],
			policy,
			{ budget: 128, seed: 42 },
		)
		expect(isFoundryChunk(chunk)).toBe(true)
		expect(chunk.records).toHaveLength(2)
		expect(chunk.groups).toBe(2)

		const manifest = await buildFoundryManifest({
			policy: policyDigest,
			tokenizer: DIGEST_C,
			seed: 42,
			chunks: [chunk],
			overlaps: [],
		})
		expect(isFoundryManifest(manifest)).toBe(true)
		expect(parseFoundryManifest(manifest)).toEqual(manifest)

		const receipt = await buildReceipt({
			manifests: [manifest.digest],
			base: DIGEST_D,
			checkpoint: DIGEST_B,
			config: DIGEST_C,
			seed: 42,
			dev: { suite: DIGEST_A, rows: 100, score: 0.99, unsafe: 0 },
			keep: { suite: DIGEST_B, rows: 100, score: 0.98, unsafe: 0 },
			looks: 0,
			traces: [{ chunk: chunk.digest, delta: 0.02, alignment: 0.88 }],
		})
		expect(isFoundryReceipt(receipt)).toBe(true)
		expect(parseFoundryReceipt(receipt)).toEqual(receipt)

		await expect(
			buildReceipt({
				manifests: [manifest.digest],
				base: DIGEST_D,
				checkpoint: DIGEST_B,
				config: DIGEST_C,
				seed: 42,
				dev: { suite: DIGEST_A, rows: 100, score: 0.99, unsafe: 0 },
				keep: { suite: DIGEST_B, rows: 100, score: 0.98, unsafe: 0 },
				looks: FOUNDRY_LOOK_LIMIT + 1,
				traces: [],
			}),
		).rejects.toThrow(/exceeds limit/u)
	})

	it('streams 100,000 NDJSON records through createNDJSONParser within < 32 MiB heap delta', async () => {
		const template = await makeSignedRecord()
		const parser = createNDJSONParser({ strict: true })
		const singleLine = `${JSON.stringify(template)}\n`
		const linesPerChunk = 1000
		const chunkText = singleLine.repeat(linesPerChunk)
		const totalChunks = 100

		const summary = { count: 0, clean: 0 }
		const baseHeap = process.memoryUsage().heapUsed
		const peakState = { maxDelta: 0 }

		for (let i = 0; i < totalChunks; i += 1) {
			const parsedRows = parser.parse(chunkText)
			tallyChunkRecords(parsedRows, summary)
			peakState.maxDelta = Math.max(peakState.maxDelta, process.memoryUsage().heapUsed - baseHeap)
		}
		const tail = parser.flush()
		expect(tail).toHaveLength(0)
		expect(summary.count).toBe(100_000)
		expect(summary.clean).toBe(100_000)
		expect(peakState.maxDelta).toBeLessThan(32 * 1024 * 1024)
	})
})
