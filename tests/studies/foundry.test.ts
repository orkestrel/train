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
	FOUNDRY_HYGIENE_CONFIG,
	FOUNDRY_HYGIENE_VERSION,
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
	scanFoundryRecordHygiene,
	scanHygiene,
} from '../../studies/foundry/index.ts'
import { createTableBackbone } from '../setup.js'

const DIGEST_A = 'a'.repeat(64)
const DIGEST_B = 'b'.repeat(64)
const DIGEST_C = 'c'.repeat(64)
const DIGEST_D = 'd'.repeat(64)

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
	return Object.freeze({
		name: 'sovereign-symbolic-v1',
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

describe('Foundry F-2 contracts, hygiene, lineage, admission, quotas, and streaming ingest', () => {
	it('brands FoundryError distinctly and validates constructor options through resolveOptions', () => {
		const branded = new FoundryError('Digest verification failed.', {
			code: 'DIGEST',
			context: { id: DIGEST_A },
		})
		expect(isFoundryError(branded)).toBe(true)
		expect(branded.code).toBe('DIGEST')
		expect(isFoundryError(new Error('Plain lookalike'))).toBe(false)
		expect(isFoundryError({ code: 'DIGEST', message: 'spoof' })).toBe(false)

		const hygiene = createHygieneScorer()
		const policy = makeSymbolicPolicy(hygiene)
		expect(() =>
			Reflect.apply(createFoundry, undefined, [{ policy, date: '2026-12-14', extraFlag: true }]),
		).toThrow(/unknown|unexpected|extraFlag/iu)
		const tok = createTableBackbone([]).tokenizer
		expect(() => Reflect.apply(createTokenScorer, undefined, [null])).toThrow(/TokenizerInterface/u)
		expect(() => Reflect.apply(createTokenScorer, undefined, [tok, { unknownKey: 1 }])).toThrow(
			/unknown|unexpected|unknownKey/iu,
		)
	})

	it('validates enum literals, records, policies, parsers, and TokenScorer through shared tokenizer', async () => {
		expect(isFoundryTrack('symbolic')).toBe(true)
		expect(isFoundryTrack('invalid')).toBe(false)
		expect(isFoundryScope('sovereign')).toBe(true)
		expect(isFoundryOrigin('human')).toBe(true)
		expect(isFoundryOperation('paraphrase')).toBe(true)
		expect(isFoundryFormat('table')).toBe(true)
		expect(isFoundryTier('verified')).toBe(true)
		expect(isFoundryHygiene('mojibake')).toBe(true)
		expect(isFoundryRevocation('burned')).toBe(true)

		const rec = await makeSignedRecord()
		expect(isFoundryRecord(rec)).toBe(true)
		expect(parseFoundryRecord(JSON.stringify(rec))).toEqual(rec)
		expect(parseFoundryRecord('{"not":"valid"}')).toBeUndefined()
		expect(renderRecordId(rec.id)).toHaveLength(FOUNDRY_ID_WIDTH)

		const hygiene = createHygieneScorer()
		const policy = makeSymbolicPolicy(hygiene)
		expect(isFoundryPolicy(policy)).toBe(true)
		expect(parseFoundryPolicy(policy)).toEqual(policy)

		const sharedTokenizer = createTableBackbone([]).tokenizer
		const tokScorer = createTokenScorer(sharedTokenizer)
		const tokenScore = await tokScorer.score(rec)
		expect(tokenScore.metrics['tokens.total']).toBeGreaterThan(0)
	})

	it('detects all hygiene dimensions including empty completions under non-empty prompts', async () => {
		expect(scanHygiene('   ').map((f) => f.code)).toEqual(['empty'])

		const emptyCompRec = await makeSignedRecord({
			prompt: 'Invoice #99 total due.',
			completion: '   ',
		})
		const emptyCompFindings = scanFoundryRecordHygiene(emptyCompRec)
		expect(emptyCompFindings.some((f) => f.code === 'empty')).toBe(true)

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

	it('enforces DIGEST/LINEAGE rejections, deep immutability, latest observe precedence, grade fallback, and lifecycle', async () => {
		expect(inferLicenceScope('MIT')).toBe('sovereign')
		expect(inferLicenceScope('CC-BY-SA-4.0')).toBe('adapter')
		expect(inferLicenceScope('CC-BY-NC-4.0')).toBe('evaluation')
		expect(inferLicenceScope('Unknown-Proprietary')).toBeUndefined()
		expect(matchesFoundryScope('sovereign', 'sovereign')).toBe(true)
		expect(matchesFoundryScope('adapter', 'sovereign')).toBe(false)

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
		const basePolicy = makeSymbolicPolicy(hygiene)
		const policyWithTierBar: FoundryPolicy = Object.freeze({
			...basePolicy,
			grades: Object.freeze([
				{
					tier: 'verified' as const,
					origins: Object.freeze(['symbolic'] as const),
					bars: Object.freeze([
						{
							scorer: 'hygiene',
							version: FOUNDRY_HYGIENE_VERSION,
							config: FOUNDRY_HYGIENE_CONFIG,
							metric: 'length.completion',
							floor: 999,
						},
					]),
					share: FOUNDRY_SHARES.symbolic.verified,
				},
				...basePolicy.grades.slice(1),
			]),
		})

		const foundry = createFoundry({
			policy: policyWithTierBar,
			date: '2026-12-14',
			scorers: [hygiene],
		})

		// Digest mismatch, self-parent, 2-node cycle, and missing-parent LINEAGE rejections
		await expect(foundry.add({ ...root, id: DIGEST_B })).rejects.toThrow(/digest mismatch/iu)
		await expect(foundry.add({ ...root, parent: root.id })).rejects.toThrow(/Self-parent/u)
		expect(() =>
			collectLineage(root.id, (id) =>
				id === root.id ? { ...root, parent: child.id } : { ...child, parent: root.id },
			),
		).toThrow(/cycle/iu)
		const orphan = await makeSignedRecord({ parent: DIGEST_D })
		await expect(foundry.add(orphan)).rejects.toThrow(/Missing parent/u)

		expect(await foundry.add(root)).toBe(true)
		expect(await foundry.add(root)).toBe(false)
		expect(await foundry.add(child)).toBe(true)
		expect(await foundry.add(copyleftChild)).toBe(true)
		expect(foundry.records()).toHaveLength(3)

		// Verify deep freeze on nested source
		const storedRoot = foundry.record(root.id)
		expect(Object.isFrozen(storedRoot?.source.licence)).toBe(true)

		// observe returns false on unknown record
		expect(
			foundry.observe({
				record: DIGEST_D,
				scorer: 'hygiene',
				version: '1.0.0',
				config: DIGEST_A,
				date: '2026-12-14',
				metrics: { 'hygiene.total': 0 },
				findings: [],
			}),
		).toBe(false)

		const unreadDecision = await foundry.admit(child.id)
		expect(unreadDecision.tier).toBeUndefined()
		expect(unreadDecision.reasons.some((r) => r.cause === 'unread')).toBe(true)
		expect(isFoundryAdmission(unreadDecision)).toBe(true)

		// Latest observation overrides earlier failing observation
		expect(
			foundry.observe({
				record: root.id,
				scorer: hygiene.name,
				version: hygiene.version,
				config: hygiene.config,
				date: '2026-12-14',
				metrics: { 'hygiene.total': 5, 'length.completion': 10 },
				findings: [],
			}),
		).toBe(true)
		expect((await foundry.admit(root.id)).tier).toBeUndefined()

		await foundry.score(root.id)
		const childObs = await foundry.score(child.id)
		expect(isFoundryObservation(childObs[0])).toBe(true)
		expect(parseFoundryObservation(childObs[0])).toEqual(childObs[0])

		// Grade fallback: verified bar (floor 999) fails -> falls through to audited!
		const rootAdmitted = await foundry.admit(root.id)
		expect(rootAdmitted.tier).toBe('audited')
		const childAdmitted = await foundry.admit(child.id)
		expect(childAdmitted.tier).toBe('audited')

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

		expect(filterAdmitted([root, child], new Map([[root.id, rootAdmitted]]))).toEqual([root])

		// Foundry.assemble + clear
		const cleanOnly = createFoundry({ policy: basePolicy, date: '2026-12-14', scorers: [hygiene] })
		await cleanOnly.add(root)
		await cleanOnly.score(root.id)
		const assembled = await cleanOnly.assemble({ budget: 100, seed: 7 })
		expect(assembled.records).toEqual([root.id])
		cleanOnly.clear()
		expect(cleanOnly.records()).toHaveLength(0)

		const offlineDecision = computeAdmission(child, basePolicy, {
			ancestors: [root],
			observations: childObs,
			tombstones: [],
		})
		expect(offlineDecision.tier).toBe('verified')
	})

	it('assembles quota-compliant chunks, enforces QUOTA failures, manifests, attribution, and look limits', async () => {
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

		// Replay cap never bypassed on 1st replay item; QUOTA enforced cleanly
		await expect(
			buildChunk([{ record: recA.id, tier: 'synthetic', tokens: 64, group: 'cluster-1' }], policy, {
				budget: 128,
				seed: 42,
			}),
		).rejects.toThrow(/quota/iu)

		await expect(
			buildChunk([{ record: recA.id, tier: 'verified', tokens: 64 }], policy, {
				budget: 128,
				seed: 42,
				replay: { records: [recA.id], share: 1.5 },
			}),
		).rejects.toThrow(/Replay share/u)

		const chunk = await buildChunk(
			[
				{ record: recA.id, tier: 'verified', tokens: 64, group: 'cluster-1' },
				{ record: recB.id, tier: 'verified', tokens: 64, group: 'cluster-2' },
			],
			policy,
			{ budget: 128, seed: 42, replay: { records: [recA.id], share: 0.25 } },
		)
		expect(isFoundryChunk(chunk)).toBe(true)
		expect(chunk.replay).toHaveLength(0)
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

	it('streams 100,000 NDJSON records through createNDJSONParser within < 32 MiB steady-state heap delta', async () => {
		const template = await makeSignedRecord()
		const parser = createNDJSONParser({ strict: true })
		const singleLine = `${JSON.stringify(template)}\n`
		const linesPerChunk = 250
		const chunkText = singleLine.repeat(linesPerChunk)
		const totalChunks = 400

		const summary = { count: 0, clean: 0 }
		const baseHeap = process.memoryUsage().heapUsed
		const peakState = { maxDelta: 0 }
		const chunksPerWave = 40
		const waveCount = totalChunks / chunksPerWave

		for (let wave = 0; wave < waveCount; wave += 1) {
			for (let j = 0; j < chunksPerWave; j += 1) {
				const parsedRows = parser.parse(chunkText)
				for (const raw of parsedRows) {
					const rec = parseFoundryRecord(raw)
					summary.count += rec === undefined ? 0 : 1
					summary.clean +=
						rec !== undefined && computeHygieneMetrics(rec)['hygiene.total'] === 0 ? 1 : 0
				}
			}
			await new Promise((resolveTick) => setTimeout(resolveTick, 0))
			peakState.maxDelta = Math.max(peakState.maxDelta, process.memoryUsage().heapUsed - baseHeap)
		}
		const tail = parser.flush()
		expect(tail).toHaveLength(0)
		expect(summary.count).toBe(100_000)
		expect(summary.clean).toBe(100_000)
		expect(peakState.maxDelta).toBeLessThan(32 * 1024 * 1024)
	})

	it('enforces Blueprint Step-5 model lineage requiring a verified ancestor through Foundry.admit', async () => {
		const hygiene = createHygieneScorer()
		const policy = makeSymbolicPolicy(hygiene)
		const foundry = createFoundry({ policy, date: '2026-12-15', scorers: [hygiene] })

		const verifiedParent = await makeSignedRecord({
			origin: 'symbolic',
			completion: '{"amount":200,"abstain":false}',
			group: 'lineage-verified',
		})
		const auditedParent = await makeSignedRecord({
			origin: 'human',
			completion: '{"amount":210,"abstain":false}',
			group: 'lineage-audited',
		})
		const orphanModel = await makeSignedRecord({
			origin: 'model',
			completion: '{"amount":220,"abstain":false}',
			group: 'lineage-orphan-model',
		})
		const modelFromAudited = await makeSignedRecord({
			parent: auditedParent.id,
			origin: 'model',
			transform: {
				operation: 'paraphrase',
				generator: 'qwen-paraphrase',
				version: '1.0.0',
				date: '2026-12-15',
			},
			completion: '{"amount":210,"abstain":false}',
			group: 'lineage-model-audited',
		})
		const modelFromVerified = await makeSignedRecord({
			parent: verifiedParent.id,
			origin: 'model',
			transform: {
				operation: 'paraphrase',
				generator: 'qwen-paraphrase',
				version: '1.0.0',
				date: '2026-12-15',
			},
			completion: '{"amount":200,"abstain":false}',
			group: 'lineage-model-verified',
		})

		await foundry.add(verifiedParent)
		await foundry.add(auditedParent)
		await foundry.add(orphanModel)
		await foundry.add(modelFromAudited)
		await foundry.add(modelFromVerified)
		for (const rec of [
			verifiedParent,
			auditedParent,
			orphanModel,
			modelFromAudited,
			modelFromVerified,
		]) {
			await foundry.score(rec.id)
		}

		expect((await foundry.admit(verifiedParent.id)).tier).toBe('verified')
		expect((await foundry.admit(auditedParent.id)).tier).toBe('audited')

		const orphanDecision = await foundry.admit(orphanModel.id)
		expect(orphanDecision.tier).toBeUndefined()
		expect(orphanDecision.reasons.some((r) => r.cause === 'lineage')).toBe(true)

		const auditedChildDecision = await foundry.admit(modelFromAudited.id)
		expect(auditedChildDecision.tier).toBeUndefined()
		expect(auditedChildDecision.reasons.some((r) => r.cause === 'lineage')).toBe(true)

		const verifiedChildDecision = await foundry.admit(modelFromVerified.id)
		expect(verifiedChildDecision.tier).toBe('synthetic')
		expect(verifiedChildDecision.reasons).toHaveLength(0)
	})
})
