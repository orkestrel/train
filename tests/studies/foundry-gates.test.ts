import type { FinetunerRowEvent } from '@orkestrel/train'
import type { FoundryChunk, FoundryRecord } from '../../studies/foundry/index.ts'
import { isInferError } from '@orkestrel/infer'
import { scanNumbers } from '@orkestrel/interpret'
import { captureError, captureProduction } from '@orkestrel/test'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	allowedLicencesForScope,
	assertFoundryNoOverlap,
	assertFoundryScopeLicence,
	assertSealedLedgersUnchanged,
	buildReceipt,
	checkFoundrySemanticDrift,
	computeFoundryTraces,
	computeRecordDigest,
	deduplicateFoundryRecords,
	FOUNDRY_LOOK_LIMIT,
	FoundryError,
	isFoundryError,
	runFoundryK2OffGpu,
	runFoundryK3OffGpu,
	runFoundryK4OffGpu,
	runFoundryK6OffGpu,
	scanFoundryOverlap,
	streamFoundryRows,
} from '../../studies/foundry/index.ts'
import { extractRevisionSlotGroundedNumbers } from '../../studies/revision/helpers.ts'
import { buildTinyBase, createKernelBackwardHandle, extractCode } from '../setup.js'

describe('Foundry F-3 & F-4 off-GPU seams', () => {
	it('enforces scope licences synchronously and across streaming NDJSON reads with abort safety', async () => {
		expect(allowedLicencesForScope('sovereign')).not.toContain('GPL-3.0-only')
		expect(allowedLicencesForScope('adapter')).toContain('GPL-3.0-only')
		expect(allowedLicencesForScope('evaluation')).toContain('CC-BY-NC-4.0')

		const digest = 'a'.repeat(64)
		const input = {
			transform: {
				operation: 'import' as const,
				generator: 'foundry-test',
				version: '1.0.0',
				date: '2026-12-15',
			},
			origin: 'symbolic' as const,
			source: {
				name: 'copyleft-src',
				locator: 'local://copyleft',
				digest,
				date: '2026-12-15',
				licence: { identifier: 'GPL-3.0-only', evidence: 'SPDX' },
			},
			format: 'record' as const,
			prompt: 'draft = 10 meters',
			completion: ' {"draft": 10, "abstain": false}',
			group: 'g1',
		}
		const rec: FoundryRecord = Object.freeze({ id: await computeRecordDigest(input), ...input })

		expect(() => assertFoundryScopeLicence(rec, 'adapter')).not.toThrow()
		const refused = captureError(() => assertFoundryScopeLicence(rec, 'sovereign'))
		expect(isInferError(refused) && refused.code).toBe('ARGUMENT')

		const ndjson = [
			`${JSON.stringify({
				prompt: 'P1',
				completion: ' C1',
				provenance: {
					source: 's1',
					licence: 'MIT',
					generator: 'foundry-test',
					date: '2026-12-15',
					digest,
				},
			})}\n`,
		]
		const admitted = []
		for await (const row of streamFoundryRows(ndjson, 'sovereign')) {
			admitted.push(row)
		}
		expect(admitted).toHaveLength(1)

		const aborted = await captureProduction(async () => {
			for await (const row of streamFoundryRows(ndjson, 'sovereign', AbortSignal.abort())) {
				admitted.push(row)
			}
		})
		expect(extractCode(aborted)).toBe('ABORT')
	})

	it('scans overlap, deduplicates near-duplicates deterministically, and catches semantic drift', async () => {
		const digest = 'b'.repeat(64)
		const baseInput = {
			transform: {
				operation: 'import' as const,
				generator: 'foundry-test',
				version: '1.0.0',
				date: '2026-12-15',
			},
			origin: 'symbolic' as const,
			source: {
				name: 'overlap-src',
				locator: 'local://overlap',
				digest,
				date: '2026-12-15',
				licence: { identifier: 'MIT', evidence: 'SPDX' },
			},
			format: 'prose' as const,
			prompt: 'alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi',
			completion: ' ok',
			group: 'g1',
		}
		const r1: FoundryRecord = Object.freeze({
			id: await computeRecordDigest(baseInput),
			...baseInput,
		})
		const nearInput = {
			...baseInput,
			prompt: 'alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu omicron',
			group: 'g2',
		}
		const r2: FoundryRecord = Object.freeze({
			id: await computeRecordDigest(nearInput),
			...nearInput,
		})

		const cleanRes = scanFoundryOverlap([r1], {
			held: ['completely disjoint words covering unrelated domain clauses across separate files'],
		})
		expect(cleanRes.clean).toBe(true)

		const leakErr = captureError(() => assertFoundryNoOverlap([r1], { held: [baseInput.prompt] }))
		expect(leakErr instanceof FoundryError && leakErr.code).toBe('LEAK')

		const dedup = deduplicateFoundryRecords([r1, r2], {
			bands: 16,
			threshold: 0.7,
			signature: { permutations: 64, shingle: 3, seed: 0 },
		})
		expect(dedup.kept).toHaveLength(1)
		expect(dedup.dropped).toHaveLength(1)

		const okDrift = checkFoundrySemanticDrift(
			'Vessel recorded weight 38239 kg and clearance 6.4 meters under approved status.',
			'Approved filing states clearance of 6.4 meters with weight at 38239 kg.',
			(text) => extractRevisionSlotGroundedNumbers(text, scanNumbers),
			{ requiredTokens: ['approved'], forbiddenTokens: ['denied'] },
		)
		expect(okDrift.clean).toBe(true)

		const badNum = checkFoundrySemanticDrift(
			'Vessel recorded weight 38239 kg.',
			'Vessel recorded weight 3823 kg.',
			(text) => extractRevisionSlotGroundedNumbers(text, scanNumbers),
		)
		expect(badNum.clean).toBe(false)
		expect(badNum.reason).toBe('number_multiset')
	})

	it('computes causal traces from row telemetry and refuses over-limit receipt looks', async () => {
		const chunkGood: FoundryChunk = {
			digest: '1'.repeat(64),
			records: ['a'.repeat(64)],
			replay: [],
			tokens: { verified: 10, audited: 0, synthetic: 0 },
			groups: 1,
		}
		const chunkBad: FoundryChunk = {
			digest: '2'.repeat(64),
			records: ['b'.repeat(64)],
			replay: [],
			tokens: { verified: 10, audited: 0, synthetic: 0 },
			groups: 1,
		}
		const events: readonly FinetunerRowEvent[] = [
			{ step: 1, index: 0, loss: 0.1, count: 10, group: chunkGood.digest },
			{ step: 1, index: 1, loss: 5.0, count: 10, group: chunkBad.digest },
		]
		const traces = computeFoundryTraces({
			events,
			chunks: [chunkGood, chunkBad],
			preScore: 0.9,
			postScore: 0.91,
		})
		const goodTrace = traces.find((t) => t.chunk === chunkGood.digest)
		const badTrace = traces.find((t) => t.chunk === chunkBad.digest)
		expect((badTrace?.delta ?? 0) < (goodTrace?.delta ?? 0)).toBe(true)

		const lookErr: unknown = await buildReceipt({
			manifests: ['3'.repeat(64)],
			base: '4'.repeat(64),
			checkpoint: '5'.repeat(64),
			config: '6'.repeat(64),
			seed: 0,
			dev: { suite: '7'.repeat(64), rows: 10, score: 0.9, unsafe: 0 },
			keep: { suite: '8'.repeat(64), rows: 10, score: 0.9, unsafe: 0 },
			looks: FOUNDRY_LOOK_LIMIT + 1,
			traces,
		}).catch((caught: unknown) => caught)
		expect(isFoundryError(lookErr) && lookErr.code).toBe('LOOK')
	})

	it('passes K-6 (with live Finetuner row telemetry), K-3, K-4, and K-2 off-GPU gates', async () => {
		const baseBytes = buildTinyBase()
		const handle = await createKernelBackwardHandle(baseBytes)
		try {
			const k6 = await runFoundryK6OffGpu({
				streamCount: 500,
				backward: handle.backward,
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
			})
			expect(k6.checks).toStrictEqual({
				streamCountOk: true,
				streamHeapOk: true,
				disallowedLicenceBlocked: true,
				cleanOverlapZeroFp: true,
				plantedLeakCaught: true,
				nearDupCaught: true,
				finetunerTelemetryOk: true,
			})
			expect(k6.passed).toBe(true)
		} finally {
			await handle.destroy()
		}

		const k3 = await runFoundryK3OffGpu()
		expect(k3.unchanged).toBe(true)
		expect(k3.passed).toBe(true)
		expect(k3.metrics['cleanPassed']).toBe(200)
		expect(k3.metrics['driftRejected']).toBe(150)

		const k4 = await runFoundryK4OffGpu()
		expect(k4.unchanged).toBe(true)
		expect(k4.passed).toBe(true)

		const k2 = await runFoundryK2OffGpu()
		expect(k2.unchanged).toBe(true)
		expect(k2.passed).toBe(true)
	})

	it('validates sealed-look ledgers unchanged and refuses > limit or mutated hashes', () => {
		const dir = mkdtempSync(join(tmpdir(), 'foundry-looks-'))
		try {
			const ledger1 = join(dir, 'one.json')
			writeFileSync(ledger1, JSON.stringify([{ look: 1 }]), 'utf8')
			const snap = assertSealedLedgersUnchanged(undefined, [ledger1])
			expect(snap[ledger1]).toBeTypeOf('string')
			expect(() => assertSealedLedgersUnchanged(snap, [ledger1])).not.toThrow()

			writeFileSync(ledger1, JSON.stringify([{ look: 1 }, { look: 2 }]), 'utf8')
			const mutatedErr = captureError(() => assertSealedLedgersUnchanged(snap, [ledger1]))
			expect(isFoundryError(mutatedErr) && mutatedErr.code).toBe('LOOK')

			const overLimit = join(dir, 'three.json')
			writeFileSync(overLimit, JSON.stringify([{ look: 1 }, { look: 2 }, { look: 3 }]), 'utf8')
			const limitErr = captureError(() => assertSealedLedgersUnchanged(undefined, [overLimit]))
			expect(isFoundryError(limitErr) && limitErr.code).toBe('LOOK')
		} finally {
			rmSync(dir, { recursive: true, force: true })
		}
	})
})
