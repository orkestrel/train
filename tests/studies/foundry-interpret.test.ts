import type {
	FoundryPolicy,
	FoundryRecord,
	FoundryRecordInput,
} from '../../studies/foundry/index.ts'
import { captureError } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	allowedLicencesForScope,
	checkCleanLowShare,
	classifyDiagnosticBucket,
	computeHygieneConfigDigest,
	computeInterpretConfigDigest,
	computeRecordDigest,
	countDiagnosticBuckets,
	createFoundry,
	createHygieneScorer,
	createInterpretScorer,
	FOUNDRY_HYGIENE_CONFIG,
	FOUNDRY_HYGIENE_VERSION,
	FOUNDRY_INTERPRET_CONFIG,
	FOUNDRY_INTERPRET_COVERAGE,
	FOUNDRY_INTERPRET_LENGTH,
	FOUNDRY_INTERPRET_VERSION,
	FoundryError,
	isFoundryDiagnosticBucket,
	isFoundryError,
	scanHygiene,
} from '../../studies/foundry/index.ts'

async function makeInterpretRecord(
	overrides: Partial<FoundryRecordInput> = {},
): Promise<FoundryRecord> {
	const input: FoundryRecordInput = {
		transform: overrides.transform ?? {
			operation: 'import',
			generator: 'foundry-interpret-test',
			version: '1.0.0',
			date: '2026-12-16',
		},
		origin: overrides.origin ?? 'symbolic',
		source: overrides.source ?? {
			name: 'interpret-test-src',
			locator: 'local://foundry/interpret-test',
			digest: 'a'.repeat(64),
			date: '2026-12-16',
			licence: { identifier: 'LicenseRef-US-Gov-PD', evidence: '17 U.S.C. s.105' },
		},
		format: overrides.format ?? 'record',
		...(overrides.prompt !== undefined ? { prompt: overrides.prompt } : {}),
		completion: overrides.completion ?? ' {"berth": 120, "abstain": false}',
		...(overrides.group !== undefined ? { group: overrides.group } : {}),
	}
	const id = await computeRecordDigest(input)
	return Object.freeze({ id, ...input })
}

describe('Foundry InterpretScorer & Hygiene 1.1.0 contracts', () => {
	it('recomputes hygiene 1.1.0 and interpret 1.0.0 config digests and validates options', async () => {
		const hygieneDigest = await computeHygieneConfigDigest(FOUNDRY_HYGIENE_VERSION)
		expect(hygieneDigest).toBe(FOUNDRY_HYGIENE_CONFIG)

		const interpretDigest = await computeInterpretConfigDigest({
			version: FOUNDRY_INTERPRET_VERSION,
			coverage: FOUNDRY_INTERPRET_COVERAGE,
			length: FOUNDRY_INTERPRET_LENGTH,
		})
		expect(interpretDigest).toBe(FOUNDRY_INTERPRET_CONFIG)

		const scorer = createInterpretScorer()
		expect(scorer.name).toBe('interpret')
		expect(scorer.version).toBe(FOUNDRY_INTERPRET_VERSION)
		expect(scorer.config).toBe(FOUNDRY_INTERPRET_CONFIG)

		expect(() => createInterpretScorer({ coverage: 0.75 })).toThrow(FoundryError)
		expect(() => createInterpretScorer({ length: 1024 })).toThrow(FoundryError)
		expect(() => createInterpretScorer({ length: FOUNDRY_INTERPRET_LENGTH + 1 })).toThrow(
			FoundryError,
		)
		expect(() => createInterpretScorer({ coverage: 1.5, config: 'b'.repeat(64) })).toThrow(
			FoundryError,
		)

		const customConfig = await computeInterpretConfigDigest({ coverage: 0.75, length: 4096 })
		const custom = createInterpretScorer({ coverage: 0.75, length: 4096, config: customConfig })
		expect(custom.config).toBe(customConfig)
	})

	it('fails closed on empty or oversized inputs and scores declarations accurately', async () => {
		const scorer = createInterpretScorer()

		const emptyRec = await makeInterpretRecord({ prompt: '   \n  ', completion: '{}' })
		const emptyScore = await scorer.score(emptyRec)
		expect(emptyScore.metrics['interpret.refused']).toBe(1)
		expect(emptyScore.metrics['interpret.coverage']).toBe(0)
		expect(emptyScore.metrics['interpret.high']).toBe(0)
		expect(emptyScore.metrics['interpret.unexplained']).toBe(1)

		const hugePrompt = 'amount = 10 meters '.repeat(2500)
		expect(hugePrompt.length > FOUNDRY_INTERPRET_LENGTH).toBe(true)
		const hugeRec = await makeInterpretRecord({ prompt: hugePrompt })
		const hugeScore = await scorer.score(hugeRec)
		expect(hugeScore.metrics['interpret.refused']).toBe(1)
		expect(hugeScore.metrics['interpret.high']).toBe(0)

		const goodRec = await makeInterpretRecord({
			prompt: 'Schema: berth=number\nDocument:\nberth = 120 meters\ndraft = 14.5 meters',
		})
		const goodScore = await scorer.score(goodRec)
		expect(goodScore.metrics['interpret.refused']).toBe(0)
		expect(goodScore.metrics['interpret.numbers']).toBeGreaterThanOrEqual(2)
		expect(goodScore.metrics['interpret.declarations']).toBeGreaterThanOrEqual(2)
		expect(goodScore.metrics['interpret.coverage']).toBe(1)
		expect(goodScore.metrics['interpret.unexplained']).toBe(0)
		expect(goodScore.metrics['interpret.high']).toBe(1)

		const zeroNumRec = await makeInterpretRecord({
			prompt: 'Document: inspection pending without numeric readings',
		})
		const zeroScore = await scorer.score(zeroNumRec)
		expect(zeroScore.metrics['interpret.refused']).toBe(0)
		expect(zeroScore.metrics['interpret.numbers']).toBe(0)
		expect(zeroScore.metrics['interpret.coverage']).toBe(0)
		expect(zeroScore.metrics['interpret.high']).toBe(0)
	})

	it('classifies orthogonal diagnostic buckets, enforces clean_low share, and refuses interpret policy bars', () => {
		expect(classifyDiagnosticBucket(true, true)).toBe('clean_high')
		expect(classifyDiagnosticBucket(true, false)).toBe('clean_low')
		expect(classifyDiagnosticBucket(false, true)).toBe('dirty_high')
		expect(classifyDiagnosticBucket(false, false)).toBe('dirty_low')
		expect(isFoundryDiagnosticBucket('clean_low')).toBe(true)
		expect(isFoundryDiagnosticBucket('unknown')).toBe(false)

		const counts = countDiagnosticBuckets([
			{ clean: true, high: true },
			{ clean: true, high: false },
			{ clean: false, high: true },
			{ clean: false, high: false },
		])
		expect(counts).toStrictEqual({ clean_high: 1, clean_low: 1, dirty_high: 1, dirty_low: 1 })
		expect(checkCleanLowShare(20, 100, 18, 100)).toBe(true)
		expect(checkCleanLowShare(20, 100, 17, 100)).toBe(false)

		const badPolicy: FoundryPolicy = {
			name: 'bad-interpret-bar-policy',
			version: 1,
			track: 'symbolic',
			scope: 'sovereign',
			bars: [
				{
					scorer: 'interpret',
					version: FOUNDRY_INTERPRET_VERSION,
					config: FOUNDRY_INTERPRET_CONFIG,
					metric: 'interpret.high',
					floor: 1,
					ceiling: 1,
				},
			],
			grades: [],
		}
		const captured = captureError(() => createFoundry({ policy: badPolicy, date: '2026-12-16' }))
		expect(isFoundryError(captured) && captured.code).toBe('ARGUMENT')
	})

	it('catches hex mojibake residue while sparing 2018/2019 years and admits CDLA/US-Gov-PD sovereign licences', async () => {
		expect(
			scanHygiene('Quoted 201cvalue201d cost 20ac50 or a0million today.').filter(
				(f) => f.code === 'mojibake',
			),
		).toHaveLength(4)
		expect(scanHygiene('Reported in 2018 and 2019 fiscal filings without mojibake.')).toHaveLength(
			0,
		)

		const sov = allowedLicencesForScope('sovereign')
		expect(sov).toContain('CDLA-Permissive-1.0')
		expect(sov).toContain('CDLA-Permissive-2.0')
		expect(sov).toContain('LicenseRef-US-Gov-PD')

		const hygiene = createHygieneScorer()
		expect(hygiene.version).toBe(FOUNDRY_HYGIENE_VERSION)
		expect(hygiene.config).toBe(FOUNDRY_HYGIENE_CONFIG)
		const dirtyRec = await makeInterpretRecord({ prompt: 'Bad 201ctoken' })
		const dirtyScore = await hygiene.score(dirtyRec)
		expect(dirtyScore.metrics['hygiene.mojibake']).toBe(1)
	})
})
