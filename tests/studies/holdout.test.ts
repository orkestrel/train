import type { TrainerSettings } from '@orkestrel/train'
import { isRecord, parseJSON } from '@orkestrel/contract'
import { isInferError } from '@orkestrel/infer'
import { captureError } from '@orkestrel/test'
import {
	assignFolds,
	checkFolds,
	checkRowProvenance,
	countFlips,
	isTrainerRow,
	scanSealedOverlap,
} from '@orkestrel/train'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	generateStudyHoldoutBundle,
	readStudyHoldoutFiles,
	readStudyHoldoutSealManifest,
	STUDY_HOLDOUT_DOMAINS,
	STUDY_HOLDOUT_KEEP_BOUND_CAP,
	STUDY_HOLDOUT_KEEP_DOMAINS,
	STUDY_HOLDOUT_KEEP_TOTAL,
	STUDY_HOLDOUT_KEEP_VERDICTS,
	STUDY_HOLDOUT_SEED,
	STUDY_HOLDOUT_TASKS,
	STUDY_HOLDOUT_TEST_DOMAINS,
	STUDY_HOLDOUT_UNSEEN_TOTAL,
	verifyStudyHoldoutSeal,
} from '../../studies/holdout/index.ts'
import { readStudySealedFiles, readStudySealManifest } from '../../studies/records/index.ts'
import { findStudyHostedMarkers } from '../../studies/shared/index.ts'
import { TRAIN_WORKSPACE_ROOT } from '../setupOllama.js'

const HOLDOUT_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/holdout')
const RECORDS_DIR = join(TRAIN_WORKSPACE_ROOT, 'studies/records')
const FOLD_SETTINGS: TrainerSettings = Object.freeze({
	depth: 1,
	labels: ['met', 'unmet'],
	target: undefined,
	folds: 5,
	repeats: 1,
	seed: 0,
	penalties: [0.1],
})

describe('Track B sealed studies/holdout (320 keep verdicts / 640 keep + 80 unseen, seed 20261208)', () => {
	it('reproduces every sealed holdout JSONL SHA-256 and manifest digest bit-for-bit', () => {
		const seal = readStudyHoldoutSealManifest(HOLDOUT_DIR)
		const regenerated = generateStudyHoldoutBundle(seal.seed)
		const diskFiles = readStudyHoldoutFiles(HOLDOUT_DIR, seal)

		expect(seal.seed).toBe(STUDY_HOLDOUT_SEED)
		expect(verifyStudyHoldoutSeal(seal, diskFiles)).toEqual([])
		expect(regenerated.seal).toEqual(seal)
		expect(seal.domains.test).toEqual(STUDY_HOLDOUT_TEST_DOMAINS)
		expect(seal.domains.keep).toEqual(STUDY_HOLDOUT_KEEP_DOMAINS)
		expect(seal.tasks).toEqual(STUDY_HOLDOUT_TASKS)
		expect(seal.counts.verdicts).toBe(STUDY_HOLDOUT_KEEP_VERDICTS)
		expect(seal.counts.keep).toBe(STUDY_HOLDOUT_KEEP_TOTAL)
		expect(seal.counts.unseen).toBe(STUDY_HOLDOUT_UNSEEN_TOTAL)
		expect(seal.counts.total).toBe(STUDY_HOLDOUT_KEEP_TOTAL + STUDY_HOLDOUT_UNSEEN_TOTAL)
		expect(Object.keys(seal.files).toSorted()).toEqual(['audit.jsonl', 'freight.jsonl'])
	})

	it('fails holdout seal verification when a planted control alters one byte or manifest digest', () => {
		const seal = readStudyHoldoutSealManifest(HOLDOUT_DIR)
		const diskFiles = readStudyHoldoutFiles(HOLDOUT_DIR, seal)
		const original = diskFiles['audit.jsonl']
		expect(original).toBeDefined()
		const mutated = Uint8Array.from(original ?? [])
		mutated[0] = (mutated[0] ?? 0) ^ 0x01

		const violations = verifyStudyHoldoutSeal(seal, { ...diskFiles, 'audit.jsonl': mutated })
		expect(violations.length).toBeGreaterThan(0)
		expect(violations.some((message) => message.includes('audit.jsonl SHA-256 mismatch'))).toBe(
			true,
		)

		const tampered = verifyStudyHoldoutSeal({ ...seal, digest: '0'.repeat(64) }, diskFiles)
		expect(tampered.some((message) => message.includes('Manifest digest mismatch'))).toBe(true)
	})

	it('proves zero 13-word overlap and zero id/group collisions against studies/records', () => {
		const holdoutBundle = generateStudyHoldoutBundle(STUDY_HOLDOUT_SEED)
		const holdoutRows = STUDY_HOLDOUT_DOMAINS.flatMap((domain) => holdoutBundle.rows[domain])

		const recordsSeal = readStudySealManifest(RECORDS_DIR)
		const recordsFiles = readStudySealedFiles(RECORDS_DIR, recordsSeal)
		const recordsRows = Object.entries(recordsFiles).flatMap(([name, raw]) =>
			Buffer.from(raw)
				.toString('utf8')
				.split('\n')
				.filter((line) => line.length > 0)
				.map((line) => {
					const parsed = parseJSON(line)
					return { file: name, parsed: isRecord(parsed) ? parsed : {} }
				}),
		)

		const recordsTexts = recordsRows.flatMap(({ parsed }) => [
			typeof parsed['prompt'] === 'string' ? parsed['prompt'] : '',
			typeof parsed['expected'] === 'string' ? parsed['expected'] : '',
			typeof parsed['target'] === 'string' ? parsed['target'] : '',
		])
		const holdoutTexts = holdoutRows.flatMap((row) => [row.prompt, row.state, row.expected])
		const overlap = scanSealedOverlap(holdoutTexts, recordsTexts, 13)
		expect(overlap.clean).toBe(true)
		expect(overlap.flagged).toEqual([])
		expect(overlap.matches).toEqual([])

		const recordIds = new Set(recordsRows.map(({ parsed }) => String(parsed['id'] ?? '')))
		const recordGroups = new Set(recordsRows.map(({ parsed }) => String(parsed['group'] ?? '')))
		for (const row of holdoutRows) {
			expect(recordIds.has(row.id)).toBe(false)
			expect(recordGroups.has(row.group)).toBe(false)
		}
	})

	it('checks provenance, group folds, keep N >= 320 verdict flip bounds, and zero hosted markers', () => {
		const seal = readStudyHoldoutSealManifest(HOLDOUT_DIR)
		const bundle = generateStudyHoldoutBundle(seal.seed)
		const allRows = STUDY_HOLDOUT_DOMAINS.flatMap((domain) => bundle.rows[domain])

		for (const row of allRows) {
			expect(() => checkRowProvenance(row.provenance)).not.toThrow()
			expect(isTrainerRow({ state: row.state, label: row.label, group: row.group })).toBe(true)
			expect(row.group.length).toBeGreaterThan(0)
		}

		for (const name of [...Object.keys(seal.files), 'seal.json']) {
			expect(findStudyHostedMarkers(readFileSync(join(HOLDOUT_DIR, name), 'utf8'))).toEqual([])
		}

		const strata = allRows.map((row) => (row.label === 'met' ? 0 : 1))
		const groups = allRows.map((row) => row.group)
		const assignment = assignFolds(strata, FOLD_SETTINGS.folds, seal.seed, groups)
		expect(() => checkFolds(assignment, strata, FOLD_SETTINGS, groups)).not.toThrow()

		const leaked = [...assignment]
		leaked[1] = ((assignment[0] ?? 0) + 1) % FOLD_SETTINGS.folds
		const leakErr = captureError(() => checkFolds(leaked, strata, FOLD_SETTINGS, groups))
		expect(isInferError(leakErr) && leakErr.code).toBe('ARGUMENT')

		const keepRows = bundle.rows.audit
		const keepVerdict = keepRows.filter((row) => row.task === 'verdict')
		expect(keepRows).toHaveLength(STUDY_HOLDOUT_KEEP_TOTAL)
		expect(keepVerdict).toHaveLength(STUDY_HOLDOUT_KEEP_VERDICTS)
		expect(bundle.rows.freight).toHaveLength(STUDY_HOLDOUT_UNSEEN_TOTAL)

		const labels = keepVerdict.map((row) => row.label)
		const zeroFlip = countFlips({ expected: labels, before: labels, after: labels })
		expect(zeroFlip.total).toBe(STUDY_HOLDOUT_KEEP_VERDICTS)
		expect(zeroFlip.negative).toBe(0)
		expect(zeroFlip.bound).toBeLessThanOrEqual(STUDY_HOLDOUT_KEEP_BOUND_CAP)

		const oneFlipAfter = labels.map((label, idx) =>
			idx === 0 ? (label === 'met' ? 'unmet' : 'met') : label,
		)
		const oneFlip = countFlips({ expected: labels, before: labels, after: oneFlipAfter })
		expect(oneFlip.negative).toBe(1)
		expect(oneFlip.bound).toBeGreaterThan(STUDY_HOLDOUT_KEEP_BOUND_CAP)
	})
})
