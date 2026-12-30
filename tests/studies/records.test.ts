import type { TrainerSettings } from '@orkestrel/train'
import { isRecord, parseJSON } from '@orkestrel/contract'
import { createBackbone, createThreadExecutor, isInferError } from '@orkestrel/infer'
import { createFileSource, createNodeThreadHost } from '@orkestrel/infer/server'
import { captureError } from '@orkestrel/test'
import {
	assignFolds,
	checkFolds,
	checkRowProvenance,
	countFlips,
	isTrainerRow,
} from '@orkestrel/train'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	generateStudyRecordsBundle,
	readStudyHeadroomReport,
	readStudySealedFiles,
	readStudySealManifest,
	scanStudySidePackageImports,
	STUDY_RECORDS_DOMAINS,
	STUDY_RECORDS_KEEP_BOUND_CAP,
	STUDY_RECORDS_KEEP_DOMAINS,
	STUDY_RECORDS_KEEP_FLOOR,
	STUDY_RECORDS_MODELS,
	STUDY_RECORDS_TASKS,
	STUDY_RECORDS_TEST_DOMAINS,
	STUDY_RECORDS_TRAIN_DOMAINS,
	verifyStudyHeadroomSpotCheck,
	verifyStudySeal,
} from '../../studies/records/index.ts'
import { findStudyHostedMarkers } from '../../studies/shared/index.ts'
import { resolveOllamaQwen35Path, resolveOllamaSmolLM2Path } from '../setupModels.js'
import { TRAIN_WORKSPACE_ROOT } from '../setupServer.js'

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

describe('sealed studies/records baseline and side-package isolation', () => {
	it('reproduces every sealed JSONL SHA-256 and manifest digest bit-for-bit from the deterministic generator', () => {
		const seal = readStudySealManifest(RECORDS_DIR)
		const regenerated = generateStudyRecordsBundle(seal.seed)
		const diskFiles = readStudySealedFiles(RECORDS_DIR, seal)

		expect(verifyStudySeal(seal, diskFiles)).toEqual([])
		expect(regenerated.seal).toEqual(seal)
		expect(seal.domains.train).toEqual(STUDY_RECORDS_TRAIN_DOMAINS)
		expect(seal.domains.test).toEqual(STUDY_RECORDS_TEST_DOMAINS)
		expect(seal.domains.keep).toEqual(STUDY_RECORDS_KEEP_DOMAINS)
		expect(seal.tasks).toEqual(STUDY_RECORDS_TASKS)
		expect(Object.keys(seal.files).toSorted()).toEqual([
			'berth.jsonl',
			'lease.jsonl',
			'loan.jsonl',
			'permit.jsonl',
			'prompts.jsonl',
			'shipment.jsonl',
		])
	})

	it('fails seal verification when a planted control alters one byte in a sealed JSONL file', () => {
		const seal = readStudySealManifest(RECORDS_DIR)
		const diskFiles = readStudySealedFiles(RECORDS_DIR, seal)
		const original = diskFiles['berth.jsonl']
		expect(original).toBeDefined()
		const mutated = Uint8Array.from(original ?? [])
		mutated[0] = (mutated[0] ?? 0) ^ 0x01

		const violations = verifyStudySeal(seal, { ...diskFiles, 'berth.jsonl': mutated })
		expect(violations.length).toBeGreaterThan(0)
		expect(violations.some((message) => message.includes('berth.jsonl SHA-256 mismatch'))).toBe(
			true,
		)

		const tamperedDigestViolations = verifyStudySeal({ ...seal, digest: '0'.repeat(64) }, diskFiles)
		expect(
			tamperedDigestViolations.some((message) => message.includes('Manifest digest mismatch')),
		).toBe(true)
	})

	it('enforces row provenance, group-preserving folds, and the permit keep-domain N >= 160 flip bound', () => {
		const seal = readStudySealManifest(RECORDS_DIR)
		const bundle = generateStudyRecordsBundle(seal.seed)
		const allDomainRows = STUDY_RECORDS_DOMAINS.flatMap((domain) => bundle.rowsByDomain[domain])

		for (const row of allDomainRows) {
			expect(() => checkRowProvenance(row.provenance)).not.toThrow()
			expect(isTrainerRow({ state: row.state, label: row.label, group: row.group })).toBe(true)
			expect(row.group.length).toBeGreaterThan(0)
		}
		for (const prompt of bundle.prompts) {
			expect(() => checkRowProvenance(prompt.provenance)).not.toThrow()
			expect(prompt.group.length).toBeGreaterThan(0)
		}

		// Zero hosted-model markers across every sealed JSONL and JSON artifact on disk.
		const artifactTexts = [
			...Object.keys(seal.files).map((name) => readFileSync(join(RECORDS_DIR, name), 'utf8')),
			readFileSync(join(RECORDS_DIR, 'seal.json'), 'utf8'),
			readFileSync(join(RECORDS_DIR, 'headroom.json'), 'utf8'),
		]
		for (const content of artifactTexts) {
			expect(findStudyHostedMarkers(content)).toEqual([])
		}

		// Planted negative control: hosted-model provenance marker must be refused with ARGUMENT.
		const badProvenanceError = captureError(() =>
			checkRowProvenance({
				source: 'hosted-openai-seed',
				licence: 'MIT',
				generator: 'gpt-4o',
				date: '2026-11-30',
				digest: '0'.repeat(64),
			}),
		)
		expect(isInferError(badProvenanceError) && badProvenanceError.code).toBe('ARGUMENT')

		// Group-preserving fold assignment holds across combined train domains, held-out test, and keep.
		const trainRows = STUDY_RECORDS_TRAIN_DOMAINS.flatMap((domain) => bundle.rowsByDomain[domain])
		const trainStrata = trainRows.map((row) => (row.label === 'met' ? 0 : 1))
		const trainGroups = trainRows.map((row) => row.group)
		const trainAssignment = assignFolds(trainStrata, FOLD_SETTINGS.folds, seal.seed, trainGroups)
		expect(() => checkFolds(trainAssignment, trainStrata, FOLD_SETTINGS, trainGroups)).not.toThrow()

		// Planted negative control: splitting one shared subject group across two folds throws ARGUMENT.
		const leakedAssignment = [...trainAssignment]
		leakedAssignment[1] = ((trainAssignment[0] ?? 0) + 1) % FOLD_SETTINGS.folds
		const leakError = captureError(() =>
			checkFolds(leakedAssignment, trainStrata, FOLD_SETTINGS, trainGroups),
		)
		expect(isInferError(leakError) && leakError.code).toBe('ARGUMENT')

		// Keep domain `permit` meets N >= 160 and countFlips 0-flip bound <= 0.01875.
		const permitRows = bundle.rowsByDomain.permit
		const permitVerdict = permitRows.filter((row) => row.task === 'verdict')
		expect(permitRows.length).toBeGreaterThanOrEqual(STUDY_RECORDS_KEEP_FLOOR)
		expect(permitVerdict.length).toBeGreaterThanOrEqual(STUDY_RECORDS_KEEP_FLOOR)

		const expectedLabels = permitVerdict.map((row) => row.label)
		const zeroFlip = countFlips({
			expected: expectedLabels,
			before: expectedLabels,
			after: expectedLabels,
		})
		expect(zeroFlip.total).toBeGreaterThanOrEqual(STUDY_RECORDS_KEEP_FLOOR)
		expect(zeroFlip.negative).toBe(0)
		expect(zeroFlip.bound).toBeLessThanOrEqual(STUDY_RECORDS_KEEP_BOUND_CAP)

		// Planted 1-flip control shifts negative count and 95% upper bound above the 0-flip ceiling.
		const flippedAfter = expectedLabels.map((label, index) =>
			index === 0 ? (label === 'met' ? 'unmet' : 'met') : label,
		)
		const oneFlip = countFlips({
			expected: expectedLabels,
			before: expectedLabels,
			after: flippedAfter,
		})
		expect(oneFlip.negative).toBe(1)
		expect(oneFlip.bound).toBeGreaterThan(STUDY_RECORDS_KEEP_BOUND_CAP)
	})

	it('binds headroom.json to seal.json and matches live strict greedy Backbone spot-checks on SmolLM2 and Qwen3.5', async () => {
		const seal = readStudySealManifest(RECORDS_DIR)
		const headroom = readStudyHeadroomReport(RECORDS_DIR)
		const bundle = generateStudyRecordsBundle(seal.seed)

		expect(headroom.seal).toBe(seal.digest)
		expect(headroom.strict).toBe(true)
		expect(Object.keys(headroom.models).toSorted()).toEqual([...STUDY_RECORDS_MODELS].toSorted())

		const smollm2Recorded = headroom.models['smollm2:135m-instruct-q8_0']
		const qwen35Recorded = headroom.models['qwen3.5:0.8b']
		expect(smollm2Recorded.verdict.sampleCount).toBe(20)
		expect(smollm2Recorded.reword.sampleCount).toBe(10)
		expect(smollm2Recorded.prompts.sampleCount).toBe(16)
		expect(qwen35Recorded.verdict.sampleCount).toBe(20)
		expect(qwen35Recorded.reword.sampleCount).toBe(10)
		expect(qwen35Recorded.prompts.sampleCount).toBe(16)

		const smollm2Backbone = await createBackbone(
			await createFileSource(resolveOllamaSmolLM2Path()),
			{
				executor: createThreadExecutor(createNodeThreadHost()),
				strict: true,
				limit: 512,
			},
		)
		const smollm2Mismatches = await verifyStudyHeadroomSpotCheck(
			smollm2Backbone,
			smollm2Recorded,
			bundle,
		).finally(() => smollm2Backbone.destroy())
		expect(smollm2Mismatches).toEqual([])

		const qwen35Backbone = await createBackbone(await createFileSource(resolveOllamaQwen35Path()), {
			executor: createThreadExecutor(createNodeThreadHost()),
			strict: true,
			limit: 512,
		})
		const qwen35Mismatches = await verifyStudyHeadroomSpotCheck(
			qwen35Backbone,
			qwen35Recorded,
			bundle,
		).finally(() => qwen35Backbone.destroy())
		expect(qwen35Mismatches).toEqual([])
	}, 120_000)

	it('keeps side packages out of runtime dependencies and out of every src/ import', () => {
		const manifest = parseJSON(readFileSync(join(TRAIN_WORKSPACE_ROOT, 'package.json'), 'utf8'))
		expect(isRecord(manifest)).toBe(true)
		const dependencies =
			isRecord(manifest) && isRecord(manifest['dependencies']) ? manifest['dependencies'] : {}
		const devDependencies =
			isRecord(manifest) && isRecord(manifest['devDependencies']) ? manifest['devDependencies'] : {}

		const runtimeNames = Object.keys(dependencies)
		expect(runtimeNames).not.toContain('@orkestrel/reason')
		expect(runtimeNames).not.toContain('@orkestrel/interpret')
		expect(runtimeNames).not.toContain('@orkestrel/qualifier')
		expect(runtimeNames).not.toContain('@orkestrel/rater')
		expect(runtimeNames).not.toContain('@orkestrel/study')

		expect(Object.keys(devDependencies)).toContain('@orkestrel/reason')
		expect(Object.keys(devDependencies)).toContain('@orkestrel/interpret')
		expect(scanStudySidePackageImports(join(TRAIN_WORKSPACE_ROOT, 'src'))).toEqual([])
	})
})
