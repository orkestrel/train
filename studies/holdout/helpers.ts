import type { RandomFunction } from '@orkestrel/contract'
import type { Subject } from '@orkestrel/reason'
import type { RowProvenance } from '@orkestrel/train'
import type { StudyRecordLabel, StudySealFile } from '../records/types.ts'
import type {
	StudyHoldoutBundle,
	StudyHoldoutDomain,
	StudyHoldoutDomainCount,
	StudyHoldoutDomainSpec,
	StudyHoldoutRow,
	StudyHoldoutSealManifest,
} from './types.ts'
import { parseJSON, seededRandom } from '@orkestrel/contract'
import { createNarrator, renderAccount, renderSubject } from '@orkestrel/interpret'
import {
	createAtom,
	createLogicalDefinition,
	createLogicalReasoner,
	createRule,
} from '@orkestrel/reason'
import { checkRowProvenance } from '@orkestrel/train'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { computeStudyManifestDigest, drawStudyInt, drawStudyTenth } from '../records/helpers.ts'
import { computeStudyBytesSHA256, computeStudyTextSHA256 } from '../shared/helpers.ts'
import {
	STUDY_HOLDOUT_DATE,
	STUDY_HOLDOUT_DOMAINS,
	STUDY_HOLDOUT_GENERATOR,
	STUDY_HOLDOUT_KEEP_DOMAINS,
	STUDY_HOLDOUT_LICENCE,
	STUDY_HOLDOUT_SEED,
	STUDY_HOLDOUT_TASKS,
	STUDY_HOLDOUT_TEST_DOMAINS,
} from './constants.ts'
import { isStudyHoldoutSealManifest } from './validators.ts'

/**
 * Builds the two canonical Track B holdout domain specifications (`audit` with `320` subjects and
 * `freight` with `40` subjects), disjoint from `studies/records`.
 *
 * @returns Frozen list of Track B holdout domain specifications
 */
export function buildStudyHoldoutSpecs(): readonly StudyHoldoutDomainSpec[] {
	return Object.freeze([
		{
			domain: 'audit',
			split: 'keep',
			subjects: 320,
			definition: createLogicalDefinition('audit', 'Service audit gate', [
				createRule(
					'headroom',
					[createAtom('latency', 'to', 45)],
					createAtom('latencyCleared', 'equals', true),
					{ name: 'Max latency' },
				),
				createRule(
					'backlog',
					[createAtom('queued', 'to', 120)],
					createAtom('queueCleared', 'equals', true),
					{ name: 'Queue depth' },
				),
				createRule(
					'uptime',
					[createAtom('uptime', 'between', [99, 100])],
					createAtom('uptimeCleared', 'equals', true),
					{ name: 'Service uptime' },
				),
				createRule(
					'region',
					[createAtom('region', 'any', ['us-east', 'eu-west'])],
					createAtom('regionCleared', 'equals', true),
					{ name: 'Deploy region' },
				),
				createRule(
					'compliance',
					[
						createAtom('latencyCleared', 'equals', true),
						createAtom('queueCleared', 'equals', true),
						createAtom('uptimeCleared', 'equals', true),
						createAtom('regionCleared', 'equals', true),
						createAtom('audited', 'equals', true),
					],
					createAtom('compliant', 'equals', true),
					{ name: 'Service audit gate' },
				),
			]),
			glossary: {
				labels: {
					latency: 'Tail latency',
					queued: 'Queue depth',
					uptime: 'Service uptime',
					region: 'Deploy region',
					audited: 'Signed audit trail',
					latencyCleared: 'Max latency',
					queueCleared: 'Queue depth',
					uptimeCleared: 'Service uptime',
					regionCleared: 'Deploy region',
					compliant: 'Service audit gate',
				},
				units: { latency: 'ms', queued: 'items', uptime: 'percent' },
				formats: {
					ms: { style: 'decimal', maximumFractionDigits: 1 },
					items: { style: 'decimal', maximumFractionDigits: 0 },
					percent: { style: 'decimal', maximumFractionDigits: 1 },
				},
			},
		},
		{
			domain: 'freight',
			split: 'test',
			subjects: 40,
			definition: createLogicalDefinition('freight', 'Freight dispatch gate', [
				createRule(
					'mass',
					[createAtom('mass', 'to', 2400)],
					createAtom('massCleared', 'equals', true),
					{ name: 'Cargo mass' },
				),
				createRule(
					'humidity',
					[createAtom('humidity', 'to', 60)],
					createAtom('humidityCleared', 'equals', true),
					{ name: 'Cabin humidity' },
				),
				createRule(
					'route',
					[createAtom('corridor', 'any', ['northern', 'coastal'])],
					createAtom('corridorCleared', 'equals', true),
					{ name: 'Transit corridor' },
				),
				createRule(
					'dispatch',
					[
						createAtom('massCleared', 'equals', true),
						createAtom('humidityCleared', 'equals', true),
						createAtom('corridorCleared', 'equals', true),
						createAtom('inspected', 'equals', true),
					],
					createAtom('dispatched', 'equals', true),
					{ name: 'Freight dispatch gate' },
				),
			]),
			glossary: {
				labels: {
					mass: 'Cargo mass',
					humidity: 'Cabin humidity',
					corridor: 'Transit corridor',
					inspected: 'Pre-launch manifest',
					massCleared: 'Cargo mass',
					humidityCleared: 'Cabin humidity',
					corridorCleared: 'Transit corridor',
					dispatched: 'Freight dispatch gate',
				},
				units: { mass: 'tonnes', humidity: 'percent' },
				formats: {
					tonnes: { style: 'decimal', maximumFractionDigits: 0 },
					percent: { style: 'decimal', maximumFractionDigits: 1 },
				},
			},
		},
	])
}

/**
 * Generates one synthetic deterministic subject for a Track B holdout domain whose verdict matches
 * `target`.
 *
 * @param domain - Target holdout domain (`audit` or `freight`)
 * @param index - Zero-based subject ordinal within `domain`
 * @param target - Desired logical verdict (`met` or `unmet`)
 * @param random - Seeded PRNG stream
 * @returns Subject object matching `target`
 */
export function buildStudyHoldoutSubject(
	domain: StudyHoldoutDomain,
	index: number,
	target: StudyRecordLabel,
	random: RandomFunction,
): Subject {
	const mode = Math.floor(index / 2)
	if (domain === 'audit') {
		const validLatency = drawStudyTenth(random, 8.0, 45.0)
		const validQueued = drawStudyInt(random, 5, 120)
		const validUptime = drawStudyTenth(random, 99.0, 100.0)
		const validRegion = random() < 0.5 ? 'us-east' : 'eu-west'
		if (target === 'met') {
			return {
				latency: validLatency,
				queued: validQueued,
				uptime: validUptime,
				region: validRegion,
				audited: true,
			}
		}
		const failure = mode % 6
		return {
			latency: failure === 0 || failure === 5 ? drawStudyTenth(random, 45.1, 89.0) : validLatency,
			queued: failure === 1 || failure === 5 ? drawStudyInt(random, 121, 340) : validQueued,
			uptime:
				failure === 2
					? random() < 0.5
						? drawStudyTenth(random, 91.0, 98.9)
						: drawStudyTenth(random, 100.1, 102.0)
					: validUptime,
			region: failure === 3 ? 'ap-south' : validRegion,
			audited: failure !== 4,
		}
	}
	const validMass = drawStudyInt(random, 420, 2400)
	const validHumidity = drawStudyTenth(random, 18.0, 60.0)
	const validCorridor = random() < 0.5 ? 'northern' : 'coastal'
	if (target === 'met') {
		return { mass: validMass, humidity: validHumidity, corridor: validCorridor, inspected: true }
	}
	const failure = mode % 5
	return {
		mass: failure === 0 || failure === 4 ? drawStudyInt(random, 2401, 3900) : validMass,
		humidity: failure === 1 || failure === 4 ? drawStudyTenth(random, 60.1, 94.0) : validHumidity,
		corridor: failure === 2 ? 'inland' : validCorridor,
		inspected: failure !== 3,
	}
}

/**
 * Generates both supervised tasks (`verdict` and `reword`) for one Track B holdout domain spec,
 * checking glossary completeness, verified local provenance, and holdout-distinct prompt framing.
 *
 * @param spec - Holdout domain definition, glossary, split, and subject quota
 * @param seed - Deterministic PRNG seed
 * @returns Ordered list of sealed holdout rows for this domain
 */
export function buildStudyHoldoutRows(
	spec: StudyHoldoutDomainSpec,
	seed: number,
): readonly StudyHoldoutRow[] {
	const reasoner = createLogicalReasoner()
	const validation = reasoner.validate(spec.definition)
	if (!validation.valid) {
		throw new Error(`Invalid logical definition for holdout domain ${spec.domain}.`)
	}
	const narrator = createNarrator({
		glossary: spec.glossary,
		lexicon: { frames: { 'fact.required': '{{label}} is {{actual}}' } },
	})
	const gaps = narrator.audit([spec.definition])
	if (gaps.length > 0) {
		throw new Error(
			`Holdout domain ${spec.domain} carries ${gaps.length} glossary gaps: ${JSON.stringify(gaps)}.`,
		)
	}
	const rulesText = renderAccount(narrator.describe(spec.definition), { detail: 'full' })
	const random = seededRandom(seed)
	const rows: StudyHoldoutRow[] = []
	for (const index of Array.from({ length: spec.subjects }, (_, offset) => offset)) {
		const target: StudyRecordLabel = index % 2 === 0 ? 'met' : 'unmet'
		const subject = buildStudyHoldoutSubject(spec.domain, index, target, random)
		const result = reasoner.reason(subject, spec.definition)
		if (result.reasoning !== 'logical' || !result.success || result.conclusion !== target) {
			throw new Error(
				`Holdout domain ${spec.domain} subject ${index} resolved to ${result.reasoning === 'logical' ? result.conclusion : result.reasoning} instead of ${target}.`,
			)
		}
		const account = narrator.narrate(spec.definition, result)
		const subjectText = renderSubject(subject, narrator)
		const reasonsText = renderAccount(account, { detail: 'reasons' })
		const lineText = renderAccount(account, { detail: 'line' })
		const ordinal = String(index + 1).padStart(3, '0')
		const group = `holdout-${spec.domain}-${ordinal}`
		const digest = computeStudyTextSHA256(
			JSON.stringify({ domain: spec.domain, group, subject, conclusion: result.conclusion }),
		)
		const provenance: RowProvenance = {
			source: `orkestrel-holdout-${spec.domain}`,
			licence: STUDY_HOLDOUT_LICENCE,
			generator: STUDY_HOLDOUT_GENERATOR,
			date: STUDY_HOLDOUT_DATE,
			digest,
		}
		checkRowProvenance(provenance)
		const verdictPrompt = [
			'Criteria:',
			rulesText,
			'',
			`Record: ${subjectText}`,
			'Reply strictly with met or unmet.',
			'Outcome:',
		].join('\n')
		rows.push({
			id: `${group}-verdict`,
			split: spec.split,
			domain: spec.domain,
			task: 'verdict',
			group,
			prompt: verdictPrompt,
			state: verdictPrompt,
			expected: result.conclusion,
			label: result.conclusion,
			provenance,
		})
		const rewordPrompt = [
			'Trace:',
			reasonsText,
			'',
			'Restate that trace in one factual line preserving outcome and key causes.',
			'Statement:',
		].join('\n')
		rows.push({
			id: `${group}-reword`,
			split: spec.split,
			domain: spec.domain,
			task: 'reword',
			group,
			prompt: rewordPrompt,
			state: rewordPrompt,
			expected: lineText,
			label: result.conclusion,
			provenance,
		})
	}
	return rows
}

/**
 * Generates both Track B holdout JSONL datasets (`audit.jsonl` `640` keep rows with `320` verdicts
 * and `freight.jsonl` `80` unseen test rows) and the sealed `seal.json` manifest from one seed.
 *
 * @param seed - Base integer seed. Default: `STUDY_HOLDOUT_SEED`
 * @returns Complete in-memory holdout bundle and seal manifest
 */
export function generateStudyHoldoutBundle(seed: number = STUDY_HOLDOUT_SEED): StudyHoldoutBundle {
	const specs = buildStudyHoldoutSpecs()
	const byDomain = new Map<StudyHoldoutDomain, readonly StudyHoldoutRow[]>()
	const countsByDomain = new Map<StudyHoldoutDomain, StudyHoldoutDomainCount>()
	for (const [offset, spec] of specs.entries()) {
		const domainRows = buildStudyHoldoutRows(spec, seed + (offset + 1) * 1009)
		byDomain.set(spec.domain, domainRows)
		countsByDomain.set(spec.domain, {
			split: spec.split,
			total: domainRows.length,
			verdict: domainRows.filter((row) => row.task === 'verdict').length,
			reword: domainRows.filter((row) => row.task === 'reword').length,
			met: domainRows.filter((row) => row.label === 'met').length,
			unmet: domainRows.filter((row) => row.label === 'unmet').length,
			groups: new Set(domainRows.map((row) => row.group)).size,
		})
	}
	const rows: Readonly<Record<StudyHoldoutDomain, readonly StudyHoldoutRow[]>> = {
		audit: byDomain.get('audit') ?? [],
		freight: byDomain.get('freight') ?? [],
	}
	const emptyCount: StudyHoldoutDomainCount = {
		split: 'keep',
		total: 0,
		verdict: 0,
		reword: 0,
		met: 0,
		unmet: 0,
		groups: 0,
	}
	const domainCounts: Readonly<Record<StudyHoldoutDomain, StudyHoldoutDomainCount>> = {
		audit: countsByDomain.get('audit') ?? emptyCount,
		freight: countsByDomain.get('freight') ?? emptyCount,
	}
	const jsonlEntries: ReadonlyArray<readonly [string, string]> = STUDY_HOLDOUT_DOMAINS.map(
		(domain): readonly [string, string] => [
			`${domain}.jsonl`,
			`${rows[domain].map((row) => JSON.stringify(row)).join('\n')}\n`,
		],
	)
	const files: Readonly<Record<string, string>> = Object.fromEntries(jsonlEntries)
	const fileDigests: Readonly<Record<string, StudySealFile>> = Object.fromEntries(
		jsonlEntries.map(([name, text]) => [
			name,
			{
				bytes: Buffer.byteLength(text, 'utf8'),
				lines: text.split('\n').filter((line) => line.length > 0).length,
				sha256: computeStudyTextSHA256(text),
			},
		]),
	)
	const keep = rows.audit.length
	const verdicts = rows.audit.filter((row) => row.task === 'verdict').length
	const unseen = rows.freight.length
	const seal: StudyHoldoutSealManifest = {
		version: 1,
		seed,
		date: STUDY_HOLDOUT_DATE,
		generator: STUDY_HOLDOUT_GENERATOR,
		domains: {
			test: STUDY_HOLDOUT_TEST_DOMAINS,
			keep: STUDY_HOLDOUT_KEEP_DOMAINS,
		},
		tasks: STUDY_HOLDOUT_TASKS,
		counts: {
			total: keep + unseen,
			verdicts,
			keep,
			unseen,
			domains: domainCounts,
		},
		files: fileDigests,
		digest: computeStudyManifestDigest(fileDigests),
	}
	return { rows, files, seal }
}

/**
 * Verifies every holdout JSONL file digest, byte length, line count, and manifest digest on disk
 * against `seal`.
 *
 * @param seal - Loaded `seal.json` manifest
 * @param filesByName - Raw file byte buffers keyed by filename
 * @returns List of integrity violations (empty when verified)
 */
export function verifyStudyHoldoutSeal(
	seal: StudyHoldoutSealManifest,
	filesByName: Readonly<Record<string, Uint8Array>>,
): readonly string[] {
	const violations: string[] = []
	for (const [name, expected] of Object.entries(seal.files)) {
		const raw = filesByName[name]
		if (raw === undefined) {
			violations.push(`Missing sealed holdout file ${name}.`)
			continue
		}
		if (raw.byteLength !== expected.bytes) {
			violations.push(`${name} byte length ${raw.byteLength} !== expected ${expected.bytes}.`)
		}
		const text = Buffer.from(raw).toString('utf8')
		const lineCount = text.split('\n').filter((line) => line.length > 0).length
		if (lineCount !== expected.lines) {
			violations.push(`${name} line count ${lineCount} !== expected ${expected.lines}.`)
		}
		const actualSha = computeStudyBytesSHA256(raw)
		if (actualSha !== expected.sha256) {
			violations.push(`${name} SHA-256 mismatch: ${actualSha} !== ${expected.sha256}.`)
		}
	}
	const actualDigest = computeStudyManifestDigest(seal.files)
	if (actualDigest !== seal.digest) {
		violations.push(`Manifest digest mismatch: ${actualDigest} !== ${seal.digest}.`)
	}
	return violations
}

/**
 * Reads and validates `seal.json` from `directory`.
 *
 * @param directory - Path to the sealed holdout directory
 * @returns Validated `StudyHoldoutSealManifest`
 */
export function readStudyHoldoutSealManifest(directory: string): StudyHoldoutSealManifest {
	const parsed = parseJSON(readFileSync(join(directory, 'seal.json'), 'utf8'))
	if (!isStudyHoldoutSealManifest(parsed)) {
		throw new Error(`Invalid seal.json in ${directory}.`)
	}
	return parsed
}

/**
 * Reads all raw holdout JSONL files named in `seal.files` from `directory`.
 *
 * @param directory - Path to the sealed holdout directory
 * @param seal - Sealed holdout manifest naming every JSONL file
 * @returns Map of filename to raw `Uint8Array` bytes
 */
export function readStudyHoldoutFiles(
	directory: string,
	seal: StudyHoldoutSealManifest,
): Readonly<Record<string, Uint8Array>> {
	return Object.fromEntries(
		Object.keys(seal.files).map((name) => [name, readFileSync(join(directory, name))]),
	)
}
