import type { RandomFunction } from '@orkestrel/contract'
import type { BackboneInterface } from '@orkestrel/infer'
import type { Subject } from '@orkestrel/reason'
import type { RowProvenance } from '@orkestrel/train'
import { parseJSON, seededRandom } from '@orkestrel/contract'
import { createNarrator, renderAccount, renderSubject } from '@orkestrel/interpret'
import {
	createAtom,
	createLogicalDefinition,
	createLogicalReasoner,
	createRule,
} from '@orkestrel/reason'
import { checkRowProvenance } from '@orkestrel/train'
import { createHash } from 'node:crypto'
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import {
	STUDY_RECORDS_BASE_PROMPTS,
	STUDY_RECORDS_DATE,
	STUDY_RECORDS_DOMAINS,
	STUDY_RECORDS_GENERATOR,
	STUDY_RECORDS_KEEP_DOMAINS,
	STUDY_RECORDS_LICENCE,
	STUDY_RECORDS_REWORD_MAX_TOKENS,
	STUDY_RECORDS_REWORD_SLICE_PER_DOMAIN,
	STUDY_RECORDS_SEED,
	STUDY_RECORDS_TASKS,
	STUDY_RECORDS_TEST_DOMAINS,
	STUDY_RECORDS_TRAIN_DOMAINS,
	STUDY_RECORDS_VERDICT_MAX_TOKENS,
	STUDY_RECORDS_VERDICT_SLICE_PER_DOMAIN,
} from './constants.ts'
import type {
	StudyAccuracyBucket,
	StudyDomainCount,
	StudyDomainSpec,
	StudyGeneratedBundle,
	StudyHeadroomModel,
	StudyHeadroomReport,
	StudyModelHeadroom,
	StudyPromptSample,
	StudyPromptSpec,
	StudyRecordDomain,
	StudyRecordLabel,
	StudyRecordRow,
	StudyRecordSplit,
	StudyRewordSample,
	StudySealFile,
	StudySealManifest,
	StudyVerdictSample,
} from './types.ts'
import { isStudyHeadroomReport, isStudySealManifest } from './validators.ts'

/**
 * Computes the lowercase 64-character SHA-256 hex digest of UTF-8 text.
 *
 * @param text - UTF-8 text to hash
 * @returns Lowercase SHA-256 hex digest
 */
export function computeStudyTextSHA256(text: string): string {
	return createHash('sha256').update(text, 'utf8').digest('hex')
}

/**
 * Computes the lowercase 64-character SHA-256 hex digest of raw bytes.
 *
 * @param bytes - Byte sequence to hash
 * @returns Lowercase SHA-256 hex digest
 */
export function computeStudyBytesSHA256(bytes: Uint8Array): string {
	return createHash('sha256').update(bytes).digest('hex')
}

/**
 * Rounds a finite floating-point metric to six decimal places.
 *
 * @param value - Finite metric to round
 * @returns Metric rounded to 6 decimal places
 */
export function roundStudyMetric(value: number): number {
	return Math.round(value * 1_000_000) / 1_000_000
}

/**
 * Builds the five canonical domain specifications (`berth`, `loan`, `lease`, `shipment`, `permit`)
 * pairing `@orkestrel/reason` logical definitions with gap-free `@orkestrel/interpret` glossaries.
 *
 * @returns Frozen list of all five study domain specifications
 */
export function buildStudyDomainSpecs(): readonly StudyDomainSpec[] {
	return Object.freeze([
		{
			domain: 'berth',
			split: 'train',
			subjects: 40,
			definition: createLogicalDefinition('berth', 'Berth clearance', [
				createRule(
					'draft',
					[createAtom('draft', 'to', 12)],
					createAtom('draftCleared', 'equals', true),
					{
						name: 'Draft limit',
					},
				),
				createRule(
					'length',
					[createAtom('length', 'to', 220)],
					createAtom('lengthCleared', 'equals', true),
					{ name: 'Length limit' },
				),
				createRule(
					'cargo',
					[createAtom('cargo', 'any', ['general', 'bulk'])],
					createAtom('cargoCleared', 'equals', true),
					{ name: 'Cargo class' },
				),
				createRule(
					'clear',
					[
						createAtom('draftCleared', 'equals', true),
						createAtom('lengthCleared', 'equals', true),
						createAtom('cargoCleared', 'equals', true),
						createAtom('pilot', 'equals', true),
					],
					createAtom('cleared', 'equals', true),
					{ name: 'Berth clearance' },
				),
			]),
			glossary: {
				labels: {
					draft: 'Vessel draft',
					length: 'Vessel length',
					cargo: 'Cargo class',
					pilot: 'Harbor pilot',
					draftCleared: 'Draft limit',
					lengthCleared: 'Length limit',
					cargoCleared: 'Cargo class',
					cleared: 'Berth clearance',
				},
				units: { draft: 'meters', length: 'meters' },
				formats: {
					meters: { style: 'decimal', maximumFractionDigits: 1 },
				},
			},
		},
		{
			domain: 'loan',
			split: 'train',
			subjects: 40,
			definition: createLogicalDefinition('loan', 'Loan approval', [
				createRule(
					'credit',
					[createAtom('score', 'from', 680)],
					createAtom('creditQualified', 'equals', true),
					{ name: 'Credit threshold' },
				),
				createRule(
					'debt',
					[createAtom('ratio', 'to', 40)],
					createAtom('debtQualified', 'equals', true),
					{ name: 'Debt ratio limit' },
				),
				createRule(
					'tenure',
					[createAtom('years', 'from', 2)],
					createAtom('tenureQualified', 'equals', true),
					{ name: 'Operating history' },
				),
				createRule(
					'approve',
					[
						createAtom('creditQualified', 'equals', true),
						createAtom('debtQualified', 'equals', true),
						createAtom('tenureQualified', 'equals', true),
						createAtom('collateral', 'equals', true),
					],
					createAtom('approved', 'equals', true),
					{ name: 'Loan approval' },
				),
			]),
			glossary: {
				labels: {
					score: 'Credit score',
					ratio: 'Debt ratio',
					years: 'Operating years',
					collateral: 'Verified collateral',
					creditQualified: 'Credit threshold',
					debtQualified: 'Debt ratio limit',
					tenureQualified: 'Operating history',
					approved: 'Loan approval',
				},
				units: { score: 'points', ratio: 'percent', years: 'years' },
				formats: {
					points: { style: 'decimal', maximumFractionDigits: 0 },
					percent: { style: 'decimal', maximumFractionDigits: 1 },
					years: { style: 'decimal', maximumFractionDigits: 0 },
				},
			},
		},
		{
			domain: 'lease',
			split: 'train',
			subjects: 40,
			definition: createLogicalDefinition('lease', 'Lease qualification', [
				createRule(
					'revenue',
					[createAtom('income', 'from', 12000)],
					createAtom('revenueQualified', 'equals', true),
					{ name: 'Revenue floor' },
				),
				createRule(
					'security',
					[createAtom('deposit', 'from', 3000)],
					createAtom('securityQualified', 'equals', true),
					{ name: 'Deposit floor' },
				),
				createRule(
					'duration',
					[createAtom('term', 'between', [12, 60])],
					createAtom('termQualified', 'equals', true),
					{ name: 'Term window' },
				),
				createRule(
					'qualify',
					[
						createAtom('revenueQualified', 'equals', true),
						createAtom('securityQualified', 'equals', true),
						createAtom('termQualified', 'equals', true),
						createAtom('insured', 'equals', true),
					],
					createAtom('qualified', 'equals', true),
					{ name: 'Lease qualification' },
				),
			]),
			glossary: {
				labels: {
					income: 'Monthly revenue',
					deposit: 'Security deposit',
					term: 'Lease term',
					insured: 'Liability coverage',
					revenueQualified: 'Revenue floor',
					securityQualified: 'Deposit floor',
					termQualified: 'Term window',
					qualified: 'Lease qualification',
				},
				units: { income: 'dollars', deposit: 'dollars', term: 'months' },
				formats: {
					dollars: { style: 'currency', currency: 'USD', maximumFractionDigits: 0 },
					months: { style: 'decimal', maximumFractionDigits: 0 },
				},
			},
		},
		{
			domain: 'shipment',
			split: 'test',
			subjects: 40,
			definition: createLogicalDefinition('shipment', 'Shipment release', [
				createRule(
					'thermal',
					[createAtom('temperature', 'between', [2, 8])],
					createAtom('thermalSafe', 'equals', true),
					{ name: 'Thermal band' },
				),
				createRule(
					'load',
					[createAtom('weight', 'to', 18000)],
					createAtom('loadSafe', 'equals', true),
					{ name: 'Weight ceiling' },
				),
				createRule(
					'corridor',
					[createAtom('zone', 'any', ['domestic', 'regional'])],
					createAtom('corridorSafe', 'equals', true),
					{ name: 'Destination corridor' },
				),
				createRule(
					'release',
					[
						createAtom('thermalSafe', 'equals', true),
						createAtom('loadSafe', 'equals', true),
						createAtom('corridorSafe', 'equals', true),
						createAtom('seal', 'equals', true),
					],
					createAtom('released', 'equals', true),
					{ name: 'Shipment release' },
				),
			]),
			glossary: {
				labels: {
					temperature: 'Container temperature',
					weight: 'Gross weight',
					zone: 'Destination zone',
					seal: 'Tamper seal',
					thermalSafe: 'Thermal band',
					loadSafe: 'Weight ceiling',
					corridorSafe: 'Destination corridor',
					released: 'Shipment release',
				},
				units: { temperature: 'celsius', weight: 'kilograms' },
				formats: {
					celsius: { style: 'decimal', maximumFractionDigits: 1 },
					kilograms: { style: 'decimal', maximumFractionDigits: 0 },
				},
			},
		},
		{
			domain: 'permit',
			split: 'keep',
			subjects: 160,
			definition: createLogicalDefinition('permit', 'Work permit issuance', [
				createRule(
					'footprint',
					[createAtom('area', 'to', 5000)],
					createAtom('footprintValid', 'equals', true),
					{ name: 'Area limit' },
				),
				createRule(
					'acoustic',
					[createAtom('noise', 'to', 75)],
					createAtom('acousticValid', 'equals', true),
					{ name: 'Noise ceiling' },
				),
				createRule(
					'shift',
					[createAtom('hours', 'between', [1, 10])],
					createAtom('shiftValid', 'equals', true),
					{ name: 'Shift window' },
				),
				createRule(
					'zoning',
					[createAtom('district', 'any', ['industrial', 'commercial'])],
					createAtom('zoningValid', 'equals', true),
					{ name: 'District eligibility' },
				),
				createRule(
					'issue',
					[
						createAtom('footprintValid', 'equals', true),
						createAtom('acousticValid', 'equals', true),
						createAtom('shiftValid', 'equals', true),
						createAtom('zoningValid', 'equals', true),
						createAtom('bonded', 'equals', true),
					],
					createAtom('issued', 'equals', true),
					{ name: 'Work permit issuance' },
				),
			]),
			glossary: {
				labels: {
					area: 'Worksite area',
					noise: 'Peak noise',
					hours: 'Shift hours',
					district: 'Zoning district',
					bonded: 'Contractor bond',
					footprintValid: 'Area limit',
					acousticValid: 'Noise ceiling',
					shiftValid: 'Shift window',
					zoningValid: 'District eligibility',
					issued: 'Work permit issuance',
				},
				units: { area: 'squareMeters', noise: 'decibels', hours: 'hours' },
				formats: {
					squareMeters: { style: 'decimal', maximumFractionDigits: 0 },
					decibels: { style: 'decimal', maximumFractionDigits: 0 },
					hours: { style: 'decimal', maximumFractionDigits: 0 },
				},
			},
		},
	])
}

/**
 * Draws a deterministic integer in the inclusive range `[minimum, maximum]`.
 *
 * @param random - Seeded PRNG stream
 * @param minimum - Inclusive lower bound
 * @param maximum - Inclusive upper bound
 * @returns Integer between `minimum` and `maximum`
 */
export function drawStudyInt(random: RandomFunction, minimum: number, maximum: number): number {
	return minimum + Math.floor(random() * (maximum - minimum + 1))
}

/**
 * Draws a deterministic tenth-step decimal in the inclusive range `[minimum, maximum]`.
 *
 * @param random - Seeded PRNG stream
 * @param minimum - Inclusive lower bound in whole tenths or units
 * @param maximum - Inclusive upper bound
 * @returns Value rounded to one decimal place
 */
export function drawStudyTenth(random: RandomFunction, minimum: number, maximum: number): number {
	const scaled = drawStudyInt(random, Math.round(minimum * 10), Math.round(maximum * 10))
	return Math.round(scaled) / 10
}

/**
 * Generates one deterministic subject for a domain with the requested `met` or `unmet` outcome.
 *
 * @param domain - Target domain identifier
 * @param index - Zero-based subject index inside the domain
 * @param target - Desired logical conclusion (`met` or `unmet`)
 * @param random - Seeded PRNG stream
 * @returns A plain `@orkestrel/reason` subject record
 */
export function buildStudySubject(
	domain: StudyRecordDomain,
	index: number,
	target: StudyRecordLabel,
	random: RandomFunction,
): Subject {
	const mode = Math.floor(index / 2)
	if (domain === 'berth') {
		const validDraft = drawStudyTenth(random, 5.5, 12.0)
		const validLength = drawStudyInt(random, 95, 220)
		const validCargo = random() < 0.5 ? 'general' : 'bulk'
		if (target === 'met') {
			return { draft: validDraft, length: validLength, cargo: validCargo, pilot: true }
		}
		const failure = mode % 5
		return {
			draft: failure === 0 || failure === 4 ? drawStudyTenth(random, 12.1, 16.5) : validDraft,
			length: failure === 1 || failure === 4 ? drawStudyInt(random, 221, 310) : validLength,
			cargo: failure === 2 ? 'hazard' : validCargo,
			pilot: failure !== 3,
		}
	}
	if (domain === 'loan') {
		const validScore = drawStudyInt(random, 680, 820)
		const validRatio = drawStudyTenth(random, 14.0, 40.0)
		const validYears = drawStudyInt(random, 2, 18)
		if (target === 'met') {
			return { score: validScore, ratio: validRatio, years: validYears, collateral: true }
		}
		const failure = mode % 5
		return {
			score: failure === 0 || failure === 4 ? drawStudyInt(random, 520, 679) : validScore,
			ratio: failure === 1 || failure === 4 ? drawStudyTenth(random, 40.1, 64.0) : validRatio,
			years: failure === 2 ? drawStudyInt(random, 0, 1) : validYears,
			collateral: failure !== 3,
		}
	}
	if (domain === 'lease') {
		const validIncome = drawStudyInt(random, 12000, 48000)
		const validDeposit = drawStudyInt(random, 3000, 12000)
		const validTerm = drawStudyInt(random, 12, 60)
		if (target === 'met') {
			return { income: validIncome, deposit: validDeposit, term: validTerm, insured: true }
		}
		const failure = mode % 5
		return {
			income: failure === 0 || failure === 4 ? drawStudyInt(random, 4000, 11999) : validIncome,
			deposit: failure === 1 ? drawStudyInt(random, 500, 2999) : validDeposit,
			term:
				failure === 2 || failure === 4
					? random() < 0.5
						? drawStudyInt(random, 3, 11)
						: drawStudyInt(random, 61, 84)
					: validTerm,
			insured: failure !== 3,
		}
	}
	if (domain === 'shipment') {
		const validTemperature = drawStudyTenth(random, 2.0, 8.0)
		const validWeight = drawStudyInt(random, 2500, 18000)
		const validZone = random() < 0.5 ? 'domestic' : 'regional'
		if (target === 'met') {
			return { temperature: validTemperature, weight: validWeight, zone: validZone, seal: true }
		}
		const failure = mode % 5
		return {
			temperature:
				failure === 0 || failure === 4
					? random() < 0.5
						? drawStudyTenth(random, -3.0, 1.9)
						: drawStudyTenth(random, 8.1, 15.0)
					: validTemperature,
			weight: failure === 1 || failure === 4 ? drawStudyInt(random, 18001, 26000) : validWeight,
			zone: failure === 2 ? 'restricted' : validZone,
			seal: failure !== 3,
		}
	}
	const validArea = drawStudyInt(random, 400, 5000)
	const validNoise = drawStudyInt(random, 48, 75)
	const validHours = drawStudyInt(random, 1, 10)
	const validDistrict = random() < 0.5 ? 'industrial' : 'commercial'
	if (target === 'met') {
		return {
			area: validArea,
			noise: validNoise,
			hours: validHours,
			district: validDistrict,
			bonded: true,
		}
	}
	const failure = mode % 6
	return {
		area: failure === 0 || failure === 5 ? drawStudyInt(random, 5001, 9500) : validArea,
		noise: failure === 1 || failure === 5 ? drawStudyInt(random, 76, 98) : validNoise,
		hours: failure === 2 ? drawStudyInt(random, 11, 16) : validHours,
		district: failure === 3 ? 'historic' : validDistrict,
		bonded: failure !== 4,
	}
}

/**
 * Generates both supervised tasks (`verdict` and `reword`) for one domain spec using
 * `@orkestrel/reason` and `@orkestrel/interpret`, enforcing zero glossary gaps and verified
 * local provenance on every emitted row.
 *
 * @param spec - Domain definition, glossary, split, and subject quota
 * @param seed - Deterministic seed passed to `seededRandom`
 * @returns Ordered list of sealed study rows for this domain
 */
export function buildStudyDomainRows(
	spec: StudyDomainSpec,
	seed: number,
): readonly StudyRecordRow[] {
	const reasoner = createLogicalReasoner()
	const validation = reasoner.validate(spec.definition)
	if (!validation.valid) {
		throw new Error(`Invalid logical definition for study domain ${spec.domain}.`)
	}
	const narrator = createNarrator({ glossary: spec.glossary })
	const gaps = narrator.audit([spec.definition])
	if (gaps.length > 0) {
		throw new Error(
			`Study domain ${spec.domain} carries ${gaps.length} glossary gaps: ${JSON.stringify(gaps)}.`,
		)
	}
	const rulesText = renderAccount(narrator.describe(spec.definition), { detail: 'full' })
	const random = seededRandom(seed)
	const rows: StudyRecordRow[] = []
	for (const index of Array.from({ length: spec.subjects }, (_, offset) => offset)) {
		const target: StudyRecordLabel = index % 2 === 0 ? 'met' : 'unmet'
		const subject = buildStudySubject(spec.domain, index, target, random)
		const result = reasoner.reason(subject, spec.definition)
		if (result.reasoning !== 'logical' || !result.success || result.conclusion !== target) {
			throw new Error(
				`Study domain ${spec.domain} subject ${index} resolved to ${result.reasoning === 'logical' ? result.conclusion : result.reasoning} instead of ${target}.`,
			)
		}
		const account = narrator.narrate(spec.definition, result)
		const subjectText = renderSubject(subject, narrator)
		const reasonsText = renderAccount(account, { detail: 'reasons' })
		const lineText = renderAccount(account, { detail: 'line' })
		const ordinal = String(index + 1).padStart(3, '0')
		const group = `${spec.domain}-${ordinal}`
		const digest = computeStudyTextSHA256(
			JSON.stringify({ domain: spec.domain, group, subject, conclusion: result.conclusion }),
		)
		const provenance: RowProvenance = {
			source: `orkestrel-reason-interpret-${spec.domain}`,
			licence: STUDY_RECORDS_LICENCE,
			generator: STUDY_RECORDS_GENERATOR,
			date: STUDY_RECORDS_DATE,
			digest,
		}
		checkRowProvenance(provenance)
		const verdictPrompt = [
			'Rules:',
			rulesText,
			'',
			`Subject: ${subjectText}`,
			'Answer with one word, met or unmet.',
			'Verdict:',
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
			'Account:',
			reasonsText,
			'',
			'Reword the preceding account into one concise factual sentence preserving the verdict and decisive reasons.',
			'Summary:',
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
 * Builds the sixteen fixed base-capability prompt specifications with verified local provenance.
 *
 * @returns Ordered list of sealed base-capability prompt specifications
 */
export function buildStudyBasePrompts(): readonly StudyPromptSpec[] {
	return STUDY_RECORDS_BASE_PROMPTS.map((entry) => {
		const provenance: RowProvenance = {
			source: 'orkestrel-train-base-prompts',
			licence: STUDY_RECORDS_LICENCE,
			generator: STUDY_RECORDS_GENERATOR,
			date: STUDY_RECORDS_DATE,
			digest: computeStudyTextSHA256(JSON.stringify(entry)),
		}
		checkRowProvenance(provenance)
		return {
			id: entry.id,
			category: entry.category,
			group: entry.id,
			prompt: entry.prompt,
			target: entry.target,
			provenance,
		}
	})
}

/**
 * Computes the overall SHA-256 manifest digest across all sealed file digests in sorted key order.
 *
 * @param files - Map of filename to sealed file digest record
 * @returns Lowercase 64-character SHA-256 hex digest
 */
export function computeStudyManifestDigest(files: Readonly<Record<string, StudySealFile>>): string {
	const canonical = Object.keys(files)
		.toSorted()
		.map((name) => `${name}:${files[name]?.sha256 ?? ''}`)
		.join('\n')
	return computeStudyTextSHA256(`${canonical}\n`)
}

/**
 * Generates all five domain JSONL datasets, the fixed base-capability prompts JSONL, and the
 * pre-inference `seal.json` manifest deterministically from one seed.
 *
 * @param seed - Base integer seed. Default: `STUDY_RECORDS_SEED`
 * @returns Complete in-memory generated datasets, serialized JSONL text, and seal manifest
 */
export function generateStudyRecordsBundle(
	seed: number = STUDY_RECORDS_SEED,
): StudyGeneratedBundle {
	const specs = buildStudyDomainSpecs()
	const byDomain = new Map<StudyRecordDomain, readonly StudyRecordRow[]>()
	const countsByDomain = new Map<StudyRecordDomain, StudyDomainCount>()
	for (const [offset, spec] of specs.entries()) {
		const rows = buildStudyDomainRows(spec, seed + (offset + 1) * 1009)
		byDomain.set(spec.domain, rows)
		countsByDomain.set(spec.domain, {
			split: spec.split,
			total: rows.length,
			verdict: rows.filter((row) => row.task === 'verdict').length,
			reword: rows.filter((row) => row.task === 'reword').length,
			met: rows.filter((row) => row.label === 'met').length,
			unmet: rows.filter((row) => row.label === 'unmet').length,
			groups: new Set(rows.map((row) => row.group)).size,
		})
	}
	const rowsByDomain: Readonly<Record<StudyRecordDomain, readonly StudyRecordRow[]>> = {
		berth: byDomain.get('berth') ?? [],
		loan: byDomain.get('loan') ?? [],
		lease: byDomain.get('lease') ?? [],
		shipment: byDomain.get('shipment') ?? [],
		permit: byDomain.get('permit') ?? [],
	}
	const emptyCount: StudyDomainCount = {
		split: 'train',
		total: 0,
		verdict: 0,
		reword: 0,
		met: 0,
		unmet: 0,
		groups: 0,
	}
	const domainCounts: Readonly<Record<StudyRecordDomain, StudyDomainCount>> = {
		berth: countsByDomain.get('berth') ?? emptyCount,
		loan: countsByDomain.get('loan') ?? emptyCount,
		lease: countsByDomain.get('lease') ?? emptyCount,
		shipment: countsByDomain.get('shipment') ?? emptyCount,
		permit: countsByDomain.get('permit') ?? emptyCount,
	}
	const prompts = buildStudyBasePrompts()

	const jsonlEntries: ReadonlyArray<readonly [string, string]> = [
		...STUDY_RECORDS_DOMAINS.map((domain): readonly [string, string] => [
			`${domain}.jsonl`,
			`${rowsByDomain[domain].map((row) => JSON.stringify(row)).join('\n')}\n`,
		]),
		['prompts.jsonl', `${prompts.map((entry) => JSON.stringify(entry)).join('\n')}\n`],
	]
	const jsonlByFile: Readonly<Record<string, string>> = Object.fromEntries(jsonlEntries)
	const files: Readonly<Record<string, StudySealFile>> = Object.fromEntries(
		jsonlEntries.map(([name, text]) => [
			name,
			{
				bytes: Buffer.byteLength(text, 'utf8'),
				lines: text.split('\n').filter((line) => line.length > 0).length,
				sha256: computeStudyTextSHA256(text),
			},
		]),
	)
	const totalRows = STUDY_RECORDS_DOMAINS.reduce(
		(sum, domain) => sum + rowsByDomain[domain].length,
		0,
	)
	const seal: StudySealManifest = {
		version: 1,
		seed,
		date: STUDY_RECORDS_DATE,
		generator: STUDY_RECORDS_GENERATOR,
		domains: {
			train: STUDY_RECORDS_TRAIN_DOMAINS,
			test: STUDY_RECORDS_TEST_DOMAINS,
			keep: STUDY_RECORDS_KEEP_DOMAINS,
		},
		tasks: STUDY_RECORDS_TASKS,
		counts: {
			totalRows,
			prompts: prompts.length,
			domains: domainCounts,
		},
		files,
		digest: computeStudyManifestDigest(files),
	}
	return { rowsByDomain, prompts, jsonlByFile, seal }
}

/**
 * Verifies a map of raw JSONL file bytes against a `StudySealManifest`, reporting every digest,
 * byte-length, line-count, missing-file, or manifest-digest mismatch.
 *
 * @param seal - Sealed manifest loaded from `seal.json`
 * @param files - Map of filename to raw file bytes
 * @returns List of human-readable verification violations (empty when intact)
 */
export function verifyStudySeal(
	seal: StudySealManifest,
	files: Readonly<Record<string, Uint8Array>>,
): readonly string[] {
	const violations: string[] = []
	const expectedDigest = computeStudyManifestDigest(seal.files)
	if (seal.digest !== expectedDigest) {
		violations.push(`Manifest digest mismatch: expected ${expectedDigest}, found ${seal.digest}.`)
	}
	for (const [name, expected] of Object.entries(seal.files)) {
		const raw = files[name]
		if (raw === undefined) {
			violations.push(`Missing sealed file ${name}.`)
			continue
		}
		if (raw.byteLength !== expected.bytes) {
			violations.push(
				`File ${name} byte length mismatch: expected ${expected.bytes}, found ${raw.byteLength}.`,
			)
		}
		const actualSha = computeStudyBytesSHA256(raw)
		if (actualSha !== expected.sha256) {
			violations.push(
				`File ${name} SHA-256 mismatch: expected ${expected.sha256}, found ${actualSha}.`,
			)
		}
		const lines = Buffer.from(raw)
			.toString('utf8')
			.split('\n')
			.filter((line) => line.length > 0).length
		if (lines !== expected.lines) {
			violations.push(
				`File ${name} line count mismatch: expected ${expected.lines}, found ${lines}.`,
			)
		}
	}
	return violations
}

/**
 * Selects the deterministic stratified headroom evaluation slice across all five domains and all
 * sixteen base-capability prompts.
 *
 * @param bundle - Generated or loaded study bundle
 * @returns Balanced verdict rows, reword rows, and base-capability prompts
 */
export function selectStudyHeadroomSlice(bundle: StudyGeneratedBundle): {
	readonly verdict: readonly StudyRecordRow[]
	readonly reword: readonly StudyRecordRow[]
	readonly prompts: readonly StudyPromptSpec[]
} {
	const verdict = STUDY_RECORDS_DOMAINS.flatMap((domain) =>
		bundle.rowsByDomain[domain]
			.filter((row) => row.task === 'verdict')
			.slice(0, STUDY_RECORDS_VERDICT_SLICE_PER_DOMAIN),
	)
	const reword = STUDY_RECORDS_DOMAINS.flatMap((domain) =>
		bundle.rowsByDomain[domain]
			.filter((row) => row.task === 'reword')
			.slice(0, STUDY_RECORDS_REWORD_SLICE_PER_DOMAIN),
	)
	return { verdict, reword, prompts: bundle.prompts }
}

/**
 * Parses the leading alphabetic verdict word (`met` or `unmet`) from strict greedy model output.
 *
 * @param output - Raw decoded greedy model output
 * @returns `'met'`, `'unmet'`, or `null` when neither leads the output
 */
export function parseStudyVerdictOutput(output: string): StudyRecordLabel | null {
	const match = output.trim().match(/^[A-Za-z]+/)
	const token = match?.[0]?.toLowerCase()
	if (token === 'met' || token === 'unmet') return token
	return null
}

/**
 * Computes case-insensitive alphanumeric word-set F1 overlap between predicted and expected text.
 *
 * @param predicted - Model rewording output
 * @param expected - Canonical single-line `@orkestrel/interpret` summary
 * @returns Word-set F1 overlap in `[0, 1]` rounded to 6 decimal places
 */
export function computeStudyWordOverlap(predicted: string, expected: string): number {
	const predictedWords = new Set(predicted.toLowerCase().match(/[a-z0-9]+/g) ?? [])
	const expectedWords = new Set(expected.toLowerCase().match(/[a-z0-9]+/g) ?? [])
	if (predictedWords.size === 0 || expectedWords.size === 0) return 0
	const shared = [...predictedWords].filter((word) => expectedWords.has(word)).length
	if (shared === 0) return 0
	return roundStudyMetric((2 * shared) / (predictedWords.size + expectedWords.size))
}

/**
 * Checks whether a reworded summary preserves the expected verdict polarity (`holds` vs `does not hold`).
 *
 * @param output - Model rewording output
 * @param label - Ground-truth verdict label (`met` or `unmet`)
 * @returns True if the output states the matching polarity without contradicting it
 */
export function matchesStudyVerdictPolarity(output: string, label: StudyRecordLabel): boolean {
	const lower = output.toLowerCase()
	const negative =
		lower.includes('does not hold') ||
		lower.includes('not hold') ||
		lower.includes('unmet') ||
		lower.includes('denied') ||
		lower.includes('fails')
	const positive = lower.includes('holds') || /\bmet\b/.test(lower) || lower.includes('approved')
	return label === 'unmet' ? negative : positive && !negative
}

/**
 * Computes exact double-precision continuation token log-probabilities and next-token greedy match
 * for one fixed base-capability prompt on a loaded `BackboneInterface`.
 *
 * @param backbone - Loaded strict backbone
 * @param spec - Base-capability prompt specification
 * @returns Recorded prompt logprob sample
 */
export async function measureStudyPromptLogprob(
	backbone: BackboneInterface,
	spec: StudyPromptSpec,
): Promise<StudyPromptSample> {
	const promptTokens = backbone.tokenizer.encode(spec.prompt)
	const fullTokens = backbone.tokenizer.encode(`${spec.prompt}${spec.target}`)
	const prefixAligned =
		fullTokens.length > promptTokens.length &&
		promptTokens.every((token, index) => fullTokens[index] === token)
	const targetTokens = prefixAligned
		? fullTokens.slice(promptTokens.length)
		: backbone.tokenizer.encode(spec.target)
	if (targetTokens.length === 0) {
		throw new Error(`Prompt ${spec.id} encoded to zero target tokens.`)
	}
	const tokenLogprobs: number[] = []
	const boundary: Array<{ readonly id: number; readonly text: string }> = []
	for (const offset of Array.from({ length: targetTokens.length }, (_, index) => index)) {
		const targetToken = targetTokens[offset]
		if (targetToken === undefined) continue
		const prefix = [...promptTokens, ...targetTokens.slice(0, offset)]
		const logits = await backbone.predict(prefix)
		const maxLogit = logits.reduce(
			(best, value) => (value > best ? value : best),
			Number.NEGATIVE_INFINITY,
		)
		const sumExp = logits.reduce((sum, value) => sum + Math.exp(value - maxLogit), 0)
		const logSumExp = maxLogit + Math.log(sumExp)
		const targetLogit = logits[targetToken]
		if (targetLogit === undefined || !Number.isFinite(targetLogit)) {
			throw new Error(`Missing finite logit for token ${targetToken} on prompt ${spec.id}.`)
		}
		tokenLogprobs.push(targetLogit - logSumExp)
		if (offset === 0) {
			const topId = logits.reduce(
				(best, value, index) => (value > (logits[best] ?? Number.NEGATIVE_INFINITY) ? index : best),
				0,
			)
			boundary.push({ id: topId, text: backbone.tokenizer.decode([topId]) })
		}
	}
	const sumLogprob = tokenLogprobs.reduce((sum, value) => sum + value, 0)
	const firstBoundary = boundary[0]
	if (firstBoundary === undefined) {
		throw new Error(`Missing boundary argmax reading for prompt ${spec.id}.`)
	}
	return {
		id: spec.id,
		category: spec.category,
		targetTokens: targetTokens.length,
		sumLogprob: roundStudyMetric(sumLogprob),
		meanLogprob: roundStudyMetric(sumLogprob / targetTokens.length),
		topTokenId: firstBoundary.id,
		topTokenText: firstBoundary.text,
		firstTargetMatch: firstBoundary.id === targetTokens[0],
	}
}

/**
 * Generates strict greedy output text for one prompt up to `limit` tokens.
 *
 * @param backbone - Loaded strict backbone
 * @param prompt - Raw prompt text
 * @param limit - Maximum number of tokens to generate
 * @returns Decoded generated text
 */
export async function generateStudyGreedyText(
	backbone: BackboneInterface,
	prompt: string,
	limit: number,
): Promise<string> {
	const tokens = backbone.tokenizer.encode(prompt)
	const generated = await Array.fromAsync(backbone.generate(tokens, { limit }))
	return backbone.tokenizer.decode(generated)
}

/**
 * Summarizes accuracy counts for a subset of verdict samples.
 *
 * @param samples - Evaluated verdict samples in one bucket
 * @returns Count, correct count, and rounded accuracy
 */
export function summarizeStudyAccuracy(
	samples: readonly StudyVerdictSample[],
): StudyAccuracyBucket {
	const count = samples.length
	const correct = samples.filter((sample) => sample.correct).length
	return {
		count,
		correct,
		accuracy: count === 0 ? 0 : roundStudyMetric(correct / count),
	}
}

/**
 * Measures untrained strict greedy headroom across the stratified verdict slice, reword slice, and
 * all fixed base-capability prompt logprobs on one loaded `BackboneInterface`.
 *
 * @param backbone - Loaded strict backbone
 * @param model - Model identifier recorded in `headroom.json`
 * @param bundle - Generated sealed bundle
 * @returns Complete untrained headroom measurements for `model`
 */
export async function measureStudyModelHeadroom(
	backbone: BackboneInterface,
	model: StudyHeadroomModel,
	bundle: StudyGeneratedBundle,
): Promise<StudyModelHeadroom> {
	const slice = selectStudyHeadroomSlice(bundle)
	const verdictSamples: StudyVerdictSample[] = []
	for (const row of slice.verdict) {
		const output = await generateStudyGreedyText(
			backbone,
			row.prompt,
			STUDY_RECORDS_VERDICT_MAX_TOKENS,
		)
		const parsed = parseStudyVerdictOutput(output)
		verdictSamples.push({
			id: row.id,
			domain: row.domain,
			split: row.split,
			expected: row.label,
			output,
			parsed,
			correct: parsed === row.label,
		})
	}
	const rewordSamples: StudyRewordSample[] = []
	for (const row of slice.reword) {
		const output = await generateStudyGreedyText(
			backbone,
			row.prompt,
			STUDY_RECORDS_REWORD_MAX_TOKENS,
		)
		rewordSamples.push({
			id: row.id,
			domain: row.domain,
			split: row.split,
			label: row.label,
			expected: row.expected,
			output,
			exact: output.trim() === row.expected,
			overlap: computeStudyWordOverlap(output, row.expected),
			verdictPreserved: matchesStudyVerdictPolarity(output, row.label),
		})
	}
	const promptSamples: StudyPromptSample[] = []
	for (const spec of slice.prompts) {
		promptSamples.push(await measureStudyPromptLogprob(backbone, spec))
	}

	const verdictExact = verdictSamples.filter((sample) => sample.correct).length
	const verdictParseable = verdictSamples.filter((sample) => sample.parsed !== null).length
	const byDomain: Readonly<Record<StudyRecordDomain, StudyAccuracyBucket>> = {
		berth: summarizeStudyAccuracy(verdictSamples.filter((sample) => sample.domain === 'berth')),
		loan: summarizeStudyAccuracy(verdictSamples.filter((sample) => sample.domain === 'loan')),
		lease: summarizeStudyAccuracy(verdictSamples.filter((sample) => sample.domain === 'lease')),
		shipment: summarizeStudyAccuracy(
			verdictSamples.filter((sample) => sample.domain === 'shipment'),
		),
		permit: summarizeStudyAccuracy(verdictSamples.filter((sample) => sample.domain === 'permit')),
	}
	const bySplit: Readonly<Record<StudyRecordSplit, StudyAccuracyBucket>> = {
		train: summarizeStudyAccuracy(verdictSamples.filter((sample) => sample.split === 'train')),
		test: summarizeStudyAccuracy(verdictSamples.filter((sample) => sample.split === 'test')),
		keep: summarizeStudyAccuracy(verdictSamples.filter((sample) => sample.split === 'keep')),
	}

	const rewordExact = rewordSamples.filter((sample) => sample.exact).length
	const rewordOverlapSum = rewordSamples.reduce((sum, sample) => sum + sample.overlap, 0)
	const rewordPolarity = rewordSamples.filter((sample) => sample.verdictPreserved).length

	const promptSumMean =
		promptSamples.reduce((sum, sample) => sum + sample.sumLogprob, 0) / promptSamples.length
	const promptTokenMean =
		promptSamples.reduce((sum, sample) => sum + sample.meanLogprob, 0) / promptSamples.length
	const promptFirstMatch = promptSamples.filter((sample) => sample.firstTargetMatch).length

	return {
		model,
		quantization: 'q8_0',
		backboneDigest: backbone.digest,
		verdict: {
			sampleCount: verdictSamples.length,
			maxTokens: STUDY_RECORDS_VERDICT_MAX_TOKENS,
			exactMatch: verdictExact,
			accuracy: roundStudyMetric(verdictExact / verdictSamples.length),
			parseable: verdictParseable,
			parseableRate: roundStudyMetric(verdictParseable / verdictSamples.length),
			byDomain,
			bySplit,
			samples: verdictSamples,
		},
		reword: {
			sampleCount: rewordSamples.length,
			maxTokens: STUDY_RECORDS_REWORD_MAX_TOKENS,
			exactMatch: rewordExact,
			accuracy: roundStudyMetric(rewordExact / rewordSamples.length),
			meanTokenOverlap: roundStudyMetric(rewordOverlapSum / rewordSamples.length),
			verdictPreserved: rewordPolarity,
			verdictPreservedRate: roundStudyMetric(rewordPolarity / rewordSamples.length),
			samples: rewordSamples,
		},
		prompts: {
			sampleCount: promptSamples.length,
			meanSumLogprob: roundStudyMetric(promptSumMean),
			meanTokenLogprob: roundStudyMetric(promptTokenMean),
			exactNextTokenMatch: promptFirstMatch,
			exactNextTokenRate: roundStudyMetric(promptFirstMatch / promptSamples.length),
			samples: promptSamples,
		},
	}
}

/**
 * Reads and validates `studies/records/seal.json` from `directory`.
 *
 * @param directory - Path to the sealed records directory
 * @returns Validated `StudySealManifest`
 */
export function readStudySealManifest(directory: string): StudySealManifest {
	const parsed = parseJSON(readFileSync(join(directory, 'seal.json'), 'utf8'))
	if (!isStudySealManifest(parsed)) {
		throw new Error(`Invalid seal.json in ${directory}.`)
	}
	return parsed
}

/**
 * Reads and validates `studies/records/headroom.json` from `directory`.
 *
 * @param directory - Path to the sealed records directory
 * @returns Validated `StudyHeadroomReport`
 */
export function readStudyHeadroomReport(directory: string): StudyHeadroomReport {
	const parsed = parseJSON(readFileSync(join(directory, 'headroom.json'), 'utf8'))
	if (!isStudyHeadroomReport(parsed)) {
		throw new Error(`Invalid headroom.json in ${directory}.`)
	}
	return parsed
}

/**
 * Reads all raw JSONL files named in `seal.files` from `directory`.
 *
 * @param directory - Path to the sealed records directory
 * @param seal - Sealed manifest naming every JSONL file
 * @returns Map of filename to raw `Uint8Array` bytes
 */
export function readStudySealedFiles(
	directory: string,
	seal: StudySealManifest,
): Readonly<Record<string, Uint8Array>> {
	return Object.fromEntries(
		Object.keys(seal.files).map((name) => [name, readFileSync(join(directory, name))]),
	)
}

/**
 * Scans UTF-8 text for any case-insensitive occurrence of hosted-model provenance markers.
 *
 * @param text - Text to scan
 * @returns List of matched hosted-model markers (empty when clean)
 */
export function findStudyHostedMarkers(text: string): readonly string[] {
	const lower = text.toLowerCase()
	const markers: readonly string[] = [
		'anthropic',
		'openai',
		'google',
		'xai',
		'claude',
		'chatgpt',
		'gpt-',
		'gemini',
		'grok',
	]
	return markers.filter((marker) => lower.includes(marker))
}

/**
 * Collects all `.ts` files beneath `directory` and scans them for imports of forbidden
 * consumer-side packages (`@orkestrel/reason`, `@orkestrel/interpret`, `@orkestrel/qualifier`,
 * `@orkestrel/rater`, `@orkestrel/study`).
 *
 * @param directory - Directory to scan (typically `src/`)
 * @returns List of violation strings naming file path and forbidden specifier (empty when clean)
 */
export function scanStudySidePackageImports(directory: string): readonly string[] {
	const forbidden: readonly string[] = [
		'@orkestrel/reason',
		'@orkestrel/interpret',
		'@orkestrel/qualifier',
		'@orkestrel/rater',
		'@orkestrel/study',
	]
	const violations: string[] = []
	const pending: string[] = [directory]
	while (pending.length > 0) {
		const current = pending.pop()
		if (current === undefined) continue
		for (const entry of readdirSync(current, { withFileTypes: true })) {
			const full = join(current, entry.name)
			if (entry.isDirectory()) {
				pending.push(full)
				continue
			}
			if (!entry.name.endsWith('.ts')) continue
			const source = readFileSync(full, 'utf8')
			for (const pkg of forbidden) {
				if (source.includes(pkg)) {
					violations.push(`${full}: references ${pkg}`)
				}
			}
		}
	}
	return violations
}

/**
 * Runs a fast live strict greedy spot-check on one loaded `BackboneInterface` covering two verdict
 * rows, one reword row, and two base-capability prompts, verifying exact parity against
 * `modelHeadroom`.
 *
 * @param backbone - Loaded strict backbone
 * @param modelHeadroom - Recorded headroom block from `headroom.json`
 * @param bundle - Generated sealed bundle
 * @returns List of parity mismatch strings (empty when every spot-check matches)
 */
export async function verifyStudyHeadroomSpotCheck(
	backbone: BackboneInterface,
	modelHeadroom: StudyModelHeadroom,
	bundle: StudyGeneratedBundle,
): Promise<readonly string[]> {
	const mismatches: string[] = []
	if (backbone.digest !== modelHeadroom.backboneDigest) {
		mismatches.push(
			`Backbone digest mismatch for ${modelHeadroom.model}: live=${backbone.digest}, recorded=${modelHeadroom.backboneDigest}.`,
		)
	}
	const allRows = STUDY_RECORDS_DOMAINS.flatMap((domain) => bundle.rowsByDomain[domain])
	const rowById = new Map(allRows.map((row) => [row.id, row] as const))
	const promptById = new Map(bundle.prompts.map((entry) => [entry.id, entry] as const))

	for (const id of ['berth-001-verdict', 'permit-001-verdict']) {
		const row = rowById.get(id)
		const recorded = modelHeadroom.verdict.samples.find((sample) => sample.id === id)
		if (row === undefined || recorded === undefined) {
			mismatches.push(`Missing verdict spot-check row ${id}.`)
			continue
		}
		const liveOutput = await generateStudyGreedyText(
			backbone,
			row.prompt,
			STUDY_RECORDS_VERDICT_MAX_TOKENS,
		)
		const liveParsed = parseStudyVerdictOutput(liveOutput)
		if (liveOutput !== recorded.output || liveParsed !== recorded.parsed) {
			mismatches.push(
				`Verdict spot-check ${id} mismatch on ${modelHeadroom.model}: live=${JSON.stringify(liveOutput)}, recorded=${JSON.stringify(recorded.output)}.`,
			)
		}
	}

	const rewordId = 'shipment-001-reword'
	const rewordRow = rowById.get(rewordId)
	const recordedReword = modelHeadroom.reword.samples.find((sample) => sample.id === rewordId)
	if (rewordRow === undefined || recordedReword === undefined) {
		mismatches.push(`Missing reword spot-check row ${rewordId}.`)
	} else {
		const liveReword = await generateStudyGreedyText(
			backbone,
			rewordRow.prompt,
			STUDY_RECORDS_REWORD_MAX_TOKENS,
		)
		if (liveReword !== recordedReword.output) {
			mismatches.push(
				`Reword spot-check ${rewordId} mismatch on ${modelHeadroom.model}: live=${JSON.stringify(liveReword)}, recorded=${JSON.stringify(recordedReword.output)}.`,
			)
		}
	}

	for (const id of ['base-001', 'base-005']) {
		const spec = promptById.get(id)
		const recorded = modelHeadroom.prompts.samples.find((sample) => sample.id === id)
		if (spec === undefined || recorded === undefined) {
			mismatches.push(`Missing base prompt spot-check ${id}.`)
			continue
		}
		const livePrompt = await measureStudyPromptLogprob(backbone, spec)
		if (
			livePrompt.targetTokens !== recorded.targetTokens ||
			livePrompt.topTokenId !== recorded.topTokenId ||
			livePrompt.topTokenText !== recorded.topTokenText ||
			livePrompt.firstTargetMatch !== recorded.firstTargetMatch ||
			Math.abs(livePrompt.sumLogprob - recorded.sumLogprob) > 1e-5 ||
			Math.abs(livePrompt.meanLogprob - recorded.meanLogprob) > 1e-5
		) {
			mismatches.push(
				`Prompt spot-check ${id} mismatch on ${modelHeadroom.model}: live=${JSON.stringify(livePrompt)}, recorded=${JSON.stringify(recorded)}.`,
			)
		}
	}

	return mismatches
}
