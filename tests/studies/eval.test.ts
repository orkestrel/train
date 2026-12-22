import type {
	CardArm,
	CardFailures,
	CardPaired,
	CardSuite,
	DevReadInput,
	TransparencyCardDraft,
} from '../../studies/eval/index.ts'
import { createScratch } from '@orkestrel/test/server'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	buildTransparencyCard,
	CARD_DOMAINS,
	CARD_PERTURBATIONS,
	CARD_SCHEMA,
	CARD_SUPPRESSED,
	CARD_SUPPRESSED_ABSTAIN,
	CARD_SUPPRESSED_BUCKETS,
	computeCardDigest,
	computeMaskDependency,
	computeSelectionPenalty,
	computeWilsonInterval,
	deriveDevGovernance,
	deriveDevReceipt,
	executeDevRead,
	isDevRead,
	isTransparencyCard,
	parseTransparencyCard,
	readDevLedger,
	recordDevRead,
	refuseCardFindings,
	scanTransparencyCard,
	suppressTransparencyCard,
	writeTransparencyCard,
} from '../../studies/eval/index.ts'

const DIGEST_A = 'a'.repeat(64)
const DIGEST_B = 'b'.repeat(64)

const READ: DevReadInput = {
	suite: 'nova400',
	rung: '125M-S2',
	digest: DIGEST_A,
	candidate: DIGEST_B,
	rows: 200,
}

const EVEN: CardPaired = { fixed: 0, broken: 0, unchanged: 1_000, p: 1 }

const FAILURES: CardFailures = {
	buckets: {
		invalid_output: 0,
		positional_operands: 0,
		ungrounded_constant: 0,
		wrong_cell: 10,
		wrong_period: 0,
		unit_or_scale: 0,
		wrong_operator: 0,
		reversed_operands: 12,
		wrong_intent: 0,
		missed_abstain: 0,
		false_abstain: 8,
		other: 10,
	},
	tags: {
		signFlip: 9,
		cueAbsorption: 0,
		scopeViolation: 0,
		hallucinatedApi: 0,
		nodeBoundaryLeak: 0,
	},
}

const CARD_EMPTY_BUCKETS: CardFailures['buckets'] = {
	...FAILURES.buckets,
	wrong_cell: 0,
	reversed_operands: 0,
	false_abstain: 0,
	other: 0,
}

function buildArm(exact: number, valid: number): CardArm {
	return {
		total: 200,
		exact,
		wilson: computeWilsonInterval(exact, 200),
		valid,
		unsafe: { emitted: 11, constrained: 12, committed: 0 },
		refused: 6,
		credited: 0,
	}
}

function buildSuite(role: CardSuite['role']): CardSuite {
	return {
		name: 'nova400',
		digest: DIGEST_A,
		grader: 'nova-grader/v2',
		role,
		raw: buildArm(150, 190),
		masked: buildArm(160, 200),
		dependency: 0.0625,
		failures: FAILURES,
	}
}

function buildDraft(): TransparencyCardDraft {
	const flips = { fixed: 0, broken: 0, unchanged: 0 }
	return {
		generatedAt: '2026-12-21T10:00:00.000Z',
		rungId: '125M-S2',
		parentRungId: '64M-S2',
		evaluationMode: 'dev',
		artifact: {
			name: 'scratch-125m-v1-s2',
			category: 'model',
			parameters: 125_000_000,
			format: 'Q8_0',
			tiedHeadFormat: 'Q8_0',
			vocabularySize: 16_384,
			contextLimit: 4_096,
			digest: DIGEST_A,
			tokenizer: 'nova-16k',
			activeAdapters: [],
		},
		lineage: {
			parent: 'scratch-125m-v1-s1',
			lake: 'sovereign-lake/v6',
			vault: 'v2',
			feed: 'sft-feed',
			wheel: 'kiln-wheel',
			tokens: 600_000_000,
			units: 12.5,
			generalReplayShare: 0.25,
			maxCumulativeExposure: 2,
			finalTrainLossNats: 0.02,
		},
		suites: [buildSuite('primary_promotion')],
		transitions: [
			{
				suite: 'nova400',
				against: DIGEST_B,
				overall: { fixed: 12, broken: 6, unchanged: 182, p: 62_360 / 262_144 },
				buckets: {
					invalid_output: flips,
					positional_operands: flips,
					ungrounded_constant: flips,
					wrong_cell: { fixed: 4, broken: 2, unchanged: 6 },
					wrong_period: flips,
					unit_or_scale: flips,
					wrong_operator: flips,
					reversed_operands: { fixed: 8, broken: 4, unchanged: 8 },
					wrong_intent: flips,
					missed_abstain: flips,
					false_abstain: flips,
					other: flips,
				},
				bucketShifts: [{ from: 'reversed_operands', to: 'wrong_intent', count: 2 }],
			},
		],
		calibration: {
			rows: 1_000,
			brier: 0.08,
			ece: 0.03,
			aurc: 0.05,
			curve: [0.2, 0.4, 0.6, 0.8, 1].map((coverage) => ({ coverage, risk: coverage / 10 })),
			abstain: { precision: 0.9, recall: 0.9, f1: 0.9, falseAbstain: 8, missedAbstain: 0 },
		},
		forgetting: [
			...CARD_DOMAINS.map((domain) => ({
				domain,
				windows: 200,
				positions: 25_600,
				before: 2.1,
				after: 2.15,
			})),
			{ domain: 'core', delta: -0.5 },
		],
		quantization: {
			reference: 'F32',
			shippedFormat: 'Q8_0',
			rows: 1_000,
			tasks: EVEN,
			signs: 0,
			unsafe: 0,
			divergence: 0.002,
			logit: 0.2734,
			match: 1,
			prose: 0.010338,
		},
		perturbation: CARD_PERTURBATIONS.map((name) => ({
			name,
			rows: 1_000,
			consistent: 990,
			exact: EVEN,
			unsafe: 0,
		})),
		runtime: [
			{
				device: 'webgpu-chromium',
				context: 4_096,
				adapters: 0,
				vramMiB: 800.25,
				tabRamMiB: 200.5,
				tabPlusVramMiB: 1_000.75,
				gpuProcessRamMiB: 948.48,
				gpuProcessRamDeltaMiB: 850.93,
				wasmHeapMiB: 64,
				cpuOffloadBytes: 0,
				prefill: 900,
				decode: 48.76,
				p50: 300,
				p95: 580,
				fast: 0.9,
				escalated: 0.1,
			},
		],
		governance: {
			reads: { nova400: 3 },
			selectionBiasPenaltyPp: 0,
			looks: '0/2',
			thresholds: DIGEST_B,
			approver: null,
			locked: false,
			leak: false,
		},
	}
}

function buildSealedDraft(
	suite: CardSuite,
	overall: CardPaired = { fixed: 12, broken: 6, unchanged: 182, p: 62_360 / 262_144 },
): TransparencyCardDraft {
	const draft = buildDraft()
	return {
		...draft,
		evaluationMode: 'sealed_look_1',
		suites: [suite],
		transitions: [{ suite: suite.name, against: DIGEST_B, overall }],
		governance: { ...draft.governance, looks: '1/2', approver: 'owner', locked: true },
	}
}

function spendReads(filePath: string, count: number): void {
	for (const input of Array.from({ length: count }, () => READ)) recordDevRead(filePath, input)
}

describe('buildTransparencyCard', () => {
	it('returns a card that survives a JSON round trip', () => {
		const card = buildTransparencyCard(buildDraft())
		expect(card.schema).toBe(CARD_SCHEMA)
		expect(scanTransparencyCard(card)).toEqual([])
		expect(parseTransparencyCard(JSON.stringify(card))).toEqual(card)
		expect(parseTransparencyCard('{"schema":')).toBeUndefined()
	})

	it('keeps small dev counts visible', () => {
		const card = buildTransparencyCard(buildDraft())
		expect(card.transitions[0]?.buckets?.wrong_cell).toEqual({ fixed: 4, broken: 2, unchanged: 6 })
		expect(card.suites).toEqual(buildDraft().suites)
		expect(card.calibration).toEqual(buildDraft().calibration)
	})

	it('refuses an undeclared member without repeating its text', () => {
		const leaking = { ...buildDraft(), completion: 'sealed answer text' }
		expect(() => Reflect.apply(buildTransparencyCard, undefined, [leaking])).toThrow(
			/completion refused/u,
		)
		expect(() => Reflect.apply(buildTransparencyCard, undefined, [leaking])).not.toThrow(
			/sealed answer text/u,
		)
	})

	it('refuses a wrong sealed count that suppression would hide', () => {
		const suite = buildSuite('sealed')
		const wrong = {
			...suite,
			failures: { ...FAILURES, buckets: { ...FAILURES.buckets, other: 3 } },
		}
		expect(() => buildTransparencyCard(buildSealedDraft(wrong))).toThrow(/sum to the misses/u)
	})
})

describe('buildTransparencyCard on a sealed look', () => {
	it('keeps cells of 5 or more and every zero visible', () => {
		const card = buildTransparencyCard(buildSealedDraft(buildSuite('sealed')))
		expect(card.suites[0]).toEqual(buildSuite('sealed'))
		expect(card.transitions[0]?.overall.broken).toBe(6)
	})

	it('keeps arm cells that leave 0 or at least 5 rows of the total visible', () => {
		const raw = { ...buildArm(195, 195), refused: 5 }
		const buckets = { ...CARD_EMPTY_BUCKETS, invalid_output: 5 }
		const suite = {
			...buildSuite('sealed'),
			raw,
			dependency: computeMaskDependency(195, 160),
			failures: { ...FAILURES, buckets },
		}
		const card = buildTransparencyCard(buildSealedDraft(suite))
		expect(card.suites[0]).toEqual(suite)
	})

	it.each([3, 997])('withholds the abstention block of a falseAbstain count of %i', (count) => {
		const draft = buildSealedDraft(buildSuite('sealed'))
		const abstain = { ...draft.calibration.abstain, falseAbstain: count }
		const card = buildTransparencyCard({
			...draft,
			calibration: { ...draft.calibration, abstain },
		})
		expect(card.calibration.abstain).toEqual(CARD_SUPPRESSED_ABSTAIN)
		const open = { ...card, calibration: { ...card.calibration, abstain } }
		const rehashed = { ...open, cardSha256: computeCardDigest(open) }
		expect(scanTransparencyCard(rehashed)).toEqual([
			{
				path: 'suites',
				message: 'must withhold small sealed cells and every value that reveals one',
			},
		])
	})

	it('withholds every calibration measure', () => {
		const card = buildTransparencyCard(buildSealedDraft(buildSuite('sealed')))
		expect(card.calibration).toEqual({
			rows: 1_000,
			brier: CARD_SUPPRESSED,
			ece: CARD_SUPPRESSED,
			aurc: CARD_SUPPRESSED,
			curve: CARD_SUPPRESSED,
			abstain: CARD_SUPPRESSED_ABSTAIN,
		})
		expect(isTransparencyCard(card)).toBe(true)
	})

	it.each(['brier', 'ece', 'aurc', 'curve'] as const)('refuses a raw %s', (name) => {
		const draft = buildSealedDraft(buildSuite('sealed'))
		const card = buildTransparencyCard(draft)
		const calibration = { ...card.calibration, [name]: draft.calibration[name] }
		const open = { ...card, calibration }
		const rehashed = { ...open, cardSha256: computeCardDigest(open) }
		expect(scanTransparencyCard(rehashed)).toEqual([
			{
				path: 'suites',
				message: 'must withhold small sealed cells and every value that reveals one',
			},
		])
	})

	it('withholds the counts that subtract from total to a small cell', () => {
		const raw = { ...buildArm(197, 197), refused: 0 }
		const buckets = { ...CARD_EMPTY_BUCKETS, invalid_output: 3 }
		const suite = {
			...buildSuite('sealed'),
			raw,
			dependency: computeMaskDependency(197, 160),
			failures: { ...FAILURES, buckets },
		}
		const card = buildTransparencyCard(buildSealedDraft(suite))
		expect(card.suites[0]?.raw.exact).toBe(CARD_SUPPRESSED)
		expect(card.suites[0]?.raw.valid).toBe(CARD_SUPPRESSED)
		expect(card.suites[0]?.raw.wilson).toBe(CARD_SUPPRESSED)
		expect(card.suites[0]?.dependency).toBe(CARD_SUPPRESSED)
		expect(card.suites[0]?.failures.buckets).toEqual(CARD_SUPPRESSED_BUCKETS)
		expect(isTransparencyCard(card)).toBe(true)
	})

	it('withholds a refused count and unsafe stages that leave a small remainder', () => {
		const raw = {
			...buildArm(0, 200),
			refused: 197,
			unsafe: { emitted: 196, constrained: 199, committed: 0 },
		}
		const buckets = { ...CARD_EMPTY_BUCKETS, false_abstain: 197, other: 3 }
		const suite = {
			...buildSuite('sealed'),
			raw,
			dependency: computeMaskDependency(0, 160),
			failures: { ...FAILURES, buckets },
		}
		const card = buildTransparencyCard(buildSealedDraft(suite))
		expect(card.suites[0]?.raw.refused).toBe(CARD_SUPPRESSED)
		expect(card.suites[0]?.raw.unsafe).toEqual({
			emitted: CARD_SUPPRESSED,
			constrained: CARD_SUPPRESSED,
			committed: 0,
		})
		expect(card.suites[0]?.raw.valid).toBe(200)
	})

	it.each([
		['valid less exact', buildArm(150, 152), ['exact', 'valid']],
		['total less exact and refused', buildArm(190, 190), ['exact', 'refused']],
	] as const)('withholds both cells that leave a small %s', (_label, raw, names) => {
		const suite = {
			...buildSuite('sealed'),
			raw,
			dependency: computeMaskDependency(Number(raw.exact), 160),
		}
		const failures = {
			...FAILURES,
			buckets: { ...CARD_EMPTY_BUCKETS, invalid_output: 200 - Number(raw.exact) },
		}
		const draft = buildSealedDraft({ ...suite, failures })
		const card = buildTransparencyCard(draft)
		for (const name of names) expect(card.suites[0]?.raw[name]).toBe(CARD_SUPPRESSED)
		expect(card.suites[0]?.raw.wilson).toBe(CARD_SUPPRESSED)
		expect(card.suites[0]?.dependency).toBe(CARD_SUPPRESSED)
		expect(card.suites[0]?.failures.buckets).toEqual(CARD_SUPPRESSED_BUCKETS)
		const open = { ...card, suites: [{ ...suite, failures }] }
		const rehashed = { ...open, cardSha256: computeCardDigest(open) }
		expect(scanTransparencyCard(rehashed)).toEqual([
			{
				path: 'suites',
				message: 'must withhold small sealed cells and every value that reveals one',
			},
		])
	})

	it.each([
		['the total', 197],
		['the visible misses', 47],
	])('withholds a tag that leaves a small remainder of %s', (_label, signFlip) => {
		const failures = { ...FAILURES, tags: { ...FAILURES.tags, signFlip } }
		const card = buildTransparencyCard(buildSealedDraft({ ...buildSuite('sealed'), failures }))
		expect(card.suites[0]?.failures.tags.signFlip).toBe(CARD_SUPPRESSED)
		expect(card.suites[0]?.raw.exact).toBe(150)
		const open = { ...card, suites: card.suites.map((suite) => ({ ...suite, failures })) }
		const rehashed = { ...open, cardSha256: computeCardDigest(open) }
		expect(scanTransparencyCard(rehashed)).toEqual([
			{
				path: 'suites',
				message: 'must withhold small sealed cells and every value that reveals one',
			},
		])
	})

	it('withholds the counts and p of a comparison that holds a small cell', () => {
		const overall = { fixed: 8, broken: 2, unchanged: 190, p: 0.109375 }
		const card = buildTransparencyCard(buildSealedDraft(buildSuite('sealed'), overall))
		expect(card.transitions[0]?.overall).toEqual({
			fixed: CARD_SUPPRESSED,
			broken: CARD_SUPPRESSED,
			unchanged: CARD_SUPPRESSED,
			p: CARD_SUPPRESSED,
		})
		expect(isTransparencyCard(card)).toBe(true)
	})

	it('withholds every bucket when one is small, so no remainder reveals it', () => {
		const suite = buildSuite('sealed')
		const buckets = { ...FAILURES.buckets, wrong_cell: 3, other: 17 }
		const card = buildTransparencyCard(
			buildSealedDraft({ ...suite, failures: { ...FAILURES, buckets } }),
		)
		expect(card.suites[0]?.failures.buckets).toEqual(CARD_SUPPRESSED_BUCKETS)
		expect(card.suites[0]?.failures.tags.signFlip).toBe(9)
	})

	it('withholds the interval, dependency, and buckets that reveal a small exact count', () => {
		const suite = { ...buildSuite('sealed'), raw: buildArm(4, 190), dependency: 0.975 }
		const card = buildTransparencyCard(buildSealedDraft(suite))
		expect(card.suites[0]?.raw.exact).toBe(CARD_SUPPRESSED)
		expect(card.suites[0]?.raw.wilson).toBe(CARD_SUPPRESSED)
		expect(card.suites[0]?.dependency).toBe(CARD_SUPPRESSED)
		expect(card.suites[0]?.failures.buckets).toEqual(CARD_SUPPRESSED_BUCKETS)
		expect(card.suites[0]?.masked.exact).toBe(160)
	})

	it('keeps a small committed count visible and withholds the earlier stages', () => {
		const suite = buildSuite('sealed')
		const masked = { ...suite.masked, unsafe: { emitted: 3, constrained: 2, committed: 1 } }
		const card = buildTransparencyCard(buildSealedDraft({ ...suite, masked }))
		expect(card.suites[0]?.masked.unsafe).toEqual({
			emitted: CARD_SUPPRESSED,
			constrained: CARD_SUPPRESSED,
			committed: 1,
		})
	})

	it('withholds a constrained count that leaves a small remainder of committed', () => {
		const suite = buildSuite('sealed')
		const masked = { ...suite.masked, unsafe: { emitted: 11, constrained: 8, committed: 5 } }
		const card = buildTransparencyCard(buildSealedDraft({ ...suite, masked }))
		expect(card.suites[0]?.masked.unsafe).toEqual({
			emitted: 11,
			constrained: CARD_SUPPRESSED,
			committed: 5,
		})
		const open = { ...card, suites: [{ ...suite, masked }] }
		const rehashed = { ...open, cardSha256: computeCardDigest(open) }
		expect(scanTransparencyCard(rehashed)).toEqual([
			{
				path: 'suites',
				message: 'must withhold small sealed cells and every value that reveals one',
			},
		])
	})

	it('withholds valid, exact, and refused that leave a small remainder together', () => {
		const suite = { ...buildSuite('sealed'), raw: buildArm(150, 160) }
		const card = buildTransparencyCard(buildSealedDraft(suite))
		for (const name of ['valid', 'exact', 'refused', 'wilson'] as const) {
			expect(card.suites[0]?.raw[name]).toBe(CARD_SUPPRESSED)
		}
		expect(card.suites[0]?.dependency).toBe(CARD_SUPPRESSED)
		expect(card.suites[0]?.failures.buckets).toEqual(CARD_SUPPRESSED_BUCKETS)
		const open = { ...card, suites: [suite] }
		const rehashed = { ...open, cardSha256: computeCardDigest(open) }
		expect(scanTransparencyCard(rehashed)).toEqual([
			{
				path: 'suites',
				message: 'must withhold small sealed cells and every value that reveals one',
			},
		])
	})

	it.each([
		['the visible misses', 1, 49],
		['the visible misses', 4, 46],
		['the total', 1, 199],
		['the total', 4, 196],
	])('withholds a tag with a gap to %s of %i', (_label, _gap, signFlip) => {
		const failures = { ...FAILURES, tags: { ...FAILURES.tags, signFlip } }
		const card = buildTransparencyCard(buildSealedDraft({ ...buildSuite('sealed'), failures }))
		expect(card.suites[0]?.failures.tags.signFlip).toBe(CARD_SUPPRESSED)
	})

	it.each([
		['the visible misses', 45],
		['the total', 195],
	])('keeps a tag with a gap to %s of 5 visible', (_label, signFlip) => {
		const failures = { ...FAILURES, tags: { ...FAILURES.tags, signFlip } }
		const card = buildTransparencyCard(buildSealedDraft({ ...buildSuite('sealed'), failures }))
		expect(card.suites[0]?.failures.tags.signFlip).toBe(signFlip)
	})

	it('omits the bucket tables of a sealed suite', () => {
		const draft = buildSealedDraft(buildSuite('sealed'))
		const card = suppressTransparencyCard({
			...buildTransparencyCard(draft),
			transitions: buildDraft().transitions,
		})
		expect(Object.keys(card.transitions[0] ?? {})).toEqual(['suite', 'against', 'overall'])
	})
})

describe('scanTransparencyCard', () => {
	it.each([
		'schema',
		'cardSha256',
		'generatedAt',
		'rungId',
		'parentRungId',
		'evaluationMode',
		'artifact',
		'lineage',
		'suites',
		'transitions',
		'calibration',
		'forgetting',
		'quantization',
		'perturbation',
		'runtime',
		'governance',
	])('refuses a card without %s', (section) => {
		const card = buildTransparencyCard(buildDraft())
		const partial = Object.fromEntries(Object.entries(card).filter(([name]) => name !== section))
		expect(scanTransparencyCard(partial)).toEqual([
			{ path: section, message: 'refused by the card contract (missing)' },
		])
	})

	it('refuses a credited refusal', () => {
		const card = buildTransparencyCard(buildDraft())
		const suites = card.suites.map((suite) => ({
			...suite,
			masked: { ...suite.masked, credited: 2 },
		}))
		expect(scanTransparencyCard({ ...card, suites }).map((finding) => finding.path)).toContain(
			'suites.0.masked.credited',
		)
	})

	it('refuses refusals that overlap exact rows', () => {
		const draft = buildDraft()
		const suites = draft.suites.map((suite) => ({
			...suite,
			masked: { ...suite.masked, refused: 41 },
		}))
		expect(() => buildTransparencyCard({ ...draft, suites })).toThrow(/never credited/u)
	})

	it.each([[true], [null], ['false']])('refuses the leak value %s', (leak) => {
		const card = buildTransparencyCard(buildDraft())
		const leaked = { ...card, governance: { ...card.governance, leak } }
		expect(scanTransparencyCard(leaked).map((finding) => finding.path)).toContain('governance.leak')
	})

	it('refuses a visible small sealed cell even when the digest matches', () => {
		const card = buildTransparencyCard(buildSealedDraft(buildSuite('sealed')))
		const suites = card.suites.map((suite) => ({
			...suite,
			masked: { ...suite.masked, refused: 3 },
		}))
		const open = { ...card, suites }
		const rehashed = { ...open, cardSha256: computeCardDigest(open) }
		expect(scanTransparencyCard(rehashed)).toEqual([
			{
				path: 'suites',
				message: 'must withhold small sealed cells and every value that reveals one',
			},
		])
	})

	it('refuses a withheld abstention block on a card without a sealed suite', () => {
		const draft = buildDraft()
		const calibration = { ...draft.calibration, abstain: CARD_SUPPRESSED_ABSTAIN }
		expect(() => buildTransparencyCard({ ...draft, calibration })).toThrow(
			/calibration\.abstain must not withhold/u,
		)
	})

	it.each(['brier', 'ece', 'aurc', 'curve'] as const)(
		'refuses a withheld %s on a card without a sealed suite',
		(name) => {
			const card = buildTransparencyCard(buildDraft())
			const calibration = { ...card.calibration, [name]: CARD_SUPPRESSED }
			const open = { ...card, calibration }
			const rehashed = { ...open, cardSha256: computeCardDigest(open) }
			expect(scanTransparencyCard(rehashed)).toEqual([
				{
					path: `calibration.${name}`,
					message: 'must not withhold a value outside a sealed suite',
				},
			])
		},
	)

	it('refuses a withheld cell on a dev suite', () => {
		const draft = buildDraft()
		const suites = draft.suites.map((suite) => ({
			...suite,
			masked: { ...suite.masked, refused: CARD_SUPPRESSED },
		}))
		expect(() => Reflect.apply(buildTransparencyCard, undefined, [{ ...draft, suites }])).toThrow(
			/outside a sealed suite/u,
		)
	})

	it('refuses an edited card', () => {
		const card = buildTransparencyCard(buildDraft())
		expect(scanTransparencyCard({ ...card, rungId: '363M' })).toEqual([
			{ path: 'cardSha256', message: 'must be the SHA-256 of the card' },
		])
	})

	it('refuses an adapter without its base digest', () => {
		const draft = buildDraft()
		const adapter = { ...draft, artifact: { ...draft.artifact, category: 'adapter' as const } }
		expect(() => buildTransparencyCard(adapter)).toThrow(/artifact\.base is required/u)
		const based = { ...adapter, artifact: { ...adapter.artifact, base: DIGEST_B } }
		expect(isTransparencyCard(buildTransparencyCard(based))).toBe(true)
	})

	it('refuses a wrong dependency, interval, and McNemar p', () => {
		const draft = buildDraft()
		const suites = draft.suites.map((suite) => ({
			...suite,
			dependency: 0.01,
			raw: { ...suite.raw, wilson: { lower: 0.1, upper: 0.9 } },
		}))
		const transitions = draft.transitions.map((entry) => ({
			...entry,
			overall: { ...entry.overall, p: 0.01 },
		}))
		expect(() => buildTransparencyCard({ ...draft, suites, transitions })).toThrow(
			/raw\.wilson .*dependency .*overall /u,
		)
	})

	it('refuses a missing forgetting domain and a missing perturbation', () => {
		const draft = buildDraft()
		const partial = {
			...draft,
			forgetting: draft.forgetting.slice(1),
			perturbation: draft.perturbation.slice(1),
		}
		expect(() => buildTransparencyCard(partial)).toThrow(/forgetting .*perturbation /u)
	})

	it('refuses fewer than 1,000 quantization rows unless the format is Q4_K_M', () => {
		const draft = buildDraft()
		const quantization = {
			...draft.quantization,
			rows: 600,
			tasks: { ...EVEN, unchanged: 600 },
		}
		expect(() => buildTransparencyCard({ ...draft, quantization })).toThrow(/minimum rows/u)
		const shipped = {
			...draft,
			artifact: { ...draft.artifact, format: 'Q4_K_M' as const },
			quantization: { ...quantization, shippedFormat: 'Q4_K_M' as const },
		}
		expect(isTransparencyCard(buildTransparencyCard(shipped))).toBe(true)
	})

	it('refuses a sealed look without its approval and counter', () => {
		const draft = buildSealedDraft(buildSuite('sealed'))
		const governance = { ...draft.governance, looks: '0/2' as const, approver: null }
		expect(() => buildTransparencyCard({ ...draft, governance })).toThrow(
			/governance\.looks .*governance\.approver /u,
		)
	})

	it('refuses a penalty that disagrees with the read counts', () => {
		const draft = buildDraft()
		const governance = { ...draft.governance, reads: { nova400: 9 } }
		expect(() => buildTransparencyCard({ ...draft, governance })).toThrow(/selectionBiasPenaltyPp/u)
	})

	it('returns findings for values that are not cards', () => {
		const cyclic: Record<string, unknown> = {}
		cyclic['self'] = cyclic
		expect(scanTransparencyCard(undefined)).not.toEqual([])
		expect(isTransparencyCard(cyclic)).toBe(false)
		expect(isTransparencyCard([])).toBe(false)
	})
})

describe('writeTransparencyCard', () => {
	it('writes a parseable card and never replaces one', async () => {
		const scratch = createScratch({ prefix: 'train-eval-card-' })
		try {
			const path = join(scratch.path, 'cards', '125m-s2.json')
			const card = await writeTransparencyCard(path, buildDraft())
			const text = scratch.read('cards/125m-s2.json') ?? ''
			expect(parseTransparencyCard(text)).toEqual(card)
			await expect(
				writeTransparencyCard(path, { ...buildDraft(), rungId: 'correction' }),
			).rejects.toMatchObject({ code: 'EEXIST' })
			expect(scratch.read('cards/125m-s2.json')).toBe(text)
		} finally {
			scratch.destroy()
		}
	})
})

describe('computeWilsonInterval', () => {
	it('returns the published interval of 8 in 10', () => {
		const interval = computeWilsonInterval(8, 10)
		expect(interval.lower).toBeCloseTo(0.4902, 4)
		expect(interval.upper).toBeCloseTo(0.9433, 4)
	})

	it('stays inside 0 to 1 at both ends', () => {
		expect(computeWilsonInterval(0, 10).lower).toBe(0)
		expect(computeWilsonInterval(10, 10).upper).toBe(1)
	})
})

describe('computeMaskDependency', () => {
	it('returns null only when the masked arm has no exact row', () => {
		expect(computeMaskDependency(0, 0)).toBeNull()
		expect(computeMaskDependency(150, 160)).toBe(0.0625)
		expect(computeMaskDependency(12, 10)).toBe(-0.2)
	})
})

describe('computeSelectionPenalty', () => {
	it('returns 0 through read 8 and grows from read 9 to read 20', () => {
		const penalties = Array.from({ length: 12 }, (_, index) =>
			computeSelectionPenalty(index + 9, 200),
		)
		expect(computeSelectionPenalty(8, 200)).toBe(0)
		expect(penalties[0]).toBeCloseTo(7.4115, 3)
		expect(penalties[11]).toBeCloseTo(8.6541, 3)
		expect(penalties).toEqual([...new Set(penalties)].toSorted((left, right) => left - right))
	})

	it('refuses read 21 and an empty suite', () => {
		expect(() => computeSelectionPenalty(21, 200)).toThrow(/from 0 to 20/u)
		expect(() => computeSelectionPenalty(9, 0)).toThrow(/positive integer/u)
	})
})

describe('deriveDevReceipt', () => {
	it.each([
		[8, 'open'],
		[9, 'penalized'],
		[20, 'penalized'],
		[21, 'exhausted'],
	])('labels read %i as %s', (count, status) => {
		expect(deriveDevReceipt(count, 200)).toMatchObject({ status, count })
	})
})

describe('recordDevRead', () => {
	it('counts reads per suite and rung', () => {
		const scratch = createScratch({ prefix: 'train-eval-ledger-' })
		try {
			const path = join(scratch.path, 'reads', 'dev-eval-ledger.ndjson')
			spendReads(path, 2)
			expect(recordDevRead(path, { ...READ, suite: 'dev220' })).toMatchObject({ count: 1 })
			expect(recordDevRead(path, { ...READ, rung: '363M' })).toMatchObject({ count: 1 })
			expect(recordDevRead(path, READ)).toEqual({ status: 'open', count: 3, penalty: 0 })
			expect(readDevLedger(path)).toHaveLength(5)
		} finally {
			scratch.destroy()
		}
	})

	it('grants reads 8, 9, and 20, then refuses read 21 without logging it', () => {
		const scratch = createScratch({ prefix: 'train-eval-ledger-' })
		try {
			const path = join(scratch.path, 'dev-eval-ledger.ndjson')
			spendReads(path, 7)
			expect(recordDevRead(path, READ)).toEqual({ status: 'open', count: 8, penalty: 0 })
			expect(recordDevRead(path, READ)).toMatchObject({ status: 'penalized', count: 9 })
			spendReads(path, 10)
			expect(recordDevRead(path, READ)).toMatchObject({ status: 'penalized', count: 20 })
			expect(recordDevRead(path, READ)).toEqual({ status: 'exhausted', count: 21 })
			expect(readDevLedger(path)).toHaveLength(20)
		} finally {
			scratch.destroy()
		}
	})

	it('refuses a malformed input without creating the ledger', () => {
		const scratch = createScratch({ prefix: 'train-eval-ledger-' })
		try {
			const path = join(scratch.path, 'dev-eval-ledger.ndjson')
			expect(() => recordDevRead(path, { ...READ, rows: 0 })).toThrow(/malformed dev read/u)
			expect(() =>
				Reflect.apply(recordDevRead, undefined, [path, { ...READ, prompt: 'row text' }]),
			).toThrow(/malformed dev read/u)
			expect(scratch.read('dev-eval-ledger.ndjson')).toBeUndefined()
		} finally {
			scratch.destroy()
		}
	})
})

describe('readDevLedger', () => {
	it.each([
		['an unterminated line', '{"id":"1"'],
		['a malformed line', 'not json\n'],
		['a foreign record', '{"count":3}\n'],
	])('refuses %s', (_label, text) => {
		const scratch = createScratch({ prefix: 'train-eval-ledger-' })
		try {
			const path = scratch.write('dev-eval-ledger.ndjson', text)
			expect(() => readDevLedger(path)).toThrow(/malformed or unterminated/u)
			expect(() => recordDevRead(path, READ)).toThrow(/malformed or unterminated/u)
			expect(scratch.read('dev-eval-ledger.ndjson')).toBe(text)
		} finally {
			scratch.destroy()
		}
	})

	it('returns no read for a missing file', () => {
		const scratch = createScratch({ prefix: 'train-eval-ledger-' })
		try {
			expect(readDevLedger(join(scratch.path, 'absent.ndjson'))).toEqual([])
		} finally {
			scratch.destroy()
		}
	})
})

describe('executeDevRead', () => {
	it('stores the read before the scorer starts', async () => {
		const scratch = createScratch({ prefix: 'train-eval-ledger-' })
		try {
			const path = join(scratch.path, 'dev-eval-ledger.ndjson')
			const result = await executeDevRead(path, READ, async (grant) => ({
				seen: readDevLedger(path).length,
				count: grant.count,
			}))
			expect(result).toEqual({
				status: 'open',
				count: 1,
				penalty: 0,
				value: { seen: 1, count: 1 },
			})
			expect(readDevLedger(path).every(isDevRead)).toBe(true)
		} finally {
			scratch.destroy()
		}
	})

	it('spends the read when the scorer throws', async () => {
		const scratch = createScratch({ prefix: 'train-eval-ledger-' })
		try {
			const path = join(scratch.path, 'dev-eval-ledger.ndjson')
			await expect(
				executeDevRead(path, READ, async () => {
					throw new Error('row 0 failed')
				}),
			).rejects.toThrow('row 0 failed')
			expect(recordDevRead(path, READ)).toMatchObject({ count: 2 })
		} finally {
			scratch.destroy()
		}
	})

	it('never calls the scorer of an exhausted suite', async () => {
		const scratch = createScratch({ prefix: 'train-eval-ledger-' })
		try {
			const path = join(scratch.path, 'dev-eval-ledger.ndjson')
			const scored: number[] = []
			spendReads(path, 20)
			const result = await executeDevRead(path, READ, async (grant) => scored.push(grant.count))
			expect(result).toEqual({ status: 'exhausted', count: 21 })
			expect(scored).toEqual([])
		} finally {
			scratch.destroy()
		}
	})
})

describe('deriveDevGovernance', () => {
	it('fills governance that a card admits', () => {
		const scratch = createScratch({ prefix: 'train-eval-ledger-' })
		try {
			const path = join(scratch.path, 'dev-eval-ledger.ndjson')
			spendReads(path, 9)
			recordDevRead(path, { ...READ, suite: 'dev220' })
			recordDevRead(path, { ...READ, rung: '363M' })
			const derived = deriveDevGovernance(readDevLedger(path), '125M-S2')
			expect(derived).toEqual({
				reads: { nova400: 9, dev220: 1 },
				selectionBiasPenaltyPp: computeSelectionPenalty(9, 200),
			})
			const draft = buildDraft()
			const governance = { ...draft.governance, ...derived }
			expect(isTransparencyCard(buildTransparencyCard({ ...draft, governance }))).toBe(true)
		} finally {
			scratch.destroy()
		}
	})

	it('derives no penalty from an empty ledger', () => {
		expect(deriveDevGovernance([], '125M-S2')).toEqual({ reads: {}, selectionBiasPenaltyPp: 0 })
	})
})

describe('refuseCardFindings', () => {
	it('throws one coded error that names every finding', () => {
		const findings = [
			{ path: '', message: 'is unreadable' },
			{ path: 'suites', message: 'is empty' },
		]
		expect(() => refuseCardFindings(findings)).toThrow(
			expect.objectContaining({
				code: 'FORMAT',
				message: 'Transparency card refused: card is unreadable; suites is empty.',
			}),
		)
	})

	it('returns when there is no finding', () => {
		expect(() => refuseCardFindings([])).not.toThrow()
	})
})
