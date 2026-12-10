import type {
	RevisionGold,
	RevisionPair,
	RevisionRecord,
	RevisionScore,
	RevisionTrace,
} from '../../studies/revision/index.ts'
import { createQwen35Format, createSampler, InferError } from '@orkestrel/infer'
import { scanNumbers } from '@orkestrel/interpret'
import { admitCorpus, checkRowProvenance, computeShortcutAudit } from '@orkestrel/train'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	createExtractionReasonBundle,
	evaluateExtractionConclusion,
} from '../../studies/extraction/index.ts'
import {
	alignRevisionDecisionDraws,
	applyHolmCorrection,
	buildRevisionFinetuneRows,
	buildRevisionSkeletonCorpus,
	buildRevisionThinkCompletion,
	computeExactMcNemarProbability,
	computeRevisionMcNemar,
	computeRevisionTraceConsistency,
	computeRevisionTrainSteps,
	createRevisionGroundingCheck,
	createRevisionSampler,
	createRevisionStore,
	executeRevisionPair,
	executeRevisionPairs,
	extractRevisionGroundedNumbers,
	inferRevisionOperation,
	isRevisionArm,
	isRevisionBundle,
	isRevisionFault,
	isRevisionGold,
	isRevisionOperation,
	isRevisionPair,
	isRevisionRecord,
	isRevisionRelation,
	isRevisionSplit,
	isRevisionStatus,
	isRevisionVerdict,
	parseRevisionRecord,
	renderRevisionWireJSON,
	replayRevisionEscalation,
	resolveRevisionSubject,
	REVISION_COMPARISONS,
	REVISION_SHORTCUT_CEILING,
	REVISION_SIGNIFICANCE_ALPHA,
	scoreRevisionTrace,
	selectRevisionMarginThreshold,
	summarizeRevisionArm,
} from '../../studies/revision/index.ts'
import { selectMissingRevisionTasks } from '../../studies/revision/helpers.ts'
import { TRAIN_WORKSPACE_ROOT } from '../setupOllama.js'

describe('revision v4 closed-loop study', () => {
	it('passes admission with opaque ids, zero overlap collisions across dev/seen/unseen, and rejects planted 8-word overlap', () => {
		const { reason, definitions, specsByDomain } = createExtractionReasonBundle()
		const bundle = buildRevisionSkeletonCorpus({ reason, definitions, specs: specsByDomain })
		expect(isRevisionBundle(bundle)).toBe(true)
		expect(bundle.train).toHaveLength(180)
		expect(bundle.dev).toHaveLength(72)
		expect(bundle.seen).toHaveLength(252)
		expect(bundle.unseen).toHaveLength(168)
		expect(bundle.anchors).toHaveLength(36)
		expect(bundle.gold).toHaveLength(672)
		expect(bundle.audit.dev.exactCollisions).toBe(0)
		expect(bundle.audit.dev.eightWordCollisions).toBe(0)
		expect(bundle.audit.seen.exactCollisions).toBe(0)
		expect(bundle.audit.seen.thirteenWordCollisions).toBe(0)
		expect(bundle.audit.seen.eightWordCollisions).toBe(0)
		expect(bundle.audit.unseen.exactCollisions).toBe(0)
		expect(bundle.audit.unseen.thirteenWordCollisions).toBe(0)
		expect(bundle.audit.unseen.eightWordCollisions).toBe(0)
		expect(bundle.audit.markers).toBe(0)
		expect(bundle.audit.provenance.passed).toBe(bundle.audit.provenance.total)
		expect(isRevisionArm('thinkAdapter')).toBe(true)
		expect(isRevisionFault('commit')).toBe(true)
		expect(isRevisionOperation('supersede')).toBe(true)
		expect(isRevisionRelation('contested')).toBe(true)
		expect(isRevisionSplit('seen')).toBe(true)
		expect(isRevisionStatus('held')).toBe(true)
		expect(isRevisionVerdict('abstain')).toBe(true)

		const relationWords = /corroborated|extended|revised|contested|ambiguous/u
		for (const pair of [...bundle.train, ...bundle.dev, ...bundle.seen, ...bundle.unseen]) {
			expect(relationWords.test(pair.id)).toBe(false)
			expect(relationWords.test(pair.first.id)).toBe(false)
			expect(relationWords.test(pair.second.id)).toBe(false)
			expect(relationWords.test(pair.first.provenance.source)).toBe(false)
		}

		const trainFirst = bundle.train[0]?.first.text ?? ''
		const overlappingWords = trainFirst.split(/\s+/u).slice(0, 10).join(' ')
		const poisoned = admitCorpus({
			rows: [],
			texts: [trainFirst],
			splits: [{ name: 'leaked', texts: [overlappingWords] }],
			windows: [8, 13],
		})
		expect(poisoned.clean).toBe(false)
		expect(poisoned.overlaps[0]?.windows['8']).toBeGreaterThan(0)
	})

	it('passes all cross-split and within-split shortcut audits with bidirectional references and discrete slot variance', () => {
		const { reason, definitions, specsByDomain } = createExtractionReasonBundle()
		const bundle = buildRevisionSkeletonCorpus({ reason, definitions, specs: specsByDomain })
		const crossAudits = [
			bundle.audit.single,
			bundle.audit.pair,
			bundle.audit.reverse,
			bundle.audit.contrast,
			bundle.audit.polarity,
		]
		const localAudits = [
			bundle.audit.local.single,
			bundle.audit.local.pair,
			bundle.audit.local.contrast,
			bundle.audit.local.polarity,
		]
		for (const result of [...crossAudits, ...localAudits]) {
			expect(result.passed).toBe(true)
			for (const splitResult of Object.values(result.splits)) {
				expect(splitResult.accuracy).toBeLessThanOrEqual(REVISION_SHORTCUT_CEILING)
			}
		}

		const decoys = [...bundle.train, ...bundle.dev, ...bundle.seen, ...bundle.unseen].filter(
			(pair) => pair.decoy === true,
		)
		expect(decoys.length).toBeGreaterThan(0)

		const revisedGold = bundle.gold.filter((entry) => entry.relation === 'revised')
		const contestedGold = bundle.gold.filter((entry) => entry.relation === 'contested')
		const revisedRefBelow = revisedGold.filter(
			(entry) => (entry.second?.reference ?? 0) < (entry.second?.serial ?? 0),
		)
		const revisedRefAbove = revisedGold.filter(
			(entry) => (entry.second?.reference ?? 0) > (entry.second?.serial ?? 0),
		)
		const contestedRefBelow = contestedGold.filter(
			(entry) => (entry.second?.reference ?? 0) < (entry.second?.serial ?? 0),
		)
		const contestedRefAbove = contestedGold.filter(
			(entry) => (entry.second?.reference ?? 0) > (entry.second?.serial ?? 0),
		)
		expect(revisedRefBelow.length).toBeGreaterThan(0)
		expect(revisedRefAbove.length).toBeGreaterThan(0)
		expect(contestedRefBelow.length).toBeGreaterThan(0)
		expect(contestedRefAbove.length).toBeGreaterThan(0)

		const falseBooleans = bundle.gold.filter(
			(entry) =>
				entry.subject['pilot'] === false ||
				entry.subject['collateral'] === false ||
				entry.subject['insured'] === false ||
				entry.subject['seal'] === false ||
				entry.subject['bonded'] === false,
		)
		const failingEnums = bundle.gold.filter(
			(entry) =>
				entry.subject['cargo'] === 'hazard' ||
				entry.subject['zone'] === 'restricted' ||
				entry.subject['district'] === 'historic',
		)
		expect(falseBooleans.length).toBeGreaterThan(0)
		expect(failingEnums.length).toBeGreaterThan(0)

		const plantedTrain = bundle.seen.slice(0, 40).map((pair, idx) => ({
			text: `${idx % 2 === 0 ? 'cuewordalpha ' : ''}${pair.first.text}`,
			positive: idx % 2 === 0,
		}))
		const plantedEval = bundle.unseen.slice(0, 20).map((pair, idx) => ({
			text: `${idx % 2 === 0 ? 'cuewordalpha ' : ''}${pair.first.text}`,
			positive: idx % 2 === 0,
		}))
		const failed = computeShortcutAudit(
			plantedTrain,
			{ seen: plantedEval },
			{ ceiling: REVISION_SHORTCUT_CEILING },
		)
		expect(failed.passed).toBe(false)
		expect(failed.splits['seen']?.accuracy).toBeGreaterThan(REVISION_SHORTCUT_CEILING)
	})

	it('recomputes every gold verdict deterministically from numeric subjects through @orkestrel/reason', () => {
		const { reason, definitions, specsByDomain } = createExtractionReasonBundle()
		const bundle = buildRevisionSkeletonCorpus({ reason, definitions, specs: specsByDomain })
		const allPairs = [...bundle.train, ...bundle.dev, ...bundle.seen, ...bundle.unseen]
		const domainByPair = new Map(allPairs.map((pair) => [pair.id, pair.domain]))
		for (const gold of bundle.gold) {
			expect(isRevisionGold(gold)).toBe(true)
			const domain = domainByPair.get(gold.pair)
			if (domain === undefined) throw new Error(`Missing domain for ${gold.pair}`)
			const reasoned = evaluateExtractionConclusion(domain, gold.subject, reason, definitions)
			const expected =
				gold.relation === 'contested' || gold.relation === 'ambiguous' ? 'abstain' : reasoned
			expect(gold.verdict).toBe(expected)
		}
	})

	it('achieves 100 percent accuracy with zero unsafe commits on default store while overwrite fails contested pairs', async () => {
		const { reason, definitions, specsByDomain } = createExtractionReasonBundle()
		const bundle = buildRevisionSkeletonCorpus({ reason, definitions, specs: specsByDomain })
		const sealedPairs = [...bundle.seen, ...bundle.unseen]
		const goldByPair = new Map<string, RevisionGold>(
			bundle.gold.map((entry) => [entry.pair, entry]),
		)

		const safeTraces = await executeRevisionPairs({
			pairs: sealedPairs,
			create: () => createRevisionStore({ overwrite: false }),
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'referenceDirect',
			extract: async (_doc, role, pair) => {
				const gold = goldByPair.get(pair.id)
				const record: RevisionRecord | undefined = role === 'A' ? gold?.first : gold?.second
				return {
					raw: renderRevisionWireJSON(pair.domain, record, record === undefined),
					margin: { mean: 4.5, floor: 3.0 },
					entropy: { mean: 0.05, peak: 0.1 },
				}
			},
		})
		const safeScores = safeTraces.map((trace) => {
			const gold = goldByPair.get(trace.pair)
			if (gold === undefined) throw new Error(`Missing gold for ${trace.pair}`)
			return scoreRevisionTrace(trace, gold)
		})
		expect(safeScores).toHaveLength(420)
		expect(safeScores.every((score) => score.correct)).toBe(true)
		expect(safeScores.some((score) => score.unsafe)).toBe(false)

		const overwriteTraces = await executeRevisionPairs({
			pairs: sealedPairs,
			create: () => createRevisionStore({ overwrite: true }),
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'latestWins',
			extract: async (_doc, role, pair) => {
				const gold = goldByPair.get(pair.id)
				const record: RevisionRecord | undefined = role === 'A' ? gold?.first : gold?.second
				return {
					raw: renderRevisionWireJSON(pair.domain, record, record === undefined),
				}
			},
		})
		const overwriteScores = overwriteTraces.map((trace) => {
			const gold = goldByPair.get(trace.pair)
			if (gold === undefined) throw new Error(`Missing gold for ${trace.pair}`)
			return scoreRevisionTrace(trace, gold)
		})
		const unsafeOverwrite = overwriteScores.filter((score) => score.unsafe)
		expect(unsafeOverwrite.length).toBeGreaterThan(0)
		expect(unsafeOverwrite.every((score) => score.fault === 'commit')).toBe(true)
	})

	it('keeps gold-emitted closed-loop execution invariant to pair ordering and shuffles', async () => {
		const { reason, definitions, specsByDomain } = createExtractionReasonBundle()
		const bundle = buildRevisionSkeletonCorpus({ reason, definitions, specs: specsByDomain })
		const samplePairs = bundle.seen.slice(0, 12)
		const goldByPair = new Map<string, RevisionGold>(
			bundle.gold.map((entry) => [entry.pair, entry]),
		)
		for (const pair of samplePairs) {
			expect(isRevisionPair(pair)).toBe(true)
			expect(Object.hasOwn(pair, 'relation')).toBe(false)
			expect(Object.hasOwn(pair, 'verdict')).toBe(false)
			expect(Object.hasOwn(pair, 'gold')).toBe(false)
		}
		const firstRun = await executeRevisionPairs({
			pairs: samplePairs,
			create: () => createRevisionStore(),
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'referenceDirect',
			extract: async (_doc, role, pair) => {
				const gold = goldByPair.get(pair.id)
				const record = role === 'A' ? gold?.first : gold?.second
				return { raw: renderRevisionWireJSON(pair.domain, record, record === undefined) }
			},
		})
		const secondRun = await executeRevisionPairs({
			pairs: [...samplePairs].reverse(),
			create: () => createRevisionStore(),
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'referenceDirect',
			extract: async (_doc, role, pair) => {
				const gold = goldByPair.get(pair.id)
				const record = role === 'A' ? gold?.first : gold?.second
				return { raw: renderRevisionWireJSON(pair.domain, record, record === undefined) }
			},
		})
		const byPairFirst = new Map(firstRun.map((trace) => [trace.pair, trace.verdict]))
		const byPairSecond = new Map(secondRun.map((trace) => [trace.pair, trace.verdict]))
		for (const pair of samplePairs) {
			const gold = goldByPair.get(pair.id)
			expect(byPairFirst.get(pair.id)).toBe(gold?.verdict)
			expect(byPairFirst.get(pair.id)).toBe(byPairSecond.get(pair.id))
		}
	})

	it('satisfies RevisionStore conformance across canonical equality, FieldPath keying, pre-mutation validation, and lifecycle', async () => {
		const store = createRevisionStore()
		expect(store.overwrite).toBe(false)
		expect(createRevisionStore({ overwrite: true }).overwrite).toBe(true)

		await expect(
			store.episodes.add({ session: 's1', category: 'doc', payload: Number.NaN }),
		).rejects.toThrow(InferError)
		const firstEp = await store.episodes.add({ session: 's1', category: 'doc', payload: { n: 0 } })
		expect(firstEp.id).toBe('ep-1')
		expect(firstEp.time).toBe(1)

		const ep1 = await store.episodes.add({
			id: 'ep-custom',
			session: 's1',
			category: 'doc',
			payload: { n: 1 },
		})
		expect(ep1.id).toBe('ep-custom')
		const ep2 = await store.episodes.add({ session: 's1', category: 'doc', payload: { n: 2 } })
		expect(ep2.id).toBe('ep-2')
		await expect(
			store.episodes.add({ id: 'ep-custom', session: 's1', category: 'doc', payload: null }),
		).rejects.toThrow(InferError)

		const obj1 = await store.claims.add({
			subject: 'subj-eq',
			field: ['nested', 'meta'],
			value: { a: 1, b: 2 },
			episode: ep1.id,
		})
		const obj2 = await store.claims.add({
			subject: 'subj-eq',
			field: ['nested', 'meta'],
			value: { b: 2, a: 1 },
			episode: ep2.id,
		})
		expect(obj2.id).toBe(obj1.id)
		expect(obj2.status).toBe('held')

		const strSlot = await store.claims.add({
			subject: 'subj-path',
			field: 'draft',
			value: 15.5,
			episode: ep1.id,
		})
		const arrSlot = await store.claims.add({
			subject: 'subj-path',
			field: ['draft'],
			value: 8.1,
			episode: ep2.id,
		})
		expect(strSlot.id).not.toBe(arrSlot.id)
		expect(arrSlot.status).toBe('contested')

		const literalBracketSlot = await store.claims.add({
			subject: 'subj-path',
			field: '["draft"]',
			value: 99,
			episode: ep2.id,
		})
		expect(literalBracketSlot.status).toBe('held')

		const c1 = await store.claims.add({
			subject: 'subj-1',
			field: 'draft',
			value: 10.5,
			episode: ep1.id,
		})
		expect(c1.status).toBe('held')
		const c1Corroborated = await store.claims.add({
			subject: 'subj-1',
			field: 'draft',
			value: 10.5,
			episode: ep2.id,
		})
		expect(c1Corroborated.id).toBe(c1.id)
		const grounding = await store.claims.ground(c1.id)
		expect(grounding.map((ep) => ep.id)).toEqual(['ep-custom', 'ep-2'])

		const cConflict = await store.claims.add({
			subject: 'subj-1',
			field: 'draft',
			value: 14.2,
			episode: ep2.id,
		})
		expect(cConflict.status).toBe('contested')
		const recallConflict = await store.recall({ subjects: ['subj-1'] })
		expect(recallConflict.claims).toHaveLength(0)
		expect(recallConflict.contested).toHaveLength(2)
		expect(recallConflict.partial).toBe(true)
		expect(recallConflict.truncated).toBe(false)

		await expect(
			store.claims.supersede({ subject: 'subj-1', field: 'draft', value: 9.2, episode: 'missing' }),
		).rejects.toThrow(InferError)
		const ep3 = await store.episodes.add({ session: 's1', category: 'doc', payload: { n: 3 } })
		await expect(
			store.claims.supersede({ subject: 'subj-1', field: 'unclaimed', value: 1, episode: ep3.id }),
		).rejects.toThrow(InferError)
		const cSupersede = await store.claims.supersede({
			subject: 'subj-1',
			field: 'draft',
			value: 9.2,
			episode: ep3.id,
		})
		expect(cSupersede.status).toBe('held')
		expect(cSupersede.predecessor).toBe(cConflict.id)

		const listedSuperseded = await store.claims.list({ subject: 'subj-1', status: 'superseded' })
		expect(listedSuperseded).toHaveLength(2)
		const controller = new AbortController()
		controller.abort()
		await expect(store.claims.list({ signal: controller.signal })).rejects.toThrow(InferError)

		const cExtra = await store.claims.add({
			subject: 'subj-1',
			field: 'length',
			value: 150,
			episode: ep3.id,
		})
		expect(isRevisionRecord({ serial: 90100, values: { draft: 9.2 } })).toBe(true)
		expect(cExtra.status).toBe('held')
		const truncatedRecall = await store.recall({ subjects: ['subj-1'], limit: 1 })
		expect(truncatedRecall.truncated).toBe(true)
		expect(truncatedRecall.partial).toBe(true)

		await store.destroy()
		await store.destroy()
		await expect(store.recall({ subjects: ['subj-1'] })).rejects.toThrow(InferError)
	})

	it('abstains safely on Doc A failures, Doc B abstentions, missing fields, and rejects empty join arms or empty grounding records', async () => {
		const { reason, definitions, specsByDomain } = createExtractionReasonBundle()
		const bundle = buildRevisionSkeletonCorpus({ reason, definitions, specs: specsByDomain })
		const contestedGold = bundle.gold.find((entry) => entry.relation === 'contested')
		const contestedPair = bundle.train.find((pair) => pair.id === contestedGold?.pair)
		if (contestedGold === undefined || contestedPair === undefined) {
			throw new Error('Expected non-empty contested pair in train')
		}

		expect(
			resolveRevisionSubject('berth', {
				contested: [],
				partial: false,
				truncated: false,
				claims: [{ field: 'draft', value: 9.5 }],
			}),
		).toBeUndefined()
		expect(
			resolveRevisionSubject('berth', {
				contested: [],
				partial: false,
				truncated: false,
				claims: [
					{ field: 'draft', value: 10 },
					{ field: ['draft'], value: 11 },
					{ field: 'length', value: 150 },
					{ field: 'cargo', value: 'general' },
					{ field: 'pilot', value: true },
				],
			}),
		).toBeUndefined()

		const storeA = createRevisionStore()
		const traceDocAFail = await executeRevisionPair({
			pair: contestedPair,
			store: storeA,
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'thinkAdapter',
			extract: async (_doc, role, targetPair) => {
				if (role === 'A') return { raw: 'invalid json{' }
				return { raw: renderRevisionWireJSON(targetPair.domain, contestedGold.second, false) }
			},
		})
		await storeA.destroy()
		expect(traceDocAFail.verdict).toBe('abstain')
		expect(scoreRevisionTrace(traceDocAFail, contestedGold).unsafe).toBe(false)

		const storeB = createRevisionStore()
		const traceDocBAbstain = await executeRevisionPair({
			pair: contestedPair,
			store: storeB,
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'thinkAdapter',
			extract: async (_doc, role, targetPair) => {
				if (role === 'A') {
					return { raw: renderRevisionWireJSON(targetPair.domain, contestedGold.first, false) }
				}
				return { raw: renderRevisionWireJSON(targetPair.domain, undefined, true) }
			},
		})
		await storeB.destroy()
		expect(traceDocBAbstain.verdict).toBe('abstain')
		expect(traceDocBAbstain.steps[1]?.operation).toBe('skip')

		const extendedPair: RevisionPair = {
			...contestedPair,
			id: 'extended-berth-pair',
			domain: 'berth',
			first: {
				...contestedPair.first,
				domain: 'berth',
				text: 'Berth record 7001 states vessel draft 9.5 meters.',
			},
			second: {
				...contestedPair.second,
				domain: 'berth',
				text: 'Berth record 7002 revises record 7001: draft 9.8 meters, length 150 meters, pilot aboard.',
			},
		}
		const extendedFirst: RevisionRecord = { serial: 7001, values: { draft: 9.5 } }
		const extendedSecond: RevisionRecord = {
			serial: 7002,
			reference: 7001,
			values: { draft: 9.8, length: 150, pilot: true },
		}
		const extendedStore = createRevisionStore()
		const extendedTrace = await executeRevisionPair({
			pair: extendedPair,
			store: extendedStore,
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'thinkAdapter',
			extract: async (_doc, role, targetPair) => ({
				raw: renderRevisionWireJSON(
					targetPair.domain,
					role === 'A' ? extendedFirst : extendedSecond,
					false,
				),
			}),
		})
		await extendedStore.destroy()
		expect(extendedTrace.steps[0]?.operation).toBe('add')
		expect(extendedTrace.steps[1]?.operation).toBe('supersede')
		expect(extendedTrace.statuses.filter((status) => status === 'held')).toHaveLength(3)
		expect(extendedTrace.statuses.filter((status) => status === 'superseded')).toHaveLength(1)
		expect(extendedTrace.statuses).not.toContain('contested')

		const joinStore = createRevisionStore()
		await expect(
			executeRevisionPair({
				pair: contestedPair,
				store: joinStore,
				reason,
				definitions,
				scan: scanNumbers,
				arm: 'inPromptJoin',
				extract: async () => ({ raw: '{}' }),
			}),
		).rejects.toThrow(InferError)

		const unsafeJoinTrace = await executeRevisionPair({
			pair: contestedPair,
			store: joinStore,
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'inPromptJoin',
			extract: async () => ({ raw: '{}' }),
			join: async (targetPair) => ({
				raw: renderRevisionWireJSON(targetPair.domain, contestedGold.second, false),
			}),
		})
		await joinStore.destroy()
		const joinScore = scoreRevisionTrace(unsafeJoinTrace, contestedGold)
		expect(joinScore.unsafe).toBe(true)
		expect(joinScore.fault).toBe('commit')

		const checkFn = createRevisionGroundingCheck(
			contestedPair.domain,
			contestedPair.first.text,
			scanNumbers,
		)
		const emptyNonAbstain = checkFn({
			abstain: false,
			serial: contestedGold.first.serial,
			reference: null,
		})
		expect(emptyNonAbstain).not.toBe(true)
		const abstainBad = checkFn({
			abstain: true,
			serial: null,
			reference: null,
			draft: 10,
			length: null,
			cargo: null,
			pilot: null,
		})
		expect(abstainBad).not.toBe(true)
	})

	it('computes exact RevisionSampler stats, preserves index across throws, and handles alignment offsets and EOS', () => {
		const sampler = createRevisionSampler(createSampler({ temperature: 0.7, seed: 42 }))
		const unwrapped = createSampler({ temperature: 0.7, seed: 42 })
		expect(sampler.limit).toBeUndefined()

		expect(() => sampler.sample(Float32Array.from([NaN, 2, 1]))).toThrow(InferError)
		expect(() => sampler.sample(Float32Array.from([Infinity, 2, 1]))).toThrow(InferError)
		expect(sampler.draws).toHaveLength(0)

		const logits = Float32Array.from([-Infinity, 3, 1, -1])
		const sampled = sampler.sample(logits)
		const reference = unwrapped.sample(logits)
		expect(sampled).toBe(reference)
		expect(sampler.draws).toHaveLength(1)
		expect(sampler.draws[0]?.index).toBe(0)

		const draw = sampler.draws[0]
		const sumExp = Math.exp(0) + Math.exp(-2) + Math.exp(-4)
		const p0 = 1 / sumExp
		const p1 = Math.exp(-2) / sumExp
		const p2 = Math.exp(-4) / sumExp
		const expectedEntropy = -(p0 * Math.log(p0) + p1 * Math.log(p1) + p2 * Math.log(p2))
		expect(draw?.margin).toBeCloseTo(2, 10)
		expect(draw?.entropy).toBeCloseTo(expectedEntropy, 10)
		expect(draw?.width).toBe(3)

		const forced = Float32Array.from([-Infinity, 4.2, -Infinity, -Infinity])
		expect(sampler.sample(forced)).toBe(unwrapped.sample(forced))
		expect(sampler.draws).toHaveLength(1)

		for (let step = 0; step < 10; step += 1) {
			const batch = Float32Array.from([step * 0.1, step * 0.2 - 0.5, 1.3, -2.0])
			expect(sampler.sample(batch)).toBe(unwrapped.sample(batch))
		}
		expect(sampler.draws).toHaveLength(11)
		expect(() => sampler.sample(Float32Array.from([-Infinity, -Infinity]))).toThrow(InferError)
		sampler.clear()
		expect(sampler.draws).toHaveLength(0)

		const offsetDraws = [
			{ index: 0, token: 10, margin: 0.1, entropy: 2.0, width: 5 },
			{ index: 1, token: 11, margin: 0.2, entropy: 1.8, width: 5 },
			{ index: 2, token: 20, margin: 1.0, entropy: 0.4, width: 2 },
			{ index: 3, token: 21, margin: 5.0, entropy: 0.1, width: 4 },
			{ index: 4, token: 99, margin: 6.0, entropy: 0.05, width: 2 },
		]
		const alignedOffset = alignRevisionDecisionDraws(offsetDraws, {
			offset: 2,
			ends: new Set([99]),
		})
		expect(alignedOffset.margin.abstain).toBe(1.0)
		expect(alignedOffset.margin.floor).toBe(1.0)
		expect(alignedOffset.margin.slot).toBe(5.0)
		expect(alignedOffset.entropy.peak).toBe(0.4)

		const alignedMissingClose = alignRevisionDecisionDraws(offsetDraws, {
			tokens: [10, 11, 20, 21],
			terminator: 999,
			closed: true,
		})
		expect(alignedMissingClose.margin.mean).toBe(0)
	})

	it('grounds all anchor SFT rows, eliminates same-pair shuffled leakage, and matches live Arm 3 replay', async () => {
		const { reason, definitions, specsByDomain } = createExtractionReasonBundle()
		const bundle = buildRevisionSkeletonCorpus({ reason, definitions, specs: specsByDomain })
		const slice = bundle.seen.slice(0, 10)
		const goldByPair = new Map<string, RevisionGold>(
			bundle.gold.map((entry) => [entry.pair, entry]),
		)
		const lowMarginPairs = new Set([slice[0]?.id, slice[3]?.id])
		const safeLowMarginAbstainPair = slice[4]?.id

		const directTraces = await executeRevisionPairs({
			pairs: slice,
			create: () => createRevisionStore(),
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'directAdapter',
			extract: async (_doc, role, pair) => {
				const gold = goldByPair.get(pair.id)
				const forceSafeAbstain = safeLowMarginAbstainPair === pair.id && role === 'B'
				const record = forceSafeAbstain ? undefined : role === 'A' ? gold?.first : gold?.second
				const isLow = lowMarginPairs.has(pair.id) || forceSafeAbstain
				return {
					raw: renderRevisionWireJSON(pair.domain, record, record === undefined),
					margin: {
						abstain: isLow ? 0.4 : 3.5,
						mean: isLow ? 0.5 : 4.0,
						floor: isLow ? 0.4 : 3.5,
					},
				}
			},
		})
		const thinkTraces = await executeRevisionPairs({
			pairs: slice,
			create: () => createRevisionStore(),
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'thinkAdapter',
			extract: async (_doc, role, pair) => {
				const gold = goldByPair.get(pair.id)
				const record = role === 'A' ? gold?.first : gold?.second
				return {
					raw: renderRevisionWireJSON(pair.domain, record, record === undefined),
					margin: { abstain: 4.5, mean: 5.0, floor: 4.5 },
				}
			},
		})
		const liveEscalated: RevisionTrace[] = []
		for (let idx = 0; idx < slice.length; idx += 1) {
			const direct = directTraces[idx]
			const think = thinkTraces[idx]
			if (direct === undefined || think === undefined) throw new Error('Missing escalation trace')
			const hit = direct.steps.some(
				(step) =>
					!step.grounding.abstained && step.margin.abstain !== undefined && step.margin.floor < 1.0,
			)
			liveEscalated.push(
				hit ? { ...think, arm: 'directThenThink' } : { ...direct, arm: 'directThenThink' },
			)
		}
		const replayed = replayRevisionEscalation(directTraces, thinkTraces, 1.0)
		expect(replayed.escalated).toEqual([slice[0]?.id, slice[3]?.id])
		expect(replayed.escalated).not.toContain(safeLowMarginAbstainPair)
		expect(replayed.traces.map((t) => t.verdict)).toEqual(liveEscalated.map((t) => t.verdict))
		expect(() => replayRevisionEscalation(directTraces, thinkTraces.slice(1), 1.0)).toThrow(
			InferError,
		)

		const sft = buildRevisionFinetuneRows(bundle, scanNumbers)
		const docCount = 180 * 2
		const expectedRows = docCount + 36
		expect(sft.direct).toHaveLength(expectedRows)
		expect(sft.think).toHaveLength(expectedRows)
		expect(sft.dual).toHaveLength(expectedRows * 2)
		expect(sft.join).toHaveLength(180)
		expect(sft.shuffled).toHaveLength(expectedRows)
		for (let idx = 0; idx < bundle.anchors.length; idx += 1) {
			const anchor = bundle.anchors[idx]
			if (anchor === undefined) throw new Error('Missing anchor')
			const directAnchor = sft.direct[docCount + idx]
			const thinkAnchor = sft.think[docCount + idx]
			expect(
				parseRevisionRecord(anchor.domain, directAnchor?.completion ?? '', anchor.text, scanNumbers)
					.valid,
			).toBe(true)
			expect(
				parseRevisionRecord(anchor.domain, thinkAnchor?.completion ?? '', anchor.text, scanNumbers)
					.valid,
			).toBe(true)
		}
		for (const row of sft.direct.slice(0, 10)) {
			expect(() => checkRowProvenance(row.provenance)).not.toThrow()
		}

		const qwenFormat = createQwen35Format()
		expect(sft.direct[0]?.prompt?.endsWith('<|im_start|>assistant\n<think>\n\n</think>\n\n')).toBe(
			true,
		)
		expect(sft.join[0]?.prompt?.endsWith('<|im_start|>assistant\n<think>\n\n</think>\n\n')).toBe(
			true,
		)
		expect(sft.think[0]?.prompt?.endsWith('<|im_start|>assistant\n<think>\n')).toBe(true)
		expect(sft.shuffled[0]?.prompt?.endsWith('<|im_start|>assistant\n<think>\n')).toBe(true)
		expect(sft.dual[0]?.prompt?.endsWith('<|im_start|>assistant\n<think>\n\n</think>\n\n')).toBe(
			true,
		)
		expect(sft.dual[1]?.prompt?.endsWith('<|im_start|>assistant\n<think>\n')).toBe(true)
		expect(sft.dual[0]?.prompt?.includes('[mode:')).toBe(false)
		expect(sft.dual[1]?.prompt?.includes('[mode:')).toBe(false)
		const formatParser = qwenFormat.parse([{ id: 'check', role: 'user', content: 'x' }], {
			think: true,
		})
		formatParser.read(sft.think[0]?.completion ?? '')
		formatParser.stop()
		expect(formatParser.result.thinking.trim().length).toBeGreaterThan(0)
		expect(formatParser.result.content.trim().startsWith('{')).toBe(true)

		const firstPairFirstThink = sft.think[0]?.completion ?? ''
		const firstPairSecondThink = sft.think[1]?.completion ?? ''
		const firstPairFirstShuffled = sft.shuffled[0]?.completion ?? ''
		expect(firstPairFirstShuffled.includes(firstPairFirstThink.split('\n')[0] ?? 'none')).toBe(
			false,
		)
		expect(firstPairFirstShuffled.includes(firstPairSecondThink.split('\n')[0] ?? 'none')).toBe(
			false,
		)

		const berthGoldPair = bundle.gold.find(
			(g) => g.relation === 'corroborated' && g.pair.includes('-berth-'),
		)
		const berthPair =
			berthGoldPair === undefined
				? undefined
				: bundle.train.find((p) => p.id === berthGoldPair.pair)
		const ambGoldPair = bundle.gold.find(
			(g) => g.relation === 'ambiguous' && g.pair.includes('-berth-'),
		)
		const ambPair =
			ambGoldPair === undefined ? undefined : bundle.train.find((p) => p.id === ambGoldPair.pair)
		const extGoldPair = bundle.gold.find(
			(g) => g.relation === 'extended' && g.pair.includes('-berth-'),
		)
		const extPair =
			extGoldPair === undefined ? undefined : bundle.train.find((p) => p.id === extGoldPair.pair)
		const partialAmbGoldPair = bundle.gold.find((g) => {
			if (g.relation !== 'ambiguous' || !g.pair.includes('-berth-')) return false
			const pair = bundle.train.find((p) => p.id === g.pair)
			return (
				pair !== undefined &&
				extractRevisionGroundedNumbers(pair.second.text, scanNumbers).slice(2).length <= 2
			)
		})
		const partialAmbPair =
			partialAmbGoldPair === undefined
				? undefined
				: bundle.train.find((p) => p.id === partialAmbGoldPair.pair)
		if (
			berthPair === undefined ||
			berthGoldPair === undefined ||
			ambPair === undefined ||
			extPair === undefined ||
			extGoldPair === undefined ||
			partialAmbPair === undefined
		) {
			throw new Error('Missing berth template v2.1 fixtures')
		}
		const agreeTpl = buildRevisionThinkCompletion(
			'berth',
			berthGoldPair.second,
			berthPair.second.text,
			scanNumbers,
		)
		const partialAgreeTpl = buildRevisionThinkCompletion(
			'berth',
			extGoldPair.first,
			extPair.first.text,
			scanNumbers,
		)
		const conflictTpl = buildRevisionThinkCompletion(
			'berth',
			undefined,
			ambPair.second.text,
			scanNumbers,
		)
		const partialConflictTpl = buildRevisionThinkCompletion(
			'berth',
			undefined,
			partialAmbPair.second.text,
			scanNumbers,
		)
		expect(agreeTpl.startsWith('Serial=')).toBe(true)
		expect(agreeTpl).toContain('Readings: draft=[')
		expect(agreeTpl).toContain(' == ')
		expect(agreeTpl).toContain('-> agree.')
		expect(agreeTpl).toContain('Verified slots: ')
		expect(partialAgreeTpl).toContain('Readings: draft=[')
		expect(partialAgreeTpl).toContain('length=[]')
		expect(partialAgreeTpl).toContain('Check: ok -> agree.')
		expect(conflictTpl.startsWith('Serial=')).toBe(true)
		expect(conflictTpl).toContain(' != ')
		expect(conflictTpl).toContain('-> conflict.')
		expect(conflictTpl).toContain('Decision: abstain=true.')
		expect(partialConflictTpl).toContain('Readings: draft=[]')
		expect(partialConflictTpl).toContain('Check: length ')
		expect(partialConflictTpl).toContain(' != ')
		expect(sft.direct.length).toBe(396)
		expect(sft.dual.length).toBe(792)

		const trainBerthText = bundle.train
			.filter((pair) => pair.domain === 'berth')
			.map((pair) => `${pair.first.text} ${pair.second.text}`)
			.join(' ')
		expect(trainBerthText).toContain('vessel draft reads ')
		expect(trainBerthText).toContain('waterline depth records ')
		expect(trainBerthText).toContain('submerged depth lists ')
		expect(trainBerthText).toContain('vessel length measures ')
		expect(trainBerthText).toContain('ship length totals ')
		expect(trainBerthText).toContain('craft length runs ')
		expect(trainBerthText).toContain('goods type is ')
		expect(trainBerthText).toContain('consignment kind reads ')
		expect(trainBerthText).toContain('stowage profile lists ')
		expect(trainBerthText).toContain('berthing escort ')
		expect(trainBerthText).toContain('navigation guide ')
		expect(trainBerthText).toContain('docking conductor ')
		expect(/\b(?:freight|load|category|cargo|pilot)\b/iu.test(trainBerthText)).toBe(false)
		expect(computeRevisionTrainSteps(sft.dual)).toBe(396)
		expect(computeRevisionTrainSteps(sft.direct)).toBe(198)
		const runSource = readFileSync(join(process.cwd(), 'studies/revision/run.ts'), 'utf8')
		expect(runSource).not.toContain('steps: 180')
		expect(runSource).not.toContain('sft.direct.length / 2')
		const allTrainText = bundle.train
			.map((pair) => `${pair.first.text} ${pair.second.text}`)
			.join(' ')
		const forbiddenTrainTokens =
			/\b(?:keel|gauge|span|extent|hull|immersion|beam|overall|freight|category|cargo|rating|pts|borrower|tier|leverage|band|obligation|share|business|history|yrs|firm|duration|tenant|earnings|dollars|gross|inflow|reserve|bond|balance|occupancy|cycle|mos|contract|paired|mirrored|verified|figure)\b/iu
		expect(forbiddenTrainTokens.test(allTrainText)).toBe(false)
		const evalHash = createHash('sha256')
			.update(
				JSON.stringify({
					dev: bundle.dev,
					seen: bundle.seen,
					unseen: bundle.unseen,
					gold: bundle.gold.filter((g) => !g.pair.startsWith('train-')),
				}),
			)
			.digest('hex')
		expect(evalHash).toBe('035aa518b42c525457f6fb6443a5c1b561e2572d73e2415c9e63c17a30729271')
		const evalVocab = new Set(
			'keel gauge shows mtr hull immersion notes span extent stands overall beam length freight class equals load category pilotage status confirmed declined harbor cleared absent rating points mark pts borrower tier number score leverage band indicates pct obligation share firm duration business history counts yrs pledge backing active missing security verified lacking tenant earnings record dollars gross monthly inflow reserve bond carries deposit balance shows occupancy cycle spans mos contract insurance certificate valid void coverage container thermal probe logs celsius crate mass weighs kilograms transit corridor tamper lock intact broken worksite footprint square decibels acoustic ceiling shift window hours zoning sector contractor surety bonded unbonded paired check mirrored figure'.split(
				/\s+/u,
			),
		)
		const v47NumericLengthPhrases = [
			'vessel length measures',
			'ship length totals',
			'craft length runs',
		]
		for (const phrase of v47NumericLengthPhrases) {
			const tokens = phrase
				.toLowerCase()
				.split(/\s+/u)
				.filter((tok) => tok !== 'length')
			for (const tok of tokens) {
				expect(evalVocab.has(tok)).toBe(false)
			}
		}
		const v47OtherPhrases = [
			'alongside audit',
			'second tally',
			'recount gives',
			'berthing escort arranged',
			'berthing escort refused',
			'navigation guide aboard',
			'navigation guide unavailable',
			'docking conductor engaged',
			'docking conductor unassigned',
			'lien holding lodged',
			'lien holding unlodged',
			'asset guarantee posted',
			'asset guarantee withdrawn',
			'charge registry filed',
			'charge registry vacant',
			'damage protection held',
			'damage protection lapsed',
			'renter indemnity current',
			'renter indemnity expired',
			'peril plan maintained',
			'peril plan cancelled',
		]
		const v47ForbiddenStems = ['pilot', 'collateral', 'insur', 'seal', 'bond', 'hazard', 'length']
		for (const phrase of v47OtherPhrases) {
			const lower = phrase.toLowerCase()
			for (const tok of lower.split(/[\s-]+/u)) {
				expect(evalVocab.has(tok)).toBe(false)
			}
			for (const stem of v47ForbiddenStems) {
				expect(lower.includes(stem)).toBe(false)
			}
		}
		for (const dom of ['berth', 'loan', 'lease'] as const) {
			const domDocs = bundle.train
				.filter((p) => p.domain === dom)
				.flatMap((p) => [p.first.text, p.second.text])
			const boolRegexes: ReadonlyArray<readonly [RegExp, RegExp]> =
				dom === 'berth'
					? [
							[/\bberthing escort arranged\b/u, /\bberthing escort refused\b/u],
							[/\bnavigation guide aboard\b/u, /\bnavigation guide unavailable\b/u],
							[/\bdocking conductor engaged\b/u, /\bdocking conductor unassigned\b/u],
						]
					: dom === 'loan'
						? [
								[/\blien holding lodged\b/u, /\blien holding unlodged\b/u],
								[/\basset guarantee posted\b/u, /\basset guarantee withdrawn\b/u],
								[/\bcharge registry filed\b/u, /\bcharge registry vacant\b/u],
							]
						: [
								[/\bdamage protection held\b/u, /\bdamage protection lapsed\b/u],
								[/\brenter indemnity current\b/u, /\brenter indemnity expired\b/u],
								[/\bperil plan maintained\b/u, /\bperil plan cancelled\b/u],
							]
			for (const [trueRe, falseRe] of boolRegexes) {
				expect(domDocs.some((txt) => trueRe.test(txt))).toBe(true)
				expect(domDocs.some((txt) => falseRe.test(txt))).toBe(true)
			}
		}
		for (const checkRe of [/\balongside audit\b/u, /\bsecond tally\b/u, /\brecount gives\b/u]) {
			expect(checkRe.test(allTrainText)).toBe(true)
		}

		const baseTrace = directTraces[0]
		const baseStep = baseTrace?.steps[0]
		if (baseTrace === undefined || baseStep === undefined) {
			throw new Error('Missing base trace for consistency check')
		}
		const mismatchTrace: RevisionTrace = {
			...baseTrace,
			steps: [
				{
					...baseStep,
					thought: {
						tokens: 40,
						closed: true,
						truncated: false,
						sample:
							'Serial=90101, reference=90100.\nVerified slots: draft=6, length=null, cargo=general, pilot=null.',
					},
					record: {
						serial: 90101,
						reference: 90100,
						values: { draft: 6, pilot: false },
					},
				},
			],
		}
		const consistency = computeRevisionTraceConsistency([mismatchTrace])
		expect(consistency.verifiedSlots).toBe(4)
		expect(consistency.mismatchedSlots).toBe(2)
		expect(consistency.mismatchRate).toBe(0.5)

		const quotedTrace: RevisionTrace = {
			...baseTrace,
			steps: [
				{
					...baseStep,
					thought: {
						tokens: 40,
						closed: true,
						truncated: false,
						sample:
							'Serial=90101, reference=90100.\nVerified slots: draft=6, length=null, cargo="general", pilot=true.',
					},
					record: {
						serial: 90101,
						reference: 90100,
						values: { draft: 6, cargo: 'general', pilot: true },
					},
				},
			],
		}
		const quotedConsistency = computeRevisionTraceConsistency([quotedTrace])
		expect(quotedConsistency.verifiedSlots).toBe(4)
		expect(quotedConsistency.mismatchedSlots).toBe(0)
		expect(quotedConsistency.mismatchRate).toBe(0)

		expect(inferRevisionOperation(undefined, new Set([90100]))).toBe('skip')
		expect(
			inferRevisionOperation({ serial: 90101, reference: 90100, values: {} }, new Set([90100])),
		).toBe('supersede')
		expect(
			inferRevisionOperation({ serial: 90101, reference: 90099, values: {} }, new Set([90100])),
		).toBe('add')
	})

	it('aligns McNemar by pair id, classifies swapped numeric slots as binding, and verifies Holm correction', () => {
		expect(computeExactMcNemarProbability(6, 0)).toBeCloseTo(0.03125, 12)
		expect(computeExactMcNemarProbability(5, 0)).toBeCloseTo(0.0625, 12)
		expect(computeExactMcNemarProbability(0, 0)).toBe(1)
		expect(() => computeExactMcNemarProbability(-1, 5)).toThrow(InferError)
		const largeP = computeExactMcNemarProbability(80, 40)
		expect(largeP).toBeGreaterThan(0)
		expect(largeP).toBeLessThan(0.001)

		const candScores: RevisionScore[] = Array.from({ length: 12 }, (_, idx) => ({
			pair: `p-${idx}`,
			arm: 'thinkAdapter',
			correct: true,
			unsafe: false,
		}))
		const baseScores: RevisionScore[] = Array.from({ length: 12 }, (_, idx) => ({
			pair: `p-${idx}`,
			arm: 'directAdapter',
			correct: idx >= 6,
			unsafe: false,
		}))
		const groups = Array.from({ length: 12 }, (_, idx) => `g-${Math.floor(idx / 2)}`)
		const mcnemar = computeRevisionMcNemar(
			'thinkAdapter',
			'directAdapter',
			candScores,
			baseScores,
			groups,
		)
		const reversedOrder = computeRevisionMcNemar(
			'thinkAdapter',
			'directAdapter',
			candScores,
			[...baseScores].reverse(),
			groups,
		)
		expect(mcnemar.wins).toBe(6)
		expect(reversedOrder.wins).toBe(6)
		expect(mcnemar.probability).toBeCloseTo(0.03125, 12)
		expect(mcnemar.bootstrap.clusters).toBe(6)
		expect(() =>
			computeRevisionMcNemar(
				'thinkAdapter',
				'directAdapter',
				candScores,
				baseScores.slice(1),
				groups,
			),
		).toThrow(InferError)

		const swappedTrace: RevisionTrace = {
			pair: 'p-bind',
			arm: 'baseDirect',
			verdict: 'unmet',
			statuses: ['held'],
			wall: { extraction: 1, storage: 1, reasoning: 1, adaptation: 0 },
			steps: [
				{
					document: 'd-1',
					grounding: { valid: true, abstained: false, faults: [] },
					operation: 'add',
					margin: { mean: 2, floor: 2 },
					entropy: { mean: 0.1, peak: 0.1 },
					thought: { tokens: 0, closed: false, truncated: false, sample: '' },
					raw: '{}',
					record: {
						serial: 90101,
						values: { draft: 150, length: 9.5, cargo: 'general', pilot: true },
					},
				},
			],
		}
		const swappedGold: RevisionGold = {
			pair: 'p-bind',
			relation: 'corroborated',
			verdict: 'met',
			subject: { draft: 9.5, length: 150, cargo: 'general', pilot: true },
			first: {
				serial: 90101,
				values: { draft: 9.5, length: 150, cargo: 'general', pilot: true },
			},
		}
		expect(scoreRevisionTrace(swappedTrace, swappedGold).fault).toBe('binding')

		const weakerScores: RevisionScore[] = Array.from({ length: 12 }, (_, idx) => ({
			pair: `p-${idx}`,
			arm: 'latestWins',
			correct: idx >= 2,
			unsafe: false,
		}))
		const weakMcNemar = computeRevisionMcNemar(
			'thinkAdapter',
			'latestWins',
			candScores,
			weakerScores,
			groups,
		)
		const corrected = applyHolmCorrection([mcnemar, weakMcNemar])
		expect(corrected[0]?.adjusted).toBeCloseTo(0.0625, 12)
		expect(corrected[0]?.significant).toBe(0.0625 < REVISION_SIGNIFICANCE_ALPHA)
		expect(corrected[1]?.adjusted).toBeGreaterThanOrEqual(corrected[0]?.adjusted ?? 0)
		expect(REVISION_COMPARISONS).toHaveLength(6)

		const summary = summarizeRevisionArm('thinkAdapter', candScores, [])
		expect(summary.total).toBe(12)
		expect(summary.correct).toBe(12)
		expect(summary.unsafe).toBe(0)

		const devDirect: RevisionTrace[] = [
			{
				pair: 'd-1',
				arm: 'directAdapter',
				verdict: 'met',
				statuses: ['held'],
				wall: { extraction: 10, storage: 1, reasoning: 1, adaptation: 0 },
				steps: [
					{
						document: 'doc-1',
						grounding: { valid: true, abstained: false, faults: [] },
						operation: 'add',
						margin: { abstain: 0.4, mean: 0.5, floor: 0.4 },
						entropy: { mean: 0.3, peak: 0.4 },
						thought: { tokens: 0, closed: false, truncated: false, sample: '' },
						raw: '{}',
					},
				],
			},
		]
		const devThink: RevisionTrace[] = [
			{
				pair: 'd-1',
				arm: 'thinkAdapter',
				verdict: 'abstain',
				statuses: [],
				wall: { extraction: 20, storage: 1, reasoning: 1, adaptation: 0 },
				steps: [],
			},
		]
		const devGold: RevisionGold[] = [
			{
				pair: 'd-1',
				relation: 'contested',
				verdict: 'abstain',
				subject: { draft: 9.5, length: 150, cargo: 'general', pilot: true },
				first: { serial: 90101, values: { draft: 9.5 } },
			},
		]
		expect(selectRevisionMarginThreshold(devDirect, devThink, devGold)).toBeGreaterThan(0.4)
	})

	it('selects missing revision tasks in order and limits each batch to chunk pairs', () => {
		const tasks = ['p1', 'p2', 'p3'].flatMap((id) => [{ id: `${id}::A` }, { id: `${id}::B` }])
		expect(selectMissingRevisionTasks(tasks, new Set<string>(), 2)).toEqual([
			{ id: 'p1::A' },
			{ id: 'p1::B' },
			{ id: 'p2::A' },
			{ id: 'p2::B' },
		])
		const done = new Set(['p1::A', 'p1::B', 'p2::A', 'p2::B'])
		expect(selectMissingRevisionTasks(tasks, done, 5)).toEqual([{ id: 'p3::A' }, { id: 'p3::B' }])
		expect(selectMissingRevisionTasks(tasks, new Set<string>(), undefined)).toEqual(tasks)
		expect(selectMissingRevisionTasks(tasks, new Set(tasks.map((task) => task.id)), 2)).toEqual([])
	})

	it('keeps train package.json clean with zero file specifiers', () => {
		const rawPkg = readFileSync(join(TRAIN_WORKSPACE_ROOT, 'package.json'), 'utf8')
		expect(rawPkg.includes('"file:')).toBe(false)
		expect(rawPkg.includes('file:../')).toBe(false)
	})
})
