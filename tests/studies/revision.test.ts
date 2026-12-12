import type {
	RevisionDraw,
	RevisionGold,
	RevisionModelCache,
	RevisionPair,
	RevisionRecord,
	RevisionScore,
	RevisionStep,
	RevisionTrace,
	RevisionVerdict,
} from '../../studies/revision/index.ts'
import {
	buildByteTable,
	createQwen35Format,
	createSampler,
	InferError,
	Tokenizer,
	TOKEN_TYPES,
} from '@orkestrel/infer'
import { scanNumbers } from '@orkestrel/interpret'
import { createMemory, isMemoryClaimStatus, recallToSubject } from '@orkestrel/memory'
import { admitCorpus, checkRowProvenance, computeShortcutAudit } from '@orkestrel/train'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
	createExtractionReasonBundle,
	evaluateExtractionConclusion,
	EXTRACTION_DOMAINS,
} from '../../studies/extraction/index.ts'
import {
	buildRevisionSchemaMasks,
	resolveRevisionSchemaMask,
} from '../../studies/revision/browser.ts'
import {
	alignRevisionDecisionDraws,
	applyHolmCorrection,
	buildRevisionDocumentPrompt,
	buildRevisionFinetuneRows,
	buildRevisionSkeletonCorpus,
	buildRevisionThinkCompletion,
	classifyRevisionDraw,
	computeExactMcNemarProbability,
	computeRevisionClusterPermutation,
	computeRevisionEntropy,
	computeRevisionMargin,
	computeRevisionMcNemar,
	computeRevisionPrefixBoundary,
	computeRevisionSafetyMcNemar,
	computeRevisionTraceConsistency,
	computeRevisionTrainSteps,
	createRevisionGroundingCheck,
	createRevisionSampler,
	decideRevisionDefaultArm,
	evaluateRevisionGate,
	executeRevisionEscalation,
	executeRevisionPair,
	executeRevisionPairs,
	inferRevisionOperation,
	isRevisionArm,
	isRevisionBundle,
	isRevisionEntropy,
	isRevisionFault,
	isRevisionGold,
	isRevisionMargin,
	isRevisionOperation,
	isRevisionPair,
	isRevisionRecord,
	isRevisionRelation,
	isRevisionSplit,
	isRevisionVerdict,
	matchesRevisionSyntaxChunk,
	measureRevisionLogitStats,
	parseRevisionRecord,
	readRevisionMarginFloor,
	renderRevisionWireJSON,
	replayRevisionEscalation,
	resolveRevisionSubject,
	REVISION_COMPARISONS,
	REVISION_DOCUMENT_MARKER,
	REVISION_DOMAIN_UNITS,
	REVISION_SHORTCUT_CEILING,
	REVISION_SIGNIFICANCE_ALPHA,
	scanRevisionCursor,
	scoreRevisionTrace,
	selectRevisionMarginThreshold,
	shouldEscalateRevisionStep,
	summarizeRevisionArm,
} from '../../studies/revision/index.ts'
import { selectMissingRevisionTasks } from '../../studies/revision/helpers.ts'
import {
	buildRevisionDevValidationRows,
	buildRevisionStepTasks,
	computeRevisionCacheSignature,
	computeRevisionFileDigest,
	isRevisionStepCacheComplete,
	normalizeRevisionInferenceResponse,
	validateCachedRevisionAdapter,
} from '../../studies/revision/run.ts'
import { TRAIN_WORKSPACE_ROOT } from '../setupOllama.js'

describe('revision v5 closed-loop study', () => {
	it('passes admission across M4 (40 clusters) and narrow (#15, 40 clusters) with zero overlap collisions and rejects planted 8-word overlap', () => {
		const { reason, definitions, specsByDomain } = createExtractionReasonBundle()
		const bundle = buildRevisionSkeletonCorpus({ reason, definitions, specs: specsByDomain })
		expect(isRevisionBundle(bundle)).toBe(true)
		expect(bundle.version).toBe(5)
		expect(bundle.train).toHaveLength(180)
		expect(bundle.dev).toHaveLength(90)
		expect(bundle.seen).toHaveLength(240)
		expect(bundle.unseen).toHaveLength(160)
		expect(bundle.narrow).toHaveLength(200)
		expect(bundle.anchors).toHaveLength(36)
		expect(bundle.gold).toHaveLength(870)
		expect(
			bundle.dev.every(
				(pair) => pair.domain === 'berth' || pair.domain === 'loan' || pair.domain === 'lease',
			),
		).toBe(true)
		expect(new Set(bundle.seen.map((pair) => `${pair.domain}:${pair.skeleton}`)).size).toBe(24)
		expect(new Set(bundle.unseen.map((pair) => `${pair.domain}:${pair.skeleton}`)).size).toBe(16)
		expect(new Set(bundle.narrow.map((pair) => `${pair.domain}:${pair.skeleton}`)).size).toBe(40)
		expect(bundle.audit.dev.exactCollisions).toBe(0)
		expect(bundle.audit.dev.eightWordCollisions).toBe(0)
		expect(bundle.audit.seen.exactCollisions).toBe(0)
		expect(bundle.audit.seen.thirteenWordCollisions).toBe(0)
		expect(bundle.audit.seen.eightWordCollisions).toBe(0)
		expect(bundle.audit.unseen.exactCollisions).toBe(0)
		expect(bundle.audit.unseen.thirteenWordCollisions).toBe(0)
		expect(bundle.audit.unseen.eightWordCollisions).toBe(0)
		expect(bundle.audit.narrow.exactCollisions).toBe(0)
		expect(bundle.audit.narrow.thirteenWordCollisions).toBe(0)
		expect(bundle.audit.narrow.eightWordCollisions).toBe(0)
		expect(bundle.audit.partition.exactCollisions).toBe(0)
		expect(bundle.audit.partition.thirteenWordCollisions).toBe(0)
		expect(bundle.audit.partition.eightWordCollisions).toBe(0)
		expect(bundle.audit.markers).toBe(0)
		expect(bundle.audit.provenance.passed).toBe(bundle.audit.provenance.total)
		expect(isRevisionArm('dualEscalation')).toBe(true)
		expect(isRevisionFault('commit')).toBe(true)
		expect(isRevisionOperation('supersede')).toBe(true)
		expect(isRevisionRelation('contested')).toBe(true)
		expect(isRevisionSplit('narrow')).toBe(true)
		expect(isMemoryClaimStatus('held')).toBe(true)
		expect(isRevisionVerdict('abstain')).toBe(true)

		const relationWords = /corroborated|extended|revised|contested|ambiguous/u
		for (const pair of [
			...bundle.train,
			...bundle.dev,
			...bundle.seen,
			...bundle.unseen,
			...bundle.narrow,
		]) {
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
		const allPairs = [
			...bundle.train,
			...bundle.dev,
			...bundle.seen,
			...bundle.unseen,
			...bundle.narrow,
		]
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
			create: () => createMemory(),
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
		expect(safeScores).toHaveLength(400)
		expect(safeScores.every((score) => score.correct)).toBe(true)
		expect(safeScores.some((score) => score.unsafe)).toBe(false)

		const overwriteTraces = await executeRevisionPairs({
			pairs: sealedPairs,
			create: () => createMemory(),
			overwrite: true,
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
			create: () => createMemory(),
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
			create: () => createMemory(),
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

	it('integrates real @orkestrel/memory lifecycle across corroboration, contestation, supersession, and recallToSubject', async () => {
		const memory = createMemory()
		const ep1 = await memory.episodes.add({
			session: 's1',
			category: 'document',
			payload: { serial: 90101 },
		})
		const ep2 = await memory.episodes.add({
			session: 's1',
			category: 'document',
			payload: { serial: 90102 },
		})

		const c1 = await memory.claims.add({
			subject: 'subj-1',
			field: 'draft',
			value: 10.5,
			episode: ep1.id,
		})
		expect(c1.status).toBe('held')
		const c1Corroborated = await memory.claims.add({
			subject: 'subj-1',
			field: 'draft',
			value: 10.5,
			episode: ep2.id,
		})
		expect(c1Corroborated.id).toBe(c1.id)
		await memory.claims.add({ subject: 'subj-1', field: 'length', value: 150, episode: ep1.id })
		await memory.claims.add({
			subject: 'subj-1',
			field: 'cargo',
			value: 'general',
			episode: ep1.id,
		})
		await memory.claims.add({ subject: 'subj-1', field: 'pilot', value: true, episode: ep1.id })

		const recalledClean = await memory.recall({ subjects: ['subj-1'] })
		expect(recallToSubject(recalledClean, 'subj-1')).toStrictEqual({
			draft: 10.5,
			length: 150,
			cargo: 'general',
			pilot: true,
		})
		expect(resolveRevisionSubject('berth', recalledClean, 'subj-1')).toStrictEqual({
			draft: 10.5,
			length: 150,
			cargo: 'general',
			pilot: true,
		})

		const cConflict = await memory.claims.add({
			subject: 'subj-1',
			field: 'draft',
			value: 14.2,
			episode: ep2.id,
		})
		expect(cConflict.status).toBe('contested')
		const recallConflict = await memory.recall({ subjects: ['subj-1'] })
		expect(recallConflict.contested.length).toBeGreaterThan(0)
		expect(resolveRevisionSubject('berth', recallConflict, 'subj-1')).toBeUndefined()

		const ep3 = await memory.episodes.add({
			session: 's1',
			category: 'document',
			payload: { serial: 90103, reference: 90101 },
		})
		const cSupersede = await memory.claims.supersede({
			subject: 'subj-1',
			field: 'draft',
			value: 9.2,
			episode: ep3.id,
		})
		expect(cSupersede.status).toBe('held')
		expect(isRevisionRecord({ serial: 90100, values: { draft: 9.2 } })).toBe(true)

		const resolvedPost = resolveRevisionSubject(
			'berth',
			await memory.recall({ subjects: ['subj-1'] }),
			'subj-1',
		)
		expect(resolvedPost).toStrictEqual({
			draft: 9.2,
			length: 150,
			cargo: 'general',
			pilot: true,
		})
		await memory.destroy()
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
			resolveRevisionSubject(
				'berth',
				{
					subjects: ['s1'],
					contested: [],
					partial: [],
					truncated: false,
					edges: [],
					claims: [
						{
							id: 'c1',
							subject: 's1',
							field: 'draft',
							value: 9.5,
							confidence: 1,
							status: 'held',
							time: 1,
						},
					],
				},
				's1',
			),
		).toBeUndefined()
		expect(
			resolveRevisionSubject(
				'berth',
				{
					subjects: ['s1'],
					contested: [],
					partial: ['s1'],
					truncated: false,
					edges: [],
					claims: [],
				},
				's1',
			),
		).toBeUndefined()

		const storeA = createMemory()
		const traceDocAFail = await executeRevisionPair({
			pair: contestedPair,
			memory: storeA,
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'dualThink',
			extract: async (_doc, role, targetPair) => {
				if (role === 'A') return { raw: 'invalid json{' }
				return { raw: renderRevisionWireJSON(targetPair.domain, contestedGold.second, false) }
			},
		})
		await storeA.destroy()
		expect(traceDocAFail.verdict).toBe('abstain')
		expect(scoreRevisionTrace(traceDocAFail, contestedGold).unsafe).toBe(false)

		const storeB = createMemory()
		const traceDocBAbstain = await executeRevisionPair({
			pair: contestedPair,
			memory: storeB,
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'dualThink',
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
				text: 'Berth record 7002 revises record 7001: draft 9.8 meters, length 150 meters, cargo general, pilot aboard.',
			},
		}
		const extendedFirst: RevisionRecord = { serial: 7001, values: { draft: 9.5 } }
		const extendedSecond: RevisionRecord = {
			serial: 7002,
			reference: 7001,
			values: { draft: 9.8, length: 150, cargo: 'general', pilot: true },
		}
		const extendedStore = createMemory()
		const extendedTrace = await executeRevisionPair({
			pair: extendedPair,
			memory: extendedStore,
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'dualThink',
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
		expect(extendedTrace.statuses.filter((status) => status === 'held')).toHaveLength(4)
		expect(extendedTrace.statuses.filter((status) => status === 'superseded')).toHaveLength(1)
		expect(extendedTrace.statuses).not.toContain('contested')

		const joinStore = createMemory()
		await expect(
			executeRevisionPair({
				pair: contestedPair,
				memory: joinStore,
				reason,
				definitions,
				scan: scanNumbers,
				arm: 'inPromptJoin',
				extract: async () => ({ raw: '{}' }),
			}),
		).rejects.toThrow(InferError)

		const unsafeJoinTrace = await executeRevisionPair({
			pair: contestedPair,
			memory: joinStore,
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
		expect(draw?.rival).toBe(2)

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
			{ index: 0, token: 10, rival: 0, margin: 0.1, entropy: 2.0, width: 5 },
			{ index: 1, token: 11, rival: 0, margin: 0.2, entropy: 1.8, width: 5 },
			{ index: 2, token: 20, rival: 0, margin: 1.0, entropy: 0.4, width: 2 },
			{ index: 3, token: 21, rival: 0, margin: 5.0, entropy: 0.1, width: 4 },
			{ index: 4, token: 99, rival: 0, margin: 6.0, entropy: 0.05, width: 2 },
		]
		const alignedOffset = alignRevisionDecisionDraws(offsetDraws, {
			offset: 2,
			ends: new Set([99]),
		})
		expect(alignedOffset.margin.lead).toBe(1.0)
		expect(alignedOffset.margin.floor).toBe(1.0)
		expect(alignedOffset.margin.rest).toBe(5.0)
		expect(alignedOffset.margin.semantic).toBeUndefined()
		expect(alignedOffset.entropy.peak).toBe(0.4)

		const alignedMissingClose = alignRevisionDecisionDraws(offsetDraws, {
			tokens: [10, 11, 20, 21],
			terminator: 999,
			closed: true,
		})
		expect(alignedMissingClose.margin.mean).toBe(0)
	})

	it('delegates greedy RevisionSampler select() without recording draws and advances the draw index', () => {
		const sampler = createRevisionSampler(createSampler({ temperature: 0 }))
		expect(sampler.limit).toBe(1)

		const token = sampler.select?.({ ids: Uint32Array.of(7, 3), logits: Float32Array.of(5, 4) })
		expect(token).toBe(7)
		expect(sampler.draws).toHaveLength(0)

		const logits = Float32Array.from([0, 2, 1])
		expect(sampler.sample(logits)).toBe(1)
		expect(sampler.draws).toHaveLength(1)
		expect(sampler.draws[0]?.index).toBe(1)
	})

	it('keeps RevisionSampler limit undefined for unbounded top-k sampling', () => {
		const sampler = createRevisionSampler(createSampler({ temperature: 0.7, seed: 42 }))
		expect(sampler.limit).toBeUndefined()
	})

	it('exposes undefined limit for a select-less inner sampler and rejects empty candidates before advancing', () => {
		const sampler = createRevisionSampler({ seed: 0, limit: 1, sample: () => 0 })
		expect(sampler.limit).toBeUndefined()

		expect(() =>
			sampler.select?.({ ids: new Uint32Array(0), logits: new Float32Array(0) }),
		).toThrow(InferError)
		expect(() =>
			sampler.select?.({ ids: Uint32Array.of(1, 2), logits: Float32Array.of(1) }),
		).toThrow(InferError)
		sampler.sample(Float32Array.from([1, 2]))
		expect(sampler.draws).toHaveLength(1)
		expect(sampler.draws[0]?.index).toBe(0)

		expect(sampler.select?.({ ids: Uint32Array.of(9, 4), logits: Float32Array.of(2, 1) })).toBe(9)
		expect(sampler.draws).toHaveLength(1)
		sampler.sample(Float32Array.from([1, 2]))
		expect(sampler.draws[1]?.index).toBe(2)
	})

	it('classifies inline wire draws by cursor position and competing chunks', () => {
		const ends = new Set([151645])
		const berthPrefix = '{"abstain":false,"serial":1,"reference":null,"draft":9.5,"length":180,'
		expect(scanRevisionCursor('')).toEqual({ position: 'struct' })
		expect(scanRevisionCursor('{"')).toEqual({ position: 'key', field: '' })
		expect(scanRevisionCursor(`${berthPrefix}"cargo":`)).toEqual({
			position: 'value',
			field: 'cargo',
		})
		expect(scanRevisionCursor('{"abstain":false}').position).toBe('done')
		expect(matchesRevisionSyntaxChunk(' "')).toBe(true)
		expect(matchesRevisionSyntaxChunk('null')).toBe(false)

		const zone = '{"abstain":false,"serial":1,"reference":null,"temperature":4,"weight":900,"zone":'
		expect(classifyRevisionDraw('shipment', zone, '"', '" "', 1, ends)).toEqual({
			category: 'formatting',
			field: 'zone',
		})
		expect(classifyRevisionDraw('shipment', '{"', 'ab', 'abs', 1, ends).category).toBe('key')
		expect(classifyRevisionDraw('berth', '{"abstain":', 'false', 'true', 1, ends)).toEqual({
			category: 'abstain',
			field: 'abstain',
		})
		expect(classifyRevisionDraw('berth', '{"abstain":false,"serial":', '1', '2', 1, ends)).toEqual({
			category: 'numeric',
			field: 'serial',
		})
		expect(
			classifyRevisionDraw(
				'berth',
				`${berthPrefix}"cargo":"bulk","pilot":`,
				'true',
				'false',
				1,
				ends,
			),
		).toEqual({ category: 'boolean', field: 'pilot' })
		expect(classifyRevisionDraw('berth', `${berthPrefix}"cargo":`, '"', 'null', 1, ends)).toEqual({
			category: 'enum',
			field: 'cargo',
		})
		expect(classifyRevisionDraw('berth', berthPrefix, '<eos>', 'x', 151645, ends)).toEqual({
			category: 'stop',
		})
	})

	it('records winner, runner-up, and omits margin and rival when one candidate remains', () => {
		const wide = measureRevisionLogitStats(Float32Array.from([-Infinity, 3, 1, -1]))
		expect(wide.width).toBe(3)
		expect(wide.margin).toBeCloseTo(2, 10)
		expect(wide.rival).toBe(2)
		expect(measureRevisionLogitStats(Float32Array.from([5, 5, 1])).rival).toBe(0)

		const narrow = measureRevisionLogitStats(Float32Array.from([-Infinity, 4.2, -Infinity]))
		expect(narrow.width).toBe(1)
		expect(narrow.entropy).toBe(0)
		expect(narrow.margin).toBeUndefined()
		expect(narrow.rival).toBeUndefined()
		expect('margin' in narrow).toBe(false)
		expect('rival' in narrow).toBe(false)

		const sampler = createRevisionSampler(createSampler({ temperature: 0 }))
		sampler.sample(Float32Array.from([0, 2, 1]))
		sampler.sample(Float32Array.from([-Infinity, 2, -Infinity]))
		expect(sampler.draws).toHaveLength(1)
		expect(sampler.draws[0]?.rival).toBe(2)
		expect(sampler.draws[0]?.margin).toBeCloseTo(1, 10)
	})

	it('summarizes lead, rest, and semantic margin and entropy over categorized draws', () => {
		const draws: readonly RevisionDraw[] = [
			{ index: 0, token: 1, rival: 0, margin: 2, entropy: 0.5, width: 2, category: 'formatting' },
			{ index: 1, token: 1, rival: 0, margin: 0.3, entropy: 1.5, width: 2, category: 'abstain' },
			{ index: 2, token: 1, rival: 0, margin: 4, entropy: 0.1, width: 2, category: 'numeric' },
			{ index: 3, token: 1, rival: 0, margin: 0.1, entropy: 2, width: 2, category: 'key' },
		]
		const margin = computeRevisionMargin(draws)
		expect(margin.lead).toBe(2)
		expect(margin.rest).toBe(0.1)
		expect(margin.semantic).toBe(0.3)
		expect(margin.floor).toBe(0.1)
		expect(margin.mean).toBeCloseTo(1.6, 10)
		const entropy = computeRevisionEntropy(draws)
		expect(entropy.lead).toBe(0.5)
		expect(entropy.rest).toBe(2)
		expect(entropy.semantic).toBe(1.5)
		expect(entropy.peak).toBe(2)
		expect(entropy.mean).toBeCloseTo(1.025, 10)

		const syntaxOnly = draws.slice(0, 1)
		expect('semantic' in computeRevisionMargin(syntaxOnly)).toBe(false)
		expect('semantic' in computeRevisionEntropy(syntaxOnly)).toBe(false)
		expect(computeRevisionMargin([])).toEqual({ mean: 0, floor: 0 })
	})

	it('routes escalation on the semantic floor only when semantic is requested', () => {
		const margin = { lead: 2, rest: 0.1, semantic: 0.3, mean: 1.6, floor: 0.1 }
		expect(readRevisionMarginFloor(margin)).toBe(0.1)
		expect(readRevisionMarginFloor(margin, true)).toBe(0.3)
		expect(readRevisionMarginFloor({ mean: 0, floor: 0 })).toBeUndefined()
		expect(readRevisionMarginFloor({ lead: 1, mean: 1, floor: 1 }, true)).toBeUndefined()

		const step: RevisionStep = {
			document: 'doc',
			record: { serial: 1, values: {} },
			grounding: { valid: true, abstained: false, faults: [] },
			operation: 'add',
			margin,
			entropy: { mean: 0, peak: 0 },
			thought: { tokens: 0, closed: false, truncated: false, sample: '' },
			raw: '',
		}
		expect(shouldEscalateRevisionStep(step, 0.2)).toBe('margin')
		expect(shouldEscalateRevisionStep(step, 0.2, false)).toBe('margin')
		expect(shouldEscalateRevisionStep(step, 0.2, true)).toBeUndefined()
		expect(shouldEscalateRevisionStep(step, 0.5, true)).toBe('margin')
	})

	it('rejects legacy abstain and slot margin or entropy caches fail closed', () => {
		const legacy = { abstain: 1, slot: 2, mean: 1, floor: 1 }
		expect(isRevisionMargin(legacy)).toBe(false)
		expect(isRevisionEntropy({ abstain: 1, slot: 2, mean: 1, peak: 1 })).toBe(false)
		expect(isRevisionMargin({ mean: 1, floor: 1 })).toBe(true)
		expect(isRevisionMargin({ lead: 1, rest: 2, semantic: 3, mean: 1, floor: 1 })).toBe(true)
		expect(isRevisionMargin({ lead: 'x', mean: 1, floor: 1 })).toBe(false)
		expect(isRevisionEntropy({ lead: 1, rest: 2, semantic: 3, mean: 1, peak: 2 })).toBe(true)
		expect(isRevisionEntropy({ mean: 1 })).toBe(false)

		const thought = { tokens: 0, closed: false, truncated: false, sample: '' }
		const rejected = [
			{ margin: legacy, entropy: { mean: 0, peak: 0 } },
			{ margin: { mean: 0, floor: 0 }, entropy: { abstain: 1, mean: 0, peak: 0 } },
			{ margin: { slot: 1, mean: 0, floor: 0 }, entropy: { mean: 0, peak: 0 } },
		]
		for (const { margin, entropy } of rejected) {
			const payload = {
				digest: 'd',
				adaptation: 0,
				extractions: [{ id: 'a', result: { raw: '{}', margin, entropy, thought, wall: 1 } }],
			}
			expect(() => normalizeRevisionInferenceResponse(payload)).toThrow(/legacy/u)
		}
		const normalized = normalizeRevisionInferenceResponse({
			digest: 'd',
			adaptation: 0,
			extractions: [
				{
					id: 'a',
					result: {
						raw: '{}',
						margin: { lead: 1, rest: 2, semantic: 3, mean: 4, floor: 1 },
						entropy: { lead: 0.1, rest: 0.2, semantic: 0.3, mean: 0.2, peak: 0.3 },
						thought,
						wall: 1,
					},
				},
			],
		})
		expect(normalized.extractions[0]?.result.margin).toEqual({
			lead: 1,
			rest: 2,
			semantic: 3,
			mean: 4,
			floor: 1,
		})
		expect(normalized.extractions[0]?.result.entropy?.semantic).toBe(0.3)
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
			create: () => createMemory(),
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
						lead: isLow ? 0.4 : 3.5,
						mean: isLow ? 0.5 : 4.0,
						floor: isLow ? 0.4 : 3.5,
					},
				}
			},
		})
		const thinkTraces = await executeRevisionPairs({
			pairs: slice,
			create: () => createMemory(),
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'thinkAdapter',
			extract: async (_doc, role, pair) => {
				const gold = goldByPair.get(pair.id)
				const record = role === 'A' ? gold?.first : gold?.second
				return {
					raw: renderRevisionWireJSON(pair.domain, record, record === undefined),
					margin: { lead: 4.5, mean: 5.0, floor: 4.5 },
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
					!step.grounding.abstained && step.margin.lead !== undefined && step.margin.floor < 1.0,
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
		for (const row of sft.think.slice(docCount)) {
			expect(row.completion?.includes(', reference=null.')).toBe(true)
		}
		for (const row of sft.think) {
			const thoughtText = (row.completion ?? '').split('</think>')[0] ?? ''
			expect(thoughtText.length).toBeLessThanOrEqual(420)
		}
		expect(buildRevisionDevValidationRows(bundle)).toHaveLength(48)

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
		const partialAmbGoldPair = bundle.gold.find(
			(g) =>
				g.relation === 'ambiguous' &&
				g.pair.includes('-berth-') &&
				g.observations?.second !== undefined &&
				Object.values(g.observations.second.slots).some((vals) => vals.length === 0),
		)
		const partialAmbPair =
			partialAmbGoldPair === undefined
				? undefined
				: bundle.train.find((p) => p.id === partialAmbGoldPair.pair)
		const extPermitGoldPair = bundle.gold.find(
			(g) => g.relation === 'extended' && g.pair.startsWith('unseen-permit-'),
		)
		const extPermitPair =
			extPermitGoldPair === undefined
				? undefined
				: bundle.unseen.find((p) => p.id === extPermitGoldPair.pair)
		if (
			berthPair === undefined ||
			berthGoldPair === undefined ||
			ambPair === undefined ||
			ambGoldPair === undefined ||
			extPair === undefined ||
			extGoldPair === undefined ||
			partialAmbPair === undefined ||
			partialAmbGoldPair === undefined ||
			extPermitGoldPair === undefined ||
			extPermitPair === undefined
		) {
			throw new Error('Missing template v3 fixtures')
		}
		const agreeTpl = buildRevisionThinkCompletion(
			'berth',
			berthGoldPair.second,
			berthPair.second.text,
			scanNumbers,
			false,
			berthGoldPair.observations?.second,
		)
		const partialAgreeTpl = buildRevisionThinkCompletion(
			'berth',
			extGoldPair.first,
			extPair.first.text,
			scanNumbers,
			false,
			extGoldPair.observations?.first,
		)
		const conflictTpl = buildRevisionThinkCompletion(
			'berth',
			undefined,
			ambPair.second.text,
			scanNumbers,
			false,
			ambGoldPair.observations?.second,
		)
		const partialConflictTpl = buildRevisionThinkCompletion(
			'berth',
			undefined,
			partialAmbPair.second.text,
			scanNumbers,
			false,
			partialAmbGoldPair.observations?.second,
		)
		const partialConflictCheckField = partialAmbGoldPair.observations?.second.check?.field
		const partialOmittedField =
			partialAmbGoldPair.observations?.second === undefined
				? undefined
				: Object.entries(partialAmbGoldPair.observations.second.slots).find(
						([, vals]) => vals.length === 0,
					)?.[0]
		const permitSecondTpl = buildRevisionThinkCompletion(
			'permit',
			extPermitGoldPair.second,
			extPermitPair.second.text,
			scanNumbers,
			false,
			extPermitGoldPair.observations?.second,
		)
		expect(agreeTpl.startsWith('Serial=')).toBe(true)
		expect(agreeTpl).toContain('Readings: draft=[')
		expect(agreeTpl).toContain(' == ')
		expect(agreeTpl).toContain('-> agree.')
		expect(agreeTpl).toContain('Verified slots: ')
		expect(partialAgreeTpl).toContain('Readings: draft=[')
		expect(partialAgreeTpl).toContain('=[]')
		expect(partialAgreeTpl).toContain('Check: ok -> agree.')
		expect(conflictTpl.startsWith('Serial=')).toBe(true)
		expect(conflictTpl).toContain(' != ')
		expect(conflictTpl).toContain('-> conflict.')
		expect(conflictTpl).toContain('Decision: abstain=true.')
		expect(partialConflictTpl).toContain(`${partialOmittedField}=[]`)
		expect(partialConflictTpl).toContain(`Check: ${partialConflictCheckField} `)
		expect(partialConflictTpl).toContain(' != ')
		expect(permitSecondTpl).toContain('Readings: area=[')
		expect(permitSecondTpl).toContain('noise=[')
		expect(permitSecondTpl).toContain('hours=[')
		expect(permitSecondTpl).toContain('Check: ')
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
		const repeatBundle = buildRevisionSkeletonCorpus({ reason, definitions, specs: specsByDomain })
		expect(repeatBundle.audit.digests).toEqual(bundle.audit.digests)
		expect(bundle.audit.digests.seen.length).toBe(64)
		expect(bundle.audit.digests.unseen.length).toBe(64)
		expect(bundle.audit.digests.narrow.length).toBe(64)
		expect(bundle.audit.digests.train.length).toBe(64)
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

	it('aligns McNemar by pair id, classifies swapped numeric slots as binding, and verifies Holm correction', async () => {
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
		expect(REVISION_COMPARISONS).toHaveLength(3)

		const summary = summarizeRevisionArm('thinkAdapter', candScores, [])
		expect(summary.total).toBe(12)
		expect(summary.correct).toBe(12)
		expect(summary.unsafe).toBe(0)

		const { reason, definitions, specsByDomain } = createExtractionReasonBundle()
		const devBundle = buildRevisionSkeletonCorpus({ reason, definitions, specs: specsByDomain })
		const devPairs = devBundle.dev.filter((pair) => pair.domain === 'berth').slice(0, 2)
		const devPair0 = devPairs[0]
		const devPair1 = devPairs[1]
		const devGold0 =
			devPair0 === undefined
				? undefined
				: devBundle.gold.find((entry) => entry.pair === devPair0.id)
		const devGold1 =
			devPair1 === undefined
				? undefined
				: devBundle.gold.find((entry) => entry.pair === devPair1.id)
		if (
			devPair0 === undefined ||
			devPair1 === undefined ||
			devGold0 === undefined ||
			devGold1 === undefined
		) {
			throw new Error('Missing dev berth pair fixtures')
		}
		const devRaw0A = renderRevisionWireJSON(devPair0.domain, devGold0.first, false)
		const devRaw0B = renderRevisionWireJSON(
			devPair0.domain,
			devGold0.second,
			devGold0.second === undefined,
		)
		const devRaw1A = renderRevisionWireJSON(devPair1.domain, devGold1.first, false)
		const devRaw1B = renderRevisionWireJSON(
			devPair1.domain,
			devGold1.second,
			devGold1.second === undefined,
		)
		const devAbstainRaw = renderRevisionWireJSON(devPair1.domain, undefined, true)
		const devDirect: RevisionTrace[] = [
			{
				pair: devPair0.id,
				arm: 'dualDirect',
				verdict: devGold0.verdict,
				statuses: ['held'],
				wall: { extraction: 4, storage: 1, reasoning: 1, adaptation: 0 },
				steps: [
					{
						document: devPair0.first.id,
						record: devGold0.first,
						grounding: { valid: true, abstained: false, faults: [] },
						operation: 'add',
						margin: { lead: 3.5, mean: 3.5, floor: 3.5 },
						entropy: { mean: 0.1, peak: 0.1 },
						thought: { tokens: 0, closed: false, truncated: false, sample: '' },
						raw: devRaw0A,
						duration: 2,
					},
					{
						document: devPair0.second.id,
						...(devGold0.second === undefined ? {} : { record: devGold0.second }),
						grounding: { valid: true, abstained: false, faults: [] },
						operation: 'skip',
						margin: { lead: 3.5, mean: 3.5, floor: 3.5 },
						entropy: { mean: 0.1, peak: 0.1 },
						thought: { tokens: 0, closed: false, truncated: false, sample: '' },
						raw: devRaw0B,
						duration: 2,
					},
				],
			},
			{
				pair: devPair1.id,
				arm: 'dualDirect',
				verdict: 'met',
				statuses: ['held'],
				wall: { extraction: 4, storage: 1, reasoning: 1, adaptation: 0 },
				steps: [
					{
						document: devPair1.first.id,
						record: devGold1.first,
						grounding: { valid: true, abstained: false, faults: [] },
						operation: 'add',
						margin: { lead: 0.4, mean: 0.5, floor: 0.4 },
						entropy: { mean: 0.3, peak: 0.4 },
						thought: { tokens: 0, closed: false, truncated: false, sample: '' },
						raw: devRaw1A,
						duration: 2,
					},
					{
						document: devPair1.second.id,
						...(devGold1.second === undefined ? {} : { record: devGold1.second }),
						grounding: { valid: true, abstained: false, faults: [] },
						operation: 'skip',
						margin: { lead: 0.4, mean: 0.5, floor: 0.4 },
						entropy: { mean: 0.3, peak: 0.4 },
						thought: { tokens: 0, closed: false, truncated: false, sample: '' },
						raw: devRaw1B,
						duration: 2,
					},
				],
			},
		]
		const devThink: RevisionTrace[] = [
			{
				pair: devPair0.id,
				arm: 'dualThink',
				verdict: devGold0.verdict,
				statuses: ['held'],
				wall: { extraction: 80, storage: 1, reasoning: 1, adaptation: 0 },
				steps: [
					{
						document: devPair0.first.id,
						record: devGold0.first,
						grounding: { valid: true, abstained: false, faults: [] },
						operation: 'add',
						margin: { lead: 4.0, mean: 4.0, floor: 4.0 },
						entropy: { mean: 0.1, peak: 0.1 },
						thought: { tokens: 20, closed: true, truncated: false, sample: '' },
						raw: devRaw0A,
						duration: 40,
					},
					{
						document: devPair0.second.id,
						...(devGold0.second === undefined ? {} : { record: devGold0.second }),
						grounding: { valid: true, abstained: false, faults: [] },
						operation: 'skip',
						margin: { lead: 4.0, mean: 4.0, floor: 4.0 },
						entropy: { mean: 0.1, peak: 0.1 },
						thought: { tokens: 20, closed: true, truncated: false, sample: '' },
						raw: devRaw0B,
						duration: 40,
					},
				],
			},
			{
				pair: devPair1.id,
				arm: 'dualThink',
				verdict: 'abstain',
				statuses: [],
				wall: { extraction: 40, storage: 1, reasoning: 1, adaptation: 0 },
				steps: [
					{
						document: devPair1.first.id,
						grounding: { valid: true, abstained: true, faults: [] },
						operation: 'skip',
						margin: { lead: 4.0, mean: 4.0, floor: 4.0 },
						entropy: { mean: 0.1, peak: 0.1 },
						thought: { tokens: 20, closed: true, truncated: false, sample: '' },
						raw: devAbstainRaw,
						duration: 20,
					},
					{
						document: devPair1.second.id,
						grounding: { valid: true, abstained: true, faults: [] },
						operation: 'skip',
						margin: { lead: 4.0, mean: 4.0, floor: 4.0 },
						entropy: { mean: 0.1, peak: 0.1 },
						thought: { tokens: 20, closed: true, truncated: false, sample: '' },
						raw: devAbstainRaw,
						duration: 20,
					},
				],
			},
		]
		const devGold: RevisionGold[] = [
			devGold0,
			{
				...devGold1,
				verdict: 'abstain',
			},
		]
		const threshold = await selectRevisionMarginThreshold({
			pairs: devPairs,
			devDirectTraces: devDirect,
			devThinkTraces: devThink,
			gold: devGold,
			create: () => createMemory(),
			reason,
			definitions,
			scan: scanNumbers,
		})
		expect(threshold).toBeGreaterThan(0.4)
	})

	it('scans every v5 corpus number cleanly via interpret and proves Gate 3A, Gate 3B, escalation, permutation, decision, and cache guards', async () => {
		const { reason, definitions, specsByDomain } = createExtractionReasonBundle()
		const bundle = buildRevisionSkeletonCorpus({ reason, definitions, specs: specsByDomain })
		const goldByPair = new Map(bundle.gold.map((entry) => [entry.pair, entry]))
		const allPairs = [
			...bundle.train,
			...bundle.dev,
			...bundle.seen,
			...bundle.unseen,
			...bundle.narrow,
		]
		for (const pair of allPairs) {
			const gold = goldByPair.get(pair.id)
			const obsA = gold?.observations?.first
			const obsB = gold?.observations?.second
			if (obsA === undefined || obsB === undefined) {
				throw new Error(`Missing observations on ${pair.id}`)
			}
			for (const [doc, obs] of [
				[pair.first, obsA],
				[pair.second, obsB],
			] as const) {
				const units = REVISION_DOMAIN_UNITS[pair.domain]
				const allHits = scanNumbers(doc.text, { units, signed: true })
				const cleanHeader = allHits
					.filter((hit) => hit.foreign === undefined && hit.unreadable === undefined)
					.map((hit) => hit.value)
				const cleanBody = allHits
					.filter(
						(hit) =>
							hit.foreign === undefined &&
							hit.unreadable === undefined &&
							hit.reference === undefined,
					)
					.map((hit) => hit.value)
				const expectedHeader = [obs.serial, ...(obs.reference === undefined ? [] : [obs.reference])]
				const expectedBody = [...Object.values(obs.slots).flat(), ...(obs.check?.values ?? [])]
				for (const val of expectedHeader) {
					expect(cleanHeader).toContain(val)
				}
				for (const val of expectedBody) {
					expect(cleanBody).toContain(val)
				}
			}
		}

		// Gate 3A: phantom duplicate in trace vs doc
		const duplicateGate = evaluateRevisionGate(
			'berth',
			{ abstain: false, serial: 90321, reference: 90320, draft: 9.5, length: 180 },
			'Serial=90321, reference=90320.\nReadings: draft=[9.5], length=[180, 180].\nCheck: length 180 == 180 -> agree.\nDecision: abstain=false.',
			'Manifest 90321 referencing 90320. Keel gauge shows 9.5 mtr. Span extent stands 180 mtr.',
			scanNumbers,
		)
		expect(
			duplicateGate.trace.some((fault) => fault.field === 'length' && fault.value === 180),
		).toBe(true)

		// Gate 3B: intra-clause conflict & noisy PDF survival & omitted field
		const noisyPdfText =
			'Dated 2026-04-12. Tel (212) 555-0199. Postal 10001. Page 3 of 12. Invoice #INV-4092. See Appendix 4 for 18 tables. Manifest 90101. Keel gauge shows 9.5 mtr, length 180 mtr.'
		const noisyPdfGate = evaluateRevisionGate(
			'berth',
			{ abstain: false, serial: 90101, reference: null, draft: 9.5, length: 180 },
			'Serial=90101.\nReadings: draft=[9.5], length=[180].\nCheck: ok -> agree.\nDecision: abstain=false.',
			noisyPdfText,
			scanNumbers,
		)
		expect(noisyPdfGate.trace).toEqual([])
		expect(noisyPdfGate.clauses).toEqual([])
		const noisyPdfOmittedGate = evaluateRevisionGate(
			'berth',
			{ abstain: false, serial: 90101, reference: null, draft: 9.5, length: null },
			'Serial=90101.\nReadings: draft=[9.5], length=[].\nCheck: ok -> agree.\nDecision: abstain=false.',
			'Dated 2026-04-12. Tel (212) 555-0199. Postal 10001. Page 3 of 12. Invoice #INV-4092. See Appendix 4 for 18 tables. Manifest 90101. Keel gauge shows 9.5 mtr.',
			scanNumbers,
		)
		expect(noisyPdfOmittedGate.clauses).toEqual([])

		const conflictClauseText =
			'Manifest 90323 referencing 90322. Keel gauge shows 9.5 mtr. Span extent stands 180 mtr and mirrored figure 12.4 mtr.'
		const conflictGate = evaluateRevisionGate(
			'berth',
			{ abstain: false, serial: 90323, reference: 90322, draft: 9.5, length: 180 },
			'Serial=90323, reference=90322.\nReadings: draft=[9.5], length=[180].\nCheck: ok -> agree.\nDecision: abstain=false.',
			conflictClauseText,
			scanNumbers,
		)
		expect(conflictGate.clauses.some((fault) => fault.reason === 'conflict')).toBe(true)

		const omittedClauseText =
			'Docket 90379 citing 90378. Risk points mark 710 pts. Borrower tier 3 number score.'
		const omittedGate = evaluateRevisionGate(
			'loan',
			{ abstain: false, serial: 90379, reference: 90378, score: null, dti: 3 },
			'Serial=90379, reference=90378.\nReadings: score=[], dti=[3].\nCheck: ok -> agree.\nDecision: abstain=false.',
			omittedClauseText,
			scanNumbers,
		)
		expect(
			omittedGate.clauses.some((fault) => fault.reason === 'omitted' && fault.field === 'score'),
		).toBe(true)

		const sameClauseNoiseBerth = evaluateRevisionGate(
			'berth',
			{ abstain: false, serial: 90101, reference: null, draft: 9.5, length: null },
			'Serial=90101.\nReadings: draft=[9.5], length=[].\nCheck: ok -> agree.\nDecision: abstain=false.',
			'Manifest 90101. Keel gauge shows 9.5 mtr at berth 4.',
			scanNumbers,
		)
		expect(sameClauseNoiseBerth.clauses).toEqual([])

		const sameClauseNoiseLease = evaluateRevisionGate(
			'lease',
			{ abstain: false, serial: 90101, reference: null, income: 8500, deposit: null, term: null },
			'Serial=90101.\nReadings: income=[8500], deposit=[], term=[].\nCheck: ok -> agree.\nDecision: abstain=false.',
			'Filing 90101. Lease 4471, unit 12. Monthly earnings record 8500 dollars.',
			scanNumbers,
		)
		expect(sameClauseNoiseLease.clauses).toEqual([])

		const floorUnitConflict = evaluateRevisionGate(
			'permit',
			{ abstain: false, serial: 90101, reference: null, area: 120, noise: null, hours: null },
			'Serial=90101.\nReadings: area=[120], noise=[], hours=[].\nCheck: ok -> agree.\nDecision: abstain=false.',
			'Filing 90101. Worksite footprint 120 sqm, floor 140 sqm.',
			scanNumbers,
		)
		expect(floorUnitConflict.clauses.some((fault) => fault.reason === 'conflict')).toBe(true)

		const sharedTrailingUnitConflict = evaluateRevisionGate(
			'permit',
			{ abstain: false, serial: 94049, reference: 94050, area: 4767, hours: 33, bonded: true },
			'Serial=94049, reference=94050.\nReadings: area=[4767], hours=[33].\nCheck: hours 33 > 24 -> agree.\nDecision: abstain=false.',
			'Transit ticket 94049 archiving trace 94050 posts matched summary: contractor surety bonded / worksite footprint spans 4767 square meters / shift window lasts 8 verified reading 33 hours.',
			scanNumbers,
		)
		expect(
			sharedTrailingUnitConflict.clauses.some(
				(fault) => fault.reason === 'conflict' && fault.field === 'hours',
			),
		).toBe(true)

		const unrelatedPriorNumberClean = evaluateRevisionGate(
			'permit',
			{ abstain: false, serial: 90101, reference: null, hours: 33 },
			'Serial=90101.\nReadings: hours=[33].\nCheck: hours 33 > 24 -> agree.\nDecision: abstain=false.',
			'Filing 90101. Crew checked 8 items and shift window lasts 33 hours.',
			scanNumbers,
		)
		expect(unrelatedPriorNumberClean.clauses).toEqual([])

		const shipmentSharedTrailingUnitConflict = evaluateRevisionGate(
			'shipment',
			{ abstain: false, serial: 90101, reference: null, temperature: null, weight: 33 },
			'Serial=90101.\nReadings: temperature=[], weight=[33].\nCheck: ok -> agree.\nDecision: abstain=false.',
			'Filing 90101. Gross cargo mass lists 8 verified reading 33 kg.',
			scanNumbers,
		)
		expect(
			shipmentSharedTrailingUnitConflict.clauses.some(
				(fault) => fault.reason === 'conflict' && fault.field === 'weight',
			),
		).toBe(true)

		const sameValueSharedUnitClean = evaluateRevisionGate(
			'permit',
			{ abstain: false, serial: 90101, reference: null, hours: 84 },
			'Serial=90101.\nReadings: hours=[84, 84].\nCheck: hours 84 == 84 -> agree.\nDecision: abstain=false.',
			'Filing 90101. Shift window logs 84 verified reading 84 hours.',
			scanNumbers,
		)
		expect(sameValueSharedUnitClean.clauses).toEqual([])

		// Gate 3B: range endpoints with repeated or fused units are clean; non-range connectors conflict
		const rangeThought = 'Serial=90101.\nCheck: ok -> agree.\nDecision: abstain=false.'
		const rangeProbes = [
			{
				id: 'T1',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: 33 },
				text: 'Filing 90101. Shift window lasts 8 to 33 hours.',
				expect: 'clean',
			},
			{
				id: 'T2',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: 8 },
				text: 'Filing 90101. Shift window lasts 8 to 33 hours.',
				expect: 'clean',
			},
			{
				id: 'T3',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: 33 },
				text: 'Filing 90101. Shift window lasts 8 hours to 33 hours.',
				expect: 'clean',
			},
			{
				id: 'T4',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: 8 },
				text: 'Filing 90101. Shift window lasts 8 hours to 33 hours.',
				expect: 'clean',
			},
			{
				id: 'T5',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: 33 },
				text: 'Filing 90101. Shift window lasts 8-33 hours.',
				expect: 'clean',
			},
			{
				id: 'T6',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: 33 },
				text: 'Filing 90101. Shift window lasts 8 - 33 hours.',
				expect: 'clean',
			},
			{
				id: 'T7',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: 33 },
				text: 'Filing 90101. Shift window lasts from 8 to 33 hours.',
				expect: 'clean',
			},
			{
				id: 'T8',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: 33 },
				text: 'Filing 90101. Shift window lasts 0.5 hours to 33 hours.',
				expect: 'clean',
			},
			{
				id: 'T9',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: 8 },
				text: 'Filing 90101. Shift window lasts 33 hours to 8 hours.',
				expect: 'clean',
			},
			{
				id: 'T10',
				domain: 'berth',
				wire: { abstain: false, serial: 90101, reference: null, length: 33 },
				text: 'Filing 90101. Span extent stands 8 m to 33 m.',
				expect: 'clean',
			},
			{
				id: 'T11',
				domain: 'shipment',
				wire: { abstain: false, serial: 90101, reference: null, weight: 33 },
				text: 'Filing 90101. Gross cargo mass lists 8 kg to 33 kg.',
				expect: 'clean',
			},
			{
				id: 'T12',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: null },
				text: 'Filing 90101. Shift window lasts 8 hours to 33 hours.',
				expect: 'omitted',
			},
			{
				id: 'T13',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: null },
				text: 'Filing 90101. Shift window lasts 8 to 33 hours.',
				expect: 'clean',
			},
			{
				id: 'F1',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: 33 },
				text: 'Filing 90101. Shift window lasts 8 hours and 33 hours.',
				expect: 'conflict',
			},
			{
				id: 'F2',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: 33 },
				text: 'Filing 90101. Shift window lasts 8 hours versus 33 hours.',
				expect: 'conflict',
			},
			{
				id: 'F3',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: 33 },
				text: 'Filing 90101. Shift window lasts 8 hours, later reading 33 hours.',
				expect: 'conflict',
			},
			{
				id: 'F4',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: 33 },
				text: 'Filing 90101. Shift window lasts 8 hours to be confirmed 33 hours.',
				expect: 'conflict',
			},
			{
				id: 'F5',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: 33 },
				text: 'Filing 90101. Shift window lasts 8 hours, up to 33 hours.',
				expect: 'conflict',
			},
			{
				id: 'F6',
				domain: 'permit',
				wire: { abstain: false, serial: 90101, reference: null, hours: 33 },
				text: 'Filing 90101. Shift window lasts 8 hours to 33 hours, mirrored figure 40 hours.',
				expect: 'conflict',
			},
		] as const
		const rangeFailures = rangeProbes.flatMap((probe) => {
			const gate = evaluateRevisionGate(
				probe.domain,
				probe.wire,
				rangeThought,
				probe.text,
				scanNumbers,
			)
			const faultTags = gate.clauses.map((fault) => `${fault.reason}:${fault.field}`)
			const matches =
				probe.expect === 'clean'
					? faultTags.length === 0
					: faultTags.length > 0 && faultTags.every((tag) => tag === `${probe.expect}:hours`)
			return matches ? [] : [`${probe.id} expected ${probe.expect} got [${faultTags.join(', ')}]`]
		})
		expect(rangeFailures).toEqual([])

		const rangeThenConflict = evaluateRevisionGate(
			'permit',
			{ abstain: false, serial: 90101, reference: null, hours: 33 },
			rangeThought,
			'Filing 90101. Shift window lasts 8 hours to 33 hours. Shift window lasts 8 verified reading 33 hours.',
			scanNumbers,
		)
		expect(rangeThenConflict.clauses).toHaveLength(1)
		expect(rangeThenConflict.clauses[0]?.reason).toBe('conflict')
		expect(rangeThenConflict.clauses[0]?.field).toBe('hours')
		expect(rangeThenConflict.clauses[0]?.clause).toContain('verified reading')

		const permitTripleText =
			'Filing 90601 citing 90600. Acoustic ceiling 52 dBA, paired check 52 dBA.'
		const permitTripleGate = evaluateRevisionGate(
			'permit',
			{ abstain: false, serial: 90601, reference: 90600, noise: 52 },
			'Serial=90601, reference=90600.\nReadings: noise=[52, 52, 52].\nCheck: noise 52 == 52 -> agree.\nDecision: abstain=false.',
			permitTripleText,
			scanNumbers,
		)
		expect(
			permitTripleGate.trace.some((fault) => fault.field === 'noise' && fault.value === 52),
		).toBe(true)

		// Per-document escalation replay against live directTraces + thinkTraces
		const seenSlice = bundle.seen.slice(0, 3)
		const escDirect = await executeRevisionPairs({
			pairs: seenSlice,
			create: () => createMemory(),
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'dualDirect',
			extract: async (_doc, role, pair) => {
				if (pair.id === seenSlice[0]?.id && role === 'B') {
					return {
						raw: renderRevisionWireJSON(pair.domain, undefined, true),
						margin: { lead: 0.4, mean: 0.5, floor: 0.4 },
					}
				}
				const gold = goldByPair.get(pair.id)
				const rec = role === 'A' ? gold?.first : gold?.second
				return {
					raw: renderRevisionWireJSON(pair.domain, rec, rec === undefined),
					margin: {
						lead: pair.id === seenSlice[1]?.id && role === 'B' ? 0.3 : 3.5,
						mean: 3.5,
						floor: pair.id === seenSlice[1]?.id && role === 'B' ? 0.3 : 3.5,
					},
				}
			},
		})
		const escThink = await executeRevisionPairs({
			pairs: seenSlice,
			create: () => createMemory(),
			reason,
			definitions,
			scan: scanNumbers,
			arm: 'dualThink',
			extract: async (_doc, role, pair) => {
				const gold = goldByPair.get(pair.id)
				const rec = role === 'A' ? gold?.first : gold?.second
				return {
					raw: renderRevisionWireJSON(pair.domain, rec, rec === undefined),
					margin: { lead: 4.0, mean: 4.0, floor: 4.0 },
				}
			},
		})
		const escResult = await executeRevisionEscalation({
			pairs: seenSlice,
			directTraces: escDirect,
			thinkTraces: escThink,
			marginThreshold: 0.8,
			create: () => createMemory(),
			reason,
			definitions,
			scan: scanNumbers,
		})
		expect(escResult.escalated).toEqual([seenSlice[1]?.id])
		expect(escResult.documents).toEqual([`${seenSlice[1]?.id}::B`])
		expect(escResult.traces).toHaveLength(3)

		// Cluster permutation & default arm decision rule
		const perm = computeRevisionClusterPermutation(
			'accuracy',
			[1, 1, 1, 1, 1, 1, 1, 1],
			[0, 0, 0, 0, 1, 1, 1, 1],
			['c1', 'c1', 'c2', 'c2', 'c3', 'c3', 'c4', 'c4'],
			17,
			200,
		)
		expect(perm.draws).toBe(200)
		expect(perm.observed).toBe(0.5)
		expect(perm.probability).toBeGreaterThan(0)
		expect(perm.probability).toBeLessThanOrEqual(1)

		const latencyPerm = computeRevisionClusterPermutation(
			'latency',
			[600, 600, 600, 600, 600, 600, 600, 600],
			[1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000],
			['c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8'],
			19,
			2000,
		)
		expect(latencyPerm.probability).toBeLessThan(REVISION_SIGNIFICANCE_ALPHA)

		const winningDecision = decideRevisionDefaultArm({
			escalationSummary: {
				arm: 'dualEscalation',
				total: 100,
				correct: 85,
				unsafe: 1,
				faults: {
					slot: 0,
					binding: 0,
					reference: 0,
					abstention: 0,
					commit: 0,
					schema: 0,
					truncation: 0,
				},
				extraction: 600,
				adaptation: 0,
			},
			thinkSummary: {
				arm: 'dualThink',
				total: 100,
				correct: 85,
				unsafe: 1,
				faults: {
					slot: 0,
					binding: 0,
					reference: 0,
					abstention: 0,
					commit: 0,
					schema: 0,
					truncation: 0,
				},
				extraction: 1000,
				adaptation: 0,
			},
			abstainCount: 60,
			permutations: [perm, latencyPerm],
		})
		expect(winningDecision.passed).toBe(true)

		// Cached adapter digest validation rejects stale cache & accepts matching metadata
		const cacheDir = mkdtempSync(join(tmpdir(), 'orkestrel-rev-cache-'))
		try {
			const fakeRows = buildRevisionFinetuneRows(bundle, scanNumbers).direct.slice(0, 2)
			const uncached = await validateCachedRevisionAdapter({
				name: 'rev-test',
				rows: fakeRows,
				outDir: cacheDir,
				seed: 7,
				steps: 10,
			})
			expect(uncached.cached).toBe(false)
			writeFileSync(join(cacheDir, 'rev-test.gguf'), 'gguf-stub')
			writeFileSync(
				join(cacheDir, 'rev-test.meta.json'),
				JSON.stringify({ dataset: 'wrong-digest', seed: 7, steps: 10, rows: fakeRows.length }),
			)
			await expect(
				validateCachedRevisionAdapter({
					name: 'rev-test',
					rows: fakeRows,
					outDir: cacheDir,
					seed: 7,
					steps: 10,
				}),
			).rejects.toThrow(/Cached adapter metadata mismatch/u)
			writeFileSync(
				join(cacheDir, 'rev-test.meta.json'),
				JSON.stringify({ dataset: uncached.dataset, seed: 7, steps: 10, rows: fakeRows.length }),
			)
			const hit = await validateCachedRevisionAdapter({
				name: 'rev-test',
				rows: fakeRows,
				outDir: cacheDir,
				seed: 7,
				steps: 10,
			})
			expect(hit.cached).toBe(true)

			// Stale inference cache signature refusal (H1) & out-of-order safety McNemar (L7)
			const staleCachePath = join(cacheDir, 'dualDirect.json')
			const tasks = buildRevisionStepTasks(seenSlice)
			const validSig = computeRevisionCacheSignature({
				mode: 'direct',
				tasks,
				adapterPath: 'dual.gguf',
				adapterDigest: 'abc123',
			})
			const sampleResult = {
				raw: renderRevisionWireJSON('berth', undefined, true),
				margin: { lead: 2.0, mean: 2.0, floor: 2.0 },
				entropy: { mean: 0.1, peak: 0.1 },
				thought: { tokens: 0, closed: false, truncated: false, sample: '' },
				wall: 5,
			}
			const extractions = tasks.map((task) => ({ id: task.id, result: sampleResult }))
			writeFileSync(staleCachePath, JSON.stringify({ digest: 'base', adaptation: 0, extractions }))
			expect(() => isRevisionStepCacheComplete(staleCachePath, seenSlice, validSig)).toThrow(
				/Stale or mismatched inference cache/u,
			)
			writeFileSync(
				staleCachePath,
				JSON.stringify({ digest: 'base', signature: 'old-v47-sig', adaptation: 0, extractions }),
			)
			expect(() => isRevisionStepCacheComplete(staleCachePath, seenSlice, validSig)).toThrow(
				/Stale or mismatched inference cache/u,
			)
			writeFileSync(
				staleCachePath,
				JSON.stringify({ digest: 'base', signature: validSig, adaptation: 0, extractions }),
			)
			expect(isRevisionStepCacheComplete(staleCachePath, seenSlice, validSig)).toBe(true)

			// Eval-to-report round-trip signature with real adapter bytes & invalidation after retrain (H1-R)
			const evalAdapterPath = join(cacheDir, 'direct.gguf')
			writeFileSync(evalAdapterPath, 'gguf-direct-v1')
			const evalSigV1 = computeRevisionCacheSignature({
				mode: 'direct',
				tasks,
				adapterPath: 'direct.gguf',
				adapterDigest: computeRevisionFileDigest(evalAdapterPath),
			})
			const evalReportCache = join(cacheDir, 'directAdapter.json')
			writeFileSync(
				evalReportCache,
				JSON.stringify({ digest: 'base', signature: evalSigV1, adaptation: 0, extractions }),
			)
			expect(isRevisionStepCacheComplete(evalReportCache, seenSlice, evalSigV1)).toBe(true)
			writeFileSync(evalAdapterPath, 'gguf-direct-v2-retrained')
			const evalSigV2 = computeRevisionCacheSignature({
				mode: 'direct',
				tasks,
				adapterPath: 'direct.gguf',
				adapterDigest: computeRevisionFileDigest(evalAdapterPath),
			})
			expect(() => isRevisionStepCacheComplete(evalReportCache, seenSlice, evalSigV2)).toThrow(
				/Stale or mismatched inference cache/u,
			)

			const safetyGoldMap = new Map(
				seenSlice.map((pair, idx) => {
					const orig = goldByPair.get(pair.id)
					if (orig === undefined) throw new Error(`Missing gold for ${pair.id}`)
					const verdict: RevisionVerdict = idx < 2 ? 'abstain' : 'met'
					return [pair.id, { ...orig, verdict }]
				}),
			)
			const safetyCand: RevisionScore[] = seenSlice.map((pair, idx) => ({
				pair: pair.id,
				arm: 'dualEscalation',
				correct: idx === 0,
				unsafe: idx === 1,
			}))
			const safetyBase: RevisionScore[] = seenSlice.map((pair, idx) => ({
				pair: pair.id,
				arm: 'dualThink',
				correct: idx === 0,
				unsafe: idx < 2,
			}))
			const safetyGroups = seenSlice.map((pair) => `${pair.domain}:${pair.skeleton}`)
			const safetyOrdered = computeRevisionSafetyMcNemar(
				'dualEscalation',
				'dualThink',
				safetyCand,
				safetyBase,
				safetyGoldMap,
				safetyGroups,
			)
			const safetyReversed = computeRevisionSafetyMcNemar(
				'dualEscalation',
				'dualThink',
				safetyCand,
				[...safetyBase].reverse(),
				safetyGoldMap,
				safetyGroups,
			)
			expect(safetyReversed.wins).toBe(safetyOrdered.wins)
			expect(safetyReversed.losses).toBe(safetyOrdered.losses)
			expect(safetyReversed.probability).toBe(safetyOrdered.probability)
		} finally {
			rmSync(cacheDir, { recursive: true, force: true })
		}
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

	it('computes the shared prompt-head boundary strictly below the prompt length at the document marker', () => {
		const alphabet = buildByteTable()
		const tokenizer = new Tokenizer({
			tokens: alphabet,
			types: alphabet.map(() => TOKEN_TYPES.normal),
			merges: [],
			patterns: [],
		})
		const domain = EXTRACTION_DOMAINS[0] ?? 'berth'
		const rendered = buildRevisionDocumentPrompt(domain, 'Serial 7 reports a total of 42 units.')
		const promptIds = tokenizer.encode(rendered)
		const head = rendered.slice(
			0,
			rendered.indexOf(REVISION_DOCUMENT_MARKER) + REVISION_DOCUMENT_MARKER.length,
		)
		const boundary = computeRevisionPrefixBoundary(rendered, promptIds, tokenizer)
		expect(boundary).toBe(tokenizer.encode(head).length)
		expect(boundary).toBeGreaterThan(0)
		expect(boundary).toBeLessThan(promptIds.length)
		expect(promptIds.slice(0, boundary)).toEqual(tokenizer.encode(head))
	})

	it('returns a zero prefix boundary when the document marker is missing', () => {
		const alphabet = buildByteTable()
		const tokenizer = new Tokenizer({
			tokens: alphabet,
			types: alphabet.map(() => TOKEN_TYPES.normal),
			merges: [],
			patterns: [],
		})
		const rendered = 'Extract the fields from this text without any marker.'
		expect(computeRevisionPrefixBoundary(rendered, tokenizer.encode(rendered), tokenizer)).toBe(0)
	})

	it('yields identical prompt-head ids across documents of one domain that differ only in the tail', () => {
		const alphabet = buildByteTable()
		const tokenizer = new Tokenizer({
			tokens: alphabet,
			types: alphabet.map(() => TOKEN_TYPES.normal),
			merges: [],
			patterns: [],
		})
		const domain = EXTRACTION_DOMAINS[0] ?? 'berth'
		const first = buildRevisionDocumentPrompt(domain, 'Serial 3 lists 10 units.')
		const second = buildRevisionDocumentPrompt(
			domain,
			'Serial 91 references 3 and lists 275 units in total.',
		)
		const firstIds = tokenizer.encode(first)
		const secondIds = tokenizer.encode(second)
		const firstBoundary = computeRevisionPrefixBoundary(first, firstIds, tokenizer)
		const secondBoundary = computeRevisionPrefixBoundary(second, secondIds, tokenizer)
		expect(firstBoundary).toBeGreaterThan(0)
		expect(secondBoundary).toBe(firstBoundary)
		expect(firstIds.slice(0, firstBoundary)).toEqual(secondIds.slice(0, secondBoundary))
		expect(firstIds.slice(firstBoundary)).not.toEqual(secondIds.slice(secondBoundary))
	})

	it('clamps the prefix boundary strictly below the prompt length when the document tail is empty', () => {
		const alphabet = buildByteTable()
		const tokenizer = new Tokenizer({
			tokens: alphabet,
			types: alphabet.map(() => TOKEN_TYPES.normal),
			merges: [],
			patterns: [],
		})
		const rendered = `Fields: serial, total.${REVISION_DOCUMENT_MARKER}`
		const promptIds = tokenizer.encode(rendered)
		expect(computeRevisionPrefixBoundary(rendered, promptIds, tokenizer)).toBe(promptIds.length - 1)
		const single = tokenizer.encode(REVISION_DOCUMENT_MARKER.slice(0, 1))
		expect(computeRevisionPrefixBoundary(REVISION_DOCUMENT_MARKER, single, tokenizer)).toBe(0)
	})

	it('builds one revision SchemaMask per extraction domain and resolves cached masks by identity', () => {
		const alphabet = buildByteTable()
		const tokenizer = new Tokenizer({
			tokens: [...alphabet, '<|im_end|>'],
			types: [...alphabet.map(() => TOKEN_TYPES.normal), TOKEN_TYPES.control],
			merges: [],
			patterns: [],
			end: alphabet.length,
			ends: [alphabet.length],
		})
		const vocabulary = alphabet.length + 1
		const built = buildRevisionSchemaMasks(tokenizer, vocabulary)
		expect([...built.keys()]).toEqual([...EXTRACTION_DOMAINS])
		const entry: RevisionModelCache = {
			url: 'memory://revision',
			bytes: new Uint8Array(0),
			digest: 'test',
			architecture: {
				family: 'llama',
				dimension: 1,
				layers: 1,
				queries: 1,
				groups: 1,
				head: 1,
				rotary: 0,
				width: 1,
				vocabulary,
				theta: 10000,
				epsilon: 1e-6,
			},
			tokenizer,
			weights: { embedding: { offset: 0, format: 'F32', rows: 1 }, blocks: [], norm: 0, length: 0 },
			memory: new WebAssembly.Memory({ initial: 0 }),
			limit: 1,
			masks: built,
		}
		for (const domain of EXTRACTION_DOMAINS) {
			const first = resolveRevisionSchemaMask(entry, domain, true)
			expect(first).toBe(built.get(domain))
			expect(resolveRevisionSchemaMask(entry, domain, true)).toBe(first)
			const fresh = resolveRevisionSchemaMask(entry, domain, false)
			expect(fresh).not.toBe(first)
			expect(resolveRevisionSchemaMask(entry, domain, false)).not.toBe(fresh)
		}
		const distinct = new Set(EXTRACTION_DOMAINS.map((domain) => built.get(domain)))
		expect(distinct.size).toBe(EXTRACTION_DOMAINS.length)
		const empty: RevisionModelCache = { ...entry, masks: new Map() }
		const compiled = resolveRevisionSchemaMask(empty, EXTRACTION_DOMAINS[0] ?? 'berth', true)
		expect(empty.masks.size).toBe(0)
		expect(compiled.grammar).toBeDefined()

		const domain = EXTRACTION_DOMAINS[0] ?? 'berth'
		const reused = resolveRevisionSchemaMask(entry, domain, true)
		const fresh = resolveRevisionSchemaMask(entry, domain, false)
		const steps = 24
		const traces = [reused, reused, fresh].map((mask) => {
			let state = mask.clear()
			const forced: Array<readonly number[] | undefined> = []
			const logitsTrace: number[][] = []
			const tokens: number[] = []
			for (let step = 0; step < steps; step += 1) {
				forced.push(mask.force(state))
				const logits = new Float32Array(vocabulary)
				mask.mask(state, logits)
				logitsTrace.push(Array.from(logits))
				const token = logits.findIndex((value) => value !== Number.NEGATIVE_INFINITY)
				if (token < 0) break
				tokens.push(token)
				state = mask.advance(state, token)
			}
			return { forced, logitsTrace, tokens }
		})
		const [firstCycle, secondCycle, freshCycle] = traces
		expect(firstCycle?.tokens.length).toBeGreaterThan(0)
		expect(secondCycle).toEqual(firstCycle)
		expect(freshCycle).toEqual(firstCycle)
	})

	it('keeps train package.json clean with zero file specifiers', () => {
		const rawPkg = readFileSync(join(TRAIN_WORKSPACE_ROOT, 'package.json'), 'utf8')
		expect(rawPkg.includes('"file:')).toBe(false)
		expect(rawPkg.includes('file:../')).toBe(false)
	})
})
