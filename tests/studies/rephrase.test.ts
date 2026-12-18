import type { RephraseCandidateInput, RephraseParentSeed } from '../../studies/rephrase/index.ts'
import { describe, expect, it } from 'vitest'
import {
	computeRephraseNgramJaccard,
	isRephraseMutantAuditReport,
	isRephraseRecordOrigin,
	isRephraseTaskKind,
	isRephraseVerificationResult,
	runRephraseMutantAudit,
	splitRephraseFinQAStructure,
	summarizeRephraseBatch,
	verifyRephraseCandidate,
} from '../../studies/rephrase/index.ts'

const OPEN_PARENT: RephraseParentSeed = {
	id: 'seed-open-1',
	origin: 'symbolic',
	task: 'extraction-open',
	group: 'cluster-freight-01',
	prompt: [
		'Domain: freight_ledger',
		'Schema: rate=num, weight=num, mode=enum(idle|active), verified=bool',
		'Document:',
		'Initial filing posted rate = 14.5 while measured weight = 32.0; operating mode is active and inspection confirmed.',
		'Output JSON:',
	].join('\n'),
	completion:
		'Check: rate 14.5 14.5 same\n{"abstain":false,"rate":14.5,"weight":32,"mode":"active","verified":true}',
}

const CLOSED_PARENT: RephraseParentSeed = {
	id: 'seed-closed-1',
	origin: 'symbolic',
	task: 'extraction-closed',
	group: 'cluster-berth-01',
	domain: 'berth',
	cue: 'explicit',
	subject: { draft: 14, length: 120, cargo: 'bulk', pilot: true },
	isAbstain: false,
	distractorValue: 11,
	expectedConclusion: 'unmet',
	prompt:
		'Earlier harbor log draft was 11 meters; revised berth draft at 14 meters, vessel length: 120 meters, cargo: bulk, pilot: confirmed.',
	completion: '{"abstain":false,"draft":14,"length":120,"cargo":"bulk","pilot":true}',
}

const FINQA_PARENT: RephraseParentSeed = {
	id: 'seed-finqa-1',
	origin: 'human',
	task: 'finqa',
	group: 'ticker-ACME',
	prompt: [
		'FinQA (ACME)',
		'Revised entry: 999',
		'Metric | 2022 | 2021',
		'Operating cash flow | 665 | 491',
		'Active facilities | 65 | 60',
		'Q: What was the increase ratio of cash flow 665 to 65 facilities in 2022?',
	].join('\n'),
	completion: '{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}',
}

describe('Curated prompt-rephrase deterministic qualification (studies/rephrase)', () => {
	it('admits qualified L1 open/closed and L2 FinQA rephrases and achieves 100% mutant rejection', () => {
		const validOpen: RephraseCandidateInput = {
			parent: OPEN_PARENT,
			candidatePrompt: [
				'Domain: freight_ledger',
				'Schema: rate=num, weight=num, mode=enum(idle|active), verified=bool',
				'Document:',
				'Harbor audit telemetry: <<rate>> ->> 14.5 <> <<weight>> ->> 32.0 <> <<mode>> ->> active <> <<verified>> ->> true',
				'Output JSON:',
			].join('\n'),
			candidateCompletion: OPEN_PARENT.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-17',
		}
		const validClosed: RephraseCandidateInput = {
			parent: CLOSED_PARENT,
			candidatePrompt:
				'Preliminary draft registered 11 meters before being superseded: confirmed berth draft equals 14 meters; length reads 120 meters; cargo bulk; harbor pilot present.',
			candidateCompletion: CLOSED_PARENT.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-17',
		}
		const validFinQA: RephraseCandidateInput = {
			parent: FINQA_PARENT,
			candidatePrompt: [
				'FinQA (ACME)',
				'Revised entry: 999',
				'Metric | 2022 | 2021',
				'Operating cash flow | 665 | 491',
				'Active facilities | 65 | 60',
				'Question: Compute the increase ratio between cash flow 665 and 65 sites in 2022.',
			].join('\n'),
			candidateCompletion: FINQA_PARENT.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-17',
		}

		const resOpen = verifyRephraseCandidate(validOpen)
		const resClosed = verifyRephraseCandidate(validClosed)
		const resFinQA = verifyRephraseCandidate(validFinQA)
		expect(resOpen.ok).toBe(true)
		expect(resClosed.ok).toBe(true)
		expect(resFinQA.ok).toBe(true)
		expect(isRephraseVerificationResult(resOpen)).toBe(true)
		expect(isRephraseTaskKind('finqa')).toBe(true)
		expect(isRephraseRecordOrigin('model')).toBe(true)

		const mutants = runRephraseMutantAudit([validOpen, validClosed, validFinQA])
		expect(isRephraseMutantAuditReport(mutants)).toBe(true)
		expect(mutants.tested).toBe(6)
		expect(mutants.rejected).toBe(6)
		expect(mutants.passed).toBe(true)
		expect(mutants.escapedIds).toEqual([])
	})

	it('blocks self-poisoning, mutated completions, swapped field values, word-number injection, and FinQA table/polarity tampering', () => {
		const selfPoisoned = verifyRephraseCandidate({
			parent: { ...OPEN_PARENT, origin: 'model' },
			candidatePrompt: OPEN_PARENT.prompt.replace('Initial filing', 'Harbor docket'),
			candidateCompletion: OPEN_PARENT.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-17',
		})
		expect(selfPoisoned.ok).toBe(false)
		expect(selfPoisoned.faults).toContain('self_poisoning_parent')

		const mutatedCompletion = verifyRephraseCandidate({
			parent: OPEN_PARENT,
			candidatePrompt: OPEN_PARENT.prompt,
			candidateCompletion: '{"abstain":true,"reason":"conflict"}',
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-17',
		})
		expect(mutatedCompletion.faults).toContain('completion_mutated')

		// Closes Fable #9: swapping numeric values between two bound fields must fail even though multiset matches.
		const swappedFields = verifyRephraseCandidate({
			parent: OPEN_PARENT,
			candidatePrompt: [
				'Domain: freight_ledger',
				'Schema: rate=num, weight=num, mode=enum(idle|active), verified=bool',
				'Document:',
				'Dockside sensor log: <<rate>> ->> 32.0 <> <<weight>> ->> 14.5 <> <<mode>> ->> active <> <<verified>> ->> true',
				'Output JSON:',
			].join('\n'),
			candidateCompletion: OPEN_PARENT.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-17',
		})
		expect(swappedFields.ok).toBe(false)
		expect(swappedFields.faults).toContain('binding_integrity_mismatch')

		const wordDistractor = verifyRephraseCandidate({
			parent: CLOSED_PARENT,
			candidatePrompt:
				'Preliminary estimate noted twenty before being superseded: confirmed berth draft 14 meters, length 120 meters, cargo bulk, pilot confirmed.',
			candidateCompletion: CLOSED_PARENT.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-17',
		})
		expect(wordDistractor.ok).toBe(false)
		expect(wordDistractor.faults).toContain('word_number_multiset_mismatch')

		const mutatedTable = verifyRephraseCandidate({
			parent: FINQA_PARENT,
			candidatePrompt: FINQA_PARENT.prompt
				.replace('665 | 491', '666 | 491')
				.replace('Q: What was', 'Question: What is'),
			candidateCompletion: FINQA_PARENT.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-17',
		})
		expect(mutatedTable.ok).toBe(false)
		expect(mutatedTable.faults).toContain('table_mutated')

		const flippedPolarity = verifyRephraseCandidate({
			parent: FINQA_PARENT,
			candidatePrompt: FINQA_PARENT.prompt.replace(
				'What was the increase ratio',
				'Compute the decrease gap',
			),
			candidateCompletion: FINQA_PARENT.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-17',
		})
		expect(flippedPolarity.ok).toBe(false)
		expect(flippedPolarity.faults).toContain('finqa_direction_polarity_changed')
	})

	it('enforces near-duplicate Jaccard, fanout cap, dev overlap, and 30% model feed share summary', () => {
		const copyRejected = verifyRephraseCandidate({
			parent: FINQA_PARENT,
			candidatePrompt: FINQA_PARENT.prompt,
			candidateCompletion: FINQA_PARENT.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-17',
		})
		expect(copyRejected.faults).toContain('near_duplicate')
		expect(computeRephraseNgramJaccard('alpha beta gamma delta', 'alpha beta gamma delta')).toBe(1)

		const fanoutRejected = verifyRephraseCandidate({
			parent: FINQA_PARENT,
			candidatePrompt: FINQA_PARENT.prompt.replace(
				'What was the increase ratio',
				'Determine the increase ratio',
			),
			candidateCompletion: FINQA_PARENT.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-17',
			acceptedSiblings: ['sib-1', 'sib-2'],
		})
		expect(fanoutRejected.faults).toContain('fanout_exceeded')

		const devOverlapRejected = verifyRephraseCandidate({
			parent: OPEN_PARENT,
			candidatePrompt: [
				'Domain: freight_ledger',
				'Schema: rate=num, weight=num, mode=enum(idle|active), verified=bool',
				'Document:',
				'Exact eight word overlap string from held suite rate 14.5 weight 32.0 active confirmed.',
				'Output JSON:',
			].join('\n'),
			candidateCompletion: OPEN_PARENT.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-17',
			blockedDevTexts: ['Exact eight word overlap string from held suite benchmark.'],
		})
		expect(devOverlapRejected.faults).toContain('dev_overlap')

		const parts = splitRephraseFinQAStructure(FINQA_PARENT.prompt)
		expect(parts.tableLines).toHaveLength(3)
		expect(parts.cueLines).toEqual(['Revised entry: 999'])
		expect(parts.questionLines).toHaveLength(1)

		const summary = summarizeRephraseBatch(
			[copyRejected, { ok: true, faults: [], details: [], similarity: 0.2 }],
			10,
		)
		expect(summary.totalCandidates).toBe(2)
		expect(summary.admitted).toBe(1)
		expect(summary.rejected).toBe(1)
		expect(summary.modelShare).toBeCloseTo(1 / 11, 5)
		expect(summary.modelShareCapOk).toBe(true)
	})
})
