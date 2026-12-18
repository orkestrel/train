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

	it('catches boolean polarity mutants on closed extraction without cue/subject and supports question-only FinQA rephrases', () => {
		const closedHeaderlessSeed: RephraseParentSeed = {
			id: 'seed-closed-no-cue',
			origin: 'symbolic',
			task: 'extraction-closed',
			group: 'domain-berth',
			domain: 'berth',
			isAbstain: false,
			prompt: [
				'Mode: Anchor (berth)',
				'Keys: length,pilot,cargo,draft',
				'Rec 860180/860181',
				'Filed Vessel length: 78 meters',
				'Filed Cargo class: hazard',
				'Filed Vessel draft: 59 meters',
				'Filed Harbor pilot: absent',
				'Return JSON:',
			].join('\n'),
			completion:
				'{"abstain":false,"domain":"berth","draft":59,"length":78,"cargo":"hazard","pilot":false}',
		}
		const closedCandidate: RephraseCandidateInput = {
			parent: closedHeaderlessSeed,
			candidatePrompt: [
				'Mode: Anchor (berth)',
				'Keys: length,pilot,cargo,draft',
				'Inspection entry 860180/860181:',
				'Recorded ship length: 78 meters; cargo category: hazard; ship draft: 59 meters; harbor pilot: no',
				'Return JSON:',
			].join('\n'),
			candidateCompletion: closedHeaderlessSeed.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-18',
		}
		expect(verifyRephraseCandidate(closedCandidate).ok).toBe(true)

		const polarityMutatedClosed = verifyRephraseCandidate({
			...closedCandidate,
			candidatePrompt: closedCandidate.candidatePrompt.replace(
				'harbor pilot: no',
				'harbor pilot: yes',
			),
		})
		expect(polarityMutatedClosed.ok).toBe(false)
		expect(polarityMutatedClosed.faults).toContain('binding_integrity_mismatch')

		const longProseFinQA: RephraseParentSeed = {
			id: 'seed-finqa-qonly',
			origin: 'human',
			task: 'finqa',
			group: 'ticker-ACME',
			prompt: [
				'FinQA (ACME)',
				'During fiscal 2022 the consolidated company expanded distribution capacity across regional warehouses while maintaining strict working capital discipline and inventory controls.',
				'Metric | 2022 | 2021',
				'Operating cash flow | 665 | 491',
				'Active facilities | 65 | 60',
				'Q: What is the ratio of 2022 operating cash flow 665 to 65 active facilities?',
				'JSON:',
			].join('\n'),
			completion: '{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}',
		}
		const qOnlyCandidate: RephraseCandidateInput = {
			parent: longProseFinQA,
			candidatePrompt: [
				'FinQA (ACME)',
				'During fiscal 2022 the consolidated company expanded distribution capacity across regional warehouses while maintaining strict working capital discipline and inventory controls.',
				'Metric | 2022 | 2021',
				'Operating cash flow | 665 | 491',
				'Active facilities | 65 | 60',
				'Q: Divide the 2022 cash flow figure of 665 per 65 operating sites for ACME.',
				'JSON:',
			].join('\n'),
			candidateCompletion: longProseFinQA.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-18',
		}
		expect(verifyRephraseCandidate(qOnlyCandidate).ok).toBe(true)
		const abstainParent: RephraseParentSeed = {
			id: 'seed-closed-abstain',
			origin: 'symbolic',
			task: 'extraction-closed',
			group: 'domain-shipment',
			domain: 'shipment',
			isAbstain: true,
			prompt: [
				'Mode: Extract (shipment)',
				'Keys: zone,weight,temperature,seal',
				'Rec 660092/660093',
				'Tamper seal: present',
				'Container temperature: 98 celsius',
				'Gross weight: 42 kilograms',
				'Destination zone: restricted',
				'---',
				'Rec 660094/660095',
				'Destination zone: restricted',
				'Tamper seal: present',
				'Gross weight: 42 kilograms',
				'Container temperature: 98 celsius',
				'Alt Container temperature: 117 celsius',
				'JSON:',
			].join('\n'),
			completion: '{"abstain":true,"reason":"conflict"}',
		}
		const abstainCandidate: RephraseCandidateInput = {
			parent: abstainParent,
			candidatePrompt: [
				'Mode: Extract (shipment)',
				'Keys: zone,weight,temperature,seal',
				'Entry 660092/660093: tamper seal confirmed; temperature 98 celsius; gross weight 42 kilograms; destination zone restricted.',
				'---',
				'Entry 660094/660095: destination zone restricted; tamper seal verified; weight 42 kilograms; temperature 98 celsius vs 117 celsius.',
				'JSON:',
			].join('\n'),
			candidateCompletion: abstainParent.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-18',
		}
		expect(verifyRephraseCandidate(abstainCandidate).ok).toBe(true)

		const mutantAudit = runRephraseMutantAudit([closedCandidate, qOnlyCandidate, abstainCandidate])
		expect(mutantAudit.tested).toBe(6)
		expect(mutantAudit.rejected).toBe(6)
		expect(mutantAudit.passed).toBe(true)

		// Regression: prefixed alphanumeric IDs (R660529) + qualifier+bool phrases ('Confirmed collateral: no')
		// must both fail 100% under mutant audit, while body paraphrases dropping the bool label are rejected.
		const loanParent: RephraseParentSeed = {
			id: 'seed-loan-regression',
			origin: 'symbolic',
			task: 'extraction-closed',
			group: 'domain-loan',
			domain: 'loan',
			isAbstain: false,
			prompt: [
				'Mode: Anchor (loan)',
				'Keys: score,years,collateral,ratio',
				'Rec 860024/860025',
				'Verified collateral: absent',
				'Operating years: 40 years',
				'Credit score: 77 points',
				'Debt ratio: 96 percent',
				'JSON:',
			].join('\n'),
			completion:
				'{"abstain":false,"domain":"loan","score":77,"ratio":96,"years":40,"collateral":false}',
		}
		const loanCandidate: RephraseCandidateInput = {
			parent: loanParent,
			candidatePrompt: [
				'Mode: Anchor (loan)',
				'Keys: score,years,collateral,ratio',
				'R860024 entry 860024/860025 | Confirmed collateral: no; Operational duration: 40 years; Credit score: 77 points; Debt proportion: 96 percent',
				'JSON:',
			].join('\n'),
			candidateCompletion: loanParent.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-18',
		}
		expect(verifyRephraseCandidate(loanCandidate).ok).toBe(true)
		const loanMutants = runRephraseMutantAudit([loanCandidate])
		expect(loanMutants.passed).toBe(true)

		const droppedBoolLabel = verifyRephraseCandidate({
			...loanCandidate,
			candidatePrompt: loanCandidate.candidatePrompt.replace(
				'Confirmed collateral: no',
				'Surety status: missing',
			),
		})
		expect(droppedBoolLabel.ok).toBe(false)
		expect(droppedBoolLabel.faults).toContain('binding_integrity_mismatch')
	})
})
