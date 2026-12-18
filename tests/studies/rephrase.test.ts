import type { RephraseCandidateInput, RephraseParentSeed } from '../../studies/rephrase/index.ts'
import { describe, expect, it } from 'vitest'
import {
	computeRephraseNgramJaccard,
	isRephraseFaultCode,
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

	it('rejects FinQA ratio-vs-percent, year-order, magnitude-framing, and unit-scale drift', () => {
		const ratioParent: RephraseParentSeed = {
			id: 'seed-finqa-ratio-drift',
			origin: 'human',
			task: 'finqa',
			group: 'ticker-ACME',
			prompt: [
				'FinQA (ACME)',
				'Metric | 2022 | 2021',
				'Operating cash flow | 665 | 491',
				'Active facilities | 65 | 60',
				'Q: What was the ratio of 2022 operating cash flow 665 to 65 facilities?',
				'JSON:',
			].join('\n'),
			completion: '{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}',
		}
		const ratioToPercent = verifyRephraseCandidate({
			parent: ratioParent,
			candidatePrompt: ratioParent.prompt.replace(
				'Q: What was the ratio of 2022 operating cash flow 665 to 65 facilities?',
				'Q: What percentage of 65 facilities came from 2022 operating cash flow 665?',
			),
			candidateCompletion: ratioParent.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-18',
		})
		expect(ratioToPercent.ok).toBe(false)
		expect(ratioToPercent.faults).toContain('finqa_direction_polarity_changed')

		const percentParent: RephraseParentSeed = {
			...ratioParent,
			id: 'seed-finqa-pct-drift',
			prompt: ratioParent.prompt.replace(
				'What was the ratio of 2022 operating cash flow 665 to 65 facilities?',
				'What percentage of 65 facilities is represented by 665 in 2022?',
			),
		}
		const percentToRatio = verifyRephraseCandidate({
			parent: percentParent,
			candidatePrompt: percentParent.prompt.replace(
				'What percentage of 65 facilities is represented by 665 in 2022?',
				'What was the ratio of 665 in 2022 to 65 facilities?',
			),
			candidateCompletion: percentParent.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-18',
		})
		expect(percentToRatio.ok).toBe(false)
		expect(percentToRatio.faults).toContain('finqa_direction_polarity_changed')

		const minusParent: RephraseParentSeed = {
			id: 'seed-finqa-minus-drift',
			origin: 'human',
			task: 'finqa',
			group: 'ticker-ACME',
			prompt: [
				'FinQA (ACME)',
				'Metric | 2017 | 2018',
				'Cash collateral | 54213 | 56523',
				'Q: What was the decrease in cash collateral during 2017 and 2018?',
				'JSON:',
			].join('\n'),
			completion: '{"op":"minus","operands":[56523,54213],"answer":2310,"abstain":false}',
		}
		const yearOrderPass = verifyRephraseCandidate({
			parent: minusParent,
			candidatePrompt: minusParent.prompt.replace(
				'Q: What was the decrease in cash collateral during 2017 and 2018?',
				'Q: Calculate the decrease in cash collateral from 2017 to 2018.',
			),
			candidateCompletion: minusParent.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-18',
		})
		expect(yearOrderPass.ok).toBe(true)

		const yearOrderFlipped = verifyRephraseCandidate({
			parent: minusParent,
			candidatePrompt: minusParent.prompt.replace(
				'Q: What was the decrease in cash collateral during 2017 and 2018?',
				'Q: Calculate the decrease in cash collateral from 2018 to 2017.',
			),
			candidateCompletion: minusParent.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-18',
		})
		expect(yearOrderFlipped.ok).toBe(false)
		expect(yearOrderFlipped.faults).toContain('finqa_year_order_changed')

		const addParent: RephraseParentSeed = {
			...minusParent,
			id: 'seed-finqa-add-commute',
			prompt: minusParent.prompt.replace(
				'Q: What was the decrease in cash collateral during 2017 and 2018?',
				'Q: What is total cash collateral in 2017 and 2018?',
			),
			completion: '{"op":"add","operands":[54213,56523],"answer":110736,"abstain":false}',
		}
		const addReordered = verifyRephraseCandidate({
			parent: addParent,
			candidatePrompt: addParent.prompt.replace(
				'Q: What is total cash collateral in 2017 and 2018?',
				'Q: Compute the combined cash collateral across 2018 and 2017.',
			),
			candidateCompletion: addParent.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-18',
		})
		expect(addReordered.ok).toBe(true)

		const magnitudeShifted = verifyRephraseCandidate({
			parent: minusParent,
			candidatePrompt: minusParent.prompt.replace(
				'Q: What was the decrease in cash collateral during 2017 and 2018?',
				'Q: Calculate the magnitude of the decrease in cash collateral from 2017 to 2018.',
			),
			candidateCompletion: minusParent.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-18',
		})
		expect(magnitudeShifted.ok).toBe(false)
		expect(magnitudeShifted.faults).toContain('finqa_magnitude_framing_changed')

		const unitShifted = verifyRephraseCandidate({
			parent: minusParent,
			candidatePrompt: minusParent.prompt.replace(
				'Q: What was the decrease in cash collateral during 2017 and 2018?',
				'Q: Calculate the decrease in cash collateral from 2017 to 2018 in millions.',
			),
			candidateCompletion: minusParent.completion,
			generator: 'teacher:qwen3.5-4b@base0000',
			date: '2026-12-18',
		})
		expect(unitShifted.ok).toBe(false)
		expect(unitShifted.faults).toContain('finqa_unit_scale_changed')
	})
})

const TEACHER = 'teacher:qwen3.5-4b@base0000'
const MINUS_COMPLETION = '{"op":"minus","operands":[56523,54213],"answer":2310,"abstain":false}'
const DIVIDE_COMPLETION = '{"op":"divide","operands":[665,65],"answer":10.2308,"abstain":false}'

function buildFinQAParent(
	id: string,
	completion: string,
	question: string,
	options: { readonly table?: readonly string[]; readonly extraLines?: readonly string[] } = {},
): RephraseParentSeed {
	return {
		id,
		origin: 'human',
		task: 'finqa',
		group: 'ticker-ACME',
		prompt: [
			'FinQA (ACME)',
			...(options.extraLines ?? []),
			...(options.table ?? ['Metric | 2017 | 2018', 'Cash collateral | 54213 | 56523']),
			`Q: ${question}`,
			'JSON:',
		].join('\n'),
		completion,
	}
}

function verifyQuestionRephrase(
	parent: RephraseParentSeed,
	parentQuestion: string,
	question: string,
) {
	return verifyRephraseCandidate({
		parent,
		candidatePrompt: parent.prompt.replace(`Q: ${parentQuestion}`, `Q: ${question}`),
		candidateCompletion: parent.completion,
		generator: TEACHER,
		date: '2026-12-18',
	})
}

function verifyRewrite(
	parent: RephraseParentSeed,
	edits: ReadonlyArray<readonly [string, string]>,
) {
	return verifyRephraseCandidate({
		parent,
		candidatePrompt: edits.reduce(
			(text, [target, replacement]) => text.replace(target, replacement),
			parent.prompt,
		),
		candidateCompletion: parent.completion,
		generator: TEACHER,
		date: '2026-12-18',
	})
}

describe('FinQA drift guards on prompt-rephrase qualification (studies/rephrase)', () => {
	const RATIO_QUESTION = 'What was the ratio of 2022 operating cash flow 665 to 65 facilities?'
	const RATIO_TABLE = [
		'Metric | 2022 | 2021',
		'Operating cash flow | 665 | 491',
		'Active facilities | 65 | 60',
	]

	it.each([
		{
			label: 'a ratio reworded with the % symbol',
			from: RATIO_QUESTION,
			to: 'What % of 65 facilities is 665 operating cash flow in 2022?',
		},
		{
			label: 'a ratio reworded as a percentage',
			from: RATIO_QUESTION,
			to: 'What percentage of 65 facilities is 665 operating cash flow in 2022?',
		},
		{
			label: 'a ratio reworded as a percent',
			from: RATIO_QUESTION,
			to: 'What percent of 65 facilities is 665 operating cash flow in 2022?',
		},
		{
			label: 'a ratio reworded as a proportion',
			from: RATIO_QUESTION,
			to: 'What proportion of 65 facilities is 665 operating cash flow in 2022?',
		},
		{
			label: 'a ratio reworded as a share',
			from: RATIO_QUESTION,
			to: 'What share of 65 facilities is 665 operating cash flow in 2022?',
		},
		{
			label: 'a ratio reworded as a fraction',
			from: RATIO_QUESTION,
			to: 'What fraction of 65 facilities is 665 operating cash flow in 2022?',
		},
		{
			label: 'a percentage reworded as times',
			from: 'What percentage of 65 facilities is 665 operating cash flow in 2022?',
			to: 'How many times 65 facilities is 665 operating cash flow in 2022?',
		},
		{
			label: 'a percent reworded as a multiple',
			from: 'What percent of 65 facilities is 665 operating cash flow in 2022?',
			to: 'What multiple of 65 facilities is 665 operating cash flow in 2022?',
		},
		{
			label: 'a % symbol reworded as a ratio',
			from: 'What % of 65 facilities is 665 operating cash flow in 2022?',
			to: RATIO_QUESTION,
		},
	])('rejects $label', ({ from, to }) => {
		const parent = buildFinQAParent('seed-scale-framing', DIVIDE_COMPLETION, from, {
			table: RATIO_TABLE,
		})
		const result = verifyQuestionRephrase(parent, from, to)
		expect(result.ok).toBe(false)
		expect(result.faults).toContain('finqa_direction_polarity_changed')
	})

	it.each([
		{
			label: 'an increase reworded as a decrease',
			from: 'What was the increase in cash collateral in 2018?',
			to: 'What was the decrease in cash collateral in 2018?',
		},
		{
			label: 'a decline reworded as growth',
			from: 'What was the decline in cash collateral in 2018?',
			to: 'What was the growth in cash collateral in 2018?',
		},
		{
			label: 'an inflected rise reworded as an inflected fall',
			from: 'How much did cash collateral rises in 2018?',
			to: 'How much did cash collateral falls in 2018?',
		},
		{
			label: 'a grew reworded as shrank',
			from: 'How much cash collateral grew in 2018?',
			to: 'How much cash collateral shrank in 2018?',
		},
		{
			label: 'a direction word dropped entirely',
			from: 'What was the increase in cash collateral in 2018?',
			to: 'What was the movement in cash collateral in 2018?',
		},
	])('rejects $label', ({ from, to }) => {
		const parent = buildFinQAParent('seed-direction', MINUS_COMPLETION, from)
		const result = verifyQuestionRephrase(parent, from, to)
		expect(result.ok).toBe(false)
		expect(result.faults).toContain('finqa_direction_polarity_changed')
	})

	it('admits an increase reworded with another upward word', () => {
		const from = 'What was the increase in cash collateral in 2018?'
		const parent = buildFinQAParent('seed-direction-synonym', MINUS_COMPLETION, from)
		const result = verifyQuestionRephrase(
			parent,
			from,
			'By how much did cash collateral grow in 2018?',
		)
		expect(result.faults).not.toContain('finqa_direction_polarity_changed')
	})

	it.each([
		{
			label: 'a thousands insertion',
			from: 'What was the change in cash collateral in 2018?',
			to: 'What was the change in cash collateral in 2018, in thousands?',
		},
		{
			label: 'a millions insertion',
			from: 'What was the change in cash collateral in 2018?',
			to: 'What was the change in cash collateral in 2018, in millions?',
		},
		{
			label: 'a billions insertion',
			from: 'What was the change in cash collateral in 2018?',
			to: 'What was the change in cash collateral in 2018, in billions?',
		},
		{
			label: 'an abbreviated mm insertion',
			from: 'What was the change in cash collateral in 2018?',
			to: 'What was the change in cash collateral in 2018, in $mm?',
		},
		{
			label: 'a millions removal',
			from: 'What was the change in cash collateral in 2018, in millions?',
			to: 'What was the change in cash collateral in 2018?',
		},
		{
			label: 'a millions to thousands swap',
			from: 'What was the change in cash collateral in 2018, in millions?',
			to: 'What was the change in cash collateral in 2018, in thousands?',
		},
		{
			label: 'a thousands to billions swap',
			from: 'What was the change in cash collateral in 2018, in thousands?',
			to: 'What was the change in cash collateral in 2018, in billions?',
		},
		{
			label: 'a billions to millions swap',
			from: 'What was the change in cash collateral in 2018, in billions?',
			to: 'What was the change in cash collateral in 2018, in millions?',
		},
	])('rejects $label', ({ from, to }) => {
		const parent = buildFinQAParent('seed-unit-scale', MINUS_COMPLETION, from)
		const result = verifyQuestionRephrase(parent, from, to)
		expect(result.ok).toBe(false)
		expect(result.faults).toContain('finqa_unit_scale_changed')
	})

	it('admits a millions mention kept in the rephrased question', () => {
		const from = 'What was the change in cash collateral in 2018, in millions?'
		const parent = buildFinQAParent('seed-unit-kept', MINUS_COMPLETION, from)
		const result = verifyQuestionRephrase(
			parent,
			from,
			'Compute the shift in cash collateral during 2018 expressed in millions.',
		)
		expect(result.faults).not.toContain('finqa_unit_scale_changed')
	})

	it.each([
		{ op: 'minus', completion: MINUS_COMPLETION },
		{
			op: 'subtract',
			completion: '{"op":"subtract","operands":[56523,54213],"answer":2310,"abstain":false}',
		},
		{
			op: 'divide',
			completion: '{"op":"divide","operands":[56523,54213],"answer":1.0426,"abstain":false}',
		},
		{ op: 'exp', completion: '{"op":"exp","operands":[56523,54213],"answer":0,"abstain":false}' },
	])('rejects a year-order swap on the order-sensitive $op operator', ({ completion }) => {
		const from = 'What was the decrease in cash collateral during 2017 and 2018?'
		const parent = buildFinQAParent('seed-year-order', completion, from)
		const result = verifyQuestionRephrase(
			parent,
			from,
			'Calculate the decrease in cash collateral from 2018 to 2017.',
		)
		expect(result.ok).toBe(false)
		expect(result.faults).toContain('finqa_year_order_changed')
	})

	it.each([
		{
			op: 'add',
			completion: '{"op":"add","operands":[54213,56523],"answer":110736,"abstain":false}',
		},
		{
			op: 'sum',
			completion: '{"op":"sum","operands":[54213,56523],"answer":110736,"abstain":false}',
		},
		{
			op: 'average',
			completion: '{"op":"average","operands":[54213,56523],"answer":55368,"abstain":false}',
		},
		{
			op: 'multiply',
			completion: '{"op":"multiply","operands":[54213,56523],"answer":3064281399,"abstain":false}',
		},
	])('admits a year-order swap on the commutative $op operator', ({ completion }) => {
		const from = 'What is the combined cash collateral in 2017 and 2018?'
		const parent = buildFinQAParent('seed-year-commute', completion, from)
		const result = verifyQuestionRephrase(
			parent,
			from,
			'Compute the overall cash collateral across 2018 and 2017.',
		)
		expect(result.faults).not.toContain('finqa_year_order_changed')
		expect(result.ok).toBe(true)
	})

	it('leaves a single-year question unaffected by the year-order guard', () => {
		const from = 'What was the decrease in cash collateral during 2018?'
		const parent = buildFinQAParent('seed-single-year', MINUS_COMPLETION, from)
		const result = verifyQuestionRephrase(
			parent,
			from,
			'Calculate the decrease in cash collateral for 2018.',
		)
		expect(result.faults).not.toContain('finqa_year_order_changed')
		expect(result.ok).toBe(true)
	})

	it('rejects a repeated-year reorder and admits the unchanged repeated-year sequence', () => {
		const from =
			'What was the decrease in cash collateral from 2017 to 2018, against the 2017 baseline?'
		const parent = buildFinQAParent('seed-repeated-year', MINUS_COMPLETION, from)
		const swapped = verifyQuestionRephrase(
			parent,
			from,
			'Calculate the decrease in cash collateral from 2018 to 2017, against the 2017 baseline.',
		)
		expect(swapped.faults).toContain('finqa_year_order_changed')
		const kept = verifyQuestionRephrase(
			parent,
			from,
			'Compute the decrease in cash collateral between 2017 and 2018, versus the 2017 baseline.',
		)
		expect(kept.faults).not.toContain('finqa_year_order_changed')
		expect(kept.ok).toBe(true)
	})

	it('rejects an FY-prefixed year-order swap', () => {
		const from = 'What was the decrease in cash collateral from FY2017 to FY2018?'
		const parent = buildFinQAParent('seed-fy-year-order', MINUS_COMPLETION, from)
		const result = verifyQuestionRephrase(
			parent,
			from,
			'Calculate the decrease in cash collateral from FY2018 to FY2017.',
		)
		expect(result.faults).toContain('finqa_year_order_changed')
	})

	it.each([
		{
			label: 'an absolute insertion',
			from: 'What was the decrease in cash collateral during 2017 and 2018?',
			to: 'What was the absolute decrease in cash collateral during 2017 and 2018?',
		},
		{
			label: 'a magnitude insertion',
			from: 'What was the decrease in cash collateral during 2017 and 2018?',
			to: 'What was the magnitude of the decrease in cash collateral during 2017 and 2018?',
		},
		{
			label: 'a magnitude removal',
			from: 'What was the magnitude of the decrease in cash collateral during 2017 and 2018?',
			to: 'What was the decrease in cash collateral during 2017 and 2018?',
		},
		{
			label: 'an absolute removal',
			from: 'What was the absolute decrease in cash collateral during 2017 and 2018?',
			to: 'What was the decrease in cash collateral during 2017 and 2018?',
		},
	])('rejects $label', ({ from, to }) => {
		const parent = buildFinQAParent('seed-magnitude', MINUS_COMPLETION, from)
		const result = verifyQuestionRephrase(parent, from, to)
		expect(result.ok).toBe(false)
		expect(result.faults).toContain('finqa_magnitude_framing_changed')
	})

	it('rejects a candidate that drops the question line', () => {
		const from = 'What was the decrease in cash collateral during 2017 and 2018?'
		const parent = buildFinQAParent('seed-question-missing', MINUS_COMPLETION, from)
		const result = verifyRephraseCandidate({
			parent,
			candidatePrompt: parent.prompt.replace(
				`Q: ${from}`,
				'Compute the decrease in cash collateral during 2017 and 2018.',
			),
			candidateCompletion: parent.completion,
			generator: TEACHER,
			date: '2026-12-18',
		})
		expect(result.ok).toBe(false)
		expect(result.faults).toContain('finqa_question_missing')
	})

	it('rejects narrative rewording that changes a number or unit scale', () => {
		const prose =
			'Cash collateral was reported at 54213 million for fiscal 2017 and 56523 million for fiscal 2018 in the filing.'
		const from = 'What was the decrease in cash collateral during 2017 and 2018?'
		const parent = buildFinQAParent('seed-prose', MINUS_COMPLETION, from, { extraLines: [prose] })
		const newQuestion = 'Q: Calculate the decrease in cash collateral from 2017 to 2018.'
		const numberChanged = verifyRewrite(parent, [
			[
				prose,
				'The filing reported cash collateral of 54213 million for fiscal 2017 and 56532 million for fiscal 2018.',
			],
			[`Q: ${from}`, newQuestion],
		])
		expect(numberChanged.faults).toContain('finqa_prose_mutated')
		const scaleChanged = verifyRewrite(parent, [
			[
				prose,
				'The filing reported cash collateral of 54213 thousand for fiscal 2017 and 56523 thousand for fiscal 2018.',
			],
			[`Q: ${from}`, newQuestion],
		])
		expect(scaleChanged.faults).toContain('finqa_prose_mutated')
		const reworded = verifyRewrite(parent, [
			[
				prose,
				'The filing reported cash collateral of 54213 million for fiscal 2017 and 56523 million for fiscal 2018.',
			],
			[`Q: ${from}`, newQuestion],
		])
		expect(reworded.faults).not.toContain('finqa_prose_mutated')
		expect(reworded.ok).toBe(true)
	})
})

describe('FinQA external cue-line partitioning and missing-cue parents (studies/rephrase)', () => {
	const MEMO_CUE = 'Revised memo reports adjusted figure of 999.'
	const FILING_CUE = 'Subsequent filing note cites figure of 888.'
	const QUESTION = 'What was the decrease in cash collateral during 2017 and 2018?'
	const MISSING_COMPLETION = '{"abstain":true,"reason":"missing"}'

	it('partitions unmarked memo and filing cue lines into cueLines', () => {
		const parent = buildFinQAParent('seed-cue-partition', MINUS_COMPLETION, QUESTION, {
			extraLines: [MEMO_CUE, FILING_CUE],
		})
		const parts = splitRephraseFinQAStructure(parent.prompt)
		expect(parts.cueLines).toEqual([MEMO_CUE, FILING_CUE])
		expect(parts.proseLines).toEqual(['FinQA (ACME)', 'JSON:'])
		expect(parts.tableLines).toHaveLength(2)
		expect(parts.questionLines).toEqual([`Q: ${QUESTION}`])
	})

	it.each([
		{
			label: 'a changed memo figure',
			from: MEMO_CUE,
			to: 'Revised memo reports adjusted figure of 998.',
		},
		{
			label: 'a changed filing figure',
			from: FILING_CUE,
			to: 'Subsequent filing note cites figure of 887.',
		},
		{
			label: 'a memo cue reworded as narrative',
			from: MEMO_CUE,
			to: 'A revised memo reports an adjusted figure of 999.',
		},
		{ label: 'a dropped filing cue', from: FILING_CUE, to: 'JSON-NOTE' },
	])('rejects $label', ({ from, to }) => {
		const parent = buildFinQAParent('seed-cue-mutated', MINUS_COMPLETION, QUESTION, {
			extraLines: [MEMO_CUE, FILING_CUE],
		})
		const result = verifyRephraseCandidate({
			parent,
			candidatePrompt: parent.prompt
				.replace(from, to)
				.replace(
					`Q: ${QUESTION}`,
					'Q: Calculate the decrease in cash collateral from 2017 to 2018.',
				),
			candidateCompletion: parent.completion,
			generator: TEACHER,
			date: '2026-12-18',
		})
		expect(result.ok).toBe(false)
		expect(result.faults).toContain('cue_line_mutated')
	})

	it('admits a clean question rephrase beside intact memo and filing cue lines', () => {
		const parent = buildFinQAParent('seed-cue-clean', MINUS_COMPLETION, QUESTION, {
			extraLines: [MEMO_CUE, FILING_CUE],
		})
		const result = verifyQuestionRephrase(
			parent,
			QUESTION,
			'Calculate the decrease in cash collateral from 2017 to 2018.',
		)
		expect(result.faults).not.toContain('cue_line_mutated')
		expect(result.ok).toBe(true)
	})

	it('admits a question rephrase on a source-missing-cue abstain parent and rejects a mutated cue line', () => {
		const parent = buildFinQAParent('seed-missing-cue', MISSING_COMPLETION, QUESTION, {
			extraLines: [MEMO_CUE],
		})
		const clean = verifyQuestionRephrase(
			parent,
			QUESTION,
			'Calculate the decrease in cash collateral from 2017 to 2018.',
		)
		expect(clean.faults).toEqual([])
		expect(clean.ok).toBe(true)
		const mutated = verifyRephraseCandidate({
			parent,
			candidatePrompt: parent.prompt
				.replace(MEMO_CUE, 'Revised memo reports adjusted figure of 1999.')
				.replace(
					`Q: ${QUESTION}`,
					'Q: Calculate the decrease in cash collateral from 2017 to 2018.',
				),
			candidateCompletion: parent.completion,
			generator: TEACHER,
			date: '2026-12-18',
		})
		expect(mutated.ok).toBe(false)
		expect(mutated.faults).toContain('cue_line_mutated')
	})

	it('passes the mutant audit on order-sensitive minus and divide FinQA parents', () => {
		const minusParent = buildFinQAParent('seed-audit-minus', MINUS_COMPLETION, QUESTION, {
			extraLines: [MEMO_CUE],
		})
		const divideQuestion = 'What was the ratio of 2022 operating cash flow 665 to 65 facilities?'
		const divideParent = buildFinQAParent('seed-audit-divide', DIVIDE_COMPLETION, divideQuestion, {
			table: [
				'Metric | 2022 | 2021',
				'Operating cash flow | 665 | 491',
				'Active facilities | 65 | 60',
			],
		})
		const minusCandidate: RephraseCandidateInput = {
			parent: minusParent,
			candidatePrompt: minusParent.prompt.replace(
				`Q: ${QUESTION}`,
				'Q: Calculate the decrease in cash collateral from 2017 to 2018.',
			),
			candidateCompletion: minusParent.completion,
			generator: TEACHER,
			date: '2026-12-18',
		}
		const divideCandidate: RephraseCandidateInput = {
			parent: divideParent,
			candidatePrompt: divideParent.prompt.replace(
				`Q: ${divideQuestion}`,
				'Q: Compute the ratio between 665 operating cash flow in 2022 and 65 facilities.',
			),
			candidateCompletion: divideParent.completion,
			generator: TEACHER,
			date: '2026-12-18',
		}
		expect(verifyRephraseCandidate(minusCandidate).ok).toBe(true)
		expect(verifyRephraseCandidate(divideCandidate).ok).toBe(true)
		const audit = runRephraseMutantAudit([minusCandidate, divideCandidate])
		expect(audit.tested).toBe(4)
		expect(audit.rejected).toBe(4)
		expect(audit.passed).toBe(true)
		expect(audit.escapedIds).toEqual([])
	})

	it('rejects verification results naming unknown fault codes', () => {
		const known = {
			ok: false,
			faults: ['finqa_year_order_changed', 'finqa_prose_mutated', 'finqa_table_row_target_changed'],
			details: ['x'],
			similarity: 0.1,
		}
		const unknown = { ok: false, faults: ['finqa_parse_failed'], details: ['x'], similarity: 0.1 }
		expect(isRephraseFaultCode('finqa_table_row_target_changed')).toBe(true)
		expect(isRephraseFaultCode('finqa_parse_failed')).toBe(false)
		expect(isRephraseVerificationResult(known)).toBe(true)
		expect(isRephraseVerificationResult(unknown)).toBe(false)
		expect(isRephraseVerificationResult({ ...known, faults: [7] })).toBe(false)
	})
})

describe('FinQA portion framing and table-row target guards (studies/rephrase)', () => {
	const PROVISION_TABLE = [
		'Metric | 2018 | 2017',
		'Non-consumer credit losses | 786 | 620',
		'Total provision | 3827 | 3100',
	]
	const PROVISION_COMPLETION =
		'{"op":"divide","operands":[786,3827],"answer":0.2054,"abstain":false}'

	it.each([
		{
			label: 'an amount question reworded with portion',
			from: 'How much of the provision was for non-consumer credit losses in 2018?',
			to: 'What portion of the provision was allocated to non-consumer credit losses in 2018?',
		},
		{
			label: 'a portion question reworded as an amount',
			from: 'What portion of the provision was for non-consumer credit losses in 2018?',
			to: 'Determine the amount of the provision for non-consumer credit losses in 2018.',
		},
		{
			label: 'a ratio question reworded with portions',
			from: 'What was the ratio of non-consumer credit losses to total provision in 2018?',
			to: 'What portions of total provision came from non-consumer credit losses in 2018?',
		},
	])('rejects $label', ({ from, to }) => {
		const parent = buildFinQAParent('seed-portion-drift', PROVISION_COMPLETION, from, {
			table: PROVISION_TABLE,
		})
		const result = verifyQuestionRephrase(parent, from, to)
		expect(result.ok).toBe(false)
		expect(result.faults).toContain('finqa_direction_polarity_changed')
	})

	it('admits a portion question reworded as a percentage', () => {
		const from = 'What portion of the total provision was for non-consumer credit losses in 2018?'
		const parent = buildFinQAParent('seed-portion-pct', PROVISION_COMPLETION, from, {
			table: PROVISION_TABLE,
		})
		const result = verifyQuestionRephrase(
			parent,
			from,
			'What percentage of the total provision came from non-consumer credit losses during 2018?',
		)
		expect(result.faults).not.toContain('finqa_direction_polarity_changed')
		expect(result.ok).toBe(true)
	})

	it.each([
		{
			label: 'a row swap from accounts receivable net to cash equivalents',
			table: [
				'Metric | 2018 | 2017',
				'cash cash equivalents and short-term investments | 900 | 850',
				'accounts receivable net | 310 | 280',
				'inventory | 190 | 175',
			],
			completion: '{"op":"min","operands":[310,280],"answer":280,"abstain":false}',
			from: 'What was the lowest amount of accounts receivable net across the periods?',
			to: 'Compute the lowest figure for cash cash equivalents and short-term investments across the periods.',
		},
		{
			label: 'a row swap from andes sbu to us sbu',
			table: [
				'Segment | 2017 | 2016',
				'us sbu | 420 | 400',
				'andes sbu | 180 | 165',
				'total revenue | 600 | 565',
			],
			completion: '{"op":"divide","operands":[180,600],"answer":0.3,"abstain":false}',
			from: 'What percentage was andes sbu of total revenue in 2017?',
			to: 'Determine the percentage that US SBU accounted for of total revenue in 2017.',
		},
		{
			label:
				'a slash-delimited row swap from electronics and safety to electrical/electronic architecture',
			table: [
				'Segment | 2017',
				'electrical/electronic architecture | 90',
				'electronics and safety | 30',
				'total sites | 120',
			],
			completion: '{"op":"divide","operands":[30,120],"answer":0.25,"abstain":false}',
			from: 'What is the percentage of electronics and safety sites among all sites?',
			to: 'Calculate the percentage share of electrical/electronic architecture sites relative to all sites.',
		},
		{
			label: 'an antonym row swap from unconsolidated to consolidated',
			table: [
				'Category | units',
				'consolidated | 100595',
				'unconsolidated | 269',
				'total | 100864',
			],
			completion: '{"op":"divide","operands":[269,100864],"answer":0.0027,"abstain":false}',
			from: 'What percentage of total units came from unconsolidated holdings?',
			to: 'Calculate the percentage of total units coming from consolidated holdings.',
		},
		{
			label: 'an unmentioned multi-word entity row injection',
			table: [
				'( in millions ) | costbasis | fairvalue',
				'bm&fbovespa s.a . | $ 262.9 | $ 690.6',
				'bolsa mexicana de valores s.a.b . de c.v . | 17.3 | 29.3',
			],
			completion: '{"op":"minus","operands":[29.3,17.3],"answer":12,"abstain":false}',
			from: 'What is the unrealized pre-tax gain for bolsa mexicana de valores?',
			to: 'Determine the unrealized pre-tax gain for BM&FBOVESPA S.A.',
		},
	])('rejects $label', ({ table, completion, from, to }) => {
		const parent = buildFinQAParent('seed-row-swap', completion, from, { table })
		const result = verifyQuestionRephrase(parent, from, to)
		expect(result.ok).toBe(false)
		expect(result.faults).toContain('finqa_table_row_target_changed')
	})

	it.each([
		{
			label: 'a divide numerator and denominator row-order inversion',
			op: 'divide',
			completion: '{"op":"divide","operands":[120,40],"answer":3,"abstain":false}',
			from: 'In 2018 what was the ratio of rental expense to programming license expense?',
			to: 'Compute the 2018 ratio of programming license expense to rental expense.',
		},
		{
			label: 'a minus minuend and subtrahend row-order inversion',
			op: 'minus',
			completion: '{"op":"minus","operands":[120,40],"answer":80,"abstain":false}',
			from: 'In 2018 what was the gap between rental expense and programming license expense?',
			to: 'Calculate the 2018 gap between programming license expense and rental expense.',
		},
		{
			label: 'a subtract row-order inversion',
			op: 'subtract',
			completion: '{"op":"subtract","operands":[120,40],"answer":80,"abstain":false}',
			from: 'In 2018 what was the gap between rental expense and programming license expense?',
			to: 'Calculate the 2018 gap between programming license expense and rental expense.',
		},
	])('rejects $label', ({ completion, from, to }) => {
		const table = [
			'Metric | 2018 | 2017',
			'rental expense | 120 | 110',
			'programming license expense | 40 | 35',
		]
		const parent = buildFinQAParent('seed-row-order', completion, from, { table })
		const result = verifyQuestionRephrase(parent, from, to)
		expect(result.ok).toBe(false)
		expect(result.faults).toContain('finqa_table_row_target_changed')
	})

	it('rejects a row-order inversion when a shorter row label is a subphrase of a longer row label', () => {
		const table = [
			'Metric | 2018',
			'revenue | 500',
			'total revenue | 800',
			'operating income | 200',
		]
		const from = 'In 2018 what was the ratio of operating income to total revenue?'
		const parent = buildFinQAParent(
			'seed-row-order-maximal',
			'{"op":"divide","operands":[200,800],"answer":0.25,"abstain":false}',
			from,
			{ table },
		)
		const result = verifyQuestionRephrase(
			parent,
			from,
			'Compute the 2018 ratio of total revenue to operating income.',
		)
		expect(result.ok).toBe(false)
		expect(result.faults).toContain('finqa_table_row_target_changed')
	})

	it.each([
		{
			label: 'a row-order reorder on commutative add',
			table: [
				'Metric | 2018 | 2017',
				'rental expense | 120 | 110',
				'programming license expense | 40 | 35',
			],
			completion: '{"op":"add","operands":[120,40],"answer":160,"abstain":false}',
			from: 'In 2018 what was the combined rental expense and programming license expense?',
			to: 'Compute combined programming license expense plus rental expense during 2018.',
		},
		{
			label: 'a pluralized table row label and preserved row order',
			table: [
				'Metric | 2018 | 2017',
				'operating profit [a] | 761 | 390',
				'net sales | 8890 | 7690',
			],
			completion: '{"op":"divide","operands":[761,8890],"answer":0.0856,"abstain":false}',
			from: 'In 2018 what was the ratio of operating profit to net sales?',
			to: 'Compute the 2018 ratio of operating profits against net sales.',
		},
		{
			label: 'a hyphenated rewording from unconsolidated to non-consolidated',
			table: [
				'Category | units',
				'consolidated | 100595',
				'unconsolidated | 269',
				'total | 100864',
			],
			completion: '{"op":"divide","operands":[269,100864],"answer":0.0027,"abstain":false}',
			from: 'What percentage of total units came from unconsolidated holdings?',
			to: 'Compute the share of total units attributable to non-consolidated holdings.',
		},
		{
			label: 'a word containing a short row label as an internal substring',
			table: ['Metric | 2018 | 2017', 'rent | 50 | 45', 'operating income | 200 | 180'],
			completion: '{"op":"minus","operands":[200,180],"answer":20,"abstain":false}',
			from: 'What was the change in operating income between 2017 and 2018?',
			to: 'Compute the current shift in operating income from 2017 to 2018.',
		},
	])('admits $label', ({ table, completion, from, to }) => {
		const parent = buildFinQAParent('seed-row-admit', completion, from, { table })
		const result = verifyQuestionRephrase(parent, from, to)
		expect(result.faults).not.toContain('finqa_table_row_target_changed')
		expect(result.ok).toBe(true)
	})
})
