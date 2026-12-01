import { isConversationSnapshot } from '@orkestrel/agent'
import { parseMatrix } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	buildPairedReasonRecords,
	buildSampleSnapshot,
	cloneProvenanceCaseWithObserved,
	cloneProvenanceMatrixWithConflict,
	cloneProvenanceMatrixWithoutRow,
	cloneProvenanceMatrixWithWhy,
	collectProvenanceMatrixCases,
	createProvenanceReasonEngine,
	runGroupFoldAdmissionCase,
	runProvenanceAdmissionCase,
} from './setupServer.js'

const SAMPLE_MATRIX = parseMatrix(
	'sample',
	[
		'# Sample',
		'',
		'How sample provenance rows clone.',
		'',
		'## Reading',
		'',
		'- One row is one rule.',
		'',
		'## Axes',
		'',
		'| column | part      | from         |',
		'| ------ | --------- | ------------ |',
		'| marker | condition | source label |',
		'| outcome | outcome  | admission    |',
		'',
		'## Rows',
		'',
		'| id       | marker | outcome  | why             | state | today |',
		'| -------- | ------ | -------- | --------------- | ----- | ----- |',
		'| sample-1 | local  | admitted | Local is clean. | holds |       |',
	].join('\n'),
)

describe('setupServer', () => {
	it('builds a valid multi-turn conversation snapshot and paired reason records', () => {
		const snapshot = buildSampleSnapshot('conv-test-1')
		const [first, second] = buildPairedReasonRecords()

		expect(isConversationSnapshot(snapshot)).toBe(true)
		expect(snapshot.id).toBe('conv-test-1')
		expect(snapshot.messages.filter((message) => message.role === 'assistant')).toHaveLength(2)
		expect(first.verdict).toBe('admit')
		expect(second.verdict).toBe('refuse')
		expect(first.state.slice(0, 24)).toBe(second.state.slice(0, 24))
		expect(first.state).not.toBe(second.state)
	})

	it('creates a real reason engine and collects distinct provenance and fold matrix cases', () => {
		const engine = createProvenanceReasonEngine()
		const validCase = runProvenanceAdmissionCase({
			fields: 'complete',
			marker: 'local',
			snapshot: 'valid',
		})
		const foldCase = runGroupFoldAdmissionCase({
			rowGroup: 'valid',
			groupCount: 'sufficient',
			leak: 'intact',
			labelFold: 'covered',
		})
		const combined = collectProvenanceMatrixCases()

		expect(typeof engine.validate).toBe('function')
		expect(typeof engine.reason).toBe('function')
		expect(validCase.observed.outcome).toBe('admitted')
		expect(foldCase.observed.outcome).toBe('admitted')
		expect(combined.length).toBe(92)
	})

	it('clones matrices and cases immutably for planted negative controls', () => {
		const withoutRow = cloneProvenanceMatrixWithoutRow(SAMPLE_MATRIX, 'sample-1')
		const withConflict = cloneProvenanceMatrixWithConflict(
			SAMPLE_MATRIX,
			'sample-1',
			'sample-2',
			'outcome',
			'ARGUMENT',
		)
		const withWhy = cloneProvenanceMatrixWithWhy(SAMPLE_MATRIX, 'sample-1', 'Updated rationale.')
		const sampleCase = runProvenanceAdmissionCase({
			fields: 'complete',
			marker: 'local',
			snapshot: 'valid',
		})
		const diverged = cloneProvenanceCaseWithObserved(sampleCase, 'outcome', 'ARGUMENT')

		expect(withoutRow.rows).toHaveLength(0)
		expect(SAMPLE_MATRIX.rows).toHaveLength(1)
		expect(withConflict.rows).toHaveLength(2)
		expect(withConflict.rows[1]?.outcomes[0]).toEqual({ key: 'outcome', value: 'ARGUMENT' })
		expect(withWhy.rows[0]?.why).toBe('Updated rationale.')
		expect(SAMPLE_MATRIX.rows[0]?.why).toBe('Local is clean.')
		expect(diverged.observed.outcome).toBe('ARGUMENT')
		expect(sampleCase.observed.outcome).toBe('admitted')
	})
})
