import { isConversationSnapshot } from '@orkestrel/agent'
import { isLearnError } from '@orkestrel/learn'
import { parseMatrix } from '@orkestrel/test'
import { createScratch } from '@orkestrel/test/server'
import { isCheckpoint } from '@src/core'
import { createFileCheckpointStore } from '@src/server'
import { describe, expect, it } from 'vitest'
import {
	buildSampleCheckpoint,
	cloneProvenanceCaseWithObserved,
	collectCheckpointStoreMatrixCases,
	runCheckpointStoreMatrixCase,
} from './setup.js'
import {
	buildCheckpointStoreGuards,
	buildCorruptCheckpointBytes,
	buildPairedReasonRecords,
	buildSampleSnapshot,
	cloneProvenanceMatrixWithConflict,
	cloneProvenanceMatrixWithoutRow,
	cloneProvenanceMatrixWithWhy,
	collectAdapterFormatMatrixCases,
	collectCheckpointCodecMatrixCases,
	collectProvenanceMatrixCases,
	createProvenanceReasonEngine,
	runAdapterBijectionMatrixCase,
	runAdapterMergeMatrixCase,
	runCheckpointAdamSchedule,
	runCheckpointCodecMatrixCase,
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

	it('builds sample checkpoints, corrupt GGUF variants, matrix cases, store guards, and Adam schedules', async () => {
		const adapter = buildSampleCheckpoint({ mode: 'adapter', fold: 2, step: 1, seed: 9 })
		const section = buildSampleCheckpoint({ mode: 'section', step: 0, seed: 9 })
		expect(isCheckpoint(adapter)).toBe(true)
		expect(isCheckpoint(section)).toBe(true)
		expect(adapter.fold).toBe(2)
		expect(Object.hasOwn(section, 'fold')).toBe(false)

		const badBytes = buildCorruptCheckpointBytes({
			mode: 'adapter',
			fold: 'omitted',
			format: 'badHeader',
		})
		expect(badBytes.subarray(0, 4)).toStrictEqual(Uint8Array.of(0x42, 0x41, 0x44, 0x00))

		const codecCase = await runCheckpointCodecMatrixCase({
			mode: 'adapter',
			fold: 'present',
			format: 'valid',
			binding: 'matched',
		})
		const codecCases = await collectCheckpointCodecMatrixCases()
		expect(codecCase.observed.outcome).toBe('admitted')
		expect(codecCases).toHaveLength(108)
		expect(buildCheckpointStoreGuards()).toHaveLength(20)

		const scratch = createScratch()
		try {
			const storeCase = await runCheckpointStoreMatrixCase(
				'file',
				() => ({
					store: createFileCheckpointStore({ directory: scratch.path }),
					cleanup: () => undefined,
				}),
				{ from: 'absent', event: 'save', idState: 'valid', signal: 'active' },
			)
			expect(storeCase.observed).toStrictEqual({ to: 'stored', outcome: 'saved' })
			const storeCases = await collectCheckpointStoreMatrixCases('file', () => {
				const nested = createScratch()
				return {
					store: createFileCheckpointStore({ directory: nested.path }),
					cleanup: () => nested.destroy(),
				}
			})
			expect(storeCases).toHaveLength(120)
		} finally {
			scratch.destroy()
		}

		const advanced = runCheckpointAdamSchedule({ initial: adapter, steps: 4, rate: 0.01 })
		expect(advanced.step).toBe(5)
		expect(isCheckpoint(advanced)).toBe(true)
		expect(isLearnError(new Error('plain'))).toBe(false)

		const bijectionCase = await runAdapterBijectionMatrixCase({
			family: 'qwen35Grouped',
			prefix: 'alias',
			option: 'standard',
		})
		const mergeCase = await runAdapterMergeMatrixCase({
			format: 'gguf',
			scale: 'active',
			binding: 'matched',
			signal: 'active',
		})
		const formatCases = await collectAdapterFormatMatrixCases()
		expect(bijectionCase.observed.outcome).toBe('permuted')
		expect(mergeCase.observed.outcome).toBe('merged')
		expect(formatCases).toHaveLength(46)
	})
})
