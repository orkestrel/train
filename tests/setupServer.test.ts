import { isConversationSnapshot } from '@orkestrel/agent'
import { isInferError } from '@orkestrel/infer'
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
	TLA_CASES,
} from './setupServer.js'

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
			group: 'valid',
			groups: 'sufficient',
			leak: 'intact',
			labels: 'covered',
		})
		const combined = collectProvenanceMatrixCases()
		const diverged = cloneProvenanceCaseWithObserved(validCase, 'outcome', 'ARGUMENT')

		expect(typeof engine.validate).toBe('function')
		expect(typeof engine.reason).toBe('function')
		expect(validCase.observed.outcome).toBe('admitted')
		expect(diverged.observed.outcome).toBe('ARGUMENT')
		expect(foldCase.observed.outcome).toBe('admitted')
		expect(combined.length).toBe(92)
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
			format: 'header',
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
				{ from: 'absent', event: 'save', identifier: 'valid', signal: 'active' },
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
		expect(isInferError(new Error('plain'))).toBe(false)

		const bijectionCase = await runAdapterBijectionMatrixCase({
			family: 'grouped',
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
		expect(TLA_CASES).toHaveLength(5)
	})
})
