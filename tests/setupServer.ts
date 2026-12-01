import type { ConversationSnapshot } from '@orkestrel/agent'
import type { Matrix, MatrixCase, MatrixReasonEngine, MatrixValue } from '@orkestrel/test'
import type { RowProvenance, TrainerSettings } from '@src/core'
import { createConversation } from '@orkestrel/agent'
import { isLearnError } from '@orkestrel/learn'
import {
	createAtom,
	createLogicalDefinition,
	createLogicalReasoner,
	createRule,
} from '@orkestrel/reason'
import { captureError, filterMatrixDistinct, requireValue } from '@orkestrel/test'
import {
	admitRows,
	assignFolds,
	checkFolds,
	collectConversationRows,
	inferRowLabels,
	inferStrata,
	resolveTrainerSettings,
} from '@src/core'
import { CHOICE_QUESTION, createTableBackbone } from './setup.js'

/** Resolves the directory holding Markdown decision matrices for `@orkestrel/train`. */
export const PROVENANCE_MATRIX_DIRECTORY = new URL('./fixtures/matrices', import.meta.url)

/** Lists every surface modeled in `tests/fixtures/matrices/provenance.md`. */
export const PROVENANCE_SURFACES: readonly string[] = Object.freeze(['provenance', 'fold'])

/** Lists every `fields` condition value modeled in the provenance matrix. */
export const PROVENANCE_FIELD_STATES: readonly string[] = Object.freeze([
	'complete',
	'missing',
	'blank',
])

/** Lists every `marker` condition value modeled in the provenance matrix. */
export const PROVENANCE_MARKERS: readonly string[] = Object.freeze([
	'local',
	'anthropic',
	'openai',
	'google',
	'xai',
	'claude',
	'gpt-',
	'gemini',
	'grok',
	'chatgpt',
])

/** Lists every `snapshot` condition value modeled in the provenance matrix. */
export const PROVENANCE_SNAPSHOT_STATES: readonly string[] = Object.freeze(['valid', 'invalid'])

/** Lists every `rowGroup` condition value modeled in the provenance matrix. */
export const PROVENANCE_ROW_GROUPS: readonly string[] = Object.freeze([
	'absent',
	'valid',
	'empty',
	'nonstring',
])

/** Lists every `groupCount` condition value modeled in the provenance matrix. */
export const PROVENANCE_GROUP_COUNTS: readonly string[] = Object.freeze([
	'sufficient',
	'insufficient',
])

/** Lists every `leak` condition value modeled in the provenance matrix. */
export const PROVENANCE_LEAK_STATES: readonly string[] = Object.freeze(['intact', 'leaked'])

/** Lists every `labelFold` condition value modeled in the provenance matrix. */
export const PROVENANCE_LABEL_FOLDS: readonly string[] = Object.freeze(['covered', 'gap'])

/** Maps domain concepts in `why` prose to the condition columns that must ground them. */
export const PROVENANCE_SPOKEN_RULES: ReadonlyArray<
	readonly [pattern: RegExp, fields: readonly string[]]
> = Object.freeze([
	[/\bmissing\b|\bblank\b|\bcomplete\b/iu, ['fields']],
	[
		/\bhosted\b|\bmarker\b|\blocal\b|\banthropic\b|\bopenai\b|\bgoogle\b|\bxai\b|\bclaude\b|gpt-|\bgemini\b|\bgrok\b|\bchatgpt\b/iu,
		['marker'],
	],
	[/\bsnapshot\b|\bsnapshots\b/iu, ['snapshot']],
	[/\bungrouped\b|\bvalidly grouped\b|\bempty\b|\bnon-string\b/iu, ['rowGroup']],
	[/\bdistinct groups\b|\binsufficient\b|\bsufficient\b/iu, ['groupCount']],
	[/\bleak\b|\bspans multiple\b|\bintact\b/iu, ['leak']],
	[/\bhead label\b|\bfold gap\b|\bcovered labels\b/iu, ['labelFold']],
])

/** Holds a clean local provenance record admitted by `checkRowProvenance`. */
export const LOCAL_ROW_PROVENANCE: RowProvenance = Object.freeze({
	source: 'local-reason-berth',
	licence: 'MIT',
	generator: 'orkestrel-reason-local',
	date: '2026-11-30',
	digest: 'a'.repeat(64),
})

/** Holds a simple Jinja chat template used by conversation-row harness proofs. */
export const CONVERSATION_PROMPT_TEMPLATE =
	'{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}'

/** Creates a real `@orkestrel/reason` logical reasoner compatible with `scanMatrixReason`. */
export function createProvenanceReasonEngine(): MatrixReasonEngine {
	return createLogicalReasoner()
}

/** Builds a valid two-turn `@orkestrel/agent` conversation snapshot with the given identifier. */
export function buildSampleSnapshot(id = 'conv-berth-1'): ConversationSnapshot {
	const conversation = createConversation({ id })
	conversation.add({ role: 'user', content: 'Berth A cleared and cargo verified.' })
	conversation.add({ role: 'assistant', content: 'admit' })
	conversation.add({ role: 'user', content: 'Berth A overdue by 4 hours.' })
	conversation.add({ role: 'assistant', content: 'refuse' })
	return conversation.snapshot()
}

/**
 * Builds a pair of `@orkestrel/reason`-verified berth records sharing an identical leading prefix
 * and diverging at one decision-bearing field for causal prefix tracing.
 */
export function buildPairedReasonRecords(): readonly [
	first: { readonly state: string; readonly verdict: 'admit' | 'refuse' },
	second: { readonly state: string; readonly verdict: 'admit' | 'refuse' },
] {
	const reasoner = createLogicalReasoner()
	const definition = createLogicalDefinition('berth', 'Berth admission', [
		createRule(
			'berth-admit',
			[
				createAtom('vessel', 'equals', 'cargo'),
				createAtom('clearance', 'equals', 'valid'),
				createAtom('draft', 'to', 12),
			],
			createAtom('admit', 'equals', true),
		),
	])
	const firstSubject = { vessel: 'cargo', clearance: 'valid', draft: 10 }
	const secondSubject = { vessel: 'cargo', clearance: 'expired', draft: 10 }
	const firstResult = reasoner.reason(firstSubject, definition)
	const secondResult = reasoner.reason(secondSubject, definition)
	const firstVerdict =
		firstResult.reasoning === 'logical' && firstResult.conclusion === 'met' ? 'admit' : 'refuse'
	const secondVerdict =
		secondResult.reasoning === 'logical' && secondResult.conclusion === 'met' ? 'admit' : 'refuse'
	return [
		{
			state: `vessel=${firstSubject.vessel}; clearance=${firstSubject.clearance}; draft=${firstSubject.draft}`,
			verdict: firstVerdict,
		},
		{
			state: `vessel=${secondSubject.vessel}; clearance=${secondSubject.clearance}; draft=${secondSubject.draft}`,
			verdict: secondVerdict,
		},
	]
}

/** Runs one real provenance-admission combination through `collectConversationRows`. */
export function runProvenanceAdmissionCase(options: {
	readonly fields: 'complete' | 'missing' | 'blank'
	readonly marker: string
	readonly snapshot: 'valid' | 'invalid'
}): MatrixCase {
	const generator =
		options.marker === 'local' ? LOCAL_ROW_PROVENANCE.generator : `model-${options.marker}-v1`
	const provenance =
		options.fields === 'complete'
			? { ...LOCAL_ROW_PROVENANCE, generator }
			: options.fields === 'blank'
				? { ...LOCAL_ROW_PROVENANCE, generator, licence: '   ' }
				: {
						source: LOCAL_ROW_PROVENANCE.source,
						generator,
						date: LOCAL_ROW_PROVENANCE.date,
						digest: LOCAL_ROW_PROVENANCE.digest,
					}
	const validSnapshot = buildSampleSnapshot('conv-matrix-1')
	const snapshots: readonly unknown[] =
		options.snapshot === 'valid' ? [validSnapshot] : [{ id: '', messages: 'invalid' }]
	const error = captureError(() =>
		Reflect.apply(collectConversationRows, undefined, [
			snapshots,
			{ template: CONVERSATION_PROMPT_TEMPLATE, provenance },
		]),
	)
	const outcome = error === undefined ? 'admitted' : isLearnError(error) ? error.code : 'unexpected'
	return {
		label: `provenance/${options.fields}/${options.marker}/${options.snapshot}`,
		subject: {
			surface: 'provenance',
			fields: options.fields,
			marker: options.marker,
			snapshot: options.snapshot,
		},
		observed: { outcome },
	}
}

/** Runs one real group-fold admission combination through `admitRows`, `assignFolds`, and `checkFolds`. */
export function runGroupFoldAdmissionCase(options: {
	readonly rowGroup: 'absent' | 'valid' | 'empty' | 'nonstring'
	readonly groupCount: 'sufficient' | 'insufficient'
	readonly leak: 'intact' | 'leaked'
	readonly labelFold: 'covered' | 'gap'
}): MatrixCase {
	const backbone = createTableBackbone([['a', Float32Array.of(1, 2)]], { layers: 2, limit: 32 })
	const settings: TrainerSettings = resolveTrainerSettings({
		backbone,
		depth: 1,
		question: CHOICE_QUESTION,
		folds: 3,
	})
	const baseLabels = ['alpha', 'alpha', 'alpha', 'beta', 'beta', 'beta', 'gamma', 'gamma', 'gamma']
	const baseGroups = ['g0', 'g1', 'g2', 'g0', 'g1', 'g2', 'g0', 'g1', 'g2']
	const rawRows: readonly unknown[] = baseLabels.map((label, index) => {
		const state = `row-${index}`
		if (options.rowGroup === 'absent') return { state, label }
		if (options.rowGroup === 'empty') return { state, label, group: index === 0 ? '' : 'g0' }
		if (options.rowGroup === 'nonstring') return { state, label, group: index === 0 ? 7 : 'g0' }
		const group =
			options.groupCount === 'insufficient'
				? index % 2 === 0
					? 'g0'
					: 'g1'
				: (baseGroups[index] ?? 'g0')
		return { state, label, group }
	})
	const error = captureError(() => {
		const admitted = admitRows(rawRows)
		const labels = inferRowLabels(admitted, settings)
		const strata = inferStrata(admitted)
		const groups =
			options.rowGroup === 'absent'
				? options.groupCount === 'insufficient'
					? admitted.map((_, index) => (index % 2 === 0 ? 'g0' : 'g1'))
					: options.leak === 'leaked'
						? admitted.map((_, index) => baseGroups[index])
						: undefined
				: admitted.map((row) => row.group)
		const assigned = assignFolds(strata, settings.folds, 7, groups)
		const checkedAssignment =
			options.leak === 'leaked' && options.labelFold === 'gap'
				? [0, 1, 2, 1, 1, 2, 0, 1, 2]
				: options.leak === 'leaked'
					? [0, 1, 2, 1, 0, 2, 0, 1, 2]
					: options.labelFold === 'gap'
						? [0, 1, 2, 0, 1, 1, 0, 1, 2]
						: assigned
		const checkedGroups =
			options.leak === 'leaked'
				? (groups ?? admitted.map((_, index) => baseGroups[index]))
				: options.labelFold === 'gap'
					? undefined
					: groups
		checkFolds(checkedAssignment, labels, settings, checkedGroups)
	})
	const outcome = error === undefined ? 'admitted' : isLearnError(error) ? error.code : 'unexpected'
	return {
		label: `fold/${options.rowGroup}/${options.groupCount}/${options.leak}/${options.labelFold}`,
		subject: {
			surface: 'fold',
			rowGroup: options.rowGroup,
			groupCount: options.groupCount,
			leak: options.leak,
			labelFold: options.labelFold,
		},
		observed: { outcome },
	}
}

/** Collects deduplicated `MatrixCase` records across both provenance and group-fold surfaces. */
export function collectProvenanceMatrixCases(): readonly MatrixCase[] {
	const provenanceCases = PROVENANCE_FIELD_STATES.flatMap((fields) =>
		PROVENANCE_MARKERS.flatMap((marker) =>
			PROVENANCE_SNAPSHOT_STATES.map((snapshot) =>
				runProvenanceAdmissionCase({
					fields: fields === 'complete' || fields === 'missing' ? fields : 'blank',
					marker,
					snapshot: snapshot === 'valid' ? 'valid' : 'invalid',
				}),
			),
		),
	)
	const foldCases = PROVENANCE_ROW_GROUPS.flatMap((rowGroup) =>
		PROVENANCE_GROUP_COUNTS.flatMap((groupCount) =>
			PROVENANCE_LEAK_STATES.flatMap((leak) =>
				PROVENANCE_LABEL_FOLDS.map((labelFold) =>
					runGroupFoldAdmissionCase({
						rowGroup:
							rowGroup === 'absent' || rowGroup === 'valid' || rowGroup === 'empty'
								? rowGroup
								: 'nonstring',
						groupCount: groupCount === 'sufficient' ? 'sufficient' : 'insufficient',
						leak: leak === 'intact' ? 'intact' : 'leaked',
						labelFold: labelFold === 'covered' ? 'covered' : 'gap',
					}),
				),
			),
		),
	)
	return filterMatrixDistinct([...provenanceCases, ...foldCases])
}

/** Clones a matrix with the named row removed for planted negative-control testing. */
export function cloneProvenanceMatrixWithoutRow(matrix: Matrix, id: string): Matrix {
	return {
		...matrix,
		rows: matrix.rows.filter((row) => row.id !== id),
	}
}

/** Clones a matrix with a duplicate row carrying a conflicting outcome for negative-control testing. */
export function cloneProvenanceMatrixWithConflict(
	matrix: Matrix,
	sourceId: string,
	duplicateId: string,
	key: string,
	value: MatrixValue,
): Matrix {
	const source = requireValue(
		matrix.rows.find((row) => row.id === sourceId),
		`Missing matrix row: ${sourceId}`,
	)
	const conflicting = {
		...source,
		id: duplicateId,
		outcomes: source.outcomes.map((outcome) => (outcome.key === key ? { key, value } : outcome)),
	}
	return {
		...matrix,
		rows: [...matrix.rows, conflicting],
	}
}

/** Clones a `MatrixCase` with one observed outcome overwritten for negative-control testing. */
export function cloneProvenanceCaseWithObserved(
	entry: MatrixCase,
	key: string,
	value: MatrixValue,
): MatrixCase {
	return {
		...entry,
		observed: { ...entry.observed, [key]: value },
	}
}

/** Clones a matrix with one row's `why` prose rewritten for ungrounded-prose negative controls. */
export function cloneProvenanceMatrixWithWhy(matrix: Matrix, id: string, why: string): Matrix {
	return {
		...matrix,
		rows: matrix.rows.map((row) => (row.id === id ? { ...row, why } : row)),
	}
}
