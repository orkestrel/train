import type { ConversationSnapshot } from '@orkestrel/agent'
import type { Architecture, GGUFValue } from '@orkestrel/learn'
import type {
	Matrix,
	MatrixCase,
	MatrixReasonEngine,
	MatrixSubject,
	MatrixValue,
} from '@orkestrel/test'
import type {
	Checkpoint,
	CheckpointMode,
	CheckpointStoreInterface,
	CheckpointTarget,
	RowProvenance,
	SafetensorsWriteEntry,
	TrainerSettings,
} from '@src/core'
import { createConversation } from '@orkestrel/agent'
import {
	alignOffset,
	buildGGUF,
	computeTensorBytes,
	GGUF_ALIGNMENT,
	isLearnError,
	MemorySource,
	readGGUFHeader,
	readSafetensors,
} from '@orkestrel/learn'
import {
	createAtom,
	createLogicalDefinition,
	createLogicalReasoner,
	createRule,
} from '@orkestrel/reason'
import {
	captureError,
	captureProduction,
	filterMatrixDistinct,
	requireValue,
} from '@orkestrel/test'
import {
	admitRows,
	assignFolds,
	buildAdapterGGUF,
	buildCheckpointGGUF,
	buildSafetensors,
	CHECKPOINT_KEYS,
	CHECKPOINT_MODES,
	CHECKPOINT_VERSION,
	checkFolds,
	collectConversationRows,
	ggufToPEFT,
	inferRowLabels,
	inferStrata,
	mergeGGUF,
	mergeSafetensors,
	PEFT_LAYERS_PREFIX,
	PEFT_QWEN35_PREFIX,
	peftToGGUF,
	readCheckpointGGUF,
	resolveTrainerSettings,
	stepCheckpointAdam,
	stepRandom,
} from '@src/core'
import {
	buildSampleAdapter,
	buildSampleSafetensorsBase,
	buildTinyBase,
	CHOICE_QUESTION,
	collectAsyncBytes,
	createTableBackbone,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
	TINY_QWEN35_EQUAL_ARCHITECTURE,
} from './setup.js'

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

/** Lists every surface modeled in `tests/fixtures/matrices/checkpoint.md`. */
export const CHECKPOINT_MATRIX_SURFACES: readonly string[] = Object.freeze(['codec', 'store'])

/** Lists every `mode` condition value modeled in the checkpoint matrix. */
export const CHECKPOINT_MATRIX_MODES: readonly CheckpointMode[] = CHECKPOINT_MODES

/** Lists every `fold` condition value modeled in the checkpoint matrix. */
export const CHECKPOINT_MATRIX_FOLDS: ReadonlyArray<'present' | 'omitted'> = Object.freeze([
	'present',
	'omitted',
])

/** Lists every `format` condition value modeled in the checkpoint matrix. */
export const CHECKPOINT_MATRIX_FORMATS: readonly string[] = Object.freeze([
	'valid',
	'badHeader',
	'badType',
	'badVersion',
	'missingMoment',
	'badDtype',
	'shapeMismatch',
	'badCounter',
	'nonFinite',
])

/** Lists every `binding` condition value modeled in the checkpoint matrix. */
export const CHECKPOINT_MATRIX_BINDINGS: ReadonlyArray<'matched' | 'wrongBase' | 'wrongDataset'> =
	Object.freeze(['matched', 'wrongBase', 'wrongDataset'])

/** Lists every `backend` condition value modeled in the checkpoint matrix. */
export const CHECKPOINT_MATRIX_BACKENDS: ReadonlyArray<'file' | 'indexeddb'> = Object.freeze([
	'file',
	'indexeddb',
])

/** Lists every `from` and `to` store presence state modeled in the checkpoint matrix. */
export const CHECKPOINT_MATRIX_PRESENCES: ReadonlyArray<'absent' | 'stored'> = Object.freeze([
	'absent',
	'stored',
])

/** Lists every store `event` modeled in the checkpoint matrix. */
export const CHECKPOINT_MATRIX_EVENTS: ReadonlyArray<
	'save' | 'load' | 'has' | 'list' | 'remove' | 'clear'
> = Object.freeze(['save', 'load', 'has', 'list', 'remove', 'clear'])

/** Lists every `idState` condition value modeled in the checkpoint matrix. */
export const CHECKPOINT_MATRIX_ID_STATES: ReadonlyArray<
	'valid' | 'empty' | 'traversal' | 'slash' | 'unsafe'
> = Object.freeze(['valid', 'empty', 'traversal', 'slash', 'unsafe'])

/** Lists every `signal` condition value modeled in the checkpoint matrix. */
export const CHECKPOINT_MATRIX_SIGNALS: ReadonlyArray<'active' | 'aborted'> = Object.freeze([
	'active',
	'aborted',
])

/** Maps checkpoint matrix `why` prose concepts to the condition columns that must ground them. */
export const CHECKPOINT_SPOKEN_RULES: ReadonlyArray<
	readonly [pattern: RegExp, fields: readonly string[]]
> = Object.freeze([
	[/\badapter\b|\bsection\b/iu, ['mode']],
	[/\bfold\b/iu, ['fold']],
	[
		/\bmalformed GGUF\b|\bgeneral type\b|\bversion\b|\bmoment\b|\bF32\b|\bshape\b|\bcounters\b|\bnon-finite\b/iu,
		['format'],
	],
	[/\bwrong base\b|\bwrong dataset\b|\bmismatches expected\b|\bbindings match\b/iu, ['binding']],
	[/\babort signal\b/iu, ['signal']],
	[/\bempty\b|\btraversal\b|\bslash\b|\bunsafe\b|\bvalid identifier\b/iu, ['idState']],
	[/\babsent entry\b|\bstored entry\b|\babsent checkpoint\b/iu, ['from']],
	[
		/\bsaves\b|\bloading\b|\bloads\b|\bchecking presence\b|\bremoves\b|\blists\b|\bclears\b/iu,
		['event'],
	],
])

/** Builds a valid sample training checkpoint for adapter or section mode with optional fold. */
export function buildSampleCheckpoint(
	options: {
		readonly mode?: CheckpointMode
		readonly fold?: number
		readonly step?: number
		readonly seed?: number
	} = {},
): Checkpoint {
	const mode = options.mode ?? 'adapter'
	const step = options.step ?? 0
	const seed = options.seed ?? 17
	const targetNames =
		mode === 'adapter'
			? ['blk.0.attn_q.lora_a', 'blk.0.attn_q.lora_b']
			: ['blk.1.ffn_gate.weight', 'blk.1.ffn_down.weight']
	const targets: readonly CheckpointTarget[] = targetNames.map((name, targetIndex) => {
		const rows = 2
		const columns = 3
		const length = rows * columns
		return {
			name,
			rows,
			columns,
			parameters: Float32Array.from({ length }, (_, index) =>
				Math.fround(0.1 * (targetIndex + 1) * (index + 1)),
			),
			first: new Float32Array(length),
			second: new Float32Array(length),
		}
	})
	return {
		mode,
		base: 'a'.repeat(64),
		dataset: 'b'.repeat(64),
		step,
		epoch: 0,
		cursor: step * 2,
		seed,
		rng: seed >>> 0,
		...(options.fold === undefined ? {} : { fold: options.fold }),
		config: { rate: 0.01, rank: mode === 'adapter' ? 2 : 0, beta1: 0.9, beta2: 0.999 },
		targets,
	}
}

/** Builds GGUF checkpoint bytes matching a declared `format` condition for codec matrix proofs. */
export function buildCorruptCheckpointBytes(options: {
	readonly mode: CheckpointMode
	readonly fold: 'present' | 'omitted'
	readonly format: string
}): Uint8Array<ArrayBuffer> {
	const checkpoint = buildSampleCheckpoint({
		mode: options.mode,
		...(options.fold === 'present' ? { fold: 1 } : {}),
		step: 3,
	})
	const validBytes = buildCheckpointGGUF(checkpoint)
	if (options.format === 'valid') return validBytes
	if (options.format === 'badHeader') return Uint8Array.of(0x42, 0x41, 0x44, 0x00, 1, 2, 3, 4)
	const header = readGGUFHeader(validBytes)
	const metadata = new Map<string, GGUFValue>(header.metadata)
	if (options.format === 'badType') {
		metadata.set(CHECKPOINT_KEYS.type, { encoding: 'string', value: 'model' })
		return buildGGUF(metadata, [], new Uint8Array(0))
	}
	if (options.format === 'badVersion') {
		metadata.set(CHECKPOINT_KEYS.version, { encoding: 'uint32', value: CHECKPOINT_VERSION + 1 })
		return buildGGUF(metadata, [], new Uint8Array(0))
	}
	if (options.format === 'badCounter') {
		metadata.set(CHECKPOINT_KEYS.step, { encoding: 'int32', value: -1 })
		return buildGGUF(metadata, [], new Uint8Array(0))
	}
	const [firstTarget] = checkpoint.targets
	const firstName = firstTarget?.name ?? 'target'
	const columns = firstTarget?.columns ?? 3
	const rows = firstTarget?.rows ?? 2
	if (options.format === 'nonFinite') {
		const rawTensors = checkpoint.targets.flatMap((target) => [
			{
				name: `param.${target.name}`,
				dimensions: [target.columns, target.rows],
				values: target.parameters,
			},
			{
				name: `adam.m.${target.name}`,
				dimensions: [target.columns, target.rows],
				values: target.first,
			},
			{
				name: `adam.v.${target.name}`,
				dimensions: [target.columns, target.rows],
				values: target.second,
			},
		])
		const poisoned = rawTensors.map((entry, index) =>
			index === 0
				? {
						...entry,
						values: Float32Array.from(entry.values, (value, pos) =>
							pos === 0 ? Number.NaN : value,
						),
					}
				: entry,
		)
		const ends = poisoned.map((_, index) =>
			poisoned
				.slice(0, index + 1)
				.reduce((total, item) => alignOffset(total + 4 * item.values.length, GGUF_ALIGNMENT), 0),
		)
		const data = new Uint8Array(ends.at(-1) ?? 0)
		const view = new DataView(data.buffer)
		for (const [index, item] of poisoned.entries()) {
			const offset = ends[index - 1] ?? 0
			for (let element = 0; element < item.values.length; element += 1) {
				view.setFloat32(offset + 4 * element, item.values[element] ?? 0, true)
			}
		}
		return buildGGUF(
			metadata,
			poisoned.map((item, index) => ({
				name: item.name,
				dimensions: item.dimensions,
				format: 'F32',
				offset: ends[index - 1] ?? 0,
			})),
			data,
		)
	}
	const rawData = validBytes.slice(header.offset)
	if (options.format === 'missingMoment') {
		const filtered = header.tensors.filter((tensor) => tensor.name !== `adam.m.${firstName}`)
		return buildGGUF(metadata, filtered, rawData)
	}
	if (options.format === 'badDtype') {
		const modified = header.tensors.map((tensor) =>
			tensor.name === `param.${firstName}` ? { ...tensor, format: 'F16' as const } : tensor,
		)
		return buildGGUF(metadata, modified, rawData)
	}
	// shapeMismatch
	const mismatched = header.tensors.map((tensor) =>
		tensor.name === `adam.v.${firstName}` ? { ...tensor, dimensions: [columns * rows, 1] } : tensor,
	)
	return buildGGUF(metadata, mismatched, rawData)
}

/** Runs one checkpoint codec admission matrix combination through `readCheckpointGGUF`. */
export async function runCheckpointCodecMatrixCase(options: {
	readonly mode: CheckpointMode
	readonly fold: 'present' | 'omitted'
	readonly format: string
	readonly binding: 'matched' | 'wrongBase' | 'wrongDataset'
}): Promise<MatrixCase> {
	const sample = buildSampleCheckpoint({
		mode: options.mode,
		...(options.fold === 'present' ? { fold: 1 } : {}),
		step: 3,
	})
	const bytes = buildCorruptCheckpointBytes({
		mode: options.mode,
		fold: options.fold,
		format: options.format,
	})
	const expectedBase = options.binding === 'wrongBase' ? 'c'.repeat(64) : sample.base
	const expectedDataset = options.binding === 'wrongDataset' ? 'd'.repeat(64) : sample.dataset
	const settled = await captureProduction(() =>
		readCheckpointGGUF(new MemorySource(bytes), {
			base: expectedBase,
			dataset: expectedDataset,
		}),
	)
	const outcome =
		settled.status === 'fulfilled'
			? 'admitted'
			: isLearnError(settled.reason)
				? settled.reason.code
				: 'unexpected'
	return {
		label: `codec/${options.mode}/${options.fold}/${options.format}/${options.binding}`,
		subject: {
			surface: 'codec',
			mode: options.mode,
			fold: options.fold,
			format: options.format,
			binding: options.binding,
		},
		observed: { outcome },
	}
}

/** Collects deduplicated `MatrixCase` records across all checkpoint codec combinations. */
export async function collectCheckpointCodecMatrixCases(): Promise<readonly MatrixCase[]> {
	const combinations = CHECKPOINT_MATRIX_MODES.flatMap((mode) =>
		CHECKPOINT_MATRIX_FOLDS.flatMap((fold) =>
			CHECKPOINT_MATRIX_FORMATS.flatMap((format) =>
				CHECKPOINT_MATRIX_BINDINGS.map((binding) => ({
					mode,
					fold,
					format,
					binding,
				})),
			),
		),
	)
	const cases: MatrixCase[] = []
	for (const entry of combinations) {
		cases.push(await runCheckpointCodecMatrixCase(entry))
	}
	return filterMatrixDistinct(cases)
}

/** Builds all transition-check guards covering `backend`, `idState`, and `signal` on `store`. */
export function buildCheckpointStoreGuards(): readonly MatrixSubject[] {
	return CHECKPOINT_MATRIX_BACKENDS.flatMap((backend) =>
		CHECKPOINT_MATRIX_ID_STATES.flatMap((idState) =>
			CHECKPOINT_MATRIX_SIGNALS.map((signal) => ({
				surface: 'store',
				backend,
				idState,
				signal,
			})),
		),
	)
}

/** Runs one store lifecycle matrix case against a freshly seeded `CheckpointStoreInterface`. */
export async function runCheckpointStoreMatrixCase(
	backend: 'file' | 'indexeddb',
	createStore: () => {
		readonly store: CheckpointStoreInterface
		readonly cleanup: () => Promise<void> | void
	},
	options: {
		readonly from: 'absent' | 'stored'
		readonly event: 'save' | 'load' | 'has' | 'list' | 'remove' | 'clear'
		readonly idState: 'valid' | 'empty' | 'traversal' | 'slash' | 'unsafe'
		readonly signal: 'active' | 'aborted'
	},
): Promise<MatrixCase> {
	const idByState: Readonly<Record<string, string>> = {
		valid: 'ckpt-run-1',
		empty: '',
		traversal: '../escape',
		slash: 'nested/ckpt',
		unsafe: 'bad:id',
	}
	const targetId = idByState[options.idState] ?? 'ckpt-run-1'
	const validId = 'ckpt-run-1'
	const bytes = buildCheckpointGGUF(buildSampleCheckpoint({ mode: 'adapter', step: 1 }))
	const handle = createStore()
	try {
		if (options.from === 'stored') {
			await handle.store.save({ id: validId, bytes })
		}
		const signal = options.signal === 'aborted' ? AbortSignal.abort() : undefined
		const settled = await captureProduction(async (): Promise<string> => {
			if (options.event === 'save') {
				await handle.store.save({ id: targetId, bytes }, signal)
				return 'saved'
			}
			if (options.event === 'load') {
				const loaded = await handle.store.load(targetId, signal)
				return loaded === undefined ? 'missing' : 'loaded'
			}
			if (options.event === 'has') {
				const present = await handle.store.has(targetId, signal)
				return present ? 'present' : 'absent'
			}
			if (options.event === 'remove') {
				await handle.store.remove(targetId, signal)
				return 'removed'
			}
			if (options.event === 'list') {
				await handle.store.list(signal)
				return 'listed'
			}
			await handle.store.clear(signal)
			return 'cleared'
		})
		const outcome =
			settled.status === 'fulfilled'
				? settled.value
				: isLearnError(settled.reason)
					? settled.reason.code
					: 'unexpected'
		const to = (await handle.store.has(validId)) ? 'stored' : 'absent'
		return {
			label: `store/${backend}/${options.from}/${options.event}/${options.idState}/${options.signal}`,
			subject: {
				surface: 'store',
				backend,
				from: options.from,
				event: options.event,
				idState: options.idState,
				signal: options.signal,
			},
			observed: { to, outcome },
		}
	} finally {
		await handle.cleanup()
	}
}

/** Collects deduplicated `MatrixCase` records across every store lifecycle combination. */
export async function collectCheckpointStoreMatrixCases(
	backend: 'file' | 'indexeddb',
	createStore: () => {
		readonly store: CheckpointStoreInterface
		readonly cleanup: () => Promise<void> | void
	},
): Promise<readonly MatrixCase[]> {
	const combinations = CHECKPOINT_MATRIX_PRESENCES.flatMap((from) =>
		CHECKPOINT_MATRIX_EVENTS.flatMap((event) =>
			CHECKPOINT_MATRIX_ID_STATES.flatMap((idState) =>
				CHECKPOINT_MATRIX_SIGNALS.map((signal) => ({
					from,
					event,
					idState,
					signal,
				})),
			),
		),
	)
	const cases: MatrixCase[] = []
	for (const entry of combinations) {
		cases.push(await runCheckpointStoreMatrixCase(backend, createStore, entry))
	}
	return filterMatrixDistinct(cases)
}

/**
 * Runs `steps` deterministic Adam + Mulberry32 RNG + cursor updates on a checkpoint, returning
 * the advanced checkpoint state.
 */
export function runCheckpointAdamSchedule(options: {
	readonly initial: Checkpoint
	readonly steps: number
	readonly rate: number
}): Checkpoint {
	return Array.from({ length: options.steps }).reduce<Checkpoint>((current) => {
		const step = current.step + 1
		const stepped = current.targets.reduce<{
			readonly rng: number
			readonly targets: readonly CheckpointTarget[]
		}>(
			(state, target) => {
				const gradient = new Float32Array(target.parameters.length)
				let rng = state.rng
				for (let index = 0; index < gradient.length; index += 1) {
					const [draw, nextRng] = stepRandom(rng)
					rng = nextRng
					gradient[index] = Math.fround((draw - 0.5) * 0.4 + 0.05 * Math.sin(step + index))
				}
				return {
					rng,
					targets: [...state.targets, stepCheckpointAdam(target, gradient, step, options.rate)],
				}
			},
			{ rng: current.rng, targets: [] },
		)
		const cursor = (current.cursor + 1) % 8
		const epoch = cursor === 0 ? current.epoch + 1 : current.epoch
		return {
			...current,
			step,
			epoch,
			cursor,
			rng: stepped.rng,
			targets: stepped.targets,
		}
	}, options.initial)
}

/** Lists every surface modeled in `tests/fixtures/matrices/adapterFormat.md`. */
export const ADAPTER_FORMAT_SURFACES: readonly string[] = Object.freeze(['bijection', 'merge'])

/** Lists every `family` value modeled in the adapterFormat matrix. */
export const ADAPTER_FORMAT_FAMILIES: ReadonlyArray<'llama' | 'qwen35Equal' | 'qwen35Grouped'> =
	Object.freeze(['llama', 'qwen35Equal', 'qwen35Grouped'])

/** Lists every `prefix` value modeled in the adapterFormat matrix. */
export const ADAPTER_FORMAT_PREFIXES: ReadonlyArray<'canonical' | 'alias'> = Object.freeze([
	'canonical',
	'alias',
])

/** Lists every `option` value modeled in the adapterFormat matrix. */
export const ADAPTER_FORMAT_OPTIONS: ReadonlyArray<
	'standard' | 'rslora' | 'dora' | 'bias' | 'nonLora'
> = Object.freeze(['standard', 'rslora', 'dora', 'bias', 'nonLora'])

/** Lists every `format` value modeled in the adapterFormat matrix. */
export const ADAPTER_FORMAT_CONTAINERS: ReadonlyArray<'safetensors' | 'gguf'> = Object.freeze([
	'safetensors',
	'gguf',
])

/** Lists every `scale` value modeled in the adapterFormat matrix. */
export const ADAPTER_FORMAT_SCALES: ReadonlyArray<'zero' | 'active'> = Object.freeze([
	'zero',
	'active',
])

/** Lists every `binding` value modeled in the adapterFormat matrix. */
export const ADAPTER_FORMAT_BINDINGS: ReadonlyArray<'matched' | 'mismatched'> = Object.freeze([
	'matched',
	'mismatched',
])

/** Lists every `signal` value modeled in the adapterFormat matrix. */
export const ADAPTER_FORMAT_SIGNALS: ReadonlyArray<'active' | 'aborted'> = Object.freeze([
	'active',
	'aborted',
])

/** Maps `adapterFormat.md` `why` prose concepts to the condition columns that must ground them. */
export const ADAPTER_FORMAT_SPOKEN_RULES: ReadonlyArray<
	readonly [pattern: RegExp, fields: readonly string[]]
> = Object.freeze([
	[/\bllama\b|\bequal-head\b|\bgrouped Qwen3\.5\b/iu, ['family']],
	[/\bcanonical\b|\balias\b|\bprefix\b/iu, ['prefix']],
	[/\brslora\b|\bdora\b|\bnon-none bias\b|\bnon-LoRA\b|\bstandard PEFT\b/iu, ['option']],
	[/\bsafetensors\b|\bGGUF\b/iu, ['format']],
	[/\bscale is zero\b|\bscale is active\b/iu, ['scale']],
	[/\bbinding is matched\b|\bbinding is mismatched\b/iu, ['binding']],
	[/\babort signal\b|\bsignal is active\b/iu, ['signal']],
])

/** Runs one PEFT <-> GGUF bijection matrix case through `ggufToPEFT` and `peftToGGUF`. */
export async function runAdapterBijectionMatrixCase(options: {
	readonly family: 'llama' | 'qwen35Equal' | 'qwen35Grouped'
	readonly prefix: 'canonical' | 'alias'
	readonly option: 'standard' | 'rslora' | 'dora' | 'bias' | 'nonLora'
}): Promise<MatrixCase> {
	const architecture: Architecture =
		options.family === 'llama'
			? TINY_ARCHITECTURE
			: options.family === 'qwen35Equal'
				? TINY_QWEN35_EQUAL_ARCHITECTURE
				: TINY_HYBRID_ARCHITECTURE
	const adapter = buildSampleAdapter(architecture, { rank: 4, alpha: 8 })
	const ggufBytes = buildAdapterGGUF(adapter)
	const canonicalBundle = await ggufToPEFT(ggufBytes, { architecture })
	const [tensors, dataStart] = readSafetensors(canonicalBundle.weights)
	const rewrotePrefix =
		options.prefix === 'alias'
			? buildSafetensors(
					tensors.map((tensor): SafetensorsWriteEntry => {
						const renamed =
							options.family === 'llama'
								? tensor.name.replace(PEFT_LAYERS_PREFIX, PEFT_QWEN35_PREFIX)
								: tensor.name.replace(PEFT_QWEN35_PREFIX, PEFT_LAYERS_PREFIX)
						const start = dataStart + tensor.offset
						return {
							name: renamed,
							format: tensor.format,
							shape: tensor.dimensions.toReversed(),
							bytes: canonicalBundle.weights.subarray(start, start + computeTensorBytes(tensor)),
						}
					}),
					{ format: 'pt' },
				)
			: canonicalBundle.weights
	const rawConfig: Record<string, unknown> =
		options.option === 'rslora'
			? { ...canonicalBundle.config, use_rslora: true }
			: options.option === 'dora'
				? { ...canonicalBundle.config, use_dora: true }
				: options.option === 'bias'
					? { ...canonicalBundle.config, bias: 'all' }
					: options.option === 'nonLora'
						? { ...canonicalBundle.config, peft_type: 'IA3' }
						: { ...canonicalBundle.config }
	const bundle = { config: rawConfig, weights: rewrotePrefix }
	const settled = await captureProduction<Uint8Array<ArrayBuffer>>(() =>
		Reflect.apply(peftToGGUF, undefined, [bundle, { architecture }]),
	)
	const sameBytes =
		settled.status === 'fulfilled' &&
		settled.value.byteLength === ggufBytes.byteLength &&
		settled.value.every((byte, index) => byte === ggufBytes[index])
	const outcome =
		settled.status === 'rejected'
			? isLearnError(settled.reason)
				? settled.reason.code
				: 'unexpected'
			: !sameBytes
				? 'drifted'
				: options.family === 'qwen35Grouped'
					? 'permuted'
					: 'roundTrip'
	return {
		label: `bijection/${options.family}/${options.prefix}/${options.option}`,
		subject: {
			surface: 'bijection',
			family: options.family,
			prefix: options.prefix,
			option: options.option,
		},
		observed: { outcome },
	}
}

/** Runs one streaming merge matrix case through `mergeSafetensors` or `mergeGGUF`. */
export async function runAdapterMergeMatrixCase(options: {
	readonly format: 'safetensors' | 'gguf'
	readonly scale: 'zero' | 'active'
	readonly binding: 'matched' | 'mismatched'
	readonly signal: 'active' | 'aborted'
}): Promise<MatrixCase> {
	const adapterArchitecture =
		options.binding === 'mismatched' ? TINY_HYBRID_ARCHITECTURE : TINY_ARCHITECTURE
	const adapter = buildSampleAdapter(adapterArchitecture, {
		rank: 2,
		alpha: 4,
		scale: options.scale === 'zero' ? 0 : 1,
	})
	const signal = options.signal === 'aborted' ? AbortSignal.abort() : undefined
	if (options.format === 'safetensors') {
		const baseBytes = buildSampleSafetensorsBase(TINY_ARCHITECTURE, 'F32')
		const settled = await captureProduction(() =>
			collectAsyncBytes(
				mergeSafetensors({
					source: new MemorySource(baseBytes),
					adapter,
					...(signal === undefined ? {} : { signal }),
				}),
			),
		)
		const outcome =
			settled.status === 'rejected'
				? isLearnError(settled.reason)
					? settled.reason.code
					: 'unexpected'
				: settled.value.every((byte, index) => byte === baseBytes[index]) &&
					  settled.value.byteLength === baseBytes.byteLength
					? 'identical'
					: 'merged'
		return {
			label: `merge/safetensors/${options.scale}/${options.binding}/${options.signal}`,
			subject: {
				surface: 'merge',
				format: 'safetensors',
				scale: options.scale,
				binding: options.binding,
				signal: options.signal,
			},
			observed: { outcome },
		}
	}
	const baseBytes = buildTinyBase(TINY_ARCHITECTURE)
	const settled = await captureProduction(() =>
		collectAsyncBytes(
			mergeGGUF({
				source: new MemorySource(baseBytes),
				adapter,
				...(signal === undefined ? {} : { signal }),
			}),
		),
	)
	const outcome =
		settled.status === 'rejected'
			? isLearnError(settled.reason)
				? settled.reason.code
				: 'unexpected'
			: settled.value.every((byte, index) => byte === baseBytes[index]) &&
				  settled.value.byteLength === baseBytes.byteLength
				? 'identical'
				: 'merged'
	return {
		label: `merge/gguf/${options.scale}/${options.binding}/${options.signal}`,
		subject: {
			surface: 'merge',
			format: 'gguf',
			scale: options.scale,
			binding: options.binding,
			signal: options.signal,
		},
		observed: { outcome },
	}
}

/** Collects deduplicated `MatrixCase` records across all `adapterFormat.md` combinations. */
export async function collectAdapterFormatMatrixCases(): Promise<readonly MatrixCase[]> {
	const bijectionCombos = ADAPTER_FORMAT_FAMILIES.flatMap((family) =>
		ADAPTER_FORMAT_PREFIXES.flatMap((prefix) =>
			ADAPTER_FORMAT_OPTIONS.map((option) => ({ family, prefix, option })),
		),
	)
	const mergeCombos = ADAPTER_FORMAT_CONTAINERS.flatMap((format) =>
		ADAPTER_FORMAT_SCALES.flatMap((scale) =>
			ADAPTER_FORMAT_BINDINGS.flatMap((binding) =>
				ADAPTER_FORMAT_SIGNALS.map((signal) => ({ format, scale, binding, signal })),
			),
		),
	)
	const cases: MatrixCase[] = []
	for (const combo of bijectionCombos) {
		cases.push(await runAdapterBijectionMatrixCase(combo))
	}
	for (const combo of mergeCombos) {
		cases.push(await runAdapterMergeMatrixCase(combo))
	}
	return filterMatrixDistinct(cases)
}
