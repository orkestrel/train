import type { ConversationSnapshot } from '@orkestrel/agent'
import type { Architecture, ExecutorContext, GGUFValue } from '@orkestrel/infer'
import type { MatrixCase, MatrixReasonEngine, MatrixSubject, TLACase } from '@orkestrel/test'
import type {
	Checkpoint,
	CheckpointMode,
	CheckpointTarget,
	RowProvenance,
	SafetensorsWriteEntry,
	TrainerSettings,
} from '@src/core'
import { createConversation } from '@orkestrel/agent'
import {
	Adapter,
	alignOffset,
	buildGGUF,
	compileKernel,
	computeTensorBytes,
	computeWeightLayout,
	createBackbone,
	createSerialExecutor,
	createTokenizer,
	digestBytes,
	GGUF_ALIGNMENT,
	importBase,
	isInferError,
	MEMORY_PAGE,
	MemorySource,
	readAdapter,
	readArchitecture,
	readGGUFHeader,
	readSafetensors,
	widenTensor,
	writeWeights,
} from '@orkestrel/infer'
import { createThreadBackward } from '@orkestrel/infer/server'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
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
	addLoRAStrip,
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
	deinterleaveRotary,
	encodeSafetensorsValues,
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
import type { BackwardTestHandle } from './setup.js'
import {
	buildSampleAdapter,
	buildSampleCheckpoint,
	buildSampleLlamaHFCheckpoint,
	buildTinyBase,
	CHECKPOINT_MATRIX_IDENTIFIERS,
	CHECKPOINT_MATRIX_SIGNALS,
	CHOICE_QUESTION,
	collectAsyncBytes,
	createTableBackbone,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
	TINY_QWEN35_EQUAL_ARCHITECTURE,
} from './setup.js'

/** Resolves the workspace root of `@orkestrel/train`. */
export const TRAIN_WORKSPACE_ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)))

/** Lists every tracked TLA-ts model check, its source citations, and its pure-deletion controls. */
export const TLA_CASES: readonly TLACase[] = Object.freeze([
	Object.freeze({
		name: 'fileCheckpointStore',
		subjects: Object.freeze(['src/server/stores/FileCheckpointStore.ts']),
		deadlock: false,
		states: 18,
		invariants: Object.freeze(['atMostOneWriter']),
		controls: Object.freeze([
			Object.freeze({
				target: 'atMostOneWriter',
				from: "\t\tif (state.b === 'running') return\n",
				to: '',
			}),
		]),
	}),
	Object.freeze({
		name: 'finetunerLifecycle',
		subjects: Object.freeze(['src/core/finetuners/Finetuner.ts']),
		deadlock: false,
		states: 56,
		invariants: Object.freeze(['atMostOneExecute', 'checkpointStepConsistent']),
		controls: Object.freeze([
			Object.freeze({
				target: 'atMostOneExecute',
				from: "\t\tif (state.b === 'snapshotting' || state.b === 'saved') return\n",
				to: '',
			}),
			Object.freeze({
				target: 'checkpointStepConsistent',
				from: '\tstate.emittedStep = state.snapStep\n',
				to: '',
			}),
		]),
	}),
	Object.freeze({
		name: 'indexedDBCheckpointStore',
		subjects: Object.freeze(['src/browser/stores/IndexedDBCheckpointStore.ts']),
		deadlock: false,
		states: 64,
		invariants: Object.freeze(['noCommitAfterAbort', 'pointerNamesOwnBytes']),
		controls: Object.freeze([
			Object.freeze({
				target: 'noCommitAfterAbort',
				from: "\tif (state.tx === 'open') {\n\t\tstate.tx = 'aborted'\n\t}\n",
				to: '',
			}),
			Object.freeze({
				target: 'pointerNamesOwnBytes',
				from: "\tif (state.claim !== 'own') {\n\t\tstate.phase = 'place'\n\t\tstate.tx = 'idle'\n\t\treturn\n\t}\n",
				to: '',
			}),
		]),
	}),
	Object.freeze({
		name: 'serialFitterLifecycle',
		subjects: Object.freeze(['src/core/fitters/SerialFitter.ts']),
		deadlock: false,
		states: 14,
		invariants: Object.freeze(['noStepAfterDestroy']),
		controls: Object.freeze([
			Object.freeze({
				target: 'noStepAfterDestroy',
				from: "\tif (state.destroyed) {\n\t\tstate.phase = 'done'\n\t\treturn\n\t}\n",
				to: '',
			}),
		]),
	}),
	Object.freeze({
		name: 'threadFitterLifecycle',
		subjects: Object.freeze(['src/core/fitters/ThreadFitter.ts']),
		deadlock: false,
		states: 30,
		invariants: Object.freeze(['atMostOneFit', 'noWorkAfterDestroy']),
		controls: Object.freeze([
			Object.freeze({
				target: 'atMostOneFit',
				from: "\t\tif (state.b === 'running' || state.b === 'reading') return\n",
				to: '',
			}),
			Object.freeze({
				target: 'noWorkAfterDestroy',
				from: "\tif (state.destroyed) {\n\t\tif (actor === 'a') state.a = 'done'\n\t\telse state.b = 'done'\n\t\treturn\n\t}\n",
				to: '',
			}),
		]),
	}),
])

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
	'gpt',
	'gemini',
	'grok',
	'chatgpt',
])

/** Lists every `snapshot` condition value modeled in the provenance matrix. */
export const PROVENANCE_SNAPSHOT_STATES: readonly string[] = Object.freeze(['valid', 'invalid'])

/** Lists every `group` condition value modeled in the provenance matrix. */
export const PROVENANCE_ROW_GROUPS: readonly string[] = Object.freeze([
	'absent',
	'valid',
	'empty',
	'nonstring',
])

/** Lists every `groups` condition value modeled in the provenance matrix. */
export const PROVENANCE_GROUP_COUNTS: readonly string[] = Object.freeze([
	'sufficient',
	'insufficient',
])

/** Lists every `leak` condition value modeled in the provenance matrix. */
export const PROVENANCE_LEAK_STATES: readonly string[] = Object.freeze(['intact', 'leaked'])

/** Lists every `labels` condition value modeled in the provenance matrix. */
export const PROVENANCE_LABEL_FOLDS: readonly string[] = Object.freeze(['covered', 'gap'])

/** Maps domain concepts in `why` prose to the condition columns that must ground them. */
export const PROVENANCE_SPOKEN_RULES: ReadonlyArray<
	readonly [pattern: RegExp, fields: readonly string[]]
> = Object.freeze([
	[/\bmissing\b|\bblank\b|\bcomplete\b/iu, ['fields']],
	[
		/\bhosted\b|\bmarker\b|\blocal\b|\banthropic\b|\bopenai\b|\bgoogle\b|\bxai\b|\bclaude\b|\bgpt\b|\bgemini\b|\bgrok\b|\bchatgpt\b/iu,
		['marker'],
	],
	[/\bsnapshot\b|\bsnapshots\b/iu, ['snapshot']],
	[/\bungrouped\b|\bvalidly grouped\b|\bempty\b|\bnon-string\b/iu, ['group']],
	[/\bdistinct groups\b|\binsufficient\b|\bsufficient\b/iu, ['groups']],
	[/\bleak\b|\bspans multiple\b|\bintact\b/iu, ['leak']],
	[/\bhead label\b|\bfold gap\b|\bcovered labels\b/iu, ['labels']],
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
	const outcome = error === undefined ? 'admitted' : isInferError(error) ? error.code : 'unexpected'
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
	readonly group: 'absent' | 'valid' | 'empty' | 'nonstring'
	readonly groups: 'sufficient' | 'insufficient'
	readonly leak: 'intact' | 'leaked'
	readonly labels: 'covered' | 'gap'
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
		if (options.group === 'absent') return { state, label }
		if (options.group === 'empty') return { state, label, group: index === 0 ? '' : 'g0' }
		if (options.group === 'nonstring') return { state, label, group: index === 0 ? 7 : 'g0' }
		const group =
			options.groups === 'insufficient'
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
			options.group === 'absent'
				? options.groups === 'insufficient'
					? admitted.map((_, index) => (index % 2 === 0 ? 'g0' : 'g1'))
					: options.leak === 'leaked'
						? admitted.map((_, index) => baseGroups[index])
						: undefined
				: admitted.map((row) => row.group)
		const assigned = assignFolds(strata, settings.folds, 7, groups)
		const checkedAssignment =
			options.leak === 'leaked' && options.labels === 'gap'
				? [0, 1, 2, 1, 1, 2, 0, 1, 2]
				: options.leak === 'leaked'
					? [0, 1, 2, 1, 0, 2, 0, 1, 2]
					: options.labels === 'gap'
						? [0, 1, 2, 0, 1, 1, 0, 1, 2]
						: assigned
		const checkedGroups =
			options.leak === 'leaked'
				? (groups ?? admitted.map((_, index) => baseGroups[index]))
				: options.labels === 'gap'
					? undefined
					: groups
		checkFolds(checkedAssignment, labels, settings, checkedGroups)
	})
	const outcome = error === undefined ? 'admitted' : isInferError(error) ? error.code : 'unexpected'
	return {
		label: `fold/${options.group}/${options.groups}/${options.leak}/${options.labels}`,
		subject: {
			surface: 'fold',
			group: options.group,
			groups: options.groups,
			leak: options.leak,
			labels: options.labels,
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
	const foldCases = PROVENANCE_ROW_GROUPS.flatMap((group) =>
		PROVENANCE_GROUP_COUNTS.flatMap((groups) =>
			PROVENANCE_LEAK_STATES.flatMap((leak) =>
				PROVENANCE_LABEL_FOLDS.map((labels) =>
					runGroupFoldAdmissionCase({
						group:
							group === 'absent' || group === 'valid' || group === 'empty' ? group : 'nonstring',
						groups: groups === 'sufficient' ? 'sufficient' : 'insufficient',
						leak: leak === 'intact' ? 'intact' : 'leaked',
						labels: labels === 'covered' ? 'covered' : 'gap',
					}),
				),
			),
		),
	)
	return filterMatrixDistinct([...provenanceCases, ...foldCases])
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
	'header',
	'general',
	'version',
	'moment',
	'dtype',
	'shape',
	'counter',
	'nonfinite',
])

/** Lists every `binding` condition value modeled in the checkpoint matrix. */
export const CHECKPOINT_MATRIX_BINDINGS: ReadonlyArray<'matched' | 'base' | 'dataset'> =
	Object.freeze(['matched', 'base', 'dataset'])

/** Lists every `backend` condition value modeled in the checkpoint matrix. */
export const CHECKPOINT_MATRIX_BACKENDS: ReadonlyArray<'file' | 'indexeddb'> = Object.freeze([
	'file',
	'indexeddb',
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
	[/\bempty\b|\btraversal\b|\bslash\b|\bunsafe\b|\bvalid identifier\b/iu, ['identifier']],
	[/\babsent entry\b|\bstored entry\b|\babsent checkpoint\b/iu, ['from']],
	[
		/\bsaves\b|\bloading\b|\bloads\b|\bchecking presence\b|\bremoves\b|\blists\b|\bclears\b/iu,
		['event'],
	],
])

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
	if (options.format === 'header') return Uint8Array.of(0x42, 0x41, 0x44, 0x00, 1, 2, 3, 4)
	const header = readGGUFHeader(validBytes)
	const metadata = new Map<string, GGUFValue>(header.metadata)
	if (options.format === 'general') {
		metadata.set(CHECKPOINT_KEYS.type, { encoding: 'string', value: 'model' })
		return buildGGUF(metadata, [], new Uint8Array(0))
	}
	if (options.format === 'version') {
		metadata.set(CHECKPOINT_KEYS.version, { encoding: 'uint32', value: CHECKPOINT_VERSION + 1 })
		return buildGGUF(metadata, [], new Uint8Array(0))
	}
	if (options.format === 'counter') {
		metadata.set(CHECKPOINT_KEYS.step, { encoding: 'int32', value: -1 })
		return buildGGUF(metadata, [], new Uint8Array(0))
	}
	const [firstTarget] = checkpoint.targets
	const firstName = firstTarget?.name ?? 'target'
	const columns = firstTarget?.columns ?? 3
	const rows = firstTarget?.rows ?? 2
	if (options.format === 'nonfinite') {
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
		const corrupted = rawTensors.map((entry, index) =>
			index === 0
				? {
						...entry,
						values: Float32Array.from(entry.values, (value, pos) =>
							pos === 0 ? Number.NaN : value,
						),
					}
				: entry,
		)
		const ends = corrupted.map((_, index) =>
			corrupted
				.slice(0, index + 1)
				.reduce((total, item) => alignOffset(total + 4 * item.values.length, GGUF_ALIGNMENT), 0),
		)
		const data = new Uint8Array(ends.at(-1) ?? 0)
		const view = new DataView(data.buffer)
		for (const [index, item] of corrupted.entries()) {
			const offset = ends[index - 1] ?? 0
			for (let element = 0; element < item.values.length; element += 1) {
				view.setFloat32(offset + 4 * element, item.values[element] ?? 0, true)
			}
		}
		return buildGGUF(
			metadata,
			corrupted.map((item, index) => ({
				name: item.name,
				dimensions: item.dimensions,
				format: 'F32',
				offset: ends[index - 1] ?? 0,
			})),
			data,
		)
	}
	const rawData = validBytes.slice(header.offset)
	if (options.format === 'moment') {
		const filtered = header.tensors.filter((tensor) => tensor.name !== `adam.m.${firstName}`)
		return buildGGUF(metadata, filtered, rawData)
	}
	if (options.format === 'dtype') {
		const modified = header.tensors.map((tensor) =>
			tensor.name === `param.${firstName}` ? { ...tensor, format: 'F16' as const } : tensor,
		)
		return buildGGUF(metadata, modified, rawData)
	}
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
	readonly binding: 'matched' | 'base' | 'dataset'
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
	const expectedBase = options.binding === 'base' ? 'c'.repeat(64) : sample.base
	const expectedDataset = options.binding === 'dataset' ? 'd'.repeat(64) : sample.dataset
	const settled = await captureProduction(() =>
		readCheckpointGGUF(new MemorySource(bytes), {
			base: expectedBase,
			dataset: expectedDataset,
		}),
	)
	const outcome =
		settled.status === 'fulfilled'
			? 'admitted'
			: isInferError(settled.reason)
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

/** Builds all transition-check guards covering `backend`, `identifier`, and `signal` on `store`. */
export function buildCheckpointStoreGuards(): readonly MatrixSubject[] {
	return CHECKPOINT_MATRIX_BACKENDS.flatMap((backend) =>
		CHECKPOINT_MATRIX_IDENTIFIERS.flatMap((identifier) =>
			CHECKPOINT_MATRIX_SIGNALS.map((signal) => ({
				surface: 'store',
				backend,
				identifier,
				signal,
			})),
		),
	)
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
export const ADAPTER_FORMAT_FAMILIES: ReadonlyArray<'llama' | 'equal' | 'grouped'> = Object.freeze([
	'llama',
	'equal',
	'grouped',
])

/** Lists every `prefix` value modeled in the adapterFormat matrix. */
export const ADAPTER_FORMAT_PREFIXES: ReadonlyArray<'canonical' | 'alias'> = Object.freeze([
	'canonical',
	'alias',
])

/** Lists every `option` value modeled in the adapterFormat matrix. */
export const ADAPTER_FORMAT_OPTIONS: ReadonlyArray<
	'standard' | 'rslora' | 'dora' | 'bias' | 'other'
> = Object.freeze(['standard', 'rslora', 'dora', 'bias', 'other'])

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
	readonly family: 'llama' | 'equal' | 'grouped'
	readonly prefix: 'canonical' | 'alias'
	readonly option: 'standard' | 'rslora' | 'dora' | 'bias' | 'other'
}): Promise<MatrixCase> {
	const architecture: Architecture =
		options.family === 'llama'
			? TINY_ARCHITECTURE
			: options.family === 'equal'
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
					: options.option === 'other'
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
	if (settled.status === 'fulfilled' && sameBytes && options.family === 'llama') {
		const hf = buildSampleLlamaHFCheckpoint({ ...TINY_ARCHITECTURE, layers: 1 }, 'F32', 7101)
		const llamaAdapter = buildSampleAdapter(hf.architecture, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q', 'attn_k'],
		})
		const llamaBundle = await ggufToPEFT(buildAdapterGGUF(llamaAdapter), {
			architecture: hf.architecture,
		})
		const [peftTensors, peftOffset] = readSafetensors(llamaBundle.weights)
		const qPair = requireValue(llamaAdapter.pairs.find((pair) => pair.target === 'attn_q'))
		const kPair = requireValue(llamaAdapter.pairs.find((pair) => pair.target === 'attn_k'))
		const qB = requireValue(
			peftTensors.find((tensor) => tensor.name.endsWith('self_attn.q_proj.lora_B.weight')),
		)
		const kB = requireValue(
			peftTensors.find((tensor) => tensor.name.endsWith('self_attn.k_proj.lora_B.weight')),
		)
		const qPeftBytes = llamaBundle.weights.subarray(
			peftOffset + qB.offset,
			peftOffset + qB.offset + computeTensorBytes(qB),
		)
		const kPeftBytes = llamaBundle.weights.subarray(
			peftOffset + kB.offset,
			peftOffset + kB.offset + computeTensorBytes(kB),
		)
		const qExpected = deinterleaveRotary(
			new Uint8Array(qPair.up.buffer, qPair.up.byteOffset, qPair.up.byteLength),
			hf.architecture.queries,
			qPair.rank * 4,
		)
		const kExpected = deinterleaveRotary(
			new Uint8Array(kPair.up.buffer, kPair.up.byteOffset, kPair.up.byteLength),
			hf.architecture.groups,
			kPair.rank * 4,
		)
		const layoutMatches =
			qPeftBytes.every((byte, index) => byte === qExpected[index]) &&
			kPeftBytes.every((byte, index) => byte === kExpected[index]) &&
			!qPeftBytes.every(
				(byte, index) =>
					byte === new Uint8Array(qPair.up.buffer, qPair.up.byteOffset, qPair.up.byteLength)[index],
			)
		// Prove external Hugging Face split-half forward equivalence through importBase + Backbone.
		const mergedEntries: readonly SafetensorsWriteEntry[] = hf.entries.map((entry) => {
			const match =
				entry.name === 'model.layers.0.self_attn.q_proj.weight'
					? { pair: qPair, up: new Float32Array(qExpected.buffer) }
					: entry.name === 'model.layers.0.self_attn.k_proj.weight'
						? { pair: kPair, up: new Float32Array(kExpected.buffer) }
						: undefined
			if (match === undefined) return entry
			const merged = addLoRAStrip(
				widenTensor(entry.bytes, entry.format),
				{ ...match.pair, up: match.up },
				0,
				match.pair.rows,
				match.pair.alpha / match.pair.rank,
			)
			return { ...entry, bytes: encodeSafetensorsValues(merged, entry.format) }
		})
		const convertedGGUF = await peftToGGUF(llamaBundle, { architecture: hf.architecture })
		const dynamicAdapter = new Adapter(await readAdapter(new MemorySource(convertedGGUF)))
		const refBackbone = await createBackbone(
			new MemorySource(
				importBase(buildSafetensors(mergedEntries, { format: 'pt' }), hf.tokenizer, hf.config),
			),
			{ executor: createSerialExecutor(), strict: true },
		)
		const dynamicBackbone = await createBackbone(
			new MemorySource(importBase(hf.weights, hf.tokenizer, hf.config)),
			{ executor: createSerialExecutor(), strict: true, adapter: dynamicAdapter },
		)
		try {
			const tokens = [1, 45, 90, 120]
			const refLogits = await refBackbone.predict(tokens)
			const dynLogits = await dynamicBackbone.predict(tokens)
			const maxDiff = Math.max(
				...Array.from(refLogits, (value, index) => Math.abs(value - (dynLogits[index] ?? 0))),
			)
			return {
				label: `bijection/${options.family}/${options.prefix}/${options.option}`,
				subject: {
					surface: 'bijection',
					family: options.family,
					prefix: options.prefix,
					option: options.option,
				},
				observed: { outcome: layoutMatches && maxDiff < 1e-5 ? 'exact' : 'drifted' },
			}
		} finally {
			await refBackbone.destroy()
			await dynamicBackbone.destroy()
		}
	}
	const outcome =
		settled.status === 'rejected'
			? isInferError(settled.reason)
				? settled.reason.code
				: 'unexpected'
			: !sameBytes
				? 'drifted'
				: options.family === 'grouped'
					? 'permuted'
					: 'exact'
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
		const hf = buildSampleLlamaHFCheckpoint({ ...TINY_ARCHITECTURE, layers: 1 }, 'F32', 7109)
		const hfAdapterArchitecture =
			options.binding === 'mismatched' ? TINY_HYBRID_ARCHITECTURE : hf.architecture
		const hfAdapter = buildSampleAdapter(hfAdapterArchitecture, {
			rank: 2,
			alpha: 4,
			scale: options.scale === 'zero' ? 0 : 1,
		})
		const settled = await captureProduction(() =>
			collectAsyncBytes(
				mergeSafetensors({
					source: new MemorySource(hf.weights),
					adapter: hfAdapter,
					architecture: hf.architecture,
					...(signal === undefined ? {} : { signal }),
				}),
			),
		)
		if (settled.status === 'rejected') {
			return {
				label: `merge/safetensors/${options.scale}/${options.binding}/${options.signal}`,
				subject: {
					surface: 'merge',
					format: 'safetensors',
					scale: options.scale,
					binding: options.binding,
					signal: options.signal,
				},
				observed: { outcome: isInferError(settled.reason) ? settled.reason.code : 'unexpected' },
			}
		}
		if (
			settled.value.byteLength === hf.weights.byteLength &&
			settled.value.every((byte, index) => byte === hf.weights[index])
		) {
			return {
				label: `merge/safetensors/${options.scale}/${options.binding}/${options.signal}`,
				subject: {
					surface: 'merge',
					format: 'safetensors',
					scale: options.scale,
					binding: options.binding,
					signal: options.signal,
				},
				observed: { outcome: 'identical' },
			}
		}
		const baseGGUF = importBase(hf.weights, hf.tokenizer, hf.config)
		const mergedGGUF = await collectAsyncBytes(
			mergeGGUF({ source: new MemorySource(baseGGUF), adapter: hfAdapter, format: 'F32' }),
		)
		const reimportedGGUF = importBase(settled.value, hf.tokenizer, hf.config)
		const ggufBackbone = await createBackbone(new MemorySource(mergedGGUF), {
			executor: createSerialExecutor(),
			strict: true,
		})
		const stBackbone = await createBackbone(new MemorySource(reimportedGGUF), {
			executor: createSerialExecutor(),
			strict: true,
		})
		const baseBackbone = await createBackbone(new MemorySource(baseGGUF), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const tokens = [1, 45, 90, 120]
			const ggufLogits = await ggufBackbone.predict(tokens)
			const stLogits = await stBackbone.predict(tokens)
			const baseLogits = await baseBackbone.predict(tokens)
			const maxDiff = Math.max(
				...Array.from(ggufLogits, (value, index) => Math.abs(value - (stLogits[index] ?? 0))),
			)
			const shiftFromBase = Math.max(
				...Array.from(baseLogits, (value, index) => Math.abs(value - (stLogits[index] ?? 0))),
			)
			return {
				label: `merge/safetensors/${options.scale}/${options.binding}/${options.signal}`,
				subject: {
					surface: 'merge',
					format: 'safetensors',
					scale: options.scale,
					binding: options.binding,
					signal: options.signal,
				},
				observed: { outcome: maxDiff < 1e-5 && shiftFromBase > 1e-3 ? 'merged' : 'drifted' },
			}
		} finally {
			await ggufBackbone.destroy()
			await stBackbone.destroy()
			await baseBackbone.destroy()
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
			? isInferError(settled.reason)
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

/** Creates a live Node `ThreadBackward` handle over shared WebAssembly memory for server tests. */
export async function createThreadBackwardHandle(
	baseBytes: Uint8Array<ArrayBuffer>,
	limit = 64,
	size = 2,
): Promise<BackwardTestHandle> {
	const header = readGGUFHeader(baseBytes)
	const architecture = readArchitecture(header.metadata)
	const weights = computeWeightLayout(architecture, limit, header.tensors)
	const pages = Math.ceil(weights.length / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({
		initial: pages,
		maximum: pages,
		shared: true,
	})
	writeWeights(memory, baseBytes, header, weights)
	const module = compileKernel(true, true)
	const context: ExecutorContext = {
		memory,
		strict: true,
		architecture,
		limit,
		...(module === undefined ? {} : { module }),
	}
	const base = await digestBytes(baseBytes)
	const tokenizer = createTokenizer(header.metadata)
	const backward = await createThreadBackward({
		context,
		weights,
		base,
		host: { size },
	})
	return {
		backward,
		context,
		weights,
		architecture,
		tokenizer,
		base,
		destroy: async () => {
			await backward.destroy()
		},
	}
}
