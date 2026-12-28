import type { JudgeAnswer, JudgeQuestion } from '@orkestrel/agent'
import type { Architecture, GGUFValue, ThreadHostInterface, TokenSpan } from '@orkestrel/infer'
import type {
	AdamState,
	Checkpoint,
	CheckpointTarget,
	FinetunerAdapterOptions,
	FinetunerOptions,
	FinetuneRow,
	FinetunerSectionOptions,
	PreferenceComparison,
	PreferenceRow,
	RewriteRuleOptions,
	SectionTraceResult,
	TrainerRow,
	TrainerSettings,
} from '@src/core'
import { createConversation, isJudgeError } from '@orkestrel/agent'
import { seededRandom } from '@orkestrel/contract'
import {
	Adapter,
	buildGGUF,
	buildHeadGGUF,
	ChatTemplate,
	computeElements,
	computeTensorBytes,
	createAdapter,
	createBackbone,
	createHead,
	createQwen35Format,
	createSerialExecutor,
	createTokenizer,
	digestBytes,
	GGUF_ALIGNMENT,
	GGUF_KEYS,
	importBase,
	interleaveRotary,
	isInferError,
	listLlamaTensors,
	MemorySource,
	readAdapter,
	readArchitecture,
	readGGUF,
	readGGUFHeader,
	readGGUFTensor,
	readNamedTensor,
	readSafetensors,
	Section,
	SECTION_KEYS,
	SEED_LIMIT,
	stepAdamW,
	tokenizerToMetadata,
	UTF8_ENCODER,
	widenTensor,
} from '@orkestrel/infer'
import { isNDJSONError } from '@orkestrel/ndjson'
import { compileTemplate, createTemplateTree } from '@orkestrel/template'
import {
	captureError,
	captureProduction,
	createRecorder,
	invokeUnchecked,
	requireValue,
	sliceChunks,
} from '@orkestrel/test'
import {
	ADAPTER_CALIBRATION_SCALES,
	addLoRAStrip,
	admitCorpus,
	admitFinetuneRows,
	admitProvenanceRows,
	admitRows,
	advanceFlipWager,
	assignFolds,
	BOOTSTRAP_CONFIDENCE,
	BOOTSTRAP_PERMUTATIONS,
	BOOTSTRAP_RESAMPLES,
	BOOTSTRAP_SEED,
	buildAdapterGGUF,
	buildAdapterPEFT,
	buildCheckpointGGUF,
	buildFeatureMatrix,
	buildFitSetup,
	buildHeadWeights,
	buildInitialGGUF,
	buildOperatingTable,
	buildPreferenceRows,
	buildSafetensors,
	buildSectionGGUF,
	buildSplits,
	buildTokenizerJSON,
	buildWordShingleSet,
	calibrateAdapter,
	calibrateHead,
	CALIBRATION_PRIOR,
	checkAdapterArchitecture,
	checkAdapterScaleEvaluation,
	checkCheckpointId,
	checkFitJobs,
	checkFitterContext,
	checkFolds,
	checkLabels,
	checkPEFTConfig,
	checkPEFTFamily,
	checkRowLicence,
	checkRowProvenance,
	CHECKPOINT_KEYS,
	CHECKPOINT_TENSOR_PREFIXES,
	CHECKPOINT_TYPE,
	CHECKPOINT_VERSION,
	collectConversationRows,
	collectJudgmentRows,
	collectRows,
	combineAdapters,
	computeAccuracy,
	computeAUC,
	computeCalibrationGradient,
	computeClassWeights,
	computeDatasetDigest,
	computeDistributions,
	computeErrors,
	computeFinetuneDatasetDigest,
	computeFinetunerRate,
	computeGradient,
	computeHeadLogits,
	computeHeadName,
	computeLabelAUCs,
	computeLogistic,
	computeMinHashSignature,
	computeOutputs,
	computePairedBootstrap,
	computePreferenceBias,
	computePreferenceScale,
	computeProbabilities,
	computeSectionExtents,
	computeShingleJaccard,
	computeShortcutAudit,
	computeStackedExtents,
	computeStandard,
	CORRECTION_SEED,
	CORPUS_WINDOWS,
	countChanges,
	countFlips,
	countFormatChanges,
	deduplicateFinetuneRows,
	deinterleaveRotary,
	diffWeights,
	encodeGGUFValues,
	encodeQ4KValues,
	encodeQ80Values,
	encodeSafetensorsValues,
	encodeStates,
	executeCheckedCorrection,
	extractNormalizedWords,
	extractScores,
	extractShortcutFeatures,
	FIT_MESSAGE,
	FIT_RATE,
	FIT_SLOTS,
	FIT_STEPS,
	fitCalibration,
	FLIP_WAGER_ALPHA,
	FLIP_WAGER_BATCH,
	FLIP_WAGER_RATE,
	FLIP_WAGER_START,
	ggufToPEFT,
	GROUNDED_RECORD_FLAG,
	GROUNDED_TOLERANCE,
	inferAnswerLabel,
	inferRowLabels,
	inferStrata,
	INITIAL_DEVIATION,
	isCheckpointTarget,
	matchesNumberMultiset,
	mergeGGUF,
	mergeSafetensors,
	MINHASH_BANDS,
	MINHASH_PERMUTATIONS,
	MINHASH_SEED,
	MINHASH_SHINGLE,
	MINHASH_THRESHOLD,
	MinHashIndex,
	OVERLAP_WINDOW,
	PEFT_LAYERS_PREFIX,
	PEFT_QWEN35_PREFIX,
	peftToGGUF,
	permuteDeltaPair,
	permuteHeadBlocks,
	permuteRotaryPair,
	permuteSectionEntry,
	poolOutcomes,
	PREFERENCE_BETA,
	PREFERENCE_MARGIN,
	PREFERENCE_WEIGHT,
	readAdapterPEFT,
	readCheckpointGGUF,
	readFitWeights,
	readSafetensorsHeader,
	readSectionGGUF,
	readTrainerCSV,
	readTrainerRows,
	refitTracedHead,
	renderFinetunePrompt,
	renderPreferenceState,
	renderRowRefusal,
	renderThinkCompletion,
	resolveFinetunerPreference,
	resolveFinetunerSettings,
	resolveFlipWagerOptions,
	resolveRewriteOptions,
	resolveShortcutOptions,
	resolveTrainerSettings,
	scanGroundedRecord,
	scanRewriteRules,
	scanSealedOverlap,
	SECTION_PATCH_TYPE,
	SECTION_PATCH_VERSION,
	selectPenalty,
	selectRewrite,
	SHORTCUT_CEILING,
	SHORTCUT_NUMBER_TOKEN,
	SHORTCUT_PENALTY,
	SHORTCUT_RATE,
	SHORTCUT_STEPS,
	SHORTCUT_TOP,
	STATIC_VECTORIZER_BUILD_HEADER_BYTES,
	STATIC_VECTORIZER_BUILD_MAGIC,
	STATIC_VECTORIZER_BUILD_VERSION,
	buildStaticVectorizer,
	stateToTarget,
	stepAdam,
	stepCheckpointAdam,
	stepRandom,
	streamProvenanceRows,
	streamTrainerCSV,
	streamTrainerRows,
	targetToState,
	traceHead,
	traceSections,
	Trainer,
	TRAINER_PENALTIES,
	writeByteSink,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildFinetuneRows,
	buildFitFixture,
	buildOptionsWithRawSection,
	buildJudgment,
	buildQ80TinyBase,
	buildSampleAdapter,
	buildSampleLlamaHFCheckpoint,
	buildSampleSafetensorsBase,
	buildSampleSection,
	buildSeededGradients,
	buildSeededTinyBase,
	buildStackedAdapter,
	buildStackedSection,
	buildStaticEmbeddingGGUF,
	buildTinyBase,
	buildVirtualStreamingGGUFSource,
	buildVirtualStreamingSafetensorsSource,
	CHOICE_QUESTION,
	collectAsyncBytes,
	computeBaselineGradient,
	computeBaselineProbabilities,
	computeCalibrationLoss,
	computeCosine,
	computeWeightedLoss,
	createInertHost,
	createKernelBackwardHandle,
	createSingleReadSection,
	createTableBackbone,
	createThrowingIterableArray,
	extractCode,
	extractExpertPair,
	FINETUNE_LOCAL_PROVENANCE,
	FIT_CASES,
	FIT_CONTROL_CASE,
	iterateChunks,
	JUDGMENT_CASES,
	NOUL_QUESTION,
	PAIR_QUESTION,
	QWEN35_4B_SAMPLE_ARCHITECTURE,
	REFUND_QUESTION,
	reverseFitColumns,
	THROWING_TO_STRING_VALUE,
	reverseFitRows,
	SEVERITY_QUESTION,
	stepBaselineAdam,
	TABLE_DIGEST,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
	TINY_MOE_ARCHITECTURE,
	TINY_Q4K_ARCHITECTURE,
	TINY_Q80_ARCHITECTURE,
	TINY_QWEN35_EQUAL_ARCHITECTURE,
	TOPIC_QUESTION,
	TOPIC_ROWS,
	viewBytes,
	viewWeightBytes,
	wrapBackbonePrefixes,
	wrapRecordingByteSource,
} from '../../setup.js'

const backbone = createTableBackbone([['a', Float32Array.of(1, 2)]], { layers: 4, limit: 3 })
const settings: TrainerSettings = resolveTrainerSettings({
	backbone,
	depth: 2,
	question: CHOICE_QUESTION,
	folds: 3,
})
const unit = { mean: Float64Array.of(0), scale: Float64Array.of(1) }

describe('resolveTrainerSettings', () => {
	it('applies each default and reads the labels from the question', () => {
		const resolved = resolveTrainerSettings({ backbone, depth: 4, question: NOUL_QUESTION })
		expect(resolved).toStrictEqual({
			depth: 4,
			labels: ['true', 'false'],
			target: undefined,
			folds: 5,
			repeats: 1,
			seed: 0,
			penalties: [...TRAINER_PENALTIES],
		})
	})

	it('keeps the options it receives', () => {
		const resolved = resolveTrainerSettings({
			backbone,
			depth: 1,
			question: NOUL_QUESTION,
			target: 'correction',
			folds: 3,
			repeats: 2,
			seed: 1101,
			penalties: [0.1],
		})
		expect(resolved.target).toBe('correction')
		expect([resolved.folds, resolved.repeats, resolved.seed]).toStrictEqual([3, 2, 1101])
		expect(resolved.penalties).toStrictEqual([0.1])
	})

	it.each([
		['depth 0', { depth: 0 }],
		['a depth past the layers', { depth: 5 }],
		['a fractional depth', { depth: 1.5 }],
		['2 folds', { folds: 2 }],
		['0 repeats', { repeats: 0 }],
		['a fractional seed', { seed: 0.5 }],
		['no penalties', { penalties: [] }],
		['a negative penalty', { penalties: [-1] }],
		['a NaN penalty', { penalties: [Number.NaN] }],
		['a target on a choice', { target: 'alpha' }],
	])('refuses %s with the ARGUMENT code', (_, change) => {
		const options = { backbone, depth: 2, question: CHOICE_QUESTION, ...change }
		const error = captureError(() => resolveTrainerSettings(options))
		expect(isInferError(error) && error.code === 'ARGUMENT').toBe(true)
	})

	it('refuses a question with an empty candidate key, and a value that is not a judge question', () => {
		const blank = { form: 'choice' as const, criteria: { '': null, other: null } }
		const options = { backbone, depth: 2, question: blank }
		const empty = captureError(() => resolveTrainerSettings(options))
		expect(isInferError(empty) && empty.code === 'ARGUMENT').toBe(true)
		expect(isInferError(empty) && empty.message).toMatch(/empty candidate key/)
		const single = { form: 'choice' as const, criteria: { alone: null } }
		const lone = captureError(() =>
			resolveTrainerSettings({ backbone, depth: 2, question: single }),
		)
		expect(isInferError(lone) && lone.message).toMatch(/not a judge question/)
		const broken: unknown = JSON.parse('{"form":"choice"}')
		const args = [{ backbone, depth: 2, question: broken }]
		const wrong = captureError(() => Reflect.apply(resolveTrainerSettings, undefined, args))
		expect(isInferError(wrong) && wrong.message).toMatch(/not a judge question/)
	})

	it('admits a threads function and refuses a threads value that is not one', () => {
		const options = { backbone, depth: 2, question: CHOICE_QUESTION }
		const resolved = resolveTrainerSettings({
			...options,
			threads: (): ThreadHostInterface => createInertHost(2, createRecorder().handler),
		})
		expect(resolved.folds).toBe(5)
		const args = [{ ...options, threads: 15 }]
		const error = captureError(() => Reflect.apply(resolveTrainerSettings, undefined, args))
		expect(isInferError(error) && error.code).toBe('ARGUMENT')
		expect(isInferError(error) && error.message).toMatch(/threads option is a function/)
		const unknownErr = captureError(() =>
			Reflect.apply(resolveTrainerSettings, undefined, [{ ...options, extraKey: 1 }]),
		)
		expect(isInferError(unknownErr) && unknownErr.code).toBe('ARGUMENT')
		const throwingGetter = Object.defineProperty(
			{ backbone, depth: 2, question: CHOICE_QUESTION },
			'folds',
			{
				enumerable: true,
				get(): number {
					throw new Error('folds getter threw')
				},
			},
		)
		const getterErr = captureError(() =>
			Reflect.apply(resolveTrainerSettings, undefined, [throwingGetter]),
		)
		expect(isInferError(getterErr) && getterErr.code).toBe('ARGUMENT')
	})
})

describe('admitRows', () => {
	it('copies each row and preserves an optional group', () => {
		const row = { state: 'user: hi', label: 'chatter' }
		const grouped = { state: 'user: bye', label: 'chatter', group: 'conv-1' }
		const [admitted, admittedGrouped] = admitRows([row, grouped])
		expect(admitted).toStrictEqual(row)
		expect(admitted).not.toBe(row)
		expect(admittedGrouped).toStrictEqual(grouped)
		expect(admittedGrouped).not.toBe(grouped)
	})

	it('refuses an empty list and an entry that is not a row, naming its index', () => {
		expect(() => admitRows([])).toThrow(/no rows/)
		const rows = [
			{ state: 's', label: 'l' },
			{ state: 's', label: 'l', id: 2 },
		]
		expect(() => admitRows(rows)).toThrow(/The row at index 1 carries "id"/)
		expect(() => admitRows([{ state: 's', label: 'l', group: '' }])).toThrow(
			/holds "group" as an empty string/,
		)
	})
})

describe('renderRowRefusal', () => {
	const shape =
		'a training row is a JSON object of a string "state", a string "label", and an optional non-empty string "group".'

	it('names a missing member', () => {
		const message = renderRowRefusal({ state: 'user: hi' }, 'Record 3')
		expect(message).toBe(`Record 3 lacks "label"; ${shape}`)
	})

	it('names an extra member, a mistyped one, an empty group, and refuses a non-object', () => {
		const message = renderRowRefusal({ state: 1, label: 'l', id: 'x' }, 'Record 1')
		const faults = 'carries "id", holds "state" as a value that is not a string'
		expect(message).toBe(`Record 1 ${faults}; ${shape}`)
		expect(renderRowRefusal({ state: 's', label: 'l', group: '' }, 'Record 4')).toBe(
			`Record 4 holds "group" as an empty string; ${shape}`,
		)
		expect(renderRowRefusal({ state: 's', label: 'l', group: 9 }, 'Record 5')).toBe(
			`Record 5 holds "group" as a value that is not a string; ${shape}`,
		)
		expect(renderRowRefusal([1], 'Record 2')).toBe(`Record 2 is not a JSON object; ${shape}`)
	})

	it('caps the extra members it names', () => {
		const value = { state: 's', label: 'l', a: 1, b: 1, c: 1, d: 1, e: 1, f: 1, g: 1 }
		expect(renderRowRefusal(value, 'Record 1')).toContain('"e" and 2 more')
	})
})

describe('encodeStates', () => {
	it('encodes each state and refuses an empty state or one over the limit', () => {
		const { tokenizer } = backbone
		expect(encodeStates([{ state: 'ab', label: 'x' }], tokenizer, 3)).toStrictEqual([[97, 98]])
		expect(() => encodeStates([{ state: '', label: 'x' }], tokenizer, 3)).toThrow(/0 tokens/)
		const long = [
			{ state: 'ok', label: 'x' },
			{ state: 'abcd', label: 'x' },
		]
		expect(() => encodeStates(long, tokenizer, 3)).toThrow(/index 1 encodes to 4 tokens/)
	})

	it('refuses a state past limit times span UTF-8 bytes before encoding it, and encodes one at the bound', () => {
		const { tokenizer } = backbone
		const encoded: string[] = []
		const over = 'a'.repeat(3 * tokenizer.span + 1)
		const error = captureError(() =>
			encodeStates(
				[{ state: over, label: 'x' }],
				{
					...tokenizer,
					encode: (text: string): readonly number[] => {
						encoded.push(text)
						return tokenizer.encode(text)
					},
				},
				3,
			),
		)
		expect(isInferError(error) && error.code).toBe('ARGUMENT')
		expect(isInferError(error) && error.context).toStrictEqual({
			row: 0,
			limit: 3,
			span: tokenizer.span,
		})
		expect(encoded).toStrictEqual([])
		const at = 'a'.repeat(3 * tokenizer.span)
		expect(() =>
			encodeStates(
				[{ state: at, label: 'x' }],
				{
					...tokenizer,
					encode: (text: string): readonly number[] => {
						encoded.push(text)
						return tokenizer.encode(text)
					},
				},
				3,
			),
		).toThrow(/encodes to [0-9]+ tokens/)
		expect(encoded).toStrictEqual([at])
	})
})

describe('inferRowLabels', () => {
	const rows = [
		{ state: 'a', label: 'gamma' },
		{ state: 'b', label: 'alpha' },
	]

	it('maps each row to its head label, or the target to true and the rest to false', () => {
		expect(inferRowLabels(rows, settings)).toStrictEqual([2, 0])
		const question = NOUL_QUESTION
		const noul = resolveTrainerSettings({ backbone, depth: 2, question, target: 'gamma' })
		expect(inferRowLabels(rows, noul)).toStrictEqual([0, 1])
	})

	it('refuses a label the question does not offer', () => {
		const other = [{ state: 'a', label: 'delta' }]
		expect(() => inferRowLabels(other, settings)).toThrow(/"delta", which the question does not/)
	})
})

describe('checkLabels', () => {
	it('passes rows that give each label at least as many rows as folds', () => {
		expect(() => checkLabels([0, 0, 0, 1, 1, 1, 2, 2, 2], settings)).not.toThrow()
	})

	it('refuses a label no row reads', () => {
		const error = captureError(() => checkLabels([0, 0, 0, 1, 1, 1], settings))
		expect(isInferError(error) && error.context).toStrictEqual({ label: 'gamma' })
	})

	it('refuses a label with fewer rows than folds', () => {
		const error = captureError(() => checkLabels([0, 0, 0, 1, 1, 2, 2, 2], settings))
		expect(isInferError(error) && error.code).toBe('ARGUMENT')
		expect(isInferError(error) && error.context).toStrictEqual({ label: 'beta', rows: 2, folds: 3 })
	})
})

describe('inferStrata', () => {
	it('numbers the labels in the order they first appear', () => {
		const rows = ['b', 'a', 'b', 'c', 'a'].map((label) => ({ state: 's', label }))
		expect(inferStrata(rows)).toStrictEqual([0, 1, 0, 2, 1])
	})
})

describe('assignFolds', () => {
	it('lays the strata end to end, so place p takes fold p modulo the folds', () => {
		const assignment = assignFolds([0, 0, 0, 1, 1], 5, 7)
		expect(assignment.slice(0, 3).toSorted()).toStrictEqual([0, 1, 2])
		expect(assignment.slice(3).toSorted()).toStrictEqual([3, 4])
	})

	it('spreads each stratum across the folds within one row', () => {
		const sizes = [17, 10, 53]
		const strata = sizes.flatMap((size, stratum) => Array.from({ length: size }, () => stratum))
		const assignment = assignFolds(strata, 5, 1101)
		const spreads = sizes.map((_, stratum) =>
			[0, 1, 2, 3, 4].map(
				(fold) =>
					assignment.filter((value, row) => value === fold && strata[row] === stratum).length,
			),
		)
		const totals = spreads.map((counts) => counts.reduce((sum, count) => sum + count, 0))
		expect(spreads.every((counts) => Math.max(...counts) - Math.min(...counts) <= 1)).toBe(true)
		expect(totals).toStrictEqual(sizes)
	})

	it('repeats under one seed and moves under another', () => {
		const strata = Array.from({ length: 40 }, () => 0)
		expect(assignFolds(strata, 5, 3)).toStrictEqual(assignFolds(strata, 5, 3))
		expect(assignFolds(strata, 5, 3)).not.toStrictEqual(assignFolds(strata, 5, 4))
	})

	it('keeps identical assignments when groups is undefined or all undefined', () => {
		const strata = [0, 0, 0, 1, 1, 1, 2, 2, 2]
		const ungrouped = assignFolds(strata, 3, 19)
		expect(assignFolds(strata, 3, 19, undefined)).toStrictEqual(ungrouped)
		expect(
			assignFolds(
				strata,
				3,
				19,
				strata.map(() => undefined),
			),
		).toStrictEqual(ungrouped)
	})

	it('places every row sharing a group into one fold while stratifying across labels', () => {
		const strata = [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1]
		const groups = ['g0', 'g0', 'g1', 'g1', 'g2', 'g2', 'g3', 'g3', 'g4', 'g4', 'g5', 'g5']
		const assignment = assignFolds(strata, 3, 11, groups)
		const foldsByGroup = new Map(
			['g0', 'g1', 'g2', 'g3', 'g4', 'g5'].map((group) => [
				group,
				new Set(groups.flatMap((value, index) => (value === group ? [assignment[index]] : []))),
			]),
		)
		expect([...foldsByGroup.values()].every((folds) => folds.size === 1)).toBe(true)
		expect(
			[0, 1, 2].every(
				(fold) =>
					assignment.some((value, row) => value === fold && strata[row] === 0) &&
					assignment.some((value, row) => value === fold && strata[row] === 1),
			),
		).toBe(true)
		expect(assignFolds(strata, 3, 11, groups)).toStrictEqual(assignment)
		expect(assignFolds(strata, 3, 12, groups)).not.toStrictEqual(assignment)
	})

	it('refuses fewer distinct groups than folds, length mismatch, or an empty group', () => {
		const few = captureError(() => assignFolds([0, 0, 1, 1], 3, 0, ['g0', 'g0', 'g1', 'g1']))
		const length = captureError(() => assignFolds([0, 0, 1], 3, 0, ['g0', 'g1']))
		const empty = captureError(() => assignFolds([0, 0, 1], 3, 0, ['g0', '', 'g2']))
		expect(isInferError(few) && few.code).toBe('ARGUMENT')
		expect(isInferError(few) && few.context).toStrictEqual({ groups: 2, folds: 3 })
		expect(isInferError(length) && length.code).toBe('ARGUMENT')
		expect(isInferError(empty) && empty.code).toBe('ARGUMENT')
	})
})

describe('checkFolds', () => {
	it('refuses an assignment that leaves a label out of a fold', () => {
		const labels = [0, 0, 0, 1, 1, 1, 2, 2, 2]
		expect(() => checkFolds([0, 1, 2, 0, 1, 2, 0, 1, 2], labels, settings)).not.toThrow()
		const error = captureError(() => checkFolds([0, 1, 2, 0, 1, 1, 0, 1, 2], labels, settings))
		expect(isInferError(error) && error.context).toStrictEqual({ label: 'beta', fold: 2 })
	})

	it('admits intact grouped folds and refuses any cross-fold group leak', () => {
		const labels = [0, 0, 0, 1, 1, 1, 2, 2, 2]
		const groups = ['g0', 'g1', 'g2', 'g0', 'g1', 'g2', 'g0', 'g1', 'g2']
		expect(() => checkFolds([0, 1, 2, 0, 1, 2, 0, 1, 2], labels, settings, groups)).not.toThrow()
		const leaked = captureError(() =>
			checkFolds([0, 1, 2, 1, 0, 2, 0, 1, 2], labels, settings, groups),
		)
		const mismatch = captureError(() =>
			checkFolds([0, 1, 2, 0, 1, 2, 0, 1, 2], labels, settings, ['g0']),
		)
		expect(isInferError(leaked) && leaked.code).toBe('ARGUMENT')
		expect(isInferError(leaked) && leaked.context).toStrictEqual({ group: 'g0', folds: [0, 1] })
		expect(isInferError(mismatch) && mismatch.code).toBe('ARGUMENT')
	})
})

describe('buildSplits', () => {
	it('scores each fold on the other folds, and leaves a skipped fold out of every split', () => {
		expect(buildSplits([0, 1, 2, 1], 3, 0)).toStrictEqual([
			{ train: [2], test: [1, 3] },
			{ train: [1, 3], test: [2] },
		])
		expect(buildSplits([0, 1, 0], 2, undefined)).toStrictEqual([
			{ train: [1], test: [0, 2] },
			{ train: [0, 2], test: [1] },
		])
	})
})

describe('collectRows', () => {
	it('collects the entries at the indexes and refuses an index past the end', () => {
		expect(collectRows(['a', 'b', 'c'], [2, 0])).toStrictEqual(['c', 'a'])
		expect(() => collectRows(['a'], [1])).toThrow(/No row sits at index 1/)
	})
})

describe('computeClassWeights', () => {
	it('weights each row inversely to its class count, with a mean of 1', () => {
		const binary = computeClassWeights([0, 0, 0, 1], 2)
		expect(Array.from(binary)).toStrictEqual([4 / 6, 4 / 6, 4 / 6, 2])
		const multi = Array.from(computeClassWeights([0, 1, 1, 2, 2, 2], 3))
		expect(multi).toStrictEqual([2, 1, 1, 6 / 9, 6 / 9, 6 / 9])
		expect(multi.reduce((sum, weight) => sum + weight, 0) / multi.length).toBeCloseTo(1, 12)
	})

	it('refuses a class with no row', () => {
		expect(() => computeClassWeights([0, 0], 2)).toThrow(/Class 1 has no row/)
	})
})

describe('computeOutputs', () => {
	it('fits one logistic output for two labels and one output per label otherwise', () => {
		expect([2, 3, 7].map((classes) => computeOutputs(classes))).toStrictEqual([1, 3, 7])
	})
})

describe('computeStandard', () => {
	it('reads each column mean and population deviation, scaling a constant column by 1', () => {
		const standard = computeStandard([Float32Array.of(1, 5, 0), Float32Array.of(3, 5, 2)])
		expect(Array.from(standard.mean)).toStrictEqual([2, 5, 1])
		expect(Array.from(standard.scale)).toStrictEqual([1, 1, 1])
		const spread = computeStandard([Float32Array.of(0), Float32Array.of(2), Float32Array.of(4)])
		expect(spread.scale[0]).toBeCloseTo(Math.sqrt(8 / 3), 12)
	})
})

describe('buildFeatureMatrix', () => {
	it('standardizes the rows into a row-major and a column-major layout', () => {
		const standard = { mean: Float64Array.of(1, 0), scale: Float64Array.of(2, 1) }
		const matrix = buildFeatureMatrix([Float32Array.of(3, 2), Float32Array.of(7, 4)], standard)
		expect(Array.from(matrix.values)).toStrictEqual([1, 2, 3, 4])
		expect(Array.from(matrix.transpose)).toStrictEqual([1, 3, 2, 4])
		expect([matrix.rows, matrix.columns]).toStrictEqual([2, 2])
	})
})

describe('computeLogistic', () => {
	it('reads 0.5 at 0, stays finite at the extremes, and mirrors around 0', () => {
		expect(computeLogistic(0)).toBe(0.5)
		expect(computeLogistic(-1000)).toBe(0)
		expect(computeLogistic(1000)).toBe(1)
		expect(computeLogistic(2) + computeLogistic(-2)).toBeCloseTo(1, 12)
	})
})

describe('computeProbabilities', () => {
	const matrix = buildFeatureMatrix([Float32Array.of(1), Float32Array.of(-2)], unit)

	it('reads a logistic output per row', () => {
		const probabilities = computeProbabilities(Float64Array.of(1, 0.5), matrix, 1)
		expect(probabilities[0]).toBeCloseTo(1 / (1 + Math.exp(-1.5)), 12)
		expect(probabilities[1]).toBeCloseTo(1 / (1 + Math.exp(1.5)), 12)
	})

	it('reads a softmax per row', () => {
		const probabilities = computeProbabilities(Float64Array.of(1, 0, -1, 0, 0, 0), matrix, 3)
		const total = Math.exp(1) + Math.exp(-1) + 1
		expect(probabilities[0]).toBeCloseTo(Math.exp(1) / total, 12)
		expect(probabilities[1]).toBeCloseTo(Math.exp(-1) / total, 12)
		expect(probabilities[2]).toBeCloseTo(1 / total, 12)
		expect(probabilities.subarray(3).reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 12)
	})

	it.each(FIT_CASES)(
		'matches the one-sum baseline byte for byte over $rows rows, $columns columns, and $outputs outputs',
		(fitCase) => {
			const fixture = buildFitFixture(fitCase)
			const { model, outputs } = fixture
			const probabilities = computeProbabilities(model, fixture.matrix, outputs)
			const baseline = computeBaselineProbabilities(model, fixture.matrix, outputs)
			expect(probabilities.length).toBe(fitCase.rows * fitCase.outputs)
			expect(viewBytes(probabilities)).toStrictEqual(viewBytes(baseline))
		},
	)

	it('moves a last bit when the columns add in reverse, the control on the byte comparison', () => {
		const fixture = buildFitFixture(FIT_CONTROL_CASE)
		const reversed = reverseFitColumns(fixture)
		const forward = computeProbabilities(fixture.model, fixture.matrix, fixture.outputs)
		const backward = computeProbabilities(reversed.model, reversed.matrix, reversed.outputs)
		const gaps = Array.from(forward, (value, row) => Math.abs(value - (backward[row] ?? 0)))
		expect(forward.length).toBe(FIT_CONTROL_CASE.rows)
		expect(Math.max(...gaps)).toBeLessThan(1e-12)
		expect(viewBytes(backward)).not.toStrictEqual(viewBytes(forward))
	})
})

describe('computeErrors and computeGradient', () => {
	it('reads hand-computed errors and a gradient that leaves the bias unpenalized', () => {
		const errors = computeErrors(Float64Array.of(0.5, 0.5), [0, 1], Float64Array.of(1, 1), 1)
		expect(Array.from(errors)).toStrictEqual([-0.25, 0.25])
		const matrix = buildFeatureMatrix([Float32Array.of(1), Float32Array.of(3)], unit)
		const gradient = computeGradient(errors, matrix, 1, Float64Array.of(2, 5), 0.1)
		expect(gradient[0]).toBeCloseTo(0.7, 12)
		expect(gradient[1]).toBe(0)
	})

	it.each([
		['a logistic', 1, [0, 1, 1, 0, 1]],
		['a softmax', 3, [0, 2, 1, 1, 2]],
	])('matches the finite differences of the loss for %s model', (_title, outputs, labels) => {
		const rows = [
			Float32Array.of(0.4, -1.2),
			Float32Array.of(1.1, 0.3),
			Float32Array.of(-0.7, 0.9),
			Float32Array.of(0.2, 0.2),
			Float32Array.of(-1.5, -0.4),
		]
		const matrix = buildFeatureMatrix(rows, computeStandard(rows))
		const weights = computeClassWeights(labels, outputs === 1 ? 2 : outputs)
		const model = Float64Array.from({ length: outputs * 3 }, (_, index) => Math.sin(index + 1))
		const probabilities = computeProbabilities(model, matrix, outputs)
		const errors = computeErrors(probabilities, labels, weights, outputs)
		const gradient = computeGradient(errors, matrix, outputs, model, 0.3)
		const numeric = Array.from(model, (_, index) => {
			const up = Float64Array.from(model, (value, at) => (at === index ? value + 1e-6 : value))
			const down = Float64Array.from(model, (value, at) => (at === index ? value - 1e-6 : value))
			const rise = computeWeightedLoss(up, matrix, labels, weights, outputs, 0.3)
			const fall = computeWeightedLoss(down, matrix, labels, weights, outputs, 0.3)
			return (rise - fall) / 2e-6
		})
		const gaps = numeric.map((value, index) => Math.abs(value - (gradient[index] ?? 0)))
		expect(Math.max(...gaps)).toBeLessThan(1e-7)
	})

	it.each(FIT_CASES)(
		'computes a gradient byte-equal to the one-sum baseline over $rows rows, $columns columns, and $outputs outputs',
		(fitCase) => {
			const { matrix, model, errors, outputs } = buildFitFixture(fitCase)
			const gradient = computeGradient(errors, matrix, outputs, model, 0.1)
			const baseline = computeBaselineGradient(errors, matrix, outputs, model, 0.1)
			expect(gradient.length).toBe(fitCase.outputs * (fitCase.columns + 1))
			expect(viewBytes(gradient)).toStrictEqual(viewBytes(baseline))
		},
	)

	it('computes a gradient whose last bits move when the rows add in reverse, the control on the byte comparison', () => {
		const fixture = buildFitFixture(FIT_CONTROL_CASE)
		const reversed = reverseFitRows(fixture)
		const { errors, matrix, model, outputs } = fixture
		const forward = computeGradient(errors, matrix, outputs, model, 0)
		const backward = computeGradient(reversed.errors, reversed.matrix, outputs, model, 0)
		const gaps = Array.from(forward, (value, index) => Math.abs(value - (backward[index] ?? 0)))
		expect(forward.length).toBe(FIT_CONTROL_CASE.columns + 1)
		expect(Math.max(...gaps)).toBeLessThan(1e-12)
		expect(viewBytes(backward)).not.toStrictEqual(viewBytes(forward))
	})
})

describe('stepAdam', () => {
	it('moves each parameter by the rate against its gradient on the first step, copying the state', () => {
		const zero = new Float64Array(2)
		const state = { model: zero, first: new Float64Array(2), second: new Float64Array(2) }
		const next = stepAdam(state, Float64Array.of(2, -3), 1, 0.01)
		expect(next.model[0]).toBeCloseTo(-0.01, 8)
		expect(next.model[1]).toBeCloseTo(0.01, 8)
		expect(Array.from(next.first)).toStrictEqual([0.1 * 2, 0.1 * -3])
		expect(Array.from(state.model)).toStrictEqual([0, 0])
	})

	it('keeps the parameters and moments byte-equal to the mapper baseline over every step of a fit', () => {
		const size = 7 * 577
		const gradients = buildSeededGradients(size, FIT_STEPS, 1301)
		const start: AdamState = {
			model: new Float64Array(size),
			first: new Float64Array(size),
			second: new Float64Array(size),
		}
		const stepped = gradients.reduce(
			(state, gradient, index) => stepAdam(state, gradient, index + 1, FIT_RATE),
			start,
		)
		const baseline = gradients.reduce(
			(state, gradient, index) => stepBaselineAdam(state, gradient, index + 1, FIT_RATE),
			start,
		)
		expect(gradients).toHaveLength(FIT_STEPS)
		expect(viewBytes(stepped.model)).toStrictEqual(viewBytes(baseline.model))
		expect(viewBytes(stepped.first)).toStrictEqual(viewBytes(baseline.first))
		expect(viewBytes(stepped.second)).toStrictEqual(viewBytes(baseline.second))
		expect(stepped.model.some((value) => value !== 0)).toBe(true)
	})

	it.each([
		['shorter', 3],
		['longer', 7],
	])('matches the mapper baseline with a gradient %s than the state', (_title, length) => {
		const state = {
			model: Float64Array.of(0.5, -0.25, 1, 2, -3),
			first: Float64Array.of(0.1, 0.2, 0.3, 0.4, 0.5),
			second: Float64Array.of(0.01, 0.02, 0.03, 0.04, 0.05),
		}
		const [gradient = new Float64Array(0)] = buildSeededGradients(length, 1, 1302)
		const stepped = stepAdam(state, gradient, 4, FIT_RATE)
		const baseline = stepBaselineAdam(state, gradient, 4, FIT_RATE)
		expect([stepped.model.length, stepped.first.length]).toStrictEqual([5, length])
		expect(viewBytes(stepped.model)).toStrictEqual(viewBytes(baseline.model))
		expect(viewBytes(stepped.first)).toStrictEqual(viewBytes(baseline.first))
		expect(viewBytes(stepped.second)).toStrictEqual(viewBytes(baseline.second))
	})
})

describe('buildHeadWeights', () => {
	const standard = { mean: Float64Array.of(0.5, 1), scale: Float64Array.of(2, 4) }

	it('writes a logistic model as the first label row and zeros the other', () => {
		const weights = buildHeadWeights(Float64Array.of(1, 2, 3), standard, 2)
		expect(Array.from(weights.matrix)).toStrictEqual([1, 2, 0, 0])
		expect(Array.from(weights.bias)).toStrictEqual([3, 0])
		expect(Array.from(weights.mean)).toStrictEqual([0.5, 1])
		expect(Array.from(weights.scale)).toStrictEqual([2, 4])
	})

	it('writes a softmax model output by output', () => {
		const weights = buildHeadWeights(Float64Array.of(1, 2, 3, 4, 5, 6, 7, 8, 9), standard, 3)
		expect(Array.from(weights.matrix)).toStrictEqual([1, 2, 4, 5, 7, 8])
		expect(Array.from(weights.bias)).toStrictEqual([3, 6, 9])
	})
})

describe('checkFitterContext', () => {
	const features = [Float32Array.of(1, 2), Float32Array.of(3, 4), Float32Array.of(5, 6)]

	it('passes rows of one width with one label per row inside the classes', () => {
		expect(() => checkFitterContext({ features, labels: [0, 1, 2], classes: 3 })).not.toThrow()
	})

	it.each([
		['1 class', { features, labels: [0, 0, 0], classes: 1 }, { classes: 1 }],
		['a fractional class count', { features, labels: [0, 1, 0], classes: 2.5 }, { classes: 2.5 }],
		['no row', { features: [], labels: [], classes: 2 }, { features: 0, labels: 0 }],
		['a missing label', { features, labels: [0, 1], classes: 2 }, { features: 3, labels: 2 }],
		[
			'a narrower feature',
			{ features: [...features, Float32Array.of(7)], labels: [0, 1, 0, 1], classes: 2 },
			{ row: 3, width: 2 },
		],
		['a label past the classes', { features, labels: [0, 2, 1], classes: 2 }, { row: 1 }],
		['a negative label', { features, labels: [0, -1, 1], classes: 2 }, { row: 1 }],
		['a fractional label', { features, labels: [0, 1, 0.5], classes: 2 }, { row: 2 }],
	])('refuses %s with the ARGUMENT code, naming the fault', (_, context, facts) => {
		const error = captureError(() => checkFitterContext(context))
		expect(isInferError(error) && error.code).toBe('ARGUMENT')
		expect(isInferError(error) && error.context).toStrictEqual(facts)
	})
})

describe('checkFitJobs', () => {
	const labels = [0, 1, 2, 0, 1, 2]

	it('passes ascending jobs that hold every label, and an empty list', () => {
		expect(() =>
			checkFitJobs(
				[
					{ rows: [0, 1, 2], penalty: 0 },
					{ rows: [1, 3, 4, 5], penalty: 1 },
				],
				labels,
				3,
			),
		).not.toThrow()
		expect(() => checkFitJobs([], labels, 3)).not.toThrow()
	})

	it.each([
		['a negative penalty', { rows: [0, 1, 2], penalty: -1 }, { job: 1 }],
		['an infinite penalty', { rows: [0, 1, 2], penalty: Number.POSITIVE_INFINITY }, { job: 1 }],
		['a NaN penalty', { rows: [0, 1, 2], penalty: Number.NaN }, { job: 1 }],
		['a descending row', { rows: [0, 2, 1], penalty: 0 }, { job: 1, place: 2 }],
		['a repeated row', { rows: [0, 1, 1, 2], penalty: 0 }, { job: 1, place: 2 }],
		['a row past the end', { rows: [0, 1, 2, 6], penalty: 0 }, { job: 1, place: 3 }],
		['a negative row', { rows: [-1, 0, 1, 2], penalty: 0 }, { job: 1, place: 0 }],
		['a fractional row', { rows: [0, 0.5, 1, 2], penalty: 0 }, { job: 1, place: 1 }],
		['no row of a label', { rows: [0, 1, 3, 4], penalty: 0 }, { job: 1, label: 2 }],
		['no row at all', { rows: [], penalty: 0 }, { job: 1, label: 0 }],
	])('refuses a job with %s, naming the job', (_, job, facts) => {
		const error = captureError(() =>
			checkFitJobs([{ rows: [0, 1, 2], penalty: 0 }, job], labels, 3),
		)
		expect(isInferError(error) && error.code).toBe('ARGUMENT')
		expect(isInferError(error) && error.context).toStrictEqual(facts)
	})

	it('reads the labels from a typed array as from a list', () => {
		const error = captureError(() =>
			checkFitJobs([{ rows: [0, 1], penalty: 0 }], Int32Array.from(labels), 3),
		)
		expect(isInferError(error) && error.context).toStrictEqual({ job: 0, label: 2 })
	})
})

describe('buildFitSetup', () => {
	const features = [Float32Array.of(1.5, -2), Float32Array.of(0.25, 8), Float32Array.of(3, 4)]

	it('copies the rows into shared memory and sizes every region for the capacity', () => {
		const setup = buildFitSetup({ features, labels: [0, 1, 1], classes: 2 }, 4)
		expect(Array.from(new Float32Array(setup.features))).toStrictEqual([1.5, -2, 0.25, 8, 3, 4])
		expect(Array.from(new Int32Array(setup.labels))).toStrictEqual([0, 1, 1])
		expect(new Int32Array(setup.control).length).toBe(Object.keys(FIT_SLOTS).length)
		expect(Array.from(new Int32Array(setup.control)).every((slot) => slot === 0)).toBe(true)
		expect([setup.rows, setup.columns, setup.classes, setup.capacity]).toStrictEqual([3, 2, 2, 4])
		expect(setup.stride).toBe(2 + 2 + 1 * 3)
		expect(new Uint8Array(setup.members).length).toBe(4 * 3)
		expect(new Float64Array(setup.penalties).length).toBe(4)
		expect(new Float64Array(setup.results).length).toBe(4 * 7)
		expect(new Uint16Array(setup.message).length).toBe(FIT_MESSAGE)
	})

	it('sizes a softmax result by one model row per label', () => {
		const setup = buildFitSetup({ features, labels: [0, 1, 2], classes: 3 }, 1)
		expect(setup.stride).toBe(2 + 2 + 3 * 3)
	})

	it('keeps no reference to the caller rows', () => {
		const row = Float32Array.of(1, 2)
		const setup = buildFitSetup(
			{ features: [row, Float32Array.of(3, 4)], labels: [0, 1], classes: 2 },
			1,
		)
		row[0] = 9
		expect(new Float32Array(setup.features)[0]).toBe(1)
	})
})

describe('readFitWeights', () => {
	it('reads a job slot as the means, the scales, then the model, as buildHeadWeights builds it', () => {
		const features = [Float32Array.of(0, 0), Float32Array.of(0, 0)]
		const setup = buildFitSetup({ features, labels: [0, 1], classes: 3 }, 2)
		const results = new Float64Array(setup.results)
		const slot = Float64Array.from({ length: setup.stride }, (_, index) => index + 0.5)
		results.set(slot, setup.stride)
		const weights = readFitWeights(results, 1, setup)
		const expected = buildHeadWeights(
			slot.subarray(4),
			{ mean: slot.subarray(0, 2), scale: slot.subarray(2, 4) },
			3,
		)
		expect(viewWeightBytes(weights)).toStrictEqual(viewWeightBytes(expected))
		expect(Array.from(weights.mean)).toStrictEqual([0.5, 1.5])
		expect(Array.from(weights.bias)).toStrictEqual([6.5, 9.5, 12.5])
		results.fill(0)
		expect(Array.from(weights.mean)).toStrictEqual([0.5, 1.5])
	})
})

describe('computeHeadLogits and computeDistributions', () => {
	const weights = {
		matrix: Float32Array.of(1, 0, 0, 1),
		bias: Float32Array.of(0.5, 0),
		mean: Float32Array.of(1, 1),
		scale: Float32Array.of(2, 2),
	}

	it('standardizes, then adds each weighted element to the bias', () => {
		const logits = computeHeadLogits(weights, [Float32Array.of(3, 5)])
		expect(Array.from(logits)).toStrictEqual([1.5, 2])
	})

	it('calibrates and normalizes each row', () => {
		const calibration = { temperature: 2, bias: [0, 0.25] }
		const values = computeDistributions(Float64Array.of(1, 0), 2, calibration, false)
		expect(values[0]).toBeCloseTo(1 / (1 + Math.exp(0.25 - 0.5)), 12)
		expect((values[0] ?? 0) + (values[1] ?? 0)).toBeCloseTo(1, 12)
	})

	it.each([false, true])(
		'matches learn head predictions bit for bit, strict %s',
		async (strict) => {
			const table = createTableBackbone([['a', Float32Array.of(0, 0)]], { layers: 4 })
			const record = {
				base: TABLE_DIGEST,
				depth: 2,
				pooling: 'mean' as const,
				signature: TABLE_DIGEST,
				labels: ['true', 'false'],
				calibration: { temperature: 1.7, bias: [0, -0.4] },
				dataset: TABLE_DIGEST,
				seed: 0,
				metrics: {},
			}
			const source = new MemorySource(buildHeadGGUF(record, weights))
			const head = await createHead(source, { backbone: { ...table, strict } })
			const features = [Float32Array.of(3, 5), Float32Array.of(-2, 0.25)]
			const logits = computeHeadLogits(weights, features)
			const values = computeDistributions(logits, 2, record.calibration, strict)
			expect(Array.from(values)).toStrictEqual(features.flatMap((feature) => head.predict(feature)))
		},
	)
})

describe('poolOutcomes', () => {
	it('reads each row from the split that scored it, and refuses a row no split scored', () => {
		const splits = [
			{ train: [1, 2], test: [0] },
			{ train: [0], test: [1, 2] },
		]
		const outcomes = [Float64Array.of(5, 6), Float64Array.of(7, 8, 9, 10)]
		const pooled = Array.from(poolOutcomes(splits, outcomes, [0, 1, 2], 2))
		expect(pooled).toStrictEqual([5, 6, 7, 8, 9, 10])
		expect(Array.from(poolOutcomes(splits, outcomes, [2], 2))).toStrictEqual([9, 10])
		expect(() => poolOutcomes(splits, outcomes, [3], 2)).toThrow(/Row 3 sits in no fold/)
	})
})

describe('extractScores', () => {
	it('reads one column of row-by-row values', () => {
		expect(extractScores(Float64Array.of(1, 2, 3, 4), 2, 1)).toStrictEqual([2, 4])
	})
})

describe('computeAUC', () => {
	it('reads hand-computed areas, ties counted half', () => {
		expect(computeAUC([0.1, 0.4, 0.35, 0.8], [false, false, true, true])).toBe(0.75)
		expect(computeAUC([0.5, 0.5, 0.2], [true, false, false])).toBe(0.75)
		expect(computeAUC([0.1, 0.2, 0.9], [false, false, true])).toBe(1)
		expect(computeAUC([0.9, 0.2, 0.1], [false, false, true])).toBe(0)
	})

	it('refuses marks with no positive, a score that is not finite, and unequal lengths', () => {
		expect(() => computeAUC([0.1, 0.2], [false, false])).toThrow(/0 and 2/)
		expect(() => computeAUC([Number.NaN, 0.2], [true, false])).toThrow(/finite score/)
		expect(() => computeAUC([0.1], [true, false])).toThrow(/finite score/)
	})
})

describe('computeLabelAUCs', () => {
	it('reads each label against the rest', () => {
		const distributions = Float64Array.of(0.9, 0.1, 0.2, 0.8, 0.6, 0.4)
		expect(computeLabelAUCs(distributions, [0, 1, 1], 2)).toStrictEqual([1, 1])
	})
})

describe('computeAccuracy', () => {
	it('counts the rows whose most probable label is theirs, the first label on a tie', () => {
		expect(computeAccuracy(Float64Array.of(0.9, 0.1, 0.6, 0.4), [0, 1], 2)).toBe(0.5)
		expect(computeAccuracy(Float64Array.of(0.5, 0.5, 0.5, 0.5), [0, 1], 2)).toBe(0.5)
	})
})

describe('selectPenalty', () => {
	it('keeps the highest AUC, the stronger penalty on a tie, and refuses no readings', () => {
		const tied = [
			{ penalty: 0.01, auc: 0.9 },
			{ penalty: 0.1, auc: 0.9 },
			{ penalty: 1, auc: 0.8 },
		]
		const better = [
			{ penalty: 1, auc: 0.5 },
			{ penalty: 0.001, auc: 0.7 },
		]
		expect(selectPenalty(tied)).toBe(0.1)
		expect(selectPenalty(better)).toBe(0.001)
		expect(() => selectPenalty([])).toThrow(/at least one strength/)
	})
})

describe('buildOperatingTable', () => {
	it('reads each positive score as a cutoff, falling, with the rows that reach it', () => {
		const marks = [true, false, true, false, false]
		expect(buildOperatingTable([0.9, 0.8, 0.7, 0.6, 0.2], marks)).toStrictEqual([
			{ cutoff: 0.9, caught: 1, mistaken: 0 },
			{ cutoff: 0.7, caught: 2, mistaken: 1 },
		])
	})

	it('merges tied positive scores into one point', () => {
		const table = buildOperatingTable([0.5, 0.5, 0.5], [true, true, false])
		expect(table).toStrictEqual([{ cutoff: 0.5, caught: 2, mistaken: 1 }])
	})
})

describe('computeCalibrationGradient', () => {
	it('reads a hand-computed gradient', () => {
		const parameters = new Float64Array(2)
		const gradient = computeCalibrationGradient(parameters, Float64Array.of(0, 0), [0], 2)
		expect(Array.from(gradient)).toStrictEqual([0, 0.5])
	})

	it('matches the finite differences of the calibration objective', () => {
		const logits = Float64Array.of(2, -1, 0.5, 0.3, 1.2, -0.7, -2, 0.1, 0.4)
		const labels = [0, 2, 1]
		const parameters = Float64Array.of(0.3, -0.2, 0.6)
		const gradient = computeCalibrationGradient(parameters, logits, labels, 3)
		const numeric = Array.from(parameters, (_, index) => {
			const up = Float64Array.from(parameters, (value, at) => (at === index ? value + 1e-6 : value))
			const down = Float64Array.from(parameters, (value, at) =>
				at === index ? value - 1e-6 : value,
			)
			const rise = computeCalibrationLoss(up, logits, labels, 3, CALIBRATION_PRIOR)
			const fall = computeCalibrationLoss(down, logits, labels, 3, CALIBRATION_PRIOR)
			return (rise - fall) / 2e-6
		})
		const gaps = numeric.map((value, index) => Math.abs(value - (gradient[index] ?? 0)))
		expect(Math.max(...gaps)).toBeLessThan(1e-7)
	})

	it('matches finite differences under strict arithmetic exponentiate', () => {
		const logits = Float64Array.of(2, -1, 0.5, 0.3, 1.2, -0.7, -2, 0.1, 0.4)
		const labels = [0, 2, 1]
		const parameters = Float64Array.of(0.3, -0.2, 0.6)
		const hostGradient = computeCalibrationGradient(parameters, logits, labels, 3, false)
		const strictGradient = computeCalibrationGradient(parameters, logits, labels, 3, true)
		const maxGap = Math.max(
			...Array.from(hostGradient, (value, index) => Math.abs(value - (strictGradient[index] ?? 0))),
		)
		expect(maxGap).toBeLessThan(1e-13)
	})
})

describe('fitCalibration', () => {
	it('recovers a temperature of 2 from rows whose labels follow the logistic of half their logit', () => {
		const grid = [-4, -2, 0, 2, 4]
		const pairs = grid.flatMap((logit) => {
			const positives = Math.round(100 / (1 + Math.exp(-logit / 2)))
			const labels = Array.from({ length: 100 }, (_, index) => (index < positives ? 0 : 1))
			return labels.map((label) => ({ logit, label }))
		})
		const logits = Float64Array.from(pairs.flatMap((pair) => [pair.logit, 0]))
		const calibration = fitCalibration(
			logits,
			pairs.map((pair) => pair.label),
			2,
		)
		const strictCalibration = fitCalibration(
			logits,
			pairs.map((pair) => pair.label),
			2,
			true,
		)
		expect(Math.abs(calibration.temperature - 2)).toBeLessThan(0.1)
		expect(calibration.bias[0]).toBe(0)
		expect(Math.abs(calibration.bias[1] ?? 1)).toBeLessThan(0.05)
		expect(Math.abs(strictCalibration.temperature - calibration.temperature)).toBeLessThan(1e-7)
		expect(Math.abs((strictCalibration.bias[1] ?? 0) - (calibration.bias[1] ?? 0))).toBeLessThan(
			1e-7,
		)
	})

	it('recovers the label frequency from flat logits and keeps a temperature of 1', () => {
		const labels = Array.from({ length: 1000 }, (_, index) => (index < 300 ? 0 : 1))
		const calibration = fitCalibration(new Float64Array(2000), labels, 2)
		const [share = 0] = computeDistributions(Float64Array.of(0, 0), 2, calibration, false)
		expect(calibration.temperature).toBe(1)
		expect(Math.abs(share - 0.3)).toBeLessThan(0.005)
	})
})

describe('computeDatasetDigest', () => {
	it('digests one JSON line per row, in row order, encoding group only when present', async () => {
		const rows = [
			{ state: 'a', label: 'b' },
			{ state: 'c', label: 'd' },
		]
		const expected = await digestBytes(UTF8_ENCODER.encode('["a","b"]\n["c","d"]'))
		expect(await computeDatasetDigest(rows)).toBe(expected)
		expect(await computeDatasetDigest(rows.toReversed())).not.toBe(expected)
		const grouped = [
			{ state: 'a', label: 'b', group: 'g1' },
			{ state: 'c', label: 'd' },
		]
		const expectedGrouped = await digestBytes(UTF8_ENCODER.encode('["a","b","g1"]\n["c","d"]'))
		expect(await computeDatasetDigest(grouped)).toBe(expectedGrouped)
		expect(await computeDatasetDigest(grouped)).not.toBe(expected)
	})
})

describe('computeHeadName', () => {
	it('names a head file by its digest', async () => {
		const bytes = Uint8Array.of(1, 2, 3)
		const name = await computeHeadName(bytes)
		expect(name).toBe(`${await digestBytes(bytes)}.gguf`)
		expect(name).toMatch(/^[0-9a-f]{64}\.gguf$/)
	})
})

describe('readTrainerRows', () => {
	const first = '{"state":"user: hi","label":"chatter"}'
	const second = '{"state":"user: no","label":"correction"}'
	const expected = [
		{ state: 'user: hi', label: 'chatter' },
		{ state: 'user: no', label: 'correction' },
	]

	it('reads rows from one chunk, from split chunks, and from a last line with no line feed', async () => {
		const split = iterateChunks(sliceChunks(`${first}\n\n${second}`, 9))
		const grouped = '{"state":"user: grouped","label":"chatter","group":"conv-9"}'
		expect(await readTrainerRows([`${first}\n${second}\n`])).toStrictEqual(expected)
		expect(await readTrainerRows(split)).toStrictEqual(expected)
		expect(await readTrainerRows([`${first}\r\n${second}`])).toStrictEqual(expected)
		expect(await readTrainerRows([`${grouped}\n`])).toStrictEqual([
			{ state: 'user: grouped', label: 'chatter', group: 'conv-9' },
		])
		expect(await readTrainerRows([''])).toStrictEqual([])
	})

	it('refuses a record that is not a row with the FORMAT code, naming its place', async () => {
		const text = `${first}\n{"state":"s","label":"l","id":1}\n`
		const error: unknown = await readTrainerRows([text]).catch((caught: unknown) => caught)
		expect(isInferError(error) && error.code).toBe('FORMAT')
		expect(isInferError(error) && error.message).toMatch(/^Record 2 carries "id"/)
	})

	it('rejects a line that is not JSON with the parser error', async () => {
		const error: unknown = await readTrainerRows(['{"state":\n']).catch((caught: unknown) => caught)
		expect(isNDJSONError(error) && error.code).toBe('SYNTAX')
	})

	it('rejects with the ABORT code when the signal aborts before the read or between chunks', async () => {
		const early: unknown = await readTrainerRows([first], AbortSignal.abort()).catch(
			(caught: unknown) => caught,
		)
		expect(isInferError(early) && early.code).toBe('ABORT')
		const controller = new AbortController()
		const chunks = iterateChunks([`${first}\n`, `${second}\n`], () => controller.abort())
		const late: unknown = await readTrainerRows(chunks, controller.signal).catch(
			(caught: unknown) => caught,
		)
		expect(isInferError(late) && late.code).toBe('ABORT')
	})
})

describe('readTrainerCSV', () => {
	it('reads state, label, and optional group columns with BOM, CRLF, quoted commas, blank lines, and empty input', () => {
		const csv = `${String.fromCodePoint(0xfeff)}state,label,group\r\n"user: hi, there",chatter,conv-1\r\n\r\n"user: ""refund""\nnow",refund,\r\n`
		expect(readTrainerCSV(csv)).toStrictEqual([
			{ state: 'user: hi, there', label: 'chatter', group: 'conv-1' },
			{ state: 'user: "refund"\nnow', label: 'refund' },
		])
		expect(readTrainerCSV('state,label\nuser: ok,fact')).toStrictEqual([
			{ state: 'user: ok', label: 'fact' },
		])
		expect(readTrainerCSV('state,label\n')).toStrictEqual([])
		expect(readTrainerCSV('')).toStrictEqual([])
	})

	it('maps custom columns and delimiters while ignoring unmapped columns', () => {
		const csv = 'id;prompt;category;thread\n1;user: hi;chatter;t-1\n2;user: pay;refund;\n'
		expect(
			readTrainerCSV(csv, {
				columns: { state: 'prompt', label: 'category', group: 'thread' },
				delimiter: ';',
			}),
		).toStrictEqual([
			{ state: 'user: hi', label: 'chatter', group: 't-1' },
			{ state: 'user: pay', label: 'refund' },
		])
		expect(
			readTrainerCSV('id,prompt,category\n1,user: ok,fact\n', {
				columns: { state: 'prompt', label: 'category' },
			}),
		).toStrictEqual([{ state: 'user: ok', label: 'fact' }])
	})

	it('refuses malformed CSV syntax, ragged rows, missing required headers, and extra default columns with FORMAT', () => {
		const cases = [
			'state,label\n"unterminated,chatter',
			'state,label\n"bad"quote,chatter',
			'state,label\nonly-one-cell',
			'state,state\na,b',
			'state,\na,b',
			'text,label\na,b',
			'state,label,extra\na,b,c',
		]
		for (const sample of cases) {
			const error = captureError(() => readTrainerCSV(sample))
			expect(isInferError(error) && error.code).toBe('FORMAT')
		}
		const missingGroup = captureError(() =>
			readTrainerCSV('state,label\na,b', { columns: { group: 'thread' } }),
		)
		expect(isInferError(missingGroup) && missingGroup.code).toBe('FORMAT')
	})

	it('refuses invalid delimiters, duplicate or empty column mappings, and non-string input with ARGUMENT', () => {
		const badDelimiter = captureError(() => readTrainerCSV('state,label\na,b', { delimiter: ',,' }))
		expect(isInferError(badDelimiter) && badDelimiter.code).toBe('ARGUMENT')
		const duplicateColumns = captureError(() =>
			readTrainerCSV('a,b\n1,2', { columns: { state: 'a', label: 'a' } }),
		)
		expect(isInferError(duplicateColumns) && duplicateColumns.code).toBe('ARGUMENT')
		const emptyColumn = captureError(() =>
			readTrainerCSV('state,label\na,b', { columns: { state: '' } }),
		)
		expect(isInferError(emptyColumn) && emptyColumn.code).toBe('ARGUMENT')
		const extraOptionKey = captureError(() =>
			readTrainerCSV('state,label\na,b', {
				columns: Object.assign({ state: 'state', label: 'label' }, { unknown: 'x' }),
			}),
		)
		expect(isInferError(extraOptionKey) && extraOptionKey.code).toBe('ARGUMENT')
		const extraTopKey = captureError(() =>
			Reflect.apply(readTrainerCSV, undefined, ['state,label\na,b', JSON.parse('{"unknown":"x"}')]),
		)
		expect(isInferError(extraTopKey) && extraTopKey.code).toBe('ARGUMENT')
		const throwingDelimiter = Object.defineProperty({}, 'delimiter', {
			enumerable: true,
			get(): string {
				throw new Error('delimiter getter threw')
			},
		})
		const getterDelimiter = captureError(() =>
			Reflect.apply(readTrainerCSV, undefined, ['state,label\na,b', throwingDelimiter]),
		)
		expect(isInferError(getterDelimiter) && getterDelimiter.code).toBe('ARGUMENT')
	})
})

describe('inferAnswerLabel', () => {
	it('reads the option, the level index, or the noul side that holds the greatest probability', () => {
		const choice: JudgeAnswer = {
			form: 'choice',
			probabilities: { refund: 0.2, chatter: 0.1, fact: 0.7 },
		}
		const sorted: JudgeAnswer = {
			form: 'choice',
			probabilities: { chatter: 0.1, fact: 0.7, refund: 0.2 },
		}
		expect(inferAnswerLabel(choice)).toBe('fact')
		expect(inferAnswerLabel(sorted)).toBe('fact')
		expect(inferAnswerLabel({ form: 'score', probabilities: [0.1, 0.6, 0.3] })).toBe('1')
		expect(inferAnswerLabel({ form: 'score', probabilities: [0, 0, 1] })).toBe('2')
		expect(inferAnswerLabel({ form: 'noul', noul: 0.9 })).toBe('true')
		expect(inferAnswerLabel({ form: 'noul', noul: 0.5000001 })).toBe('true')
		expect(inferAnswerLabel({ form: 'noul', noul: 0.4999999 })).toBe('false')
		expect(inferAnswerLabel({ form: 'noul', noul: 0 })).toBe('false')
	})

	it('reads no label when candidates share the greatest probability or none holds it', () => {
		const tie: JudgeAnswer = {
			form: 'choice',
			probabilities: { refund: 0.4, chatter: 0.4, fact: 0.2 },
		}
		expect(inferAnswerLabel(tie)).toBeUndefined()
		expect(inferAnswerLabel({ form: 'score', probabilities: [0.1, 0.45, 0.45] })).toBeUndefined()
		expect(inferAnswerLabel({ form: 'noul', noul: 0.5 })).toBeUndefined()
		expect(inferAnswerLabel({ form: 'noul', noul: Number.NaN })).toBeUndefined()
		expect(inferAnswerLabel({ form: 'score', probabilities: [Number.NaN, 0.5] })).toBeUndefined()
	})

	it("throws agent's PROTOCOL error for a choice of one candidate", () => {
		const single: JudgeAnswer = { form: 'choice', probabilities: { only: 1 } }
		const error = captureError(() => inferAnswerLabel(single))
		expect(isJudgeError(error) && error.code).toBe('PROTOCOL')
	})
})

describe('collectJudgmentRows', () => {
	const judgments = JUDGMENT_CASES.map((judgmentCase) => buildJudgment(judgmentCase))

	it('reads a noul question its key order aside, counting its refusal and its tie', () => {
		expect(collectJudgmentRows(judgments, { question: REFUND_QUESTION })).toStrictEqual({
			rows: [
				{ state: 'user: refund me', label: 'true' },
				{ state: 'user: hello', label: 'false' },
				{ state: 'user: return it', label: 'true' },
			],
			refusals: 1,
			ties: 1,
		})
	})

	it('reads a choice question its key and criteria order aside, counting its tie', () => {
		expect(collectJudgmentRows(judgments, { question: TOPIC_QUESTION })).toStrictEqual({
			rows: [
				{ state: 'user: money back', label: 'refund' },
				{ state: 'user: it is blue', label: 'fact' },
			],
			refusals: 0,
			ties: 1,
		})
	})

	it('reads a score question as level indexes, counting its refusal and its tie', () => {
		expect(collectJudgmentRows(judgments, { question: SEVERITY_QUESTION })).toStrictEqual({
			rows: [
				{ state: 'user: the site is down', label: '2' },
				{ state: 'user: a typo on the page', label: '0' },
			],
			refusals: 1,
			ties: 1,
		})
	})

	it('excludes a record whose question differs in one criterion, and reads that question alone', () => {
		const changed = JUDGMENT_CASES[4]?.question ?? REFUND_QUESTION
		const rows = collectJudgmentRows(judgments, { question: REFUND_QUESTION }).rows
		expect(rows.map((row) => row.state)).not.toContain('user: money back')
		expect(collectJudgmentRows(judgments, { question: changed })).toStrictEqual({
			rows: [{ state: 'user: money back', label: 'true' }],
			refusals: 0,
			ties: 0,
		})
		expect(collectJudgmentRows(judgments, { question: CHOICE_QUESTION })).toStrictEqual({
			rows: [],
			refusals: 0,
			ties: 0,
		})
	})

	it('keeps only the records the filter keeps, before it counts', () => {
		const recorder = createRecorder<readonly [string]>()
		const reviewed = collectJudgmentRows(judgments, {
			question: REFUND_QUESTION,
			filter: (judgment) => {
				recorder.handler(judgment.state)
				return judgment.model === 'reviewer'
			},
		})
		expect(reviewed).toStrictEqual({
			rows: [{ state: 'user: return it', label: 'true' }],
			refusals: 0,
			ties: 0,
		})
		expect(recorder.calls.map(([state]) => state)).toStrictEqual([
			'user: refund me',
			'user: hello',
			'user: nice day',
			'user: thanks',
			'user: return it',
		])
	})

	it('refuses an answer of another form, or a choice key the criteria lack, naming the record', () => {
		const choice = buildJudgment({
			id: 'refund',
			question: REFUND_QUESTION,
			state: 'user: refund me',
			answer: { form: 'choice', probabilities: { true: 0.9, false: 0.1 } },
		})
		const stray = buildJudgment({
			id: 'topic',
			question: TOPIC_QUESTION,
			state: 'user: money back',
			answer: { form: 'choice', probabilities: { refund: 0.8, chatter: 0.1, price: 0.1 } },
		})
		const form = captureError(() =>
			collectJudgmentRows([...judgments, choice], { question: REFUND_QUESTION }),
		)
		const key = captureError(() => collectJudgmentRows([stray], { question: TOPIC_QUESTION }))
		expect(isInferError(form) && form.code).toBe('ARGUMENT')
		expect(isInferError(form) && form.context?.['judgment']).toBe(judgments.length)
		expect(isInferError(form) && form.message).toMatch(/^The judgment at index 13, "refund", /)
		expect(isInferError(key) && key.code).toBe('ARGUMENT')
		expect(isInferError(key) && key.message).toMatch(/does not fit its choice question/)
		expect(collectJudgmentRows([choice], { question: TOPIC_QUESTION }).rows).toStrictEqual([])
	})

	it('refuses a value that is not a judge question and a filter that is not a function', () => {
		const narrow: JudgeQuestion = { form: 'choice', criteria: { only: null } }
		const question = captureError(() => collectJudgmentRows(judgments, { question: narrow }))
		const options = { question: REFUND_QUESTION, filter: 'reviewer' }
		const filter = captureError(() => Reflect.apply(collectJudgmentRows, undefined, [[], options]))
		expect(isInferError(question) && question.code).toBe('ARGUMENT')
		expect(isInferError(question) && question.message).toMatch(/is not a judge question/)
		expect(isInferError(filter) && filter.code).toBe('ARGUMENT')
		expect(isInferError(filter) && filter.message).toMatch(/filter is a function/)
	})

	it('reads an empty list as no rows, and leaves the records unchanged', () => {
		const before = JSON.stringify(judgments)
		collectJudgmentRows(judgments, { question: REFUND_QUESTION })
		expect(collectJudgmentRows([], { question: REFUND_QUESTION })).toStrictEqual({
			rows: [],
			refusals: 0,
			ties: 0,
		})
		expect(JSON.stringify(judgments)).toBe(before)
	})
})

describe('traceHead', () => {
	it('reconstructs token vectors in Float64, sums shares to logits, and matches Head.predict', async () => {
		const realBackbone = await createBackbone(new MemorySource(buildTinyBase()), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const dimension = realBackbone.architecture.dimension
			const weights = {
				matrix: Float32Array.from({ length: 2 * dimension }, (_, index) => Math.sin(index + 1)),
				bias: Float32Array.of(0.35, -0.2),
				mean: Float32Array.from({ length: dimension }, (_, index) => 0.1 * Math.cos(index)),
				scale: Float32Array.from({ length: dimension }, (_, index) => 1 + 0.2 * (index % 3)),
			}
			const record = {
				base: realBackbone.digest,
				depth: 2,
				pooling: 'mean' as const,
				signature: '1'.repeat(64),
				labels: ['admit', 'refuse'],
				calibration: { temperature: 1.25, bias: [0, -0.15] },
				dataset: '2'.repeat(64),
				seed: 0,
				metrics: { auc: 1 },
			}
			const head = await createHead(new MemorySource(buildHeadGGUF(record, weights)), {
				backbone: realBackbone,
			})
			const state = 'vessel=cargo; clearance=valid'
			const trace = await traceHead({ backbone: realBackbone, record, weights, state })
			const predicted = head.predict(trace.embedding)
			const reconstructed = [0, 1].map(
				(label) =>
					(weights.bias[label] ?? 0) +
					trace.tokens.reduce((sum, token) => sum + (token.shares[label] ?? 0), 0),
			)
			const maxGap = Math.max(
				...reconstructed.map((value, label) => Math.abs(value - (trace.logits[label] ?? 0))),
			)
			expect(trace.labels).toStrictEqual(['admit', 'refuse'])
			expect(trace.tokens).toHaveLength(realBackbone.tokenizer.encode(state).length)
			expect(trace.tokens.map((token) => token.text).join('')).toBe(state)
			expect(maxGap).toBeLessThanOrEqual(1e-4)
			expect(trace.probabilities).toStrictEqual(predicted)
		} finally {
			await realBackbone.destroy()
		}
	})

	it('reconstructs exact known token vectors and flags a corrupted prefix control', async () => {
		const u0 = [1.5, -0.5]
		const u1 = [-0.5, 2.5]
		const u2 = [2.0, 1.0]
		const e1 = Float32Array.of(u0[0] ?? 0, u0[1] ?? 0)
		const e2 = Float32Array.of(((u0[0] ?? 0) + (u1[0] ?? 0)) / 2, ((u0[1] ?? 0) + (u1[1] ?? 0)) / 2)
		const e3 = Float32Array.of(
			((u0[0] ?? 0) + (u1[0] ?? 0) + (u2[0] ?? 0)) / 3,
			((u0[1] ?? 0) + (u1[1] ?? 0) + (u2[1] ?? 0)) / 3,
		)
		const tableBackbone = createTableBackbone([
			['a', e1],
			['ab', e2],
			['abc', e3],
		])
		const weights = {
			matrix: Float32Array.of(1.2, -0.8, 0, 0),
			bias: Float32Array.of(0.4, 0),
			mean: Float32Array.of(0.5, 0.5),
			scale: Float32Array.of(2, 4),
		}
		const record = {
			base: TABLE_DIGEST,
			depth: 1,
			pooling: 'mean' as const,
			signature: '1'.repeat(64),
			labels: ['true', 'false'],
			calibration: { temperature: 1, bias: [0, 0] },
			dataset: '2'.repeat(64),
			seed: 0,
			metrics: { auc: 1 },
		}
		const trace = await traceHead({ backbone: tableBackbone, record, weights, state: 'abc' })
		expect(Array.from(trace.tokens[0]?.vector ?? [])).toStrictEqual([1.5, -0.5])
		expect(Array.from(trace.tokens[1]?.vector ?? [])).toStrictEqual([-0.5, 2.5])
		expect(Array.from(trace.tokens[2]?.vector ?? [])).toStrictEqual([2.0, 1.0])
		const sum0 =
			(weights.bias[0] ?? 0) + trace.tokens.reduce((sum, token) => sum + (token.shares[0] ?? 0), 0)
		expect(Math.abs(sum0 - (trace.logits[0] ?? 0))).toBeLessThan(1e-12)

		// Planted negative control: corrupting prefix e3 breaks identity against the clean full embedding.
		const corrupted = createTableBackbone([
			['a', e1],
			['ab', e2],
			['abc', Float32Array.of(9.0, -9.0)],
		])
		const shifted = await traceHead({ backbone: corrupted, record, weights, state: 'abc' })
		const shiftedSum0 =
			(weights.bias[0] ?? 0) +
			shifted.tokens.reduce((sum, token) => sum + (token.shares[0] ?? 0), 0)
		expect(Math.abs(shiftedSum0 - (trace.logits[0] ?? 0))).toBeGreaterThan(1)
	})

	it('refuses mismatched base, empty or oversized state, bad shapes, and aborted signals', async () => {
		const tableBackbone = createTableBackbone([['a', Float32Array.of(1, 2)]], {
			layers: 2,
			limit: 2,
		})
		const weights = {
			matrix: Float32Array.of(1, 1, 0, 0),
			bias: Float32Array.of(0, 0),
			mean: Float32Array.of(0, 0),
			scale: Float32Array.of(1, 1),
		}
		const record = {
			base: TABLE_DIGEST,
			depth: 1,
			pooling: 'mean' as const,
			signature: '1'.repeat(64),
			labels: ['true', 'false'],
			calibration: { temperature: 1, bias: [0, 0] },
			dataset: '2'.repeat(64),
			seed: 0,
			metrics: { auc: 1 },
		}
		const binding: unknown = await traceHead({
			backbone: tableBackbone,
			record: { ...record, base: 'ff'.repeat(32) },
			weights,
			state: 'a',
		}).catch((caught: unknown) => caught)
		const empty: unknown = await traceHead({
			backbone: tableBackbone,
			record,
			weights,
			state: '',
		}).catch((caught: unknown) => caught)
		const over: unknown = await traceHead({
			backbone: tableBackbone,
			record,
			weights,
			state: 'abc',
		}).catch((caught: unknown) => caught)
		const aborted: unknown = await traceHead({
			backbone: tableBackbone,
			record,
			weights,
			state: 'a',
			signal: AbortSignal.abort(),
		}).catch((caught: unknown) => caught)
		const badDepth: unknown = await traceHead({
			backbone: tableBackbone,
			record: { ...record, depth: 5 },
			weights,
			state: 'a',
		}).catch((caught: unknown) => caught)
		const badScale: unknown = await traceHead({
			backbone: tableBackbone,
			record,
			weights: { ...weights, scale: Float32Array.of(0, 1) },
			state: 'a',
		}).catch((caught: unknown) => caught)
		expect(isInferError(binding) && binding.code).toBe('BINDING')
		expect(isInferError(empty) && empty.code).toBe('ARGUMENT')
		expect(isInferError(over) && over.code).toBe('ARGUMENT')
		expect(isInferError(aborted) && aborted.code).toBe('ABORT')
		expect(isInferError(badDepth) && badDepth.code).toBe('ARGUMENT')
		expect(isInferError(badScale) && badScale.code).toBe('ARGUMENT')
	})

	it('refuses non-finite matrix, bias, mean, scale, and calibration biases before running embeds', async () => {
		const embeds = createRecorder<readonly [string]>()
		const tableBackbone = createTableBackbone([['a', Float32Array.of(1, 2)]], {
			layers: 2,
			limit: 2,
			record: embeds.handler,
		})
		const weights = {
			matrix: Float32Array.of(1, 1, 0, 0),
			bias: Float32Array.of(0, 0),
			mean: Float32Array.of(0, 0),
			scale: Float32Array.of(1, 1),
		}
		const record = {
			base: TABLE_DIGEST,
			depth: 1,
			pooling: 'mean' as const,
			signature: '1'.repeat(64),
			labels: ['true', 'false'],
			calibration: { temperature: 1, bias: [0, 0] },
			dataset: '2'.repeat(64),
			seed: 0,
			metrics: { auc: 1 },
		}
		const invalidCases = [
			{ record, weights: { ...weights, matrix: Float32Array.of(Number.NaN, 1, 0, 0) } },
			{ record, weights: { ...weights, bias: Float32Array.of(Number.POSITIVE_INFINITY, 0) } },
			{ record, weights: { ...weights, mean: Float32Array.of(Number.NEGATIVE_INFINITY, 0) } },
			{ record, weights: { ...weights, scale: Float32Array.of(Number.NaN, 1) } },
			{
				record: { ...record, calibration: { temperature: 1, bias: [0, Number.NaN] } },
				weights,
			},
			{
				record: { ...record, calibration: { temperature: 1, bias: [Number.POSITIVE_INFINITY, 0] } },
				weights,
			},
		]
		for (const candidate of invalidCases) {
			const outcome = await captureProduction(() =>
				traceHead({ backbone: tableBackbone, ...candidate, state: 'a' }),
			)
			expect(extractCode(outcome)).toBe('ARGUMENT')
		}
		expect(embeds.count).toBe(0)
	})

	it('uses single-pass backbone prefixes with embed parity under 1e-6 and catches planted divisor or depth controls', async () => {
		const realBackbone = await createBackbone(new MemorySource(buildTinyBase()), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const dimension = realBackbone.architecture.dimension
			const weights = {
				matrix: Float32Array.from({ length: 2 * dimension }, (_, index) => Math.sin(index + 1)),
				bias: Float32Array.of(0.35, -0.2),
				mean: Float32Array.from({ length: dimension }, (_, index) => 0.1 * Math.cos(index)),
				scale: Float32Array.from({ length: dimension }, (_, index) => 1 + 0.2 * (index % 3)),
			}
			const record = {
				base: realBackbone.digest,
				depth: 2,
				pooling: 'mean' as const,
				signature: '1'.repeat(64),
				labels: ['admit', 'refuse'],
				calibration: { temperature: 1.25, bias: [0, -0.15] },
				dataset: '2'.repeat(64),
				seed: 0,
				metrics: { auc: 1 },
			}
			const state = 'vessel=cargo; clearance=valid'
			const prefixCalls = createRecorder<readonly [number, number | undefined]>()
			const embedCalls = createRecorder<readonly [number]>()
			const tracked = wrapBackbonePrefixes(realBackbone, {
				mode: 'delegate',
				onEmbed: embedCalls.handler,
				onPrefixes: prefixCalls.handler,
			})
			const embedOnly = wrapBackbonePrefixes(realBackbone, { mode: 'omit' })
			const fastTrace = await traceHead({ backbone: tracked, record, weights, state })
			const slowTrace = await traceHead({ backbone: embedOnly, record, weights, state })
			const tokenCount = realBackbone.tokenizer.encode(state).length
			expect(prefixCalls.calls).toStrictEqual([[tokenCount, 2]])
			expect(embedCalls.count).toBe(0)
			const embeddingGap = Math.max(
				...Array.from(fastTrace.embedding, (value, index) =>
					Math.abs(value - (slowTrace.embedding[index] ?? 0)),
				),
			)
			const vectorGap = Math.max(
				...fastTrace.tokens.flatMap((token, tokenIndex) =>
					Array.from(token.vector, (value, col) =>
						Math.abs(value - (slowTrace.tokens[tokenIndex]?.vector[col] ?? 0)),
					),
				),
			)
			const identityGap = Math.max(
				...[0, 1].map((label) => {
					const summed =
						(weights.bias[label] ?? 0) +
						fastTrace.tokens.reduce((sum, token) => sum + (token.shares[label] ?? 0), 0)
					return Math.abs(summed - (fastTrace.logits[label] ?? 0))
				}),
			)
			expect(embeddingGap).toBeLessThanOrEqual(1e-6)
			expect(vectorGap).toBeLessThanOrEqual(1e-6)
			expect(identityGap).toBeLessThanOrEqual(1e-5)

			// Planted negative control 1: drop the 1/(t+1) prefix divisor from packed prefix vectors.
			const droppedDivisor = wrapBackbonePrefixes(realBackbone, { mode: 'dropDivisor' })
			const brokenDivisorTrace = await traceHead({
				backbone: droppedDivisor,
				record,
				weights,
				state,
			})
			const divisorLogitGap = Math.max(
				...[0, 1].map((label) =>
					Math.abs((brokenDivisorTrace.logits[label] ?? 0) - (slowTrace.logits[label] ?? 0)),
				),
			)
			expect(divisorLogitGap).toBeGreaterThan(1)

			// Planted negative control 2: swap depth from 2 to 1 inside prefixes.
			const swappedDepth = wrapBackbonePrefixes(realBackbone, { mode: 'swapDepth' })
			const swappedDepthTrace = await traceHead({
				backbone: swappedDepth,
				record,
				weights,
				state,
			})
			const depthGap = Math.max(
				...Array.from(swappedDepthTrace.embedding, (value, index) =>
					Math.abs(value - (slowTrace.embedding[index] ?? 0)),
				),
			)
			expect(depthGap).toBeGreaterThan(1e-3)

			// Refuses mismatched packed length from prefixes with ARGUMENT.
			const shortPrefixes = wrapBackbonePrefixes(realBackbone, { mode: 'short' })
			const badLength = await captureProduction(() =>
				traceHead({ backbone: shortPrefixes, record, weights, state }),
			)
			expect(extractCode(badLength)).toBe('ARGUMENT')
		} finally {
			await realBackbone.destroy()
		}
	})
})

describe('countFlips', () => {
	it('partitions kept, negative, positive, wrong, and changed with exact indexes', () => {
		const result = countFlips({
			expected: ['a', 'b', 'c', 'd', 'e'],
			before: ['a', 'b', 'x', 'x', 'x'],
			after: ['a', 'y', 'c', 'x', 'y'],
		})
		expect(result.total).toBe(5)
		expect([
			result.kept,
			result.negative,
			result.positive,
			result.wrong,
			result.changed,
		]).toStrictEqual([1, 1, 1, 2, 3])
		expect(result.indexes).toStrictEqual({
			kept: [0],
			negative: [1],
			positive: [2],
			wrong: [3, 4],
			changed: [1, 2, 4],
		})
		expect(result.kept + result.negative + result.positive + result.wrong).toBe(result.total)
		expect(result.rate).toBe(0.2)
	})

	it('computes the exact 95% one-sided rule-of-three bound at zero flips and Wilson bound when negative > 0', () => {
		const expected = Array.from({ length: 160 }, (_, index) =>
			index % 2 === 0 ? 'admit' : 'refuse',
		)
		const zero = countFlips({ expected, before: expected, after: expected })
		expect(zero.negative).toBe(0)
		expect(zero.rate).toBe(0)
		expect(zero.bound).toBe(0.01875)

		const small = countFlips({ expected: ['a', 'b'], before: ['a', 'b'], after: ['a', 'b'] })
		expect(small.bound).toBe(1)

		// Planted negative control: one right -> wrong flip shifts negative count and Wilson upper bound.
		const plantedAfter = expected.map((label, index) =>
			index === 0 ? (label === 'admit' ? 'refuse' : 'admit') : label,
		)
		const planted = countFlips({ expected, before: expected, after: plantedAfter })
		expect(planted.negative).toBe(1)
		expect(planted.indexes.negative).toStrictEqual([0])
		expect(planted.rate).toBe(1 / 160)
		expect(planted.bound).toBeGreaterThan(0.01875)
		expect(planted.bound).toBeCloseTo(0.027525, 5)
	})

	it('refuses empty or mismatched-length arrays with the ARGUMENT code', () => {
		const empty = captureError(() => countFlips({ expected: [], before: [], after: [] }))
		const shortBefore = captureError(() =>
			countFlips({ expected: ['a', 'b'], before: ['a'], after: ['a', 'b'] }),
		)
		const shortAfter = captureError(() =>
			countFlips({ expected: ['a', 'b'], before: ['a', 'b'], after: ['a'] }),
		)
		expect(isInferError(empty) && empty.code).toBe('ARGUMENT')
		expect(isInferError(shortBefore) && shortBefore.code).toBe('ARGUMENT')
		expect(isInferError(shortAfter) && shortAfter.code).toBe('ARGUMENT')
	})
})

describe('resolveFlipWagerOptions', () => {
	it('fills omitted fields with flip-wager defaults and preserves explicit valid values', () => {
		expect(resolveFlipWagerOptions()).toStrictEqual({
			rate: FLIP_WAGER_RATE,
			alpha: FLIP_WAGER_ALPHA,
			batch: FLIP_WAGER_BATCH,
		})
		expect(resolveFlipWagerOptions({ rate: 0.05, batch: 4 })).toStrictEqual({
			rate: 0.05,
			alpha: FLIP_WAGER_ALPHA,
			batch: 4,
		})
	})

	it('refuses invalid wager values, extra keys, and throwing getters with the ARGUMENT code', () => {
		const throwingGetter = Object.defineProperty({}, 'rate', {
			enumerable: true,
			get(): number {
				throw new Error('getter threw')
			},
		})
		const invalidCases = [
			captureError(() => resolveFlipWagerOptions({ rate: 0 })),
			captureError(() => resolveFlipWagerOptions({ alpha: 1 })),
			captureError(() => resolveFlipWagerOptions({ batch: 0 })),
			captureError(() => resolveFlipWagerOptions(JSON.parse('{"extra":1}'))),
			captureError(() => resolveFlipWagerOptions(JSON.parse('"bad"'))),
			captureError(() => resolveFlipWagerOptions(throwingGetter)),
		]
		expect(invalidCases.map((err) => (isInferError(err) ? err.code : undefined))).toStrictEqual([
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
		])
	})
})

describe('checkAdapterScaleEvaluation', () => {
	it('returns an owned copy of valid predictions and optional score', () => {
		const source = ['met', 'unmet']
		const checked = checkAdapterScaleEvaluation({ predictions: source, score: 0.75 }, 2, 0.5)
		source.push('extra')
		expect(checked).toStrictEqual({ predictions: ['met', 'unmet'], score: 0.75 })
		const withoutScore = checkAdapterScaleEvaluation({ predictions: ['met'] }, 1, 1)
		expect(withoutScore).toStrictEqual({ predictions: ['met'] })
		expect('score' in withoutScore).toBe(false)
	})

	it('refuses wrong counts, non-string predictions, non-records, and non-finite scores with the ARGUMENT code', () => {
		const invalidCases = [
			captureError(() => checkAdapterScaleEvaluation(null, 1, 0.5)),
			captureError(() => checkAdapterScaleEvaluation({ predictions: ['met'] }, 2, 0.5)),
			captureError(() => checkAdapterScaleEvaluation({ predictions: [1] }, 1, 0.5)),
			captureError(() =>
				checkAdapterScaleEvaluation({ predictions: ['met'], score: Number.NaN }, 1, 0.5),
			),
		]
		expect(invalidCases.map((err) => (isInferError(err) ? err.code : undefined))).toStrictEqual([
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
		])
	})
})

describe('advanceFlipWager', () => {
	it('stakes the Kelly fraction of the half-count estimate on the first row and rejects on one flip', () => {
		const flipped = advanceFlipWager(FLIP_WAGER_START, true)
		const kept = advanceFlipWager(FLIP_WAGER_START, false)
		// The first stake makes the wealth factor 0.5 / rate on a flip and 0.5 / (1 - rate) otherwise.
		expect([flipped.rows, flipped.negative, flipped.rejected]).toStrictEqual([1, 1, true])
		expect(flipped.evidence).toBeCloseTo(Math.log(0.5 / FLIP_WAGER_RATE), 12)
		expect([kept.rows, kept.negative, kept.rejected]).toStrictEqual([1, 0, false])
		expect(kept.evidence).toBeCloseTo(Math.log(0.5 / (1 - FLIP_WAGER_RATE)), 12)
		expect(FLIP_WAGER_START).toStrictEqual({ rows: 0, negative: 0, evidence: 0, rejected: false })
		expect(Object.isFrozen(FLIP_WAGER_START)).toBe(true)
	})

	it('reads the rate and alpha options: a stricter alpha holds and a half rate stakes nothing', () => {
		const strict = advanceFlipWager(FLIP_WAGER_START, true, { alpha: 0.01 })
		const even = advanceFlipWager(FLIP_WAGER_START, true, { rate: 0.5 })
		expect(strict.rejected).toBe(false)
		expect(strict.evidence).toBeCloseTo(Math.log(0.5 / FLIP_WAGER_RATE), 12)
		expect(even).toStrictEqual({ rows: 1, negative: 1, evidence: 0, rejected: false })
	})

	it('freezes a rejected wager and returns that same state for every later row', () => {
		const rejected = advanceFlipWager(FLIP_WAGER_START, true)
		expect(advanceFlipWager(rejected, false)).toBe(rejected)
		expect(advanceFlipWager(rejected, true)).toBe(rejected)
	})

	it('refuses a malformed wager, a non-boolean observation, or out-of-range options with the ARGUMENT code', () => {
		const malformed = captureError(() =>
			advanceFlipWager({ rows: 1, negative: 2, evidence: 0, rejected: false }, true),
		)
		const observation = captureError(() => advanceFlipWager(FLIP_WAGER_START, JSON.parse('1')))
		const alpha = captureError(() => advanceFlipWager(FLIP_WAGER_START, true, { alpha: 1 }))
		const rate = captureError(() => advanceFlipWager(FLIP_WAGER_START, true, { rate: 0 }))
		expect(
			[malformed, observation, alpha, rate].map((err) =>
				isInferError(err) ? err.code : undefined,
			),
		).toStrictEqual(['ARGUMENT', 'ARGUMENT', 'ARGUMENT', 'ARGUMENT'])
	})

	it('keeps the anytime Type-I rate at or under alpha across 2000 runs at the tolerated flip rate', () => {
		const random = seededRandom(101)
		const runs = Array.from({ length: 2000 }, () =>
			Array.from({ length: 160 }, () => random() < FLIP_WAGER_RATE),
		)
		const rejected = runs.filter(
			(flips) =>
				flips.reduce((wager, flipped) => advanceFlipWager(wager, flipped), FLIP_WAGER_START)
					.rejected,
		)
		// Control: the same flips bet against a rate below the truth must reject far above alpha.
		const control = runs
			.slice(0, 500)
			.filter(
				(flips) =>
					flips.reduce(
						(wager, flipped) => advanceFlipWager(wager, flipped, { rate: 0.005 }),
						FLIP_WAGER_START,
					).rejected,
			)
		expect(rejected.length / runs.length).toBeLessThanOrEqual(FLIP_WAGER_ALPHA)
		expect(control.length / 500).toBeGreaterThan(FLIP_WAGER_ALPHA)
	})

	it('rejects a 0.15 flip rate in at least 95% of 2000 runs within 40 rows on average', () => {
		const random = seededRandom(202)
		const wagers = Array.from({ length: 2000 }, () =>
			Array.from({ length: 160 }, () => random() < 0.15).reduce(
				(wager, flipped) => advanceFlipWager(wager, flipped),
				FLIP_WAGER_START,
			),
		)
		const rejected = wagers.filter((wager) => wager.rejected)
		const mean = rejected.reduce((sum, wager) => sum + wager.rows, 0) / rejected.length
		expect(rejected.length / wagers.length).toBeGreaterThanOrEqual(0.95)
		expect(mean).toBeLessThanOrEqual(40)
		expect(mean).toBeGreaterThanOrEqual(1)
	})
})

describe('countChanges', () => {
	it('counts unchanged and changed decisions with exact shifted indexes and rate', () => {
		const same = countChanges({ before: ['a', 'b', 'c'], after: ['a', 'b', 'c'] })
		const shifted = countChanges({ before: ['a', 'b', 'c', 'd'], after: ['a', 'x', 'c', 'y'] })
		expect(same).toStrictEqual({ total: 3, unchanged: 3, changed: 0, rate: 0, indexes: [] })
		expect(shifted).toStrictEqual({
			total: 4,
			unchanged: 2,
			changed: 2,
			rate: 0.5,
			indexes: [1, 3],
		})
	})

	it('records optional BF16, Q8_0, and Q4_K_M precision formats and refuses unsupported format tags', () => {
		const compared = countChanges({
			before: ['met', 'unmet', 'met'],
			after: ['met', 'met', 'met'],
			formats: { before: 'BF16', after: 'Q8_0' },
		})
		expect(compared).toStrictEqual({
			total: 3,
			unchanged: 2,
			changed: 1,
			rate: 1 / 3,
			indexes: [1],
			formats: { before: 'BF16', after: 'Q8_0' },
		})
		const q4 = countChanges({
			before: ['met', 'unmet'],
			after: ['unmet', 'unmet'],
			formats: { before: 'BF16', after: 'Q4_K_M' },
		})
		expect(q4.formats).toStrictEqual({ before: 'BF16', after: 'Q4_K_M' })
		const invalid = captureError(() =>
			Reflect.apply(countChanges, undefined, [
				{ before: ['a'], after: ['a'], formats: { before: 'BF16', after: 'F32' } },
			]),
		)
		expect(isInferError(invalid) && invalid.code).toBe('ARGUMENT')
	})

	it('refuses empty or mismatched-length arrays with the ARGUMENT code', () => {
		const empty = captureError(() => countChanges({ before: [], after: [] }))
		const mismatch = captureError(() => countChanges({ before: ['a', 'b'], after: ['a'] }))
		expect(isInferError(empty) && empty.code).toBe('ARGUMENT')
		expect(isInferError(mismatch) && mismatch.code).toBe('ARGUMENT')
	})
})

describe('checkRowProvenance', () => {
	const localProvenance = {
		source: 'local-reason-berth',
		licence: 'MIT',
		generator: 'orkestrel-reason-local',
		date: '2026-11-30',
		digest: 'a'.repeat(64),
	}

	it('admits complete local provenance carrying source, licence, generator, date, and digest', () => {
		expect(() => checkRowProvenance(localProvenance)).not.toThrow()
	})

	it.each(['source', 'licence', 'generator', 'date', 'digest'] as const)(
		'refuses blank or missing %s with the ARGUMENT code',
		(field) => {
			const blank = captureError(() => checkRowProvenance({ ...localProvenance, [field]: '   ' }))
			const omitted = Object.fromEntries(
				Object.entries(localProvenance).filter(([key]) => key !== field),
			)
			const missing = captureError(() => Reflect.apply(checkRowProvenance, undefined, [omitted]))
			expect(isInferError(blank) && blank.code).toBe('ARGUMENT')
			expect(isInferError(blank) && blank.context).toStrictEqual({ field })
			expect(isInferError(missing) && missing.code).toBe('ARGUMENT')
			expect(isInferError(missing) && missing.context).toStrictEqual({ field })
		},
	)

	it.each([
		['anthropic', 'Anthropic-API'],
		['openai', 'OpenAI-batch'],
		['google', 'Google-Vertex'],
		['xai', 'xAI-api'],
		['claude', 'Claude-Sonnet'],
		['gpt-', 'GPT-4o'],
		['gemini', 'Gemini-Pro'],
		['grok', 'Grok-3'],
		['chatgpt', 'ChatGPT-Export'],
	])('refuses hosted marker %s case-insensitively across provenance fields', (marker, label) => {
		const inGenerator = captureError(() =>
			checkRowProvenance({ ...localProvenance, generator: label }),
		)
		const inSource = captureError(() => checkRowProvenance({ ...localProvenance, source: label }))
		expect(isInferError(inGenerator) && inGenerator.code).toBe('ARGUMENT')
		expect(isInferError(inGenerator) && inGenerator.context).toStrictEqual({
			field: 'generator',
			marker,
		})
		expect(isInferError(inSource) && inSource.code).toBe('ARGUMENT')
		expect(isInferError(inSource) && inSource.context).toStrictEqual({ field: 'source', marker })
	})

	it.for([
		'Open AI o3',
		'GPT4o',
		'gpt 4o-mini',
		'GPT\u20114o',
		'\uFF23\uFF4C\uFF41\uFF55\uFF44\uFF45',
		'Clau\u200Bde',
		'Gem\u00ADini',
		'g\u0440t-4o',
		'openaiapi',
		'openaidistill',
		'v1openai',
		'chatgptexport',
		'chatgptplus',
		'v1chatgpt',
		'eastus2gpt-4o',
		'v1gpt-4o',
		'zgpt\u20114o',
		'cl\u00AAude',
		'cl\u0336aude',
		'gr\u03BFk',
	])(
		'refuses obfuscated, spaced, or embedded hosted generator %o with the ARGUMENT code',
		(generator) => {
			const error = captureError(() => checkRowProvenance({ ...localProvenance, generator }))
			expect(isInferError(error) && error.code).toBe('ARGUMENT')
		},
	)

	it.for(['taxaid-local', 'open-air-corpus', 'egyptian-arabic'])(
		'admits local generator name %o without false positives',
		(generator) => {
			expect(() => checkRowProvenance({ ...localProvenance, generator })).not.toThrow()
		},
	)

	it.for(['source', 'licence', 'generator', 'date', 'digest'] as const)(
		'gives seeded plain ASCII %s values the verdict of their twins that carry one zero-width space',
		(field) => {
			// A zero-width space is stripped by the full normalization, so each twin normalizes to its plain value.
			const random = seededRandom(20_261_222)
			const parts = [
				...Array.from({ length: 128 }, (_, code) => String.fromCodePoint(code)),
				...['anthropic', 'openai', 'open', 'google', 'x', 'ai', 'AI', 'claude', 'chat', 'gpt'],
				...['GPT', '4o', 'gemini', 'grok', 'Grok', 'ChatGPT', ' x-ai '],
			]
			const values = Array.from({ length: 900 }, () =>
				Array.from(
					{ length: 1 + Math.floor(random() * 6) },
					() => parts[Math.floor(random() * parts.length)] ?? '',
				).join(''),
			)
			// Each verdict keeps "nothing thrown" apart from a throw that is no InferError.
			const plain = values.map((value) => {
				const error = captureError(() => checkRowProvenance({ ...localProvenance, [field]: value }))
				return JSON.stringify([
					error === undefined,
					isInferError(error) && [error.code, error.context],
				])
			})
			const twins = values.map((value) => {
				const error = captureError(() =>
					checkRowProvenance({ ...localProvenance, [field]: `${value}\u200B` }),
				)
				return JSON.stringify([
					error === undefined,
					isInferError(error) && [error.code, error.context],
				])
			})
			expect(plain).toStrictEqual(twins)
			expect(new Set(plain)).toStrictEqual(
				new Set([
					JSON.stringify([true, false]),
					JSON.stringify([false, ['ARGUMENT', { field }]]),
					...[
						'anthropic',
						'openai',
						'google',
						'xai',
						'claude',
						'chatgpt',
						'gpt-',
						'gemini',
						'grok',
					].map((marker) => JSON.stringify([false, ['ARGUMENT', { field, marker }]])),
				]),
			)
		},
	)

	it.for([
		['an upper-case marker', 'OPENAI-batch', 'openai'],
		['a marker between control characters', '\u0001gpt\u007F', 'gpt-'],
		['a marker after a tab', 'local\tx.ai', 'xai'],
	] as const)('refuses plain ASCII with %s in every field', ([, value, marker]) => {
		const contexts = (['source', 'licence', 'generator', 'date', 'digest'] as const).map(
			(field) => {
				const error = captureError(() => checkRowProvenance({ ...localProvenance, [field]: value }))
				return isInferError(error) && error.context
			},
		)
		expect(contexts).toStrictEqual(
			['source', 'licence', 'generator', 'date', 'digest'].map((field) => ({ field, marker })),
		)
	})
})

describe('collectConversationRows', () => {
	const provenance = {
		source: 'local-reason-berth',
		licence: 'MIT',
		generator: 'orkestrel-reason-local',
		date: '2026-11-30',
		digest: 'b'.repeat(64),
	}
	const templateSource =
		'{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}'

	it('renders multi-turn ConversationSnapshot rows grouped by snapshot id with string and TemplateTree', () => {
		const conversation = createConversation({ id: 'conv-berth-42' })
		conversation.add({ role: 'user', content: 'Berth A clear.' })
		conversation.add({ role: 'assistant', content: 'admit' })
		conversation.add({ role: 'user', content: 'Draft exceeds limit.' })
		conversation.add({ role: 'assistant', content: 'refuse' })
		const snapshot = conversation.snapshot()

		const fromSource = collectConversationRows([snapshot], { template: templateSource, provenance })
		const fromTree = collectConversationRows([snapshot], {
			template: createTemplateTree({ source: templateSource }),
			provenance,
		})
		expect(fromSource).toStrictEqual(fromTree)
		expect(fromSource).toStrictEqual([
			{
				prompt: 'user: Berth A clear.\nassistant: ',
				completion: 'admit',
				group: 'conv-berth-42',
				provenance,
			},
			{
				prompt: 'user: Berth A clear.\nassistant: admit\nuser: Draft exceeds limit.\nassistant: ',
				completion: 'refuse',
				group: 'conv-berth-42',
				provenance,
			},
		])
	})

	it('refuses hosted provenance before compiling templates or emitting rows, and refuses invalid snapshots or templates', () => {
		const conversation = createConversation({ id: 'conv-1' })
		conversation.add({ role: 'user', content: 'Check.' })
		conversation.add({ role: 'assistant', content: 'admit' })
		const snapshot = conversation.snapshot()

		const hosted = captureError(() =>
			collectConversationRows([snapshot], {
				template: '{% invalid',
				provenance: { ...provenance, generator: 'Claude-3.7' },
			}),
		)
		const badTemplate = captureError(() =>
			collectConversationRows([snapshot], { template: '{% unknown_tag %}', provenance }),
		)
		const badSnapshot = captureError(() =>
			Reflect.apply(collectConversationRows, undefined, [
				[{ id: '', messages: 'bad' }],
				{ template: templateSource, provenance },
			]),
		)
		const nonArray = captureError(() =>
			Reflect.apply(collectConversationRows, undefined, [
				null,
				{ template: templateSource, provenance },
			]),
		)
		expect(isInferError(hosted) && hosted.code).toBe('ARGUMENT')
		expect(isInferError(badTemplate) && badTemplate.code).toBe('FORMAT')
		expect(isInferError(badSnapshot) && badSnapshot.code).toBe('ARGUMENT')
		expect(isInferError(nonArray) && nonArray.code).toBe('ARGUMENT')
	})

	it('preserves multimodal image attachments matching ChatTemplate.render byte-for-byte', () => {
		const multimodalTemplate =
			'{% for m in messages %}{{ m.role }}:{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}[{{ p.type }}]{% endfor %}{% endif %}\n{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}'
		const conversation = createConversation({ id: 'conv-mm-1' })
		conversation.add({ role: 'user', content: 'Look at chart', images: ['aW1hZ2U='] })
		conversation.add({ role: 'assistant', content: 'Trend rises.' })
		const snapshot = conversation.snapshot()

		const rows = collectConversationRows([snapshot], {
			template: multimodalTemplate,
			provenance,
		})
		const chatTemplate = new ChatTemplate({ source: multimodalTemplate })
		const expectedPrompt = chatTemplate.render(snapshot.messages.slice(0, 1), {
			addGenerationPrompt: true,
		})
		expect(rows).toHaveLength(1)
		expect(rows[0]?.prompt).toBe(expectedPrompt)
		expect(rows[0]?.prompt).toBe('user:[image][text]assistant:')
		expect(rows[0]?.completion).toBe('Trend rises.')
	})

	it('skips leading or empty assistant turns and returns an empty array for no snapshots', () => {
		const conversation = createConversation({ id: 'conv-skip' })
		conversation.add({ role: 'assistant', content: 'opening' })
		conversation.add({ role: 'user', content: 'Hello' })
		conversation.add({ role: 'assistant', content: '' })
		expect(
			collectConversationRows([conversation.snapshot()], { template: templateSource, provenance }),
		).toStrictEqual([])
		expect(collectConversationRows([], { template: templateSource, provenance })).toStrictEqual([])
	})
})

describe('checkCheckpointId', () => {
	it('accepts valid identifiers matching CHECKPOINT_ID_PATTERN', () => {
		expect(() => checkCheckpointId('run-1.step_10')).not.toThrow()
	})

	it.for([
		'',
		'.hidden',
		'..',
		'a/b',
		'a\\b',
		'a\0b',
		'NUL',
		'AUX',
		'PRN',
		'COM1',
		'LPT1',
		'nul.step1',
		'con.2',
	])('refuses invalid checkpoint identifier %o with ARGUMENT', (id) => {
		const error = captureError(() => checkCheckpointId(id))
		expect(isInferError(error) && error.code).toBe('ARGUMENT')
	})
})

describe('buildCheckpointGGUF', () => {
	const sampleTarget: CheckpointTarget = {
		name: 'blk.0.attn_q.lora_a',
		rows: 2,
		columns: 2,
		parameters: Float32Array.of(0.5, -0.25, 1.25, -0.75),
		first: Float32Array.of(0.01, -0.02, 0.03, -0.04),
		second: Float32Array.of(0.001, 0.002, 0.003, 0.004),
	}

	const sampleCheckpoint: Checkpoint = {
		mode: 'adapter',
		base: 'a'.repeat(64),
		dataset: 'b'.repeat(64),
		step: 4,
		epoch: 1,
		cursor: 8,
		seed: 42,
		rng: 987654321,
		config: { rate: 0.01, alpha: 8 },
		targets: [sampleTarget],
	}

	it('encodes self-describing GGUF v3 metadata and omits fold when undefined', () => {
		const bytes = buildCheckpointGGUF(sampleCheckpoint)
		const header = readGGUFHeader(bytes)
		expect(header.metadata.get(CHECKPOINT_KEYS.type)).toStrictEqual({
			encoding: 'string',
			value: CHECKPOINT_TYPE,
		})
		expect(header.metadata.get(CHECKPOINT_KEYS.version)).toStrictEqual({
			encoding: 'uint32',
			value: CHECKPOINT_VERSION,
		})
		expect(header.metadata.get(CHECKPOINT_KEYS.mode)).toStrictEqual({
			encoding: 'string',
			value: 'adapter',
		})
		expect(header.metadata.has(CHECKPOINT_KEYS.fold)).toBe(false)
		expect(header.metadata.get(CHECKPOINT_KEYS.config)).toStrictEqual({
			encoding: 'string',
			value: '{"alpha":8,"rate":0.01}',
		})
		expect(header.metadata.get(CHECKPOINT_KEYS.targets)).toStrictEqual({
			encoding: 'array',
			element: 'string',
			value: ['blk.0.attn_q.lora_a'],
		})
		expect(header.tensors.map((tensor) => tensor.name)).toStrictEqual([
			`${CHECKPOINT_TENSOR_PREFIXES.parameters}blk.0.attn_q.lora_a`,
			`${CHECKPOINT_TENSOR_PREFIXES.first}blk.0.attn_q.lora_a`,
			`${CHECKPOINT_TENSOR_PREFIXES.second}blk.0.attn_q.lora_a`,
		])
	})

	it('includes fold metadata when defined as a non-negative integer', () => {
		const bytes = buildCheckpointGGUF({ ...sampleCheckpoint, mode: 'section', fold: 2 })
		const header = readGGUFHeader(bytes)
		expect(header.metadata.get(CHECKPOINT_KEYS.fold)).toStrictEqual({
			encoding: 'uint32',
			value: 2,
		})
	})

	it('refuses invalid checkpoint structures with ARGUMENT', () => {
		const invalid = { ...sampleCheckpoint, step: -1 }
		const error = captureError(() => buildCheckpointGGUF(invalid))
		expect(isInferError(error) && error.code).toBe('ARGUMENT')
	})

	it('encodes F32 subarray views with non-zero byteOffset identically to DataView.setFloat32', () => {
		const backing = Float32Array.of(
			99,
			0,
			-0,
			1.5,
			-2.25,
			0.125,
			-3.5,
			4.75,
			-0.5,
			8.25,
			-1,
			0.25,
			16,
		)
		const parameters = new Float32Array(backing.buffer, 4, 4)
		const first = new Float32Array(backing.buffer, 20, 4)
		const second = new Float32Array(backing.buffer, 36, 4)
		const sliceCheckpoint: Checkpoint = {
			...sampleCheckpoint,
			targets: [
				{
					name: 'blk.0.attn_q.lora_a',
					rows: 2,
					columns: 2,
					parameters,
					first,
					second,
				},
			],
		}
		const bytes = buildCheckpointGGUF(sliceCheckpoint)
		const header = readGGUFHeader(bytes)
		expect(header.tensors).toHaveLength(3)
		for (const [tensorIndex, source] of [parameters, first, second].entries()) {
			const tensor = requireValue(header.tensors[tensorIndex], 'missing checkpoint tensor')
			const view = new DataView(
				bytes.buffer,
				bytes.byteOffset + header.offset + tensor.offset,
				source.byteLength,
			)
			for (let index = 0; index < source.length; index += 1) {
				const reference = new Uint8Array(4)
				new DataView(reference.buffer).setFloat32(0, source[index] ?? Number.NaN, true)
				const refWord = new DataView(reference.buffer).getUint32(0, true)
				expect(view.getUint32(index * 4, true)).toBe(refWord)
			}
		}
	})
})

describe('readCheckpointGGUF', () => {
	const target: CheckpointTarget = {
		name: 'blk.0.attn_v.lora_b',
		rows: 1,
		columns: 2,
		parameters: Float32Array.of(0.125, -0.375),
		first: Float32Array.of(0.01, 0.02),
		second: Float32Array.of(0.001, 0.004),
	}

	const baseCheckpoint: Checkpoint = {
		mode: 'adapter',
		base: 'c'.repeat(64),
		dataset: 'd'.repeat(64),
		step: 5,
		epoch: 2,
		cursor: 10,
		seed: 13,
		rng: 777,
		config: { zeta: 1, alpha: 2 },
		targets: [target],
	}

	it('round-trips both omitted and defined fold values and canonicalizes config keys', async () => {
		const withoutFold = await readCheckpointGGUF(
			new MemorySource(buildCheckpointGGUF(baseCheckpoint)),
			{ base: baseCheckpoint.base, dataset: baseCheckpoint.dataset },
		)
		expect(Object.hasOwn(withoutFold, 'fold')).toBe(false)
		expect(Object.keys(withoutFold.config)).toStrictEqual(['alpha', 'zeta'])
		expect(withoutFold.targets[0]?.parameters).toStrictEqual(target.parameters)
		expect(withoutFold.targets[0]?.first).toStrictEqual(target.first)
		expect(withoutFold.targets[0]?.second).toStrictEqual(target.second)

		const withFold = await readCheckpointGGUF(
			new MemorySource(buildCheckpointGGUF({ ...baseCheckpoint, mode: 'section', fold: 3 })),
		)
		expect(withFold.mode).toBe('section')
		expect(withFold.fold).toBe(3)
	})

	it('refuses mismatched base or dataset bindings with BINDING', async () => {
		const source = new MemorySource(buildCheckpointGGUF(baseCheckpoint))
		const baseMismatch = await captureProduction(() =>
			readCheckpointGGUF(source, { base: 'e'.repeat(64) }),
		)
		const datasetMismatch = await captureProduction(() =>
			readCheckpointGGUF(source, { dataset: 'f'.repeat(64) }),
		)
		expect([extractCode(baseMismatch), extractCode(datasetMismatch)]).toStrictEqual([
			'BINDING',
			'BINDING',
		])
	})

	it('refuses an aborted signal with ABORT', async () => {
		const controller = new AbortController()
		controller.abort('stop')
		const error = await captureProduction(() =>
			readCheckpointGGUF(new MemorySource(buildCheckpointGGUF(baseCheckpoint)), {
				signal: controller.signal,
			}),
		)
		expect(extractCode(error)).toBe('ABORT')
	})

	it('refuses malformed headers, wrong types, non-F32 tensors, shape mismatches, missing triples, and non-finite values with FORMAT', async () => {
		const malformedBytes = UTF8_ENCODER.encode('not-gguf')
		const wrongTypeBytes = buildGGUF(
			new Map([
				[CHECKPOINT_KEYS.type, { encoding: 'string', value: 'head' }],
				[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
				[CHECKPOINT_KEYS.version, { encoding: 'uint32', value: CHECKPOINT_VERSION }],
			]),
			[],
			new Uint8Array(0),
		)
		const wrongVersionBytes = buildGGUF(
			new Map([
				[CHECKPOINT_KEYS.type, { encoding: 'string', value: CHECKPOINT_TYPE }],
				[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
				[CHECKPOINT_KEYS.version, { encoding: 'uint32', value: 99 }],
			]),
			[],
			new Uint8Array(0),
		)
		const nonF32Data = new Uint8Array(96)
		const nonF32Bytes = buildGGUF(
			new Map([
				[CHECKPOINT_KEYS.type, { encoding: 'string', value: CHECKPOINT_TYPE }],
				[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
				[CHECKPOINT_KEYS.version, { encoding: 'uint32', value: CHECKPOINT_VERSION }],
				[CHECKPOINT_KEYS.mode, { encoding: 'string', value: 'adapter' }],
				[CHECKPOINT_KEYS.base, { encoding: 'string', value: 'a'.repeat(64) }],
				[CHECKPOINT_KEYS.dataset, { encoding: 'string', value: 'b'.repeat(64) }],
				[CHECKPOINT_KEYS.step, { encoding: 'uint32', value: 1 }],
				[CHECKPOINT_KEYS.epoch, { encoding: 'uint32', value: 0 }],
				[CHECKPOINT_KEYS.cursor, { encoding: 'uint32', value: 1 }],
				[CHECKPOINT_KEYS.seed, { encoding: 'float64', value: 7 }],
				[CHECKPOINT_KEYS.rng, { encoding: 'uint32', value: 7 }],
				[CHECKPOINT_KEYS.config, { encoding: 'string', value: '{}' }],
				[CHECKPOINT_KEYS.targets, { encoding: 'array', element: 'string', value: ['t'] }],
			]),
			[
				{
					name: `${CHECKPOINT_TENSOR_PREFIXES.parameters}t`,
					dimensions: [2, 1],
					format: 'F16',
					offset: 0,
				},
				{
					name: `${CHECKPOINT_TENSOR_PREFIXES.first}t`,
					dimensions: [2, 1],
					format: 'F32',
					offset: 32,
				},
				{
					name: `${CHECKPOINT_TENSOR_PREFIXES.second}t`,
					dimensions: [2, 1],
					format: 'F32',
					offset: 64,
				},
			],
			nonF32Data,
		)
		const shapeMismatchBytes = buildGGUF(
			new Map([
				[CHECKPOINT_KEYS.type, { encoding: 'string', value: CHECKPOINT_TYPE }],
				[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
				[CHECKPOINT_KEYS.version, { encoding: 'uint32', value: CHECKPOINT_VERSION }],
				[CHECKPOINT_KEYS.mode, { encoding: 'string', value: 'adapter' }],
				[CHECKPOINT_KEYS.base, { encoding: 'string', value: 'a'.repeat(64) }],
				[CHECKPOINT_KEYS.dataset, { encoding: 'string', value: 'b'.repeat(64) }],
				[CHECKPOINT_KEYS.step, { encoding: 'uint32', value: 1 }],
				[CHECKPOINT_KEYS.epoch, { encoding: 'uint32', value: 0 }],
				[CHECKPOINT_KEYS.cursor, { encoding: 'uint32', value: 1 }],
				[CHECKPOINT_KEYS.seed, { encoding: 'float64', value: 7 }],
				[CHECKPOINT_KEYS.rng, { encoding: 'uint32', value: 7 }],
				[CHECKPOINT_KEYS.config, { encoding: 'string', value: '{}' }],
				[CHECKPOINT_KEYS.targets, { encoding: 'array', element: 'string', value: ['t'] }],
			]),
			[
				{
					name: `${CHECKPOINT_TENSOR_PREFIXES.parameters}t`,
					dimensions: [2, 1],
					format: 'F32',
					offset: 0,
				},
				{
					name: `${CHECKPOINT_TENSOR_PREFIXES.first}t`,
					dimensions: [1, 2],
					format: 'F32',
					offset: 32,
				},
				{
					name: `${CHECKPOINT_TENSOR_PREFIXES.second}t`,
					dimensions: [2, 1],
					format: 'F32',
					offset: 64,
				},
			],
			nonF32Data,
		)
		const nanData = new Uint8Array(96)
		new DataView(nanData.buffer).setFloat32(0, Number.NaN, true)
		const nanBytes = buildGGUF(
			new Map([
				[CHECKPOINT_KEYS.type, { encoding: 'string', value: CHECKPOINT_TYPE }],
				[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
				[CHECKPOINT_KEYS.version, { encoding: 'uint32', value: CHECKPOINT_VERSION }],
				[CHECKPOINT_KEYS.mode, { encoding: 'string', value: 'adapter' }],
				[CHECKPOINT_KEYS.base, { encoding: 'string', value: 'a'.repeat(64) }],
				[CHECKPOINT_KEYS.dataset, { encoding: 'string', value: 'b'.repeat(64) }],
				[CHECKPOINT_KEYS.step, { encoding: 'uint32', value: 1 }],
				[CHECKPOINT_KEYS.epoch, { encoding: 'uint32', value: 0 }],
				[CHECKPOINT_KEYS.cursor, { encoding: 'uint32', value: 1 }],
				[CHECKPOINT_KEYS.seed, { encoding: 'float64', value: 7 }],
				[CHECKPOINT_KEYS.rng, { encoding: 'uint32', value: 7 }],
				[CHECKPOINT_KEYS.config, { encoding: 'string', value: '{}' }],
				[CHECKPOINT_KEYS.targets, { encoding: 'array', element: 'string', value: ['t'] }],
			]),
			[
				{
					name: `${CHECKPOINT_TENSOR_PREFIXES.parameters}t`,
					dimensions: [2, 1],
					format: 'F32',
					offset: 0,
				},
				{
					name: `${CHECKPOINT_TENSOR_PREFIXES.first}t`,
					dimensions: [2, 1],
					format: 'F32',
					offset: 32,
				},
				{
					name: `${CHECKPOINT_TENSOR_PREFIXES.second}t`,
					dimensions: [2, 1],
					format: 'F32',
					offset: 64,
				},
			],
			nanData,
		)
		const missingTripleBytes = buildGGUF(
			new Map([
				[CHECKPOINT_KEYS.type, { encoding: 'string', value: CHECKPOINT_TYPE }],
				[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
				[CHECKPOINT_KEYS.version, { encoding: 'uint32', value: CHECKPOINT_VERSION }],
				[CHECKPOINT_KEYS.mode, { encoding: 'string', value: 'adapter' }],
				[CHECKPOINT_KEYS.base, { encoding: 'string', value: 'a'.repeat(64) }],
				[CHECKPOINT_KEYS.dataset, { encoding: 'string', value: 'b'.repeat(64) }],
				[CHECKPOINT_KEYS.step, { encoding: 'uint32', value: 1 }],
				[CHECKPOINT_KEYS.epoch, { encoding: 'uint32', value: 0 }],
				[CHECKPOINT_KEYS.cursor, { encoding: 'uint32', value: 1 }],
				[CHECKPOINT_KEYS.seed, { encoding: 'float64', value: 7 }],
				[CHECKPOINT_KEYS.rng, { encoding: 'uint32', value: 7 }],
				[CHECKPOINT_KEYS.config, { encoding: 'string', value: '{}' }],
				[CHECKPOINT_KEYS.targets, { encoding: 'array', element: 'string', value: ['t'] }],
			]),
			[
				{
					name: `${CHECKPOINT_TENSOR_PREFIXES.parameters}t`,
					dimensions: [2, 1],
					format: 'F32',
					offset: 0,
				},
				{
					name: `${CHECKPOINT_TENSOR_PREFIXES.second}t`,
					dimensions: [2, 1],
					format: 'F32',
					offset: 32,
				},
			],
			nonF32Data,
		)
		const results = await Promise.all(
			[
				malformedBytes,
				wrongTypeBytes,
				wrongVersionBytes,
				nonF32Bytes,
				shapeMismatchBytes,
				nanBytes,
				missingTripleBytes,
			].map((bytes) => captureProduction(() => readCheckpointGGUF(new MemorySource(bytes)))),
		)
		expect(results.map(extractCode)).toStrictEqual([
			'FORMAT',
			'FORMAT',
			'FORMAT',
			'FORMAT',
			'FORMAT',
			'FORMAT',
			'FORMAT',
		])
	})
})

describe('stepCheckpointAdam', () => {
	it('advances target parameters and moments in single precision', () => {
		const target: CheckpointTarget = {
			name: 'w',
			rows: 1,
			columns: 2,
			parameters: Float32Array.of(1, -1),
			first: Float32Array.of(0, 0),
			second: Float32Array.of(0, 0),
		}
		const next = stepCheckpointAdam(target, Float32Array.of(0.5, -0.5), 1, 0.1)
		expect(next.first).toStrictEqual(Float32Array.of(0.05, -0.05))
		expect(next.second).toStrictEqual(Float32Array.of(0.00025, 0.00025))
		expect(next.parameters[0]).toBeLessThan(1)
		expect(next.parameters[1]).toBeGreaterThan(-1)
	})

	it('refuses invalid targets, gradients, step counts, and rates with ARGUMENT', () => {
		const valid: CheckpointTarget = {
			name: 'w',
			rows: 1,
			columns: 2,
			parameters: Float32Array.of(1, 2),
			first: Float32Array.of(0, 0),
			second: Float32Array.of(0, 0),
		}
		const badTarget = captureError(() =>
			stepCheckpointAdam({ ...valid, rows: 0 }, Float32Array.of(1, 2), 1, 0.1),
		)
		const badGradient = captureError(() => stepCheckpointAdam(valid, Float32Array.of(1), 1, 0.1))
		const badStep = captureError(() => stepCheckpointAdam(valid, Float32Array.of(1, 2), 0, 0.1))
		const badRate = captureError(() => stepCheckpointAdam(valid, Float32Array.of(1, 2), 1, -0.1))
		expect([
			isInferError(badTarget) && badTarget.code,
			isInferError(badGradient) && badGradient.code,
			isInferError(badStep) && badStep.code,
			isInferError(badRate) && badRate.code,
		]).toStrictEqual(['ARGUMENT', 'ARGUMENT', 'ARGUMENT', 'ARGUMENT'])
	})

	it('steps a 3D target exactly as its expert slices step alone and keeps experts', () => {
		const stacked: CheckpointTarget = {
			name: 'blk.0.ffn_up_exps.weight.lora_b',
			rows: 1,
			columns: 2,
			experts: 2,
			parameters: Float32Array.of(1, -1, 0.5, -0.5),
			first: Float32Array.of(0.1, 0, -0.1, 0.2),
			second: Float32Array.of(0.01, 0, 0.02, 0.03),
		}
		const gradient = Float32Array.of(0.5, -0.25, 0.125, -1)
		const next = stepCheckpointAdam(stacked, gradient, 3, 0.05)
		const slices = [0, 1].map((expert) =>
			stepCheckpointAdam(
				{
					name: `expert-${expert}`,
					rows: 1,
					columns: 2,
					parameters: stacked.parameters.slice(2 * expert, 2 * expert + 2),
					first: stacked.first.slice(2 * expert, 2 * expert + 2),
					second: stacked.second.slice(2 * expert, 2 * expert + 2),
				},
				gradient.slice(2 * expert, 2 * expert + 2),
				3,
				0.05,
			),
		)
		expect(next.experts).toBe(2)
		expect(isCheckpointTarget(next)).toBe(true)
		expect(Array.from(next.parameters)).toStrictEqual(
			slices.flatMap((slice) => Array.from(slice.parameters)),
		)
		expect(Array.from(next.first)).toStrictEqual(slices.flatMap((slice) => Array.from(slice.first)))
		expect(Array.from(next.second)).toStrictEqual(
			slices.flatMap((slice) => Array.from(slice.second)),
		)
		expect(slices.some((slice) => Object.hasOwn(slice, 'experts'))).toBe(false)
	})
})

describe('computeStackedExtents', () => {
	it('appends the expert count after the innermost-first extents of one expert matrix', () => {
		expect(computeStackedExtents([8, 4], 2)).toStrictEqual([8, 4, 2])
		expect(computeStackedExtents([3, 2], 1)).toStrictEqual([3, 2, 1])
	})

	it('returns 1D and 2D extents unchanged when experts is undefined', () => {
		expect(computeStackedExtents([8, 4], undefined)).toStrictEqual([8, 4])
		expect(computeStackedExtents([8], undefined)).toStrictEqual([8])
	})
})

describe('computeSectionExtents', () => {
	const section = buildStackedSection(TINY_MOE_ARCHITECTURE)

	it('reads a one-row entry as 1D and a stacked entry as [columns, rows, experts]', () => {
		expect(
			section.entries.map((entry) => [entry.name, computeSectionExtents(entry)]),
		).toStrictEqual([
			['blk.0.ffn_norm.weight', [16]],
			['blk.0.ffn_gate_exps.weight', [16, 16, 4]],
			['blk.0.ffn_up_exps.weight', [16, 16, 4]],
			['blk.0.ffn_down_exps.weight', [16, 16, 4]],
		])
	})

	it('keeps 2D extents for a multi-row entry and 3D extents for a one-row expert stack', () => {
		const { experts: _experts, ...matrix } = requireValue(section.entries[1])
		const single = { ...matrix, rows: 1, experts: 4, values: new Float32Array(4 * 16) }
		expect([computeSectionExtents(matrix), computeSectionExtents(single)]).toStrictEqual([
			[16, 16],
			[16, 1, 4],
		])
	})
})

describe('stateToTarget and targetToState', () => {
	it('projects a 3D [experts, rows, columns] state onto a target carrying experts and back without copying', () => {
		const values = Float32Array.from({ length: 12 }, (_, index) => Math.fround(index * 0.25))
		const first = Float32Array.from({ length: 12 }, (_, index) => Math.fround(index * 0.01))
		const second = Float32Array.from({ length: 12 }, (_, index) => Math.fround(index * 0.001))
		const target = stateToTarget({
			name: 'blk.0.ffn_gate_exps.weight.lora_a',
			shape: [2, 2, 3],
			values,
			first,
			second,
		})
		expect([target.experts, target.rows, target.columns]).toStrictEqual([2, 2, 3])
		expect(isCheckpointTarget(target)).toBe(true)
		expect([
			Object.is(target.parameters, values),
			Object.is(target.first, first),
			Object.is(target.second, second),
		]).toStrictEqual([true, true, true])
		const restored = [true, false].map((flat) => targetToState(target, flat))
		expect(restored.map((state) => state.shape)).toStrictEqual([
			[2, 2, 3],
			[2, 2, 3],
		])
		expect(restored.every((state) => Object.is(state.values, values))).toBe(true)
	})

	it('omits experts on 1D and 2D targets and restores their shapes by the flat switch', () => {
		const matrix = stateToTarget({
			name: 'blk.0.attn_q.weight.lora_a',
			shape: [2, 3],
			values: new Float32Array(6),
			first: new Float32Array(6),
			second: new Float32Array(6),
		})
		const vector = stateToTarget({
			name: 'blk.0.ffn_norm.weight',
			shape: [3],
			values: Float32Array.of(1, 2, 3),
			first: new Float32Array(3),
			second: new Float32Array(3),
		})
		expect([Object.hasOwn(matrix, 'experts'), matrix.rows, matrix.columns]).toStrictEqual([
			false,
			2,
			3,
		])
		expect([Object.hasOwn(vector, 'experts'), vector.rows, vector.columns]).toStrictEqual([
			false,
			1,
			3,
		])
		expect(targetToState(matrix, true).shape).toStrictEqual([2, 3])
		expect(targetToState(matrix, false).shape).toStrictEqual([2, 3])
		expect(targetToState(vector, true).shape).toStrictEqual([3])
		expect(targetToState(vector, false).shape).toStrictEqual([1, 3])
	})

	it('fills the empty moments of an inactive state with zeros of the parameter length', () => {
		const target = stateToTarget({
			name: 'blk.1.ffn_down_exps.weight',
			shape: [2, 1, 2],
			values: Float32Array.of(1, 2, 3, 4),
			first: new Float32Array(0),
			second: new Float32Array(0),
		})
		expect(target.experts).toBe(2)
		expect(target.first).toStrictEqual(new Float32Array(4))
		expect(target.second).toStrictEqual(new Float32Array(4))
		expect(isCheckpointTarget(target)).toBe(true)
	})

	it('refuses a state holding no extents or more than three with ARGUMENT', () => {
		const empty = captureError(() =>
			stateToTarget({
				name: 'blk.0.scalar',
				shape: [],
				values: Float32Array.of(1),
				first: new Float32Array(1),
				second: new Float32Array(1),
			}),
		)
		const fourfold = captureError(() =>
			stateToTarget({
				name: 'blk.0.hyper',
				shape: [1, 1, 1, 1],
				values: Float32Array.of(1),
				first: new Float32Array(1),
				second: new Float32Array(1),
			}),
		)
		expect([
			isInferError(empty) && empty.code,
			isInferError(fourfold) && fourfold.code,
		]).toStrictEqual(['ARGUMENT', 'ARGUMENT'])
	})
})

describe('buildCheckpointGGUF and readCheckpointGGUF with 3D targets', () => {
	const stacked: CheckpointTarget = {
		name: 'blk.0.ffn_gate_exps.weight.lora_a',
		rows: 2,
		columns: 3,
		experts: 2,
		parameters: Float32Array.from({ length: 12 }, (_, index) => Math.fround(0.5 - index * 0.125)),
		first: Float32Array.from({ length: 12 }, (_, index) => Math.fround(index * 0.01)),
		second: Float32Array.from({ length: 12 }, (_, index) => Math.fround(index * 0.001)),
	}
	const flat: CheckpointTarget = {
		name: 'blk.0.attn_q.weight.lora_a',
		rows: 2,
		columns: 3,
		parameters: Float32Array.from({ length: 6 }, (_, index) => Math.fround(index * -0.5)),
		first: Float32Array.from({ length: 6 }, (_, index) => Math.fround(index * 0.02)),
		second: Float32Array.from({ length: 6 }, (_, index) => Math.fround(index * 0.002)),
	}
	const checkpoint: Checkpoint = {
		mode: 'adapter',
		base: 'e'.repeat(64),
		dataset: 'f'.repeat(64),
		step: 2,
		epoch: 0,
		cursor: 4,
		seed: 3,
		rng: 3,
		config: { rate: 0.01 },
		targets: [stacked, flat],
	}

	it('writes [columns, rows, experts] extents for 3D targets and [columns, rows] for 2D targets', () => {
		const header = readGGUFHeader(buildCheckpointGGUF(checkpoint))
		expect(header.tensors.map((tensor) => [tensor.name, tensor.dimensions])).toStrictEqual([
			[`${CHECKPOINT_TENSOR_PREFIXES.parameters}${stacked.name}`, [3, 2, 2]],
			[`${CHECKPOINT_TENSOR_PREFIXES.first}${stacked.name}`, [3, 2, 2]],
			[`${CHECKPOINT_TENSOR_PREFIXES.second}${stacked.name}`, [3, 2, 2]],
			[`${CHECKPOINT_TENSOR_PREFIXES.parameters}${flat.name}`, [3, 2]],
			[`${CHECKPOINT_TENSOR_PREFIXES.first}${flat.name}`, [3, 2]],
			[`${CHECKPOINT_TENSOR_PREFIXES.second}${flat.name}`, [3, 2]],
		])
	})

	it('round-trips 3D targets bit-for-bit and keeps experts off 2D targets', async () => {
		const bytes = buildCheckpointGGUF(checkpoint)
		const read = await readCheckpointGGUF(new MemorySource(bytes))
		const [readStacked, readFlat] = read.targets
		expect(readStacked).toStrictEqual(stacked)
		expect(readFlat).toStrictEqual(flat)
		expect(Object.hasOwn(requireValue(readFlat), 'experts')).toBe(false)
		expect(buildCheckpointGGUF(read)).toStrictEqual(bytes)
	})

	it('round-trips a single-expert target as experts 1 through [columns, rows, 1] extents', async () => {
		const single: CheckpointTarget = {
			name: 'blk.0.ffn_up_exps.weight.lora_a',
			rows: 2,
			columns: 3,
			experts: 1,
			parameters: Float32Array.from({ length: 6 }, (_, index) => Math.fround(0.25 - index * 0.125)),
			first: Float32Array.from({ length: 6 }, (_, index) => Math.fround(index * 0.03)),
			second: Float32Array.from({ length: 6 }, (_, index) => Math.fround(index * 0.003)),
		}
		const bytes = buildCheckpointGGUF({ ...checkpoint, targets: [single, flat] })
		expect(readGGUFHeader(bytes).tensors.map((tensor) => tensor.dimensions)).toStrictEqual([
			[3, 2, 1],
			[3, 2, 1],
			[3, 2, 1],
			[3, 2],
			[3, 2],
			[3, 2],
		])
		const read = await readCheckpointGGUF(new MemorySource(bytes))
		expect(read.targets).toStrictEqual([single, flat])
		expect(buildCheckpointGGUF(read)).toStrictEqual(bytes)
	})

	it('refuses checkpoint tensors of 1 or 4 extents with FORMAT', async () => {
		const bytes = buildCheckpointGGUF({ ...checkpoint, targets: [stacked] })
		const header = readGGUFHeader(bytes)
		const data = bytes.slice(header.offset)
		const flattened = buildGGUF(
			header.metadata,
			header.tensors.map((tensor) => ({ ...tensor, dimensions: [12] })),
			data,
		)
		const widened = buildGGUF(
			header.metadata,
			header.tensors.map((tensor) => ({ ...tensor, dimensions: [3, 2, 2, 1] })),
			data,
		)
		const flattenedOutcome = await captureProduction(() =>
			readCheckpointGGUF(new MemorySource(flattened)),
		)
		const widenedOutcome = await captureProduction(() =>
			readCheckpointGGUF(new MemorySource(widened)),
		)
		expect([extractCode(flattenedOutcome), extractCode(widenedOutcome)]).toStrictEqual([
			'FORMAT',
			'FORMAT',
		])
	})
})

describe('stepRandom', () => {
	it('matches seededRandom draws bit-for-bit across sequential state transitions', () => {
		const draw = seededRandom(42)
		const [firstValue, firstState] = stepRandom(42)
		const [secondValue, secondState] = stepRandom(firstState)
		const [thirdValue] = stepRandom(secondState)
		expect([firstValue, secondValue, thirdValue]).toStrictEqual([draw(), draw(), draw()])
	})

	it('refuses out-of-range states with ARGUMENT', () => {
		const negative = captureError(() => stepRandom(-1))
		const overflow = captureError(() => stepRandom(0x1_0000_0000))
		expect([
			isInferError(negative) && negative.code,
			isInferError(overflow) && overflow.code,
		]).toStrictEqual(['ARGUMENT', 'ARGUMENT'])
	})
})

describe('checkPEFTConfig', () => {
	it('admits standard LoRA configurations and refuses unsupported or malformed fields', () => {
		const valid = checkPEFTConfig({
			peft_type: 'LORA',
			r: 4,
			lora_alpha: 8,
			target_modules: ['q_proj', 'v_proj'],
			bias: 'none',
			use_rslora: false,
			use_dora: false,
		})
		expect(valid.r).toBe(4)
		expect(valid.lora_alpha).toBe(8)

		const rslora = captureError(() => checkPEFTConfig({ ...valid, use_rslora: true }))
		const dora = captureError(() => checkPEFTConfig({ ...valid, use_dora: true }))
		const bias = captureError(() => checkPEFTConfig({ ...valid, bias: 'all' }))
		const nonLora = captureError(() => checkPEFTConfig({ ...valid, peft_type: 'IA3' }))
		const badRank = captureError(() => checkPEFTConfig({ ...valid, r: 0 }))
		expect(
			[rslora, dora, bias, nonLora, badRank].map((e) => isInferError(e) && e.code),
		).toStrictEqual(['UNSUPPORTED', 'UNSUPPORTED', 'UNSUPPORTED', 'UNSUPPORTED', 'FORMAT'])
	})
})

describe('encodeSafetensorsValues', () => {
	it('encodes F32, F16, and BF16 values matching widenTensor round-trip including ties-to-even', () => {
		const sample = Float32Array.of(0, -0, 1.5, -2.25, 0.125, Number.POSITIVE_INFINITY)
		expect(widenTensor(encodeSafetensorsValues(sample, 'F32'), 'F32')).toStrictEqual(sample)
		expect(widenTensor(encodeSafetensorsValues(sample, 'F16'), 'F16')).toStrictEqual(sample)
		expect(widenTensor(encodeSafetensorsValues(sample, 'BF16'), 'BF16')).toStrictEqual(sample)

		const tieWords = Uint32Array.of(0x3f80_8000, 0x3f81_8000)
		const tieFloats = new Float32Array(tieWords.buffer)
		const bf16Bytes = encodeSafetensorsValues(tieFloats, 'BF16')
		const bf16View = new DataView(bf16Bytes.buffer)
		expect([bf16View.getUint16(0, true), bf16View.getUint16(2, true)]).toStrictEqual([
			0x3f80, 0x3f82,
		])
	})

	it('encodes F32 subarray views with non-zero byteOffset bit-identically to DataView', () => {
		const backing = Float32Array.of(42, 0, -0, 1.5, -2.25, 0.125)
		const slice = new Float32Array(backing.buffer, 4, 4)
		const actual = encodeSafetensorsValues(slice, 'F32')
		const expected = new Uint8Array(slice.byteLength)
		const expectedView = new DataView(expected.buffer)
		for (let index = 0; index < slice.length; index += 1) {
			expectedView.setFloat32(4 * index, slice[index] ?? 0, true)
		}
		expect(actual).toStrictEqual(expected)
	})
})

describe('encodeQ80Values, encodeQ4KValues, and encodeGGUFValues', () => {
	it('round-trips Q8_0 weights through widenTensor with cosine similarity at least 0.9999 and catches corrupted f16 scales', () => {
		const random = seededRandom(4101)
		const weights = Float32Array.from({ length: 128 }, () => Math.fround((random() - 0.5) * 0.4))
		const encoded = encodeQ80Values(weights)
		expect(encoded.byteLength).toBe(4 * 34)
		const decoded = widenTensor(encoded, 'Q8_0')
		expect(computeCosine(weights, decoded)).toBeGreaterThanOrEqual(0.9999)

		const zeros = widenTensor(encodeQ80Values(new Float32Array(32)), 'Q8_0')
		expect(Array.from(zeros)).toStrictEqual(new Array<number>(32).fill(0))

		// Planted bad-scale rounding control: corrupting the f16 scale byte degrades accuracy sharply.
		const corrupted = new Uint8Array(encoded)
		for (let block = 0; block < 4; block += 1) {
			corrupted[block * 34 + 1] = ((corrupted[block * 34 + 1] ?? 0) ^ 0x40) & 0xff
		}
		const badDecoded = widenTensor(corrupted, 'Q8_0')
		const maxGoodError = Math.max(
			...Array.from(weights, (value, index) => Math.abs(value - (decoded[index] ?? 0))),
		)
		const maxBadError = Math.max(
			...Array.from(weights, (value, index) => Math.abs(value - (badDecoded[index] ?? 0))),
		)
		expect(maxGoodError).toBeLessThan(0.005)
		expect(maxBadError).toBeGreaterThan(1)

		const badLength = captureError(() => encodeQ80Values(new Float32Array(30)))
		expect(isInferError(badLength) && badLength.code).toBe('ARGUMENT')
		const nonFinite = captureError(() =>
			encodeQ80Values(
				Float32Array.from({ length: 32 }, (_, index) => (index === 5 ? Number.NaN : 0)),
			),
		)
		expect(isInferError(nonFinite) && nonFinite.code).toBe('ARGUMENT')
	})

	it('round-trips Q4_K superblocks through widenTensor across mixed, zero, constant-positive, and constant-negative inputs', () => {
		const random = seededRandom(4102)
		const mixed = Float32Array.from({ length: 512 }, () => Math.fround((random() - 0.5) * 0.6))
		const encoded = encodeQ4KValues(mixed)
		expect(encoded.byteLength).toBe(2 * 144)
		const decoded = widenTensor(encoded, 'Q4_K')
		expect(computeCosine(mixed, decoded)).toBeGreaterThanOrEqual(0.995)

		const zeros = widenTensor(encodeQ4KValues(new Float32Array(256)), 'Q4_K')
		expect(Array.from(zeros)).toStrictEqual(new Array<number>(256).fill(0))

		const constantNegative = new Float32Array(256).fill(-2)
		const decodedNegative = widenTensor(encodeQ4KValues(constantNegative), 'Q4_K')
		expect(
			Math.max(
				...Array.from(constantNegative, (value, index) =>
					Math.abs(value - (decodedNegative[index] ?? 0)),
				),
			),
		).toBeLessThan(1e-2)

		const constantPositive = new Float32Array(256).fill(2)
		const decodedPositive = widenTensor(encodeQ4KValues(constantPositive), 'Q4_K')
		expect(
			Math.max(
				...Array.from(constantPositive, (value, index) =>
					Math.abs(value - (decodedPositive[index] ?? 0)),
				),
			),
		).toBeLessThan(1e-2)

		// Planted bad-scale rounding control on Q4_K superblock scale d.
		const corrupted = new Uint8Array(encoded)
		corrupted[0] = 0
		corrupted[1] = 0
		const corruptedDecoded = widenTensor(corrupted, 'Q4_K')
		expect(computeCosine(mixed, corruptedDecoded)).toBeLessThan(0.5)

		const badLength = captureError(() => encodeQ4KValues(new Float32Array(128)))
		expect(isInferError(badLength) && badLength.code).toBe('ARGUMENT')
		const nonFinite = captureError(() =>
			encodeQ4KValues(
				Float32Array.from({ length: 256 }, (_, index) =>
					index === 17 ? Number.POSITIVE_INFINITY : 0,
				),
			),
		)
		expect(isInferError(nonFinite) && nonFinite.code).toBe('ARGUMENT')
	})

	it('dispatches encodeGGUFValues across F32, BF16, Q8_0, and Q4_K identically to each encoder', () => {
		const values = Float32Array.from({ length: 256 }, (_, index) =>
			Math.fround((index - 128) * 0.01),
		)
		expect(encodeGGUFValues(values, 'F32')).toStrictEqual(encodeSafetensorsValues(values, 'F32'))
		expect(encodeGGUFValues(values, 'BF16')).toStrictEqual(encodeSafetensorsValues(values, 'BF16'))
		expect(encodeGGUFValues(values, 'Q8_0')).toStrictEqual(encodeQ80Values(values))
		expect(encodeGGUFValues(values, 'Q4_K')).toStrictEqual(encodeQ4KValues(values))
	})
})

describe('permuteHeadBlocks', () => {
	it('inverts grouped-to-tiled value-head permutation bit-for-bit and preserves identity when keys equal heads', () => {
		const input = Float32Array.from({ length: 2 * 32 * 4 }, (_, index) => index + 1)
		const tiled = permuteHeadBlocks(input, 2, 32, 16, 4, true)
		const back = permuteHeadBlocks(tiled, 2, 32, 16, 4, false)
		expect(tiled).not.toStrictEqual(input)
		expect(back).toStrictEqual(input)
		expect(permuteHeadBlocks(Float32Array.of(1, 2, 3, 4), 1, 2, 2, 2, true)).toStrictEqual(
			Float32Array.of(1, 2, 3, 4),
		)
		const bad = captureError(() => permuteHeadBlocks(Float32Array.of(1, 2), 1, 3, 2, 1, true))
		expect(isInferError(bad) && bad.code).toBe('ARGUMENT')
	})
})

describe('permuteDeltaPair', () => {
	it('permutes the five DeltaNet targets for 4B head ratios and leaves attention, MLP, and 0.8B unchanged', () => {
		const adapter4b = buildSampleAdapter(QWEN35_4B_SAMPLE_ARCHITECTURE, { rank: 4, alpha: 8 })
		for (const pair of adapter4b.pairs) {
			const toPeft = permuteDeltaPair(pair, QWEN35_4B_SAMPLE_ARCHITECTURE, false)
			const backToGguf = permuteDeltaPair(toPeft, QWEN35_4B_SAMPLE_ARCHITECTURE, true)
			expect(viewBytes(backToGguf.down)).toStrictEqual(viewBytes(pair.down))
			expect(viewBytes(backToGguf.up)).toStrictEqual(viewBytes(pair.up))
		}
		const qkv = requireValue(adapter4b.pairs.find((pair) => pair.target === 'attn_qkv'))
		const ssmOut = requireValue(adapter4b.pairs.find((pair) => pair.target === 'ssm_out'))
		const attnQ = requireValue(adapter4b.pairs.find((pair) => pair.target === 'attn_q'))
		expect(
			viewBytes(permuteDeltaPair(qkv, QWEN35_4B_SAMPLE_ARCHITECTURE, false).up),
		).not.toStrictEqual(viewBytes(qkv.up))
		expect(
			viewBytes(permuteDeltaPair(ssmOut, QWEN35_4B_SAMPLE_ARCHITECTURE, false).down),
		).not.toStrictEqual(viewBytes(ssmOut.down))
		expect(permuteDeltaPair(attnQ, QWEN35_4B_SAMPLE_ARCHITECTURE, false)).toBe(attnQ)
		expect(permuteDeltaPair(qkv, TINY_QWEN35_EQUAL_ARCHITECTURE, false)).toBe(qkv)
	})
})

describe('deinterleaveRotary', () => {
	it('inverts interleaveRotary across even head widths, multiple heads, and multi-byte rows', () => {
		for (const [heads, head, row] of [
			[1, 4, 1],
			[2, 6, 4],
			[3, 8, 8],
		] as const) {
			const original = Uint8Array.from(
				{ length: heads * head * row },
				(_, index) => (index * 17 + 3) & 0xff,
			)
			const interleaved = interleaveRotary(original, heads, row)
			expect(interleaved).not.toStrictEqual(original)
			expect(deinterleaveRotary(interleaved, heads, row)).toStrictEqual(original)
		}
		const oddHead = captureError(() => deinterleaveRotary(new Uint8Array(6), 2, 1))
		const badHeads = captureError(() => deinterleaveRotary(new Uint8Array(4), 0, 1))
		expect(isInferError(oddHead) && oddHead.code).toBe('ARGUMENT')
		expect(isInferError(badHeads) && badHeads.code).toBe('ARGUMENT')
	})
})

describe('permuteRotaryPair', () => {
	it('permutes llama attn_q and attn_k up rows invertibly while leaving ffn and qwen35 unchanged', () => {
		const llamaAdapter = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q', 'attn_k', 'ffn_down'],
		})
		for (const target of ['attn_q', 'attn_k'] as const) {
			const pair = requireValue(llamaAdapter.pairs.find((candidate) => candidate.target === target))
			const toPeft = permuteRotaryPair(pair, TINY_ARCHITECTURE, false)
			const backToGguf = permuteRotaryPair(toPeft, TINY_ARCHITECTURE, true)
			expect(viewBytes(toPeft.up)).not.toStrictEqual(viewBytes(pair.up))
			expect(viewBytes(backToGguf.up)).toStrictEqual(viewBytes(pair.up))
		}
		const ffn = requireValue(
			llamaAdapter.pairs.find((candidate) => candidate.target === 'ffn_down'),
		)
		expect(permuteRotaryPair(ffn, TINY_ARCHITECTURE, false)).toBe(ffn)

		const qwenAdapter = buildSampleAdapter(TINY_HYBRID_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q', 'attn_k'],
		})
		const qwenQ = requireValue(qwenAdapter.pairs.find((candidate) => candidate.target === 'attn_q'))
		expect(permuteRotaryPair(qwenQ, TINY_HYBRID_ARCHITECTURE, false)).toBe(qwenQ)
		expect(permuteRotaryPair(qwenQ, TINY_HYBRID_ARCHITECTURE, true)).toBe(qwenQ)

		const mismatchedRows = captureError(() =>
			permuteRotaryPair(
				requireValue(llamaAdapter.pairs.find((candidate) => candidate.target === 'attn_q')),
				{ ...TINY_ARCHITECTURE, queries: 4 },
				false,
			),
		)
		expect(isInferError(mismatchedRows) && mismatchedRows.code).toBe('BINDING')
	})
})

describe('checkAdapterArchitecture', () => {
	it('refuses omitted architecture on llama attn_q/attn_k and qwen35 DeltaNet targets while admitting others', () => {
		expect(() => checkAdapterArchitecture('llama', ['ffn_down', 'attn_v'], undefined)).not.toThrow()
		expect(() =>
			checkAdapterArchitecture('qwen35', ['attn_q', 'ffn_down'], undefined),
		).not.toThrow()
		for (const target of ['attn_q', 'attn_k'] as const) {
			const error = captureError(() => checkAdapterArchitecture('llama', [target], undefined))
			expect(isInferError(error) && error.code).toBe('ARGUMENT')
		}
		for (const target of ['attn_qkv', 'attn_gate', 'ssm_alpha', 'ssm_beta', 'ssm_out'] as const) {
			const error = captureError(() => checkAdapterArchitecture('qwen35', [target], undefined))
			expect(isInferError(error) && error.code).toBe('ARGUMENT')
		}
	})

	it('checks the interleaved granitemoe family as llama while admitting its expert stems', () => {
		const rotary = captureError(() =>
			checkAdapterArchitecture('granitemoe', ['ffn_gate_exps', 'attn_k'], undefined),
		)
		expect(isInferError(rotary) && rotary.code).toBe('ARGUMENT')
		expect(() =>
			checkAdapterArchitecture(
				'granitemoe',
				['ffn_gate_inp', 'ffn_gate_exps', 'ffn_up_exps', 'ffn_down_exps', 'attn_qkv'],
				undefined,
			),
		).not.toThrow()
		expect(() =>
			checkAdapterArchitecture('granitemoe', ['attn_q'], TINY_MOE_ARCHITECTURE),
		).not.toThrow()
	})
})

describe('checkPEFTFamily', () => {
	it('admits llama and qwen35 2D targets and refuses granitemoe or any expert count with UNSUPPORTED naming GGUF', () => {
		expect(() => checkPEFTFamily('llama', [{}, {}])).not.toThrow()
		expect(() => checkPEFTFamily('qwen35')).not.toThrow()
		const errors = [
			captureError(() => checkPEFTFamily('granitemoe')),
			captureError(() => checkPEFTFamily('granitemoe', [{}])),
			captureError(() => checkPEFTFamily('llama', [{}, { experts: 1 }])),
			captureError(() => checkPEFTFamily('qwen35', [{ experts: 4 }])),
		]
		expect(
			errors.map((error) => isInferError(error) && [error.code, error.message.includes('GGUF')]),
		).toStrictEqual([
			['UNSUPPORTED', true],
			['UNSUPPORTED', true],
			['UNSUPPORTED', true],
			['UNSUPPORTED', true],
		])
	})
})

describe('PEFT and safetensors routes for GGUF-only adapters and sections', () => {
	const rotary = buildStackedAdapter(TINY_MOE_ARCHITECTURE, { targets: ['attn_q', 'attn_k'] })
	const stacked = buildStackedAdapter(TINY_MOE_ARCHITECTURE)
	const llamaStacked = new Adapter({
		digest: '5'.repeat(64),
		family: 'llama',
		alpha: stacked.alpha,
		pairs: stacked.pairs,
	})
	const moeSection = buildStackedSection(TINY_MOE_ARCHITECTURE)
	const llamaSection = new Section({
		digest: '6'.repeat(64),
		family: 'llama',
		entries: moeSection.entries,
	})
	const llamaBase = buildSampleSafetensorsBase(TINY_ARCHITECTURE, 'F32')
	const llamaPeft = buildAdapterPEFT(
		buildSampleAdapter(TINY_ARCHITECTURE, { rank: 2, alpha: 4, targets: ['ffn_down'] }),
	)

	it('refuses granitemoe and 3D expert adapters in buildAdapterPEFT with UNSUPPORTED naming GGUF before the architecture check', async () => {
		const outcomes = [
			await captureProduction(() => Promise.resolve(buildAdapterPEFT(rotary))),
			await captureProduction(() => Promise.resolve(buildAdapterPEFT(stacked))),
			await captureProduction(() => Promise.resolve(buildAdapterPEFT(llamaStacked))),
		]
		expect(
			outcomes.map((outcome) => [
				extractCode(outcome),
				outcome.status === 'rejected' && /GGUF/u.test(String(outcome.reason)),
			]),
		).toStrictEqual([
			['UNSUPPORTED', true],
			['UNSUPPORTED', true],
			['UNSUPPORTED', true],
		])
	})

	it('refuses a granitemoe family or architecture in readAdapterPEFT with UNSUPPORTED naming GGUF', async () => {
		const outcomes = [
			await captureProduction(() => readAdapterPEFT(llamaPeft, { family: 'granitemoe' })),
			await captureProduction(() =>
				readAdapterPEFT(llamaPeft, { architecture: TINY_MOE_ARCHITECTURE }),
			),
		]
		expect(
			outcomes.map((outcome) => [
				extractCode(outcome),
				outcome.status === 'rejected' && /GGUF/u.test(String(outcome.reason)),
			]),
		).toStrictEqual([
			['UNSUPPORTED', true],
			['UNSUPPORTED', true],
		])
		expect((await readAdapterPEFT(llamaPeft, { family: 'llama' })).family).toBe('llama')
	})

	it('refuses granitemoe and 3D expert adapters and sections in mergeSafetensors with UNSUPPORTED naming GGUF', async () => {
		const outcomes = [
			await captureProduction(() =>
				collectAsyncBytes(
					mergeSafetensors({ source: new MemorySource(llamaBase), adapter: rotary }),
				),
			),
			await captureProduction(() =>
				collectAsyncBytes(
					mergeSafetensors({ source: new MemorySource(llamaBase), adapter: stacked }),
				),
			),
			await captureProduction(() =>
				collectAsyncBytes(
					mergeSafetensors({ source: new MemorySource(llamaBase), adapter: llamaStacked }),
				),
			),
			await captureProduction(() =>
				collectAsyncBytes(
					mergeSafetensors({ source: new MemorySource(llamaBase), section: moeSection }),
				),
			),
			await captureProduction(() =>
				collectAsyncBytes(
					mergeSafetensors({ source: new MemorySource(llamaBase), section: llamaSection }),
				),
			),
		]
		expect(
			outcomes.map((outcome) => [
				extractCode(outcome),
				outcome.status === 'rejected' && /GGUF/u.test(String(outcome.reason)),
			]),
		).toStrictEqual([
			['UNSUPPORTED', true],
			['UNSUPPORTED', true],
			['UNSUPPORTED', true],
			['UNSUPPORTED', true],
			['UNSUPPORTED', true],
		])
	})
})

describe('addLoRAStrip', () => {
	it('adds scaled low-rank deltas in Float64 with Math.fround stores across strips', () => {
		const adapter = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q'],
		})
		const pair = requireValue(adapter.pairs[0])
		const base = Float32Array.from({ length: pair.rows * pair.columns }, (_, i) =>
			Math.fround(i * 0.1),
		)
		const whole = addLoRAStrip(base, pair, 0, pair.rows, 2)
		const top = addLoRAStrip(base.subarray(0, 2 * pair.columns), pair, 0, 2, 2)
		const bottom = addLoRAStrip(base.subarray(2 * pair.columns), pair, 2, pair.rows - 2, 2)
		expect(Array.from(top)).toStrictEqual(Array.from(whole.subarray(0, 2 * pair.columns)))
		expect(Array.from(bottom)).toStrictEqual(Array.from(whole.subarray(2 * pair.columns)))
	})

	it('adds each expert slice of a 3D pair exactly as the matching 2D expert pair does', () => {
		const adapter = buildStackedAdapter(TINY_MOE_ARCHITECTURE, { targets: ['ffn_gate_exps'] })
		const pair = requireValue(adapter.pairs[0])
		const experts = requireValue(pair.experts)
		const base = Float32Array.from({ length: pair.rows * pair.columns }, (_, index) =>
			Math.fround(Math.sin(index)),
		)
		const indexes = Array.from({ length: experts }, (_, expert) => expert)
		const merged = indexes.map((expert) => addLoRAStrip(base, pair, 0, pair.rows, 1.5, expert))
		const expected = indexes.map((expert) =>
			addLoRAStrip(base, extractExpertPair(pair, expert), 0, pair.rows, 1.5),
		)
		expect(merged.map((strip) => viewBytes(strip))).toStrictEqual(
			expected.map((strip) => viewBytes(strip)),
		)
		expect(viewBytes(requireValue(merged[1]))).not.toStrictEqual(viewBytes(requireValue(merged[0])))
		const lower = addLoRAStrip(base.subarray(3 * pair.columns), pair, 3, pair.rows - 3, 1.5, 3)
		expect(Array.from(lower)).toStrictEqual(
			Array.from(requireValue(merged[3]).subarray(3 * pair.columns)),
		)
		expect(addLoRAStrip(base, pair, 0, pair.rows, 1.5)).toStrictEqual(merged[0])
	})

	it('refuses an expert index outside the pair stack with ARGUMENT', () => {
		const stacked = requireValue(
			buildStackedAdapter(TINY_MOE_ARCHITECTURE, { targets: ['ffn_up_exps'] }).pairs[0],
		)
		const flat = requireValue(
			buildSampleAdapter(TINY_ARCHITECTURE, { rank: 2, alpha: 4, targets: ['attn_q'] }).pairs[0],
		)
		const stackedBase = new Float32Array(stacked.rows * stacked.columns)
		const flatBase = new Float32Array(flat.rows * flat.columns)
		const errors = [
			captureError(() => addLoRAStrip(stackedBase, stacked, 0, stacked.rows, 1, 4)),
			captureError(() => addLoRAStrip(stackedBase, stacked, 0, stacked.rows, 1, -1)),
			captureError(() => addLoRAStrip(stackedBase, stacked, 0, stacked.rows, 1, 0.5)),
			captureError(() => addLoRAStrip(flatBase, flat, 0, flat.rows, 1, 1)),
		]
		expect(errors.map((error) => isInferError(error) && error.code)).toStrictEqual([
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
		])
		expect(() => addLoRAStrip(stackedBase, stacked, 0, stacked.rows, 1, 3)).not.toThrow()
	})
})

describe('buildSafetensors and readSafetensorsHeader', () => {
	it('serializes safetensors with metadata and reads only the header from a ByteSource', async () => {
		const bytes = buildSafetensors(
			[
				{
					name: 'layer.weight',
					format: 'F32',
					shape: [2, 3],
					bytes: encodeSafetensorsValues(Float32Array.of(1, 2, 3, 4, 5, 6), 'F32'),
				},
			],
			{ format: 'pt' },
		)
		const [parsed] = readSafetensors(bytes)
		const header = await readSafetensorsHeader(new MemorySource(bytes))
		expect(parsed[0]?.dimensions).toStrictEqual([3, 2])
		expect(header.tensors).toStrictEqual(parsed)
		expect(header.metadata).toStrictEqual({ format: 'pt' })

		const dup = captureError(() =>
			buildSafetensors([
				{ name: 'w', format: 'F32', shape: [1], bytes: new Uint8Array(4) },
				{ name: 'w', format: 'F32', shape: [1], bytes: new Uint8Array(4) },
			]),
		)
		expect(isInferError(dup) && dup.code).toBe('ARGUMENT')
	})
})

describe('buildAdapterGGUF, buildAdapterPEFT, readAdapterPEFT, ggufToPEFT, and peftToGGUF', () => {
	it('proves Claim C7 bit-for-bit rectangular rank-4 bijection across llama, qwen35 0.8B, and qwen35 4B (Gk=16, Gv=32)', async () => {
		for (const architecture of [
			TINY_ARCHITECTURE,
			TINY_QWEN35_EQUAL_ARCHITECTURE,
			QWEN35_4B_SAMPLE_ARCHITECTURE,
		]) {
			const adapter = buildSampleAdapter(architecture, { rank: 4, alpha: 8 })
			const gguf = buildAdapterGGUF(adapter)
			const peft = await ggufToPEFT(gguf, { architecture })
			const ggufRoundTrip = await peftToGGUF(peft, { architecture })
			const peftRoundTrip = await ggufToPEFT(ggufRoundTrip, { architecture })

			expect(ggufRoundTrip).toStrictEqual(gguf)
			expect(peftRoundTrip.config).toStrictEqual(peft.config)
			expect(peftRoundTrip.weights).toStrictEqual(peft.weights)
			expect((await readAdapter(new MemorySource(ggufRoundTrip))).pairs.length).toBe(
				adapter.pairs.length,
			)
		}
	})

	it('admits the base_model.model.model.layers alias prefix on qwen35 import and catches C7 planted controls', async () => {
		const adapter4b = buildSampleAdapter(QWEN35_4B_SAMPLE_ARCHITECTURE, { rank: 4, alpha: 8 })
		const gguf = buildAdapterGGUF(adapter4b)
		const peft = buildAdapterPEFT(adapter4b, { architecture: QWEN35_4B_SAMPLE_ARCHITECTURE })

		// Alias prefix on qwen35 import round-trips identically to GGUF.
		const [tensors, dataStart] = readSafetensors(peft.weights)
		const aliasedWeights = buildSafetensors(
			tensors.map((tensor) => ({
				name: tensor.name.replace(PEFT_QWEN35_PREFIX, PEFT_LAYERS_PREFIX),
				format: tensor.format,
				shape: tensor.dimensions.toReversed(),
				bytes: peft.weights.subarray(
					dataStart + tensor.offset,
					dataStart + tensor.offset + computeTensorBytes(tensor),
				),
			})),
			{ format: 'pt' },
		)
		const fromAlias = await peftToGGUF(
			{ config: peft.config, weights: aliasedWeights },
			{ architecture: QWEN35_4B_SAMPLE_ARCHITECTURE },
		)
		expect(fromAlias).toStrictEqual(gguf)

		// Planted negative control 1: omitting architecture on qwen35 DeltaNet or llama attn_q/attn_k fails ARGUMENT across all 5 entry points.
		const llamaAdapter = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q', 'attn_k'],
		})
		const llamaGguf = buildAdapterGGUF(llamaAdapter)
		const llamaPeft = buildAdapterPEFT(llamaAdapter, { architecture: TINY_ARCHITECTURE })
		const llamaStBase = buildSampleSafetensorsBase(TINY_ARCHITECTURE, 'F32')
		const qwenStBase = buildSampleSafetensorsBase(QWEN35_4B_SAMPLE_ARCHITECTURE, 'F32')

		for (const outcome of [
			await captureProduction(() => Promise.resolve(buildAdapterPEFT(adapter4b))),
			await captureProduction(() => readAdapterPEFT(peft, { family: 'qwen35' })),
			await captureProduction(() => ggufToPEFT(gguf, { family: 'qwen35' })),
			await captureProduction(() => peftToGGUF(peft, { family: 'qwen35' })),
			await captureProduction(() =>
				collectAsyncBytes(
					mergeSafetensors({ source: new MemorySource(qwenStBase), adapter: adapter4b }),
				),
			),
			await captureProduction(() => Promise.resolve(buildAdapterPEFT(llamaAdapter))),
			await captureProduction(() => readAdapterPEFT(llamaPeft, { family: 'llama' })),
			await captureProduction(() => ggufToPEFT(llamaGguf, { family: 'llama' })),
			await captureProduction(() => peftToGGUF(llamaPeft, { family: 'llama' })),
			await captureProduction(() =>
				collectAsyncBytes(
					mergeSafetensors({ source: new MemorySource(llamaStBase), adapter: llamaAdapter }),
				),
			),
		]) {
			expect(extractCode(outcome)).toBe('ARGUMENT')
		}

		// Planted negative control 2: swapping shape reversal on rectangular rank-4 lora_A fails FORMAT.
		const firstA = requireValue(tensors.find((tensor) => tensor.name.endsWith('.lora_A.weight')))
		const swappedShapeWeights = buildSafetensors(
			tensors.map((tensor) => ({
				name: tensor.name,
				format: tensor.format,
				shape:
					tensor.name === firstA.name ? [...tensor.dimensions] : tensor.dimensions.toReversed(),
				bytes: peft.weights.subarray(
					dataStart + tensor.offset,
					dataStart + tensor.offset + computeTensorBytes(tensor),
				),
			})),
			{ format: 'pt' },
		)
		const swappedOutcome = await captureProduction(() =>
			readAdapterPEFT(
				{ config: peft.config, weights: swappedShapeWeights },
				{ architecture: QWEN35_4B_SAMPLE_ARCHITECTURE },
			),
		)
		expect(extractCode(swappedOutcome)).toBe('FORMAT')
	})

	it('proves external Hugging Face split-half semantic equivalence on head=4 llama for peftToGGUF and mergeSafetensors', async () => {
		const hf = buildSampleLlamaHFCheckpoint({ ...TINY_ARCHITECTURE, layers: 1 }, 'F32', 8101)
		const rank = 2
		const alpha = 4
		const factor = alpha / rank
		// Construct external HF PEFT lora_A and lora_B directly in split-half NeoX coordinates with distinct rotary rows 1 and 2.
		const qDown = Float32Array.from({ length: rank * hf.architecture.dimension }, (_, i) =>
			Math.fround(0.3 * Math.sin(i * 1.3 + 0.5)),
		)
		const qUpHF = Float32Array.of(
			0.2,
			-0.3,
			0.9,
			0.4,
			-0.7,
			0.3,
			0.1,
			-0.5,
			-0.4,
			0.6,
			0.8,
			-0.2,
			-0.6,
			0.5,
			0.3,
			-0.1,
		)
		const kDown = Float32Array.from({ length: rank * hf.architecture.dimension }, (_, i) =>
			Math.fround(0.25 * Math.cos(i * 1.1 + 0.2)),
		)
		const kUpHF = Float32Array.of(0.5, -0.2, -0.8, 0.6, 0.7, 0.4, -0.3, 0.9)
		const peftBundle = {
			config: {
				peft_type: 'LORA' as const,
				r: rank,
				lora_alpha: alpha,
				target_modules: ['q_proj', 'k_proj'],
				bias: 'none' as const,
				use_rslora: false as const,
				use_dora: false as const,
			},
			weights: buildSafetensors(
				[
					{
						name: `${PEFT_LAYERS_PREFIX}0.self_attn.q_proj.lora_A.weight`,
						format: 'F32',
						shape: [rank, hf.architecture.dimension],
						bytes: encodeSafetensorsValues(qDown, 'F32'),
					},
					{
						name: `${PEFT_LAYERS_PREFIX}0.self_attn.q_proj.lora_B.weight`,
						format: 'F32',
						shape: [hf.architecture.queries * hf.architecture.head, rank],
						bytes: encodeSafetensorsValues(qUpHF, 'F32'),
					},
					{
						name: `${PEFT_LAYERS_PREFIX}0.self_attn.k_proj.lora_A.weight`,
						format: 'F32',
						shape: [rank, hf.architecture.dimension],
						bytes: encodeSafetensorsValues(kDown, 'F32'),
					},
					{
						name: `${PEFT_LAYERS_PREFIX}0.self_attn.k_proj.lora_B.weight`,
						format: 'F32',
						shape: [hf.architecture.groups * hf.architecture.head, rank],
						bytes: encodeSafetensorsValues(kUpHF, 'F32'),
					},
				],
				{ format: 'pt' },
			),
		}

		// Reference path: merge W_hf + (alpha / r) * (B_hf @ A_hf) in HF split-half layout, then importBase.
		const mergedHFEntries = hf.entries.map((entry) => {
			if (entry.name === 'model.layers.0.self_attn.q_proj.weight') {
				const merged = addLoRAStrip(
					widenTensor(entry.bytes, entry.format),
					{
						name: 'blk.0.attn_q.weight',
						layer: 0,
						group: 'attention',
						slot: 'query',
						target: 'attn_q',
						columns: hf.architecture.dimension,
						rows: hf.architecture.queries * hf.architecture.head,
						rank,
						alpha,
						down: qDown,
						up: qUpHF,
					},
					0,
					hf.architecture.queries * hf.architecture.head,
					factor,
				)
				return { ...entry, bytes: encodeSafetensorsValues(merged, entry.format) }
			}
			if (entry.name === 'model.layers.0.self_attn.k_proj.weight') {
				const merged = addLoRAStrip(
					widenTensor(entry.bytes, entry.format),
					{
						name: 'blk.0.attn_k.weight',
						layer: 0,
						group: 'attention',
						slot: 'key',
						target: 'attn_k',
						columns: hf.architecture.dimension,
						rows: hf.architecture.groups * hf.architecture.head,
						rank,
						alpha,
						down: kDown,
						up: kUpHF,
					},
					0,
					hf.architecture.groups * hf.architecture.head,
					factor,
				)
				return { ...entry, bytes: encodeSafetensorsValues(merged, entry.format) }
			}
			return entry
		})
		const baseGGUF = importBase(hf.weights, hf.tokenizer, hf.config)
		const refGGUF = importBase(
			buildSafetensors(mergedHFEntries, { format: 'pt' }),
			hf.tokenizer,
			hf.config,
		)
		const convertedGGUF = await peftToGGUF(peftBundle, { architecture: hf.architecture })
		const adapter = new Adapter(await readAdapter(new MemorySource(convertedGGUF)))
		const mergedSafetensors = await collectAsyncBytes(
			mergeSafetensors({
				source: new MemorySource(hf.weights),
				adapter,
				architecture: hf.architecture,
			}),
		)
		const reimportedMergedGGUF = importBase(mergedSafetensors, hf.tokenizer, hf.config)
		const mergedGGUF = await collectAsyncBytes(
			mergeGGUF({ source: new MemorySource(baseGGUF), adapter, format: 'F32' }),
		)

		const baseBackbone = await createBackbone(new MemorySource(baseGGUF), {
			executor: createSerialExecutor(),
			strict: true,
		})
		const refBackbone = await createBackbone(new MemorySource(refGGUF), {
			executor: createSerialExecutor(),
			strict: true,
		})
		const dynamicBackbone = await createBackbone(new MemorySource(baseGGUF), {
			executor: createSerialExecutor(),
			strict: true,
			adapter,
		})
		const stMergedBackbone = await createBackbone(new MemorySource(reimportedMergedGGUF), {
			executor: createSerialExecutor(),
			strict: true,
		})
		const ggufMergedBackbone = await createBackbone(new MemorySource(mergedGGUF), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const tokens = [1, 45, 90, 120]
			const baseLogits = await baseBackbone.predict(tokens)
			const refLogits = await refBackbone.predict(tokens)
			const dynamicLogits = await dynamicBackbone.predict(tokens)
			const stMergedLogits = await stMergedBackbone.predict(tokens)
			const ggufMergedLogits = await ggufMergedBackbone.predict(tokens)

			const peftGap = Math.max(
				...Array.from(refLogits, (value, index) => Math.abs(value - (dynamicLogits[index] ?? 0))),
			)
			const mergeGap = Math.max(
				...Array.from(ggufMergedLogits, (value, index) =>
					Math.abs(value - (stMergedLogits[index] ?? 0)),
				),
			)
			const shiftFromBase = Math.max(
				...Array.from(baseLogits, (value, index) => Math.abs(value - (refLogits[index] ?? 0))),
			)
			expect(shiftFromBase).toBeGreaterThan(1e-2)
			expect(peftGap).toBeLessThan(1e-5)
			expect(mergeGap).toBeLessThan(1e-5)
		} finally {
			await baseBackbone.destroy()
			await refBackbone.destroy()
			await dynamicBackbone.destroy()
			await stMergedBackbone.destroy()
			await ggufMergedBackbone.destroy()
		}
	})
})

describe('writeByteSink', () => {
	it('writes chunks in order, closes on completion, and aborts sink on error or signal', async () => {
		const chunks: Uint8Array[] = []
		const lifecycle = createRecorder<readonly [string]>()
		const written = await writeByteSink(iterateChunks([Uint8Array.of(1, 2), Uint8Array.of(3)]), {
			write(chunk) {
				chunks.push(chunk)
			},
			close() {
				lifecycle.handler('close')
			},
			abort() {
				lifecycle.handler('abort')
			},
		})
		expect(written).toBe(3)
		expect(chunks).toStrictEqual([Uint8Array.of(1, 2), Uint8Array.of(3)])
		expect(lifecycle.calls).toStrictEqual([['close']])

		const failedLifecycle = createRecorder<readonly [string]>()
		const failed = await captureProduction(() =>
			writeByteSink(iterateChunks([Uint8Array.of(1)]), {
				write() {
					throw new Error('disk full')
				},
				close() {
					failedLifecycle.handler('close')
				},
				abort() {
					failedLifecycle.handler('abort')
				},
			}),
		)
		expect(failed.status).toBe('rejected')
		expect(failedLifecycle.calls).toStrictEqual([['abort']])
	})
})

describe('mergeSafetensors', () => {
	it.for(['F32', 'F16', 'BF16'] as const)(
		'merges targeted %s safetensors weights in strips while streaming untargeted tensors unchanged',
		async (format) => {
			const baseBytes = buildSampleSafetensorsBase(TINY_ARCHITECTURE, format)
			const adapter = buildSampleAdapter(TINY_ARCHITECTURE, {
				rank: 2,
				alpha: 4,
				targets: ['attn_q', 'ffn_down'],
			})
			const unchanged = await collectAsyncBytes(
				mergeSafetensors({
					source: new MemorySource(baseBytes),
					adapter,
					architecture: TINY_ARCHITECTURE,
					scale: 0,
					chunk: 16,
					strip: 2,
				}),
			)
			expect(unchanged).toStrictEqual(baseBytes)

			const merged = await collectAsyncBytes(
				mergeSafetensors({
					source: new MemorySource(baseBytes),
					adapter,
					architecture: TINY_ARCHITECTURE,
					scale: 1,
					chunk: 16,
					strip: 2,
				}),
			)
			const [baseTensors, baseOffset] = readSafetensors(baseBytes)
			const [mergedTensors, mergedOffset] = readSafetensors(merged)
			expect(mergedTensors.length).toBe(baseTensors.length)
			const baseEmbed = requireValue(
				baseTensors.find((tensor) => tensor.name === 'model.embed_tokens.weight'),
			)
			const mergedEmbed = requireValue(
				mergedTensors.find((tensor) => tensor.name === 'model.embed_tokens.weight'),
			)
			expect(
				merged.subarray(
					mergedOffset + mergedEmbed.offset,
					mergedOffset + mergedEmbed.offset + computeTensorBytes(mergedEmbed),
				),
			).toStrictEqual(
				baseBytes.subarray(
					baseOffset + baseEmbed.offset,
					baseOffset + baseEmbed.offset + computeTensorBytes(baseEmbed),
				),
			)
			const baseQ = requireValue(
				baseTensors.find((tensor) => tensor.name === 'model.layers.0.self_attn.q_proj.weight'),
			)
			const mergedQ = requireValue(
				mergedTensors.find((tensor) => tensor.name === 'model.layers.0.self_attn.q_proj.weight'),
			)
			expect(
				merged.subarray(
					mergedOffset + mergedQ.offset,
					mergedOffset + mergedQ.offset + computeTensorBytes(mergedQ),
				),
			).not.toStrictEqual(
				baseBytes.subarray(
					baseOffset + baseQ.offset,
					baseOffset + baseQ.offset + computeTensorBytes(baseQ),
				),
			)
		},
	)

	it('bounds peak RSS delta under 250 MiB across a 0.8B-scale streaming safetensors merge sink', async () => {
		const source = buildVirtualStreamingSafetensorsSource(TINY_ARCHITECTURE, 200_000)
		const adapter = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q', 'ffn_down'],
		})
		const startRss = process.memoryUsage().rss
		const metrics = { peakRss: startRss, writes: 0 }
		const written = await writeByteSink(
			mergeSafetensors({
				source,
				adapter,
				architecture: TINY_ARCHITECTURE,
				chunk: 1_048_576,
			}),
			{
				write() {
					metrics.writes += 1
					metrics.peakRss = Math.max(metrics.peakRss, process.memoryUsage().rss)
				},
				close() {},
			},
		)
		const peakDelta = metrics.peakRss - startRss
		expect(metrics.writes).toBeGreaterThan(700)
		expect(written).toBeGreaterThan(750 * 1024 * 1024)
		expect(peakDelta).toBeLessThan(250 * 1024 * 1024)
	})
})

describe('mergeGGUF', () => {
	it('preserves untargeted Q8_0 tensors byte-for-byte while matching dynamic Backbone + Adapter logits on llama and qwen35', async () => {
		const q80Bytes = buildQ80TinyBase(TINY_Q80_ARCHITECTURE)
		const q80Adapter = buildSampleAdapter(TINY_Q80_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q'],
		})
		const zeroMerged = await collectAsyncBytes(
			mergeGGUF({ source: new MemorySource(q80Bytes), adapter: q80Adapter, scale: 0 }),
		)
		expect(zeroMerged).toStrictEqual(q80Bytes)

		for (const format of ['F32', 'BF16', 'Q8_0'] as const) {
			const mergedQ80 = await collectAsyncBytes(
				mergeGGUF({
					source: new MemorySource(q80Bytes),
					adapter: q80Adapter,
					format,
					chunk: 64,
					strip: 4,
				}),
			)
			const srcHeader = readGGUFHeader(q80Bytes)
			const dstHeader = readGGUFHeader(mergedQ80)
			const targetedDst = requireValue(
				dstHeader.tensors.find((tensor) => tensor.name === 'blk.0.attn_q.weight'),
			)
			const untargetedSrc = requireValue(
				srcHeader.tensors.find((tensor) => tensor.name === 'blk.0.ffn_down.weight'),
			)
			const untargetedDst = requireValue(
				dstHeader.tensors.find((tensor) => tensor.name === 'blk.0.ffn_down.weight'),
			)
			expect(targetedDst.format).toBe(format)
			expect(untargetedDst.format).toBe('Q8_0')
			expect(
				mergedQ80.subarray(
					dstHeader.offset + untargetedDst.offset,
					dstHeader.offset + untargetedDst.offset + computeTensorBytes(untargetedDst),
				),
			).toStrictEqual(
				q80Bytes.subarray(
					srcHeader.offset + untargetedSrc.offset,
					srcHeader.offset + untargetedSrc.offset + computeTensorBytes(untargetedSrc),
				),
			)
			expect(mergedQ80.byteLength === q80Bytes.byteLength).toBe(format === 'Q8_0')
		}

		// Verify exact logit parity on both llama and qwen35 hybrid (including Gated DeltaNet targets).
		for (const architecture of [TINY_ARCHITECTURE, TINY_HYBRID_ARCHITECTURE]) {
			const baseBytes = buildTinyBase(architecture)
			const adapter = buildSampleAdapter(architecture, { rank: 2, alpha: 4 })
			const mergedBytes = await collectAsyncBytes(
				mergeGGUF({ source: new MemorySource(baseBytes), adapter, format: 'F32', strip: 2 }),
			)
			const dynamicBackbone = await createBackbone(new MemorySource(baseBytes), {
				executor: createSerialExecutor(),
				strict: true,
				adapter,
			})
			const mergedBackbone = await createBackbone(new MemorySource(mergedBytes), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const tokens = dynamicBackbone.tokenizer.encode('hello')
				const dynamicLogits = await dynamicBackbone.predict(tokens)
				const mergedLogits = await mergedBackbone.predict(tokens)
				const maxDiff = Math.max(
					...Array.from(dynamicLogits, (value, index) =>
						Math.abs(value - (mergedLogits[index] ?? 0)),
					),
				)
				expect(maxDiff).toBeLessThan(1e-4)
			} finally {
				await dynamicBackbone.destroy()
				await mergedBackbone.destroy()
			}
		}
	})

	it('bounds peak RSS delta under 150 MiB and total RSS under 512 MiB across a 0.8B-scale streaming GGUF merge sink', async () => {
		const source = buildVirtualStreamingGGUFSource(TINY_ARCHITECTURE, 200_000)
		const adapter = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q', 'ffn_down'],
		})
		const startRss = process.memoryUsage().rss
		const metrics = { peakRss: startRss, writes: 0 }
		const written = await writeByteSink(
			mergeGGUF({
				source,
				adapter,
				format: 'F32',
				chunk: 1_048_576,
			}),
			{
				write() {
					metrics.writes += 1
					metrics.peakRss = Math.max(metrics.peakRss, process.memoryUsage().rss)
				},
				close() {},
			},
		)
		const peakDelta = metrics.peakRss - startRss
		expect(metrics.writes).toBeGreaterThan(700)
		expect(written).toBeGreaterThan(750 * 1024 * 1024)
		expect(peakDelta).toBeLessThan(150 * 1024 * 1024)
		expect(metrics.peakRss).toBeLessThan(512 * 1024 * 1024)
	})

	it('re-quantizes targeted tensors to Q8_0 and Q4_K with high logit cosine, compact size, and width refusal', async () => {
		const q80Bytes = buildQ80TinyBase(TINY_Q80_ARCHITECTURE)
		const q80Adapter = buildSampleAdapter(TINY_Q80_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q', 'ffn_down'],
		})
		const mergedQ80 = await collectAsyncBytes(
			mergeGGUF({
				source: new MemorySource(q80Bytes),
				adapter: q80Adapter,
				format: 'Q8_0',
				strip: 8,
			}),
		)
		expect(mergedQ80.byteLength).toBeLessThanOrEqual(Math.ceil(q80Bytes.byteLength * 1.02))
		const q80Dynamic = await createBackbone(new MemorySource(q80Bytes), {
			executor: createSerialExecutor(),
			strict: true,
			adapter: q80Adapter,
		})
		const q80Merged = await createBackbone(new MemorySource(mergedQ80), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const tokens = q80Dynamic.tokenizer.encode('hello')
			const dynamicLogits = await q80Dynamic.predict(tokens)
			const mergedLogits = await q80Merged.predict(tokens)
			expect(computeCosine(dynamicLogits, mergedLogits)).toBeGreaterThanOrEqual(0.999)
		} finally {
			await q80Dynamic.destroy()
			await q80Merged.destroy()
		}

		// Refuses Q4_K when targeted tensor columns are not divisible by 256.
		const badWidth = await captureProduction(() =>
			collectAsyncBytes(
				mergeGGUF({
					source: new MemorySource(q80Bytes),
					adapter: q80Adapter,
					format: 'Q4_K',
				}),
			),
		)
		expect(extractCode(badWidth)).toBe('FORMAT')

		// Re-quantizes 256-wide tensors to Q4_K cleanly and stays smaller than Q8_0.
		const q4kBase = buildQ80TinyBase(TINY_Q4K_ARCHITECTURE)
		const q4kAdapter = buildSampleAdapter(TINY_Q4K_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q', 'ffn_down'],
		})
		const mergedQ4K = await collectAsyncBytes(
			mergeGGUF({
				source: new MemorySource(q4kBase),
				adapter: q4kAdapter,
				format: 'Q4_K',
				strip: 32,
			}),
		)
		expect(mergedQ4K.byteLength).toBeLessThan(q4kBase.byteLength)
		const q4kHeader = readGGUFHeader(mergedQ4K)
		expect(
			requireValue(q4kHeader.tensors.find((tensor) => tensor.name === 'blk.0.attn_q.weight'))
				.format,
		).toBe('Q4_K')
		const q4kDynamic = await createBackbone(new MemorySource(q4kBase), {
			executor: createSerialExecutor(),
			strict: true,
			adapter: q4kAdapter,
		})
		const q4kMerged = await createBackbone(new MemorySource(mergedQ4K), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const tokens = q4kDynamic.tokenizer.encode('hello')
			const dynamicLogits = await q4kDynamic.predict(tokens)
			const mergedLogits = await q4kMerged.predict(tokens)
			expect(computeCosine(dynamicLogits, mergedLogits)).toBeGreaterThanOrEqual(0.99)
		} finally {
			await q4kDynamic.destroy()
			await q4kMerged.destroy()
		}
	})
})

describe('countFormatChanges', () => {
	it('compares BF16, Q8_0, and Q4_K_M base and adapted outputs with paired label-free shifts and labelled flips', () => {
		const expected = ['met', 'unmet', 'met', 'unmet']
		const base = {
			BF16: ['met', 'met', 'met', 'unmet'],
			Q8_0: ['met', 'met', 'met', 'unmet'],
			Q4_K_M: ['met', 'met', 'unmet', 'unmet'],
		}
		const adapted = {
			BF16: ['met', 'unmet', 'met', 'unmet'],
			Q8_0: ['met', 'unmet', 'met', 'unmet'],
			Q4_K_M: ['met', 'unmet', 'met', 'met'],
		}
		const report = countFormatChanges({ base, adapted, expected })
		expect(report.reference).toBe('BF16')
		expect(report.total).toBe(4)
		expect(report.delta?.indexes).toStrictEqual([1])
		expect(report.gain?.positive).toBe(1)
		expect(report.gain?.negative).toBe(0)
		expect(report.formats.map((entry) => entry.format)).toStrictEqual(['Q8_0', 'Q4_K_M'])
		expect(report.formats[0]?.base.changed).toBe(0)
		expect(report.formats[0]?.base.formats).toStrictEqual({ before: 'BF16', after: 'Q8_0' })
		expect(report.formats[0]?.adapted?.changed).toBe(0)
		expect(report.formats[0]?.delta?.indexes).toStrictEqual([1])
		expect(report.formats[0]?.gain?.positive).toBe(1)
		expect(report.formats[1]?.base.indexes).toStrictEqual([2])
		expect(report.formats[1]?.adapted?.indexes).toStrictEqual([3])
		expect(report.formats[1]?.flips?.negative).toBe(1)
		expect(report.formats[1]?.gain?.positive).toBe(2)
		expect(report.formats[1]?.gain?.negative).toBe(1)
	})

	it('supports custom reference formats and base-only label-free comparisons', () => {
		const report = countFormatChanges({
			reference: 'Q8_0',
			base: { Q8_0: ['admit', 'refuse'], Q4_K_M: ['admit', 'admit'] },
		})
		expect(report.reference).toBe('Q8_0')
		expect(report.delta).toBeUndefined()
		expect(report.gain).toBeUndefined()
		expect(report.formats).toHaveLength(1)
		expect(report.formats[0]?.format).toBe('Q4_K_M')
		expect(report.formats[0]?.base.rate).toBe(0.5)
		expect(report.formats[0]?.flips).toBeUndefined()
	})

	it('refuses unknown format keys, missing reference arrays, mismatched lengths, and empty comparisons with ARGUMENT', () => {
		const badRef = captureError(() =>
			Reflect.apply(countFormatChanges, undefined, [
				{ reference: 'F32', base: { BF16: ['a'], Q8_0: ['a'] } },
			]),
		)
		const badKey = captureError(() =>
			Reflect.apply(countFormatChanges, undefined, [{ base: { BF16: ['a'], F32: ['a'] } }]),
		)
		const missingRef = captureError(() => countFormatChanges({ base: { Q8_0: ['a'] } }))
		const lengthMismatch = captureError(() =>
			countFormatChanges({ base: { BF16: ['a', 'b'], Q8_0: ['a'] } }),
		)
		const adaptedWithoutBase = captureError(() =>
			countFormatChanges({
				base: { BF16: ['a'], Q8_0: ['a'] },
				adapted: { BF16: ['a'], Q4_K_M: ['a'] },
			}),
		)
		const adaptedWithoutRef = captureError(() =>
			countFormatChanges({
				base: { BF16: ['a'], Q8_0: ['a'] },
				adapted: { Q8_0: ['a'] },
			}),
		)
		const nothingToCompare = captureError(() => countFormatChanges({ base: { BF16: ['a'] } }))
		expect(
			[
				badRef,
				badKey,
				missingRef,
				lengthMismatch,
				adaptedWithoutBase,
				adaptedWithoutRef,
				nothingToCompare,
			].map((error) => isInferError(error) && error.code),
		).toStrictEqual([
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
		])
	})
})

describe('refitTracedHead', () => {
	it('traces misclassified development rows, augments training folds, and reduces errors with countFlips reporting', async () => {
		const entries: Array<readonly [string, Float32Array]> = [
			['a', Float32Array.of(3, 0)],
			['ab', Float32Array.of(3, 0)],
			['ac', Float32Array.of(2.9, 0)],
			['ad', Float32Array.of(3.1, 0)],
			['ae', Float32Array.of(2.8, 0)],
			['af', Float32Array.of(3.2, 0)],
			['b', Float32Array.of(-3, 0)],
			['ba', Float32Array.of(-3, 0)],
			['bc', Float32Array.of(-2.9, 0)],
			['bd', Float32Array.of(-3.1, 0)],
			['be', Float32Array.of(-2.8, 0)],
			['bf', Float32Array.of(-3.2, 0)],
			['x', Float32Array.of(1.0, 4)],
			['xa', Float32Array.of(1.0, 4)],
			['xb', Float32Array.of(0.9, 4.1)],
			['xc', Float32Array.of(1.1, 3.9)],
			['y', Float32Array.of(3, -2)],
			['ya', Float32Array.of(3, -2)],
		]
		const tableBackbone = createTableBackbone(entries, { layers: 2 })
		const train: readonly TrainerRow[] = [
			{ state: 'ab', label: 'alpha' },
			{ state: 'ac', label: 'alpha' },
			{ state: 'ad', label: 'alpha' },
			{ state: 'ae', label: 'alpha' },
			{ state: 'af', label: 'alpha' },
			{ state: 'ba', label: 'beta' },
			{ state: 'bc', label: 'beta' },
			{ state: 'bd', label: 'beta' },
			{ state: 'be', label: 'beta' },
			{ state: 'bf', label: 'beta' },
		]
		const initialTrainer = new Trainer({
			backbone: tableBackbone,
			depth: 1,
			question: PAIR_QUESTION,
			folds: 3,
			penalties: [0.01],
		})
		const initial = await initialTrainer.execute(train)
		const development: readonly TrainerRow[] = [
			{ state: 'xa', label: 'beta' },
			{ state: 'xb', label: 'beta' },
			{ state: 'xc', label: 'beta' },
			{ state: 'ya', label: 'alpha' },
		]
		const refit = await refitTracedHead({
			backbone: tableBackbone,
			question: PAIR_QUESTION,
			record: initial.record,
			weights: initial.weights,
			train,
			development,
			weight: 3,
			folds: 3,
			penalties: [0.01],
		})
		expect(refit.traces.length).toBeGreaterThan(0)
		expect(refit.traces[0]?.expected).toBe('beta')
		expect(refit.traces[0]?.predicted).toBe('alpha')
		expect(refit.traces[0]?.trace.tokens.length).toBe(2)
		expect(refit.flips.total).toBe(development.length)
		expect(refit.flips.positive).toBeGreaterThan(0)
		expect(refit.flips.negative).toBe(0)
		expect(refit.augmented.length).toBe(train.length + refit.traces.length * 3)
		expect(refit.augmented[train.length]?.group).toBe(`refit:${refit.traces[0]?.index}`)
	})

	it('runs end-to-end on a real backbone with single-pass prefixes and custom augment rows', async () => {
		const realBackbone = await createBackbone(new MemorySource(buildTinyBase()), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const trainer = new Trainer({
				backbone: realBackbone,
				depth: 2,
				question: TOPIC_QUESTION,
				folds: 3,
				penalties: [0.1],
			})
			const initial = await trainer.execute(TOPIC_ROWS)
			const dev = TOPIC_ROWS.slice(0, 6)
			const refit = await refitTracedHead({
				backbone: realBackbone,
				question: TOPIC_QUESTION,
				record: initial.record,
				weights: initial.weights,
				train: TOPIC_ROWS,
				development: dev,
				augment: [{ state: 'user: refund order', label: 'refund' }],
				folds: 3,
				penalties: [0.1],
			})
			expect(refit.augmented.length).toBe(TOPIC_ROWS.length + 1)
			expect(refit.flips.total).toBe(dev.length)
			expect(refit.before).toHaveLength(dev.length)
			expect(refit.after).toHaveLength(dev.length)
		} finally {
			await realBackbone.destroy()
		}
	})

	it('refuses mismatched base bindings, invalid weights or options, and aborted signals', async () => {
		const tableBackbone = createTableBackbone([['a', Float32Array.of(1, 0)]], { layers: 2 })
		const weights = {
			matrix: Float32Array.of(1, 0, 0, 0),
			bias: Float32Array.of(0, 0),
			mean: Float32Array.of(0, 0),
			scale: Float32Array.of(1, 1),
		}
		const record = {
			base: TABLE_DIGEST,
			depth: 1,
			pooling: 'mean' as const,
			signature: '1'.repeat(64),
			labels: ['alpha', 'beta'],
			calibration: { temperature: 1, bias: [0, 0] },
			dataset: '2'.repeat(64),
			seed: 0,
			metrics: {},
		}
		const train = [{ state: 'a', label: 'alpha' }]
		const binding = await captureProduction(() =>
			refitTracedHead({
				backbone: tableBackbone,
				question: PAIR_QUESTION,
				record: { ...record, base: 'ff'.repeat(32) },
				weights,
				train,
				development: train,
				folds: 3,
			}),
		)
		const badWeight = await captureProduction(() =>
			refitTracedHead({
				backbone: tableBackbone,
				question: PAIR_QUESTION,
				record,
				weights,
				train,
				development: train,
				weight: 0,
				folds: 3,
			}),
		)
		const badLabels = await captureProduction(() =>
			refitTracedHead({
				backbone: tableBackbone,
				question: PAIR_QUESTION,
				record: { ...record, labels: ['wrong', 'beta'] },
				weights,
				train,
				development: train,
				folds: 3,
			}),
		)
		const aborted = await captureProduction(() =>
			refitTracedHead({
				backbone: tableBackbone,
				question: PAIR_QUESTION,
				record,
				weights,
				train,
				development: train,
				folds: 3,
				signal: AbortSignal.abort(),
			}),
		)
		expect([
			extractCode(binding),
			extractCode(badWeight),
			extractCode(badLabels),
			extractCode(aborted),
		]).toStrictEqual(['BINDING', 'ARGUMENT', 'ARGUMENT', 'ABORT'])
	})
})

describe('calibrateHead', () => {
	it('recalibrates temperature and biases across a shifted target domain while keeping weights frozen', async () => {
		const entries: Array<readonly [string, Float32Array]> = [
			['a', Float32Array.of(3, 0)],
			['ab', Float32Array.of(3, 0)],
			['ac', Float32Array.of(2.9, 0)],
			['ad', Float32Array.of(3.1, 0)],
			['ae', Float32Array.of(2.8, 0)],
			['af', Float32Array.of(3.2, 0)],
			['b', Float32Array.of(-3, 0)],
			['ba', Float32Array.of(-3, 0)],
			['bc', Float32Array.of(-2.9, 0)],
			['bd', Float32Array.of(-3.1, 0)],
			['be', Float32Array.of(-2.8, 0)],
			['bf', Float32Array.of(-3.2, 0)],
			['b-a1', Float32Array.of(5.8, 0)],
			['b-a2', Float32Array.of(6.0, 0)],
			['b-a3', Float32Array.of(6.2, 0)],
			['b-a4', Float32Array.of(6.4, 0)],
			['b-b1', Float32Array.of(1.8, 0)],
			['b-b2', Float32Array.of(2.0, 0)],
			['b-b3', Float32Array.of(2.2, 0)],
			['b-b4', Float32Array.of(2.4, 0)],
		]
		const tableBackbone = createTableBackbone(entries, { layers: 2 })
		const domainA: readonly TrainerRow[] = [
			{ state: 'ab', label: 'alpha' },
			{ state: 'ac', label: 'alpha' },
			{ state: 'ad', label: 'alpha' },
			{ state: 'ae', label: 'alpha' },
			{ state: 'af', label: 'alpha' },
			{ state: 'ba', label: 'beta' },
			{ state: 'bc', label: 'beta' },
			{ state: 'bd', label: 'beta' },
			{ state: 'be', label: 'beta' },
			{ state: 'bf', label: 'beta' },
		]
		const initialTrainer = new Trainer({
			backbone: tableBackbone,
			depth: 1,
			question: PAIR_QUESTION,
			folds: 3,
			penalties: [0.01],
		})
		const initial = await initialTrainer.execute(domainA)
		const matrixCopy = new Float32Array(initial.weights.matrix)
		const biasCopy = new Float32Array(initial.weights.bias)
		const meanCopy = new Float32Array(initial.weights.mean)
		const scaleCopy = new Float32Array(initial.weights.scale)

		const domainB: readonly TrainerRow[] = [
			{ state: 'b-a1', label: 'alpha' },
			{ state: 'b-a2', label: 'alpha' },
			{ state: 'b-a3', label: 'alpha' },
			{ state: 'b-a4', label: 'alpha' },
			{ state: 'b-b1', label: 'beta' },
			{ state: 'b-b2', label: 'beta' },
			{ state: 'b-b3', label: 'beta' },
			{ state: 'b-b4', label: 'beta' },
		]
		const targetFeatures = await Promise.all(
			domainB.map((row) =>
				tableBackbone.embed(tableBackbone.tokenizer.encode(row.state), initial.record.depth),
			),
		)
		const beforeAcc = computeAccuracy(
			computeDistributions(
				computeHeadLogits(initial.weights, targetFeatures),
				2,
				initial.record.calibration,
				tableBackbone.strict,
			),
			domainB.map((row) => (row.label === 'alpha' ? 0 : 1)),
			2,
		)
		expect(beforeAcc).toBe(0.5)

		const recalibrated = await calibrateHead({
			backbone: tableBackbone,
			question: PAIR_QUESTION,
			record: initial.record,
			weights: initial.weights,
			rows: domainB,
		})
		// Mutating caller copies must not leak into returned owned weights.
		initial.weights.matrix[0] = 999
		expect(Array.from(recalibrated.weights.matrix)).toStrictEqual(Array.from(matrixCopy))
		expect(Array.from(recalibrated.weights.bias)).toStrictEqual(Array.from(biasCopy))
		expect(Array.from(recalibrated.weights.mean)).toStrictEqual(Array.from(meanCopy))
		expect(Array.from(recalibrated.weights.scale)).toStrictEqual(Array.from(scaleCopy))
		expect(recalibrated.before).toStrictEqual(initial.record.calibration)
		expect(recalibrated.calibration.temperature).toBeGreaterThan(0)
		expect(recalibrated.record.calibration).toStrictEqual(recalibrated.calibration)
		expect(recalibrated.record.dataset).toBe(await computeDatasetDigest(domainB))
		expect(recalibrated.record.metrics['calibrated']).toBe(domainB.length)
		expect(recalibrated.record.metrics['accuracy']).toBe(1)
		expect(recalibrated.labels).toHaveLength(2)
		expect(recalibrated.labels[0]?.rows).toBe(4)
		expect(recalibrated.labels[1]?.rows).toBe(4)
		expect(recalibrated.labels[0]?.table.length).toBeGreaterThan(0)

		const head = await createHead(new MemorySource(recalibrated.bytes), { backbone: tableBackbone })
		expect(head.record.calibration.temperature).toBe(recalibrated.calibration.temperature)
		expect([...head.record.calibration.bias]).toStrictEqual(recalibrated.calibration.bias)
		const predictedLabels = targetFeatures.map((feature) => {
			const probs = head.predict(feature)
			return (probs[0] ?? 0) >= (probs[1] ?? 0) ? 'alpha' : 'beta'
		})
		expect(predictedLabels).toStrictEqual(domainB.map((row) => row.label))
	})

	it('recalibrates a noul head with target on a real backbone and round-trips through createHead', async () => {
		const realBackbone = await createBackbone(new MemorySource(buildTinyBase()), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const trainer = new Trainer({
				backbone: realBackbone,
				depth: 2,
				question: NOUL_QUESTION,
				target: 'refund',
				folds: 3,
				penalties: [0.1],
			})
			const initial = await trainer.execute(TOPIC_ROWS)
			const recalibrated = await calibrateHead({
				backbone: realBackbone,
				question: NOUL_QUESTION,
				record: initial.record,
				weights: initial.weights,
				rows: TOPIC_ROWS,
				target: 'refund',
			})
			expect(recalibrated.record.labels).toStrictEqual(['true', 'false'])
			expect(recalibrated.before).toStrictEqual(initial.record.calibration)
			expect(recalibrated.record.metrics['calibrated']).toBe(TOPIC_ROWS.length)
			const loaded = await createHead(new MemorySource(recalibrated.bytes), {
				backbone: realBackbone,
			})
			expect(loaded.record.calibration.temperature).toBe(recalibrated.calibration.temperature)
			expect([...loaded.record.calibration.bias]).toStrictEqual(recalibrated.calibration.bias)
		} finally {
			await realBackbone.destroy()
		}
	})

	it('refuses unknown options, binding mismatches, missing classes, and aborted signals before embedding', async () => {
		const embeds = createRecorder<readonly [string]>()
		const countingBackbone = createTableBackbone(
			[
				['a', Float32Array.of(1, 0)],
				['b', Float32Array.of(-1, 0)],
			],
			{ layers: 2, record: embeds.handler },
		)
		const trainer = new Trainer({
			backbone: countingBackbone,
			depth: 1,
			question: PAIR_QUESTION,
			folds: 3,
			penalties: [0.1],
		})
		const fitted = await trainer.execute([
			{ state: 'a', label: 'alpha' },
			{ state: 'a', label: 'alpha' },
			{ state: 'a', label: 'alpha' },
			{ state: 'b', label: 'beta' },
			{ state: 'b', label: 'beta' },
			{ state: 'b', label: 'beta' },
		])
		const countAfterFit = embeds.count
		const rows = [
			{ state: 'a', label: 'alpha' },
			{ state: 'b', label: 'beta' },
		]
		const nonObject = await captureProduction(() =>
			Reflect.apply(calibrateHead, undefined, ['bad']),
		)
		const unknownKey = await captureProduction(() =>
			Reflect.apply(calibrateHead, undefined, [
				{
					backbone: countingBackbone,
					question: PAIR_QUESTION,
					record: fitted.record,
					weights: fitted.weights,
					rows,
					extra: 1,
				},
			]),
		)
		const wrongBase = await captureProduction(() =>
			calibrateHead({
				backbone: countingBackbone,
				question: PAIR_QUESTION,
				record: { ...fitted.record, base: 'ff'.repeat(32) },
				weights: fitted.weights,
				rows,
			}),
		)
		const wrongSignature = await captureProduction(() =>
			calibrateHead({
				backbone: countingBackbone,
				question: TOPIC_QUESTION,
				record: fitted.record,
				weights: fitted.weights,
				rows,
			}),
		)
		const wrongLabels = await captureProduction(() =>
			calibrateHead({
				backbone: countingBackbone,
				question: PAIR_QUESTION,
				record: { ...fitted.record, labels: ['wrong', 'beta'] },
				weights: fitted.weights,
				rows,
			}),
		)
		const wrongPooling = await captureProduction(() =>
			Reflect.apply(calibrateHead, undefined, [
				{
					backbone: countingBackbone,
					question: PAIR_QUESTION,
					record: { ...fitted.record, pooling: 'last' },
					weights: fitted.weights,
					rows,
				},
			]),
		)
		const wrongWidth = await captureProduction(() =>
			calibrateHead({
				backbone: countingBackbone,
				question: PAIR_QUESTION,
				record: fitted.record,
				weights: {
					matrix: Float32Array.of(1, 0),
					bias: Float32Array.of(0, 0),
					mean: Float32Array.of(0),
					scale: Float32Array.of(1),
				},
				rows,
			}),
		)
		expect(
			wrongWidth.status === 'rejected' &&
				wrongWidth.reason instanceof Error &&
				/width 1.*embeds width 2/.test(wrongWidth.reason.message),
		).toBe(true)
		const emptyWeights = await captureProduction(() =>
			Reflect.apply(calibrateHead, undefined, [
				{
					backbone: countingBackbone,
					question: PAIR_QUESTION,
					record: fitted.record,
					weights: {},
					rows,
				},
			]),
		)
		const plainArrayWeights = await captureProduction(() =>
			Reflect.apply(calibrateHead, undefined, [
				{
					backbone: countingBackbone,
					question: PAIR_QUESTION,
					record: fitted.record,
					weights: {
						matrix: [1, 0, 0, 1],
						bias: [0, 0],
						mean: [0, 0],
						scale: [1, 1],
					},
					rows,
				},
			]),
		)
		const throwingRowsGetter = await captureProduction(() =>
			Reflect.apply(calibrateHead, undefined, [
				{
					backbone: countingBackbone,
					question: PAIR_QUESTION,
					record: fitted.record,
					weights: fitted.weights,
					get rows() {
						throw new Error('boom-rows')
					},
				},
			]),
		)
		const throwingWeightsGetter = await captureProduction(() =>
			Reflect.apply(calibrateHead, undefined, [
				{
					backbone: countingBackbone,
					question: PAIR_QUESTION,
					record: fitted.record,
					weights: {
						bias: fitted.weights.bias,
						mean: fitted.weights.mean,
						scale: fitted.weights.scale,
						get matrix() {
							throw new Error('boom-weights')
						},
					},
					rows,
				},
			]),
		)
		const matrixReads: number[] = []
		const statefulWeightsGetter = await captureProduction(() =>
			Reflect.apply(calibrateHead, undefined, [
				{
					backbone: countingBackbone,
					question: PAIR_QUESTION,
					record: fitted.record,
					weights: {
						bias: fitted.weights.bias,
						mean: fitted.weights.mean,
						scale: fitted.weights.scale,
						get matrix() {
							matrixReads.push(1)
							return matrixReads.length === 1 ? fitted.weights.matrix : 4
						},
					},
					rows,
				},
			]),
		)
		const seedReads: number[] = []
		const statefulSeedGetter = await captureProduction(() =>
			Reflect.apply(calibrateHead, undefined, [
				{
					backbone: countingBackbone,
					question: PAIR_QUESTION,
					record: {
						...fitted.record,
						get seed() {
							seedReads.push(1)
							return seedReads.length === 1 ? fitted.record.seed : 'bad'
						},
					},
					weights: fitted.weights,
					rows,
				},
			]),
		)
		const metricsReads: number[] = []
		const statefulMetricsGetter = await captureProduction(() =>
			Reflect.apply(calibrateHead, undefined, [
				{
					backbone: countingBackbone,
					question: PAIR_QUESTION,
					record: {
						...fitted.record,
						get metrics() {
							metricsReads.push(1)
							return metricsReads.length === 1 ? fitted.record.metrics : 4
						},
					},
					weights: fitted.weights,
					rows,
				},
			]),
		)
		const baseReads: number[] = []
		const statefulBaseSymbolGetter = await captureProduction(() =>
			Reflect.apply(calibrateHead, undefined, [
				{
					backbone: countingBackbone,
					question: PAIR_QUESTION,
					record: {
						...fitted.record,
						get base() {
							baseReads.push(1)
							return baseReads.length === 1 ? fitted.record.base : Symbol('x')
						},
					},
					weights: fitted.weights,
					rows,
				},
			]),
		)
		const throwingCalibrationGetter = await captureProduction(() =>
			Reflect.apply(calibrateHead, undefined, [
				{
					backbone: countingBackbone,
					question: PAIR_QUESTION,
					record: {
						...fitted.record,
						calibration: {
							get temperature() {
								throw new Error('boom-calibration')
							},
							bias: [0, 0],
						},
					},
					weights: fitted.weights,
					rows,
				},
			]),
		)
		const throwingMetricsGetter = await captureProduction(() =>
			Reflect.apply(calibrateHead, undefined, [
				{
					backbone: countingBackbone,
					question: PAIR_QUESTION,
					record: {
						...fitted.record,
						metrics: {
							get prior() {
								throw new Error('boom-metrics')
							},
						},
					},
					weights: fitted.weights,
					rows,
				},
			]),
		)
		const shortBase = await captureProduction(() =>
			calibrateHead({
				backbone: countingBackbone,
				question: PAIR_QUESTION,
				record: { ...fitted.record, base: 'short' },
				weights: fitted.weights,
				rows,
			}),
		)
		const shortSignature = await captureProduction(() =>
			calibrateHead({
				backbone: countingBackbone,
				question: PAIR_QUESTION,
				record: { ...fitted.record, signature: 'short' },
				weights: fitted.weights,
				rows,
			}),
		)
		const shortDataset = await captureProduction(() =>
			calibrateHead({
				backbone: countingBackbone,
				question: PAIR_QUESTION,
				record: { ...fitted.record, dataset: 'short' },
				weights: fitted.weights,
				rows,
			}),
		)
		const emptyMetricKey = await captureProduction(() =>
			calibrateHead({
				backbone: countingBackbone,
				question: PAIR_QUESTION,
				record: { ...fitted.record, metrics: { '': 1 } },
				weights: fitted.weights,
				rows,
			}),
		)
		const dottedMetricKey = await captureProduction(() =>
			calibrateHead({
				backbone: countingBackbone,
				question: PAIR_QUESTION,
				record: { ...fitted.record, metrics: { 'a.b': 1 } },
				weights: fitted.weights,
				rows,
			}),
		)
		const nanMetricValue = await captureProduction(() =>
			calibrateHead({
				backbone: countingBackbone,
				question: PAIR_QUESTION,
				record: { ...fitted.record, metrics: { bad: Number.NaN } },
				weights: fitted.weights,
				rows,
			}),
		)
		const badCalibration = await captureProduction(() =>
			calibrateHead({
				backbone: countingBackbone,
				question: PAIR_QUESTION,
				record: { ...fitted.record, calibration: { temperature: 0, bias: [0, 0] } },
				weights: fitted.weights,
				rows,
			}),
		)
		const singleClass = await captureProduction(() =>
			calibrateHead({
				backbone: countingBackbone,
				question: PAIR_QUESTION,
				record: fitted.record,
				weights: fitted.weights,
				rows: [{ state: 'a', label: 'alpha' }],
			}),
		)
		const badTarget = await captureProduction(() =>
			calibrateHead({
				backbone: countingBackbone,
				question: PAIR_QUESTION,
				record: fitted.record,
				weights: fitted.weights,
				rows,
				target: 'alpha',
			}),
		)
		const recordThrowReads: number[] = []
		const secondReadThrowingRecord = await captureProduction(() =>
			Reflect.apply(calibrateHead, undefined, [
				{
					backbone: countingBackbone,
					question: PAIR_QUESTION,
					record: {
						...fitted.record,
						get seed() {
							recordThrowReads.push(1)
							if (recordThrowReads.length === 1) return fitted.record.seed
							throw new Error('boom-record-read2')
						},
					},
					weights: fitted.weights,
					rows,
				},
			]),
		)
		const weightThrowReads: number[] = []
		const secondReadThrowingWeights = await captureProduction(() =>
			Reflect.apply(calibrateHead, undefined, [
				{
					backbone: countingBackbone,
					question: PAIR_QUESTION,
					record: fitted.record,
					weights: {
						bias: fitted.weights.bias,
						mean: fitted.weights.mean,
						scale: fitted.weights.scale,
						get matrix() {
							weightThrowReads.push(1)
							if (weightThrowReads.length === 1) return fitted.weights.matrix
							throw new Error('boom-weights-read2')
						},
					},
					rows,
				},
			]),
		)
		const aborted = await captureProduction(() =>
			calibrateHead({
				backbone: countingBackbone,
				question: PAIR_QUESTION,
				record: fitted.record,
				weights: fitted.weights,
				rows,
				signal: AbortSignal.abort(),
			}),
		)
		expect(embeds.count).toBe(countAfterFit)
		expect([
			extractCode(nonObject),
			extractCode(unknownKey),
			extractCode(wrongBase),
			extractCode(wrongSignature),
			extractCode(wrongLabels),
			extractCode(wrongPooling),
			extractCode(wrongWidth),
			extractCode(emptyWeights),
			extractCode(plainArrayWeights),
			extractCode(throwingRowsGetter),
			extractCode(throwingWeightsGetter),
			extractCode(statefulWeightsGetter),
			extractCode(statefulSeedGetter),
			extractCode(statefulMetricsGetter),
			extractCode(statefulBaseSymbolGetter),
			extractCode(throwingCalibrationGetter),
			extractCode(throwingMetricsGetter),
			extractCode(shortBase),
			extractCode(shortSignature),
			extractCode(shortDataset),
			extractCode(emptyMetricKey),
			extractCode(dottedMetricKey),
			extractCode(nanMetricValue),
			extractCode(badCalibration),
			extractCode(singleClass),
			extractCode(badTarget),
			extractCode(secondReadThrowingRecord),
			extractCode(secondReadThrowingWeights),
			extractCode(aborted),
		]).toStrictEqual([
			'ARGUMENT',
			'ARGUMENT',
			'BINDING',
			'BINDING',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ABORT',
		])
		expect([
			secondReadThrowingRecord.status === 'rejected' &&
				secondReadThrowingRecord.reason instanceof Error &&
				secondReadThrowingRecord.reason.message,
			statefulSeedGetter.status === 'rejected' &&
				statefulSeedGetter.reason instanceof Error &&
				statefulSeedGetter.reason.message,
			secondReadThrowingWeights.status === 'rejected' &&
				secondReadThrowingWeights.reason instanceof Error &&
				secondReadThrowingWeights.reason.message,
			statefulWeightsGetter.status === 'rejected' &&
				statefulWeightsGetter.reason instanceof Error &&
				statefulWeightsGetter.reason.message,
		]).toStrictEqual([
			'The head record threw while being read.',
			'The head record failed validation while being copied.',
			'The head weights threw while being read.',
			'The head weights must hold Float32Array tensors.',
		])
	})

	it('isolates caller mutations during embed, rejects wrong embed width, and aborts after the embed loop', async () => {
		const baseBackbone = createTableBackbone(
			[
				['a', Float32Array.of(1, 0)],
				['b', Float32Array.of(-1, 0)],
			],
			{ layers: 2 },
		)
		const trainer = new Trainer({
			backbone: baseBackbone,
			depth: 1,
			question: PAIR_QUESTION,
			folds: 3,
			penalties: [0.1],
		})
		const fitted = await trainer.execute([
			{ state: 'a', label: 'alpha' },
			{ state: 'a', label: 'alpha' },
			{ state: 'a', label: 'alpha' },
			{ state: 'b', label: 'beta' },
			{ state: 'b', label: 'beta' },
			{ state: 'b', label: 'beta' },
		])
		const mutatingMetrics: Record<string, number> = { ...fitted.record.metrics, prior: 42 }
		const mutatingWeights = {
			matrix: new Float32Array(fitted.weights.matrix),
			bias: new Float32Array(fitted.weights.bias),
			mean: new Float32Array(fitted.weights.mean),
			scale: new Float32Array(fitted.weights.scale),
		}
		const expectedMatrix = new Float32Array(mutatingWeights.matrix)
		const rows = [
			{ state: 'a', label: 'alpha' },
			{ state: 'b', label: 'beta' },
		]
		const recalibrated = await calibrateHead({
			backbone: {
				...baseBackbone,
				embed: async (tokens, depth, signal) => {
					mutatingWeights.matrix[0] = 999
					mutatingWeights.scale[0] = Number.NaN
					mutatingMetrics['prior'] = Number.NaN
					return baseBackbone.embed(tokens, depth, signal)
				},
			},
			question: PAIR_QUESTION,
			record: { ...fitted.record, metrics: mutatingMetrics },
			weights: mutatingWeights,
			rows,
		})
		expect(Array.from(recalibrated.weights.matrix)).toStrictEqual(Array.from(expectedMatrix))
		expect(recalibrated.record.metrics['prior']).toBe(42)

		const wrongEmbedWidth = await captureProduction(() =>
			calibrateHead({
				backbone: {
					...baseBackbone,
					embed: async () => Float32Array.of(1),
				},
				question: PAIR_QUESTION,
				record: fitted.record,
				weights: fitted.weights,
				rows,
			}),
		)
		expect(extractCode(wrongEmbedWidth)).toBe('ARGUMENT')

		const controller = new AbortController()
		const abortCalls: number[] = []
		const strictReads: number[] = []
		const postLoopAbort = await captureProduction(() =>
			calibrateHead({
				backbone: {
					...baseBackbone,
					get strict() {
						strictReads.push(1)
						return baseBackbone.strict
					},
					embed: async (tokens, depth) => {
						const vector = await baseBackbone.embed(tokens, depth)
						abortCalls.push(1)
						if (abortCalls.length === rows.length) controller.abort()
						return vector
					},
				},
				question: PAIR_QUESTION,
				record: fitted.record,
				weights: fitted.weights,
				rows,
				signal: controller.signal,
			}),
		)
		expect(abortCalls).toHaveLength(rows.length)
		expect(strictReads).toHaveLength(0)
		expect(extractCode(postLoopAbort)).toBe('ABORT')
	})
})

describe('calibrateAdapter', () => {
	const groupedRows: readonly TrainerRow[] = [
		{ state: 'r0', label: 'met', group: 'g0' },
		{ state: 'r1', label: 'unmet', group: 'g0' },
		{ state: 'r2', label: 'met', group: 'g1' },
		{ state: 'r3', label: 'unmet', group: 'g1' },
		{ state: 'r4', label: 'met', group: 'g2' },
		{ state: 'r5', label: 'unmet', group: 'g2' },
		{ state: 'r6', label: 'met', group: 'g3' },
		{ state: 'r7', label: 'unmet', group: 'g3' },
		{ state: 'r8', label: 'met', group: 'g4' },
		{ state: 'r9', label: 'unmet', group: 'g4' },
		{ state: 'r10', label: 'met', group: 'g5' },
		{ state: 'r11', label: 'unmet', group: 'g5' },
	]

	it('sweeps zero-copy scaled adapter views, respects group folds, and rejects higher-scoring negative-flip scales', async () => {
		const adapter = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q', 'ffn_down'],
		})
		const seenScales: number[] = []
		const shareProofs: boolean[] = []
		const calibrated = await calibrateAdapter({
			adapter,
			rows: groupedRows,
			folds: 3,
			fold: 0,
			seed: 7,
			scales: [0, 0.5, 1, 1.5],
			evaluate(scaled, held) {
				seenScales.push(scaled.scale)
				shareProofs.push(
					scaled.pairs.every(
						(pair, index) =>
							pair.down === adapter.pairs[index]?.down && pair.up === adapter.pairs[index]?.up,
					),
				)
				const predictionsByScale = new Map<number, readonly string[]>([
					[0, held.map(() => 'met')],
					[0.5, held.map((row) => row.label)],
					[1, held.map((row) => row.label)],
					[1.5, held.map(() => 'unmet')],
				])
				const scoresByScale = new Map<number, number>([
					[0, 0.5],
					[0.5, 0.9],
					[1, 0.9],
					[1.5, 0.99],
				])
				return {
					predictions: predictionsByScale.get(scaled.scale) ?? [],
					score: scoresByScale.get(scaled.scale) ?? 0,
				}
			},
		})
		// Scale 0 evaluated once for baseline and reused; every view shares down/up storage with 0 copies.
		expect(seenScales).toStrictEqual([0, 0.5, 1, 1.5])
		expect(shareProofs).toStrictEqual([true, true, true, true])
		expect(calibrated.adapter.pairs[0]?.down).toBe(adapter.pairs[0]?.down)
		expect(calibrated.adapter.pairs[0]?.up).toBe(adapter.pairs[0]?.up)
		// Scale 1.5 scored 0.99 but flipped base-correct 'met' rows; tie between 0.5 and 1 picks smaller |scale|.
		expect(calibrated.safe).toBe(true)
		expect(calibrated.scale).toBe(0.5)
		expect(calibrated.adapter.scale).toBe(0.5)
		expect(calibrated.flips.negative).toBe(0)
		expect(calibrated.candidates).toHaveLength(4)
		// Held fold keeps groups intact: every group appears in exactly one fold.
		const heldGroups = new Set(calibrated.held.map((index) => groupedRows[index]?.group))
		const trainGroups = new Set(
			groupedRows.flatMap((row, index) => (calibrated.held.includes(index) ? [] : [row.group])),
		)
		expect([...heldGroups].filter((group) => trainGroups.has(group))).toStrictEqual([])
	})

	it('catches planted leaked group assignments before evaluation and flags forced negative-flip scales', async () => {
		const adapter = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q'],
		})
		const evalCalls = createRecorder<readonly [number]>()
		// Planted negative control 1: group g0 leaks across fold 0 and fold 1.
		const leakedAssignment = [0, 1, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2]
		const leaked = await captureProduction(() =>
			calibrateAdapter({
				adapter,
				rows: groupedRows,
				folds: 3,
				assignment: leakedAssignment,
				evaluate(scaled, held) {
					evalCalls.handler(scaled.scale)
					return { predictions: held.map((row) => row.label) }
				},
			}),
		)
		expect(extractCode(leaked)).toBe('ARGUMENT')
		expect(evalCalls.count).toBe(0)

		// Planted negative control 2: only a negative-flip scale is offered -> safe is false and negative > 0.
		const forced = await calibrateAdapter({
			adapter,
			rows: groupedRows,
			folds: 3,
			scales: [1.5],
			baseline: ['met', 'met', 'met', 'met'],
			evaluate(_scaled, held) {
				return { predictions: held.map(() => 'unmet'), score: 0.99 }
			},
		})
		expect(forced.safe).toBe(false)
		expect(forced.scale).toBe(1.5)
		expect(forced.flips.negative).toBeGreaterThan(0)
	})

	it('uses ADAPTER_CALIBRATION_SCALES by default and refuses invalid scales, folds, or aborted signals', async () => {
		const adapter = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q'],
		})
		const defaults = await calibrateAdapter({
			adapter,
			rows: groupedRows,
			folds: 3,
			evaluate(_scaled, held) {
				return { predictions: held.map((row) => row.label) }
			},
		})
		expect(defaults.candidates.map((candidate) => candidate.scale)).toStrictEqual([
			...ADAPTER_CALIBRATION_SCALES,
		])
		const duplicateScales = await captureProduction(() =>
			calibrateAdapter({
				adapter,
				rows: groupedRows,
				folds: 3,
				scales: [0.5, 0.5],
				evaluate(_scaled, held) {
					return { predictions: held.map((row) => row.label) }
				},
			}),
		)
		const badFold = await captureProduction(() =>
			calibrateAdapter({
				adapter,
				rows: groupedRows,
				folds: 3,
				fold: 3,
				evaluate(_scaled, held) {
					return { predictions: held.map((row) => row.label) }
				},
			}),
		)
		const aborted = await captureProduction(() =>
			calibrateAdapter({
				adapter,
				rows: groupedRows,
				folds: 3,
				signal: AbortSignal.abort(),
				evaluate(_scaled, held) {
					return { predictions: held.map((row) => row.label) }
				},
			}),
		)
		expect([
			extractCode(duplicateScales),
			extractCode(badFold),
			extractCode(aborted),
		]).toStrictEqual(['ARGUMENT', 'ARGUMENT', 'ABORT'])
	})

	it('stops a negative-flip scale early under a wager and completes a safe scale with the same selection', async () => {
		const adapter = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q'],
		})
		const rows: readonly TrainerRow[] = Array.from({ length: 48 }, (_, index) => ({
			state: `r${index}`,
			label: index % 2 === 0 ? 'met' : 'unmet',
		}))
		const plain = await calibrateAdapter({
			adapter,
			rows,
			folds: 3,
			seed: 7,
			scales: [0, 0.5, 1.5],
			evaluate(scaled, held) {
				return {
					predictions: held.map((row) =>
						scaled.scale === 0 ? 'met' : scaled.scale === 1.5 ? 'wrong' : row.label,
					),
				}
			},
		})
		const calls = createRecorder<readonly [scale: number, rows: number]>()
		const wagered = await calibrateAdapter({
			adapter,
			rows,
			folds: 3,
			seed: 7,
			scales: [0, 0.5, 1.5],
			wager: { batch: 4 },
			evaluate(scaled, held) {
				calls.handler(scaled.scale, held.length)
				return {
					predictions: held.map((row) =>
						scaled.scale === 0 ? 'met' : scaled.scale === 1.5 ? 'wrong' : row.label,
					),
				}
			},
		})
		const total = wagered.held.length
		const zero = requireValue(wagered.candidates[0])
		const safe = requireValue(wagered.candidates[1])
		const unsafe = requireValue(wagered.candidates[2])
		const evaluated = new Map<number, number>(
			[0, 0.5, 1.5].map((scale) => [
				scale,
				calls.calls.filter(([seen]) => seen === scale).reduce((sum, [, count]) => sum + count, 0),
			]),
		)
		expect(total).toBe(16)
		// The safe scale reads every held row and keeps the plain sweep's flips, predictions, and choice.
		expect(wagered.scale).toBe(0.5)
		expect(wagered.scale).toBe(plain.scale)
		expect(wagered.safe).toBe(true)
		expect([safe.wager?.rows, safe.wager?.negative, safe.wager?.rejected]).toStrictEqual([
			total,
			0,
			false,
		])
		expect(safe.flips).toStrictEqual(requireValue(plain.candidates[1]).flips)
		expect(safe.predictions).toStrictEqual(requireValue(plain.candidates[1]).predictions)
		expect(evaluated.get(0)).toBe(total)
		expect(evaluated.get(0.5)).toBe(total)
		expect([zero.wager?.rows, zero.wager?.rejected]).toStrictEqual([total, false])
		// The flipping scale stops at its first rejecting batch, short of the held fold.
		expect(unsafe.wager?.rejected).toBe(true)
		expect(requireValue(unsafe.wager).rows).toBeLessThan(total)
		expect(unsafe.flips.total).toBe(requireValue(unsafe.wager).rows)
		expect(unsafe.flips.negative).toBeGreaterThan(0)
		expect(requireValue(evaluated.get(1.5))).toBeLessThan(total)
		expect(requireValue(evaluated.get(1.5)) % 4).toBe(0)
		expect(requireValue(plain.candidates[2]).flips.total).toBe(total)
		expect(requireValue(plain.candidates[2]).wager).toBeUndefined()
	})

	it('refuses malformed wager options before any evaluation with the ARGUMENT code', async () => {
		const adapter = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q'],
		})
		const calls = createRecorder<readonly [number]>()
		const refused = await captureProduction(() =>
			calibrateAdapter({
				adapter,
				rows: groupedRows,
				folds: 3,
				wager: { batch: 0 },
				evaluate(scaled, held) {
					calls.handler(scaled.scale)
					return { predictions: held.map((row) => row.label) }
				},
			}),
		)
		expect(extractCode(refused)).toBe('ARGUMENT')
		expect(calls.count).toBe(0)
	})

	it('selects fewest negative flips under an all-rejected wager, evaluates scale 0 in batches when baseline is explicit, and aggregates batch scores safely', async () => {
		const adapter = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q'],
		})
		const rows: readonly TrainerRow[] = Array.from({ length: 48 }, (_, index) => ({
			state: `r${index}`,
			label: index % 2 === 0 ? 'met' : 'unmet',
		}))
		// (a) All-rejected wager picks the scale with fewest negative flips and sets safe: false.
		const allRejected = await calibrateAdapter({
			adapter,
			rows,
			folds: 3,
			seed: 7,
			scales: [0.5, 1.5],
			baseline: Array.from({ length: 16 }, () => 'met'),
			wager: { rate: 0.001, alpha: 0.05, batch: 4 },
			evaluate(scaled, held) {
				return {
					predictions: held.map((row, offset) =>
						scaled.scale === 1.5 ? 'wrong' : offset === 0 ? 'wrong' : row.label,
					),
				}
			},
		})
		expect(allRejected.safe).toBe(false)
		expect(allRejected.scale).toBe(0.5)
		expect(allRejected.candidates.every((entry) => entry.wager?.rejected === true)).toBe(true)

		// (b) Explicit baseline + scale 0 evaluates scale 0 in batches, reads mutating batch getter once, and weights full batch scores against fallback when omitted.
		const zeroBatches = createRecorder<readonly [number]>()
		const scored = await calibrateAdapter({
			adapter,
			rows,
			folds: 3,
			seed: 7,
			scales: [0, 1],
			baseline: rows.slice(0, 16).map((row) => row.label),
			wager: Object.defineProperty({ rate: 0.25, alpha: 0.01 }, 'batch', {
				enumerable: true,
				get(): number {
					return zeroBatches.count === 0 ? 6 : 0
				},
			}),
			evaluate(scaled, held) {
				if (scaled.scale === 0) zeroBatches.handler(held.length)
				return scaled.scale === 0
					? { predictions: held.map((row) => row.label), score: held.length === 6 ? 1 : 0.2 }
					: {
							predictions: held.map((row) => row.label),
							...(held.length === 6 ? { score: 0.99 } : {}),
						}
			},
		})
		expect(zeroBatches.calls.map(([size]) => size)).toStrictEqual([6, 6, 4])
		const zeroEntry = requireValue(scored.candidates[0])
		const partialScoreEntry = requireValue(scored.candidates[1])
		expect(zeroEntry.score).toBeCloseTo((1 * 6 + 1 * 6 + 0.2 * 4) / 16, 12)
		// Second candidate omitted score on the third batch, so it falls back to held accuracy.
		expect(partialScoreEntry.score).toBe(
			(partialScoreEntry.flips.kept + partialScoreEntry.flips.positive) /
				partialScoreEntry.flips.total,
		)
	})
})

describe('diffWeights', () => {
	it('reports exact bit identity with zero bytes changed across identical GGUF files', async () => {
		const baseBytes = buildTinyBase()
		const report = await diffWeights({
			before: new MemorySource(baseBytes),
			after: new MemorySource(baseBytes),
		})
		expect(report.unchanged).toBe(report.tensors.length)
		expect(report.changed).toBe(0)
		expect(report.frobenius).toBe(0)
		expect(report.relative).toBe(0)
		expect(report.maximum).toBe(0)
		expect(
			report.tensors.every(
				(tensor) =>
					tensor.exact &&
					tensor.bytes === 0 &&
					tensor.frobenius === 0 &&
					tensor.relative === 0 &&
					tensor.maximum === 0,
			),
		).toBe(true)
	})

	it('proves frozen tensors remain exact while quantifying targeted LoRA deltas in streaming slices', async () => {
		const baseBytes = buildQ80TinyBase(TINY_Q80_ARCHITECTURE)
		const adapter = buildSampleAdapter(TINY_Q80_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q'],
		})
		const mergedBytes = await collectAsyncBytes(
			mergeGGUF({
				source: new MemorySource(baseBytes),
				adapter,
				format: 'F32',
				strip: 4,
			}),
		)
		const beforeReads: Array<{ readonly length: number; readonly offset: number }> = []
		const afterReads: Array<{ readonly length: number; readonly offset: number }> = []
		const boundedBefore = wrapRecordingByteSource(new MemorySource(baseBytes), (length, offset) => {
			beforeReads.push({ length, offset })
		})
		const boundedAfter = wrapRecordingByteSource(
			new MemorySource(mergedBytes),
			(length, offset) => {
				afterReads.push({ length, offset })
			},
		)
		const report = await diffWeights({
			before: boundedBefore,
			after: boundedAfter,
			chunk: 128,
			strip: 2,
		})
		const targetedNames = new Set(adapter.pairs.map((pair) => pair.name))
		expect(report.changed).toBe(targetedNames.size)
		expect(report.unchanged).toBe(report.tensors.length - targetedNames.size)
		for (const tensor of report.tensors) {
			expect(tensor.exact).toBe(!targetedNames.has(tensor.name))
		}
		const changedTensor = requireValue(
			report.tensors.find((tensor) => tensor.name === 'blk.0.attn_q.weight'),
		)
		expect(changedTensor.before).toBe('Q8_0')
		expect(changedTensor.after).toBe('F32')
		expect(changedTensor.bytes).toBeGreaterThan(0)
		expect(changedTensor.frobenius).toBeGreaterThan(0)
		expect(changedTensor.relative).toBeGreaterThan(0)
		expect(changedTensor.maximum).toBeGreaterThan(0)
		expect(report.frobenius).toBeGreaterThan(0)
		expect(report.relative).toBeGreaterThan(0)
		expect(report.relative).toBeLessThan(1)
		// Every tensor body read stayed bounded by chunk/strip (<= 256 B), never loading the full file.
		const baseHeader = readGGUFHeader(baseBytes)
		const mergedHeader = readGGUFHeader(mergedBytes)
		const baseBodyReads = beforeReads
			.filter((entry) => entry.offset >= baseHeader.offset)
			.map((entry) => entry.length)
		const mergedBodyReads = afterReads
			.filter((entry) => entry.offset >= mergedHeader.offset)
			.map((entry) => entry.length)
		expect(baseBodyReads.length).toBeGreaterThan(10)
		expect(mergedBodyReads.length).toBeGreaterThan(10)
		expect(Math.max(...baseBodyReads)).toBeLessThanOrEqual(256)
		expect(Math.max(...mergedBodyReads)).toBeLessThanOrEqual(256)
	})

	it('matches exact hand-computed Frobenius, relative, and max abs deltas on known F32 weights', async () => {
		const beforeData = encodeGGUFValues(Float32Array.of(3, 4, 0, 0), 'F32')
		const afterData = encodeGGUFValues(Float32Array.of(3, 7, -4, 0), 'F32')
		const meta = new Map([
			[GGUF_KEYS.alignment, { encoding: 'uint32' as const, value: GGUF_ALIGNMENT }],
		])
		const beforeGGUF = buildGGUF(
			meta,
			[{ name: 'w', dimensions: [2, 2], format: 'F32', offset: 0 }],
			beforeData,
		)
		const afterGGUF = buildGGUF(
			meta,
			[{ name: 'w', dimensions: [2, 2], format: 'F32', offset: 0 }],
			afterData,
		)
		const report = await diffWeights({
			before: new MemorySource(beforeGGUF),
			after: new MemorySource(afterGGUF),
			chunk: 8,
			strip: 1,
		})
		expect(report.changed).toBe(1)
		expect(report.tensors[0]?.exact).toBe(false)
		expect(report.tensors[0]?.frobenius).toBeCloseTo(5, 12)
		expect(report.tensors[0]?.relative).toBeCloseTo(1, 12)
		expect(report.tensors[0]?.maximum).toBe(4)
		expect(report.frobenius).toBeCloseTo(5, 12)
		expect(report.relative).toBeCloseTo(1, 12)
		expect(report.maximum).toBe(4)
	})

	it('refuses mismatched tensor sets, mismatched shapes, invalid slices, and aborted signals', async () => {
		const data = encodeGGUFValues(Float32Array.of(1, 2, 3, 4), 'F32')
		const meta = new Map([
			[GGUF_KEYS.alignment, { encoding: 'uint32' as const, value: GGUF_ALIGNMENT }],
		])
		const one = buildGGUF(meta, [{ name: 'a', dimensions: [2, 2], format: 'F32', offset: 0 }], data)
		const otherName = buildGGUF(
			meta,
			[{ name: 'b', dimensions: [2, 2], format: 'F32', offset: 0 }],
			data,
		)
		const otherShape = buildGGUF(
			meta,
			[{ name: 'a', dimensions: [4, 1], format: 'F32', offset: 0 }],
			data,
		)
		const missing = await captureProduction(() =>
			diffWeights({ before: new MemorySource(one), after: new MemorySource(otherName) }),
		)
		const shape = await captureProduction(() =>
			diffWeights({ before: new MemorySource(one), after: new MemorySource(otherShape) }),
		)
		const badChunk = await captureProduction(() =>
			diffWeights({ before: new MemorySource(one), after: new MemorySource(one), chunk: 0 }),
		)
		const aborted = await captureProduction(() =>
			diffWeights({
				before: new MemorySource(one),
				after: new MemorySource(one),
				signal: AbortSignal.abort(),
			}),
		)
		expect([
			extractCode(missing),
			extractCode(shape),
			extractCode(badChunk),
			extractCode(aborted),
		]).toStrictEqual(['BINDING', 'BINDING', 'ARGUMENT', 'ABORT'])
	})
})

describe('combineAdapters', () => {
	it('merges adapters with matching down bases linearly without increasing rank', async () => {
		const first = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			seed: 9101,
			base: TABLE_DIGEST,
			targets: ['attn_q'],
		})
		const second = new Adapter({
			digest: '1'.repeat(64),
			family: first.family,
			alpha: 8,
			base: TABLE_DIGEST,
			scale: 1,
			pairs: first.pairs.map((pair) => ({
				...pair,
				alpha: 8,
				down: Float32Array.from(pair.down),
				up: Float32Array.from(pair.up, (value) => Math.fround(value * 0.5)),
			})),
		})
		const combined = await combineAdapters([
			{ adapter: first, weight: 0.6 },
			{ adapter: second, weight: 0.4 },
		])
		expect(combined).toBeInstanceOf(Adapter)
		expect(combined.scale).toBe(1)
		expect(combined.base).toBe(TABLE_DIGEST)
		expect(combined.pairs[0]?.rank).toBe(2)
		const zeroBase = new Float32Array((first.pairs[0]?.rows ?? 0) * (first.pairs[0]?.columns ?? 0))
		const pair0First = requireValue(first.pairs[0])
		const pair0Second = requireValue(second.pairs[0])
		const pair0Combined = requireValue(combined.pairs[0])
		const expectedDelta = addLoRAStrip(
			addLoRAStrip(
				zeroBase,
				pair0First,
				0,
				pair0First.rows,
				0.6 * (pair0First.alpha / pair0First.rank),
			),
			pair0Second,
			0,
			pair0Second.rows,
			0.4 * (pair0Second.alpha / pair0Second.rank),
		)
		const actualDelta = addLoRAStrip(
			zeroBase,
			pair0Combined,
			0,
			pair0Combined.rows,
			combined.scale * (pair0Combined.alpha / pair0Combined.rank),
		)
		const maxGap = Math.max(
			...Array.from(expectedDelta, (value, index) => Math.abs(value - (actualDelta[index] ?? 0))),
		)
		expect(maxGap).toBeLessThan(1e-5)
		const ggufBytes = buildAdapterGGUF(combined)
		expect(combined.digest).toBe(await digestBytes(ggufBytes))
		const reloaded = await readAdapter(new MemorySource(ggufBytes))
		expect(reloaded.digest).toBe(combined.digest)
	})

	it('block-stacks adapters with differing bases and ranks exactly and verifies GGUF load and countFlips', async () => {
		const first = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			seed: 9201,
			targets: ['attn_q', 'ffn_down'],
		})
		const second = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 3,
			alpha: 6,
			seed: 9202,
			targets: ['attn_q', 'attn_v'],
		})
		const combined = await combineAdapters(
			[
				{ adapter: first, weight: 0.7 },
				{ adapter: second, weight: 0.3 },
			],
			{ alpha: 8 },
		)
		const shared = requireValue(combined.pairs.find((pair) => pair.name === 'blk.0.attn_q.weight'))
		const onlyFirst = requireValue(
			combined.pairs.find((pair) => pair.name === 'blk.0.ffn_down.weight'),
		)
		const onlySecond = requireValue(
			combined.pairs.find((pair) => pair.name === 'blk.0.attn_v.weight'),
		)
		expect(shared.rank).toBe(5)
		expect(onlyFirst.rank).toBe(2)
		expect(onlySecond.rank).toBe(3)
		const fPair = requireValue(first.pairs.find((pair) => pair.name === 'blk.0.attn_q.weight'))
		const sPair = requireValue(second.pairs.find((pair) => pair.name === 'blk.0.attn_q.weight'))
		const zeros = new Float32Array(fPair.rows * fPair.columns)
		const expected = addLoRAStrip(
			addLoRAStrip(zeros, fPair, 0, fPair.rows, 0.7 * (fPair.alpha / fPair.rank)),
			sPair,
			0,
			sPair.rows,
			0.3 * (sPair.alpha / sPair.rank),
		)
		const actual = addLoRAStrip(zeros, shared, 0, shared.rows, shared.alpha / shared.rank)
		const maxGap = Math.max(
			...Array.from(expected, (value, index) => Math.abs(value - (actual[index] ?? 0))),
		)
		expect(maxGap).toBeLessThan(1e-5)

		const ggufBytes = buildAdapterGGUF(combined)
		const reloaded = new Adapter(await readAdapter(new MemorySource(ggufBytes)))
		expect(reloaded.digest).toBe(combined.digest)

		const baseBytes = buildTinyBase()
		const realBackbone = await createBackbone(new MemorySource(baseBytes), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const prompts = ['alpha', 'beta', 'gamma', 'delta'].map((text) =>
				realBackbone.tokenizer.encode(text),
			)
			const baseWinners: number[] = []
			for (const prompt of prompts) {
				const logits = await realBackbone.predict(prompt)
				const best = Array.from(logits).reduce(
					(acc, value, index) => (value > acc.value ? { index, value } : acc),
					{ index: 0, value: Number.NEGATIVE_INFINITY },
				)
				baseWinners.push(best.index)
			}
			await requireValue(realBackbone.adapt).call(realBackbone, reloaded)
			const combinedWinners: number[] = []
			for (const prompt of prompts) {
				const logits = await realBackbone.predict(prompt)
				const best = Array.from(logits).reduce(
					(acc, value, index) => (value > acc.value ? { index, value } : acc),
					{ index: 0, value: Number.NEGATIVE_INFINITY },
				)
				combinedWinners.push(best.index)
			}
			const flips = countFlips({
				expected: baseWinners,
				before: baseWinners,
				after: combinedWinners,
			})
			expect(flips.total).toBe(prompts.length)
			expect(flips.kept + flips.negative).toBe(prompts.length)
		} finally {
			await realBackbone.destroy()
		}
	})

	it('refuses empty lists, non-finite weights, incompatible families, conflicting bases, shape conflicts, and aborted signals', async () => {
		const llama = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			base: 'a'.repeat(64),
			targets: ['attn_q'],
		})
		const llamaOtherBase = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			base: 'b'.repeat(64),
			targets: ['attn_q'],
		})
		const qwen = buildSampleAdapter(TINY_HYBRID_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q'],
		})
		const wideLlama = buildSampleAdapter(TINY_Q80_ARCHITECTURE, {
			rank: 2,
			alpha: 4,
			targets: ['attn_q'],
		})
		const empty = await captureProduction(() => combineAdapters([]))
		const badWeight = await captureProduction(() =>
			combineAdapters([{ adapter: llama, weight: Number.NaN }]),
		)
		const badAlpha = await captureProduction(() =>
			combineAdapters([{ adapter: llama }], { alpha: 0 }),
		)
		const badFamily = await captureProduction(() =>
			combineAdapters([{ adapter: llama }, { adapter: qwen }]),
		)
		const badBase = await captureProduction(() =>
			combineAdapters([{ adapter: llama }, { adapter: llamaOtherBase }]),
		)
		const badShape = await captureProduction(() =>
			combineAdapters([{ adapter: llama }, { adapter: wideLlama }]),
		)
		const aborted = await captureProduction(() =>
			combineAdapters([{ adapter: llama }], { signal: AbortSignal.abort() }),
		)
		expect([
			extractCode(empty),
			extractCode(badWeight),
			extractCode(badAlpha),
			extractCode(badFamily),
			extractCode(badBase),
			extractCode(badShape),
			extractCode(aborted),
		]).toStrictEqual(['ARGUMENT', 'ARGUMENT', 'ARGUMENT', 'BINDING', 'BINDING', 'BINDING', 'ABORT'])
	})
})

describe('buildAdapterGGUF with 3D expert pairs', () => {
	it('writes [columns, rank, experts] and [rank, rows, experts] extents that readAdapter restores bit-for-bit', async () => {
		const adapter = buildStackedAdapter(TINY_MOE_ARCHITECTURE, {
			targets: ['attn_q', 'ffn_gate_exps', 'ffn_down_exps'],
		})
		const bytes = buildAdapterGGUF(adapter)
		const header = readGGUFHeader(bytes)
		expect(
			header.tensors
				.filter((tensor) => tensor.name.startsWith('blk.0.'))
				.map((tensor) => [tensor.name, tensor.dimensions]),
		).toStrictEqual([
			['blk.0.attn_q.weight.lora_a', [16, 2]],
			['blk.0.attn_q.weight.lora_b', [2, 16]],
			['blk.0.ffn_gate_exps.weight.lora_a', [16, 2, 4]],
			['blk.0.ffn_gate_exps.weight.lora_b', [2, 16, 4]],
			['blk.0.ffn_down_exps.weight.lora_a', [16, 2, 4]],
			['blk.0.ffn_down_exps.weight.lora_b', [2, 16, 4]],
		])
		const reloaded = await readAdapter(new MemorySource(bytes))
		expect(reloaded.pairs.map((pair) => [pair.name, pair.experts])).toStrictEqual(
			adapter.pairs.map((pair) => [pair.name, pair.experts]),
		)
		expect(reloaded.pairs.map((pair) => [viewBytes(pair.down), viewBytes(pair.up)])).toStrictEqual(
			adapter.pairs.map((pair) => [viewBytes(pair.down), viewBytes(pair.up)]),
		)
	})
})

describe('buildAdapterGGUF storage formats', () => {
	const adapter = buildStackedAdapter(TINY_MOE_ARCHITECTURE, {
		targets: ['attn_q', 'ffn_gate_exps'],
	})
	const binding = { digest: adapter.digest, family: adapter.family, alpha: adapter.alpha }

	it('writes byte-identical F32 output for an omitted and an explicit format', () => {
		const omitted = buildAdapterGGUF(adapter)
		const header = readGGUFHeader(omitted)
		const first = requireValue(header.tensors[0])
		const start = header.offset + first.offset
		expect(buildAdapterGGUF(adapter, 'F32')).toStrictEqual(omitted)
		expect(new Set(header.tensors.map((tensor) => tensor.format))).toStrictEqual(new Set(['F32']))
		expect(omitted.slice(start, start + computeTensorBytes(first))).toStrictEqual(
			viewBytes(requireValue(adapter.pairs[0]).down),
		)
	})

	it.for([
		['F32', 0],
		['F16', 1],
		['BF16', 30],
	] as const)('stores every %s tensor under GGML type %i', ([format, code]) => {
		const bytes = buildAdapterGGUF(adapter, format)
		const header = readGGUFHeader(bytes)
		// Latin-1 maps each byte to one character, so a text index is a byte index.
		const text = new TextDecoder('latin1').decode(bytes)
		const view = new DataView(bytes.buffer)
		const codes = header.tensors.map((tensor) =>
			view.getUint32(
				text.indexOf(tensor.name) + tensor.name.length + 4 + 8 * tensor.dimensions.length,
				true,
			),
		)
		expect(codes).toStrictEqual(Array.from({ length: 2 * adapter.pairs.length }, () => code))
	})

	it.for(['F16', 'BF16'] as const)('halves the tensor bytes in %s', (format) => {
		const full = buildAdapterGGUF(adapter)
		const compact = buildAdapterGGUF(adapter, format)
		const fullHeader = readGGUFHeader(full)
		const compactHeader = readGGUFHeader(compact)
		const values = adapter.pairs.reduce((sum, pair) => sum + pair.down.length + pair.up.length, 0)
		expect(compactHeader.offset).toBe(fullHeader.offset)
		// Each tensor here fills whole GGUF_ALIGNMENT blocks in both widths, so no padding is counted.
		expect(full.length - fullHeader.offset).toBe(4 * values)
		expect(compact.length - compactHeader.offset).toBe(2 * values)
	})

	it.for([
		['F16', 2 ** -11, 2 ** -25],
		['BF16', 2 ** -8, 2 ** -134],
	] as const)(
		'restores 2D and 3D expert pairs from %s within half a unit in the last place',
		async ([format, relative, absolute]) => {
			const bytes = buildAdapterGGUF(adapter, format)
			const reloaded = await readAdapter(new MemorySource(bytes))
			const created = await createAdapter(new MemorySource(bytes))
			expect(reloaded.pairs.map((pair) => [pair.name, pair.experts])).toStrictEqual(
				adapter.pairs.map((pair) => [pair.name, pair.experts]),
			)
			expect(created.pairs).toStrictEqual(reloaded.pairs)
			const expected = adapter.pairs.flatMap((pair) => [...pair.down, ...pair.up])
			const actual = reloaded.pairs.flatMap((pair) => [...pair.down, ...pair.up])
			expect(actual.length).toBe(expected.length)
			expect(
				expected.filter(
					(value, index) =>
						Math.abs(value - (actual[index] ?? Number.NaN)) >
						Math.max(Math.abs(value) * relative, absolute),
				),
			).toStrictEqual([])
			expect(actual).not.toStrictEqual(expected)
		},
	)

	it.for([
		{
			format: 'F16',
			stored: [
				[0, 0],
				[-0, -0],
				[1.5, 1.5],
				[-2.25, -2.25],
				[2 ** -24, 2 ** -24],
				[-3 * 2 ** -24, -3 * 2 ** -24],
				[-(2 ** -26), -0],
				[1 + 2 ** -11, 1],
				[1 + 3 * 2 ** -11, 1 + 2 ** -9],
				[65_519.996_093_75, 65_504],
				[-65_519.996_093_75, -65_504],
			],
		},
		{
			format: 'BF16',
			stored: [
				[0, 0],
				[-0, -0],
				[1.5, 1.5],
				[-2.25, -2.25],
				[2 ** -133, 2 ** -133],
				[-3 * 2 ** -133, -3 * 2 ** -133],
				[-(2 ** -135), -0],
				[1 + 2 ** -8, 1],
				[1 + 3 * 2 ** -8, 1 + 2 ** -6],
				[(2 - 2 ** -7) * 2 ** 127, (2 - 2 ** -7) * 2 ** 127],
				[-(2 - 2 ** -7) * 2 ** 127, -(2 - 2 ** -7) * 2 ** 127],
			],
		},
	] as const)(
		'rounds signed zeros, subnormals, ties, and the largest magnitudes to the nearest $format value',
		async ({ format, stored }) => {
			const pairs = adapter.pairs.map((pair) => ({
				...pair,
				up: Float32Array.from(pair.up, (value, index) => stored[index]?.[0] ?? value),
			}))
			const bytes = buildAdapterGGUF({ ...binding, pairs }, format)
			const reloaded = await readAdapter(new MemorySource(bytes))
			const expected = viewBytes(Float32Array.from(stored, ([, value]) => value))
			expect(
				reloaded.pairs.map((pair) => viewBytes(pair.up.slice(0, stored.length))),
			).toStrictEqual(adapter.pairs.map(() => expected))
		},
	)

	it.for([
		['F16', 70_000],
		['F16', -70_000],
		['F16', 65_520],
		['BF16', 3.402_823_466_385_288_6e38],
		['BF16', -3.402_823_466_385_288_6e38],
		['BF16', (2 - 2 ** -8) * 2 ** 127],
	] as const)(
		'refuses a finite weight that %s rounds to an infinity from %d',
		async ([format, value]) => {
			const pairs = adapter.pairs.map((pair) => ({
				...pair,
				up: Float32Array.from(pair.up, (weight, index) => (index === 3 ? value : weight)),
			}))
			const refused = captureError(() => buildAdapterGGUF({ ...binding, pairs }, format))
			expect(isInferError(refused) && [refused.code, refused.context]).toStrictEqual([
				'ARGUMENT',
				{ name: 'blk.0.attn_q.weight.lora_b', format, index: 3 },
			])
			const kept = await readAdapter(
				new MemorySource(buildAdapterGGUF({ ...binding, pairs }, 'F32')),
			)
			expect(kept.pairs.map((pair) => pair.up[3])).toStrictEqual(
				adapter.pairs.map(() => Math.fround(value)),
			)
		},
	)

	it.for(['F32', 'F16', 'BF16'] as const)('refuses NaN and infinite weights in %s', (format) => {
		const codes = [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY].map((value) => {
			const pairs = adapter.pairs.map((pair) => ({
				...pair,
				down: Float32Array.from(pair.down, () => value),
			}))
			const refused = captureError(() => buildAdapterGGUF({ ...binding, pairs }, format))
			return isInferError(refused) && refused.code
		})
		expect(codes).toStrictEqual(['ARGUMENT', 'ARGUMENT', 'ARGUMENT'])
	})

	it('refuses an unlisted format', () => {
		const codes = ['Q8_0', 'f16', '', 1, null].map((format) => {
			const refused = captureError(() =>
				invokeUnchecked<unknown>(undefined, buildAdapterGGUF, [adapter, format]),
			)
			return isInferError(refused) && refused.code
		})
		expect(codes).toStrictEqual(Array.from({ length: 5 }, () => 'ARGUMENT'))
	})
})

describe('export and merge finite range', () => {
	const section = buildSampleSection(TINY_ARCHITECTURE, { includeOutput: true })
	const sectionBinding = { digest: section.digest, family: section.family }
	// Alpha equals the rank, so a merge scales each delta by exactly 1.
	const adapter = buildSampleAdapter(TINY_ARCHITECTURE, {
		rank: 2,
		alpha: 2,
		targets: ['ffn_up'],
	})
	const binding = { digest: adapter.digest, family: adapter.family, alpha: adapter.alpha }
	const target = 'blk.0.ffn_up.weight'
	// The largest finite single, and the smallest magnitude BF16 rounds to an infinity (a tie).
	const largest = 3.402_823_466_385_288_6e38
	const tie = (2 - 2 ** -8) * 2 ** 127

	it.for([
		['F32', Number.NaN],
		['F32', Number.POSITIVE_INFINITY],
		['F32', Number.NEGATIVE_INFINITY],
		['BF16', Number.NaN],
		['BF16', Number.NEGATIVE_INFINITY],
		['BF16', largest],
		['BF16', -largest],
		['BF16', tie],
		['BF16', -tie],
	] as const)('refuses to encode a GGUF %s value from %d', ([format, value]) => {
		const refused = captureError(() => encodeGGUFValues(Float32Array.of(1, 2, value), format))
		expect(isInferError(refused) && [refused.code, refused.context]).toStrictEqual([
			'ARGUMENT',
			{ format, index: 2 },
		])
	})

	it('encodes the largest finite magnitudes each GGUF format holds', () => {
		const bound = (2 - 2 ** -7) * 2 ** 127
		// One single-precision step below the tie, which rounds down to the bound.
		const below = tie - 2 ** 104
		const single = Float32Array.of(largest, -largest, tie, -tie)
		expect(widenTensor(encodeGGUFValues(single, 'F32'), 'F32')).toStrictEqual(single)
		expect(
			widenTensor(encodeGGUFValues(Float32Array.of(bound, -bound, below, -below), 'BF16'), 'BF16'),
		).toStrictEqual(Float32Array.of(bound, -bound, bound, -bound))
	})

	it.for([largest, -largest, tie] as const)(
		'refuses a finite section weight that BF16 rounds to an infinity from %d and keeps it in F32',
		async (value) => {
			const entries = section.entries
				.filter((entry) => entry.name === target)
				.map((entry) => ({
					...entry,
					values: Float32Array.from(entry.values, (weight, index) =>
						index === 5 ? value : weight,
					),
				}))
			const refused = captureError(() => buildSectionGGUF({ ...sectionBinding, entries }, 'BF16'))
			expect(isInferError(refused) && [refused.code, refused.context]).toStrictEqual([
				'ARGUMENT',
				{ name: target, format: 'BF16' },
			])
			const kept = await readSectionGGUF(
				new MemorySource(buildSectionGGUF({ ...sectionBinding, entries })),
			)
			expect(kept.entries.map((entry) => entry.values[5])).toStrictEqual([Math.fround(value)])
		},
	)

	it('refuses NaN and infinite section weights in every format', () => {
		const codes = (['F32', 'BF16', 'Q8_0'] as const).flatMap((format) =>
			[Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY].map((value) => {
				const entries = section.entries.map((entry) => ({
					...entry,
					values: Float32Array.from(entry.values, () => value),
				}))
				const refused = captureError(() => buildSectionGGUF({ ...sectionBinding, entries }, format))
				return isInferError(refused) && refused.code
			}),
		)
		expect(codes).toStrictEqual(Array.from({ length: 9 }, () => 'ARGUMENT'))
	})

	it.for([largest, tie] as const)(
		'refuses a merged GGUF weight that BF16 rounds to an infinity from %d and keeps it in F32',
		async (value) => {
			const source = new MemorySource(buildTinyBase())
			const pushed = new Adapter({
				...binding,
				scale: 1,
				pairs: adapter.pairs.map((pair) => ({
					...pair,
					down: Float32Array.from(pair.down, (_, index) => (index === 0 ? 1 : 0)),
					up: Float32Array.from(pair.up, (_, index) => (index === 0 ? value : 0)),
				})),
			})
			const refused = await captureProduction(() =>
				collectAsyncBytes(mergeGGUF({ source, adapter: pushed, format: 'BF16' })),
			)
			expect(extractCode(refused)).toBe('ARGUMENT')
			const kept = await collectAsyncBytes(mergeGGUF({ source, adapter: pushed }))
			const pair = requireValue(pushed.pairs[0])
			const tensor = readNamedTensor(kept, readGGUFHeader(kept), pair.name, [
				pair.columns,
				pair.rows,
			])
			expect(tensor[0]).toBe(Math.fround(value))
		},
	)

	it.for([
		['F16', 70_000],
		['F16', -70_000],
		['BF16', largest],
		['BF16', -largest],
		['BF16', tie],
	] as const)(
		'refuses a merged safetensors weight that a %s base rounds to an infinity from %d',
		async ([format, value]) => {
			const pushed = new Adapter({
				...binding,
				scale: 1,
				pairs: adapter.pairs.map((pair) => ({
					...pair,
					down: Float32Array.from(pair.down, (_, index) => (index === 0 ? 1 : 0)),
					up: Float32Array.from(pair.up, (_, index) => (index === 0 ? value : 0)),
				})),
			})
			const options = { adapter: pushed, architecture: TINY_ARCHITECTURE }
			const refused = await captureProduction(() =>
				collectAsyncBytes(
					mergeSafetensors({
						...options,
						source: new MemorySource(buildSampleSafetensorsBase(TINY_ARCHITECTURE, format)),
					}),
				),
			)
			const kept = await captureProduction(() =>
				collectAsyncBytes(
					mergeSafetensors({
						...options,
						source: new MemorySource(buildSampleSafetensorsBase(TINY_ARCHITECTURE, 'F32')),
					}),
				),
			)
			expect([extractCode(refused), extractCode(kept)]).toStrictEqual(['ARGUMENT', undefined])
		},
	)

	it.for([target, 'output.weight'] as const)(
		'refuses a merged section tensor %s that BF16 rounds to an infinity in GGUF',
		async (name) => {
			const outcomes = await Promise.all(
				([tie, (2 - 2 ** -7) * 2 ** 127] as const).map((value) => {
					const patch = new Section({
						...sectionBinding,
						entries: section.entries
							.filter((entry) => entry.name === name)
							.map((entry) => ({ ...entry, values: Float32Array.from(entry.values, () => value) })),
					})
					return captureProduction(() =>
						collectAsyncBytes(
							mergeGGUF({
								source: new MemorySource(buildTinyBase()),
								section: patch,
								format: 'BF16',
							}),
						),
					)
				}),
			)
			expect(outcomes.map((outcome) => outcome.status)).toStrictEqual(['rejected', 'fulfilled'])
			expect(outcomes.map(extractCode)).toStrictEqual(['ARGUMENT', undefined])
		},
	)

	it.for([target, 'output.weight'] as const)(
		'refuses a merged section tensor %s that an F16 base rounds to an infinity in safetensors',
		async (name) => {
			const hf = buildSampleLlamaHFCheckpoint({ ...TINY_ARCHITECTURE, layers: 1 }, 'F16', 7401)
			const sample = buildSampleSection(hf.architecture, { includeOutput: true })
			const outcomes = await Promise.all(
				[65_520, -65_520, 65_504].map((value) => {
					const patch = new Section({
						...sectionBinding,
						entries: sample.entries
							.filter((entry) => entry.name === name)
							.map((entry) => ({ ...entry, values: Float32Array.from(entry.values, () => value) })),
					})
					return captureProduction(() =>
						collectAsyncBytes(
							mergeSafetensors({
								source: new MemorySource(hf.weights),
								section: patch,
								architecture: hf.architecture,
							}),
						),
					)
				}),
			)
			expect(outcomes.map((outcome) => outcome.status)).toStrictEqual([
				'rejected',
				'rejected',
				'fulfilled',
			])
			expect(outcomes.map(extractCode)).toStrictEqual(['ARGUMENT', 'ARGUMENT', undefined])
		},
	)

	it.for([Number.NaN, Number.POSITIVE_INFINITY] as const)(
		'refuses to merge onto a base weight of %d',
		async (value) => {
			const ggufBase = buildTinyBase()
			const header = readGGUFHeader(ggufBase)
			const tensor = requireValue(header.tensors.find((entry) => entry.name === target))
			new DataView(ggufBase.buffer).setFloat32(header.offset + tensor.offset, value, true)
			const hfBase = buildSampleSafetensorsBase(TINY_ARCHITECTURE, 'F32')
			const [hfTensors, hfOffset] = readSafetensors(hfBase)
			const hfTensor = requireValue(
				hfTensors.find((entry) => entry.name === 'model.layers.0.mlp.up_proj.weight'),
			)
			new DataView(hfBase.buffer).setFloat32(hfOffset + hfTensor.offset, value, true)
			const outcomes = await Promise.all([
				captureProduction(() =>
					collectAsyncBytes(mergeGGUF({ source: new MemorySource(ggufBase), adapter })),
				),
				captureProduction(() =>
					collectAsyncBytes(
						mergeSafetensors({
							source: new MemorySource(hfBase),
							adapter,
							architecture: TINY_ARCHITECTURE,
						}),
					),
				),
			])
			expect(outcomes.map(extractCode)).toStrictEqual(['ARGUMENT', 'ARGUMENT'])
		},
	)

	it('refuses a strip whose finite base and finite delta sum past single precision', () => {
		const pair = {
			...requireValue(adapter.pairs[0]),
			columns: 1,
			rows: 1,
			rank: 1,
			down: Float32Array.of(1),
			up: Float32Array.of(largest),
		}
		const refused = captureError(() => addLoRAStrip(Float32Array.of(largest), pair, 0, 1, 1))
		expect(isInferError(refused) && [refused.code, refused.context]).toStrictEqual([
			'ARGUMENT',
			{ name: pair.name, expert: 0, row: 0, column: 0 },
		])
		expect(addLoRAStrip(Float32Array.of(-largest), pair, 0, 1, 1)).toStrictEqual(Float32Array.of(0))
	})

	it('accumulates a section and an adapter in F32 and narrows the sum once', async () => {
		// Each half step alone ties back to 1 in BF16; the F32 sum of both is the next BF16 value.
		const patch = new Section({
			...sectionBinding,
			entries: section.entries
				.filter((entry) => entry.name === target)
				.map((entry) => ({ ...entry, values: Float32Array.from(entry.values, () => 1 + 2 ** -8) })),
		})
		const nudge = new Adapter({
			...binding,
			scale: 1,
			pairs: adapter.pairs
				.filter((pair) => pair.name === target)
				.map((pair) => ({
					...pair,
					down: Float32Array.from(pair.down, (_, index) => (index < pair.columns ? 1 : 0)),
					up: Float32Array.from(pair.up, (_, index) => (index % pair.rank === 0 ? 2 ** -8 : 0)),
				})),
		})
		const extents = [TINY_ARCHITECTURE.dimension, TINY_ARCHITECTURE.width]
		const read = await Promise.all(
			[{ section: patch }, { section: patch, adapter: nudge }].map((parts) =>
				collectAsyncBytes(
					mergeGGUF({ source: new MemorySource(buildTinyBase()), ...parts, format: 'BF16' }),
				).then((bytes) => [
					...new Set(readNamedTensor(bytes, readGGUFHeader(bytes), target, extents)),
				]),
			),
		)
		expect(read).toStrictEqual([[1], [1 + 2 ** -7]])
	})

	it('combines adapters in F32 past the BF16 step and refuses a combined overflow', async () => {
		const first = new Adapter({
			...binding,
			scale: 1,
			pairs: adapter.pairs.map((pair) => ({ ...pair, up: Float32Array.from(pair.up, () => 1) })),
		})
		const second = new Adapter({
			...binding,
			scale: 1,
			pairs: adapter.pairs.map((pair) => ({
				...pair,
				up: Float32Array.from(pair.up, () => 2 ** -20),
			})),
		})
		const vast = new Adapter({
			...binding,
			scale: 1,
			pairs: adapter.pairs.map((pair) => ({
				...pair,
				up: Float32Array.from(pair.up, () => largest),
			})),
		})
		const combined = await combineAdapters([{ adapter: first }, { adapter: second }])
		expect([...new Set(combined.pairs.flatMap((pair) => [...pair.up]))]).toStrictEqual([
			1 + 2 ** -20,
		])
		const narrowed = await readAdapter(new MemorySource(buildAdapterGGUF(combined, 'BF16')))
		expect([...new Set(narrowed.pairs.flatMap((pair) => [...pair.up]))]).toStrictEqual([1])
		const unlike = buildSampleAdapter(TINY_ARCHITECTURE, {
			rank: 2,
			alpha: 2,
			seed: 9301,
			targets: ['ffn_up'],
		})
		// The unlike basis stacks to rank 4 at alpha 2, which doubles every contributed weight.
		const outcomes = await Promise.all([
			captureProduction(() => combineAdapters([{ adapter: vast }, { adapter: vast }])),
			captureProduction(() => combineAdapters([{ adapter: vast, weight: 2 }])),
			captureProduction(() => combineAdapters([{ adapter: vast }, { adapter: unlike }])),
		])
		expect(outcomes.map(extractCode)).toStrictEqual(['ARGUMENT', 'ARGUMENT', 'ARGUMENT'])
	})
})

describe('combineAdapters with 3D expert pairs', () => {
	const first = buildStackedAdapter(TINY_MOE_ARCHITECTURE, {
		rank: 2,
		alpha: 4,
		seed: 9301,
		targets: ['ffn_gate_exps'],
	})
	const shared = new Adapter({
		digest: '1'.repeat(64),
		family: first.family,
		alpha: 4,
		pairs: first.pairs.map((pair) => ({
			...pair,
			up: Float32Array.from(pair.up, (value) => Math.fround(value * -0.5)),
		})),
	})
	const other = buildStackedAdapter(TINY_MOE_ARCHITECTURE, {
		rank: 3,
		alpha: 6,
		seed: 9302,
		targets: ['ffn_gate_exps'],
	})

	it('merges per expert linearly on a shared basis and by rank concatenation otherwise', async () => {
		const linear = await combineAdapters([
			{ adapter: first, weight: 0.6 },
			{ adapter: shared, weight: 0.4 },
		])
		const concatenated = await combineAdapters([
			{ adapter: first, weight: 0.7 },
			{ adapter: other, weight: -0.3 },
		])
		const head = requireValue(first.pairs[0])
		const sharedPair = requireValue(shared.pairs[0])
		const otherPair = requireValue(other.pairs[0])
		const linearPair = requireValue(linear.pairs[0])
		const concatenatedPair = requireValue(concatenated.pairs[0])
		expect([
			linearPair.experts,
			linearPair.rank,
			concatenatedPair.experts,
			concatenatedPair.rank,
		]).toStrictEqual([4, 2, 4, 5])
		const zero = new Float32Array(head.rows * head.columns)
		const gaps = Array.from({ length: 4 }, (_, expert) => {
			const expectedLinear = addLoRAStrip(
				addLoRAStrip(zero, extractExpertPair(head, expert), 0, head.rows, 0.6 * 2),
				extractExpertPair(sharedPair, expert),
				0,
				head.rows,
				0.4 * 2,
			)
			const actualLinear = addLoRAStrip(
				zero,
				linearPair,
				0,
				head.rows,
				linearPair.alpha / linearPair.rank,
				expert,
			)
			const expectedConcatenated = addLoRAStrip(
				addLoRAStrip(zero, extractExpertPair(head, expert), 0, head.rows, 0.7 * 2),
				extractExpertPair(otherPair, expert),
				0,
				head.rows,
				-0.3 * 2,
			)
			const actualConcatenated = addLoRAStrip(
				zero,
				concatenatedPair,
				0,
				head.rows,
				concatenatedPair.alpha / concatenatedPair.rank,
				expert,
			)
			return Math.max(
				...Array.from(expectedLinear, (value, index) =>
					Math.abs(value - (actualLinear[index] ?? 0)),
				),
				...Array.from(expectedConcatenated, (value, index) =>
					Math.abs(value - (actualConcatenated[index] ?? 0)),
				),
			)
		})
		expect(Math.max(...gaps)).toBeLessThan(1e-5)
		expect(Math.max(...Array.from(linearPair.up, Math.abs))).toBeGreaterThan(0)
		const bytes = buildAdapterGGUF(concatenated)
		expect(concatenated.digest).toBe(await digestBytes(bytes))
		const reloaded = await readAdapter(new MemorySource(bytes))
		expect(reloaded.pairs.map((pair) => [pair.name, pair.rank, pair.experts])).toStrictEqual([
			['blk.0.ffn_gate_exps.weight', 5, 4],
			['blk.1.ffn_gate_exps.weight', 5, 4],
		])
	})

	it('refuses combining pairs whose expert counts differ with BINDING', async () => {
		const fewer = buildStackedAdapter(
			{ ...TINY_MOE_ARCHITECTURE, moe: { experts: 2, active: 1 } },
			{ targets: ['ffn_gate_exps'] },
		)
		const outcome = await captureProduction(() =>
			combineAdapters([{ adapter: first }, { adapter: fewer }]),
		)
		expect(extractCode(outcome)).toBe('BINDING')
	})
})

describe('mergeGGUF with 3D expert stacks', () => {
	it('merges every expert slice of a 3D adapter strip by strip and matches dynamic Backbone + Adapter logits', async () => {
		const baseBytes = buildSeededTinyBase(TINY_MOE_ARCHITECTURE)
		const adapter = buildStackedAdapter(TINY_MOE_ARCHITECTURE, { rank: 2, alpha: 4, seed: 9401 })
		const zeroMerged = await collectAsyncBytes(
			mergeGGUF({ source: new MemorySource(baseBytes), adapter, scale: 0 }),
		)
		expect(zeroMerged).toStrictEqual(baseBytes)
		const merged = await collectAsyncBytes(
			mergeGGUF({ source: new MemorySource(baseBytes), adapter, format: 'F32', strip: 3 }),
		)
		const pair = requireValue(
			adapter.pairs.find((entry) => entry.name === 'blk.1.ffn_down_exps.weight'),
		)
		const experts = requireValue(pair.experts)
		const extents = [pair.columns, pair.rows, experts]
		const before = readNamedTensor(baseBytes, readGGUFHeader(baseBytes), pair.name, extents)
		const after = readNamedTensor(merged, readGGUFHeader(merged), pair.name, extents)
		const span = pair.rows * pair.columns
		const expected = Array.from({ length: experts }, (_, expert) =>
			Array.from(
				addLoRAStrip(
					before.subarray(expert * span, (expert + 1) * span),
					extractExpertPair(pair, expert),
					0,
					pair.rows,
					pair.alpha / pair.rank,
				),
			),
		).flat()
		expect(Array.from(after)).toStrictEqual(expected)
		expect(Array.from(after)).not.toStrictEqual(Array.from(before))

		const dynamicBackbone = await createBackbone(new MemorySource(baseBytes), {
			executor: createSerialExecutor(),
			strict: true,
			adapter,
		})
		const mergedBackbone = await createBackbone(new MemorySource(merged), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			const tokens = dynamicBackbone.tokenizer.encode('hello')
			const dynamicLogits = await dynamicBackbone.predict(tokens)
			const mergedLogits = await mergedBackbone.predict(tokens)
			const maxDiff = Math.max(
				...Array.from(dynamicLogits, (value, index) =>
					Math.abs(value - (mergedLogits[index] ?? 0)),
				),
			)
			expect(maxDiff).toBeLessThan(1e-4)
		} finally {
			await dynamicBackbone.destroy()
			await mergedBackbone.destroy()
		}
	})

	it('replaces 3D expert stacks and the 1D gain of a section patch exactly', async () => {
		const baseBytes = buildSeededTinyBase(TINY_MOE_ARCHITECTURE)
		const section = buildStackedSection(TINY_MOE_ARCHITECTURE)
		const merged = await collectAsyncBytes(
			mergeGGUF({ source: new MemorySource(baseBytes), section, strip: 5 }),
		)
		const header = readGGUFHeader(merged)
		const extents: ReadonlyArray<readonly [name: string, dimensions: readonly number[]]> = [
			['blk.0.ffn_norm.weight', [16]],
			['blk.0.ffn_gate_exps.weight', [16, 16, 4]],
			['blk.0.ffn_up_exps.weight', [16, 16, 4]],
			['blk.0.ffn_down_exps.weight', [16, 16, 4]],
		]
		expect(
			extents.map(([name, dimensions]) =>
				viewBytes(readNamedTensor(merged, header, name, dimensions)),
			),
		).toStrictEqual(
			extents.map(([name]) =>
				viewBytes(requireValue(section.entries.find((entry) => entry.name === name)).values),
			),
		)
	})

	it('refuses a 3D adapter pair whose expert count differs from the base stack with BINDING', async () => {
		const baseBytes = buildSeededTinyBase(TINY_MOE_ARCHITECTURE)
		const fewer = buildStackedAdapter(
			{ ...TINY_MOE_ARCHITECTURE, moe: { experts: 2, active: 1 } },
			{ targets: ['ffn_up_exps'] },
		)
		const outcome = await captureProduction(() =>
			collectAsyncBytes(mergeGGUF({ source: new MemorySource(baseBytes), adapter: fewer })),
		)
		expect(extractCode(outcome)).toBe('BINDING')
	})
})

describe('buildSectionGGUF with 3D expert entries', () => {
	const section = buildStackedSection(TINY_MOE_ARCHITECTURE)

	it.for(['F32', 'BF16'] as const)(
		'stores 3D expert entries with [columns, rows, experts] extents in %s and readSectionGGUF restores experts',
		async (format) => {
			const bytes = buildSectionGGUF(section, format)
			expect(
				readGGUFHeader(bytes).tensors.map((tensor) => [tensor.name, tensor.dimensions]),
			).toStrictEqual([
				['blk.0.ffn_norm.weight', [16]],
				['blk.0.ffn_gate_exps.weight', [16, 16, 4]],
				['blk.0.ffn_up_exps.weight', [16, 16, 4]],
				['blk.0.ffn_down_exps.weight', [16, 16, 4]],
			])
			const reloaded = await readSectionGGUF(new MemorySource(bytes))
			expect(reloaded.entries.map((entry) => [entry.name, entry.experts])).toStrictEqual([
				['blk.0.ffn_norm.weight', undefined],
				['blk.0.ffn_gate_exps.weight', 4],
				['blk.0.ffn_up_exps.weight', 4],
				['blk.0.ffn_down_exps.weight', 4],
			])
		},
	)

	it('restores every F32 3D expert entry bit-for-bit', async () => {
		const reloaded = await readSectionGGUF(new MemorySource(buildSectionGGUF(section, 'F32')))
		expect(
			section.entries.map((entry) =>
				viewBytes(requireValue(reloaded.entries.find((got) => got.name === entry.name)).values),
			),
		).toStrictEqual(section.entries.map((entry) => viewBytes(entry.values)))
	})

	it('restores every BF16 3D expert entry within cosine 0.999', async () => {
		const reloaded = await readSectionGGUF(new MemorySource(buildSectionGGUF(section, 'BF16')))
		const cosines = section.entries.map((entry) =>
			computeCosine(
				entry.values,
				requireValue(reloaded.entries.find((got) => got.name === entry.name)).values,
			),
		)
		expect(Math.min(...cosines)).toBeGreaterThanOrEqual(0.999)
	})
})

describe('buildSectionGGUF and readSectionGGUF', () => {
	it.for(['F32', 'BF16', 'Q8_0'] as const)(
		'round-trips Section GGUF v3 patch in %s format and preserves metadata and binding checks',
		async (format) => {
			const baseBytes = buildTinyBase(TINY_Q80_ARCHITECTURE)
			const baseDigest = await digestBytes(baseBytes)
			const section = buildSampleSection(TINY_Q80_ARCHITECTURE, {
				base: baseDigest,
				includeOutput: true,
			})
			const bytes = buildSectionGGUF(section, format)
			const header = readGGUFHeader(bytes)
			expect(header.metadata.get(SECTION_KEYS.role)).toStrictEqual({
				encoding: 'string',
				value: SECTION_PATCH_TYPE,
			})
			expect(header.metadata.get(SECTION_KEYS.version)).toStrictEqual({
				encoding: 'uint32',
				value: SECTION_PATCH_VERSION,
			})
			expect(header.metadata.get(SECTION_KEYS.base)).toStrictEqual({
				encoding: 'string',
				value: baseDigest,
			})

			const reloaded = await readSectionGGUF(new MemorySource(bytes), { base: baseDigest })
			expect(reloaded.family).toBe(section.family)
			expect(reloaded.base).toBe(baseDigest)
			expect(reloaded.entries.map((entry) => entry.name).toSorted()).toStrictEqual(
				section.entries.map((entry) => entry.name).toSorted(),
			)
			for (const expected of section.entries) {
				const got = requireValue(reloaded.entries.find((entry) => entry.name === expected.name))
				const maxErr = Math.max(
					...Array.from(expected.values, (value, index) =>
						Math.abs(value - (got.values[index] ?? 0)),
					),
				)
				expect(computeCosine(expected.values, got.values)).toBeGreaterThanOrEqual(
					format === 'F32' ? 0.999999 : 0.999,
				)
				expect(maxErr).toBeLessThanOrEqual(format === 'F32' ? 0 : 0.01)
			}

			const wrongBase = await captureProduction(() =>
				readSectionGGUF(new MemorySource(bytes), { base: 'f'.repeat(64) }),
			)
			const aborted = await captureProduction(() =>
				readSectionGGUF(new MemorySource(bytes), { signal: AbortSignal.abort() }),
			)
			const malformed = await captureProduction(() =>
				readSectionGGUF(new MemorySource(Uint8Array.of(1, 2, 3, 4))),
			)
			expect([extractCode(wrongBase), extractCode(aborted), extractCode(malformed)]).toStrictEqual([
				'BINDING',
				'ABORT',
				'FORMAT',
			])
		},
	)
})

describe('permuteSectionEntry', () => {
	it('inverts llama rotary deinterleave, qwen35 4B value-head permutation, and ssm_a <-> A_log transform', () => {
		const llamaSection = buildSampleSection(TINY_ARCHITECTURE)
		const qEntry = requireValue(llamaSection.entries.find((entry) => entry.target === 'attn_q'))
		const hfQ = permuteSectionEntry(qEntry, TINY_ARCHITECTURE, false)
		const backQ = permuteSectionEntry(hfQ, TINY_ARCHITECTURE, true)
		expect(hfQ.values).not.toStrictEqual(qEntry.values)
		expect(backQ.values).toStrictEqual(qEntry.values)

		const qwenSection = buildSampleSection(QWEN35_4B_SAMPLE_ARCHITECTURE, {
			includeRecurrent: true,
		})
		for (const entry of qwenSection.entries) {
			const toHf = permuteSectionEntry(entry, QWEN35_4B_SAMPLE_ARCHITECTURE, false)
			const backToGguf = permuteSectionEntry(toHf, QWEN35_4B_SAMPLE_ARCHITECTURE, true)
			const maxErr = Math.max(
				...Array.from(entry.values, (value, index) =>
					Math.abs(value - (backToGguf.values[index] ?? 0)),
				),
			)
			expect(maxErr).toBeLessThanOrEqual(entry.target === 'ssm_a' ? 1e-5 : 0)
		}
	})
})

describe('mergeGGUF and mergeSafetensors with section parity', () => {
	it.for(['F32', 'BF16', 'Q8_0'] as const)(
		'merges a Section standalone and combined with an Adapter into GGUF (%s) matching Backbone.section logits',
		async (format) => {
			const baseBytes =
				format === 'F32'
					? buildTinyBase(TINY_Q80_ARCHITECTURE)
					: buildQ80TinyBase(TINY_Q80_ARCHITECTURE)
			const baseSource = new MemorySource(baseBytes)
			const baseDigest = await digestBytes(baseBytes)
			const section = buildSampleSection(TINY_Q80_ARCHITECTURE, {
				base: baseDigest,
				includeOutput: true,
			})
			const adapter = buildSampleAdapter(TINY_Q80_ARCHITECTURE, {
				rank: 4,
				alpha: 8,
				base: baseDigest,
				targets: ['attn_v', 'ffn_down'],
			})

			// Standalone section merge (including untied output.weight appended onto tied base)
			const mergedSectionBytes = await collectAsyncBytes(
				mergeGGUF({ source: baseSource, section, format }),
			)
			const mergedHeader = readGGUFHeader(mergedSectionBytes)
			expect(mergedHeader.tensors.some((tensor) => tensor.name === 'output.weight')).toBe(true)

			const dynamicBackbone = await createBackbone(baseSource, {
				executor: createSerialExecutor(),
				strict: true,
			})
			const mergedBackbone = await createBackbone(new MemorySource(mergedSectionBytes), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				await requireValue(dynamicBackbone.section).call(dynamicBackbone, section)
				const tokens = [1, 45, 72, 99]
				const dynLogits = await dynamicBackbone.predict(tokens)
				const mergedLogits = await mergedBackbone.predict(tokens)
				const maxDiff = Math.max(
					...Array.from(dynLogits, (value, index) => Math.abs(value - (mergedLogits[index] ?? 0))),
				)
				expect(computeCosine(dynLogits, mergedLogits)).toBeGreaterThanOrEqual(
					format === 'F32' ? 0.999999 : 0.999,
				)
				expect(maxDiff).toBeLessThanOrEqual(format === 'F32' ? 1e-5 : 0.1)

				// Combined adapter + section merge
				const combinedBytes = await collectAsyncBytes(
					mergeGGUF({ source: baseSource, adapter, section, format }),
				)
				const combinedBackbone = await createBackbone(new MemorySource(combinedBytes), {
					executor: createSerialExecutor(),
					strict: true,
				})
				try {
					await requireValue(dynamicBackbone.adapt).call(dynamicBackbone, adapter)
					const bothDyn = await dynamicBackbone.predict(tokens)
					const bothMerged = await combinedBackbone.predict(tokens)
					const combinedDiff = Math.max(
						...Array.from(bothDyn, (value, index) => Math.abs(value - (bothMerged[index] ?? 0))),
					)
					expect(computeCosine(bothDyn, bothMerged)).toBeGreaterThanOrEqual(
						format === 'F32' ? 0.999999 : 0.999,
					)
					expect(combinedDiff).toBeLessThanOrEqual(format === 'F32' ? 1e-5 : 0.1)
				} finally {
					await combinedBackbone.destroy()
				}
			} finally {
				await dynamicBackbone.destroy()
				await mergedBackbone.destroy()
			}
		},
	)

	it('merges a Section standalone and combined with an Adapter into Safetensors matching importBase + Backbone.section logits', async () => {
		const hf = buildSampleLlamaHFCheckpoint({ ...TINY_ARCHITECTURE, layers: 1 }, 'F32', 7401)
		const baseGGUF = importBase(hf.weights, hf.tokenizer, hf.config)
		const baseDigest = await digestBytes(baseGGUF)
		const section = buildSampleSection(hf.architecture, {
			base: baseDigest,
			includeNorms: true,
			includeOutput: true,
		})
		const adapter = buildSampleAdapter(hf.architecture, {
			rank: 2,
			alpha: 4,
			base: baseDigest,
			targets: ['attn_v', 'ffn_down'],
		})

		const mergedSf = await collectAsyncBytes(
			mergeSafetensors({
				source: new MemorySource(hf.weights),
				section,
				adapter,
				architecture: hf.architecture,
			}),
		)
		const [sfTensors] = readSafetensors(mergedSf)
		expect(sfTensors.some((tensor) => tensor.name === 'lm_head.weight')).toBe(true)

		const untiedConfig = hf.config.replace(
			'"tie_word_embeddings":true',
			'"tie_word_embeddings":false',
		)
		const mergedGGUF = importBase(mergedSf, hf.tokenizer, untiedConfig)
		const mergedBackbone = await createBackbone(new MemorySource(mergedGGUF), {
			executor: createSerialExecutor(),
			strict: true,
		})
		const dynBackbone = await createBackbone(new MemorySource(baseGGUF), {
			executor: createSerialExecutor(),
			strict: true,
		})
		try {
			await requireValue(dynBackbone.section).call(dynBackbone, section)
			await requireValue(dynBackbone.adapt).call(dynBackbone, adapter)
			const tokens = [1, 45, 72, 99]
			const mergedLogits = await mergedBackbone.predict(tokens)
			const dynLogits = await dynBackbone.predict(tokens)
			const maxDiff = Math.max(
				...Array.from(dynLogits, (value, index) => Math.abs(value - (mergedLogits[index] ?? 0))),
			)
			expect(maxDiff).toBeLessThanOrEqual(1e-5)
		} finally {
			await mergedBackbone.destroy()
			await dynBackbone.destroy()
		}

		// Qwen3.5 safetensors section merge (non-norm adapter targets)
		const qwenSfBase = buildSampleSafetensorsBase(TINY_HYBRID_ARCHITECTURE, 'F32')
		const qwenSection = buildSampleSection(TINY_HYBRID_ARCHITECTURE, { includeNorms: false })
		const qwenMerged = await collectAsyncBytes(
			mergeSafetensors({
				source: new MemorySource(qwenSfBase),
				section: qwenSection,
				architecture: TINY_HYBRID_ARCHITECTURE,
			}),
		)
		expect(qwenMerged.byteLength).toBe(qwenSfBase.byteLength)
	})
})

describe('Finetuner helpers and traceSections', () => {
	it('computes warmup + cosine and constant schedules accurately', () => {
		expect(computeFinetunerRate(1, 10, 0.01, 2, 'cosine')).toBeCloseTo(0.005, 8)
		expect(computeFinetunerRate(2, 10, 0.01, 2, 'cosine')).toBeCloseTo(0.01, 8)
		expect(computeFinetunerRate(6, 10, 0.01, 2, 'cosine')).toBeCloseTo(0.005, 8)
		expect(computeFinetunerRate(10, 10, 0.01, 2, 'cosine')).toBeCloseTo(0, 8)
		expect(computeFinetunerRate(10, 10, 0.01, 2, 'constant')).toBeCloseTo(0.01, 8)
	})

	it('resolves finetuner settings, admits rows with ChatTemplate and @orkestrel/template, and hashes dataset deterministically', async () => {
		const handle = await createKernelBackwardHandle(buildTinyBase())
		try {
			const rows = buildFinetuneRows(4)
			const resolved = resolveFinetunerSettings({
				mode: 'adapter',
				backward: handle.backward,
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
				rows,
				adapter: { rank: 4, alpha: 8 },
			})
			expect(resolved.mode).toBe('adapter')
			expect(resolved.optimizer.schedule).toBe('cosine')

			const badCombo = captureError(() =>
				resolveFinetunerSettings({
					mode: 'adapter',
					backward: handle.backward,
					tokenizer: handle.tokenizer,
					architecture: handle.architecture,
					base: handle.base,
					rows,
					adapter: { rank: 4, alpha: 8 },
					section: { layers: [0] },
				}),
			)
			expect(isInferError(badCombo) && badCombo.code).toBe('ARGUMENT')

			const spans = admitFinetuneRows(rows, handle.tokenizer, 64)
			expect(spans).toHaveLength(4)
			expect(requireValue(spans[0]).prompt).toBeGreaterThan(0)
			expect(requireValue(spans[0]).tokens.length).toBeGreaterThan(requireValue(spans[0]).prompt)

			const src = '{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant:'
			const chatPrompt = renderFinetunePrompt(
				[{ id: 'm1', role: 'user', content: 'hi' }],
				0,
				new ChatTemplate({ source: src }),
				undefined,
			)
			const docPrompt = renderFinetunePrompt(
				[{ id: 'm1', role: 'user', content: 'hi' }],
				0,
				undefined,
				compileTemplate(src),
			)
			expect(chatPrompt).toBe('user: hi\nassistant:')
			expect(docPrompt).toBe(chatPrompt)

			const digestA = await computeFinetuneDatasetDigest(rows)
			const digestB = await computeFinetuneDatasetDigest(rows)
			const digestC = await computeFinetuneDatasetDigest(rows.slice(0, 3))
			expect(digestA).toBe(digestB)
			expect(digestA).not.toBe(digestC)
			expect(digestA).toMatch(/^[0-9a-f]{64}$/)

			// Hosted provenance refusal
			const hosted = captureError(() =>
				admitFinetuneRows(
					[
						{
							prompt: 'q:',
							completion: ' a',
							provenance: { ...FINETUNE_LOCAL_PROVENANCE, source: 'anthropic-export' },
						},
					],
					handle.tokenizer,
					64,
				),
			)
			expect(isInferError(hosted) && hosted.code).toBe('ARGUMENT')
		} finally {
			await handle.destroy()
		}
	})

	it('traces per-block and per-target Fisher sensitivity through traceSections without mutating base weights', async () => {
		const baseBytes = buildTinyBase()
		const beforeDigest = await digestBytes(baseBytes)
		const handle = await createKernelBackwardHandle(baseBytes)
		try {
			const examples = admitFinetuneRows(buildFinetuneRows(4), handle.tokenizer, 64)
			const report = await traceSections({
				backward: handle.backward,
				architecture: handle.architecture,
				examples,
				targets: ['attn_q', 'ffn_down'],
			})
			expect(await digestBytes(baseBytes)).toBe(beforeDigest)
			expect(report.tokens).toBeGreaterThan(0)
			expect(report.loss).toBeGreaterThan(0)
			expect(report.total).toBeGreaterThan(0)
			expect(report.fisher).toBeGreaterThan(0)
			expect(report.coherence).toBeGreaterThanOrEqual(0)
			expect(report.coherence).toBeLessThanOrEqual(1)
			expect(report.blocks).toHaveLength(handle.architecture.layers)
			expect(report.targets.length).toBeGreaterThanOrEqual(handle.architecture.layers * 2)
			// Descending empirical-Fisher ranking invariant
			for (let index = 1; index < report.blocks.length; index += 1) {
				expect(requireValue(report.blocks[index - 1]).fisher).toBeGreaterThanOrEqual(
					requireValue(report.blocks[index]).fisher,
				)
			}
			for (let index = 1; index < report.targets.length; index += 1) {
				expect(requireValue(report.targets[index - 1]).fisher).toBeGreaterThanOrEqual(
					requireValue(report.targets[index]).fisher,
				)
			}
			// Jensen: the mean squared gradient never falls below the squared mean gradient.
			for (const entry of [...report.targets, ...report.blocks]) {
				expect(entry.fisher).toBeGreaterThanOrEqual(
					entry.norm * entry.norm - 1e-6 * Math.max(1, entry.fisher),
				)
				expect(entry.coherence).toBeGreaterThanOrEqual(0)
				expect(entry.coherence).toBeLessThanOrEqual(1)
			}

			// Negative controls: empty examples -> ARGUMENT, aborted signal -> ABORT
			const empty = await captureProduction(() =>
				traceSections({
					backward: handle.backward,
					architecture: handle.architecture,
					examples: [],
				}),
			)
			const aborted = await captureProduction(() =>
				traceSections({
					backward: handle.backward,
					architecture: handle.architecture,
					examples,
					signal: AbortSignal.abort(),
				}),
			)
			expect([extractCode(empty), extractCode(aborted)]).toStrictEqual(['ARGUMENT', 'ABORT'])
		} finally {
			await handle.destroy()
		}
	})

	it('ranks an opposite-polarity block first by Fisher and last by norm, and an aligned block coherent', async () => {
		const layers = 8
		const elements = 16
		const defect = 3
		const architecture = { ...TINY_ARCHITECTURE, layers }
		const random = seededRandom(31)
		const noise = Array.from({ length: 12 }, () =>
			Array.from({ length: layers }, () =>
				Float32Array.from({ length: elements }, () => 0.02 + 0.04 * (random() * 2 - 1)),
			),
		)
		const examples: readonly TokenSpan[] = noise.map((_, index) => ({
			tokens: Uint32Array.of(1, 2, index + 3),
			prompt: 1,
		}))
		const reports: SectionTraceResult[] = []
		for (const polarity of [
			[1, -1],
			[1, 1],
		]) {
			const gradients = noise.map((row, index) =>
				row.map((noisy, layer) =>
					layer === defect
						? Float32Array.from(
								{ length: elements },
								(_, element) => (polarity[index % 2] ?? 1) * (0.5 + 0.05 * ((element % 5) - 2)),
							)
						: noisy,
				),
			)
			const values = Array.from({ length: layers }, () => new Float32Array(elements))
			const first = Array.from({ length: layers }, () => new Float32Array(elements))
			const second = Array.from({ length: layers }, () => new Float32Array(elements))
			const pending = Array.from({ length: layers }, () => new Float32Array(elements))
			reports.push(
				await traceSections({
					backward: {
						configure: () => Promise.resolve(),
						zero: () => {
							pending.forEach((buffer) => buffer.fill(0))
							return Promise.resolve()
						},
						accumulate: (example) => {
							const row = requireValue(gradients[examples.indexOf(example)])
							row.forEach((gradient, layer) =>
								requireValue(pending[layer]).set(
									gradient.map((value, element) => value + (pending[layer]?.[element] ?? 0)),
								),
							)
							return Promise.resolve({ loss: 1, count: 2 })
						},
						batch: () => Promise.resolve([]),
						step: (update) => {
							pending.forEach((gradient, layer) =>
								stepAdamW(
									requireValue(values[layer]),
									gradient,
									requireValue(first[layer]),
									requireValue(second[layer]),
									update,
									update.scale ?? 1,
									1,
									update.step,
								),
							)
							return Promise.resolve(0)
						},
						measure: () => Promise.resolve([]),
						snapshot: () =>
							Promise.resolve(
								values.map((parameters, layer) => ({
									name: `blk.${layer}.ffn_down.weight`,
									shape: [elements],
									values: parameters.slice(),
									first: requireValue(first[layer]).slice(),
									second: requireValue(second[layer]).slice(),
								})),
							),
						restore: () => Promise.resolve(),
						export: () => Promise.reject(new Error('The trace stub exports nothing.')),
						destroy: () => Promise.resolve(),
					},
					architecture,
					examples,
					targets: ['ffn_down'],
				}),
			)
			// A zero-rate step leaves every parameter at its initial zero.
			expect(values.every((parameters) => parameters.every((value) => value === 0))).toBe(true)
		}
		const opposite = requireValue(reports[0])
		const aligned = requireValue(reports[1])
		const oppositeDefect = requireValue(opposite.blocks.find((block) => block.layer === defect))
		const alignedDefect = requireValue(aligned.blocks.find((block) => block.layer === defect))
		expect(opposite.blocks).toHaveLength(layers)
		expect(requireValue(opposite.blocks[0]).layer).toBe(defect)
		expect(opposite.blocks.toSorted((left, right) => right.norm - left.norm).at(-1)?.layer).toBe(
			defect,
		)
		expect(oppositeDefect.coherence).toBeLessThanOrEqual(0.1)
		expect(oppositeDefect.fisher).toBeGreaterThan(5 * requireValue(opposite.blocks[1]).fisher)
		expect(requireValue(aligned.blocks[0]).layer).toBe(defect)
		expect(alignedDefect.coherence).toBeGreaterThanOrEqual(0.9)
		// The aligned and opposite defect gradients share magnitudes, so their Fisher traces agree.
		expect(alignedDefect.fisher).toBeCloseTo(oppositeDefect.fisher, 4)
	})

	it('matches the single-batch mean gradient norm of a real kernel backward and leaves the base unchanged', async () => {
		const baseBytes = buildTinyBase()
		const beforeDigest = await digestBytes(baseBytes)
		const handle = await createKernelBackwardHandle(baseBytes)
		try {
			const examples = admitFinetuneRows(buildFinetuneRows(4), handle.tokenizer, 64)
			await handle.backward.configure({
				mode: 'section',
				section: { targets: ['attn_q', 'ffn_down'] },
			})
			await handle.backward.zero()
			for (const example of examples) {
				await handle.backward.accumulate(example)
			}
			await handle.backward.step({
				step: 1,
				rate: 0,
				decay: 0,
				first: 0,
				second: 0,
				epsilon: 1e-8,
				clip: 0,
				scale: 1 / examples.length,
			})
			const reference = new Map(
				(await handle.backward.snapshot()).map((state): readonly [string, number] => [
					state.name,
					Math.sqrt(state.first.reduce((sum, value) => sum + value * value, 0)),
				]),
			)
			const report = await traceSections({
				backward: handle.backward,
				architecture: handle.architecture,
				examples,
				targets: ['attn_q', 'ffn_down'],
			})
			const gaps = report.targets.map((target) => {
				const norm = requireValue(reference.get(target.name))
				return Math.abs(target.norm - norm) / Math.max(1, norm)
			})
			expect(report.targets.length).toBeGreaterThanOrEqual(handle.architecture.layers * 2)
			expect(Math.max(...gaps)).toBeLessThanOrEqual(1e-5)
			expect(report.targets.some((target) => target.norm > 0)).toBe(true)
			expect(await digestBytes(baseBytes)).toBe(beforeDigest)
		} finally {
			await handle.destroy()
		}
	})

	it('validates and single-read snapshots section options strictly in resolveFinetunerSettings', async () => {
		const handle = await createKernelBackwardHandle(buildTinyBase())
		try {
			const rows = buildFinetuneRows(4)
			const baseRequest = {
				mode: 'section' as const,
				backward: handle.backward,
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
				rows,
			}

			const singleRead = resolveFinetunerSettings({
				...baseRequest,
				section: createSingleReadSection(),
			})
			expect(singleRead.section).toStrictEqual({
				blocks: 1,
				interval: 2,
				targets: ['ffn_down'],
				layers: [0],
				norms: false,
				format: 'BF16',
				stochastic: true,
				seed: 7,
			})

			const badSections: readonly unknown[] = [null, 123, ['ffn_down'], 'BF16']
			for (const badSection of badSections) {
				const err = captureError(() =>
					resolveFinetunerSettings(buildOptionsWithRawSection(baseRequest, badSection)),
				)
				expect(isInferError(err) && err.code).toBe('ARGUMENT')
				expect(err instanceof Error ? err.message : '').toBe(
					'The section options must be a plain object.',
				)
			}

			const extraSection: FinetunerSectionOptions = { format: 'BF16' }
			Reflect.set(extraSection, 'unknownKey', 1)
			const extraErr = captureError(() =>
				resolveFinetunerSettings({ ...baseRequest, section: extraSection }),
			)
			expect(isInferError(extraErr) && extraErr.code).toBe('ARGUMENT')
			expect(extraErr instanceof Error ? extraErr.message : '').toContain('is not recognized')

			const throwingGetter: FinetunerSectionOptions = { format: 'BF16' }
			Object.defineProperty(throwingGetter, 'stochastic', {
				enumerable: true,
				get() {
					throw new Error('throwing getter')
				},
			})
			const getterErr = captureError(() =>
				resolveFinetunerSettings({ ...baseRequest, section: throwingGetter }),
			)
			expect(isInferError(getterErr) && getterErr.code).toBe('ARGUMENT')
			expect(getterErr instanceof Error ? getterErr.message : '').toBe(
				'A section option threw while being read.',
			)

			const throwingProxy = new Proxy(
				{ format: 'BF16' },
				{
					get(_target, prop) {
						throw new Error(`proxy trap ${String(prop)}`)
					},
				},
			)
			const proxyErr = captureError(() =>
				resolveFinetunerSettings(buildOptionsWithRawSection(baseRequest, throwingProxy)),
			)
			expect(isInferError(proxyErr) && proxyErr.code).toBe('ARGUMENT')
			expect(proxyErr instanceof Error ? proxyErr.message : '').toBe(
				'A section option threw while being read.',
			)

			const ownKeysProxy = new Proxy(
				{ format: 'BF16' },
				{
					ownKeys(): never {
						throw new Error('ownKeys trap')
					},
				},
			)
			const ownKeysErr = captureError(() =>
				resolveFinetunerSettings(buildOptionsWithRawSection(baseRequest, ownKeysProxy)),
			)
			expect(isInferError(ownKeysErr) && ownKeysErr.code).toBe('ARGUMENT')
			expect(ownKeysErr instanceof Error ? ownKeysErr.message : '').toBe(
				'A section option threw while being read.',
			)

			const badFlags: readonly unknown[] = ['yes', 1, null]
			for (const badNorms of badFlags) {
				const sectionWithBadNorms: FinetunerSectionOptions = { format: 'BF16' }
				Reflect.set(sectionWithBadNorms, 'norms', badNorms)
				const err = captureError(() =>
					resolveFinetunerSettings({ ...baseRequest, section: sectionWithBadNorms }),
				)
				expect(isInferError(err) && err.code).toBe('ARGUMENT')
				expect(err instanceof Error ? err.message : '').toBe(
					'The section norms flag must be a boolean.',
				)
			}

			for (const badStochastic of badFlags) {
				const badSection: FinetunerSectionOptions = { format: 'BF16' }
				Reflect.set(badSection, 'stochastic', badStochastic)
				const badErr = captureError(() =>
					resolveFinetunerSettings({ ...baseRequest, section: badSection }),
				)
				expect(isInferError(badErr) && badErr.code).toBe('ARGUMENT')
				expect(badErr instanceof Error ? badErr.message : '').toBe(
					'The section stochastic flag must be a boolean.',
				)
			}

			const falseStochastic = resolveFinetunerSettings({
				...baseRequest,
				section: { format: 'BF16', stochastic: false, seed: 0 },
			})
			expect(falseStochastic.section?.stochastic).toBe(false)
			expect(falseStochastic.section?.seed).toBe(0)

			const maxSeedResolved = resolveFinetunerSettings({
				...baseRequest,
				section: { format: 'BF16', stochastic: true, seed: SEED_LIMIT },
			})
			expect(maxSeedResolved.section?.seed).toBe(SEED_LIMIT)

			const nullProtoSeed: unknown = Object.create(null)
			const badSeeds: readonly unknown[] = [
				-1,
				1.5,
				SEED_LIMIT + 1,
				Number.NaN,
				Number.POSITIVE_INFINITY,
				nullProtoSeed,
				THROWING_TO_STRING_VALUE,
			]
			for (const badSeed of badSeeds) {
				const seedSection: FinetunerSectionOptions = { format: 'BF16', stochastic: true }
				Reflect.set(seedSection, 'seed', badSeed)
				const err = captureError(() =>
					resolveFinetunerSettings({ ...baseRequest, section: seedSection }),
				)
				expect(isInferError(err) && err.code).toBe('ARGUMENT')
				expect(err instanceof Error ? err.message : '').toContain('The section dither seed')
				expect(isInferError(err) ? err.context?.['seed'] : undefined).toBe(
					typeof badSeed === 'number' ? badSeed : undefined,
				)
			}

			const badTargetsSection: FinetunerSectionOptions = { format: 'BF16' }
			Reflect.set(badTargetsSection, 'targets', 'ffn_down')
			const targetsErr = captureError(() =>
				resolveFinetunerSettings({ ...baseRequest, section: badTargetsSection }),
			)
			expect(isInferError(targetsErr) && targetsErr.code).toBe('ARGUMENT')
			expect(targetsErr instanceof Error ? targetsErr.message : '').toBe(
				'The section targets must be an array.',
			)

			const badLayersSection: FinetunerSectionOptions = { format: 'BF16' }
			Reflect.set(badLayersSection, 'layers', 0)
			const layersErr = captureError(() =>
				resolveFinetunerSettings({ ...baseRequest, section: badLayersSection }),
			)
			expect(isInferError(layersErr) && layersErr.code).toBe('ARGUMENT')
			expect(layersErr instanceof Error ? layersErr.message : '').toBe(
				'The section layers must be an array.',
			)

			const targetsIterableSection: FinetunerSectionOptions = { format: 'BF16' }
			Reflect.set(
				targetsIterableSection,
				'targets',
				createThrowingIterableArray(['ffn_down'], 'targets iterator throw'),
			)
			const targetsIterableErr = captureError(() =>
				resolveFinetunerSettings({ ...baseRequest, section: targetsIterableSection }),
			)
			expect(isInferError(targetsIterableErr) && targetsIterableErr.code).toBe('ARGUMENT')
			expect(targetsIterableErr instanceof Error ? targetsIterableErr.message : '').toBe(
				'The section targets threw while being read.',
			)

			const layersIterableSection: FinetunerSectionOptions = { format: 'BF16' }
			Reflect.set(
				layersIterableSection,
				'layers',
				createThrowingIterableArray([0], 'layers iterator throw'),
			)
			const layersIterableErr = captureError(() =>
				resolveFinetunerSettings({ ...baseRequest, section: layersIterableSection }),
			)
			expect(isInferError(layersIterableErr) && layersIterableErr.code).toBe('ARGUMENT')
			expect(layersIterableErr instanceof Error ? layersIterableErr.message : '').toBe(
				'The section layers threw while being read.',
			)

			const callerTargets: Array<'ffn_down' | 'ffn_up'> = ['ffn_down']
			const callerLayers = [0]
			const undefinedSection: FinetunerSectionOptions = {
				format: 'BF16',
				targets: callerTargets,
				layers: callerLayers,
			}
			Reflect.set(undefinedSection, 'blocks', undefined)
			Reflect.set(undefinedSection, 'interval', undefined)
			Reflect.set(undefinedSection, 'norms', undefined)
			Reflect.set(undefinedSection, 'stochastic', undefined)
			Reflect.set(undefinedSection, 'seed', undefined)
			const isolated = resolveFinetunerSettings({ ...baseRequest, section: undefinedSection })
			callerTargets.push('ffn_up')
			callerLayers.push(1)
			expect(isolated.section?.targets).toStrictEqual(['ffn_down'])
			expect(isolated.section?.layers).toStrictEqual([0])
			expect(isolated.section !== undefined && 'blocks' in isolated.section).toBe(false)
			expect(isolated.section !== undefined && 'interval' in isolated.section).toBe(false)
			expect(isolated.section !== undefined && 'norms' in isolated.section).toBe(false)
			expect(isolated.section !== undefined && 'stochastic' in isolated.section).toBe(false)
			expect(isolated.section !== undefined && 'seed' in isolated.section).toBe(false)

			const undefinedRestSection: FinetunerSectionOptions = { blocks: 1, interval: 2 }
			Reflect.set(undefinedRestSection, 'format', undefined)
			Reflect.set(undefinedRestSection, 'targets', undefined)
			Reflect.set(undefinedRestSection, 'layers', undefined)
			const isolatedRest = resolveFinetunerSettings({
				...baseRequest,
				section: undefinedRestSection,
			})
			expect(isolatedRest.section !== undefined && 'format' in isolatedRest.section).toBe(false)
			expect(isolatedRest.section !== undefined && 'targets' in isolatedRest.section).toBe(false)
			expect(isolatedRest.section !== undefined && 'layers' in isolatedRest.section).toBe(false)

			const unknownTop = captureError(() =>
				Reflect.apply(resolveFinetunerSettings, undefined, [
					{ ...baseRequest, section: { format: 'BF16' }, extraRoot: 1 },
				]),
			)
			const unknownOptimizer = captureError(() =>
				Reflect.apply(resolveFinetunerSettings, undefined, [
					{ ...baseRequest, optimizer: JSON.parse('{"extraOptimizer":1}') },
				]),
			)
			const unknownLoop = captureError(() =>
				Reflect.apply(resolveFinetunerSettings, undefined, [
					{ ...baseRequest, loop: JSON.parse('{"extraLoop":1}') },
				]),
			)
			const unknownCheckpoint = captureError(() =>
				Reflect.apply(resolveFinetunerSettings, undefined, [
					{
						...baseRequest,
						checkpoint: {
							store: {
								save: async () => Promise.resolve(),
								load: async () => Promise.resolve(undefined),
								has: async () => Promise.resolve(false),
								list: async () => Promise.resolve([]),
								remove: async () => Promise.resolve(),
								clear: async () => Promise.resolve(),
							},
							id: 'ckpt-1',
							every: 1,
							...JSON.parse('{"extraCheckpoint":1}'),
						},
					},
				]),
			)
			expect(
				[unknownTop, unknownOptimizer, unknownLoop, unknownCheckpoint].map((err) =>
					isInferError(err) ? err.code : undefined,
				),
			).toStrictEqual(['ARGUMENT', 'ARGUMENT', 'ARGUMENT', 'ARGUMENT'])

			const adapterBaseRequest = {
				mode: 'adapter' as const,
				backward: handle.backward,
				tokenizer: handle.tokenizer,
				architecture: handle.architecture,
				base: handle.base,
				rows: rows.map((row) => ({ ...row, rejected: 'no' })),
			}
			const adapterExtra: FinetunerAdapterOptions = { rank: 4, alpha: 8 }
			Reflect.set(adapterExtra, 'unknownAdapterKey', 1)
			const unknownAdapter = captureError(() =>
				resolveFinetunerSettings({
					...adapterBaseRequest,
					adapter: adapterExtra,
				}),
			)
			expect(isInferError(unknownAdapter) && unknownAdapter.code).toBe('ARGUMENT')

			const hookCount = { reads: 0 }
			const onHooks: FinetunerOptions['on'] = {}
			Object.defineProperty(onHooks, 'step', {
				enumerable: true,
				get() {
					hookCount.reads += 1
					return captureError
				},
			})
			const prefReads = { count: 0 }
			const singlePref: NonNullable<FinetunerOptions['preference']> = { loss: 'orpo' }
			Object.defineProperty(singlePref, 'loss', {
				enumerable: true,
				get() {
					prefReads.count += 1
					return 'orpo'
				},
			})
			const resolvedAdapter = resolveFinetunerSettings({
				...adapterBaseRequest,
				adapter: { rank: 4, alpha: 8, targets: ['attn_q'], layers: [0] },
				preference: singlePref,
				on: onHooks,
			})
			expect(hookCount.reads).toBe(1)
			expect(prefReads.count).toBe(1)
			expect(resolvedAdapter.preference).toStrictEqual({ loss: 'orpo', weight: 0.1 })

			const badHookRecord: unknown = 123
			const hookErr = captureError(() =>
				Reflect.apply(resolveFinetunerSettings, undefined, [{ ...baseRequest, on: badHookRecord }]),
			)
			expect(isInferError(hookErr) && hookErr.code).toBe('ARGUMENT')

			const extraHook: Record<string, unknown> = { extraHook: 1 }
			const extraHookErr = captureError(() =>
				Reflect.apply(resolveFinetunerSettings, undefined, [{ ...baseRequest, on: extraHook }]),
			)
			expect(isInferError(extraHookErr) && extraHookErr.code).toBe('ARGUMENT')
		} finally {
			await handle.destroy()
		}
	})
})

describe('extractNormalizedWords', () => {
	it('normalizes NFKC compatibility forms, case, punctuation, and digits into lowercase words', () => {
		expect(extractNormalizedWords('Revenue grew 12.5% in FY2024!')).toStrictEqual([
			'revenue',
			'grew',
			'12',
			'5',
			'in',
			'fy2024',
		])
		expect(extractNormalizedWords('ﬁling \u2014 Q4')).toStrictEqual(['filing', 'q4'])
		expect(extractNormalizedWords('   ... ---   ')).toStrictEqual([])
	})

	it('refuses non-string inputs with the ARGUMENT code', () => {
		const error = captureError(() => Reflect.apply(extractNormalizedWords, undefined, [42]))
		expect(isInferError(error) && error.code).toBe('ARGUMENT')
	})
})

describe('admitProvenanceRows', () => {
	const firstProvenance = {
		source: 'finqa-local',
		licence: 'CC-BY-4.0',
		generator: 'orkestrel-reason-local',
		date: '2026-12-03',
		digest: 'a'.repeat(64),
	}
	const secondProvenance = {
		source: 'berth-local',
		licence: 'MIT',
		generator: 'orkestrel-local',
		date: '2026-12-03',
		digest: 'b'.repeat(64),
	}

	it('pairs sidecar entries and NDJSON ledgers with inline rows and isolates caller mutations', () => {
		const inlineRow = {
			prompt: 'user: First question.\nassistant: ',
			completion: '10',
			group: 'co-1',
			provenance: { ...firstProvenance },
		}
		const sidecarRow = {
			prompt: 'user: Second question.\nassistant: ',
			completion: '20',
			group: 'co-2',
		}
		const matchedRow = {
			messages: [{ id: 'msg-1', role: 'user' as const, content: 'Third question.' }],
			completion: '30',
			label: 'calc',
			provenance: { ...secondProvenance },
		}
		const ndjsonLedger = `\n${JSON.stringify({ index: 1, provenance: secondProvenance })}\r\n\r\n${JSON.stringify({ index: 2, provenance: secondProvenance })}\n`
		const admitted = admitProvenanceRows([inlineRow, sidecarRow, matchedRow], ndjsonLedger)
		expect(admitted.rows).toHaveLength(3)
		expect(admitted.paired).toBe(2)
		expect(admitted.inline).toBe(1)
		expect(admitted.sources).toStrictEqual(['berth-local', 'finqa-local'])
		expect(admitted.rows[1]?.provenance).toStrictEqual(secondProvenance)
		expect(admitted.rows[2]?.label).toBe('calc')

		inlineRow.provenance.source = 'mutated'
		expect(admitted.rows[0]?.provenance.source).toBe('finqa-local')

		const fromArray = admitProvenanceRows([sidecarRow], [{ index: 0, provenance: firstProvenance }])
		expect(fromArray.paired).toBe(1)
		expect(fromArray.inline).toBe(0)

		const prefRow: FinetuneRow = {
			prompt: 'user: Compare.\nassistant: ',
			completion: 'Choice one.',
			rejected: 'Choice two.',
			group: 'pref-1',
			provenance: { ...firstProvenance },
		}
		const prefAdmitted = admitProvenanceRows([prefRow])
		expect(prefAdmitted.rows[0]?.rejected).toBe('Choice two.')
	})

	it('refuses missing provenance, hosted markers, sidecar disagreements, duplicate or out-of-range indexes, __proto__ keys, and malformed ledgers', () => {
		const missing = captureError(() =>
			admitProvenanceRows([{ prompt: 'user: Missing.\nassistant: ', completion: '0' }]),
		)
		expect(isInferError(missing) && missing.code).toBe('ARGUMENT')

		const hosted = captureError(() =>
			admitProvenanceRows(
				[{ prompt: 'user: Hosted.\nassistant: ', completion: '0' }],
				[{ index: 0, provenance: { ...firstProvenance, generator: 'claude-sonnet' } }],
			),
		)
		expect(isInferError(hosted) && hosted.code).toBe('ARGUMENT')

		const conflict = captureError(() =>
			admitProvenanceRows(
				[{ prompt: 'user: Conflict.\nassistant: ', completion: '0', provenance: firstProvenance }],
				[{ index: 0, provenance: secondProvenance }],
			),
		)
		expect(isInferError(conflict) && conflict.code).toBe('ARGUMENT')

		const duplicate = captureError(() =>
			admitProvenanceRows(
				[{ prompt: 'user: Duplicate.\nassistant: ', completion: '0' }],
				[
					{ index: 0, provenance: firstProvenance },
					{ index: 0, provenance: firstProvenance },
				],
			),
		)
		expect(isInferError(duplicate) && duplicate.code).toBe('ARGUMENT')

		const outOfRange = captureError(() =>
			admitProvenanceRows(
				[{ prompt: 'user: Range.\nassistant: ', completion: '0' }],
				[{ index: 3, provenance: firstProvenance }],
			),
		)
		expect(isInferError(outOfRange) && outOfRange.code).toBe('ARGUMENT')

		const badFormat = captureError(() =>
			admitProvenanceRows(
				[{ prompt: 'user: Bad.\nassistant: ', completion: '0' }],
				'{"index":0,"provenance":{"source":"only"}}\n',
			),
		)
		expect(isInferError(badFormat) && badFormat.code).toBe('FORMAT')

		const prototypeKey = captureError(() =>
			admitProvenanceRows(
				[{ prompt: 'user: Proto.\nassistant: ', completion: '0' }],
				`{"index":0,"provenance":${JSON.stringify(firstProvenance)},"__proto__":{"polluted":true}}\n`,
			),
		)
		expect(isInferError(prototypeKey) && prototypeKey.code).toBe('FORMAT')
		expect(Object.hasOwn(Object.prototype, 'polluted')).toBe(false)
	})
})

describe('computeMinHashSignature', () => {
	it('produces deterministic signatures insensitive to case and punctuation and sensitive to seed', () => {
		const first = computeMinHashSignature(
			'Operating income rose from 120 million in 2022 to 150 million in 2023.',
			{ shingle: MINHASH_SHINGLE, permutations: MINHASH_PERMUTATIONS, seed: MINHASH_SEED },
		)
		const normalized = computeMinHashSignature(
			'OPERATING INCOME ROSE FROM 120 MILLION IN 2022 TO 150 MILLION IN 2023!',
		)
		const reseeded = computeMinHashSignature(
			'Operating income rose from 120 million in 2022 to 150 million in 2023.',
			{ seed: 7 },
		)
		expect(first.length).toBe(MINHASH_PERMUTATIONS)
		expect(Array.from(first)).toStrictEqual(Array.from(normalized))
		expect(Array.from(first)).not.toStrictEqual(Array.from(reseeded))

		const empty = computeMinHashSignature('   !!!   ', { permutations: 8 })
		expect(Array.from(empty)).toStrictEqual(Array.from({ length: 8 }, () => 0xffff_ffff))

		const shortFirst = computeMinHashSignature('margin rose', { shingle: 5, permutations: 16 })
		const shortSecond = computeMinHashSignature('revenue fell', { shingle: 5, permutations: 16 })
		expect(Array.from(shortFirst)).not.toStrictEqual(Array.from(shortSecond))
	})

	it('refuses non-string text and invalid MinHash options with the ARGUMENT code', () => {
		const badText = captureError(() => Reflect.apply(computeMinHashSignature, undefined, [123]))
		expect(isInferError(badText) && badText.code).toBe('ARGUMENT')
		const badOptions = captureError(() => computeMinHashSignature('hello world', { shingle: 0 }))
		expect(isInferError(badOptions) && badOptions.code).toBe('ARGUMENT')
		const extraMinHash = captureError(() =>
			Reflect.apply(computeMinHashSignature, undefined, ['hello world', JSON.parse('{"extra":1}')]),
		)
		expect(isInferError(extraMinHash) && extraMinHash.code).toBe('ARGUMENT')
		const throwingSeed = Object.defineProperty({}, 'seed', {
			enumerable: true,
			get(): number {
				throw new Error('seed getter threw')
			},
		})
		const getterMinHash = captureError(() =>
			Reflect.apply(computeMinHashSignature, undefined, ['hello world', throwingSeed]),
		)
		expect(isInferError(getterMinHash) && getterMinHash.code).toBe('ARGUMENT')
	})

	it('preserves ASCII vs Unicode NFKC parity, repetitive shingles, multi-byte UTF-8, and MinHashIndex parity', () => {
		const nfkcSig = computeMinHashSignature('\ufb01ling \u2014 \uff31\uff14 alpha beta gamma delta')
		const asciiSig = computeMinHashSignature('filing q4 alpha beta gamma delta')
		expect(Array.from(nfkcSig)).toStrictEqual(Array.from(asciiSig))

		const repeatedSig = computeMinHashSignature('alpha '.repeat(40), { shingle: 5 })
		const singleShingleSig = computeMinHashSignature('alpha alpha alpha alpha alpha', {
			shingle: 5,
		})
		expect(Array.from(repeatedSig)).toStrictEqual(Array.from(singleShingleSig))

		const uniDoc = 'caf\u00e9 r\u00e9sum\u00e9 na\u00efve \u00fcber 100\u20ac margin growth'
		const uniSig = computeMinHashSignature(uniDoc, { shingle: 3, permutations: 32, seed: 11 })
		expect(uniSig.length).toBe(32)
		const index = new MinHashIndex({ signature: { shingle: 3, permutations: 32, seed: 11 } })
		expect(index.add(uniDoc)).toBe(0)
		expect(index.query(uniDoc)).toStrictEqual([{ index: 0, similarity: 1 }])

		const spacedSet = buildWordShingleSet(['a b', 'c', 'd e'], 2)
		expect([...spacedSet]).toStrictEqual(['a b c', 'c d e'])
		expect(computeShingleJaccard(spacedSet, new Set(['a b c']))).toBe(0.5)
	})
})

describe('deduplicateFinetuneRows', () => {
	const provenance = {
		source: 'finqa-local',
		licence: 'CC-BY-4.0',
		generator: 'orkestrel-local',
		date: '2026-12-03',
		digest: 'c'.repeat(64),
	}

	it('removes exact and seeded MinHash near-duplicates while preserving within-group uniqueness and group atomicity', () => {
		const baseWords = Array.from({ length: 40 }, (_, index) => `word${index}`).join(' ')
		const nearWords = `${Array.from({ length: 39 }, (_, index) => `word${index}`).join(' ')} tail99`
		const distinctOne = Array.from({ length: 24 }, (_, index) => `alpha${index}`).join(' ')
		const distinctTwo = Array.from({ length: 24 }, (_, index) => `omega${index}`).join(' ')

		const rows: readonly FinetuneRow[] = [
			{ prompt: `${baseWords}.`, completion: '12.5%', group: 'filing-a', provenance },
			{ prompt: `${baseWords.toUpperCase()}!`, completion: '12.5%', group: 'filing-a', provenance },
			{ prompt: distinctOne, completion: '4.0%', group: 'filing-b', provenance },
			{ prompt: nearWords, completion: '12.5%', group: 'filing-b', provenance },
			{ prompt: distinctOne, completion: '4.0%', group: 'filing-c', provenance },
			{
				messages: [{ id: 'msg-2', role: 'user' as const, content: distinctTwo }],
				completion: '9.1%',
				group: 'filing-d',
				provenance,
			},
		]

		const atomic = deduplicateFinetuneRows(rows, {
			signature: { shingle: MINHASH_SHINGLE, permutations: MINHASH_PERMUTATIONS, seed: 0 },
			bands: MINHASH_BANDS,
			threshold: MINHASH_THRESHOLD,
			atomic: true,
		})
		expect(atomic.kept).toStrictEqual([0, 4, 5])
		expect(atomic.rows.map((row) => row.group)).toStrictEqual(['filing-a', 'filing-c', 'filing-d'])
		expect(atomic.exact).toBe(1)
		expect(atomic.near).toBe(1)
		expect(atomic.grouped).toBe(1)
		expect(atomic.dropped.map((drop) => [drop.index, drop.reason])).toStrictEqual([
			[1, 'exact'],
			[2, 'group'],
			[3, 'near'],
		])

		const nonAtomic = deduplicateFinetuneRows(rows, { atomic: false })
		expect(nonAtomic.kept).toStrictEqual([0, 2, 5])
		expect(nonAtomic.grouped).toBe(0)
		expect(nonAtomic.exact).toBe(2)
		expect(nonAtomic.near).toBe(1)
	})

	it('preserves rejected completions and treats preference pairs differing only in rejected as distinct', () => {
		const prefRows: readonly FinetuneRow[] = [
			{
				prompt: 'Summarize alpha beta gamma delta epsilon.',
				completion: 'Accepted concise clause one.',
				rejected: 'Alternative phrasing alpha one.',
				group: 'pref-a',
				provenance,
			},
			{
				prompt: 'Summarize alpha beta gamma delta epsilon.',
				completion: 'Accepted concise clause one.',
				rejected: 'Completely unrelated long paragraph two with extra tokens and numbers.',
				group: 'pref-b',
				provenance,
			},
			{
				prompt: 'Summarize alpha beta gamma delta epsilon.',
				completion: 'Accepted concise clause one.',
				rejected: 'Alternative phrasing alpha one.',
				group: 'pref-c',
				provenance,
			},
		]
		const deduped = deduplicateFinetuneRows(prefRows, { atomic: false })
		expect(deduped.kept).toStrictEqual([0, 1])
		expect(deduped.rows[0]?.rejected).toBe('Alternative phrasing alpha one.')
		expect(deduped.rows[1]?.rejected).toBe(
			'Completely unrelated long paragraph two with extra tokens and numbers.',
		)
		expect(deduped.exact).toBe(1)
	})

	it('points every dropped witness in an atomically dropped group with internal duplicates to a kept row', () => {
		const baseWords = Array.from({ length: 30 }, (_, index) => `base${index}`).join(' ')
		const siblingWords = Array.from({ length: 20 }, (_, index) => `sibling${index}`).join(' ')
		const rows: readonly FinetuneRow[] = [
			{ prompt: baseWords, completion: '1', group: 'keep-group', provenance },
			{ prompt: siblingWords, completion: '2', group: 'drop-group', provenance },
			{ prompt: siblingWords.toUpperCase(), completion: '2', group: 'drop-group', provenance },
			{ prompt: baseWords, completion: '1', group: 'drop-group', provenance },
		]
		const result = deduplicateFinetuneRows(rows, { atomic: true })
		expect(result.kept).toStrictEqual([0])
		expect(result.dropped.every((drop) => result.kept.includes(drop.match))).toBe(true)
		expect(result.dropped.map((drop) => [drop.index, drop.match, drop.reason])).toStrictEqual([
			[1, 0, 'group'],
			[2, 0, 'group'],
			[3, 0, 'exact'],
		])
	})

	it('refuses invalid band divisors, thresholds, and malformed rows with the ARGUMENT code', () => {
		const badBands = captureError(() =>
			deduplicateFinetuneRows([], { signature: { permutations: 64 }, bands: 10 }),
		)
		expect(isInferError(badBands) && badBands.code).toBe('ARGUMENT')

		const badThreshold = captureError(() => deduplicateFinetuneRows([], { threshold: 1.5 }))
		expect(isInferError(badThreshold) && badThreshold.code).toBe('ARGUMENT')

		const badRow = captureError(() =>
			Reflect.apply(deduplicateFinetuneRows, undefined, [[{ completion: 'x' }]]),
		)
		expect(isInferError(badRow) && badRow.code).toBe('ARGUMENT')
		const throwingBands = Object.defineProperty({}, 'bands', {
			enumerable: true,
			get(): number {
				throw new Error('bands getter threw')
			},
		})
		const getterDeduplicate = captureError(() =>
			Reflect.apply(deduplicateFinetuneRows, undefined, [[], throwingBands]),
		)
		expect(isInferError(getterDeduplicate) && getterDeduplicate.code).toBe('ARGUMENT')
	})
})

describe('scanSealedOverlap', () => {
	it('enforces the exact 13-word boundary without throwing on overlap and returns structured witnesses', () => {
		const sharedTwelve = Array.from({ length: 12 }, (_, index) => `term${index}`).join(' ')
		const sharedThirteen = Array.from({ length: 13 }, (_, index) => `term${index}`).join(' ')
		const sealed = [
			`Header context ${sharedThirteen} footer clause.`,
			`Duplicate copy ${sharedThirteen} later clause.`,
		]
		const candidates = [
			`Prefix words ${sharedTwelve} unrelated closing words.`,
			`Opening ${sharedThirteen.toUpperCase()}! Trailing words.`,
		]

		const report = scanSealedOverlap(candidates, sealed)
		expect(report.window).toBe(OVERLAP_WINDOW)
		expect(report.scanned).toBe(2)
		expect(report.indexed).toBe(2)
		expect(report.clean).toBe(false)
		expect(report.flagged).toStrictEqual([1])
		expect(report.matches).toStrictEqual([
			{
				candidate: 1,
				sealed: 0,
				offset: 1,
				shingle: sharedThirteen,
			},
		])

		const cleanOnly = scanSealedOverlap([candidates[0] ?? ''], sealed)
		expect(cleanOnly.clean).toBe(true)
		expect(cleanOnly.flagged).toStrictEqual([])
		expect(cleanOnly.matches).toStrictEqual([])

		const shortTexts = scanSealedOverlap(['only three words'], ['only three words'], OVERLAP_WINDOW)
		expect(shortTexts.clean).toBe(true)
		expect(shortTexts.matches).toStrictEqual([])
	})

	it('refuses non-string lists and non-positive windows with the ARGUMENT code', () => {
		const badWindow = captureError(() => scanSealedOverlap(['a b'], ['a b'], 0))
		expect(isInferError(badWindow) && badWindow.code).toBe('ARGUMENT')
		const badCandidates = captureError(() =>
			Reflect.apply(scanSealedOverlap, undefined, [[1], ['a']]),
		)
		expect(isInferError(badCandidates) && badCandidates.code).toBe('ARGUMENT')
	})
})

describe('computePairedBootstrap', () => {
	it('computes exact paired delta, cluster-aware intervals, strong-signal probability, and uniform null controls', () => {
		const baseline = Array.from({ length: 20 }, () => 0)
		const candidate = Array.from({ length: 20 }, () => 1)
		const groups = Array.from({ length: 20 }, (_, index) => `cluster-${index}`)
		const first = computePairedBootstrap(baseline, candidate, {
			groups,
			resamples: BOOTSTRAP_RESAMPLES,
			confidence: BOOTSTRAP_CONFIDENCE,
			permutations: BOOTSTRAP_PERMUTATIONS,
			seed: BOOTSTRAP_SEED,
		})
		const repeat = computePairedBootstrap(baseline, candidate, { groups, seed: BOOTSTRAP_SEED })
		expect(first).toStrictEqual(repeat)
		expect(first.delta).toBe(1)
		expect(first.baseline).toBe(0)
		expect(first.candidate).toBe(1)
		expect(first.interval.lower).toBe(1)
		expect(first.interval.upper).toBe(1)
		expect(first.interval.level).toBe(0.95)
		expect(first.probability).toBeLessThan(0.01)
		expect(first.observations).toBe(20)
		expect(first.clusters).toBe(20)

		const zeroDifference = computePairedBootstrap([0.2, 0.5, 0.8], [0.2, 0.5, 0.8], {
			resamples: 100,
			permutations: 100,
		})
		expect(zeroDifference.delta).toBe(0)
		expect(zeroDifference.probability).toBe(1)

		// Intracluster correlation widens the clustered interval relative to ungrouped resampling.
		const correlatedGroups = Array.from(
			{ length: 40 },
			(_, index) => `filing-${Math.floor(index / 5)}`,
		)
		const correlatedBaseline = Array.from({ length: 40 }, () => 0)
		const correlatedCandidate = Array.from({ length: 40 }, (_, index) =>
			Math.floor(index / 5) % 2 === 0 ? 1 : -0.2,
		)
		const clustered = computePairedBootstrap(correlatedBaseline, correlatedCandidate, {
			groups: correlatedGroups,
			resamples: 600,
			permutations: 200,
			seed: 11,
		})
		const ungrouped = computePairedBootstrap(correlatedBaseline, correlatedCandidate, {
			resamples: 600,
			permutations: 200,
			seed: 11,
		})
		expect(clustered.clusters).toBe(8)
		expect(ungrouped.clusters).toBe(40)
		expect(clustered.interval.upper - clustered.interval.lower).toBeGreaterThan(
			ungrouped.interval.upper - ungrouped.interval.lower,
		)

		const controlProbabilities = Array.from(
			{ length: 40 },
			(_, seed) =>
				computePairedBootstrap(baseline, candidate, {
					groups,
					resamples: 50,
					permutations: 200,
					seed,
				}).control.probability,
		)
		const controlMean =
			controlProbabilities.reduce((sum, value) => sum + value, 0) / controlProbabilities.length
		expect(controlMean).toBeGreaterThan(0.35)
		expect(controlMean).toBeLessThan(0.65)
		expect(Math.min(...controlProbabilities)).toBeLessThanOrEqual(0.25)
		expect(Math.max(...controlProbabilities)).toBeGreaterThanOrEqual(0.75)
	})

	it('computes single-cluster, unequal-cluster-size, and tiny non-zero deltas with relative tolerance', () => {
		const singleCluster = computePairedBootstrap([0, 0, 0], [1, 1, 1], {
			groups: ['sole', 'sole', 'sole'],
			resamples: 50,
			permutations: 50,
			seed: 2,
		})
		expect(singleCluster.clusters).toBe(1)
		expect(singleCluster.delta).toBe(1)
		expect(singleCluster.error).toBe(0)
		expect(singleCluster.interval.lower).toBe(1)
		expect(singleCluster.interval.upper).toBe(1)

		const unequal = computePairedBootstrap([0, 0, 0, 0, 0], [1, 1, 1, 1, 0], {
			groups: ['big', 'big', 'big', 'big', 'small'],
			resamples: 200,
			permutations: 200,
			seed: 5,
		})
		expect(unequal.clusters).toBe(2)
		expect(unequal.delta).toBeCloseTo(0.8, 12)
		expect(unequal.interval.lower).toBeGreaterThanOrEqual(0)
		expect(unequal.interval.upper).toBeLessThanOrEqual(1)

		const tinyBaseline = Array.from({ length: 16 }, () => 0)
		const tinyCandidate = Array.from({ length: 16 }, () => 1e-13)
		const tiny = computePairedBootstrap(tinyBaseline, tinyCandidate, {
			resamples: 100,
			permutations: 300,
			seed: 3,
		})
		expect(tiny.delta).toBeCloseTo(1e-13, 20)
		expect(tiny.probability).toBeLessThan(0.05)

		const shiftedValue = 1e6 + 8594 * 2 ** -33
		const offsetSingle = computePairedBootstrap(
			[1e6, 1e6, 1e6],
			[shiftedValue, shiftedValue, shiftedValue],
			{
				groups: ['sole', 'sole', 'sole'],
				resamples: 50,
				permutations: 50,
				seed: 4,
			},
		)
		expect(offsetSingle.probability).toBe(1)
	})

	it('refuses empty, mismatched, non-finite, or misgrouped inputs with the ARGUMENT code', () => {
		const empty = captureError(() => computePairedBootstrap([], []))
		expect(isInferError(empty) && empty.code).toBe('ARGUMENT')
		const mismatched = captureError(() => computePairedBootstrap([0, 1], [1]))
		expect(isInferError(mismatched) && mismatched.code).toBe('ARGUMENT')
		const nonFinite = captureError(() => computePairedBootstrap([Number.NaN], [1]))
		expect(isInferError(nonFinite) && nonFinite.code).toBe('ARGUMENT')
		const badGroups = captureError(() =>
			computePairedBootstrap([0, 1], [1, 1], { groups: ['only-one'] }),
		)
		expect(isInferError(badGroups) && badGroups.code).toBe('ARGUMENT')
		const extraBootstrap = captureError(() =>
			Reflect.apply(computePairedBootstrap, undefined, [[0, 1], [1, 1], JSON.parse('{"extra":1}')]),
		)
		expect(isInferError(extraBootstrap) && extraBootstrap.code).toBe('ARGUMENT')
		const throwingBootstrap = Object.defineProperty({}, 'seed', {
			enumerable: true,
			get(): number {
				throw new Error('seed getter threw')
			},
		})
		const getterBootstrap = captureError(() =>
			Reflect.apply(computePairedBootstrap, undefined, [[0, 1], [1, 1], throwingBootstrap]),
		)
		expect(isInferError(getterBootstrap) && getterBootstrap.code).toBe('ARGUMENT')
	})
})

describe('executeCheckedCorrection', () => {
	const pinnedBase = 'f'.repeat(64)
	const provenance = {
		source: 'local-correction',
		licence: 'MIT',
		generator: 'orkestrel-reason-local',
		date: '2026-12-03',
		digest: 'd'.repeat(64),
	}
	const anchors = [
		{
			prompt: 'user: Anchor question.\nassistant: ',
			completion: 'anchor-ok',
			group: 'anchor-1',
			provenance,
		},
	]
	const prompts = [
		{ prompt: 'user: Solve item 1.\nassistant: ', group: 'prompt-1' },
		{ prompt: 'user: Solve item 2.\nassistant: ', group: 'prompt-2' },
	]

	it('accepts checked gain refit from pinned base and rejects a planted regression round through advanceFlipWager', async () => {
		const keepExpected = Array.from({ length: 20 }, () => 'ok')
		const fitCalls: Array<{
			readonly round: number
			readonly base: string
			readonly count: number
		}> = []

		const result = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance,
			rounds: 3,
			seed: CORRECTION_SEED,
			sample: (_model, _prompts, round) => [
				{ index: 0, completion: `good-r${round}` },
				{ index: 1, completion: `bad-r${round}` },
			],
			check: (candidate) => candidate.completion.startsWith('good-'),
			fit: (rows, base, round) => {
				fitCalls.push({ round, base, count: rows.length })
				return { model: `fitted-r${round}`, base }
			},
			keep: {
				expected: keepExpected,
				baseline: keepExpected,
				wager: { alpha: FLIP_WAGER_ALPHA },
				predict: (model) =>
					model === 'fitted-r2'
						? keepExpected.map((label, index) => (index < 6 ? 'wrong' : label))
						: keepExpected,
			},
			unseen: {
				baseline: 0.5,
				score: (model) => (model === 'fitted-r1' ? 0.7 : model === 'fitted-r2' ? 0.9 : 0.85),
			},
		})

		expect(result.base).toBe(pinnedBase)
		expect(result.baseline).toBe(0.5)
		expect(result.promotions).toBe(2)
		expect(result.model).toBe('fitted-r3')
		expect(result.score).toBe(0.85)
		expect(fitCalls).toStrictEqual([
			{ round: 1, base: pinnedBase, count: 2 },
			{ round: 2, base: pinnedBase, count: 3 },
			{ round: 3, base: pinnedBase, count: 3 },
		])
		expect(result.rounds.map((entry) => [entry.round, entry.accepted, entry.reason])).toStrictEqual(
			[
				[1, true, undefined],
				[2, false, 'wager'],
				[3, true, undefined],
			],
		)
		expect(result.rounds[1]?.wager?.rejected).toBe(true)
		expect(result.rounds[1]?.flips?.negative).toBe(6)
		expect(result.rows.map((row) => row.completion)).toStrictEqual([
			'anchor-ok',
			'good-r1',
			'good-r3',
		])
	})

	it('gates empty, keep-limit, and unseen-non-gain rounds cleanly', async () => {
		const keepExpected = ['ok', 'ok', 'ok', 'ok']
		const result = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance,
			rounds: 3,
			sample: (_model, _prompts, round) => [{ index: 0, completion: `c-${round}` }],
			check: (_candidate, _prompt, round) => round !== 1,
			fit: (_rows, base, round) => ({ model: `m-${round}`, base }),
			keep: {
				expected: keepExpected,
				baseline: keepExpected,
				wager: { rate: 0.5, alpha: 0.01 },
				limit: 0,
				predict: (model) => (model === 'm-2' ? ['wrong', 'ok', 'ok', 'ok'] : keepExpected),
			},
			unseen: {
				baseline: 0.8,
				score: () => 0.8,
			},
		})
		expect(result.promotions).toBe(0)
		expect(result.model).toBe('base')
		expect(result.rounds.map((entry) => entry.reason)).toStrictEqual(['empty', 'flips', 'unseen'])
	})

	it('refuses base drift with BINDING, hosted provenance with ARGUMENT, and aborted signals with ABORT', async () => {
		const drifted = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance,
			rounds: 1,
			sample: () => [{ index: 0, completion: 'ok' }],
			check: () => true,
			fit: () => ({ model: 'drifted', base: '0'.repeat(64) }),
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.9 },
		}).catch((error: unknown) => error)
		expect(isInferError(drifted) && drifted.code).toBe('BINDING')

		const hosted = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance: { ...provenance, generator: 'openai-o1' },
			rounds: 1,
			sample: () => [{ index: 0, completion: 'ok' }],
			check: () => true,
			fit: (_rows, base) => ({ model: 'm', base }),
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.9 },
		}).catch((error: unknown) => error)
		expect(isInferError(hosted) && hosted.code).toBe('ARGUMENT')

		const aborted = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance,
			rounds: 1,
			signal: AbortSignal.abort(),
			sample: () => [{ index: 0, completion: 'ok' }],
			check: () => true,
			fit: (_rows, base) => ({ model: 'm', base }),
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.9 },
		}).catch((error: unknown) => error)
		expect(isInferError(aborted) && aborted.code).toBe('ABORT')
	})

	it('refuses malformed callback outputs and negative unseen margins with the ARGUMENT code', async () => {
		const negativeMargin = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance,
			rounds: 1,
			sample: () => [{ index: 0, completion: 'ok' }],
			check: () => true,
			fit: (_rows, base) => ({ model: 'm', base }),
			keep: { expected: ['ok', 'ok'], baseline: ['ok', 'ok'], predict: () => ['ok', 'ok'] },
			unseen: { baseline: 0.5, margin: -0.1, score: () => 0.9 },
		}).catch((error: unknown) => error)
		expect(isInferError(negativeMargin) && negativeMargin.code).toBe('ARGUMENT')

		const stringBaseline = await Promise.resolve(
			Reflect.apply(executeCheckedCorrection, undefined, [
				{
					base: pinnedBase,
					initial: 'base',
					anchors,
					prompts,
					provenance,
					rounds: 1,
					sample: () => [{ index: 0, completion: 'ok' }],
					check: () => true,
					fit: (_rows: readonly FinetuneRow[], base: string) => ({ model: 'm', base }),
					keep: {
						expected: ['o', 'k'],
						predict: () => 'ok',
					},
					unseen: { baseline: 0.5, score: () => 0.9 },
				},
			]),
		).catch((error: unknown) => error)
		expect(isInferError(stringBaseline) && stringBaseline.code).toBe('ARGUMENT')

		const nonArraySample = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance,
			rounds: 1,
			sample: () => Reflect.apply(Object, undefined, [{}]),
			check: () => true,
			fit: (_rows, base) => ({ model: 'm', base }),
			keep: { expected: ['ok', 'ok'], baseline: ['ok', 'ok'], predict: () => ['ok', 'ok'] },
			unseen: { baseline: 0.5, score: () => 0.9 },
		}).catch((error: unknown) => error)
		expect(isInferError(nonArraySample) && nonArraySample.code).toBe('ARGUMENT')

		const badIndexSample = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance,
			rounds: 1,
			sample: () => [{ index: 99, completion: 'ok' }],
			check: () => true,
			fit: (_rows, base) => ({ model: 'm', base }),
			keep: { expected: ['ok', 'ok'], baseline: ['ok', 'ok'], predict: () => ['ok', 'ok'] },
			unseen: { baseline: 0.5, score: () => 0.9 },
		}).catch((error: unknown) => error)
		expect(isInferError(badIndexSample) && badIndexSample.code).toBe('ARGUMENT')

		const nonBooleanCheck = await Promise.resolve(
			Reflect.apply(executeCheckedCorrection, undefined, [
				{
					base: pinnedBase,
					initial: 'base',
					anchors,
					prompts,
					provenance,
					rounds: 1,
					sample: () => [{ index: 0, completion: 'ok' }],
					check: () => 1,
					fit: (_rows: readonly FinetuneRow[], base: string) => ({ model: 'm', base }),
					keep: { expected: ['ok', 'ok'], baseline: ['ok', 'ok'], predict: () => ['ok', 'ok'] },
					unseen: { baseline: 0.5, score: () => 0.9 },
				},
			]),
		).catch((error: unknown) => error)
		expect(isInferError(nonBooleanCheck) && nonBooleanCheck.code).toBe('ARGUMENT')

		const malformedFit = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance,
			rounds: 1,
			sample: () => [{ index: 0, completion: 'ok' }],
			check: () => true,
			fit: () => Reflect.apply(Object, undefined, [{ model: 'm' }]),
			keep: { expected: ['ok', 'ok'], baseline: ['ok', 'ok'], predict: () => ['ok', 'ok'] },
			unseen: { baseline: 0.5, score: () => 0.9 },
		}).catch((error: unknown) => error)
		expect(isInferError(malformedFit) && malformedFit.code).toBe('ARGUMENT')

		const nonFiniteScore = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance,
			rounds: 1,
			sample: () => [{ index: 0, completion: 'ok' }],
			check: () => true,
			fit: (_rows, base) => ({ model: 'm', base }),
			keep: { expected: ['ok', 'ok'], baseline: ['ok', 'ok'], predict: () => ['ok', 'ok'] },
			unseen: { baseline: 0.5, score: () => Number.NaN },
		}).catch((error: unknown) => error)
		expect(isInferError(nonFiniteScore) && nonFiniteScore.code).toBe('ARGUMENT')
	})

	it('balances labelled rows per round, drops single-class labelled skew beside multi-label anchors, and passes unlabeled rows', async () => {
		const multiAnchors: readonly FinetuneRow[] = [
			{ prompt: 'p', completion: 'a1', label: 'met', provenance },
			{ prompt: 'p', completion: 'a2', label: 'unmet', provenance },
		]
		const balancePrompts = [
			{ prompt: 'q0', label: 'met' },
			{ prompt: 'q1', label: 'unmet' },
			{ prompt: 'q2' },
		]
		const fittedRows: Array<readonly FinetuneRow[]> = []
		const skewResult = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors: multiAnchors,
			prompts: balancePrompts,
			provenance,
			rounds: 1,
			balance: true,
			sample: () => [
				{ index: 1, completion: 'u1' },
				{ index: 0, completion: 'm1' },
				{ index: 1, completion: 'u2' },
				{ index: 2, completion: 'free1' },
				{ index: 1, completion: 'u3' },
				{ index: 0, completion: 'm2' },
				{ index: 1, completion: 'u4' },
				{ index: 2, completion: 'free2' },
				{ index: 1, completion: 'u5' },
				{ index: 1, completion: 'u6' },
			],
			check: () => true,
			fit: (rows, base) => {
				fittedRows.push(rows)
				return { model: 'balanced', base }
			},
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.8 },
		})
		expect(skewResult.promotions).toBe(1)
		expect(skewResult.rounds[0]?.admitted).toBe(6)
		expect(fittedRows[0]?.slice(2).map((row) => row.completion)).toStrictEqual([
			'u1',
			'm1',
			'u2',
			'free1',
			'm2',
			'free2',
		])

		const singleClassFitLog: number[] = []
		const singleClassOnly = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors: multiAnchors,
			prompts: balancePrompts,
			provenance,
			rounds: 1,
			balance: true,
			sample: () => [
				{ index: 1, completion: 'u1' },
				{ index: 1, completion: 'u2' },
				{ index: 1, completion: 'u3' },
				{ index: 1, completion: 'u4' },
			],
			check: () => true,
			fit: (_rows, base) => {
				singleClassFitLog.push(1)
				return { model: 'never', base }
			},
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.8 },
		})
		expect(singleClassFitLog).toHaveLength(0)
		expect(singleClassOnly.rounds[0]?.reason).toBe('empty')
		expect(singleClassOnly.rounds[0]?.admitted).toBe(0)

		const singlePlusUnlabeled = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors: multiAnchors,
			prompts: balancePrompts,
			provenance,
			rounds: 1,
			balance: true,
			sample: () => [
				{ index: 1, completion: 'u1' },
				{ index: 2, completion: 'free-only' },
				{ index: 1, completion: 'u2' },
			],
			check: () => true,
			fit: (_rows, base) => ({ model: 'unlabeled-kept', base }),
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.8 },
		})
		expect(singlePlusUnlabeled.rounds[0]?.admitted).toBe(1)
		expect(singlePlusUnlabeled.rows.slice(2).map((row) => row.completion)).toStrictEqual([
			'free-only',
		])
	})

	it('enforces real-anchor share ratio across rounds and preserves balance under tight caps', async () => {
		const eightAnchors: readonly FinetuneRow[] = Array.from({ length: 8 }, (_, index) => ({
			prompt: `a-${index}`,
			completion: `anchor-${index}`,
			label: index < 4 ? 'met' : 'unmet',
			provenance,
		}))
		const cappedResult = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors: eightAnchors,
			prompts,
			provenance,
			rounds: 2,
			ratio: 0.8,
			sample: (_m, _p, round) => [
				{ index: 0, completion: `c1-r${round}` },
				{ index: 1, completion: `c2-r${round}` },
				{ index: 0, completion: `c3-r${round}` },
			],
			check: () => true,
			fit: (_rows, base, round) => ({ model: `m-${round}`, base }),
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: (_m, round) => 0.5 + round * 0.1 },
		})
		expect(cappedResult.rounds[0]?.accepted).toBe(true)
		expect(cappedResult.rounds[0]?.admitted).toBe(2)
		expect(cappedResult.rounds[0]?.total).toBe(10)
		expect(cappedResult.rounds[1]?.accepted).toBe(false)
		expect(cappedResult.rounds[1]?.reason).toBe('empty')
		expect(cappedResult.rows).toHaveLength(10)

		const mixedPrompts = [
			{ prompt: 'q0', label: 'met' },
			{ prompt: 'q1', label: 'unmet' },
			{ prompt: 'q2' },
		]
		const balancedCap = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors: eightAnchors,
			prompts: mixedPrompts,
			provenance,
			rounds: 1,
			balance: true,
			ratio: 0.5,
			sample: () => [
				...Array.from({ length: 5 }, (_, idx) => ({ index: 0, completion: `m-${idx}` })),
				...Array.from({ length: 5 }, (_, idx) => ({ index: 1, completion: `u-${idx}` })),
				{ index: 2, completion: 'unlabeled-1' },
				{ index: 2, completion: 'unlabeled-2' },
			],
			check: () => true,
			fit: (_rows, base) => ({ model: 'balanced-capped', base }),
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.8 },
		})
		const addedBalanced = balancedCap.rows.slice(8)
		expect(addedBalanced).toHaveLength(8)
		expect(addedBalanced.filter((row) => row.label === 'met')).toHaveLength(4)
		expect(addedBalanced.filter((row) => row.label === 'unmet')).toHaveLength(4)

		const nineAnchors: readonly FinetuneRow[] = Array.from({ length: 9 }, (_, index) => ({
			prompt: `n-${index}`,
			completion: `na-${index}`,
			label: index < 5 ? 'met' : 'unmet',
			provenance,
		}))
		const tightBudgetEmpty = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors: nineAnchors,
			prompts: mixedPrompts,
			provenance,
			rounds: 1,
			balance: true,
			ratio: 0.9,
			sample: () => [
				{ index: 0, completion: 'm1' },
				{ index: 0, completion: 'm2' },
				{ index: 1, completion: 'u1' },
				{ index: 1, completion: 'u2' },
			],
			check: () => true,
			fit: (_rows, base) => ({ model: 'never', base }),
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.8 },
		})
		expect(tightBudgetEmpty.rounds[0]?.reason).toBe('empty')
		expect(tightBudgetEmpty.rounds[0]?.admitted).toBe(0)

		const invalidRatioCodes = await Promise.all([
			captureProduction(() =>
				executeCheckedCorrection({
					base: pinnedBase,
					initial: 'base',
					anchors,
					prompts,
					provenance,
					rounds: 1,
					ratio: 0,
					sample: () => [],
					check: () => true,
					fit: (_r, base) => ({ model: 'm', base }),
					keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
					unseen: { baseline: 0.5, score: () => 0.8 },
				}),
			),
			captureProduction(() =>
				executeCheckedCorrection({
					base: pinnedBase,
					initial: 'base',
					anchors,
					prompts,
					provenance,
					rounds: 1,
					ratio: 1.1,
					sample: () => [],
					check: () => true,
					fit: (_r, base) => ({ model: 'm', base }),
					keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
					unseen: { baseline: 0.5, score: () => 0.8 },
				}),
			),
			captureProduction(() =>
				executeCheckedCorrection({
					base: pinnedBase,
					initial: 'base',
					anchors,
					prompts,
					provenance,
					rounds: 1,
					ratio: Number.NaN,
					sample: () => [],
					check: () => true,
					fit: (_r, base) => ({ model: 'm', base }),
					keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
					unseen: { baseline: 0.5, score: () => 0.8 },
				}),
			),
			captureProduction(() =>
				executeCheckedCorrection({
					base: pinnedBase,
					initial: 'base',
					anchors: [],
					prompts,
					provenance,
					rounds: 1,
					ratio: 0.8,
					sample: () => [],
					check: () => true,
					fit: (_r, base) => ({ model: 'm', base }),
					keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
					unseen: { baseline: 0.5, score: () => 0.8 },
				}),
			),
		])
		expect(invalidRatioCodes.map(extractCode)).toStrictEqual([
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
		])
	})

	it('sweeps deterministic fallback recipes until one passes, handles exhaustion and BINDING drift, and omits recipe metadata when recipes is absent', async () => {
		const recipes = [
			{ rate: 2e-4, scale: 1 },
			{ rate: 1e-4, scale: 0.5 },
			{ rate: 1e-4, scale: 0.25 },
		] as const
		const keepExpected = Array.from({ length: 20 }, () => 'ok')
		const seenRecipes: Array<(typeof recipes)[number] | undefined> = []
		const fallbackPass = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance,
			rounds: 1,
			recipes,
			sample: () => [{ index: 0, completion: 'good-r1' }],
			check: () => true,
			fit: (_rows, base, _round, _signal, recipe) => {
				seenRecipes.push(recipe)
				return { model: `scale-${recipe?.scale ?? 0}`, base }
			},
			keep: {
				expected: keepExpected,
				baseline: keepExpected,
				wager: { alpha: FLIP_WAGER_ALPHA },
				predict: (model) =>
					model === 'scale-1'
						? keepExpected.map((label, idx) => (idx < 6 ? 'wrong' : label))
						: keepExpected,
			},
			unseen: { baseline: 0.5, score: () => 0.85 },
		})
		expect(seenRecipes).toStrictEqual([recipes[0], recipes[1]])
		expect(fallbackPass.promotions).toBe(1)
		expect(fallbackPass.model).toBe('scale-0.5')
		expect(fallbackPass.rounds[0]?.accepted).toBe(true)
		expect(fallbackPass.rounds[0]?.attempts).toBe(2)
		expect(fallbackPass.rounds[0]?.recipe).toStrictEqual(recipes[1])

		const exhausted = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance,
			rounds: 1,
			recipes,
			sample: () => [{ index: 0, completion: 'good-r1' }],
			check: () => true,
			fit: (_rows, base, _round, _signal, recipe) => ({ model: `try-${recipe?.scale ?? 0}`, base }),
			keep: {
				expected: keepExpected,
				baseline: keepExpected,
				predict: () => keepExpected,
			},
			unseen: { baseline: 0.8, score: () => 0.7 },
		})
		expect(exhausted.promotions).toBe(0)
		expect(exhausted.model).toBe('base')
		expect(exhausted.rounds[0]?.accepted).toBe(false)
		expect(exhausted.rounds[0]?.reason).toBe('unseen')
		expect(exhausted.rounds[0]?.attempts).toBe(3)
		expect(exhausted.rounds[0]?.recipe).toStrictEqual(recipes[2])

		const secondAttemptDrift = await captureProduction(() =>
			executeCheckedCorrection({
				base: pinnedBase,
				initial: 'base',
				anchors,
				prompts,
				provenance,
				rounds: 1,
				recipes,
				sample: () => [{ index: 0, completion: 'good-r1' }],
				check: () => true,
				fit: (_rows, base, _round, _signal, recipe) => ({
					model: 'm',
					base: recipe?.scale === 0.5 ? '0'.repeat(64) : base,
				}),
				keep: {
					expected: keepExpected,
					baseline: keepExpected,
					predict: () => keepExpected,
				},
				unseen: { baseline: 0.8, score: () => 0.7 },
			}),
		)
		expect(extractCode(secondAttemptDrift)).toBe('BINDING')

		const fitArgCounts: number[] = []
		const withoutRecipes = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance,
			rounds: 1,
			sample: () => [{ index: 0, completion: 'good' }],
			check: () => true,
			fit: (...args) => {
				fitArgCounts.push(args.length)
				return { model: 'plain', base: args[1] }
			},
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.8 },
		})
		expect(fitArgCounts).toStrictEqual([4])
		const plainRound = withoutRecipes.rounds[0]
		expect(plainRound).toBeDefined()
		expect(plainRound !== undefined && 'attempts' in plainRound).toBe(false)
		expect(plainRound !== undefined && 'recipe' in plainRound).toBe(false)

		const badOptionsCodes = await Promise.all([
			captureProduction(() =>
				executeCheckedCorrection({
					base: pinnedBase,
					initial: 'base',
					anchors,
					prompts,
					provenance,
					rounds: 1,
					recipes: [],
					sample: () => [],
					check: () => true,
					fit: (_r, base) => ({ model: 'm', base }),
					keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
					unseen: { baseline: 0.5, score: () => 0.8 },
				}),
			),
			captureProduction(() =>
				Reflect.apply(executeCheckedCorrection, undefined, [
					{
						base: pinnedBase,
						initial: 'base',
						anchors,
						prompts,
						provenance,
						rounds: 1,
						balance: 'yes',
						sample: () => [],
						check: () => true,
						fit: (_r: readonly FinetuneRow[], base: string) => ({ model: 'm', base }),
						keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
						unseen: { baseline: 0.5, score: () => 0.8 },
					},
				]),
			),
		])
		expect(badOptionsCodes.map(extractCode)).toStrictEqual(['ARGUMENT', 'ARGUMENT'])
	})

	it('covers single-label anchor pass-through, IEEE-754 ratio boundary recovery, tiny ratio, unlabeled cap, empty recipe metadata omission, and attempt wager seeding', async () => {
		const singleAnchors: readonly FinetuneRow[] = [
			{ prompt: 's0', completion: 'a0', label: 'met', provenance },
		]
		const unlabeledAnchors: readonly FinetuneRow[] = [
			{ prompt: 'u0', completion: 'a1', provenance },
		]
		const singleAnchorPass = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors: singleAnchors,
			prompts: [{ prompt: 'q0', label: 'met' }],
			provenance,
			rounds: 1,
			balance: true,
			sample: () => [
				{ index: 0, completion: 'c1' },
				{ index: 0, completion: 'c2' },
			],
			check: () => true,
			fit: (_r, base) => ({ model: 'single-ok', base }),
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.8 },
		})
		expect(singleAnchorPass.promotions).toBe(1)
		expect(singleAnchorPass.rounds[0]?.admitted).toBe(2)

		const unlabeledAnchorPass = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors: unlabeledAnchors,
			prompts: [{ prompt: 'q0', label: 'met' }],
			provenance,
			rounds: 1,
			balance: true,
			sample: () => [
				{ index: 0, completion: 'c1' },
				{ index: 0, completion: 'c2' },
			],
			check: () => true,
			fit: (_r, base) => ({ model: 'unlabeled-ok', base }),
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.8 },
		})
		expect(unlabeledAnchorPass.promotions).toBe(1)
		expect(unlabeledAnchorPass.rounds[0]?.admitted).toBe(2)

		const sevenAnchors: readonly FinetuneRow[] = Array.from({ length: 7 }, (_, index) => ({
			prompt: `p7-${index}`,
			completion: `a7-${index}`,
			label: index < 4 ? 'met' : 'unmet',
			provenance,
		}))
		const ieeeBoundary = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors: sevenAnchors,
			prompts,
			provenance,
			rounds: 1,
			ratio: 0.14,
			sample: () =>
				Array.from({ length: 50 }, (_, index) => ({ index: 0, completion: `c-${index}` })),
			check: () => true,
			fit: (_r, base) => ({ model: 'ieee-50', base }),
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.8 },
		})
		expect(ieeeBoundary.rounds[0]?.admitted).toBe(43)
		expect(ieeeBoundary.rounds[0]?.total).toBe(50)

		const minRatio = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors: singleAnchors,
			prompts,
			provenance,
			rounds: 1,
			ratio: Number.MIN_VALUE,
			sample: () => [
				{ index: 0, completion: 'c1' },
				{ index: 0, completion: 'c2' },
			],
			check: () => true,
			fit: (_r, base) => ({ model: 'min-ratio', base }),
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.8 },
		})
		expect(minRatio.promotions).toBe(1)
		expect(minRatio.rounds[0]?.admitted).toBe(2)

		const finiteTinyRatio = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors: Array.from({ length: 3 }, (_, index) => ({
				prompt: `p3-${index}`,
				completion: `a3-${index}`,
				provenance,
			})),
			prompts,
			provenance,
			rounds: 1,
			ratio: 1e-25,
			sample: () => [
				{ index: 0, completion: 'c1' },
				{ index: 0, completion: 'c2' },
			],
			check: () => true,
			fit: (_r, base) => ({ model: 'tiny-finite', base }),
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.8 },
		})
		expect(finiteTinyRatio.promotions).toBe(1)
		expect(finiteTinyRatio.rounds[0]?.admitted).toBe(2)

		const eightAnchors: readonly FinetuneRow[] = Array.from({ length: 8 }, (_, index) => ({
			prompt: `p8-${index}`,
			completion: `a8-${index}`,
			label: index < 4 ? 'met' : 'unmet',
			provenance,
		}))
		const mixedPrompts = [
			{ prompt: 'q0', label: 'met' },
			{ prompt: 'q1', label: 'unmet' },
			{ prompt: 'q2' },
		]
		const defaultBalanceOff = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors: eightAnchors.slice(0, 2),
			prompts: mixedPrompts,
			provenance,
			rounds: 1,
			sample: () => [
				{ index: 0, completion: 'm0' },
				{ index: 1, completion: 'u0' },
				{ index: 1, completion: 'u1' },
				{ index: 1, completion: 'u2' },
			],
			check: () => true,
			fit: (_r, base) => ({ model: 'unbalanced-default', base }),
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.8 },
		})
		expect(defaultBalanceOff.promotions).toBe(1)
		expect(defaultBalanceOff.rounds[0]?.admitted).toBe(4)
		expect(defaultBalanceOff.rows.slice(2).map((row) => row.completion)).toStrictEqual([
			'm0',
			'u0',
			'u1',
			'u2',
		])
		const balancedWithUnlabeledCap = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors: eightAnchors,
			prompts: mixedPrompts,
			provenance,
			rounds: 1,
			balance: true,
			ratio: 8 / 17,
			sample: () => [
				...Array.from({ length: 4 }, (_, index) => ({ index: 0, completion: `m-${index}` })),
				...Array.from({ length: 4 }, (_, index) => ({ index: 1, completion: `u-${index}` })),
				{ index: 2, completion: 'free-a' },
				{ index: 2, completion: 'free-b' },
			],
			check: () => true,
			fit: (_r, base) => ({ model: 'capped-unlabeled', base }),
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.8 },
		})
		const addedRows = balancedWithUnlabeledCap.rows.slice(8)
		expect(balancedWithUnlabeledCap.rounds[0]?.admitted).toBe(9)
		expect(addedRows.filter((row) => row.label === 'met')).toHaveLength(4)
		expect(addedRows.filter((row) => row.label === 'unmet')).toHaveLength(4)
		expect(
			addedRows.filter((row) => row.label === undefined).map((row) => row.completion),
		).toStrictEqual(['free-a'])

		const emptyWithRecipes = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance,
			rounds: 1,
			recipes: [{ scale: 1 }],
			sample: () => [{ index: 0, completion: 'rejected' }],
			check: () => false,
			fit: (_r, base) => ({ model: 'never', base }),
			keep: { expected: ['ok'], baseline: ['ok'], predict: () => ['ok'] },
			unseen: { baseline: 0.5, score: () => 0.8 },
		})
		const emptyRound = emptyWithRecipes.rounds[0]
		expect(emptyRound?.reason).toBe('empty')
		expect(emptyRound !== undefined && 'attempts' in emptyRound).toBe(false)
		expect(emptyRound !== undefined && 'recipe' in emptyRound).toBe(false)

		const keepExpected = Array.from({ length: 20 }, () => 'ok')
		const keepWithTwoFlips = keepExpected.map((label, index) => (index < 2 ? 'wrong' : label))
		const plainAttempt = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance,
			rounds: 1,
			sample: () => [{ index: 0, completion: 'c' }],
			check: () => true,
			fit: (_r, base) => ({ model: 'plain', base }),
			keep: { expected: keepExpected, baseline: keepExpected, predict: () => keepWithTwoFlips },
			unseen: { baseline: 0.5, score: () => 0.8 },
		})
		const attemptZero = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance,
			rounds: 1,
			recipes: ['r0'],
			sample: () => [{ index: 0, completion: 'c' }],
			check: () => true,
			fit: (_r, base) => ({ model: 'r0', base }),
			keep: { expected: keepExpected, baseline: keepExpected, predict: () => keepWithTwoFlips },
			unseen: { baseline: 0.5, score: () => 0.8 },
		})
		expect(attemptZero.rounds[0]?.wager).toStrictEqual(plainAttempt.rounds[0]?.wager)

		const attemptOne = await executeCheckedCorrection({
			base: pinnedBase,
			initial: 'base',
			anchors,
			prompts,
			provenance,
			rounds: 1,
			recipes: ['r0', 'r1'],
			sample: () => [{ index: 0, completion: 'c' }],
			check: () => true,
			fit: (_r, base, _round, _sig, recipe) => ({ model: recipe ?? 'none', base }),
			keep: {
				expected: keepExpected,
				baseline: keepExpected,
				predict: (model) => (model === 'r0' ? keepExpected : keepWithTwoFlips),
			},
			unseen: { baseline: 0.5, score: (model) => (model === 'r0' ? 0.4 : 0.8) },
		})
		expect(attemptOne.rounds[0]?.attempts).toBe(2)
		expect(attemptOne.rounds[0]?.wager).not.toStrictEqual(attemptZero.rounds[0]?.wager)
	})
})

describe('Wave 3B rewrite rules & preference helpers', () => {
	it('scans all 8 rewrite rules and selects shortest passing candidate', async () => {
		const ref = {
			line: 'Loan approval holds because score is 700.',
			source: 'Loan approval holds because score is at least 680 and credit score is 700.',
			cues: ['holds', 'does not hold'],
			values: ['700', '700'],
		}

		const ok = await scanRewriteRules('Loan approval holds, as credit score is 700.', ref, {
			verify: () => ({ passed: true, unexpected: 0 }),
		})
		expect(ok.passed).toBe(true)
		expect(ok.failed).toStrictEqual([])

		const badVerify = await scanRewriteRules('Loan approval holds.', ref, {
			verify: () => ({ passed: false, unexpected: 1 }),
		})
		expect(badVerify.passed).toBe(false)
		expect(badVerify.failed).toStrictEqual(['verify', 'ground'])

		const badSurface = await scanRewriteRules(
			'Maybe credit score is 700, 700, 700? holds in second sentence. Credit score holds here because score is at least 680 and credit score is 700 and extra filler words expand beyond the cap.',
			ref,
			{ rules: ['opener', 'hedge', 'question', 'length', 'repeat', 'copy'], window: 5, ratio: 1.2 },
		)
		expect(badSurface.passed).toBe(false)
		expect(badSurface.failed).toStrictEqual([
			'opener',
			'hedge',
			'question',
			'length',
			'repeat',
			'copy',
		])

		const selected = await selectRewrite(
			[
				'Perhaps loan approval holds because score is 700.',
				'Loan approval holds because credit score is 700 today.',
				'Loan approval holds for 700.',
				'Loan approval holds on 700.',
			],
			ref,
			{ verify: () => ({ passed: true, unexpected: 0 }) },
		)
		expect(selected.passed).toBe(3)
		expect(selected.index).toBe(3)
		expect(selected.text).toBe('Loan approval holds on 700.')

		const none = await selectRewrite(['Perhaps?'], ref, { rules: ['hedge', 'question'] })
		expect(none.passed).toBe(0)
		expect(none.index).toBeUndefined()
		expect(none.text).toBeUndefined()

		const stop = new AbortController()
		stop.abort()
		await expect(
			scanRewriteRules('Holds.', ref, {
				verify: () => ({ passed: true, unexpected: 0 }),
				signal: stop.signal,
			}),
		).rejects.toMatchObject({
			code: 'ABORT',
		})

		// Regression tests for decimal/comma numeric boundaries, $ currency prefix, and option validation
		const decimalOpener = await scanRewriteRules(
			'At 3.5 percent, berth clearance holds.',
			{
				line: 'Berth clearance holds.',
				source: 'Draft 11.7 berth clearance holds.',
				cues: ['holds'],
				values: ['11.7'],
			},
			{ rules: ['opener'] },
		)
		expect(decimalOpener.passed).toBe(true)

		const leadingDecimalRepeat = await scanRewriteRules(
			'Vessel draft is 11.7 and crew is 7.',
			{
				line: 'Draft is 11.7 and crew is 7.',
				source: 'Draft is 11.7 and crew is 7.',
				cues: [],
				values: ['11.7', '7'],
			},
			{ rules: ['repeat'] },
		)
		expect(leadingDecimalRepeat.passed).toBe(true)

		const leadingCommaRepeat = await scanRewriteRules(
			'Credit score is 556 and income is 1,556.',
			{
				line: 'Score is 556 and income is 1,556.',
				source: 'Score is 556 and income is 1,556.',
				cues: [],
				values: ['556', '1,556'],
			},
			{ rules: ['repeat'] },
		)
		expect(leadingCommaRepeat.passed).toBe(true)

		const repeatedDollar = await scanRewriteRules(
			'Amount is $700 and $700.',
			{ line: 'Amount is $700.', source: 'Amount is $700.', cues: [], values: ['700'] },
			{ rules: ['repeat'] },
		)
		expect(repeatedDollar.passed).toBe(false)
		expect(repeatedDollar.failed).toStrictEqual(['repeat'])

		const distinctPrefixValues = await scanRewriteRules(
			'Score is 700 and fee is $700.',
			{
				line: 'Score 700 fee $700.',
				source: 'Score 700 fee $700.',
				cues: [],
				values: ['700', '$700'],
			},
			{ rules: ['repeat'] },
		)
		expect(distinctPrefixValues.passed).toBe(true)

		const distinctSignedValues = await scanRewriteRules(
			'Delta is -5 and items is 5.',
			{
				line: 'Delta -5 items 5.',
				source: 'Delta -5 items 5.',
				cues: [],
				values: ['-5', '5'],
			},
			{ rules: ['repeat'] },
		)
		expect(distinctSignedValues.passed).toBe(true)

		const distinctPercentValues = await scanRewriteRules(
			'Share is 50% and count is 50.',
			{
				line: 'Share 50% count 50.',
				source: 'Share 50% count 50.',
				cues: [],
				values: ['50%', '50'],
			},
			{ rules: ['repeat'] },
		)
		expect(distinctPercentValues.passed).toBe(true)

		const repeatedDollarPair = await scanRewriteRules(
			'Score is 700 and fee is $700 and $700.',
			{
				line: 'Score 700 fee $700.',
				source: 'Score 700 fee $700.',
				cues: [],
				values: ['700', '$700'],
			},
			{ rules: ['repeat'] },
		)
		expect(repeatedDollarPair.passed).toBe(false)
		expect(repeatedDollarPair.failed).toStrictEqual(['repeat'])

		const repeatedPlainBesideDollar = await scanRewriteRules(
			'Score is 700, 700, and fee is $700.',
			{
				line: 'Score 700 fee $700.',
				source: 'Score 700 fee $700.',
				cues: [],
				values: ['700', '$700'],
			},
			{ rules: ['repeat'] },
		)
		expect(repeatedPlainBesideDollar.passed).toBe(false)
		expect(repeatedPlainBesideDollar.failed).toStrictEqual(['repeat'])

		expect(resolveRewriteOptions(ref, { rules: ['opener'] }).rules).toStrictEqual(['opener'])
		const unknownRuleOpts: RewriteRuleOptions = { rules: ['opener'] }
		Reflect.set(unknownRuleOpts, 'ratios', 2)
		await expect(scanRewriteRules('Holds.', ref, unknownRuleOpts)).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		const badVerifyOpts: RewriteRuleOptions = { rules: ['opener'] }
		Reflect.set(badVerifyOpts, 'verify', 'bad')
		await expect(scanRewriteRules('Holds.', ref, badVerifyOpts)).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		await expect(selectRewrite([], { line: '', source: '', cues: [], values: [] })).rejects.toThrow(
			/at least one word/,
		)
		await expect(selectRewrite([], ref, { ratio: -1 })).rejects.toThrow(/positive finite number/)
	})

	it('builds order-balanced preference rows and measures judge consistency and length bias', () => {
		const state = renderPreferenceState('Account X', 'First line.', 'Second line.')
		expect(state).toContain('Context:\nAccount X\n\nFirst:\nFirst line.\n\nSecond:\nSecond line.')

		const pairOne: PreferenceRow = {
			context: 'Account X',
			first: 'Short.',
			second: 'A longer variant.',
			choice: 'first',
			group: 'g1',
			provenance: {
				source: 'local-unit',
				licence: 'MIT',
				generator: 'unit-v1',
				date: '2026-12-06',
				digest: 'a'.repeat(64),
			},
		}
		const pairs: readonly PreferenceRow[] = [
			pairOne,
			{
				context: 'Account Y',
				first: 'Longer wording.',
				second: 'Brief.',
				choice: 'second',
				group: 'g2',
				provenance: pairOne.provenance,
			},
		]
		const trainerRows = buildPreferenceRows(pairs)
		expect(trainerRows.length).toBe(4)
		expect(trainerRows[0]?.label).toBe('first')
		expect(trainerRows[0]?.group).toBe('g1')
		expect(trainerRows[1]?.label).toBe('second')
		expect(trainerRows[1]?.group).toBe('g1')
		expect(trainerRows[2]?.label).toBe('second')
		expect(trainerRows[3]?.label).toBe('first')

		expect(() => buildPreferenceRows([{ ...pairOne, second: pairOne.first }])).toThrow(/malformed/)

		const comparisons: readonly PreferenceComparison[] = [
			{ forward: 0.85, reverse: 0.25, choice: 'first', lengths: [4, 7] },
			{ forward: 0.2, reverse: 0.9, choice: 'second', lengths: [8, 4] },
			{ forward: 0.6, reverse: 0.6, choice: 'first', lengths: [5, 5] },
		]
		const bias = computePreferenceBias(comparisons)
		expect(bias.pairs).toBe(3)
		expect(bias.agreement).toBe(1)
		expect(bias.flips).toBe(1)
		expect(bias.rate).toBeCloseTo(1 / 3, 6)
		expect(bias.lean).toBeCloseTo((0.55 - 0.5 + (0.55 - 0.5) + (0.6 - 0.5)) / 3, 6)
		expect(bias.longer).toBe(0)
		expect(bias.baseline).toBeCloseTo((1 + 1 + 0.5) / 3, 6)

		const allTies = computePreferenceBias([
			{ forward: 0.8, reverse: 0.2, choice: 'first', lengths: [5, 5] },
		])
		expect(allTies.longer).toBe(0)
		expect(allTies.baseline).toBe(0.5)
	})

	it('matches exact analytical derivatives for ORPO and SimPO and clamps zero-scale underflow cleanly', () => {
		const eps = 1e-6
		for (const opts of [
			{ loss: 'orpo' as const, weight: PREFERENCE_WEIGHT },
			{ loss: 'simpo' as const, beta: PREFERENCE_BETA, margin: PREFERENCE_MARGIN },
		]) {
			const w = 1.15
			const l = 1.62
			const center = computePreferenceScale(w, l, opts)
			const dw =
				(computePreferenceScale(w + eps, l, opts).loss -
					computePreferenceScale(w - eps, l, opts).loss) /
				(2 * eps)
			const dl =
				(computePreferenceScale(w, l + eps, opts).loss -
					computePreferenceScale(w, l - eps, opts).loss) /
				(2 * eps)
			expect(center.chosen).toBeCloseTo(dw, 5)
			expect(center.rejected).toBeCloseTo(dl, 5)
			expect(center.chosen).toBeGreaterThanOrEqual(0)
			expect(center.rejected).toBeLessThanOrEqual(0)
		}

		const extremeSimpo = computePreferenceScale(0, 1000, {
			loss: 'simpo',
			beta: 2,
			margin: 0.5,
		})
		expect(Object.is(extremeSimpo.chosen, 0)).toBe(true)
		expect(Object.is(extremeSimpo.rejected, 0)).toBe(true)

		expect(resolveFinetunerPreference({ loss: 'orpo' })).toStrictEqual({
			loss: 'orpo',
			weight: PREFERENCE_WEIGHT,
		})
		expect(() => resolveFinetunerPreference({ loss: 'orpo', beta: 2 })).toThrow(
			/only "loss" and optional "weight"/,
		)
		expect(() => resolveFinetunerPreference({ loss: 'simpo', weight: 0.1 })).toThrow(
			/only "loss", optional "beta", and optional "margin"/,
		)
		expect(() => computePreferenceScale(-1, 1)).toThrow(/non-negative finite number/)
		expect(() => computePreferenceScale(1, 1, { loss: 'orpo', weight: 0 })).toThrow(
			/positive finite number/,
		)
		expect(() => computePreferenceScale(1, 1, { loss: 'simpo', beta: 0 })).toThrow(
			/positive finite number/,
		)
	})
})

describe('Horizon 1 corpus, shortcut, think-trace, and grounding helpers', () => {
	it('extracts deterministic number-blind unigram/bigram features and resolves shortcut defaults', () => {
		const features = extractShortcutFeatures('Draft holds +1,250.5 m, draft -11.2 m & 42!')
		expect(features).toStrictEqual([
			'draft',
			'draft holds',
			'holds',
			`holds ${SHORTCUT_NUMBER_TOKEN}`,
			SHORTCUT_NUMBER_TOKEN,
			`${SHORTCUT_NUMBER_TOKEN} m`,
			'm',
			`m draft`,
			`draft ${SHORTCUT_NUMBER_TOKEN}`,
			`m ${SHORTCUT_NUMBER_TOKEN}`,
		])
		expect(extractShortcutFeatures('Literal __num__ and __NUM__ keep 5.')).toStrictEqual([
			'literal',
			'literal __num__',
			'__num__',
			'__num__ and',
			'and',
			'and __num__',
			'__num__ keep',
			'keep',
			`keep ${SHORTCUT_NUMBER_TOKEN}`,
			SHORTCUT_NUMBER_TOKEN,
		])
		expect(extractShortcutFeatures('   ... ---   ')).toStrictEqual([])
		expect(() => Reflect.apply(extractShortcutFeatures, undefined, [42])).toThrow(
			/must be a string/,
		)

		expect(resolveShortcutOptions()).toStrictEqual({
			steps: SHORTCUT_STEPS,
			rate: SHORTCUT_RATE,
			penalty: SHORTCUT_PENALTY,
			ceiling: SHORTCUT_CEILING,
			top: SHORTCUT_TOP,
		})
		expect(resolveShortcutOptions({ ceiling: 0.6, top: 4 })).toStrictEqual({
			steps: SHORTCUT_STEPS,
			rate: SHORTCUT_RATE,
			penalty: SHORTCUT_PENALTY,
			ceiling: 0.6,
			top: 4,
		})
		expect(() => Reflect.apply(resolveShortcutOptions, undefined, ['bad'])).toThrow(/object/)
		expect(() => Reflect.apply(resolveShortcutOptions, undefined, [{ extra: 1 }])).toThrow(
			/unsupported|unexpected|recognized|unknown/i,
		)
		expect(() => resolveShortcutOptions({ steps: 0 })).toThrow(/steps/)
		expect(() => resolveShortcutOptions({ ceiling: 1.5 })).toThrow(/ceiling/)
	})

	it('fits deterministic lexical shortcut audits, checks unrounded ceilings, and ranks weights deterministically', () => {
		const separableTrain = [
			{ text: 'morning harbor entry holds 10 m', positive: true, group: 'zebra' },
			{ text: 'morning harbor entry holds 12 m', positive: true, group: 'alpha' },
			{ text: 'afternoon quay memo holds 10 m', positive: false, group: 'zebra' },
			{ text: 'afternoon quay memo holds 12 m', positive: false, group: 'alpha' },
		]
		const failAudit = computeShortcutAudit(separableTrain, {
			seen: [
				{ text: 'morning harbor note 15 m', positive: true, group: 'zebra' },
				{ text: 'afternoon quay note 15 m', positive: false, group: 'alpha' },
			],
			empty: [],
		})
		expect(failAudit.count).toBe(4)
		expect(failAudit.passed).toBe(false)
		expect(failAudit.splits['seen']?.accuracy).toBe(1)
		expect(Object.keys(failAudit.splits['seen']?.groups ?? {})).toStrictEqual(['alpha', 'zebra'])
		expect(failAudit.splits['empty']).toStrictEqual({
			count: 0,
			positive: 0,
			negative: 0,
			accuracy: 0,
			groups: {},
		})
		expect(failAudit.positive.some((entry) => entry.token === 'morning')).toBe(true)
		expect(failAudit.negative.some((entry) => entry.token === 'afternoon')).toBe(true)

		const invertedPass = computeShortcutAudit(
			[
				{ text: 'alpha signal', positive: true },
				{ text: 'beta signal', positive: false },
			],
			{
				eval: [
					{ text: 'alpha signal', positive: false },
					{ text: 'beta signal', positive: true },
				],
			},
			{ ceiling: 0.5 },
		)
		expect(invertedPass.passed).toBe(true)
		expect(invertedPass.splits['eval']?.accuracy).toBe(0)

		const unroundedBoundary = computeShortcutAudit(
			[
				{ text: 'alpha', positive: true },
				{ text: 'beta', positive: false },
			],
			{
				edge: [
					{ text: 'alpha', positive: true },
					{ text: 'alpha', positive: false },
					{ text: 'alpha', positive: false },
				],
			},
			{ ceiling: 0.3333 },
		)
		expect(unroundedBoundary.splits['edge']?.accuracy).toBe(1 / 3)
		expect(unroundedBoundary.passed).toBe(false)

		const tiedWeights = computeShortcutAudit(
			[
				{ text: 'zulu_tok yankee_tok', positive: true },
				{ text: 'xray_tok whiskey_tok', positive: false },
			],
			{
				eval: [{ text: 'zulu_tok yankee_tok', positive: true }],
			},
			{ steps: 10, penalty: 0, top: 6 },
		)
		const topPositiveTokens = tiedWeights.positive.map((entry) => entry.token)
		expect(topPositiveTokens.slice(0, 3)).toStrictEqual([
			'yankee_tok',
			'zulu_tok',
			'zulu_tok yankee_tok',
		])

		expect(() => computeShortcutAudit([], { seen: [] })).toThrow(/non-empty/)
		expect(() => Reflect.apply(computeShortcutAudit, undefined, [separableTrain, 'bad'])).toThrow(
			/plain record/,
		)
		expect(() => computeShortcutAudit(separableTrain, { '   ': [] })).toThrow(/valid ShortcutRow/)

		const protoSplits = Object.fromEntries([
			['__proto__', [{ text: 'morning entry', positive: true }]],
		])
		const protoAudit = computeShortcutAudit(separableTrain, protoSplits)
		expect(Object.hasOwn(protoAudit.splits, '__proto__')).toBe(true)
		expect(Object.getPrototypeOf(protoAudit.splits)).toBe(Object.prototype)
		expect(protoAudit.splits['__proto__']?.count).toBe(1)

		expect(() =>
			computeShortcutAudit(separableTrain, { seen: [] }, { rate: 1e300, penalty: 0.01, steps: 3 }),
		).toThrow(/diverged/)
	})

	it('renders bounded think completions cleanly and round-trips through Qwen35Format', () => {
		expect(
			renderThinkCompletion({
				trace: ['step 1: check draft', 'conflict: none'],
				answer: '{"abstain":false,"draft":11.2}',
			}),
		).toBe('step 1: check draft\nconflict: none\n</think>\n{"abstain":false,"draft":11.2}')

		expect(
			renderThinkCompletion({
				trace: ['a', 'b'],
				answer: '{"abstain":true}',
				open: true,
				separator: ' | ',
			}),
		).toBe('<think>\na | b\n</think>\n{"abstain":true}')

		const format = createQwen35Format()
		const completion = renderThinkCompletion({
			trace: 'read 11.2 m\nno conflict',
			answer: '{"abstain":false}',
		})
		const parser = format.parse([{ id: 'q1', role: 'user', content: 'Extract draft.' }], {
			think: true,
		})
		parser.read(completion)
		parser.stop()
		expect(parser.result.thinking).toBe('read 11.2 m\nno conflict')
		expect(parser.result.content).toBe('{"abstain":false}')

		expect(() =>
			renderThinkCompletion({ trace: 'contains <think> tag', answer: '{"ok":true}' }),
		).toThrow(/delimiters/)
		expect(() => renderThinkCompletion({ trace: 'ok', answer: 'ends </think> twice' })).toThrow(
			/delimiters/,
		)
		expect(() => renderThinkCompletion({ trace: '   ', answer: '{}' })).toThrow(/trace/)
		expect(() => renderThinkCompletion({ trace: 'ok', answer: '  ' })).toThrow(/answer/)
		expect(() => renderThinkCompletion({ trace: ['ok'], answer: '{}', separator: '' })).toThrow(
			/separator/,
		)
	})

	it('matches numeric multisets and verifies unlabeled record grounding', () => {
		expect(matchesNumberMultiset([], [])).toBe(true)
		expect(matchesNumberMultiset([138, -11.2, 0], [-11.2, 0, 138])).toBe(true)
		expect(matchesNumberMultiset([1, 1, 2], [1, 2, 2])).toBe(false)
		expect(matchesNumberMultiset([1, 2], [1])).toBe(false)
		expect(matchesNumberMultiset([11.24], [11.2], 0.05)).toBe(true)
		expect(matchesNumberMultiset([1.4, 1.0], [1.2, 1.8], 0.5)).toBe(true)
		expect(matchesNumberMultiset([1, 1 + 1.5e-6], [1 + 0.8e-6, 1 - 0.5e-6], 1e-6)).toBe(true)
		expect(matchesNumberMultiset([1, 1 + 1.5e-6], [1 - 0.5e-6, 1 + 0.8e-6], 1e-6)).toBe(true)
		expect(matchesNumberMultiset([11.2], [11.2], 0)).toBe(true)
		expect(matchesNumberMultiset([11.2 + GROUNDED_TOLERANCE / 2], [11.2])).toBe(true)
		expect(matchesNumberMultiset([11.20001], [11.2], 0)).toBe(false)

		expect(() => matchesNumberMultiset([Number.NaN], [1])).toThrow(/finite numbers/)
		expect(() => matchesNumberMultiset([1], [Number.POSITIVE_INFINITY])).toThrow(/finite numbers/)
		expect(() => matchesNumberMultiset([1], [1], -0.1)).toThrow(/non-negative/)

		expect(
			scanGroundedRecord({
				candidate: { [GROUNDED_RECORD_FLAG]: false, draft: 11.2, span: 138 },
				source: [138, 11.2],
				fields: ['draft', 'span'],
			}),
		).toStrictEqual({ valid: true, abstained: false, faults: [] })

		expect(
			scanGroundedRecord({
				candidate: { abstain: true, draft: null, span: null },
				source: [],
				fields: ['draft', 'span'],
			}),
		).toStrictEqual({ valid: true, abstained: true, faults: [] })

		expect(
			scanGroundedRecord({
				candidate: { skip: true, draft: 11.2, span: 'none' },
				source: [11.2],
				fields: ['draft', 'span'],
				flag: 'skip',
			}),
		).toStrictEqual({
			valid: false,
			abstained: true,
			faults: [
				{ field: 'draft', reason: 'nonnull', value: 11.2 },
				{ field: 'span', reason: 'nonnull' },
			],
		})

		expect(
			scanGroundedRecord({
				candidate: {
					abstain: false,
					nanVal: Number.NaN,
					infVal: Number.POSITIVE_INFINITY,
					nullVal: null,
					strVal: '11.2',
					badNum: 99.5,
					nearNum: 11.24,
				},
				source: [11.2],
				fields: ['nanVal', 'infVal', 'missingVal', 'nullVal', 'strVal', 'badNum', 'nearNum'],
				tolerance: 0.05,
			}),
		).toStrictEqual({
			valid: false,
			abstained: false,
			faults: [
				{ field: 'nanVal', reason: 'nonfinite' },
				{ field: 'infVal', reason: 'nonfinite' },
				{ field: 'missingVal', reason: 'nonfinite' },
				{ field: 'nullVal', reason: 'nonfinite' },
				{ field: 'strVal', reason: 'nonfinite' },
				{ field: 'badNum', reason: 'ungrounded', value: 99.5 },
			],
		})

		expect(() =>
			scanGroundedRecord({
				candidate: Object.create({ abstain: true, draft: null }),
				source: [],
				fields: ['draft'],
			}),
		).toThrow(/candidate/)

		expect(
			scanGroundedRecord({
				candidate: { abstain: false },
				source: [11.2],
				fields: ['toString'],
			}),
		).toStrictEqual({
			valid: false,
			abstained: false,
			faults: [{ field: 'toString', reason: 'nonfinite' }],
		})

		expect(
			scanGroundedRecord({
				candidate: Object.assign(Object.create(null), { abstain: false, draft: 11.2 }),
				source: [11.2],
				fields: ['draft'],
			}),
		).toStrictEqual({ valid: true, abstained: false, faults: [] })

		expect(() =>
			scanGroundedRecord({
				candidate: { abstain: false, draft: 11.2 },
				source: [Number.NaN],
				fields: ['draft'],
			}),
		).toThrow(/source/)
		expect(() =>
			scanGroundedRecord({
				candidate: { abstain: false, draft: 11.2 },
				source: [11.2],
				fields: ['draft'],
				flag: '   ',
			}),
		).toThrow(/flag/)

		expect(
			scanGroundedRecord({
				candidate: { abstain: false, area: 52, noise: 52 },
				source: [52, 52],
				fields: ['area', 'noise'],
				counted: true,
			}),
		).toStrictEqual({ valid: true, abstained: false, faults: [] })

		expect(
			scanGroundedRecord({
				candidate: { abstain: false, area: 52, noise: 52 },
				source: [52],
				fields: ['area', 'noise'],
				counted: true,
			}),
		).toStrictEqual({
			valid: false,
			abstained: false,
			faults: [{ field: 'noise', reason: 'ungrounded', value: 52 }],
		})

		expect(
			scanGroundedRecord({
				candidate: { abstain: false, serial: 52, area: 52 },
				source: [52],
				fields: ['serial', 'area'],
				counted: true,
			}),
		).toStrictEqual({
			valid: false,
			abstained: false,
			faults: [{ field: 'area', reason: 'ungrounded', value: 52 }],
		})

		expect(
			scanGroundedRecord({
				candidate: { abstain: false, first: 10.0, second: 10.04 },
				source: [10.0, 10.04],
				fields: ['first', 'second'],
				tolerance: 0.05,
				counted: true,
			}),
		).toStrictEqual({ valid: true, abstained: false, faults: [] })

		expect(
			scanGroundedRecord({
				candidate: { abstain: false, area: 52, noise: 52 },
				source: [52],
				fields: ['area', 'noise'],
			}),
		).toStrictEqual({ valid: true, abstained: false, faults: [] })
	})

	it('admits provenance, overlap, and optional shortcut gates in admitCorpus cleanly', () => {
		const rowA: FinetuneRow = {
			prompt: 'user: extract\nassistant: ',
			completion: '{"abstain":false}',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		}
		const cleanTrainText =
			'The alpha vessel carried twelve containers across the northern channel safely.'
		const cleanEvalText = 'Quay inspectors verified timber pallets inside warehouse four yesterday.'
		const clean = admitCorpus({
			rows: [rowA],
			texts: [cleanTrainText],
			splits: [
				{
					name: 'seen',
					texts: [cleanEvalText],
					examples: [
						{ text: 'signal alpha', positive: false, group: 'clean' },
						{ text: 'signal beta', positive: true, group: 'clean' },
					],
				},
			],
			examples: [
				{ text: 'signal alpha', positive: true, group: 'clean' },
				{ text: 'signal beta', positive: false, group: 'clean' },
			],
			shortcut: { ceiling: 0.5 },
		})
		expect(clean.clean).toBe(true)
		expect(clean.provenance.inline).toBe(1)
		expect(clean.rows[0]).not.toBe(rowA)
		expect(clean.overlaps).toStrictEqual([{ split: 'seen', exact: 0, windows: { 8: 0, 13: 0 } }])
		expect(clean.shortcut?.passed).toBe(true)

		const exactCollision = admitCorpus({
			rows: [],
			texts: ['North berth logs ten tons.'],
			splits: [{ name: 'seen', texts: ['north berth logs ten tons'] }],
		})
		expect(exactCollision.clean).toBe(false)
		expect(exactCollision.overlaps[0]?.exact).toBe(1)

		const sharedSpan = 'one two three four five six seven eight nine ten eleven twelve thirteen'
		const windowCollision = admitCorpus({
			rows: [{ prompt: 'p', completion: 'c' }],
			texts: [`prefix ${sharedSpan} suffix`],
			splits: [{ name: 'unseen', texts: [`other ${sharedSpan} tail`] }],
			windows: CORPUS_WINDOWS,
			ledger: JSON.stringify({ index: 0, provenance: FINETUNE_LOCAL_PROVENANCE }),
		})
		expect(windowCollision.clean).toBe(false)
		expect(windowCollision.overlaps[0]?.exact).toBe(0)
		expect(windowCollision.overlaps[0]?.windows[8]).toBeGreaterThan(0)
		expect(windowCollision.overlaps[0]?.windows[13]).toBeGreaterThan(0)

		const shortcutFail = admitCorpus({
			rows: [rowA],
			texts: [cleanTrainText],
			splits: [
				{
					name: 'seen',
					texts: [cleanEvalText],
					examples: [
						{ text: 'morning entry', positive: true },
						{ text: 'afternoon entry', positive: false },
					],
				},
			],
			examples: [
				{ text: 'morning entry', positive: true },
				{ text: 'afternoon entry', positive: false },
			],
		})
		expect(shortcutFail.clean).toBe(false)
		expect(shortcutFail.shortcut?.passed).toBe(false)

		expect(() =>
			admitCorpus({
				rows: [],
				texts: ['a'],
				splits: [
					{ name: 'dup', texts: ['b'] },
					{ name: 'dup', texts: ['c'] },
				],
			}),
		).toThrow(/distinct/)

		expect(() =>
			admitCorpus({
				rows: [],
				texts: ['a'],
				splits: [{ name: 'seen', texts: ['b'] }],
				shortcut: { ceiling: 0.5 },
			}),
		).toThrow(/training examples/)

		expect(() =>
			admitCorpus({
				rows: [],
				texts: ['a'],
				splits: [{ name: 'seen', texts: ['b'], examples: [{ text: 'b', positive: true }] }],
			}),
		).toThrow(/training examples/)

		expect(() =>
			admitCorpus({
				rows: [],
				texts: ['a'],
				splits: [{ name: 'seen', texts: ['b'] }],
				examples: [],
			}),
		).toThrow(/examples/)

		expect(() =>
			admitCorpus({
				rows: [{ prompt: 'p', completion: 'c' }],
				texts: ['a'],
				splits: [{ name: 'seen', texts: ['b'] }],
			}),
		).toThrow(/provenance/)

		expect(() =>
			admitCorpus({
				rows: [],
				texts: ['a'],
				splits: [],
			}),
		).toThrow(/splits/)

		expect(() =>
			admitCorpus({
				rows: [],
				texts: ['a'],
				splits: [{ name: 'seen', texts: ['b'] }],
				examples: [{ text: 'a', positive: true }],
			}),
		).toThrow(/non-empty shortcut examples/)

		expect(() =>
			admitCorpus({
				rows: [],
				texts: ['a'],
				splits: [{ name: 'seen', texts: ['b'], examples: [] }],
				examples: [{ text: 'a', positive: true }],
			}),
		).toThrow(/non-empty shortcut examples/)
	})
})

describe('buildTokenizerJSON', () => {
	it('builds exact vocabulary size with dense ids and byte-level entries', () => {
		const texts = [
			'alpha beta gamma alpha beta alpha gamma delta epsilon',
			'alpha beta delta epsilon zeta theta iota kappa',
		]
		const json = buildTokenizerJSON({
			texts,
			vocabulary: 270,
			specials: ['<|bos|>', '<|eos|>'],
		})
		const parsed = JSON.parse(json)
		expect(parsed.version).toBe('1.0')
		expect(parsed.normalizer).toBeNull()
		expect(parsed.post_processor).toBeNull()
		expect(parsed.pre_tokenizer).toEqual({
			type: 'Sequence',
			pretokenizers: [
				{ type: 'Digits', individual_digits: true },
				{ type: 'ByteLevel', add_prefix_space: false, use_regex: true },
			],
		})
		expect(parsed.decoder).toEqual({
			type: 'ByteLevel',
			add_prefix_space: false,
			trim_offsets: true,
			use_regex: true,
		})
		expect(parsed.model.type).toBe('BPE')
		expect(Object.keys(parsed.model.vocab)).toHaveLength(268)
		expect(parsed.model.merges).toHaveLength(12)
		expect(parsed.added_tokens).toEqual([
			{
				id: 268,
				content: '<|bos|>',
				single_word: false,
				lstrip: false,
				rstrip: false,
				normalized: false,
				special: true,
			},
			{
				id: 269,
				content: '<|eos|>',
				single_word: false,
				lstrip: false,
				rstrip: false,
				normalized: false,
				special: true,
			},
		])

		const tokenizerSettings = JSON.stringify({
			bos_token: '<|bos|>',
			eos_token: '<|eos|>',
			add_bos_token: false,
		})
		const metadata = tokenizerToMetadata(json, tokenizerSettings)
		const tokenizer = createTokenizer(metadata)
		expect(tokenizer.begin).toBe(268)
		expect(tokenizer.end).toBe(269)
		expect(tokenizer.specials).toEqual(new Set([268, 269]))
	})

	it('splits digits individually and preserves byte-level round-trip fidelity', () => {
		const texts = [
			'order 1234 item 5678 order 1234 item 5678',
			'café 42 € café 42 € summary line 90',
		]
		const json = buildTokenizerJSON({
			texts,
			vocabulary: 274,
			specials: ['<|bos|>', '<|eos|>'],
		})
		const parsed = JSON.parse(json)
		const merges: readonly string[] = parsed.model.merges
		expect(merges.some((merge) => /\d.*\d/u.test(merge))).toBe(false)

		const tokenizer = createTokenizer(tokenizerToMetadata(json))
		const samples = ['order 1234 item 5678', 'café 42 €\n\tzero', '<|bos|>hello 99<|eos|>']
		for (const sample of samples) {
			expect(tokenizer.decode(tokenizer.encode(sample))).toBe(sample)
		}
	})

	it('breaks ties deterministically and uses count-one pairs when needed', () => {
		const texts = ['ab cd ef gh']
		const first = buildTokenizerJSON({ texts, vocabulary: 260 })
		const second = buildTokenizerJSON({ texts, vocabulary: 260 })
		expect(first).toBe(second)
		const parsed = JSON.parse(first)
		expect(Object.keys(parsed.model.vocab)).toHaveLength(260)
		expect(parsed.model.merges).toEqual(['a b', 'c d', 'e f', 'g h'])
	})

	it('refuses invalid options, duplicates, byte collisions, small vocabularies, and insufficient pairs', () => {
		const duplicateError = captureError(() =>
			buildTokenizerJSON({
				texts: ['hello world'],
				vocabulary: 260,
				specials: ['<|eos|>', '<|eos|>'],
			}),
		)
		expect(isInferError(duplicateError) && duplicateError.code === 'ARGUMENT').toBe(true)

		const collisionError = captureError(() =>
			buildTokenizerJSON({
				texts: ['hello world'],
				vocabulary: 260,
				specials: ['a'],
			}),
		)
		expect(isInferError(collisionError) && collisionError.code === 'ARGUMENT').toBe(true)

		const emptySpecialError = captureError(() =>
			buildTokenizerJSON({
				texts: ['hello world'],
				vocabulary: 260,
				specials: [''],
			}),
		)
		expect(isInferError(emptySpecialError) && emptySpecialError.code === 'ARGUMENT').toBe(true)

		const smallVocabError = captureError(() =>
			buildTokenizerJSON({
				texts: ['hello world'],
				vocabulary: 257,
				specials: ['<|bos|>', '<|eos|>'],
			}),
		)
		expect(isInferError(smallVocabError) && smallVocabError.code === 'ARGUMENT').toBe(true)

		const insufficientError = captureError(() =>
			buildTokenizerJSON({
				texts: ['ab'],
				vocabulary: 270,
			}),
		)
		expect(isInferError(insufficientError) && insufficientError.code === 'ARGUMENT').toBe(true)
	})
})

describe('buildInitialGGUF', () => {
	const architecture: Architecture = {
		family: 'llama',
		dimension: 32,
		layers: 2,
		queries: 4,
		groups: 2,
		width: 64,
		head: 8,
		rotary: 8,
		vocabulary: 258,
		theta: 10000,
		epsilon: 1e-5,
	}

	it('builds tied llama tensors without output.weight and with unit norm weights', async () => {
		const tokenizerJson = buildTokenizerJSON({
			texts: ['alpha beta alpha beta'],
			vocabulary: 258,
			specials: ['<|bos|>', '<|eos|>'],
		})
		const metadata = tokenizerToMetadata(
			tokenizerJson,
			JSON.stringify({ bos_token: '<|bos|>', eos_token: '<|eos|>', add_bos_token: false }),
		)
		const bytes = buildInitialGGUF({
			architecture,
			context: 256,
			metadata,
			seed: 1,
		})
		const source = new MemorySource(bytes)
		const header = await readGGUF(source)
		const expectedNames = listLlamaTensors(architecture, true).map(([, name]) => name)
		expect(header.tensors.map((tensor) => tensor.name)).toEqual(expectedNames)
		expect(header.tensors.some((tensor) => tensor.name === 'output.weight')).toBe(false)
		expect(header.tensors.some((tensor) => tensor.name === 'token_embd.weight')).toBe(true)
		const readArch = readArchitecture(header.metadata)
		expect(readArch.epsilon).toBeCloseTo(architecture.epsilon, 10)
		expect({ ...readArch, epsilon: architecture.epsilon }).toEqual(architecture)

		for (const tensor of header.tensors) {
			expect(tensor.format).toBe('F32')
			expect(tensor.offset % GGUF_ALIGNMENT).toBe(0)
			const values = await readGGUFTensor(source, header, tensor)
			expect(values.length).toBe(computeElements(tensor.dimensions))
			expect(values.every((value) => Number.isFinite(value))).toBe(true)
		}
		for (const normTensor of header.tensors.filter((tensor) =>
			tensor.name.endsWith('_norm.weight'),
		)) {
			const values = await readGGUFTensor(source, header, normTensor)
			expect(values.every((value) => value === 1)).toBe(true)
		}

		const embedTensor = requireValue(
			header.tensors.find((tensor) => tensor.name === 'token_embd.weight'),
			'token_embd.weight must exist',
		)
		const embedValues = await readGGUFTensor(source, header, embedTensor)
		let sumSq = 0
		for (let index = 0; index < embedValues.length; index += 1) {
			const value = embedValues[index] ?? 0
			sumSq += value * value
		}
		const stdDev = Math.sqrt(sumSq / embedValues.length)
		expect(stdDev).toBeGreaterThan(INITIAL_DEVIATION * 0.7)
		expect(stdDev).toBeLessThan(INITIAL_DEVIATION * 1.3)
	})

	it('reproduces identical bytes for the same seed and differs across seeds', () => {
		const first = buildInitialGGUF({ architecture, context: 128, seed: 7 })
		const second = buildInitialGGUF({ architecture, context: 128, seed: 7 })
		const other = buildInitialGGUF({ architecture, context: 128, seed: 8 })
		expect(first).toEqual(second)
		expect(first).not.toEqual(other)
	})

	it('applies custom deviation and merges caller metadata cleanly', async () => {
		const extra = new Map<string, GGUFValue>([
			['custom.tag', { encoding: 'string', value: 'scratch-init' }],
		])
		const narrowBytes = buildInitialGGUF({
			architecture,
			context: 128,
			metadata: extra,
			seed: 3,
			deviation: 0.001,
		})
		const wideBytes = buildInitialGGUF({
			architecture,
			context: 128,
			metadata: extra,
			seed: 3,
			deviation: 0.1,
		})
		const narrowHeader = await readGGUF(new MemorySource(narrowBytes))
		const wideHeader = await readGGUF(new MemorySource(wideBytes))
		expect(narrowHeader.metadata.get('custom.tag')).toEqual({
			encoding: 'string',
			value: 'scratch-init',
		})
		const narrowEmbed = await readGGUFTensor(
			new MemorySource(narrowBytes),
			narrowHeader,
			requireValue(
				narrowHeader.tensors.find((tensor) => tensor.name === 'token_embd.weight'),
				'narrow token_embd.weight',
			),
		)
		const wideEmbed = await readGGUFTensor(
			new MemorySource(wideBytes),
			wideHeader,
			requireValue(
				wideHeader.tensors.find((tensor) => tensor.name === 'token_embd.weight'),
				'wide token_embd.weight',
			),
		)
		let narrowMax = 0
		for (let index = 0; index < narrowEmbed.length; index += 1) {
			narrowMax = Math.max(narrowMax, Math.abs(narrowEmbed[index] ?? 0))
		}
		let wideMax = 0
		for (let index = 0; index < wideEmbed.length; index += 1) {
			wideMax = Math.max(wideMax, Math.abs(wideEmbed[index] ?? 0))
		}
		expect(wideMax).toBeGreaterThan(narrowMax * 10)
	})

	it('refuses unsupported families, delta or moe fields, bad seeds, bad deviations, and alignment overrides', () => {
		const qwenError = captureError(() =>
			buildInitialGGUF({
				architecture: { ...architecture, family: 'qwen35' },
				context: 128,
				seed: 1,
			}),
		)
		expect(isInferError(qwenError) && qwenError.code === 'ARGUMENT').toBe(true)

		const deltaError = captureError(() =>
			buildInitialGGUF({
				architecture: {
					...architecture,
					delta: { interval: 2, keys: 2, values: 4, head: 4, taps: 4 },
				},
				context: 128,
				seed: 1,
			}),
		)
		expect(isInferError(deltaError) && deltaError.code === 'ARGUMENT').toBe(true)

		const moeError = captureError(() =>
			buildInitialGGUF({
				architecture: { ...architecture, moe: { experts: 4, active: 2 } },
				context: 128,
				seed: 1,
			}),
		)
		expect(isInferError(moeError) && moeError.code === 'ARGUMENT').toBe(true)

		const seedError = captureError(() => buildInitialGGUF({ architecture, context: 128, seed: -1 }))
		expect(isInferError(seedError) && seedError.code === 'ARGUMENT').toBe(true)

		const deviationError = captureError(() =>
			buildInitialGGUF({ architecture, context: 128, seed: 1, deviation: 0 }),
		)
		expect(isInferError(deviationError) && deviationError.code === 'ARGUMENT').toBe(true)

		const alignmentError = captureError(() =>
			buildInitialGGUF({
				architecture,
				context: 128,
				metadata: new Map<string, GGUFValue>([
					[GGUF_KEYS.alignment, { encoding: 'uint32', value: 64 }],
				]),
				seed: 1,
			}),
		)
		expect(isInferError(alignmentError) && alignmentError.code === 'ARGUMENT').toBe(true)
	})
})

describe('checkRowLicence', () => {
	it('accepts allowed licences case-insensitively and refuses disallowed or empty lists', () => {
		expect(() => checkRowLicence(FINETUNE_LOCAL_PROVENANCE, ['mit', 'Apache-2.0'])).not.toThrow()
		const disallowed = captureError(() =>
			checkRowLicence(FINETUNE_LOCAL_PROVENANCE, ['Apache-2.0']),
		)
		expect(isInferError(disallowed) && disallowed.code).toBe('ARGUMENT')
		const emptyAllowed = captureError(() => checkRowLicence(FINETUNE_LOCAL_PROVENANCE, []))
		expect(isInferError(emptyAllowed) && emptyAllowed.code).toBe('ARGUMENT')
	})
})

describe('streaming row helpers', () => {
	it('streams NDJSON trainer rows across split chunks including a trailing record and aborts cleanly', async () => {
		const collected: TrainerRow[] = []
		const chunks = [
			'{"state":"first","label":"ok"}\n{"state":"sec',
			'ond","label":"no","group":"g2"}\n{"state":"third","label":"ok"}',
		]
		for await (const row of streamTrainerRows(chunks)) {
			collected.push(row)
		}
		expect(collected).toStrictEqual([
			{ state: 'first', label: 'ok' },
			{ state: 'second', label: 'no', group: 'g2' },
			{ state: 'third', label: 'ok' },
		])

		const controller = new AbortController()
		controller.abort()
		const aborted = await captureProduction(async () => {
			for await (const row of streamTrainerRows(chunks, controller.signal)) {
				collected.push(row)
			}
		})
		expect(extractCode(aborted)).toBe('ABORT')
	})

	it('streams CSV trainer rows with custom column mappings and rejects invalid headers', async () => {
		const collected: TrainerRow[] = []
		const csvChunks = ['prompt_text,outcome,bucket\n"hi, world",pass,b1\n', '"bye",fail,']
		for await (const row of streamTrainerCSV(csvChunks, {
			columns: { state: 'prompt_text', label: 'outcome', group: 'bucket' },
		})) {
			collected.push(row)
		}
		expect(collected).toStrictEqual([
			{ state: 'hi, world', label: 'pass', group: 'b1' },
			{ state: 'bye', label: 'fail' },
		])

		const invalidHeader = await captureProduction(async () => {
			for await (const row of streamTrainerCSV(['wrong,header\na,b\n'])) {
				collected.push(row)
			}
		})
		expect(extractCode(invalidHeader)).toBe('FORMAT')
	})

	it('streams provenance rows, checks allowed licences, and aborts on signal', async () => {
		const row1: FinetuneRow = {
			prompt: 'P1',
			completion: 'C1',
			group: 'g1',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		}
		const row2: FinetuneRow = {
			prompt: 'P2',
			completion: 'C2',
			provenance: { ...FINETUNE_LOCAL_PROVENANCE, licence: 'Apache-2.0' },
		}
		const ndjsonChunks = [`${JSON.stringify(row1)}\n`, `${JSON.stringify(row2)}`]
		const collected: FinetuneRow[] = []
		for await (const row of streamProvenanceRows(ndjsonChunks, {
			licences: ['MIT', 'Apache-2.0'],
		})) {
			collected.push(row)
		}
		expect(collected).toStrictEqual([row1, row2])

		const disallowed = await captureProduction(async () => {
			for await (const row of streamProvenanceRows(ndjsonChunks, { licences: ['MIT'] })) {
				collected.push(row)
			}
		})
		expect(extractCode(disallowed)).toBe('ARGUMENT')

		const aborted = await captureProduction(async () => {
			for await (const row of streamProvenanceRows(ndjsonChunks, {}, AbortSignal.abort())) {
				collected.push(row)
			}
		})
		expect(extractCode(aborted)).toBe('ABORT')
	})
})

describe('buildStaticVectorizer', () => {
	const corpus = [
		'valve pump pipe pressure flow sensor valve pump pipe',
		'ledger invoice audit budget credit balance ledger invoice',
		'note memo page list',
	]

	it('packs exact aligned OSV1 bytes deterministically for F32 and BF16 sources', async () => {
		for (const format of ['F32', 'BF16'] as const) {
			const source = new MemorySource(buildStaticEmbeddingGGUF(format))
			const first = await buildStaticVectorizer({
				source,
				corpus,
				dimension: 6,
				vocabulary: 16,
				dropComponents: 2,
				seed: 42,
			})
			const second = await buildStaticVectorizer({
				source,
				corpus,
				dimension: 6,
				vocabulary: 16,
				dropComponents: 2,
				seed: 42,
			})
			expect(first.bytes).toStrictEqual(second.bytes)
			expect(first.words).toBe(16)
			expect(first.dimension).toBe(6)
			expect(first.sourceWords).toBe(16)
			expect(first.eigenvalues.length).toBeGreaterThanOrEqual(2)

			const view = new DataView(first.bytes.buffer, first.bytes.byteOffset, first.bytes.byteLength)
			expect(view.getUint32(0, true)).toBe(STATIC_VECTORIZER_BUILD_MAGIC)
			expect(view.getUint32(4, true)).toBe(STATIC_VECTORIZER_BUILD_VERSION)
			expect(view.getUint32(8, true)).toBe(16)
			expect(view.getUint32(12, true)).toBe(6)
			const lexiconBytes = view.getUint32(16, true)
			expect(view.getUint32(20, true)).toBe(0)

			const offsetsEnd = STATIC_VECTORIZER_BUILD_HEADER_BYTES + (first.words + 1) * 4
			const weightsEnd = offsetsEnd + first.words * 4
			const matrixEnd = weightsEnd + first.words * first.dimension
			const lexiconStart = (matrixEnd + 3) & ~3
			expect(first.bytes.byteLength).toBe(lexiconStart + lexiconBytes)
			expect(view.getUint32(STATIC_VECTORIZER_BUILD_HEADER_BYTES, true)).toBe(0)
			expect(view.getUint32(STATIC_VECTORIZER_BUILD_HEADER_BYTES + first.words * 4, true)).toBe(
				lexiconBytes,
			)
			const padCheck = { pos: matrixEnd }
			while (padCheck.pos < lexiconStart) {
				expect(first.bytes[padCheck.pos]).toBe(0)
				padCheck.pos += 1
			}
			const matCheck = { idx: 0 }
			while (matCheck.idx < first.words * first.dimension) {
				const entry = view.getInt8(weightsEnd + matCheck.idx)
				expect(entry).toBeGreaterThanOrEqual(-127)
				expect(entry).toBeLessThanOrEqual(127)
				matCheck.idx += 1
			}
			const peakCheck = { row: 0 }
			while (peakCheck.row < first.words) {
				const peak = { max: 0 }
				const colCheck = { col: 0 }
				while (colCheck.col < first.dimension) {
					const val = Math.abs(
						view.getInt8(weightsEnd + peakCheck.row * first.dimension + colCheck.col),
					)
					peak.max = Math.max(peak.max, val)
					colCheck.col += 1
				}
				expect(peak.max).toBe(127)
				peakCheck.row += 1
			}
		}
	})

	it('reduces anisotropy, preserves cluster similarity, and refuses invalid options', async () => {
		const source = new MemorySource(buildStaticEmbeddingGGUF('F32'))
		const withDrop0 = await buildStaticVectorizer({
			source,
			corpus,
			dimension: 4,
			vocabulary: 16,
			dropComponents: 0,
			seed: 7,
		})
		const result = await buildStaticVectorizer({
			source,
			corpus,
			dimension: 4,
			vocabulary: 16,
			dropComponents: 2,
			seed: 7,
		})
		const v0 = new DataView(
			withDrop0.bytes.buffer,
			withDrop0.bytes.byteOffset,
			withDrop0.bytes.byteLength,
		)
		const view = new DataView(result.bytes.buffer, result.bytes.byteOffset, result.bytes.byteLength)
		const weightsEnd =
			STATIC_VECTORIZER_BUILD_HEADER_BYTES + (result.words + 1) * 4 + result.words * 4
		const lexiconStart = (weightsEnd + result.words * result.dimension + 3) & ~3
		const decoder = new TextDecoder('utf-8', { fatal: true })
		const words: string[] = []
		const wCursor = { idx: 0 }
		while (wCursor.idx < result.words) {
			const start = view.getUint32(STATIC_VECTORIZER_BUILD_HEADER_BYTES + wCursor.idx * 4, true)
			const end = view.getUint32(STATIC_VECTORIZER_BUILD_HEADER_BYTES + (wCursor.idx + 1) * 4, true)
			words.push(decoder.decode(result.bytes.subarray(lexiconStart + start, lexiconStart + end)))
			wCursor.idx += 1
		}
		expect(words).toStrictEqual([...words].sort())

		const aniso = { abs0: 0, abs2: 0, count: 0 }
		const aRow = { i: 0 }
		while (aRow.i < result.words) {
			const bRow = { j: aRow.i + 1 }
			while (bRow.j < result.words) {
				const dot = { d0: 0, d2: 0, na0: 0, nb0: 0, na2: 0, nb2: 0 }
				const dState = { d: 0 }
				while (dState.d < result.dimension) {
					const x0 = v0.getInt8(weightsEnd + aRow.i * result.dimension + dState.d)
					const y0 = v0.getInt8(weightsEnd + bRow.j * result.dimension + dState.d)
					const x2 = view.getInt8(weightsEnd + aRow.i * result.dimension + dState.d)
					const y2 = view.getInt8(weightsEnd + bRow.j * result.dimension + dState.d)
					dot.d0 += x0 * y0
					dot.na0 += x0 * x0
					dot.nb0 += y0 * y0
					dot.d2 += x2 * y2
					dot.na2 += x2 * x2
					dot.nb2 += y2 * y2
					dState.d += 1
				}
				aniso.abs0 += Math.abs(dot.d0 / Math.sqrt(dot.na0 * dot.nb0))
				aniso.abs2 += Math.abs(dot.d2 / Math.sqrt(dot.na2 * dot.nb2))
				aniso.count += 1
				bRow.j += 1
			}
			aRow.i += 1
		}
		expect(aniso.abs2 / aniso.count).toBeLessThan(aniso.abs0 / aniso.count)

		const valveIdx = words.indexOf('valve')
		const pipeIdx = words.indexOf('pipe')
		const ledgerIdx = words.indexOf('ledger')
		const pairAcc = { vp: 0, vl: 0, nv: 0, np: 0, nl: 0 }
		const dState = { d: 0 }
		while (dState.d < result.dimension) {
			const v = view.getInt8(weightsEnd + valveIdx * result.dimension + dState.d)
			const p = view.getInt8(weightsEnd + pipeIdx * result.dimension + dState.d)
			const l = view.getInt8(weightsEnd + ledgerIdx * result.dimension + dState.d)
			pairAcc.vp += v * p
			pairAcc.vl += v * l
			pairAcc.nv += v * v
			pairAcc.np += p * p
			pairAcc.nl += l * l
			dState.d += 1
		}
		expect(pairAcc.vp / Math.sqrt(pairAcc.nv * pairAcc.np)).toBeGreaterThan(
			pairAcc.vl / Math.sqrt(pairAcc.nv * pairAcc.nl),
		)

		const bad = await captureProduction(() =>
			buildStaticVectorizer({ source, corpus, dimension: 0 }),
		)
		expect(extractCode(bad)).toBe('ARGUMENT')
		const badNegZero = await captureProduction(() =>
			buildStaticVectorizer({ source, corpus, dropComponents: -0 }),
		)
		expect(extractCode(badNegZero)).toBe('ARGUMENT')
		const badAlpha = await captureProduction(() =>
			buildStaticVectorizer({ source, corpus, sifAlpha: 0 }),
		)
		expect(extractCode(badAlpha)).toBe('ARGUMENT')
	})
})
