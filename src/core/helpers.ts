import type { ConversationSnapshot, JudgeAnswer, Judgment, Message } from '@orkestrel/agent'
import type { CSVParseResult, ParseOptions } from '@orkestrel/csv'
import type {
	AdapterInterface,
	AdapterOptions,
	AdapterPair,
	AdapterTarget,
	Architecture,
	ArchitectureFamily,
	BackboneInterface,
	ByteSourceInterface,
	Calibration,
	ChatTemplateInterface,
	Digest,
	GGUFFormat,
	GGUFTensor,
	GGUFValue,
	HeadRecord,
	HeadWeights,
	ParameterState,
	SafetensorsFormat,
	SafetensorsTensor,
	SectionEntry,
	SectionFormat,
	SectionInterface,
	SectionOptions,
	SectionTarget,
	TokenizerInterface,
	TokenSpan,
	TrainPlan,
} from '@orkestrel/infer'
import type {
	TemplateDocument,
	TemplateFillValues,
	TemplateTreeInterface,
} from '@orkestrel/template'
import type {
	AdamState,
	AdapterCalibrationOptions,
	AdapterCalibrationResult,
	AdapterCombinationEntry,
	AdapterCombinationOptions,
	AdapterFormat,
	AdapterScaleCandidate,
	AdapterScaleEvaluation,
	BootstrapOptions,
	BootstrapResult,
	ByteSinkInterface,
	ChangeCountOptions,
	ChangeCountResult,
	Checkpoint,
	CheckpointReadOptions,
	CheckpointStoreInterface,
	CheckpointTarget,
	ConversationRow,
	ConversationRowOptions,
	CorpusInput,
	CorpusOverlap,
	CorpusResult,
	CorpusSplit,
	CorrectionCandidate,
	CorrectionOptions,
	CorrectionPrompt,
	CorrectionReason,
	CorrectionResult,
	CorrectionRound,
	DeduplicateDrop,
	DeduplicateOptions,
	DeduplicateResult,
	FeatureMatrix,
	FeatureStandard,
	FinetuneRow,
	FinetunerOptions,
	FinetunerSchedule,
	FinetunerSettings,
	FitJob,
	FitSetup,
	FitterContext,
	FlipCountOptions,
	FlipCountResult,
	FlipWager,
	FlipWagerOptions,
	FoldSplit,
	FormatChangeEntry,
	FormatChangeOptions,
	FormatChangeResult,
	GroundedRecordFault,
	GroundedRecordInput,
	GroundedRecordResult,
	HeadCalibrationOptions,
	HeadCalibrationResult,
	HeadTraceOptions,
	HeadTraceResult,
	HeadTraceToken,
	InitialGGUFOptions,
	JudgmentRowOptions,
	JudgmentRowResult,
	MergeGGUFFormat,
	MergeGGUFOptions,
	MergeSafetensorsOptions,
	MinHashOptions,
	PEFTBundle,
	PEFTConfig,
	PEFTConversionOptions,
	PrecisionFormat,
	PreferenceBiasResult,
	PreferenceComparison,
	PreferenceRow,
	PreferenceScale,
	ProvenanceEntry,
	ProvenanceResult,
	ProvenanceRow,
	RefitHeadOptions,
	RefitHeadResult,
	RefitHeadTrace,
	RewriteReference,
	RewriteRule,
	RewriteRuleOptions,
	RewriteRuleResult,
	RewriteSelection,
	RewriteSettings,
	RowProvenance,
	SafetensorsWriteEntry,
	SealedOverlapMatch,
	SealedOverlapResult,
	SectionReadOptions,
	SectionTraceBlock,
	SectionTraceOptions,
	SectionTraceResult,
	SectionTraceTarget,
	ShortcutFeature,
	ShortcutOptions,
	ShortcutResult,
	ShortcutRow,
	ShortcutSettings,
	ShortcutSplit,
	StaticVectorizerBuildOptions,
	StaticVectorizerBuildResult,
	TensorWeightDiff,
	ThinkCompletionInput,
	TokenizerJSONOptions,
	TrainerCSVOptions,
	TrainerCut,
	TrainerLabel,
	TrainerOptions,
	TrainerRow,
	TrainerSelection,
	TrainerSettings,
	WeightDiffOptions,
	WeightDiffResult,
} from './types.js'
import {
	collectQuestionKeys,
	isConversationSnapshot,
	isJudgeQuestion,
	matchesJSON,
	measureAnswer,
	scanJudgmentTies,
	THINK_CLOSE,
	THINK_OPEN,
} from '@orkestrel/agent'
import {
	attempt,
	canonicalStringify,
	defaultOption,
	describeFaults,
	escapeRegExp,
	groupOption,
	holds,
	isArray,
	isBoolean,
	isBoundedJSONRecord,
	isFiniteNumber,
	isFloat32Array,
	isFunction,
	isNonEmptyString,
	isNumber,
	isObject,
	isRecord,
	isSafeInteger,
	isString,
	isUint8Array,
	optionalGroupOption,
	optionalOption,
	optionFaultToError,
	parseJSON,
	pickDefined,
	requiredOption,
	resolveOptionFields,
	resolveOptions,
	seededRandom,
} from '@orkestrel/contract'
import { createCSVParser, isCSVError, parseCSV } from '@orkestrel/csv'
import {
	Adapter,
	ADAPTER_FORMATS,
	ADAPTER_KEYS,
	ADAPTER_TARGET_SPECS,
	ADAPTER_TARGETS,
	alignOffset,
	ARCHITECTURE_FAMILIES,
	BACKWARD_SEGMENT,
	buildByteTable,
	buildChatMessages,
	buildGGUF,
	buildHeadGGUF,
	checkAdapterBinding,
	checkAdapterOptions,
	checkHeadWeights,
	checkSectionBinding,
	checkSectionOptions,
	checkSignal,
	checkTrainPlan,
	computeElements,
	computeSignature,
	computeTensorBytes,
	createTokenizer,
	digestBytes,
	encodeGGUFBigInts,
	encodeGGUFNumbers,
	encodeGGUFTensor,
	exponentiate,
	findTensorOverlap,
	GGUF_ALIGNMENT,
	GGUF_BLOCKS,
	GGUF_KEYS,
	GGUF_MAGIC,
	GGUF_VERSION,
	interleaveRotary,
	isSectionFormat,
	isSectionTarget,
	isSeed,
	joinBytes,
	InferError,
	listLlamaTensors,
	matchesCount,
	matchesElements,
	matchesTokenBound,
	MemorySource,
	narrowHalf,
	quoteFaultText,
	readAdapter,
	readArchitecture,
	readGGUF,
	readGGUFFile,
	readMetadataInteger,
	readMetadataNumber,
	readMetadataString,
	readMetadataStrings,
	readNamedTensor,
	readSafetensors,
	readSafetensorsEntry,
	readSection,
	renderArchitectureKey,
	renderNumber,
	resolveAlignment,
	roundAway,
	SAFETENSORS_FORMATS,
	SAFETENSORS_HEADER_LIMIT,
	Section,
	SECTION_KEYS,
	SECTION_TARGET_SUFFIXES,
	SECTION_TARGETS,
	SECTION_TENSOR_PATTERN,
	SEED_LIMIT,
	SHA256_PATTERN,
	splitPieces,
	TOKENIZER_PATTERNS,
	UTF8_ENCODER,
	widenHalf,
	widenTensor,
} from '@orkestrel/infer'
import { createNDJSONParser } from '@orkestrel/ndjson'
import {
	compileTemplate,
	evaluateTemplate,
	isTemplateDocument,
	isTemplateError,
} from '@orkestrel/template'
import {
	ADAM_EPSILON,
	ADAM_FIRST,
	ADAM_SECOND,
	ADAPTER_CALIBRATION_SCALES,
	BOOTSTRAP_CONFIDENCE,
	BOOTSTRAP_PERMUTATIONS,
	BOOTSTRAP_RESAMPLES,
	BOOTSTRAP_SEED,
	CALIBRATION_PRIOR,
	CALIBRATION_RATE,
	CALIBRATION_STEPS,
	CHECKPOINT_KEYS,
	CHECKPOINT_TENSOR_PREFIXES,
	CHECKPOINT_TYPE,
	CHECKPOINT_VERSION,
	CORPUS_WINDOWS,
	CORRECTION_SEED,
	DEFAULT_STATIC_VECTORIZER_DIMENSION,
	DEFAULT_STATIC_VECTORIZER_DROP_COMPONENTS,
	DEFAULT_STATIC_VECTORIZER_SIF_ALPHA,
	DEFAULT_STATIC_VECTORIZER_VOCABULARY,
	DEFAULT_STATIC_VECTORIZER_WHITEN_POWER,
	FINETUNER_BATCH,
	FINETUNER_CLIP,
	FINETUNER_DECAY,
	FINETUNER_EPOCHS,
	FINETUNER_EPSILON,
	FINETUNER_FIRST,
	FINETUNER_LIMIT,
	FINETUNER_RATE,
	FINETUNER_SECOND,
	FINETUNER_SEED,
	FINETUNER_WARMUP,
	FIT_MESSAGE,
	FIT_SLOTS,
	FLIP_WAGER_ALPHA,
	FLIP_WAGER_BATCH,
	FLIP_WAGER_RATE,
	STATIC_VECTORIZER_BUILD_HEADER_BYTES,
	STATIC_VECTORIZER_BUILD_MAGIC,
	STATIC_VECTORIZER_BUILD_VERSION,
	FLIP_WAGER_START,
	GROUNDED_RECORD_FLAG,
	GROUNDED_TOLERANCE,
	HEAD_FILE_EXTENSION,
	INITIAL_DEVIATION,
	MERGE_CHUNK_BYTES,
	MERGE_ROW_STRIP,
	MERGE_SOURCE_FORMATS,
	MINHASH_BANDS,
	MINHASH_PERMUTATIONS,
	MINHASH_SEED,
	MINHASH_SHINGLE,
	MINHASH_THRESHOLD,
	OVERLAP_WINDOW,
	PEFT_BASE_LAYERS_PREFIX,
	PEFT_BASE_QWEN35_PREFIX,
	PEFT_LAYERS_PREFIX,
	PEFT_QWEN35_PREFIX,
	PEFT_TARGET_SPECS,
	PEFT_TENSOR_PATTERN,
	PRECISION_FORMATS,
	PREFERENCE_BETA,
	PREFERENCE_FLOOR,
	PREFERENCE_MARGIN,
	PREFERENCE_WEIGHT,
	REWRITE_HEDGES,
	REWRITE_RATIO,
	REWRITE_RULES,
	REWRITE_WINDOW,
	ROW_KEYS,
	SECTION_PATCH_TYPE,
	SECTION_PATCH_VERSION,
	SECTION_SAFETENSORS_SPECS,
	SHORTCUT_CEILING,
	SHORTCUT_NUMBER_TOKEN,
	SHORTCUT_PENALTY,
	SHORTCUT_RATE,
	SHORTCUT_STEPS,
	SHORTCUT_TOP,
	TRAINER_FOLD_FLOOR,
	TRAINER_FOLDS,
	TRAINER_PENALTIES,
	TRAINER_REPEATS,
	TRAINER_SEED,
} from './constants.js'
import { Trainer } from './trainers/Trainer.js'
import {
	isByteSink,
	isCheckpoint,
	isCheckpointId,
	isCheckpointMode,
	isCheckpointTarget,
	isCorpusSplit,
	isCorrectionCandidate,
	isCorrectionPrompt,
	isFinetuneRow,
	isFinetunerSchedule,
	isFlipWager,
	isMergeGGUFFormat,
	isPrecisionFormat,
	isPreferenceComparison,
	isPreferenceLoss,
	isPreferenceRow,
	isProvenanceEntry,
	isRewriteRule,
	isRewriteVerification,
	isRowProvenance,
	isShortcutOptions,
	isShortcutRow,
	isTrainerRow,
} from './validators.js'

/**
 * Resolves a trainer's options into its settings, applying each default and refusing each value it
 * cannot run.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code when the question fails `isJudgeQuestion`, which admits at least
 * two candidate keys, or offers an empty candidate key, the depth is not an integer from 1 to the backbone's layers, a target
 * accompanies a question that is not a noul, the folds are not an integer of at least
 * `TRAINER_FOLD_FLOOR`, the repeats are not a positive integer, the seed is not a safe integer, the
 * penalties are empty or hold a value that is not finite and non-negative, or `threads` is given and
 * is not a function.
 *
 * @param options - The trainer's options
 * @returns The settings
 *
 * @example
 * ```ts
 * resolveTrainerSettings({ backbone, depth: 18, question: { form: 'noul' } }).labels // ['true', 'false']
 * ```
 */
export function resolveTrainerSettings(options: TrainerOptions): TrainerSettings {
	const resolved = resolveOptions(
		options,
		{
			question: requiredOption(isJudgeQuestion),
			backbone: requiredOption(
				(value): value is TrainerOptions['backbone'] =>
					isObject(value) && 'architecture' in value && isRecord(value.architecture),
			),
			depth: requiredOption((value): value is number => isNumber(value) && matchesCount(value, 1)),
			target: optionalOption(isString),
			folds: defaultOption(
				(value): value is number => isNumber(value) && matchesCount(value, TRAINER_FOLD_FLOOR),
				TRAINER_FOLDS,
			),
			repeats: defaultOption(
				(value): value is number => isNumber(value) && matchesCount(value, 1),
				TRAINER_REPEATS,
			),
			seed: defaultOption(isSafeInteger, TRAINER_SEED),
			penalties: defaultOption(
				(value): value is readonly number[] =>
					isArray(value) &&
					value.length > 0 &&
					value.every((penalty) => isFiniteNumber(penalty) && penalty >= 0),
				TRAINER_PENALTIES,
			),
			threads: optionalOption((value): value is NonNullable<TrainerOptions['threads']> =>
				isFunction(value),
			),
		},
		{
			door: 'Trainer',
			refuse: (fault) => {
				if (fault.key === 'question') {
					return new InferError(
						'The trainer question is not a judge question: pass a choice, a score, or a noul as @orkestrel/agent defines them.',
						{ code: 'ARGUMENT' },
					)
				}
				if (fault.key === 'threads') {
					return new InferError(
						'The trainer threads option is a function that creates a thread host, such as () => createNodeThreadHost({ size: 15 }).',
						{ code: 'ARGUMENT' },
					)
				}
				if (fault.reason === 'unknown') {
					return new InferError(
						`The trainer option ${quoteFaultText(fault.key ?? '')} is not recognized.`,
						{
							code: 'ARGUMENT',
							...(fault.key === undefined ? {} : { context: { key: fault.key } }),
						},
					)
				}
				if (fault.key === 'penalties') {
					return new InferError(
						'The trainer penalties are one or more finite, non-negative L2 strengths.',
						{ code: 'ARGUMENT' },
					)
				}
				const pathText = isString(fault.path) ? fault.path : fault.path.join('.')
				return new InferError(
					`The trainer options failed validation at ${pathText || 'options'}.`,
					{
						code: 'ARGUMENT',
					},
				)
			},
			check: (candidate) => {
				const labels = collectQuestionKeys(candidate.question)
				if (labels.some((label) => label.length === 0)) {
					throw new InferError(
						'The trainer question offers an empty candidate key; a head names each label by a non-empty key.',
						{ code: 'ARGUMENT', context: { labels: labels.length } },
					)
				}
				const { layers } = candidate.backbone.architecture
				if (candidate.depth > layers) {
					throw new InferError(
						`The trainer depth is ${candidate.depth}; the backbone embeds at an integer depth from 1 to ${layers}.`,
						{ code: 'ARGUMENT', context: { depth: candidate.depth, layers } },
					)
				}
				if (candidate.target !== undefined && candidate.question.form !== 'noul') {
					throw new InferError(
						`The target ${quoteFaultText(candidate.target)} names the rows a noul's "true" reads, and the question is a ${candidate.question.form}; drop the target and label each row with one of the question's candidate keys.`,
						{ code: 'ARGUMENT', context: { form: candidate.question.form } },
					)
				}
			},
		},
	)
	const labels = collectQuestionKeys(resolved.question)
	return {
		depth: resolved.depth,
		labels: [...labels],
		target: resolved.target,
		folds: resolved.folds,
		repeats: resolved.repeats,
		seed: resolved.seed,
		penalties: [...resolved.penalties],
	}
}

/**
 * Admits a list of training rows, copying each one.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code when the list is empty or an entry fails `isTrainerRow`; the
 * message names the entry's index and its faults.
 *
 * @param rows - The rows to admit
 * @returns Owned copies of the rows
 *
 * @example
 * ```ts
 * admitRows([{ state: 'user: hi', label: 'chatter' }]).length // 1
 * ```
 */
export function admitRows(rows: readonly unknown[]): readonly TrainerRow[] {
	if (rows.length === 0) {
		throw new InferError('The trainer received no rows; pass at least one row of each label.', {
			code: 'ARGUMENT',
		})
	}
	return rows.map((row, index) => {
		if (isTrainerRow(row)) {
			return row.group === undefined
				? { state: row.state, label: row.label }
				: { state: row.state, label: row.label, group: row.group }
		}
		throw new InferError(renderRowRefusal(row, `The row at index ${index}`), {
			code: 'ARGUMENT',
			context: { row: index },
		})
	})
}

/**
 * Renders the refusal of a value that is not a training row, naming each fault.
 *
 * @remarks
 * Each member name the value carries is JSON-encoded and capped, so a malformed row cannot fake or
 * balloon the message.
 *
 * @param value - The refused value
 * @param subject - The words that open the message and locate the value
 * @returns The refusal message
 *
 * @example
 * ```ts
 * renderRowRefusal({ state: 'user: hi' }, 'Record 3')
 * // 'Record 3 lacks "label"; a training row is a JSON object of a string "state", a string "label", and an optional non-empty string "group".'
 * ```
 */
export function renderRowRefusal(value: unknown, subject: string): string {
	const shape =
		'a training row is a JSON object of a string "state", a string "label", and an optional non-empty string "group".'
	if (!isRecord(value)) return `${subject} is not a JSON object; ${shape}`
	const keys = Object.keys(value)
	const missing = ROW_KEYS.filter((key) => !keys.includes(key)).map((key) => quoteFaultText(key))
	const unexpected = keys
		.filter((key) => !ROW_KEYS.includes(key) && key !== 'group')
		.map((key) => quoteFaultText(key))
	const checked = [...ROW_KEYS, ...(keys.includes('group') ? ['group'] : [])]
	const mistyped = checked
		.filter((key) => keys.includes(key))
		.filter((key) => !holds(() => isString(value[key])))
		.map((key) => quoteFaultText(key))
	const emptyGroup =
		keys.includes('group') && holds(() => isString(value['group']) && value['group'].length === 0)
	const extra = unexpected.length > 5 ? ` and ${unexpected.length - 5} more` : ''
	const faults = [
		missing.length > 0 ? `lacks ${missing.join(' and ')}` : '',
		unexpected.length > 0 ? `carries ${unexpected.slice(0, 5).join(', ')}${extra}` : '',
		mistyped.length > 0 ? `holds ${mistyped.join(' and ')} as a value that is not a string` : '',
		emptyGroup ? 'holds "group" as an empty string' : '',
	].filter((fault) => fault.length > 0)
	const found = faults.length > 0 ? faults.join(', ') : 'carries a member a row does not declare'
	return `${subject} ${found}; ${shape}`
}

/**
 * Encodes each row's state with a backbone's tokenizer, refusing a state the backbone cannot embed.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code, naming the row's index, when a state holds more UTF-8 bytes than
 * `limit` tokens can cover (`matchesTokenBound`), which is refused before the state is encoded, or
 * when a state encodes to no token or to more than `limit` tokens.
 *
 * @param rows - The rows
 * @param tokenizer - The backbone's tokenizer
 * @param limit - The most tokens one embedding admits
 * @returns Each row's token ids, in row order
 *
 * @example
 * ```ts
 * encodeStates(rows, backbone.tokenizer, backbone.limit)[0].length // 9
 * ```
 */
export function encodeStates(
	rows: readonly TrainerRow[],
	tokenizer: TokenizerInterface,
	limit: number,
): ReadonlyArray<readonly number[]> {
	return rows.map((row, index) => {
		if (!matchesTokenBound(tokenizer, row.state, limit)) {
			throw new InferError(
				`The row at index ${index} holds more UTF-8 bytes than ${limit} tokens of at most ${tokenizer.span} bytes can cover; the backbone embeds a state of 1 to ${limit} tokens.`,
				{ code: 'ARGUMENT', context: { row: index, limit, span: tokenizer.span } },
			)
		}
		const tokens = tokenizer.encode(row.state)
		if (tokens.length === 0 || tokens.length > limit) {
			throw new InferError(
				`The row at index ${index} encodes to ${tokens.length} tokens; the backbone embeds a state of 1 to ${limit} tokens.`,
				{ code: 'ARGUMENT', context: { row: index, tokens: tokens.length, limit } },
			)
		}
		return tokens
	})
}

/**
 * Infers each row's head label index from its label and the trainer's settings.
 *
 * @remarks
 * Without a target, a row's label is its head label. With one, a row carrying the target reads
 * `true` and every other row reads `false`. Thrown with the `ARGUMENT` code, naming the row's index,
 * when a head label is not one of the question's candidate keys.
 *
 * @param rows - The rows
 * @param settings - The trainer's settings
 * @returns Each row's index into `settings.labels`, in row order
 *
 * @example
 * ```ts
 * inferRowLabels([{ state: 's', label: 'correction' }], { ...settings, target: 'correction' }) // [0]
 * ```
 */
export function inferRowLabels(
	rows: readonly TrainerRow[],
	settings: TrainerSettings,
): readonly number[] {
	const { labels, target } = settings
	return rows.map((row, index) => {
		const label = target === undefined ? row.label : row.label === target ? 'true' : 'false'
		const position = labels.indexOf(label)
		if (position >= 0) return position
		throw new InferError(
			`The row at index ${index} carries the label ${quoteFaultText(row.label)}, which the question does not offer; label each row with one of ${labels.map((name) => quoteFaultText(name)).join(', ')}.`,
			{ code: 'ARGUMENT', context: { row: index } },
		)
	})
}

/**
 * Refuses rows that do not cover a question's labels or that hold a label with fewer rows than
 * folds.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code, naming the label, when no row reads one of the question's labels,
 * or a label's rows number fewer than `settings.folds`, so some fold could not hold one.
 *
 * @param labels - Each row's head label index
 * @param settings - The trainer's settings
 *
 * @example
 * ```ts
 * checkLabels([0, 0, 0, 1, 1], { ...settings, folds: 3 }) // throws: the second label has 2 rows
 * ```
 */
export function checkLabels(labels: readonly number[], settings: TrainerSettings): void {
	const counts = settings.labels.map(
		(_, position) => labels.filter((label) => label === position).length,
	)
	const empty = settings.labels.findIndex((_, position) => counts[position] === 0)
	if (empty >= 0) {
		const label = settings.labels[empty] ?? ''
		throw new InferError(
			`No row reads the question's label ${quoteFaultText(label)}${settings.target === undefined || label !== 'true' ? '' : `, which the rows labelled ${quoteFaultText(settings.target)} read`}; the rows cover a question only when each of its labels has rows.`,
			{ code: 'ARGUMENT', context: { label } },
		)
	}
	const short = settings.labels.findIndex((_, position) => (counts[position] ?? 0) < settings.folds)
	if (short >= 0) {
		const label = settings.labels[short] ?? ''
		const rows = counts[short] ?? 0
		throw new InferError(
			`The label ${quoteFaultText(label)} has ${rows} rows; ${settings.folds} folds need at least ${settings.folds} rows of each label, so pass more rows of it or run fewer folds.`,
			{ code: 'ARGUMENT', context: { label, rows, folds: settings.folds } },
		)
	}
}

/**
 * Infers each row's stratum: the position of its label among the labels in the order they first
 * appear.
 *
 * @param rows - The rows
 * @returns Each row's stratum, in row order
 *
 * @example
 * ```ts
 * inferStrata([{ state: 'a', label: 'b' }, { state: 'c', label: 'a' }, { state: 'd', label: 'b' }]) // [0, 1, 0]
 * ```
 */
export function inferStrata(rows: readonly TrainerRow[]): readonly number[] {
	const order = new Map(
		[...new Set(rows.map((row) => row.label))].map((label, place) => [label, place]),
	)
	return rows.map((row) => order.get(row.label) ?? 0)
}

/**
 * Assigns each row a stratified fold under a seed, keeping rows sharing a group in one fold when
 * groups are supplied.
 *
 * @remarks
 * Without `groups`, or when every entry in `groups` is `undefined`, each stratum's rows take one
 * draw each from one `seededRandom(seed)` stream in stratum order and then row order, sort by it,
 * lay end to end, and take fold `p` modulo `folds`, so each stratum splits across folds with counts
 * differing by at most one. When `groups` carries at least one group identifier, rows sharing a
 * group stay in one fold while groups stratify greedily across strata; ungrouped rows act as
 * singleton groups. Thrown with the `ARGUMENT` code when `groups` length differs from `strata`, a
 * defined group is empty, `folds` is not a positive integer, or fewer than `folds` distinct groups
 * exist.
 *
 * @param strata - Each row's stratum, from 0
 * @param folds - The number of folds
 * @param seed - The seed of the draws
 * @param groups - Optional per-row group identifiers kept together in one fold
 * @returns Each row's fold, in row order
 *
 * @example
 * ```ts
 * assignFolds([0, 0, 0, 1, 1], 5, 7) // the stratum-0 rows take folds 0, 1, 2 and the others 3, 4
 * ```
 */
export function assignFolds(
	strata: readonly number[],
	folds: number,
	seed: number,
	groups?: ReadonlyArray<string | undefined>,
): readonly number[] {
	if (groups !== undefined && groups.length !== strata.length) {
		throw new InferError(
			`The fold assignment received ${groups.length} groups for ${strata.length} rows; pass one group entry per row.`,
			{ code: 'ARGUMENT', context: { groups: groups.length, rows: strata.length } },
		)
	}
	if (groups !== undefined) {
		const blank = groups.findIndex((group) => group !== undefined && group.length === 0)
		if (blank >= 0) {
			throw new InferError(
				`The group at index ${blank} is empty; a row group is a non-empty string or undefined.`,
				{ code: 'ARGUMENT', context: { row: blank } },
			)
		}
	}
	if (groups === undefined || groups.every((group) => group === undefined)) {
		const random = seededRandom(seed)
		const count = strata.reduce((top, stratum) => Math.max(top, stratum + 1), 0)
		const sequence = Array.from({ length: count }, (_, stratum) => stratum).flatMap((stratum) =>
			strata
				.flatMap((value, row) => (value === stratum ? [row] : []))
				.map((row) => ({ row, key: random() }))
				.toSorted((one, two) => one.key - two.key)
				.map((entry) => entry.row),
		)
		const places = new Map(sequence.map((row, place) => [row, place % folds]))
		return strata.map((_, row) => places.get(row) ?? 0)
	}
	if (!matchesCount(folds, 1)) {
		throw new InferError(`The fold count is ${folds}; pass a positive integer.`, {
			code: 'ARGUMENT',
			context: { folds },
		})
	}
	const grouped = Map.groupBy(
		strata.map((_, row) => row),
		(row) => {
			const group = groups[row]
			return group === undefined ? `r:${row}` : `g:${group}`
		},
	)
	const distinct = grouped.size
	if (distinct < folds) {
		throw new InferError(
			`The rows hold ${distinct} distinct groups; ${folds} folds need at least ${folds} distinct groups.`,
			{ code: 'ARGUMENT', context: { groups: distinct, folds } },
		)
	}
	const stratumCount = strata.reduce((top, stratum) => Math.max(top, stratum + 1), 0)
	const stratumTotals = Array.from(
		{ length: stratumCount },
		(_, stratum) => strata.filter((value) => value === stratum).length,
	)
	const random = seededRandom(seed)
	const foldOrder = Array.from({ length: folds }, (_, fold) => ({ fold, key: random() }))
		.toSorted((one, two) => one.key - two.key)
		.map((entry) => entry.fold)
	const entries = [...grouped.values()]
		.map((rows) => {
			const counts = Array.from(
				{ length: stratumCount },
				(_, stratum) => rows.filter((row) => strata[row] === stratum).length,
			)
			const rarest = counts.reduce(
				(low, count, stratum) =>
					count > 0 ? Math.min(low, stratumTotals[stratum] ?? Number.POSITIVE_INFINITY) : low,
				Number.POSITIVE_INFINITY,
			)
			return { rows, counts, rarest, key: random() }
		})
		.toSorted(
			(one, two) =>
				one.rarest - two.rarest || two.rows.length - one.rows.length || one.key - two.key,
		)
	const emptyCounts = Array.from({ length: folds }, () =>
		Array.from({ length: stratumCount }, () => 0),
	)
	const emptyTotals = Array.from({ length: folds }, () => 0)
	const steps: Array<{
		readonly rows: readonly number[]
		readonly fold: number
		readonly counts: ReadonlyArray<readonly number[]>
		readonly totals: readonly number[]
	}> = []
	for (const entry of entries) {
		const prior = steps.at(-1)
		const currentCounts = prior?.counts ?? emptyCounts
		const currentTotals = prior?.totals ?? emptyTotals
		const chosen = foldOrder.reduce(
			(best, fold) => {
				const foldCounts = currentCounts[fold] ?? []
				const delta = entry.counts.reduce((sum, add, stratum) => {
					if (add === 0) return sum
					const target = (stratumTotals[stratum] ?? 1) / folds
					const before = foldCounts[stratum] ?? 0
					return sum + (2 * before * add + add * add) / (target * target)
				}, 0)
				const total = currentTotals[fold] ?? 0
				if (delta < best.delta || (delta === best.delta && total < best.total)) {
					return { fold, delta, total }
				}
				return best
			},
			{ fold: foldOrder[0] ?? 0, delta: Number.POSITIVE_INFINITY, total: Number.POSITIVE_INFINITY },
		).fold
		const nextCounts = currentCounts.map((counts, fold) =>
			fold === chosen
				? counts.map((count, stratum) => count + (entry.counts[stratum] ?? 0))
				: counts,
		)
		const nextTotals = currentTotals.map((total, fold) =>
			fold === chosen ? total + entry.rows.length : total,
		)
		steps.push({ rows: entry.rows, fold: chosen, counts: nextCounts, totals: nextTotals })
	}
	const places = new Map(steps.flatMap((step) => step.rows.map((row) => [row, step.fold] as const)))
	return strata.map((_, row) => places.get(row) ?? 0)
}

/**
 * Refuses a fold assignment that leaves a head label out of some fold or splits a row group across
 * folds.
 *
 * @remarks
 * A label whose rows span several strata or groups can miss a fold even with as many rows as folds.
 * When `groups` is supplied, any defined group appearing in more than one fold is refused. Thrown
 * with the `ARGUMENT` code naming the label and fold, or the leaked group and its folds.
 *
 * @param assignment - Each row's fold
 * @param labels - Each row's head label index
 * @param settings - The trainer's settings
 * @param groups - Optional per-row group identifiers that must not span multiple folds
 *
 * @example
 * ```ts
 * checkFolds([0, 1, 2, 0, 1, 1], [0, 0, 0, 1, 1, 1], { ...settings, folds: 3 }) // throws: label 1 misses fold 2
 * ```
 */
export function checkFolds(
	assignment: readonly number[],
	labels: readonly number[],
	settings: TrainerSettings,
	groups?: ReadonlyArray<string | undefined>,
): void {
	if (groups !== undefined) {
		if (groups.length !== assignment.length) {
			throw new InferError(
				`The fold check received ${groups.length} groups for ${assignment.length} rows; pass one group entry per row.`,
				{ code: 'ARGUMENT', context: { groups: groups.length, rows: assignment.length } },
			)
		}
		const lastFold = new Map(
			groups.flatMap((group, row) =>
				group === undefined ? [] : [[group, assignment[row] ?? -1] as const],
			),
		)
		const leakedRow = groups.findIndex(
			(group, row) => group !== undefined && assignment[row] !== lastFold.get(group),
		)
		if (leakedRow >= 0) {
			const leaked = groups[leakedRow] ?? ''
			const spanned = [
				...new Set(
					groups.flatMap((group, row) => (group === leaked ? [assignment[row] ?? -1] : [])),
				),
			].toSorted((one, two) => one - two)
			throw new InferError(
				`The group ${quoteFaultText(leaked)} spans folds ${spanned.join(' and ')}; every row of one group must stay in one fold.`,
				{ code: 'ARGUMENT', context: { group: leaked, folds: spanned } },
			)
		}
	}
	const gaps = settings.labels.flatMap((label, position) =>
		Array.from({ length: settings.folds }, (_, fold) => fold)
			.filter(
				(fold) => !labels.some((value, row) => value === position && assignment[row] === fold),
			)
			.map((fold) => ({ label, fold })),
	)
	const [gap] = gaps
	if (gap === undefined) return
	throw new InferError(
		`The label ${quoteFaultText(gap.label)} has no row in fold ${gap.fold}, because its rows span categories the folds stratify apart; pass more rows of it or run fewer folds.`,
		{ code: 'ARGUMENT', context: { label: gap.label, fold: gap.fold } },
	)
}

/**
 * Builds the fold splits of an assignment: each fold's rows to score and the other rows to fit.
 *
 * @remarks
 * A `skip` fold takes no part: no split scores it, and no split fits on its rows. The trainer skips
 * the held fold when it chooses the L2 strength inside the rows the head fits on.
 *
 * @param assignment - Each row's fold
 * @param folds - The number of folds
 * @param skip - The fold to leave out, or undefined to keep every fold
 * @returns One split per kept fold, in fold order
 *
 * @example
 * ```ts
 * buildSplits([0, 1, 2, 1], 3, 0) // [{ train: [2], test: [1, 3] }, { train: [1, 3], test: [2] }]
 * ```
 */
export function buildSplits(
	assignment: readonly number[],
	folds: number,
	skip: number | undefined,
): readonly FoldSplit[] {
	return Array.from({ length: folds }, (_, fold) => fold)
		.filter((fold) => fold !== skip)
		.map((fold) => ({
			train: assignment.flatMap((value, row) => (value === fold || value === skip ? [] : [row])),
			test: assignment.flatMap((value, row) => (value === fold ? [row] : [])),
		}))
}

/**
 * Collects the entries of a list at the given indexes, in index order.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code when an index names no entry.
 *
 * @param values - The list
 * @param indexes - The indexes to collect
 * @returns The entries
 *
 * @example
 * ```ts
 * collectRows(['a', 'b', 'c'], [2, 0]) // ['c', 'a']
 * ```
 */
export function collectRows<T>(values: readonly T[], indexes: readonly number[]): readonly T[] {
	return indexes.map((index) => {
		const value = values[index]
		if (value !== undefined) return value
		throw new InferError(`No row sits at index ${index} of ${values.length} rows.`, {
			code: 'ARGUMENT',
			context: { index, rows: values.length },
		})
	})
}

/**
 * Computes per-row class weights inverse to each class's frequency, with a mean of 1 over the rows.
 *
 * @remarks
 * A row's weight is `rows / (classes * count of its class)`; with two classes it is the balanced
 * weighting. Thrown with the `ARGUMENT` code when a class has no row.
 *
 * @param labels - Each row's class
 * @param classes - The number of classes
 * @returns Each row's weight
 *
 * @example
 * ```ts
 * computeClassWeights([0, 0, 0, 1], 2) // Float64Array [0.667, 0.667, 0.667, 2]
 * ```
 */
export function computeClassWeights(labels: readonly number[], classes: number): Float64Array {
	const counts = Array.from(
		{ length: classes },
		(_, label) => labels.filter((value) => value === label).length,
	)
	const empty = counts.findIndex((count) => count === 0)
	if (empty >= 0) {
		throw new InferError(
			`Class ${empty} has no row among ${labels.length}; its inverse-frequency weight is undefined.`,
			{ code: 'ARGUMENT', context: { label: empty } },
		)
	}
	return Float64Array.from(
		labels,
		(label) => labels.length / (classes * (counts[label] ?? Number.NaN)),
	)
}

/**
 * Computes the number of model outputs a head over a label count fits.
 *
 * @remarks
 * A two-label head fits one logistic output, the first label's log-odds, as the probes' binary arm
 * did; any other count fits one softmax output per label.
 *
 * @param classes - The number of labels
 * @returns The number of outputs
 *
 * @example
 * ```ts
 * computeOutputs(2) // 1
 * computeOutputs(7) // 7
 * ```
 */
export function computeOutputs(classes: number): number {
	return classes === 2 ? 1 : classes
}

/**
 * Computes each column's mean and population deviation over feature rows, with a constant column
 * scaled by 1.
 *
 * @remarks
 * Sums each column's terms in row order, dividing each by the row count, as the probes' readout did.
 *
 * @param rows - The feature rows, of one width
 * @returns The standardization
 *
 * @example
 * ```ts
 * computeStandard([Float32Array.of(1, 5), Float32Array.of(3, 5)]) // mean [2, 5], scale [1, 1]
 * ```
 */
export function computeStandard(rows: readonly Float32Array[]): FeatureStandard {
	const count = rows.length
	const columns = rows[0]?.length ?? 0
	const mean = new Float64Array(columns)
	for (let column = 0; column < columns; column += 1) {
		let sum = 0
		for (let row = 0; row < count; row += 1) sum += (rows[row]?.[column] ?? 0) / count
		mean[column] = sum
	}
	const variance = new Float64Array(columns)
	for (let column = 0; column < columns; column += 1) {
		let sum = 0
		for (let row = 0; row < count; row += 1) {
			const gap = (rows[row]?.[column] ?? 0) - (mean[column] ?? 0)
			sum += (gap * gap) / count
		}
		variance[column] = sum
	}
	const scale = Float64Array.from(variance, (value) => {
		const deviation = Math.sqrt(value)
		return deviation > 0 ? deviation : 1
	})
	return { mean, scale }
}

/**
 * Builds the standardized matrix of feature rows, row by row and column by column.
 *
 * @param rows - The feature rows
 * @param standard - The standardization to apply
 * @returns The matrix
 *
 * @example
 * ```ts
 * buildFeatureMatrix([Float32Array.of(1), Float32Array.of(3)], { mean: Float64Array.of(2), scale: Float64Array.of(1) }).values
 * // Float64Array [-1, 1]
 * ```
 */
export function buildFeatureMatrix(
	rows: readonly Float32Array[],
	standard: FeatureStandard,
): FeatureMatrix {
	const count = rows.length
	const columns = standard.mean.length
	const values = new Float64Array(count * columns)
	for (let row = 0; row < count; row += 1) {
		for (let column = 0; column < columns; column += 1) {
			values[row * columns + column] =
				((rows[row]?.[column] ?? 0) - (standard.mean[column] ?? 0)) / (standard.scale[column] ?? 1)
		}
	}
	const transpose = new Float64Array(count * columns)
	for (let column = 0; column < columns; column += 1) {
		for (let row = 0; row < count; row += 1) {
			transpose[column * count + row] = values[row * columns + column] ?? 0
		}
	}
	return { rows: count, columns, values, transpose }
}

/**
 * Computes the logistic function without overflow on either side.
 *
 * @param value - The log-odds
 * @returns The probability
 *
 * @example
 * ```ts
 * computeLogistic(0) // 0.5
 * ```
 */
export function computeLogistic(value: number): number {
	if (value >= 0) return 1 / (1 + Math.exp(-value))
	const exponent = Math.exp(value)
	return exponent / (1 + exponent)
}

/**
 * Computes a model's probabilities over standardized rows.
 *
 * @remarks
 * The model holds, per output, the column weights then the bias. One output is a logistic model, the
 * first label's probability per row; more is a softmax, `outputs` probabilities per row. Each sum
 * starts at the bias and adds the columns in order, as the probes' readout did.
 *
 * @param model - The parameters, `outputs * (columns + 1)` values
 * @param matrix - The standardized rows
 * @param outputs - The number of outputs
 * @returns The probabilities, row by row
 *
 * @example
 * ```ts
 * computeProbabilities(new Float64Array(3), matrix, 1) // 0.5 for every row
 * ```
 */
export function computeProbabilities(
	model: Float64Array,
	matrix: FeatureMatrix,
	outputs: number,
): Float64Array {
	const { rows, columns, values } = matrix
	const stride = columns + 1
	const blocked = rows - (rows % 4)
	const logits = new Float64Array(rows * outputs)
	// Four rows share each weight read, and each row keeps its own sum in column order.
	for (let row = 0; row < blocked; row += 4) {
		for (let output = 0; output < outputs; output += 1) {
			const weight = output * stride
			const bias = model[weight + columns] ?? 0
			const one = row * columns
			const two = one + columns
			const three = two + columns
			const four = three + columns
			let first = bias
			let second = bias
			let third = bias
			let fourth = bias
			for (let column = 0; column < columns; column += 1) {
				const coefficient = model[weight + column] ?? 0
				first += coefficient * (values[one + column] ?? 0)
				second += coefficient * (values[two + column] ?? 0)
				third += coefficient * (values[three + column] ?? 0)
				fourth += coefficient * (values[four + column] ?? 0)
			}
			logits[row * outputs + output] = first
			logits[(row + 1) * outputs + output] = second
			logits[(row + 2) * outputs + output] = third
			logits[(row + 3) * outputs + output] = fourth
		}
	}
	for (let row = blocked; row < rows; row += 1) {
		for (let output = 0; output < outputs; output += 1) {
			let sum = model[output * stride + columns] ?? 0
			for (let column = 0; column < columns; column += 1) {
				sum += (model[output * stride + column] ?? 0) * (values[row * columns + column] ?? 0)
			}
			logits[row * outputs + output] = sum
		}
	}
	const probabilities = new Float64Array(rows * outputs)
	if (outputs === 1) {
		for (let row = 0; row < rows; row += 1) probabilities[row] = computeLogistic(logits[row] ?? 0)
		return probabilities
	}
	for (let row = 0; row < rows; row += 1) {
		let peak = Number.NEGATIVE_INFINITY
		for (let output = 0; output < outputs; output += 1) {
			peak = Math.max(peak, logits[row * outputs + output] ?? 0)
		}
		let mass = 0
		for (let output = 0; output < outputs; output += 1) {
			mass += Math.exp((logits[row * outputs + output] ?? 0) - peak)
		}
		for (let output = 0; output < outputs; output += 1) {
			probabilities[row * outputs + output] =
				Math.exp((logits[row * outputs + output] ?? 0) - peak) / mass
		}
	}
	return probabilities
}

/**
 * Computes each output's weighted error over the rows, output by output.
 *
 * @remarks
 * An error is `(probability - target) * weight / rows`, where the target is 1 when the row's label is
 * the output's label: the gradient of the mean weighted cross-entropy at each output's logit. With one
 * output, its label is label 0.
 *
 * @param probabilities - The probabilities, row by row
 * @param labels - Each row's label index
 * @param weights - Each row's class weight
 * @param outputs - The number of outputs
 * @returns The errors, `outputs` runs of one value per row
 *
 * @example
 * ```ts
 * computeErrors(Float64Array.of(0.5, 0.5), [0, 1], Float64Array.of(1, 1), 1) // Float64Array [-0.25, 0.25]
 * ```
 */
export function computeErrors(
	probabilities: Float64Array,
	labels: readonly number[],
	weights: Float64Array,
	outputs: number,
): Float64Array {
	const rows = labels.length
	const errors = new Float64Array(outputs * rows)
	for (let output = 0; output < outputs; output += 1) {
		for (let row = 0; row < rows; row += 1) {
			const target = labels[row] === output ? 1 : 0
			errors[output * rows + row] =
				(((probabilities[row * outputs + output] ?? 0) - target) * (weights[row] ?? 0)) / rows
		}
	}
	return errors
}

/**
 * Computes the gradient of the mean weighted cross-entropy plus an L2 penalty on every weight but the
 * biases.
 *
 * @remarks
 * Each column's term sums its errors times the column's values in row order, then adds `penalty`
 * times the weight, as the probes' optimizer did.
 *
 * @param errors - The errors, output by output
 * @param matrix - The standardized rows
 * @param outputs - The number of outputs
 * @param model - The parameters the penalty reads
 * @param penalty - The L2 strength
 * @returns The gradient, laid out as the model
 *
 * @example
 * ```ts
 * computeGradient(computeErrors(probabilities, labels, weights, 1), matrix, 1, model, 0.1)
 * ```
 */
export function computeGradient(
	errors: Float64Array,
	matrix: FeatureMatrix,
	outputs: number,
	model: Float64Array,
	penalty: number,
): Float64Array {
	const { rows, columns, transpose } = matrix
	const stride = columns + 1
	const blocked = columns - (columns % 4)
	const gradient = new Float64Array(outputs * stride)
	// Keep columns outside outputs so each step streams transpose once while preserving row-order sums.
	for (let column = 0; column < blocked; column += 4) {
		const one = column * rows
		const two = one + rows
		const three = two + rows
		const four = three + rows
		for (let output = 0; output < outputs; output += 1) {
			const error = output * rows
			const weight = output * stride
			let first = 0
			let second = 0
			let third = 0
			let fourth = 0
			for (let row = 0; row < rows; row += 1) {
				const term = errors[error + row] ?? 0
				first += term * (transpose[one + row] ?? 0)
				second += term * (transpose[two + row] ?? 0)
				third += term * (transpose[three + row] ?? 0)
				fourth += term * (transpose[four + row] ?? 0)
			}
			gradient[weight + column] = first + penalty * (model[weight + column] ?? 0)
			gradient[weight + column + 1] = second + penalty * (model[weight + column + 1] ?? 0)
			gradient[weight + column + 2] = third + penalty * (model[weight + column + 2] ?? 0)
			gradient[weight + column + 3] = fourth + penalty * (model[weight + column + 3] ?? 0)
		}
	}
	for (let column = blocked; column < columns; column += 1) {
		const base = column * rows
		for (let output = 0; output < outputs; output += 1) {
			const error = output * rows
			let sum = 0
			for (let row = 0; row < rows; row += 1) {
				sum += (errors[error + row] ?? 0) * (transpose[base + row] ?? 0)
			}
			gradient[output * stride + column] = sum + penalty * (model[output * stride + column] ?? 0)
		}
	}
	for (let output = 0; output < outputs; output += 1) {
		const error = output * rows
		let bias = 0
		for (let row = 0; row < rows; row += 1) bias += errors[error + row] ?? 0
		gradient[output * stride + columns] = bias
	}
	return gradient
}

/**
 * Takes one Adam step, returning the next parameters and moment estimates.
 *
 * @param state - The parameters and moments before the step
 * @param gradient - The gradient at the parameters
 * @param step - The step's number, from 1
 * @param rate - The learning rate
 * @returns The state after the step
 *
 * @example
 * ```ts
 * stepAdam(state, gradient, 1, 0.01).model
 * ```
 */
export function stepAdam(
	state: AdamState,
	gradient: Float64Array,
	step: number,
	rate: number,
): AdamState {
	const powers = { first: 1, second: 1, base1: ADAM_FIRST.decay, base2: ADAM_SECOND.decay }
	if (Number.isSafeInteger(step) && step >= 0) {
		for (let remaining = step; remaining > 0; remaining = Math.floor(remaining / 2)) {
			if (remaining % 2 === 1) {
				powers.first *= powers.base1
				powers.second *= powers.base2
			}
			powers.base1 *= powers.base1
			powers.base2 *= powers.base2
		}
	} else {
		powers.first = Math.pow(ADAM_FIRST.decay, step)
		powers.second = Math.pow(ADAM_SECOND.decay, step)
	}
	const firstScale = 1 - powers.first
	const secondScale = 1 - powers.second
	const first = new Float64Array(gradient.length)
	const second = new Float64Array(gradient.length)
	const model = new Float64Array(state.model.length)
	for (let index = 0; index < first.length; index += 1) {
		const value = gradient[index] ?? 0
		first[index] = ADAM_FIRST.decay * (state.first[index] ?? 0) + ADAM_FIRST.gain * value
		second[index] =
			ADAM_SECOND.decay * (state.second[index] ?? 0) + ADAM_SECOND.gain * value * value
	}
	for (let index = 0; index < model.length; index += 1) {
		model[index] =
			(state.model[index] ?? 0) -
			(rate * ((first[index] ?? 0) / firstScale)) /
				(Math.sqrt((second[index] ?? 0) / secondScale) + ADAM_EPSILON)
	}
	return { model, first, second }
}

/**
 * Builds a head's weights from a fitted model and its standardization, in single precision.
 *
 * @remarks
 * A softmax model's outputs become the label rows. A logistic model's output becomes the first
 * label's row and bias, and every other label's row and bias are zero, so the head's softmax gives
 * the first label the logistic probability.
 *
 * @param model - The fitted parameters
 * @param standard - The standardization the fit read
 * @param classes - The number of labels
 * @returns The head weights
 *
 * @example
 * ```ts
 * buildHeadWeights(model, standard, 2).matrix.length === 2 * standard.mean.length // true
 * ```
 */
export function buildHeadWeights(
	model: Float64Array,
	standard: FeatureStandard,
	classes: number,
): HeadWeights {
	const columns = standard.mean.length
	const stride = columns + 1
	const zero = computeOutputs(classes) === 1
	return {
		matrix: Float32Array.from({ length: classes * columns }, (_, index) => {
			const label = Math.floor(index / columns)
			return zero && label > 0 ? 0 : (model[label * stride + (index % columns)] ?? 0)
		}),
		bias: Float32Array.from({ length: classes }, (_, label) =>
			zero && label > 0 ? 0 : (model[label * stride + columns] ?? 0),
		),
		mean: Float32Array.from(standard.mean),
		scale: Float32Array.from(standard.scale),
	}
}

/**
 * Refuses a fitter context whose rows a fit cannot read.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code when `classes` is not an integer of at least 2, the context holds no
 * row, the labels do not number one per row, a feature's width differs from the first one's, or a
 * label is not an integer from 0 to `classes - 1`; the message names the row.
 *
 * @param context - The features, the labels, and the label count
 *
 * @example
 * ```ts
 * checkFitterContext({ features: [Float32Array.of(1)], labels: [0, 1], classes: 2 }) // throws: 1 feature, 2 labels
 * ```
 */
export function checkFitterContext(context: FitterContext): void {
	const { features, labels, classes } = context
	if (!matchesCount(classes, 2)) {
		throw new InferError(
			`The fitter context holds ${classes} classes; a head fits an integer of at least 2 labels.`,
			{ code: 'ARGUMENT', context: { classes } },
		)
	}
	if (features.length === 0 || labels.length !== features.length) {
		throw new InferError(
			`The fitter context holds ${features.length} features and ${labels.length} labels; pass at least one row and one label per row.`,
			{ code: 'ARGUMENT', context: { features: features.length, labels: labels.length } },
		)
	}
	const width = features[0]?.length ?? 0
	const uneven = features.findIndex((feature) => feature.length !== width)
	if (uneven >= 0) {
		throw new InferError(
			`The feature at index ${uneven} holds ${features[uneven]?.length ?? 0} values and the first holds ${width}; every feature has one width.`,
			{ code: 'ARGUMENT', context: { row: uneven, width } },
		)
	}
	const stray = labels.findIndex((label) => !matchesCount(label, 0) || label >= classes)
	if (stray >= 0) {
		throw new InferError(
			`The label at index ${stray} is ${labels[stray] ?? Number.NaN}; each label is an integer from 0 to ${classes - 1}.`,
			{ code: 'ARGUMENT', context: { row: stray } },
		)
	}
}

/**
 * Refuses a fit job list that a fitter over rows with these labels cannot run.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code, naming the job's index, when a job's penalty is not finite and
 * non-negative, its rows are not strictly ascending indexes of the labelled rows, or its rows hold no
 * row of some label, so that label's class weight is undefined.
 *
 * @param jobs - The jobs
 * @param labels - Each row's head label index
 * @param classes - The number of head labels
 *
 * @example
 * ```ts
 * checkFitJobs([{ rows: [2, 1], penalty: 0.1 }], [0, 1, 0], 2) // throws: the rows are not ascending
 * ```
 */
export function checkFitJobs(
	jobs: readonly FitJob[],
	labels: ArrayLike<number>,
	classes: number,
): void {
	for (const [index, job] of jobs.entries()) {
		const { rows, penalty } = job
		if (!Number.isFinite(penalty) || penalty < 0) {
			throw new InferError(
				`Fit job ${index} has the penalty ${penalty}; a penalty is a finite, non-negative L2 strength.`,
				{ code: 'ARGUMENT', context: { job: index } },
			)
		}
		const disorder = rows.findIndex(
			(row, place) =>
				!matchesCount(row, 0) || row >= labels.length || row <= (rows[place - 1] ?? -1),
		)
		if (disorder >= 0) {
			throw new InferError(
				`Fit job ${index} lists ${rows[disorder] ?? Number.NaN} at place ${disorder}; a job lists row indexes from 0 to ${labels.length - 1}, strictly ascending.`,
				{ code: 'ARGUMENT', context: { job: index, place: disorder } },
			)
		}
		const missing = Array.from({ length: classes }, (_, label) => label).find(
			(label) => !rows.some((row) => labels[row] === label),
		)
		if (missing !== undefined) {
			throw new InferError(
				`Fit job ${index} fits on no row of label ${missing}; a job holds at least one row of every label, so each class weight is defined.`,
				{ code: 'ARGUMENT', context: { job: index, label: missing } },
			)
		}
	}
}

/**
 * Builds the shared memory a thread fitter hands every worker of `FIT_PROGRAM`, with the context's
 * features and labels copied in.
 *
 * @remarks
 * The control buffer holds one 32-bit slot per `FIT_SLOTS` entry, all 0. The job regions hold
 * `capacity` jobs, and the message region `FIT_MESSAGE` code units. A result takes the fit's column
 * means, its column scales, and its `computeOutputs(classes) * (columns + 1)` parameters. Requires
 * `SharedArrayBuffer`, which a page holds only when `crossOriginIsolated`.
 *
 * @param context - The features, the labels, and the label count
 * @param capacity - The most jobs the regions hold at once
 * @returns The setup record
 *
 * @example
 * ```ts
 * buildFitSetup({ features: [Float32Array.of(1, 2)], labels: [0], classes: 2 }, 64).stride // 7
 * ```
 */
export function buildFitSetup(context: FitterContext, capacity: number): FitSetup {
	const rows = context.features.length
	const columns = context.features[0]?.length ?? 0
	const { classes } = context
	const stride = 2 * columns + computeOutputs(classes) * (columns + 1)
	const features = new SharedArrayBuffer(rows * columns * Float32Array.BYTES_PER_ELEMENT)
	const values = new Float32Array(features)
	for (const [row, feature] of context.features.entries()) values.set(feature, row * columns)
	const labels = new SharedArrayBuffer(rows * Int32Array.BYTES_PER_ELEMENT)
	new Int32Array(labels).set(context.labels)
	return {
		control: new SharedArrayBuffer(Object.keys(FIT_SLOTS).length * Int32Array.BYTES_PER_ELEMENT),
		features,
		labels,
		members: new SharedArrayBuffer(capacity * rows),
		penalties: new SharedArrayBuffer(capacity * Float64Array.BYTES_PER_ELEMENT),
		results: new SharedArrayBuffer(capacity * stride * Float64Array.BYTES_PER_ELEMENT),
		message: new SharedArrayBuffer(FIT_MESSAGE * Uint16Array.BYTES_PER_ELEMENT),
		rows,
		columns,
		classes,
		capacity,
		stride,
	}
}

/**
 * Reads one job's head weights from a thread fitter's result region.
 *
 * @remarks
 * The job's slot holds `setup.stride` doubles: the column means, the column scales, then the model.
 * The weights are built as `buildHeadWeights` builds them, so they copy every value out of the
 * region.
 *
 * @param results - The result region, as doubles
 * @param job - The job's index within its batch
 * @param setup - The setup whose shape the region follows
 * @returns The job's head weights
 *
 * @example
 * ```ts
 * readFitWeights(new Float64Array(setup.results), 0, setup).mean.length === setup.columns // true
 * ```
 */
export function readFitWeights(results: Float64Array, job: number, setup: FitSetup): HeadWeights {
	const { columns, stride } = setup
	const start = job * stride
	return buildHeadWeights(
		results.subarray(start + 2 * columns, start + stride),
		{
			mean: results.subarray(start, start + columns),
			scale: results.subarray(start + columns, start + 2 * columns),
		},
		setup.classes,
	)
}

/**
 * Computes a head's logits over feature rows, before calibration, as `@orkestrel/infer`'s head computes them.
 *
 * @remarks
 * Each feature element is standardized as `(value - mean) / scale` in double precision, and each
 * label's logit starts at its bias and adds its weights times the standardized elements in order.
 *
 * @param weights - The head's weights
 * @param rows - The feature rows
 * @returns The logits, row by row
 *
 * @example
 * ```ts
 * computeHeadLogits(weights, [feature]).length === weights.bias.length // true
 * ```
 */
export function computeHeadLogits(
	weights: HeadWeights,
	rows: readonly Float32Array[],
): Float64Array {
	const { matrix, bias, mean, scale } = weights
	const classes = bias.length
	const width = mean.length
	const logits = new Float64Array(rows.length * classes)
	for (let row = 0; row < rows.length; row += 1) {
		const standard = Array.from(
			rows[row] ?? [],
			(value, column) => (value - (mean[column] ?? 0)) / (scale[column] ?? 1),
		)
		for (let label = 0; label < classes; label += 1) {
			let sum = bias[label] ?? 0
			for (let column = 0; column < width; column += 1) {
				sum += (matrix[label * width + column] ?? 0) * (standard[column] ?? 0)
			}
			logits[row * classes + label] = sum
		}
	}
	return logits
}

/**
 * Computes the calibrated distribution of each row's logits, as `@orkestrel/infer`'s head computes it.
 *
 * @remarks
 * Each logit is divided by the temperature and shifted by its label's bias, and the softmax
 * subtracts the row's peak. If `strict` is `true`, it exponentiates through `@orkestrel/infer`'s `exponentiate`;
 * if `false`, through `Math.exp`.
 *
 * @param logits - The logits, row by row
 * @param classes - The number of labels
 * @param calibration - The temperature and per-label bias
 * @param strict - If `true`, the arithmetic exponential; if `false`, the host's
 * @returns The probabilities, row by row
 *
 * @example
 * ```ts
 * computeDistributions(Float64Array.of(0, 0), 2, { temperature: 1, bias: [0, 0] }, false) // [0.5, 0.5]
 * ```
 */
export function computeDistributions(
	logits: Float64Array,
	classes: number,
	calibration: Calibration,
	strict: boolean,
): Float64Array {
	const rows = Math.floor(logits.length / classes)
	return Float64Array.from(
		Array.from({ length: rows }, (_, row) => {
			const scaled = Array.from(
				logits.subarray(row * classes, (row + 1) * classes),
				(logit, label) => logit / calibration.temperature + (calibration.bias[label] ?? 0),
			)
			const peak = Math.max(...scaled)
			const masses = scaled.map((value) =>
				strict ? exponentiate(value - peak) : Math.exp(value - peak),
			)
			const total = masses.reduce((sum, mass) => sum + mass, 0)
			return masses.map((mass) => mass / total)
		}).flat(),
	)
}

/**
 * Pools the folds' per-row values over a list of rows, each read from the split that scored it.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code when a listed row sits in no split's scored rows.
 *
 * @param splits - The splits, each with its scored rows
 * @param outcomes - Each split's values, `width` per scored row, in split order
 * @param rows - The rows to pool, in output order
 * @param width - The number of values per row
 * @returns The pooled values, row by row
 *
 * @example
 * ```ts
 * poolOutcomes([{ train: [1], test: [0] }, { train: [0], test: [1] }], [Float64Array.of(5), Float64Array.of(6)], [0, 1], 1)
 * // Float64Array [5, 6]
 * ```
 */
export function poolOutcomes(
	splits: readonly FoldSplit[],
	outcomes: readonly Float64Array[],
	rows: readonly number[],
	width: number,
): Float64Array {
	const places = new Map(
		splits.flatMap((split, index) =>
			split.test.map((row, place) => [row, { index, place }] as const),
		),
	)
	return Float64Array.from({ length: rows.length * width }, (_, flat) => {
		const row = rows[Math.floor(flat / width)] ?? -1
		const entry = places.get(row)
		if (entry === undefined) {
			throw new InferError(`Row ${row} sits in no fold's scored rows.`, {
				code: 'ARGUMENT',
				context: { row },
			})
		}
		return outcomes[entry.index]?.[entry.place * width + (flat % width)] ?? Number.NaN
	})
}

/**
 * Extracts one column of row-by-row values.
 *
 * @param values - The values, row by row
 * @param width - The number of values per row
 * @param column - The column to extract
 * @returns The column's values, in row order
 *
 * @example
 * ```ts
 * extractScores(Float64Array.of(1, 2, 3, 4), 2, 1) // [2, 4]
 * ```
 */
export function extractScores(
	values: Float64Array,
	width: number,
	column: number,
): readonly number[] {
	return Array.from(
		{ length: Math.floor(values.length / width) },
		(_, row) => values[row * width + column] ?? Number.NaN,
	)
}

/**
 * Computes the ROC AUC of scores against positive marks: the chance a positive row outranks a
 * negative one, ties counted half.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code when a score is not finite, the lists differ in length, or the
 * marks hold no positive or no negative row.
 *
 * @param scores - Each row's score
 * @param positive - Whether each row is positive
 * @returns The AUC, from 0 to 1
 *
 * @example
 * ```ts
 * computeAUC([0.1, 0.4, 0.35, 0.8], [false, false, true, true]) // 0.75
 * ```
 */
export function computeAUC(scores: readonly number[], positive: readonly boolean[]): number {
	if (scores.length !== positive.length || !scores.every((score) => Number.isFinite(score))) {
		throw new InferError('An AUC reads one finite score per marked row.', {
			code: 'ARGUMENT',
			context: { scores: scores.length, marks: positive.length },
		})
	}
	const order = scores
		.map((_, row) => row)
		.toSorted((one, two) => (scores[one] ?? 0) - (scores[two] ?? 0))
	const ends = order.flatMap((row, place) => {
		const next = order[place + 1]
		return next === undefined || scores[next] !== scores[row] ? [place + 1] : []
	})
	const groups = ends.map((end, index) => {
		const members = order.slice(ends[index - 1] ?? 0, end)
		const positives = members.filter((row) => positive[row] === true).length
		return { positives, negatives: members.length - positives }
	})
	const positives = groups.reduce((total, group) => total + group.positives, 0)
	const negatives = groups.reduce((total, group) => total + group.negatives, 0)
	if (positives === 0 || negatives === 0) {
		throw new InferError(
			`An AUC needs positive and negative rows; these marks hold ${positives} and ${negatives}.`,
			{ code: 'ARGUMENT', context: { positives, negatives } },
		)
	}
	let below = 0
	let area = 0
	for (let index = 0; index < groups.length; index += 1) {
		const group = groups[index] ?? { positives: 0, negatives: 0 }
		area += group.positives * (below + group.negatives / 2)
		below += group.negatives
	}
	return area / (positives * negatives)
}

/**
 * Computes each label's label-against-rest AUC of row-by-row distributions.
 *
 * @param distributions - The probabilities, row by row
 * @param labels - Each row's label index
 * @param classes - The number of labels
 * @returns Each label's AUC, in label order
 *
 * @example
 * ```ts
 * computeLabelAUCs(Float64Array.of(0.9, 0.1, 0.2, 0.8), [0, 1], 2) // [1, 1]
 * ```
 */
export function computeLabelAUCs(
	distributions: Float64Array,
	labels: readonly number[],
	classes: number,
): readonly number[] {
	return Array.from({ length: classes }, (_, label) =>
		computeAUC(
			extractScores(distributions, classes, label),
			labels.map((value) => value === label),
		),
	)
}

/**
 * Computes the share of rows whose most probable label is their own, the first label on a tie.
 *
 * @param distributions - The probabilities, row by row
 * @param labels - Each row's label index
 * @param classes - The number of labels
 * @returns The accuracy, from 0 to 1
 *
 * @example
 * ```ts
 * computeAccuracy(Float64Array.of(0.9, 0.1, 0.6, 0.4), [0, 1], 2) // 0.5
 * ```
 */
export function computeAccuracy(
	distributions: Float64Array,
	labels: readonly number[],
	classes: number,
): number {
	const right = labels.filter((label, row) => {
		const values = Array.from(distributions.subarray(row * classes, (row + 1) * classes))
		const choice = values.reduce(
			(best, value, index) => (value > (values[best] ?? Number.NEGATIVE_INFINITY) ? index : best),
			0,
		)
		return choice === label
	}).length
	return right / labels.length
}

/**
 * Selects the L2 strength with the highest AUC, the stronger penalty on a tie.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code when the readings are empty.
 *
 * @param selection - Each strength's reading
 * @returns The chosen strength
 *
 * @example
 * ```ts
 * selectPenalty([{ penalty: 0.01, auc: 0.9 }, { penalty: 0.1, auc: 0.9 }]) // 0.1
 * ```
 */
export function selectPenalty(selection: readonly TrainerSelection[]): number {
	const [first, ...rest] = selection
	if (first === undefined) {
		throw new InferError('A penalty choice reads at least one strength.', { code: 'ARGUMENT' })
	}
	return rest.reduce(
		(best, entry) =>
			entry.auc > best.auc || (entry.auc === best.auc && entry.penalty > best.penalty)
				? entry
				: best,
		first,
	).penalty
}

/**
 * Builds an operating table: at each distinct score of a positive row, falling, the positive rows
 * and the negative rows that reach it.
 *
 * @remarks
 * Each point catches more positives than the one before, so the table lists every cutoff worth
 * choosing; a caller picks the cutoff its costs favor.
 *
 * @param scores - Each row's score
 * @param positive - Whether each row is positive
 * @returns The table, by falling cutoff
 *
 * @example
 * ```ts
 * buildOperatingTable([0.9, 0.8, 0.7, 0.6, 0.2], [true, false, true, false, false])
 * // [{ cutoff: 0.9, caught: 1, mistaken: 0 }, { cutoff: 0.7, caught: 2, mistaken: 1 }]
 * ```
 */
export function buildOperatingTable(
	scores: readonly number[],
	positive: readonly boolean[],
): readonly TrainerCut[] {
	const cutoffs = [...new Set(scores.filter((_, row) => positive[row] === true))].toSorted(
		(one, two) => two - one,
	)
	return cutoffs.map((cutoff) => ({
		cutoff,
		caught: scores.filter((score, row) => score >= cutoff && positive[row] === true).length,
		mistaken: scores.filter((score, row) => score >= cutoff && positive[row] !== true).length,
	}))
}

/**
 * Computes the gradient of the calibration objective at its parameters.
 *
 * @remarks
 * Parameter 0 is the log temperature, and parameter `k` from 1 is label `k`'s bias; label 0's bias
 * stays 0, because the softmax ignores a shift common to every label. The objective is the mean
 * negative log likelihood of the rows' labels under `softmax(logit / temperature + bias)`, plus
 * `CALIBRATION_PRIOR / (2 * rows)` times the sum of the squared parameters.
 *
 * @param parameters - The log temperature, then each bias after label 0's
 * @param logits - The rows' logits, row by row
 * @param labels - Each row's label index
 * @param classes - The number of labels
 * @param strict - If `true`, uses `@orkestrel/infer`'s arithmetic `exponentiate`; if `false`, uses `Math.exp`
 * @returns The gradient, laid out as the parameters
 *
 * @example
 * ```ts
 * computeCalibrationGradient(new Float64Array(2), Float64Array.of(0, 0), [0], 2) // Float64Array [0, 0.5]
 * ```
 */
export function computeCalibrationGradient(
	parameters: Float64Array,
	logits: Float64Array,
	labels: readonly number[],
	classes: number,
	strict = false,
): Float64Array {
	const rows = labels.length
	const logTemperature = parameters[0] ?? 0
	const temperature = strict ? exponentiate(logTemperature) : Math.exp(logTemperature)
	const scaled = Float64Array.from(logits, (logit, index) => {
		const label = index % classes
		return logit / temperature + (label === 0 ? 0 : (parameters[label] ?? 0))
	})
	const residuals = new Float64Array(rows * classes)
	for (let row = 0; row < rows; row += 1) {
		let peak = Number.NEGATIVE_INFINITY
		for (let label = 0; label < classes; label += 1) {
			peak = Math.max(peak, scaled[row * classes + label] ?? 0)
		}
		let mass = 0
		for (let label = 0; label < classes; label += 1) {
			const shifted = (scaled[row * classes + label] ?? 0) - peak
			mass += strict ? exponentiate(shifted) : Math.exp(shifted)
		}
		for (let label = 0; label < classes; label += 1) {
			const shifted = (scaled[row * classes + label] ?? 0) - peak
			const weight = strict ? exponentiate(shifted) : Math.exp(shifted)
			residuals[row * classes + label] = weight / mass - (labels[row] === label ? 1 : 0)
		}
	}
	return Float64Array.from({ length: classes }, (_, parameter) => {
		const prior = (CALIBRATION_PRIOR * (parameters[parameter] ?? 0)) / rows
		if (parameter === 0) {
			let slope = 0
			for (let index = 0; index < residuals.length; index += 1) {
				slope += (residuals[index] ?? 0) * (-(logits[index] ?? 0) / temperature)
			}
			return slope / rows + prior
		}
		let sum = 0
		for (let row = 0; row < rows; row += 1) sum += residuals[row * classes + parameter] ?? 0
		return sum / rows + prior
	})
}

/**
 * Fits a temperature and per-label biases to rows' logits and labels.
 *
 * @remarks
 * Runs `CALIBRATION_STEPS` Adam steps at `CALIBRATION_RATE` from a temperature of 1 and zero biases
 * on the objective `computeCalibrationGradient` states. The rows are the held rows a head's fit never
 * read. Label 0's bias is 0. When `strict` is `true`, every exponential runs through
 * `@orkestrel/infer`'s `exponentiate` so calibrated head files stay bit-equal across Node and
 * Chromium.
 *
 * @param logits - The rows' logits, row by row
 * @param labels - Each row's label index
 * @param classes - The number of labels
 * @param strict - If `true`, uses `@orkestrel/infer`'s arithmetic `exponentiate`; if `false`, uses `Math.exp`
 * @returns The calibration
 *
 * @example
 * ```ts
 * fitCalibration(heldLogits, heldLabels, 2).temperature // 1.6
 * ```
 */
export function fitCalibration(
	logits: Float64Array,
	labels: readonly number[],
	classes: number,
	strict = false,
): Calibration {
	const initial: AdamState = {
		model: new Float64Array(classes),
		first: new Float64Array(classes),
		second: new Float64Array(classes),
	}
	const fitted = Array.from({ length: CALIBRATION_STEPS }, (_, index) => index + 1).reduce(
		(state, step) =>
			stepAdam(
				state,
				computeCalibrationGradient(state.model, logits, labels, classes, strict),
				step,
				CALIBRATION_RATE,
			),
		initial,
	)
	const logTemperature = fitted.model[0] ?? 0
	return {
		temperature: strict ? exponentiate(logTemperature) : Math.exp(logTemperature),
		bias: Array.from({ length: classes }, (_, label) =>
			label === 0 ? 0 : (fitted.model[label] ?? 0),
		),
	}
}

/**
 * Computes the digest of a list of rows: the SHA-256 of one JSON line per row, `[state, label]`
 * when `group` is absent and `[state, label, group]` when present, joined by line feeds.
 *
 * @remarks
 * The order of the rows is part of the digest, because it fixes the folds. Ungrouped datasets encode
 * identically to `[state, label]`. Rejects as `@orkestrel/infer`'s `digestBytes` states.
 *
 * @param rows - The rows
 * @returns The digest
 *
 * @example
 * ```ts
 * await computeDatasetDigest([{ state: 'user: hi', label: 'chatter' }]) // 64 hexadecimal characters
 * ```
 */
export async function computeDatasetDigest(rows: readonly TrainerRow[]): Promise<Digest> {
	return digestBytes(
		UTF8_ENCODER.encode(
			rows
				.map((row) =>
					row.group === undefined
						? JSON.stringify([row.state, row.label])
						: JSON.stringify([row.state, row.label, row.group]),
				)
				.join('\n'),
		),
	)
}

/**
 * Computes a head file's name: its SHA-256 digest, which `@orkestrel/infer`'s `HeadInterface.digest` reports,
 * followed by `HEAD_FILE_EXTENSION`.
 *
 * @remarks
 * Rejects as `@orkestrel/infer`'s `digestBytes` states.
 *
 * @param bytes - The head file's bytes
 * @returns The name
 *
 * @example
 * ```ts
 * await computeHeadName(result.bytes) // '3f2a…9c.gguf'
 * ```
 */
export async function computeHeadName(bytes: Uint8Array<ArrayBuffer>): Promise<string> {
	return `${await digestBytes(bytes)}${HEAD_FILE_EXTENSION}`
}

/**
 * Streams validated training rows incrementally from UTF-8 NDJSON text chunks through `@orkestrel/ndjson`,
 * validating every record against `isTrainerRow`.
 *
 * @param chunks - The iterable or async iterable of NDJSON text chunks
 * @param signal - Cancels the stream read; rejects with the `ABORT` code
 * @returns An async generator yielding validated `TrainerRow` records in stream order
 *
 * @example
 * ```ts
 * for await (const row of streamTrainerRows(['{"state":"user: hi","label":"chatter"}\n'])) {
 * 	row.label // 'chatter'
 * }
 * ```
 */
export async function* streamTrainerRows(
	chunks: AsyncIterable<string> | Iterable<string>,
	signal?: AbortSignal,
): AsyncGenerator<TrainerRow, void, void> {
	checkSignal(signal, 'The row read')
	if (
		typeof chunks !== 'object' ||
		chunks === null ||
		(!(Symbol.asyncIterator in chunks) && !(Symbol.iterator in chunks))
	) {
		throw new InferError('The row chunks must be an iterable or async iterable of strings.', {
			code: 'ARGUMENT',
		})
	}
	const parser = createNDJSONParser()
	const counts = [0]
	for await (const chunk of chunks) {
		checkSignal(signal, 'The row read')
		for (const record of parser.parse(chunk)) {
			counts[0] = (counts[0] ?? 0) + 1
			const recordIndex = counts[0] ?? 1
			if (!isTrainerRow(record)) {
				throw new InferError(renderRowRefusal(record, `Record ${recordIndex}`), {
					code: 'FORMAT',
					context: { record: recordIndex },
				})
			}
			yield record.group === undefined
				? { state: record.state, label: record.label }
				: { state: record.state, label: record.label, group: record.group }
		}
	}
	checkSignal(signal, 'The row read')
	for (const record of parser.parse('\n')) {
		counts[0] = (counts[0] ?? 0) + 1
		const recordIndex = counts[0] ?? 1
		if (!isTrainerRow(record)) {
			throw new InferError(renderRowRefusal(record, `Record ${recordIndex}`), {
				code: 'FORMAT',
				context: { record: recordIndex },
			})
		}
		yield record.group === undefined
			? { state: record.state, label: record.label }
			: { state: record.state, label: record.label, group: record.group }
	}
}

/**
 * Reads training rows from NDJSON text chunks, each line one row.
 *
 * @remarks
 * Feeds every chunk to a strict `@orkestrel/ndjson` parser, which reassembles a line split across
 * chunks, skips blank lines, and reads a last line that has no line feed. A line that is not a JSON
 * object rejects with the parser's `NDJSONError`. A record that fails `isTrainerRow` rejects with
 * the `FORMAT` code naming its place among the records and its faults. The signal is checked before
 * each chunk; on abort it rejects with the `ABORT` code.
 *
 * @param chunks - The text, in chunks
 * @param signal - Cancels the read
 * @returns The rows, in line order
 *
 * @example
 * ```ts
 * await readTrainerRows(['{"state":"user: hi","label":"chatter"}\n']) // [{ state: 'user: hi', label: 'chatter' }]
 * ```
 */
export async function readTrainerRows(
	chunks: AsyncIterable<string> | Iterable<string>,
	signal?: AbortSignal,
): Promise<readonly TrainerRow[]> {
	const out: TrainerRow[] = []
	for await (const row of streamTrainerRows(chunks, signal)) {
		out.push(row)
	}
	return out
}

/**
 * Validates CSV reader options and emits normalized column settings and `@orkestrel/csv` parse
 * options.
 *
 * @param options - Optional column mapping and field delimiter
 * @returns Normalized column names and `ParseOptions`
 *
 * @example
 * ```ts
 * resolveTrainerCSVOptions({ delimiter: '\t' }).parseOptions.delimiter // '\t'
 * ```
 */
export function resolveTrainerCSVOptions(options?: TrainerCSVOptions): {
	readonly stateColumn: string
	readonly labelColumn: string
	readonly explicitGroup: string | undefined
	readonly hasCustomColumns: boolean
	readonly parseOptions: ParseOptions
} {
	const resolved = resolveOptions(
		options,
		{
			columns: optionalGroupOption({
				state: defaultOption(isNonEmptyString, 'state'),
				label: defaultOption(isNonEmptyString, 'label'),
				group: optionalOption(isNonEmptyString),
			}),
			delimiter: optionalOption(isString),
		},
		{
			door: 'readTrainerCSV',
			refuse: (fault) => {
				if (fault.path[0] === 'columns') {
					if (fault.reason === 'record' && fault.path.length === 1) {
						return new InferError('The CSV columns mapping must be a plain object.', {
							code: 'ARGUMENT',
						})
					}
					if (fault.reason === 'unknown') {
						return new InferError(
							`The CSV columns mapping carries unsupported keys: ${quoteFaultText(fault.key ?? '')}.`,
							{
								code: 'ARGUMENT',
								...(fault.key === undefined ? {} : { context: { keys: [fault.key] } }),
							},
						)
					}
					if (fault.key !== undefined) {
						return new InferError(
							`The CSV ${fault.key} column mapping must be a non-empty string.`,
							{
								code: 'ARGUMENT',
								context: { key: fault.key },
							},
						)
					}
				}
				if (fault.key === 'delimiter') {
					return new InferError('The CSV delimiter must be a single-character string.', {
						code: 'ARGUMENT',
					})
				}
				if (fault.reason === 'unknown') {
					return new InferError(
						`The CSV option ${quoteFaultText(fault.key ?? '')} is not recognized.`,
						{
							code: 'ARGUMENT',
							...(fault.key === undefined ? {} : { context: { key: fault.key } }),
						},
					)
				}
				return new InferError('The CSV options must be a plain object.', { code: 'ARGUMENT' })
			},
			check: (candidate) => {
				const stateCol = candidate.columns?.state ?? 'state'
				const labelCol = candidate.columns?.label ?? 'label'
				const groupCol = candidate.columns?.group
				if (
					stateCol === labelCol ||
					(groupCol !== undefined && (groupCol === stateCol || groupCol === labelCol))
				) {
					throw new InferError(
						'The CSV column mappings for state, label, and group must be distinct.',
						{
							code: 'ARGUMENT',
							context: {
								state: stateCol,
								label: labelCol,
								...pickDefined({ group: groupCol }),
							},
						},
					)
				}
			},
		},
	)
	return {
		stateColumn: resolved.columns?.state ?? 'state',
		labelColumn: resolved.columns?.label ?? 'label',
		explicitGroup: resolved.columns?.group,
		hasCustomColumns: resolved.columns !== undefined,
		parseOptions: {
			header: true,
			blanks: false,
			ragged: 'error',
			strict: true,
			...pickDefined({ delimiter: resolved.delimiter }),
		},
	}
}

/**
 * Streams validated training rows incrementally from UTF-8 CSV text chunks through `@orkestrel/csv`,
 * enforcing the same header, column-mapping, delimiter, and `isTrainerRow` rules as `readTrainerCSV`.
 *
 * @param chunks - The iterable or async iterable of CSV text chunks
 * @param options - Optional column mapping and field delimiter
 * @param signal - Cancels the stream read; rejects with the `ABORT` code
 * @returns An async generator yielding validated `TrainerRow` records in source order
 *
 * @example
 * ```ts
 * for await (const row of streamTrainerCSV(['state,label\n"user: hi",chatter\n'])) {
 * 	row.label // 'chatter'
 * }
 * ```
 */
export async function* streamTrainerCSV(
	chunks: AsyncIterable<string> | Iterable<string>,
	options?: TrainerCSVOptions,
	signal?: AbortSignal,
): AsyncGenerator<TrainerRow, void, void> {
	checkSignal(signal, 'The CSV stream')
	if (
		typeof chunks !== 'object' ||
		chunks === null ||
		(!(Symbol.asyncIterator in chunks) && !(Symbol.iterator in chunks))
	) {
		throw new InferError('The CSV chunks must be an iterable or async iterable of strings.', {
			code: 'ARGUMENT',
		})
	}
	const settings = resolveTrainerCSVOptions(options)
	const parserOutcome = attempt(() => createCSVParser(settings.parseOptions))
	if (!parserOutcome.success) {
		const caught = parserOutcome.error
		if (isCSVError(caught)) {
			throw new InferError(caught.message, {
				code: caught.code === 'INVALID_OPTION' ? 'ARGUMENT' : 'FORMAT',
				cause: caught,
				context: {
					code: caught.code,
					...pickDefined({ line: caught.line, column: caught.column }),
				},
			})
		}
		throw parserOutcome.error
	}
	const parser = parserOutcome.value
	const state: {
		columns?: {
			readonly stateColumn: string
			readonly labelColumn: string
			readonly groupColumn: string | undefined
		}
	} = {}
	const counts = [0]
	for await (const chunk of chunks) {
		checkSignal(signal, 'The CSV stream')
		const parsedOutcome = attempt(() => parser.parse(chunk))
		if (!parsedOutcome.success) {
			const caught = parsedOutcome.error
			if (isCSVError(caught)) {
				throw new InferError(caught.message, {
					code: caught.code === 'INVALID_OPTION' ? 'ARGUMENT' : 'FORMAT',
					cause: caught,
					context: {
						code: caught.code,
						...pickDefined({ line: caught.line, column: caught.column }),
					},
				})
			}
			throw parsedOutcome.error
		}
		if (state.columns === undefined && parser.columns.length > 0) {
			const requiredColumns =
				settings.explicitGroup === undefined
					? [settings.stateColumn, settings.labelColumn]
					: [settings.stateColumn, settings.labelColumn, settings.explicitGroup]
			const missingColumns = requiredColumns.filter((column) => !parser.columns.includes(column))
			if (missingColumns.length > 0) {
				throw new InferError(
					`The CSV header lacks required column ${missingColumns.map(quoteFaultText).join(', ')}.`,
					{ code: 'FORMAT', context: { missing: missingColumns } },
				)
			}
			const groupColumn =
				settings.explicitGroup ??
				(settings.stateColumn !== 'group' &&
				settings.labelColumn !== 'group' &&
				parser.columns.includes('group')
					? 'group'
					: undefined)
			if (!settings.hasCustomColumns) {
				const admitted =
					groupColumn === undefined
						? [settings.stateColumn, settings.labelColumn]
						: [settings.stateColumn, settings.labelColumn, groupColumn]
				const unexpected = parser.columns.filter((column) => !admitted.includes(column))
				if (unexpected.length > 0) {
					throw new InferError(
						`The CSV header carries unsupported column ${unexpected.map(quoteFaultText).join(', ')}.`,
						{ code: 'FORMAT', context: { columns: unexpected } },
					)
				}
			}
			state.columns = {
				stateColumn: settings.stateColumn,
				labelColumn: settings.labelColumn,
				groupColumn,
			}
		}
		if (state.columns !== undefined) {
			for (const record of parsedOutcome.value) {
				counts[0] = (counts[0] ?? 0) + 1
				const rowNumber = counts[0] ?? 1
				const stateValue = record[state.columns.stateColumn]
				const labelValue = record[state.columns.labelColumn]
				const groupValue =
					state.columns.groupColumn === undefined ? undefined : record[state.columns.groupColumn]
				const candidate =
					state.columns.groupColumn === undefined || groupValue === ''
						? { state: stateValue, label: labelValue }
						: { state: stateValue, label: labelValue, group: groupValue }
				if (!isTrainerRow(candidate)) {
					throw new InferError(renderRowRefusal(candidate, `Row ${rowNumber}`), {
						code: 'FORMAT',
						context: { row: rowNumber },
					})
				}
				yield candidate.group === undefined
					? { state: candidate.state, label: candidate.label }
					: { state: candidate.state, label: candidate.label, group: candidate.group }
			}
		}
	}
	checkSignal(signal, 'The CSV stream')
	const flushedOutcome = attempt(() => parser.flush())
	if (!flushedOutcome.success) {
		const caught = flushedOutcome.error
		if (isCSVError(caught)) {
			throw new InferError(caught.message, {
				code: caught.code === 'INVALID_OPTION' ? 'ARGUMENT' : 'FORMAT',
				cause: caught,
				context: {
					code: caught.code,
					...pickDefined({ line: caught.line, column: caught.column }),
				},
			})
		}
		throw flushedOutcome.error
	}
	if (state.columns === undefined && parser.columns.length > 0) {
		const requiredColumns =
			settings.explicitGroup === undefined
				? [settings.stateColumn, settings.labelColumn]
				: [settings.stateColumn, settings.labelColumn, settings.explicitGroup]
		const missingColumns = requiredColumns.filter((column) => !parser.columns.includes(column))
		if (missingColumns.length > 0) {
			throw new InferError(
				`The CSV header lacks required column ${missingColumns.map(quoteFaultText).join(', ')}.`,
				{ code: 'FORMAT', context: { missing: missingColumns } },
			)
		}
		const groupColumn =
			settings.explicitGroup ??
			(settings.stateColumn !== 'group' &&
			settings.labelColumn !== 'group' &&
			parser.columns.includes('group')
				? 'group'
				: undefined)
		if (!settings.hasCustomColumns) {
			const admitted =
				groupColumn === undefined
					? [settings.stateColumn, settings.labelColumn]
					: [settings.stateColumn, settings.labelColumn, groupColumn]
			const unexpected = parser.columns.filter((column) => !admitted.includes(column))
			if (unexpected.length > 0) {
				throw new InferError(
					`The CSV header carries unsupported column ${unexpected.map(quoteFaultText).join(', ')}.`,
					{ code: 'FORMAT', context: { columns: unexpected } },
				)
			}
		}
		state.columns = {
			stateColumn: settings.stateColumn,
			labelColumn: settings.labelColumn,
			groupColumn,
		}
	}
	if (state.columns !== undefined) {
		for (const record of flushedOutcome.value) {
			counts[0] = (counts[0] ?? 0) + 1
			const rowNumber = counts[0] ?? 1
			const stateValue = record[state.columns.stateColumn]
			const labelValue = record[state.columns.labelColumn]
			const groupValue =
				state.columns.groupColumn === undefined ? undefined : record[state.columns.groupColumn]
			const candidate =
				state.columns.groupColumn === undefined || groupValue === ''
					? { state: stateValue, label: labelValue }
					: { state: stateValue, label: labelValue, group: groupValue }
			if (!isTrainerRow(candidate)) {
				throw new InferError(renderRowRefusal(candidate, `Row ${rowNumber}`), {
					code: 'FORMAT',
					context: { row: rowNumber },
				})
			}
			yield candidate.group === undefined
				? { state: candidate.state, label: candidate.label }
				: { state: candidate.state, label: candidate.label, group: candidate.group }
		}
	}
}

/**
 * Reads training rows from CSV text through `@orkestrel/csv`, validating every row against
 * `isTrainerRow`.
 *
 * @remarks
 * Parses with `header: true`, `blanks: false`, `ragged: 'error'`, and `strict: true`, admitting
 * `(state, label)` or `(state, label, group)` headers by default, or custom header mappings through
 * `options.columns`. An empty `group` cell omits `group` on that row so mixed grouped and ungrouped
 * CSVs produce valid `TrainerRow` values. Throws `InferError` with code `ARGUMENT` for invalid
 * arguments, column mappings, or delimiters, and code `FORMAT` for malformed CSV syntax, missing
 * required headers, unexpected default columns, or rows failing `isTrainerRow`.
 *
 * @param text - The UTF-8 CSV text (leading BOM optional)
 * @param options - Optional column mapping and field delimiter
 * @returns The validated rows, in source order
 *
 * @example
 * ```ts
 * readTrainerCSV('state,label\n"user: hi",chatter\n') // [{ state: 'user: hi', label: 'chatter' }]
 * ```
 */
export function readTrainerCSV(text: string, options?: TrainerCSVOptions): readonly TrainerRow[] {
	if (!isString(text)) {
		throw new InferError('The CSV input must be a string.', { code: 'ARGUMENT' })
	}
	const settings = resolveTrainerCSVOptions(options)
	const parsedOutcome = attempt<CSVParseResult>(() => parseCSV(text, settings.parseOptions))
	if (!parsedOutcome.success) {
		const caught = parsedOutcome.error
		if (isCSVError(caught)) {
			throw new InferError(caught.message, {
				code: caught.code === 'INVALID_OPTION' ? 'ARGUMENT' : 'FORMAT',
				cause: caught,
				context: {
					code: caught.code,
					...pickDefined({ line: caught.line, column: caught.column }),
				},
			})
		}
		throw parsedOutcome.error
	}
	const { columns, rows } = parsedOutcome.value.table
	if (columns.length === 0 && rows.length === 0) return []
	const requiredColumns =
		settings.explicitGroup === undefined
			? [settings.stateColumn, settings.labelColumn]
			: [settings.stateColumn, settings.labelColumn, settings.explicitGroup]
	const missingColumns = requiredColumns.filter((column) => !columns.includes(column))
	if (missingColumns.length > 0) {
		throw new InferError(
			`The CSV header lacks required column ${missingColumns.map(quoteFaultText).join(', ')}.`,
			{ code: 'FORMAT', context: { missing: missingColumns } },
		)
	}
	const groupColumn =
		settings.explicitGroup ??
		(settings.stateColumn !== 'group' &&
		settings.labelColumn !== 'group' &&
		columns.includes('group')
			? 'group'
			: undefined)
	if (!settings.hasCustomColumns) {
		const admitted =
			groupColumn === undefined
				? [settings.stateColumn, settings.labelColumn]
				: [settings.stateColumn, settings.labelColumn, groupColumn]
		const unexpected = columns.filter((column) => !admitted.includes(column))
		if (unexpected.length > 0) {
			throw new InferError(
				`The CSV header carries unsupported column ${unexpected.map(quoteFaultText).join(', ')}.`,
				{ code: 'FORMAT', context: { columns: unexpected } },
			)
		}
	}
	return rows.map((record, index) => {
		const stateValue = record[settings.stateColumn]
		const labelValue = record[settings.labelColumn]
		const groupValue = groupColumn === undefined ? undefined : record[groupColumn]
		const candidate =
			groupColumn === undefined || groupValue === ''
				? { state: stateValue, label: labelValue }
				: { state: stateValue, label: labelValue, group: groupValue }
		if (isTrainerRow(candidate)) {
			return candidate.group === undefined
				? { state: candidate.state, label: candidate.label }
				: { state: candidate.state, label: candidate.label, group: candidate.group }
		}
		throw new InferError(renderRowRefusal(candidate, `Row ${index + 1}`), {
			code: 'FORMAT',
			context: { row: index + 1 },
		})
	})
}

/**
 * Infers the training label a judge answer reads: the one candidate that holds the greatest
 * probability, as the `measureAnswer` function of `@orkestrel/agent` names its winner.
 *
 * @remarks
 * A choice reads its option name, a score its level index as text, and a noul `'true'` or `'false'`,
 * the candidate keys `collectQuestionKeys` lists. When more than one candidate holds the greatest
 * probability, such as a noul of exactly 0.5, or no candidate holds it, as with a `NaN`, it returns
 * `undefined` rather than the first candidate, because a stored choice keeps the key order its store
 * returned. Thrown as a `JudgeError` with the `PROTOCOL` code, by `measureAnswer`, when a choice or
 * score holds fewer than 2 candidates.
 *
 * @param answer - The answer whose distribution is read
 * @returns The label, or undefined when no single candidate holds the greatest probability
 *
 * @example
 * ```ts
 * inferAnswerLabel({ form: 'choice', probabilities: { refund: 0.7, chatter: 0.2, fact: 0.1 } }) // 'refund'
 * inferAnswerLabel({ form: 'score', probabilities: [0.1, 0.6, 0.3] }) // '1'
 * inferAnswerLabel({ form: 'noul', noul: 0.5 }) // undefined
 * ```
 */
export function inferAnswerLabel(answer: JudgeAnswer): string | undefined {
	const candidates =
		answer.form === 'noul' ? [answer.noul, 1 - answer.noul] : Object.values(answer.probabilities)
	const peak = Math.max(...candidates)
	if (candidates.filter((value) => value === peak).length !== 1) return undefined
	return measureAnswer(answer).winner
}

/**
 * Collects training rows from recorded judgments of one question, so a head trains on what a
 * conversation's judge recorded and on the corrections recorded beside it.
 *
 * @remarks
 * Keeps each record whose question equals `options.question` as a JSON value, through the
 * `matchesJSON` function of `@orkestrel/agent`, and that `options.filter` keeps. A kept record with
 * an answer becomes the row `{ state, label }`: its rendered `state`, the text the judge read, and
 * the label `inferAnswerLabel` reads. A kept record with no answer is counted in `refusals`, and one whose
 * answer names no single candidate in `ties`; neither becomes a row. Pass a snapshot's
 * `judgments ?? []`, or the `judgments()` list of a conversation's store. Thrown with the `ARGUMENT`
 * code when the question fails `isJudgeQuestion` or the filter is given and is not a function, and,
 * naming the record's index and id, when a kept answer fails `scanJudgmentTies` against the question,
 * such as an answer of another form.
 *
 * @param judgments - The recorded judgments, in the order the rows take
 * @param options - The question and the filter
 * @returns The rows, the refusal count, and the tie count
 *
 * @example
 * ```ts
 * const { rows, refusals } = collectJudgmentRows(conversation.judgments.judgments(), { question: refund })
 * rows[0] // { state: 'user: refund me', label: 'true' }
 * ```
 */
export function collectJudgmentRows(
	judgments: readonly Judgment[],
	options: JudgmentRowOptions,
): JudgmentRowResult {
	const { question, filter } = options
	if (!isJudgeQuestion(question)) {
		throw new InferError(
			'The judgment question is not a judge question: pass the choice, score, or noul the records answer, as @orkestrel/agent defines them.',
			{ code: 'ARGUMENT' },
		)
	}
	if (filter !== undefined && typeof filter !== 'function') {
		throw new InferError(
			"The judgment filter is a function that keeps a record when it returns true, such as (judgment) => judgment.model === 'reviewer'.",
			{ code: 'ARGUMENT' },
		)
	}
	const kept = judgments.flatMap((judgment, index) =>
		matchesJSON(judgment.question, question) && (filter === undefined || filter(judgment) === true)
			? [{ index, id: judgment.id, answer: judgment.answer, state: judgment.state }]
			: [],
	)
	const readings = kept.flatMap(({ index, id, answer, state }) => {
		if (answer === undefined) return []
		const faults = scanJudgmentTies(question, answer)
		if (faults.length > 0) {
			throw new InferError(
				`The judgment at index ${index}, ${quoteFaultText(id)}, holds an answer that does not fit its ${question.form} question (${describeFaults(faults)}); an answer holds the question's form, a probability in [0, 1] for each candidate, a choice's criteria keys, and a score's levels.`,
				{ code: 'ARGUMENT', context: { judgment: index, faults } },
			)
		}
		return [{ state, label: inferAnswerLabel(answer) }]
	})
	const rows = readings.flatMap(({ state, label }) =>
		label === undefined ? [] : [{ state, label }],
	)
	return { rows, refusals: kept.length - readings.length, ties: readings.length - rows.length }
}

/**
 * Traces a mean-pooled decision head across every causal prefix of a state, reconstructing each
 * token's normalized vector in double precision and projecting its additive share onto each label's
 * logit.
 *
 * @remarks
 * Tokenizes `state`, checks `1 <= tokens.length <= backbone.limit`, reads all causal prefix
 * embeddings in one `O(L)` forward through `backbone.prefixes(tokens, { depth: record.depth, signal })`
 * when available (falling back to per-prefix `backbone.embed` on custom backbones that omit
 * `prefixes`), reconstructs `u_0 = e_1` and `u_t = (t + 1) * e_{t + 1} - t * e_t` in `Float64`, and
 * projects each token's share
 * `s_{t,k} = (1 / L) * sum_c (matrix[k * D + c] / scale[c]) * (u_t[c] - mean[c])`. For every label
 * `k`, `weights.bias[k] + sum_t s_{t,k}` equals `logits[k]`, and `probabilities` matches
 * `Head.predict(embedding)`. Rejects with the `BINDING` code when `record.base` differs from
 * `backbone.digest`, the `ABORT` code when `signal` aborts, and the `ARGUMENT` code for invalid
 * depth, pooling, weight shapes, calibration, or token count.
 *
 * @param options - The backbone, head record, head weights, state text, and optional abort signal
 * @returns Each token's attribution, the full embedding, the logits, and calibrated probabilities
 *
 * @example
 * ```ts
 * const trace = await traceHead({ backbone, record, weights, state: 'user: refund me' })
 * trace.tokens.length // 15
 * ```
 */
export async function traceHead(options: HeadTraceOptions): Promise<HeadTraceResult> {
	const { backbone, record, weights, state, signal } = options
	checkSignal(signal, 'The head trace')
	if (record.base !== backbone.digest) {
		throw new InferError(
			`The head binds base ${quoteFaultText(record.base)}, not backbone ${quoteFaultText(backbone.digest)}.`,
			{ code: 'BINDING', context: { expected: record.base, actual: backbone.digest } },
		)
	}
	if (record.pooling !== 'mean') {
		throw new InferError(
			`The head pooling is ${quoteFaultText(record.pooling)}; tracing requires mean pooling.`,
			{ code: 'ARGUMENT', context: { pooling: record.pooling } },
		)
	}
	const { dimension, layers } = backbone.architecture
	if (!matchesCount(record.depth, 1) || record.depth > layers) {
		throw new InferError(
			`The head depth is ${record.depth}; the backbone embeds at an integer depth from 1 to ${layers}.`,
			{ code: 'ARGUMENT', context: { depth: record.depth, layers } },
		)
	}
	const classes = record.labels.length
	if (classes < 2) {
		throw new InferError(`The head lists ${classes} labels; a head distributes over at least 2.`, {
			code: 'ARGUMENT',
			context: { labels: classes },
		})
	}
	checkHeadWeights(weights, classes)
	const { matrix, mean, scale } = weights
	if (mean.length !== dimension) {
		throw new InferError(
			`The head weights have width ${mean.length}; the backbone embeds width ${dimension}.`,
			{ code: 'ARGUMENT', context: { classes, dimension, width: mean.length } },
		)
	}
	if (
		!Number.isFinite(record.calibration.temperature) ||
		record.calibration.temperature <= 0 ||
		record.calibration.bias.length !== classes ||
		!record.calibration.bias.every(Number.isFinite)
	) {
		throw new InferError(
			`The head calibration requires a positive finite temperature and ${classes} finite label biases.`,
			{ code: 'ARGUMENT', context: { classes } },
		)
	}
	if (!matchesTokenBound(backbone.tokenizer, state, backbone.limit)) {
		throw new InferError(
			`The state holds more UTF-8 bytes than ${backbone.limit} tokens of at most ${backbone.tokenizer.span} bytes can cover; the backbone embeds a state of 1 to ${backbone.limit} tokens.`,
			{ code: 'ARGUMENT', context: { limit: backbone.limit, span: backbone.tokenizer.span } },
		)
	}
	const tokenIds = backbone.tokenizer.encode(state)
	const length = tokenIds.length
	if (length === 0 || length > backbone.limit) {
		throw new InferError(
			`The state encodes to ${length} tokens; the backbone embeds a state of 1 to ${backbone.limit} tokens.`,
			{ code: 'ARGUMENT', context: { tokens: length, limit: backbone.limit } },
		)
	}
	const prefixes: Float32Array[] = []
	if (typeof backbone.prefixes === 'function') {
		checkSignal(signal, 'The head trace')
		const packed = await backbone.prefixes(Uint32Array.from(tokenIds), {
			depth: record.depth,
			...(signal === undefined ? {} : { signal }),
		})
		const expected = length * dimension
		if (packed.length !== expected) {
			throw new InferError(
				`The backbone prefixes returned ${packed.length} feature values for ${length} tokens; expected ${expected}.`,
				{ code: 'ARGUMENT', context: { tokens: length, dimension, actual: packed.length } },
			)
		}
		for (let position = 0; position < length; position += 1) {
			prefixes.push(packed.subarray(position * dimension, (position + 1) * dimension))
		}
	} else {
		for (let end = 1; end <= length; end += 1) {
			checkSignal(signal, 'The head trace')
			const prefix = await backbone.embed(tokenIds.slice(0, end), record.depth, signal)
			if (prefix.length !== dimension) {
				throw new InferError(
					`The backbone returned ${prefix.length} feature values for prefix length ${end}; expected ${dimension}.`,
					{ code: 'ARGUMENT', context: { prefix: end, dimension, actual: prefix.length } },
				)
			}
			prefixes.push(prefix)
		}
	}
	const tokens: readonly HeadTraceToken[] = tokenIds.map((token, position) => {
		const current = prefixes[position] ?? new Float32Array(dimension)
		const previous = position > 0 ? prefixes[position - 1] : undefined
		const vector = new Float64Array(dimension)
		for (let column = 0; column < dimension; column += 1) {
			vector[column] =
				position === 0
					? (current[column] ?? 0)
					: (position + 1) * (current[column] ?? 0) - position * (previous?.[column] ?? 0)
		}
		const shares = new Float64Array(classes)
		for (let label = 0; label < classes; label += 1) {
			let sum = 0
			for (let column = 0; column < dimension; column += 1) {
				sum +=
					((matrix[label * dimension + column] ?? 0) / (scale[column] ?? 1)) *
					((vector[column] ?? 0) - (mean[column] ?? 0))
			}
			shares[label] = sum / length
		}
		return { token, text: backbone.tokenizer.decode([token]), vector, shares }
	})
	const embedding = Float32Array.from(prefixes[length - 1] ?? new Float32Array(dimension))
	const logits = computeHeadLogits(weights, [embedding])
	const probabilities = Array.from(
		computeDistributions(logits, classes, record.calibration, backbone.strict),
	)
	return { labels: [...record.labels], tokens, embedding, logits, probabilities }
}

/**
 * Counts labelled prediction flips between baseline and candidate outputs and computes the 95%
 * one-sided upper bound on the negative flip rate.
 *
 * @remarks
 * Partitions every index into `kept` (right to right), `negative` (right to wrong), `positive`
 * (wrong to right), and `wrong` (wrong to wrong), and records every index where `before` differs
 * from `after` in `changed`. When `negative` is 0, `bound` uses the rule of three
 * (`Math.min(1, 3 / total)`); when `negative` is positive, `bound` uses the 95% one-sided Wilson
 * score upper bound (`z = 1.6448536269514722`). Thrown with the `ARGUMENT` code when `expected` is
 * empty or the three lists differ in length.
 *
 * @typeParam T - The label value type compared with strict equality
 * @param options - The expected labels, baseline predictions, and candidate predictions
 * @returns The partition counts, negative flip rate, 95% upper bound, and exact row indexes
 *
 * @example
 * ```ts
 * countFlips({ expected: ['a', 'b'], before: ['a', 'a'], after: ['a', 'b'] }).positive // 1
 * ```
 */
export function countFlips<T = string>(options: FlipCountOptions<T>): FlipCountResult {
	const { expected, before, after } = options
	const total = expected.length
	if (total === 0 || before.length !== total || after.length !== total) {
		throw new InferError(
			`The flip comparison received ${total} expected, ${before.length} baseline, and ${after.length} candidate entries; pass three non-empty arrays of one length.`,
			{
				code: 'ARGUMENT',
				context: { expected: total, before: before.length, after: after.length },
			},
		)
	}
	const kept = expected.flatMap((value, index) =>
		before[index] === value && after[index] === value ? [index] : [],
	)
	const negative = expected.flatMap((value, index) =>
		before[index] === value && after[index] !== value ? [index] : [],
	)
	const positive = expected.flatMap((value, index) =>
		before[index] !== value && after[index] === value ? [index] : [],
	)
	const wrong = expected.flatMap((value, index) =>
		before[index] !== value && after[index] !== value ? [index] : [],
	)
	const changed = before.flatMap((value, index) => (value === after[index] ? [] : [index]))
	const rate = negative.length / total
	const z = 1.6448536269514722
	const z2 = z * z
	const bound =
		negative.length === 0
			? Math.min(1, 3 / total)
			: Math.min(
					1,
					(rate +
						z2 / (2 * total) +
						z * Math.sqrt((rate * (1 - rate)) / total + z2 / (4 * total * total))) /
						(1 + z2 / total),
				)
	return {
		total,
		kept: kept.length,
		negative: negative.length,
		positive: positive.length,
		wrong: wrong.length,
		changed: changed.length,
		rate,
		bound,
		indexes: { kept, negative, positive, wrong, changed },
	}
}

/**
 * Counts label-free decision shifts between baseline and candidate outputs and lists each shifted
 * row index, optionally recording the compared precision formats (`'BF16'`, `'Q8_0'`, `'Q4_K_M'`).
 *
 * @remarks
 * Intended for comparing full and compressed model decisions without requiring ground-truth labels.
 * Thrown with the `ARGUMENT` code when `before` is empty, differs in length from `after`, or
 * `formats` carries an unsupported precision format.
 *
 * @typeParam T - The decision value type compared with strict equality
 * @param options - The baseline and candidate predictions and optional precision formats
 * @returns The total, unchanged, and changed counts, the change rate, shifted row indexes, and optional formats
 *
 * @example
 * ```ts
 * countChanges({ before: ['admit', 'refuse'], after: ['admit', 'admit'] }).indexes // [1]
 * ```
 */
export function countChanges<T = string>(options: ChangeCountOptions<T>): ChangeCountResult {
	const { before, after, formats } = options
	const total = before.length
	if (total === 0 || after.length !== total) {
		throw new InferError(
			`The change comparison received ${total} baseline and ${after.length} candidate entries; pass two non-empty arrays of one length.`,
			{ code: 'ARGUMENT', context: { before: total, after: after.length } },
		)
	}
	if (formats !== undefined) {
		if (
			!isRecord(formats) ||
			!isPrecisionFormat(formats.before) ||
			!isPrecisionFormat(formats.after)
		) {
			throw new InferError(
				'The change comparison formats must name "BF16", "Q8_0", or "Q4_K_M" for both before and after.',
				{ code: 'ARGUMENT' },
			)
		}
	}
	const indexes = before.flatMap((value, index) => (value === after[index] ? [] : [index]))
	const changed = indexes.length
	return {
		total,
		unchanged: total - changed,
		changed,
		rate: changed / total,
		indexes,
		...(formats === undefined ? {} : { formats: { before: formats.before, after: formats.after } }),
	}
}

/**
 * Compares full-vs-compressed outputs across `'BF16'`, `'Q8_0'`, and `'Q4_K_M'` formats before and
 * optionally after adaptation using `countChanges` and optional `countFlips`.
 *
 * @remarks
 * Validates `reference` (default `'BF16'`) and every supplied format key against
 * `isPrecisionFormat`, verifies matching non-empty row lengths across all supplied arrays, and
 * emits per-format shift and optional flip entries in `PRECISION_FORMATS` order. Thrown with the
 * `ARGUMENT` code when `base` omits the reference format, carries unknown formats, has mismatched
 * lengths, or supplies nothing to compare.
 *
 * @typeParam T - The decision value type compared with strict equality
 * @param options - The reference format, baseline format outputs, optional adapted outputs, and optional expected labels
 * @returns The reference and per-format shift and optional flip reports
 *
 * @example
 * ```ts
 * const report = countFormatChanges({
 * 	base: { BF16: ['met', 'unmet'], Q8_0: ['met', 'unmet'], Q4_K_M: ['met', 'met'] },
 * })
 * report.formats.map((entry) => entry.format) // ['Q8_0', 'Q4_K_M']
 * ```
 */
export function countFormatChanges<T = string>(
	options: FormatChangeOptions<T>,
): FormatChangeResult {
	if (!isRecord(options)) {
		throw new InferError('The format change options must be a plain object carrying base.', {
			code: 'ARGUMENT',
		})
	}
	const reference: PrecisionFormat = options.reference ?? 'BF16'
	if (!isPrecisionFormat(reference)) {
		throw new InferError(
			`The reference format ${quoteFaultText(String(reference))} must be "BF16", "Q8_0", or "Q4_K_M".`,
			{ code: 'ARGUMENT', context: { reference } },
		)
	}
	if (!isRecord(options.base)) {
		throw new InferError('The format change base outputs must be a plain object keyed by format.', {
			code: 'ARGUMENT',
		})
	}
	const badBaseKey = Object.keys(options.base).find((key) => !isPrecisionFormat(key))
	if (badBaseKey !== undefined) {
		throw new InferError(
			`The base format key ${quoteFaultText(badBaseKey)} is not one of "BF16", "Q8_0", or "Q4_K_M".`,
			{ code: 'ARGUMENT', context: { format: badBaseKey } },
		)
	}
	if (options.adapted !== undefined) {
		if (!isRecord(options.adapted)) {
			throw new InferError(
				'The format change adapted outputs must be a plain object keyed by format.',
				{ code: 'ARGUMENT' },
			)
		}
		const badAdaptedKey = Object.keys(options.adapted).find((key) => !isPrecisionFormat(key))
		if (badAdaptedKey !== undefined) {
			throw new InferError(
				`The adapted format key ${quoteFaultText(badAdaptedKey)} is not one of "BF16", "Q8_0", or "Q4_K_M".`,
				{ code: 'ARGUMENT', context: { format: badAdaptedKey } },
			)
		}
	}
	const refBase = options.base[reference]
	if (!isArray(refBase) || refBase.length === 0) {
		throw new InferError(
			`The base outputs must include a non-empty array for reference format ${quoteFaultText(reference)}.`,
			{ code: 'ARGUMENT', context: { reference } },
		)
	}
	const total = refBase.length
	const expected = options.expected
	if (expected !== undefined && (!isArray(expected) || expected.length !== total)) {
		throw new InferError(
			`The expected labels must hold ${total} entries matching reference format ${quoteFaultText(reference)}.`,
			{ code: 'ARGUMENT', context: { expected: isArray(expected) ? expected.length : -1, total } },
		)
	}
	const refAdapted = options.adapted?.[reference]
	if (refAdapted !== undefined && (!isArray(refAdapted) || refAdapted.length !== total)) {
		throw new InferError(
			`The adapted outputs for ${quoteFaultText(reference)} must hold ${total} entries.`,
			{ code: 'ARGUMENT', context: { format: reference, total } },
		)
	}
	for (const format of PRECISION_FORMATS) {
		const baseSeries = options.base[format]
		if (baseSeries !== undefined && (!isArray(baseSeries) || baseSeries.length !== total)) {
			throw new InferError(
				`The base outputs for ${quoteFaultText(format)} must hold ${total} entries.`,
				{ code: 'ARGUMENT', context: { format, total } },
			)
		}
		const adaptedSeries = options.adapted?.[format]
		if (adaptedSeries !== undefined) {
			if (!isArray(adaptedSeries) || adaptedSeries.length !== total) {
				throw new InferError(
					`The adapted outputs for ${quoteFaultText(format)} must hold ${total} entries.`,
					{ code: 'ARGUMENT', context: { format, total } },
				)
			}
			if (baseSeries === undefined) {
				throw new InferError(
					`The adapted outputs include ${quoteFaultText(format)}, which is absent from base outputs.`,
					{ code: 'ARGUMENT', context: { format } },
				)
			}
			if (format !== reference && refAdapted === undefined) {
				throw new InferError(
					`The adapted outputs include ${quoteFaultText(format)} without reference format ${quoteFaultText(reference)}.`,
					{ code: 'ARGUMENT', context: { format, reference } },
				)
			}
		}
	}
	const otherFormats = PRECISION_FORMATS.filter(
		(format) => format !== reference && options.base[format] !== undefined,
	)
	if (otherFormats.length === 0 && refAdapted === undefined) {
		throw new InferError(
			`The format change comparison requires at least one other format beside ${quoteFaultText(reference)} or adapted outputs for ${quoteFaultText(reference)}.`,
			{ code: 'ARGUMENT', context: { reference } },
		)
	}
	const formats: readonly FormatChangeEntry[] = otherFormats.map((format) => {
		const baseSeries = options.base[format] ?? []
		const base = countChanges({
			before: refBase,
			after: baseSeries,
			formats: { before: reference, after: format },
		})
		const flips =
			expected === undefined
				? undefined
				: countFlips({ expected, before: refBase, after: baseSeries })
		const adaptedSeries = options.adapted?.[format]
		const adapted =
			adaptedSeries === undefined || refAdapted === undefined
				? undefined
				: countChanges({
						before: refAdapted,
						after: adaptedSeries,
						formats: { before: reference, after: format },
					})
		const delta =
			adaptedSeries === undefined
				? undefined
				: countChanges({
						before: baseSeries,
						after: adaptedSeries,
						formats: { before: format, after: format },
					})
		const gain =
			adaptedSeries === undefined || expected === undefined
				? undefined
				: countFlips({ expected, before: baseSeries, after: adaptedSeries })
		return {
			format,
			base,
			...(adapted === undefined ? {} : { adapted }),
			...(delta === undefined ? {} : { delta }),
			...(flips === undefined ? {} : { flips }),
			...(gain === undefined ? {} : { gain }),
		}
	})
	const delta =
		refAdapted === undefined
			? undefined
			: countChanges({
					before: refBase,
					after: refAdapted,
					formats: { before: reference, after: reference },
				})
	const gain =
		refAdapted === undefined || expected === undefined
			? undefined
			: countFlips({ expected, before: refBase, after: refAdapted })
	return {
		reference,
		total,
		...(delta === undefined ? {} : { delta }),
		...(gain === undefined ? {} : { gain }),
		formats,
	}
}

/**
 * Refuses a provenance record that omits any required field or names a hosted-model service or
 * family marker.
 *
 * @remarks
 * Requires non-empty trimmed strings for `source`, `licence`, `generator`, `date`, and `digest`.
 * Normalizes each field with NFKC, strips format and combining characters, folds Cyrillic and
 * Greek visual confusables to ASCII Latin, normalizes Unicode dashes to `-`, lower-cases the
 * result, and refuses token-bounded hosted-model markers (`anthropic`, `openai`, `google`, `xai`,
 * `claude`, `gpt-`, `gemini`, `grok`, or `chatgpt`) with the `ARGUMENT` code.
 *
 * @param provenance - The provenance record to check
 *
 * @example
 * ```ts
 * checkRowProvenance({
 * 	source: 'local-reason-berth',
 * 	licence: 'MIT',
 * 	generator: 'orkestrel-reason-local',
 * 	date: '2026-11-30',
 * 	digest: '0'.repeat(64),
 * })
 * ```
 */
export function checkRowProvenance(provenance: RowProvenance): void {
	if (!isRecord(provenance)) {
		throw new InferError(
			'The provenance is not a plain object; every row carries source, licence, generator, date, and digest.',
			{ code: 'ARGUMENT' },
		)
	}
	const fields = ['source', 'licence', 'generator', 'date', 'digest'] as const
	const confusables: Readonly<Record<string, string>> = {
		'\u0410': 'a',
		'\u0430': 'a',
		'\u0412': 'b',
		'\u0432': 'b',
		'\u0421': 'c',
		'\u0441': 'c',
		'\u0415': 'e',
		'\u0435': 'e',
		'\u041D': 'h',
		'\u043D': 'h',
		'\u0406': 'i',
		'\u0456': 'i',
		'\u0408': 'j',
		'\u0458': 'j',
		'\u041A': 'k',
		'\u043A': 'k',
		'\u041C': 'm',
		'\u043C': 'm',
		'\u041E': 'o',
		'\u043E': 'o',
		'\u0420': 'p',
		'\u0440': 'p',
		'\u0405': 's',
		'\u0455': 's',
		'\u0422': 't',
		'\u0442': 't',
		'\u0423': 'y',
		'\u0443': 'y',
		'\u0425': 'x',
		'\u0445': 'x',
		'\u0391': 'a',
		'\u03B1': 'a',
		'\u0392': 'b',
		'\u0395': 'e',
		'\u03B5': 'e',
		'\u0397': 'h',
		'\u0399': 'i',
		'\u03B9': 'i',
		'\u039A': 'k',
		'\u03BA': 'k',
		'\u039C': 'm',
		'\u039D': 'n',
		'\u03BD': 'v',
		'\u039F': 'o',
		'\u03BF': 'o',
		'\u03A1': 'p',
		'\u03C1': 'p',
		'\u03A4': 't',
		'\u03C4': 't',
		'\u03A5': 'y',
		'\u03C5': 'u',
		'\u03A7': 'x',
		'\u03C7': 'x',
	}
	const markers: ReadonlyArray<readonly [marker: string, pattern: RegExp]> = [
		['anthropic', /anthropic/u],
		['openai', /openai|(?<![a-z0-9])open[\s\-_.]+ai(?![a-z])/u],
		['google', /google/u],
		['xai', /(?<![a-z0-9])x[\s\-_.]*ai(?![a-z0-9])/u],
		['claude', /claude/u],
		['chatgpt', /chatgpt|(?<![a-z0-9])chat[\s\-_.]+gpt(?![a-z])/u],
		['gpt-', /gpt-|(?<![a-z0-9])gpt(?:[\s\-_.]*(?:\d|4o)|(?![a-z0-9]))/u],
		['gemini', /gemini/u],
		['grok', /grok/u],
	]
	for (const field of fields) {
		const value = provenance[field]
		if (!isString(value) || value.trim().length === 0) {
			throw new InferError(
				`The provenance lacks a non-empty ${quoteFaultText(field)}; every row carries source, licence, generator, date, and digest.`,
				{ code: 'ARGUMENT', context: { field } },
			)
		}
		// Plain ASCII holds no compatibility form, format or combining mark, dash variant, or confusable.
		const normalized = /\P{ASCII}/u.test(value)
			? Array.from(
					value
						.normalize('NFKC')
						.replace(/\p{Cf}|\p{Mn}/gu, '')
						.replace(/\p{Pd}/gu, '-'),
					(character) => confusables[character] ?? character,
				)
					.join('')
					.toLowerCase()
			: value.toLowerCase()
		if (normalized.trim().length === 0) {
			throw new InferError(
				`The provenance lacks a non-empty ${quoteFaultText(field)}; every row carries source, licence, generator, date, and digest.`,
				{ code: 'ARGUMENT', context: { field } },
			)
		}
		const matched = markers.find(([, pattern]) => pattern.test(normalized))
		if (matched !== undefined) {
			const [marker] = matched
			throw new InferError(
				`The provenance ${field} ${quoteFaultText(value)} carries hosted-model marker ${quoteFaultText(marker)}; no row written or labelled by a hosted model may enter a fit.`,
				{ code: 'ARGUMENT', context: { field, marker } },
			)
		}
	}
}

/**
 * Collects grouped prompt-completion training rows from `@orkestrel/agent` conversation snapshots,
 * checking row provenance first and rendering each turn prefix through `@orkestrel/template`.
 *
 * @remarks
 * Verifies `options.provenance` through `checkRowProvenance` before inspecting snapshots or emitting
 * any row, validates every snapshot with `isConversationSnapshot` and a non-empty `id`, and emits
 * one `{ prompt, completion, group, provenance }` row per non-empty assistant turn that follows at
 * least one preceding message, with `group` set to `snapshot.id`. Template compilation or evaluation
 * failures translate `TemplateError` into `InferError` (`FORMAT` for syntax or subset refusals,
 * `ARGUMENT` for evaluation refusals).
 *
 * @param snapshots - The conversation snapshots to collect from, in order
 * @param options - The template tree or Jinja source, provenance record, and optional context values
 * @returns The rendered prompt-completion rows grouped by conversation id
 *
 * @example
 * ```ts
 * const rows = collectConversationRows([conversation.snapshot()], {
 * 	template: '{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant: ',
 * 	provenance,
 * })
 * rows[0]?.group === conversation.id // true
 * ```
 */
export function collectConversationRows(
	snapshots: readonly ConversationSnapshot[],
	options: ConversationRowOptions,
): readonly ConversationRow[] {
	if (!isRecord(options)) {
		throw new InferError(
			'The conversation row options must be a plain object carrying template and provenance.',
			{ code: 'ARGUMENT' },
		)
	}
	checkRowProvenance(options.provenance)
	const provenance: RowProvenance = {
		source: options.provenance.source,
		licence: options.provenance.licence,
		generator: options.provenance.generator,
		date: options.provenance.date,
		digest: options.provenance.digest,
	}
	if (options.context !== undefined && !isRecord(options.context)) {
		throw new InferError('The conversation row context option must be a plain object.', {
			code: 'ARGUMENT',
		})
	}
	const source = isString(options.template) ? options.template : undefined
	const compiled = source !== undefined ? attempt(() => compileTemplate(source)) : undefined
	if (compiled !== undefined && !compiled.success) {
		const code =
			isTemplateError(compiled.error) && compiled.error.code === 'FORMAT' ? 'FORMAT' : 'ARGUMENT'
		throw new InferError(
			`The conversation template failed to compile: ${compiled.error instanceof Error ? compiled.error.message : String(compiled.error)}`,
			{ code, cause: compiled.error },
		)
	}
	const tree = source === undefined ? options.template : undefined
	if (
		tree !== undefined &&
		(!isObject(tree) ||
			typeof Reflect.get(tree, 'evaluate') !== 'function' ||
			!isTemplateDocument(Reflect.get(tree, 'document')))
	) {
		throw new InferError(
			'The conversation template must be a Jinja template string or a TemplateTreeInterface.',
			{ code: 'ARGUMENT' },
		)
	}
	if (!isArray(snapshots)) {
		throw new InferError(
			'The conversation snapshots must be an array of ConversationSnapshot values.',
			{ code: 'ARGUMENT' },
		)
	}
	const checkedSnapshots = snapshots.map((snapshot, index) => {
		if (!isConversationSnapshot(snapshot) || snapshot.id.length === 0) {
			throw new InferError(
				`The conversation snapshot at index ${index} is not a valid ConversationSnapshot with a non-empty id.`,
				{ code: 'ARGUMENT', context: { snapshot: index } },
			)
		}
		return snapshot
	})
	return checkedSnapshots.flatMap((snapshot) =>
		snapshot.messages.flatMap((message, turnIndex) => {
			if (message.role !== 'assistant' || message.content.length === 0 || turnIndex === 0) return []
			const messages = buildChatMessages(snapshot.messages.slice(0, turnIndex))
			const values: TemplateFillValues = {
				...(options.context ?? {}),
				messages,
				add_generation_prompt: true,
			}
			const rendered = attempt(() =>
				compiled !== undefined
					? evaluateTemplate(compiled.value, values)
					: (tree?.evaluate(values) ?? ''),
			)
			if (!rendered.success) {
				const code =
					isTemplateError(rendered.error) && rendered.error.code === 'FORMAT'
						? 'FORMAT'
						: 'ARGUMENT'
				throw new InferError(
					`The conversation template failed on ${quoteFaultText(snapshot.id)} turn ${turnIndex}: ${rendered.error instanceof Error ? rendered.error.message : String(rendered.error)}`,
					{ code, cause: rendered.error, context: { group: snapshot.id, turn: turnIndex } },
				)
			}
			return [
				{ prompt: rendered.value, completion: message.content, group: snapshot.id, provenance },
			]
		}),
	)
}

/**
 * Checks that a checkpoint identifier satisfies `CHECKPOINT_ID_PATTERN` and refuses malformed,
 * empty, or path-traversing identifiers.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code when `id` fails `isCheckpointId`.
 *
 * @param id - The checkpoint identifier to verify
 *
 * @example
 * ```ts
 * checkCheckpointId('run-1.step_10')
 * ```
 */
export function checkCheckpointId(id: string): void {
	if (!isCheckpointId(id)) {
		throw new InferError(
			`The checkpoint identifier ${quoteFaultText(String(id))} is invalid; use 1 to 128 ASCII letters, digits, hyphens, underscores, or interior periods.`,
			{ code: 'ARGUMENT', context: { id: String(id) } },
		)
	}
}

/**
 * Appends an expert stack count to the GGUF extents of one expert's matrix, or returns the extents
 * unchanged when the count is undefined.
 *
 * @remarks
 * GGUF stores extents innermost first, so a 3D expert stack reads `[columns, rows, experts]` while
 * its runtime shape reads `[experts, rows, columns]`.
 *
 * @param dimensions - The extents of one expert's matrix, innermost first
 * @param experts - The expert stack count, or undefined for a 1D or 2D tensor
 * @returns The tensor's GGUF extents
 *
 * @example
 * ```ts
 * computeStackedExtents([8, 4], 2) // [8, 4, 2]
 * computeStackedExtents([8, 4], undefined) // [8, 4]
 * ```
 */
export function computeStackedExtents(
	dimensions: readonly number[],
	experts: number | undefined,
): readonly number[] {
	return experts === undefined ? dimensions : [...dimensions, experts]
}

/**
 * Computes the GGUF extents of one section entry: `[columns]` in 1D, `[columns, rows]` in 2D, or
 * `[columns, rows, experts]` in 3D.
 *
 * @remarks
 * Reads an entry as 1D when it holds one row and carries no `experts`, so a one-row 3D expert
 * stack keeps its 3D extents.
 *
 * @param entry - The section entry carrying `rows`, `columns`, and an optional `experts` count
 * @returns The entry's GGUF extents, innermost first
 *
 * @example
 * ```ts
 * computeSectionExtents(gain) // [16] for a one-row ffn_norm gain
 * computeSectionExtents(stack) // [16, 16, 4] for a 4-expert ffn_gate_exps stack
 * ```
 */
export function computeSectionExtents(entry: SectionEntry): readonly number[] {
	return entry.rows === 1 && entry.experts === undefined
		? [entry.columns]
		: computeStackedExtents([entry.columns, entry.rows], entry.experts)
}

/**
 * Projects one backward engine `ParameterState` onto a checkpoint target, reading a 3D shape as
 * `[experts, rows, columns]`.
 *
 * @remarks
 * Reads a 1D shape `[columns]` as one row and a 2D shape as `[rows, columns]`, and omits `experts`
 * for both. Fills both Adam moments with zeros when the state carries empty moments, as an inactive
 * LISA overlay does. Shares the state's parameter and moment arrays rather than copying them.
 * Thrown with the `ARGUMENT` code when the shape does not hold one to three extents.
 *
 * @param state - The parameter state a backward engine snapshot returned
 * @returns The checkpoint target holding the state's parameters and moments
 *
 * @example
 * ```ts
 * const target = stateToTarget({
 * 	name: 'blk.0.ffn_gate_exps.weight.lora_a',
 * 	shape: [2, 1, 2],
 * 	values: Float32Array.of(0.1, 0.2, 0.3, 0.4),
 * 	first: new Float32Array(4),
 * 	second: new Float32Array(4),
 * })
 * target.experts // 2
 * ```
 */
export function stateToTarget(state: ParameterState): CheckpointTarget {
	const { name, shape, values } = state
	if (shape.length < 1 || shape.length > 3) {
		throw new InferError(
			`The parameter state ${quoteFaultText(name)} has ${shape.length} extents; expected 1 to 3.`,
			{ code: 'ARGUMENT', context: { name, extents: shape.length } },
		)
	}
	const columns = shape.at(-1) ?? 1
	const rows = shape.length === 1 ? 1 : (shape.at(-2) ?? 1)
	const experts = shape.length === 3 ? shape[0] : undefined
	const inactive = state.first.length === 0 && state.second.length === 0
	return {
		name,
		rows,
		columns,
		...(experts === undefined ? {} : { experts }),
		parameters: values,
		first: inactive ? new Float32Array(values.length) : state.first,
		second: inactive ? new Float32Array(values.length) : state.second,
	}
}

/**
 * Projects one checkpoint target onto a backward engine `ParameterState`, restoring a 3D
 * `[experts, rows, columns]` shape when the target carries `experts`.
 *
 * @remarks
 * Shares the target's parameter and moment arrays rather than copying them.
 *
 * @param target - The checkpoint target to restore
 * @param flat - If `true`, restores a one-row 1D or 2D target as the 1D shape `[columns]`; if
 * `false`, restores it as `[1, columns]`
 * @returns The parameter state a backward engine restores
 *
 * @example
 * ```ts
 * const state = targetToState(
 * 	{
 * 		name: 'blk.0.ffn_gate_exps.weight.lora_a',
 * 		rows: 1,
 * 		columns: 2,
 * 		experts: 2,
 * 		parameters: Float32Array.of(0.1, 0.2, 0.3, 0.4),
 * 		first: new Float32Array(4),
 * 		second: new Float32Array(4),
 * 	},
 * 	false,
 * )
 * state.shape // [2, 1, 2]
 * ```
 */
export function targetToState(target: CheckpointTarget, flat: boolean): ParameterState {
	const { name, rows, columns, experts } = target
	const shape =
		experts !== undefined
			? [experts, rows, columns]
			: flat && rows === 1
				? [columns]
				: [rows, columns]
	return {
		name,
		shape,
		values: target.parameters,
		first: target.first,
		second: target.second,
	}
}

/**
 * Builds the bytes of a self-describing GGUF v3 training checkpoint file from its metadata and
 * single-precision parameter and Adam moment triples.
 *
 * @remarks
 * Encodes `general.type = "checkpoint"`, `orkestrel.checkpoint.version = 1`, canonicalized JSON
 * `config`, ordered `targets`, and `F32` little-endian tensors `param.<k>`, `adam.m.<k>`, and
 * `adam.v.<k>` aligned to `GGUF_ALIGNMENT`, with extents `[columns, rows]`, or
 * `[columns, rows, experts]` for a target that carries `experts`. Omits `orkestrel.checkpoint.fold`
 * completely when `checkpoint.fold` is undefined. Thrown with the `ARGUMENT` code when the
 * checkpoint fails `isCheckpoint`.
 *
 * @param checkpoint - The training checkpoint to serialize
 * @returns The GGUF v3 checkpoint file bytes
 *
 * @example
 * ```ts
 * const bytes = buildCheckpointGGUF(checkpoint)
 * readGGUFHeader(bytes).metadata.get('general.type') // { encoding: 'string', value: 'checkpoint' }
 * ```
 */
export function buildCheckpointGGUF(checkpoint: Checkpoint): Uint8Array<ArrayBuffer> {
	if (!isCheckpoint(checkpoint)) {
		throw new InferError(
			'The checkpoint record is invalid: verify mode, base and dataset digests, non-negative counters, finite seed, uint32 rng, JSON config, and non-empty unique F32 target triples.',
			{ code: 'ARGUMENT' },
		)
	}
	const canonicalConfig = canonicalStringify(checkpoint.config)
	if (canonicalConfig === undefined) {
		throw new InferError('The checkpoint config cannot serialize to canonical JSON.', {
			code: 'ARGUMENT',
		})
	}
	const integerEntries: ReadonlyArray<readonly [key: string, value: number]> = [
		[CHECKPOINT_KEYS.step, checkpoint.step],
		[CHECKPOINT_KEYS.epoch, checkpoint.epoch],
		[CHECKPOINT_KEYS.cursor, checkpoint.cursor],
		...(checkpoint.fold === undefined ? [] : ([[CHECKPOINT_KEYS.fold, checkpoint.fold]] as const)),
	]
	const metadata = new Map<string, GGUFValue>([
		[CHECKPOINT_KEYS.type, { encoding: 'string', value: CHECKPOINT_TYPE }],
		[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
		[CHECKPOINT_KEYS.version, { encoding: 'uint32', value: CHECKPOINT_VERSION }],
		[CHECKPOINT_KEYS.mode, { encoding: 'string', value: checkpoint.mode }],
		[CHECKPOINT_KEYS.base, { encoding: 'string', value: checkpoint.base }],
		[CHECKPOINT_KEYS.dataset, { encoding: 'string', value: checkpoint.dataset }],
		...integerEntries.map(([key, value]): readonly [string, GGUFValue] => [
			key,
			value <= 0xffff_ffff
				? { encoding: 'uint32', value }
				: { encoding: 'uint64', value: BigInt(value) },
		]),
		[CHECKPOINT_KEYS.seed, { encoding: 'float64', value: checkpoint.seed }],
		[CHECKPOINT_KEYS.rng, { encoding: 'uint32', value: checkpoint.rng }],
		[CHECKPOINT_KEYS.config, { encoding: 'string', value: canonicalConfig }],
		[
			CHECKPOINT_KEYS.targets,
			{
				encoding: 'array',
				element: 'string',
				value: checkpoint.targets.map((target) => target.name),
			},
		],
	])
	const parts: ReadonlyArray<
		readonly [name: string, dimensions: readonly number[], values: Float32Array]
	> = checkpoint.targets.flatMap((target) => {
		const dimensions = computeStackedExtents([target.columns, target.rows], target.experts)
		return [
			[`${CHECKPOINT_TENSOR_PREFIXES.parameters}${target.name}`, dimensions, target.parameters],
			[`${CHECKPOINT_TENSOR_PREFIXES.first}${target.name}`, dimensions, target.first],
			[`${CHECKPOINT_TENSOR_PREFIXES.second}${target.name}`, dimensions, target.second],
		]
	})
	const ends = parts.map((_, index) =>
		parts
			.slice(0, index + 1)
			.reduce((total, [, , values]) => alignOffset(total + 4 * values.length, GGUF_ALIGNMENT), 0),
	)
	const data = new Uint8Array(ends.at(-1) ?? 0)
	if (new Uint16Array(Uint8Array.of(1, 0).buffer)[0] === 1) {
		for (const [index, [, , values]] of parts.entries()) {
			const offset = ends[index - 1] ?? 0
			data.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength), offset)
		}
	} else {
		const view = new DataView(data.buffer)
		for (const [index, [, , values]] of parts.entries()) {
			const offset = ends[index - 1] ?? 0
			for (let element = 0; element < values.length; element += 1) {
				view.setFloat32(offset + 4 * element, values[element] ?? Number.NaN, true)
			}
		}
	}
	return buildGGUF(
		metadata,
		parts.map(([name, dimensions], index) => ({
			name,
			dimensions,
			format: 'F32',
			offset: ends[index - 1] ?? 0,
		})),
		data,
	)
}

/**
 * Reads and validates a self-describing GGUF v3 training checkpoint from a byte source, verifying
 * optional base and dataset bindings.
 *
 * @remarks
 * Refuses malformed GGUF headers, wrong `general.type` or version, negative or fractional
 * counters, missing or mismatched `param.<k>` / `adam.m.<k>` / `adam.v.<k>` triples, non-`F32`
 * tensor dtypes, shape mismatches across a triple, and non-finite values with the `FORMAT` code.
 * Refuses mismatched expected `base` or `dataset` digests with the `BINDING` code, and an aborted
 * signal with the `ABORT` code.
 *
 * @param source - The byte source holding the GGUF v3 checkpoint
 * @param options - Optional expected bindings and abort signal
 * @returns The decoded and validated checkpoint
 *
 * @example
 * ```ts
 * const checkpoint = await readCheckpointGGUF(new MemorySource(bytes), { base: backbone.digest })
 * checkpoint.mode // 'adapter'
 * ```
 */
export async function readCheckpointGGUF(
	source: ByteSourceInterface,
	options: CheckpointReadOptions = {},
): Promise<Checkpoint> {
	checkSignal(options.signal, 'The checkpoint read')
	const [bytes, , header] = await readGGUFFile(source, 'The checkpoint read', options.signal)
	const { metadata, tensors } = header
	const fileType = readMetadataString(metadata, CHECKPOINT_KEYS.type)
	if (fileType !== CHECKPOINT_TYPE) {
		throw new InferError(
			`The GGUF general.type is ${quoteFaultText(String(fileType))}; expected ${quoteFaultText(CHECKPOINT_TYPE)}.`,
			{ code: 'FORMAT', context: { type: fileType } },
		)
	}
	const version = readMetadataInteger(metadata, CHECKPOINT_KEYS.version)
	if (version !== CHECKPOINT_VERSION) {
		throw new InferError(
			`The checkpoint version is ${String(version)}; expected ${CHECKPOINT_VERSION}.`,
			{ code: 'FORMAT', context: { version } },
		)
	}
	const mode = readMetadataString(metadata, CHECKPOINT_KEYS.mode)
	if (!isCheckpointMode(mode)) {
		throw new InferError(
			`The checkpoint mode is ${quoteFaultText(String(mode))}; expected "adapter" or "section".`,
			{ code: 'FORMAT', context: { mode } },
		)
	}
	const base = readMetadataString(metadata, CHECKPOINT_KEYS.base)
	if (base === undefined || !SHA256_PATTERN.test(base)) {
		throw new InferError(
			`The checkpoint base digest ${quoteFaultText(String(base))} is missing or malformed.`,
			{ code: 'FORMAT', context: { key: CHECKPOINT_KEYS.base } },
		)
	}
	const dataset = readMetadataString(metadata, CHECKPOINT_KEYS.dataset)
	if (dataset === undefined || !SHA256_PATTERN.test(dataset)) {
		throw new InferError(
			`The checkpoint dataset digest ${quoteFaultText(String(dataset))} is missing or malformed.`,
			{ code: 'FORMAT', context: { key: CHECKPOINT_KEYS.dataset } },
		)
	}
	const step = readMetadataInteger(metadata, CHECKPOINT_KEYS.step)
	const epoch = readMetadataInteger(metadata, CHECKPOINT_KEYS.epoch)
	const cursor = readMetadataInteger(metadata, CHECKPOINT_KEYS.cursor)
	if (
		step === undefined ||
		step < 0 ||
		epoch === undefined ||
		epoch < 0 ||
		cursor === undefined ||
		cursor < 0
	) {
		throw new InferError(
			'The checkpoint counters step, epoch, and cursor must be non-negative safe integers.',
			{ code: 'FORMAT', context: { step, epoch, cursor } },
		)
	}
	const seed = readMetadataNumber(metadata, CHECKPOINT_KEYS.seed)
	if (seed === undefined || !isFiniteNumber(seed)) {
		throw new InferError(`The checkpoint seed ${String(seed)} must be a finite number.`, {
			code: 'FORMAT',
			context: { seed },
		})
	}
	const rng = readMetadataInteger(metadata, CHECKPOINT_KEYS.rng)
	if (rng === undefined || rng < 0 || rng > 0xffff_ffff) {
		throw new InferError(
			`The checkpoint rng state ${String(rng)} must be an unsigned 32-bit integer.`,
			{
				code: 'FORMAT',
				context: { rng },
			},
		)
	}
	const fold = readMetadataInteger(metadata, CHECKPOINT_KEYS.fold)
	if (fold !== undefined && (!isSafeInteger(fold) || fold < 0)) {
		throw new InferError(
			`The checkpoint fold ${fold} must be a non-negative integer when present.`,
			{ code: 'FORMAT', context: { fold } },
		)
	}
	const configText = readMetadataString(metadata, CHECKPOINT_KEYS.config)
	const parsedConfig = configText === undefined ? undefined : parseJSON(configText)
	const canonicalConfigText =
		parsedConfig === undefined ? undefined : canonicalStringify(parsedConfig)
	const config = canonicalConfigText === undefined ? undefined : parseJSON(canonicalConfigText)
	if (!isBoundedJSONRecord(config)) {
		throw new InferError('The checkpoint config must be a valid JSON object.', {
			code: 'FORMAT',
			context: { key: CHECKPOINT_KEYS.config },
		})
	}
	const targetNames = readMetadataStrings(metadata, CHECKPOINT_KEYS.targets)
	if (
		targetNames === undefined ||
		targetNames.length === 0 ||
		targetNames.some((name) => name.length === 0 || name.includes('\0')) ||
		new Set(targetNames).size !== targetNames.length
	) {
		throw new InferError(
			'The checkpoint targets list must hold one or more unique non-empty target names.',
			{ code: 'FORMAT', context: { key: CHECKPOINT_KEYS.targets } },
		)
	}
	const tensorMap = new Map(tensors.map((tensor) => [tensor.name, tensor] as const))
	if (tensorMap.size !== tensors.length || tensors.length !== targetNames.length * 3) {
		throw new InferError(
			`The checkpoint holds ${tensors.length} tensors (${tensorMap.size} unique); expected ${targetNames.length * 3} tensors for ${targetNames.length} targets.`,
			{ code: 'FORMAT', context: { tensors: tensors.length, targets: targetNames.length } },
		)
	}
	const targets: readonly CheckpointTarget[] = targetNames.map((name) => {
		const tripleNames = [
			`${CHECKPOINT_TENSOR_PREFIXES.parameters}${name}`,
			`${CHECKPOINT_TENSOR_PREFIXES.first}${name}`,
			`${CHECKPOINT_TENSOR_PREFIXES.second}${name}`,
		] as const
		const tripleTensors = tripleNames.map((tensorName) => {
			const tensor = tensorMap.get(tensorName)
			if (tensor === undefined) {
				throw new InferError(`The checkpoint lacks tensor ${quoteFaultText(tensorName)}.`, {
					code: 'FORMAT',
					context: { target: name, tensor: tensorName },
				})
			}
			if (tensor.format !== 'F32') {
				throw new InferError(
					`The checkpoint tensor ${quoteFaultText(tensorName)} has dtype ${tensor.format}; expected F32.`,
					{ code: 'FORMAT', context: { tensor: tensorName, format: tensor.format } },
				)
			}
			if (
				(tensor.dimensions.length !== 2 && tensor.dimensions.length !== 3) ||
				!tensor.dimensions.every((extent) => isSafeInteger(extent) && extent >= 1)
			) {
				throw new InferError(
					`The checkpoint tensor ${quoteFaultText(tensorName)} must have positive 2D or 3D dimensions.`,
					{ code: 'FORMAT', context: { tensor: tensorName, dimensions: tensor.dimensions } },
				)
			}
			return tensor
		})
		const [paramTensor, firstTensor, secondTensor] = tripleTensors
		if (
			paramTensor === undefined ||
			firstTensor === undefined ||
			secondTensor === undefined ||
			!matchesElements(paramTensor.dimensions, firstTensor.dimensions) ||
			!matchesElements(paramTensor.dimensions, secondTensor.dimensions)
		) {
			throw new InferError(
				`The checkpoint target ${quoteFaultText(name)} has mismatched triple tensor dimensions.`,
				{ code: 'FORMAT', context: { target: name } },
			)
		}
		const extents = paramTensor.dimensions
		const [columns = 0, rows = 0, experts] = extents
		const [parameters, first, second] = tripleNames.map((tensorName) => {
			const values = readNamedTensor(bytes, header, tensorName, extents)
			if (!values.every(Number.isFinite)) {
				throw new InferError(
					`The checkpoint tensor ${quoteFaultText(tensorName)} contains non-finite values.`,
					{ code: 'FORMAT', context: { tensor: tensorName } },
				)
			}
			return values
		})
		if (parameters === undefined || first === undefined || second === undefined) {
			throw new InferError(
				`The checkpoint target ${quoteFaultText(name)} triple could not be read.`,
				{
					code: 'FORMAT',
					context: { target: name },
				},
			)
		}
		return {
			name,
			rows,
			columns,
			...(experts === undefined ? {} : { experts }),
			parameters,
			first,
			second,
		}
	})
	if (options.base !== undefined && base !== options.base) {
		throw new InferError(
			`The checkpoint binds base ${quoteFaultText(base)}, not expected ${quoteFaultText(options.base)}.`,
			{ code: 'BINDING', context: { field: 'base', expected: options.base, actual: base } },
		)
	}
	if (options.dataset !== undefined && dataset !== options.dataset) {
		throw new InferError(
			`The checkpoint binds dataset ${quoteFaultText(dataset)}, not expected ${quoteFaultText(options.dataset)}.`,
			{
				code: 'BINDING',
				context: { field: 'dataset', expected: options.dataset, actual: dataset },
			},
		)
	}
	return {
		mode,
		base,
		dataset,
		step,
		epoch,
		cursor,
		seed,
		rng,
		...(fold === undefined ? {} : { fold }),
		config,
		targets,
	}
}

/**
 * Advances one single-precision checkpoint target by one Adam optimizer step, returning fresh
 * `Float32Array` parameters and moments.
 *
 * @remarks
 * Uses `ADAM_FIRST`, `ADAM_SECOND`, and `ADAM_EPSILON`, rounding each updated moment and parameter
 * to IEEE 754 single precision with `Math.fround` so resumed steps from a GGUF `F32` checkpoint
 * match uninterrupted runs bit-for-bit. Steps every element of a 3D expert stack alike and keeps the
 * target's `experts` count. Thrown with the `ARGUMENT` code when target, gradient, step, or rate is
 * invalid.
 *
 * @param target - The target parameters and moments before the step
 * @param gradient - The single-precision gradient matching `target.parameters.length`
 * @param step - The 1-based optimizer step number
 * @param rate - The non-negative finite learning rate
 * @returns The updated checkpoint target
 *
 * @example
 * ```ts
 * const next = stepCheckpointAdam(target, Float32Array.of(0.5, -0.5), 1, 0.01)
 * ```
 */
export function stepCheckpointAdam(
	target: CheckpointTarget,
	gradient: Float32Array,
	step: number,
	rate: number,
): CheckpointTarget {
	if (!isCheckpointTarget(target)) {
		throw new InferError('The checkpoint target is invalid.', { code: 'ARGUMENT' })
	}
	if (
		!isFloat32Array(gradient) ||
		gradient.length !== target.parameters.length ||
		!gradient.every(Number.isFinite)
	) {
		throw new InferError(
			`The gradient must be a finite Float32Array of length ${target.parameters.length}.`,
			{ code: 'ARGUMENT', context: { expected: target.parameters.length } },
		)
	}
	if (!isSafeInteger(step) || step < 1) {
		throw new InferError(`The Adam step ${step} must be a positive integer.`, {
			code: 'ARGUMENT',
			context: { step },
		})
	}
	if (!isFiniteNumber(rate) || rate < 0) {
		throw new InferError(`The learning rate ${rate} must be a finite non-negative number.`, {
			code: 'ARGUMENT',
			context: { rate },
		})
	}
	const length = target.parameters.length
	const powers = { first: 1, second: 1, base1: ADAM_FIRST.decay, base2: ADAM_SECOND.decay }
	if (Number.isSafeInteger(step) && step >= 0) {
		for (let remaining = step; remaining > 0; remaining = Math.floor(remaining / 2)) {
			if (remaining % 2 === 1) {
				powers.first *= powers.base1
				powers.second *= powers.base2
			}
			powers.base1 *= powers.base1
			powers.base2 *= powers.base2
		}
	} else {
		powers.first = Math.pow(ADAM_FIRST.decay, step)
		powers.second = Math.pow(ADAM_SECOND.decay, step)
	}
	const firstScale = 1 - powers.first
	const secondScale = 1 - powers.second
	const parameters = new Float32Array(length)
	const first = new Float32Array(length)
	const second = new Float32Array(length)
	for (let index = 0; index < length; index += 1) {
		const value = gradient[index] ?? 0
		const m = Math.fround(ADAM_FIRST.decay * (target.first[index] ?? 0) + ADAM_FIRST.gain * value)
		const v = Math.fround(
			ADAM_SECOND.decay * (target.second[index] ?? 0) + ADAM_SECOND.gain * value * value,
		)
		first[index] = m
		second[index] = v
		parameters[index] = Math.fround(
			(target.parameters[index] ?? 0) -
				(rate * (m / firstScale)) / (Math.sqrt(v / secondScale) + ADAM_EPSILON),
		)
	}
	return {
		name: target.name,
		rows: target.rows,
		columns: target.columns,
		...(target.experts === undefined ? {} : { experts: target.experts }),
		parameters,
		first,
		second,
	}
}

/**
 * Advances an explicit unsigned 32-bit Mulberry32 generator state by one draw, matching
 * `@orkestrel/contract`'s `seededRandom` sequence bit-for-bit.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code when `state` is not an unsigned 32-bit integer.
 *
 * @param state - The current unsigned 32-bit generator state
 * @returns The drawn value in `[0, 1)` and the next unsigned 32-bit state
 *
 * @example
 * ```ts
 * const [value, next] = stepRandom(42)
 * ```
 */
export function stepRandom(state: number): readonly [value: number, next: number] {
	if (!isSafeInteger(state) || state < 0 || state > 0xffff_ffff) {
		throw new InferError(`The generator state ${state} must be an unsigned 32-bit integer.`, {
			code: 'ARGUMENT',
			context: { state },
		})
	}
	const next = (state + 0x6d2b79f5) >>> 0
	const mixed = Math.imul(next ^ (next >>> 15), next | 1)
	const final = mixed ^ (mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61))
	return [((final ^ (final >>> 14)) >>> 0) / 4294967296, next]
}

/**
 * Validates an untrusted `adapter_config.json` value and returns an owned `PEFTConfig` record.
 *
 * @remarks
 * Refuses unsupported PEFT options (`peft_type !== 'LORA'`, `use_rslora: true`, `use_dora: true`,
 * and `bias !== 'none'`) with the `UNSUPPORTED` code, and malformed shapes or numeric values with
 * the `FORMAT` code.
 *
 * @param value - The raw configuration record to validate
 * @returns The validated `PEFTConfig`
 *
 * @example
 * ```ts
 * checkPEFTConfig({ peft_type: 'LORA', r: 4, lora_alpha: 8, target_modules: ['q_proj'], bias: 'none' }).r // 4
 * ```
 */
export function checkPEFTConfig(value: unknown): PEFTConfig {
	if (!isRecord(value)) {
		throw new InferError('The PEFT adapter configuration must be a plain object.', {
			code: 'FORMAT',
		})
	}
	const peftType = value['peft_type']
	if (!isString(peftType)) {
		throw new InferError('The PEFT adapter configuration requires a string peft_type.', {
			code: 'FORMAT',
			context: { field: 'peft_type' },
		})
	}
	if (peftType !== 'LORA') {
		throw new InferError(
			`The PEFT adapter declares peft_type ${quoteFaultText(peftType)}; only "LORA" is supported.`,
			{ code: 'UNSUPPORTED', context: { field: 'peft_type', value: peftType } },
		)
	}
	if (Object.hasOwn(value, 'use_rslora')) {
		const rslora = value['use_rslora']
		if (typeof rslora !== 'boolean') {
			throw new InferError('The PEFT adapter field use_rslora must be a boolean when present.', {
				code: 'FORMAT',
				context: { field: 'use_rslora' },
			})
		}
		if (rslora) {
			throw new InferError('Rank-stabilized LoRA (use_rslora: true) is unsupported.', {
				code: 'UNSUPPORTED',
				context: { field: 'use_rslora', value: true },
			})
		}
	}
	if (Object.hasOwn(value, 'use_dora')) {
		const dora = value['use_dora']
		if (typeof dora !== 'boolean') {
			throw new InferError('The PEFT adapter field use_dora must be a boolean when present.', {
				code: 'FORMAT',
				context: { field: 'use_dora' },
			})
		}
		if (dora) {
			throw new InferError('Weight-decomposed LoRA (use_dora: true) is unsupported.', {
				code: 'UNSUPPORTED',
				context: { field: 'use_dora', value: true },
			})
		}
	}
	const bias = value['bias']
	if (!isString(bias)) {
		throw new InferError('The PEFT adapter configuration requires a string bias.', {
			code: 'FORMAT',
			context: { field: 'bias' },
		})
	}
	if (bias !== 'none') {
		throw new InferError(
			`The PEFT adapter declares bias ${quoteFaultText(bias)}; only "none" is supported.`,
			{ code: 'UNSUPPORTED', context: { field: 'bias', value: bias } },
		)
	}
	const rank = value['r']
	if (!isSafeInteger(rank) || rank < 1) {
		throw new InferError('The PEFT adapter rank r must be a positive integer.', {
			code: 'FORMAT',
			context: { field: 'r' },
		})
	}
	const alpha = value['lora_alpha']
	if (!isFiniteNumber(alpha) || alpha <= 0) {
		throw new InferError('The PEFT adapter lora_alpha must be a positive finite number.', {
			code: 'FORMAT',
			context: { field: 'lora_alpha' },
		})
	}
	const modules = value['target_modules']
	if (
		!isArray(modules) ||
		modules.length === 0 ||
		!modules.every((entry): entry is string => isString(entry) && entry.length > 0)
	) {
		throw new InferError('The PEFT adapter target_modules must be a non-empty list of strings.', {
			code: 'FORMAT',
			context: { field: 'target_modules' },
		})
	}
	const taskType = Object.hasOwn(value, 'task_type') ? value['task_type'] : undefined
	if (taskType !== undefined && !isString(taskType)) {
		throw new InferError('The PEFT adapter field task_type must be a string when present.', {
			code: 'FORMAT',
			context: { field: 'task_type' },
		})
	}
	const baseModel = Object.hasOwn(value, 'base_model_name_or_path')
		? value['base_model_name_or_path']
		: undefined
	if (baseModel !== undefined && !isString(baseModel)) {
		throw new InferError(
			'The PEFT adapter field base_model_name_or_path must be a string when present.',
			{ code: 'FORMAT', context: { field: 'base_model_name_or_path' } },
		)
	}
	return {
		peft_type: 'LORA',
		r: rank,
		lora_alpha: alpha,
		target_modules: [...modules],
		bias: 'none',
		...(Object.hasOwn(value, 'use_rslora') ? { use_rslora: false } : {}),
		...(Object.hasOwn(value, 'use_dora') ? { use_dora: false } : {}),
		...(taskType === undefined ? {} : { task_type: taskType }),
		...(baseModel === undefined ? {} : { base_model_name_or_path: baseModel }),
	}
}

/**
 * Encodes single-precision float values to little-endian `F32`, IEEE 754 `F16`, or round-to-nearest-even
 * `BF16` bytes.
 *
 * @remarks
 * Uses `@orkestrel/infer`'s `narrowHalf` for `F16` conversion and IEEE 754 round-to-nearest-ties-to-even
 * for `BF16` conversion.
 *
 * @param values - The single-precision values to encode
 * @param format - The target safetensors dtype (`'F32'`, `'F16'`, or `'BF16'`)
 * @returns The encoded little-endian bytes
 *
 * @example
 * ```ts
 * encodeSafetensorsValues(Float32Array.of(1.5), 'BF16').length // 2
 * ```
 */
export function encodeSafetensorsValues(
	values: Float32Array,
	format: SafetensorsFormat,
): Uint8Array<ArrayBuffer> {
	if (format === 'F32') {
		const out = new Uint8Array(values.byteLength)
		if (new Uint16Array(Uint8Array.of(1, 0).buffer)[0] === 1) {
			out.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength))
		} else {
			const view = new DataView(out.buffer)
			for (let index = 0; index < values.length; index += 1) {
				view.setFloat32(4 * index, values[index] ?? 0, true)
			}
		}
		return out
	}
	const words = new Uint32Array(values.buffer, values.byteOffset, values.length)
	const out = new Uint8Array(values.length * 2)
	const view = new DataView(out.buffer)
	if (format === 'F16') {
		for (let index = 0; index < values.length; index += 1) {
			view.setUint16(2 * index, narrowHalf(words[index] ?? 0), true)
		}
		return out
	}
	for (let index = 0; index < values.length; index += 1) {
		const bits = words[index] ?? 0
		const isNaN = (bits & 0x7f80_0000) === 0x7f80_0000 && (bits & 0x007f_ffff) !== 0
		const encoded = isNaN
			? ((bits >>> 16) | 0x0040) & 0xffff
			: ((bits + (0x7fff + ((bits >>> 16) & 1))) >>> 16) & 0xffff
		view.setUint16(2 * index, encoded, true)
	}
	return out
}

/**
 * Encodes single-precision weights into GGUF `Q8_0` blocks (34 bytes per 32-element block: a
 * little-endian IEEE 754 binary16 scale followed by 32 signed 8-bit quants).
 *
 * @remarks
 * Uses `@orkestrel/infer`'s `narrowHalf`, `widenHalf`, and `roundAway` so blocks match `GGUF_BLOCKS.Q8_0`
 * and decode identically through `widenTensor(bytes, 'Q8_0')` and llama.cpp's `dequantize_row_q8_0`.
 * Throws `InferError` with code `ARGUMENT` when `values.length` is not divisible by 32 or any value
 * is non-finite.
 *
 * @param values - The finite single-precision weights (length divisible by 32)
 * @returns The encoded `Q8_0` bytes
 *
 * @example
 * ```ts
 * encodeQ80Values(new Float32Array(32).fill(1)).length // 34
 * ```
 */
export function encodeQ80Values(values: Float32Array): Uint8Array<ArrayBuffer> {
	const { elements, bytes: blockBytes } = GGUF_BLOCKS.Q8_0
	if (values.length % elements !== 0) {
		throw new InferError(
			`A Q8_0 tensor holds a multiple of ${elements} values; it received ${values.length}.`,
			{ code: 'ARGUMENT', context: { format: 'Q8_0', values: values.length, block: elements } },
		)
	}
	const blocks = values.length / elements
	const out = new Uint8Array(blocks * blockBytes)
	const view = new DataView(out.buffer)
	const scratch = new Float32Array(1)
	const scratchBits = new Uint32Array(scratch.buffer)
	for (let block = 0; block < blocks; block += 1) {
		const valueOffset = block * elements
		let amax = 0
		for (let index = 0; index < elements; index += 1) {
			const value = values[valueOffset + index] ?? 0
			if (!Number.isFinite(value)) {
				throw new InferError(
					`The Q8_0 value at index ${valueOffset + index} must be finite; it received ${String(value)}.`,
					{ code: 'ARGUMENT', context: { format: 'Q8_0', index: valueOffset + index } },
				)
			}
			const magnitude = Math.abs(value)
			if (magnitude > amax) amax = magnitude
		}
		const rawScale = Math.fround(amax / 127)
		scratch[0] = rawScale > 65_504 ? 65_504 : rawScale
		const dBits = narrowHalf(scratchBits[0] ?? 0)
		const halfScale = widenHalf(dBits)
		const inverse = halfScale === 0 ? 0 : Math.fround(1 / halfScale)
		const outOffset = block * blockBytes
		view.setUint16(outOffset, dBits, true)
		for (let index = 0; index < elements; index += 1) {
			const value = values[valueOffset + index] ?? 0
			const quantized =
				inverse === 0 ? 0 : Math.max(-128, Math.min(127, roundAway(Math.fround(value * inverse))))
			view.setInt8(outOffset + 2 + index, quantized)
		}
	}
	return out
}

/**
 * Encodes single-precision weights into GGUF `Q4_K` superblocks (144 bytes per 256-element block:
 * binary16 superblock scale `d`, binary16 minimum scale `dmin`, 12 packed bytes of 6-bit sub-block
 * scales and minimums, and 128 bytes of 4-bit nibbles).
 *
 * @remarks
 * Uses 1-step least-squares scale and minimum refinement per 32-element sub-block and packs scales
 * and nibbles to match `@orkestrel/infer`'s `decodeQ4K` and llama.cpp's `dequantize_row_q4_K`.
 * Throws `InferError` with code `ARGUMENT` when `values.length` is not divisible by 256 or any value
 * is non-finite.
 *
 * @param values - The finite single-precision weights (length divisible by 256)
 * @returns The encoded `Q4_K` bytes
 *
 * @example
 * ```ts
 * encodeQ4KValues(new Float32Array(256).fill(1)).length // 144
 * ```
 */
export function encodeQ4KValues(values: Float32Array): Uint8Array<ArrayBuffer> {
	const { elements, bytes: blockBytes } = GGUF_BLOCKS.Q4_K
	if (values.length % elements !== 0) {
		throw new InferError(
			`A Q4_K tensor holds a multiple of ${elements} values; it received ${values.length}.`,
			{ code: 'ARGUMENT', context: { format: 'Q4_K', values: values.length, block: elements } },
		)
	}
	const blocks = values.length / elements
	const out = new Uint8Array(blocks * blockBytes)
	const view = new DataView(out.buffer)
	const rawScales = new Float64Array(8)
	const rawMins = new Float64Array(8)
	const quantizedScales = new Uint8Array(8)
	const quantizedMins = new Uint8Array(8)
	const quants = new Uint8Array(elements)
	const scratch = new Float32Array(1)
	const scratchBits = new Uint32Array(scratch.buffer)
	for (let block = 0; block < blocks; block += 1) {
		const valueOffset = block * elements
		let maxScale = 0
		let maxMin = 0
		for (let sub = 0; sub < 8; sub += 1) {
			const subOffset = valueOffset + sub * 32
			let actualMin = Number.POSITIVE_INFINITY
			let actualMax = Number.NEGATIVE_INFINITY
			for (let lane = 0; lane < 32; lane += 1) {
				const value = values[subOffset + lane] ?? 0
				if (!Number.isFinite(value)) {
					throw new InferError(
						`The Q4_K value at index ${subOffset + lane} must be finite; it received ${String(value)}.`,
						{ code: 'ARGUMENT', context: { format: 'Q4_K', index: subOffset + lane } },
					)
				}
				if (value < actualMin) actualMin = value
				if (value > actualMax) actualMax = value
			}
			const low = actualMin < 0 ? actualMin : 0
			const span = actualMax - low
			if (span <= 0) {
				rawScales[sub] = 0
				rawMins[sub] = -low
			} else {
				const baseScale = span / 15
				const baseMin = -low
				let sumX = 0
				let sumQ = 0
				let sumQ2 = 0
				let sumXQ = 0
				for (let lane = 0; lane < 32; lane += 1) {
					const value = values[subOffset + lane] ?? 0
					const nibble = Math.max(0, Math.min(15, roundAway((value + baseMin) / baseScale)))
					sumX += value
					sumQ += nibble
					sumQ2 += nibble * nibble
					sumXQ += value * nibble
				}
				const denom = 32 * sumQ2 - sumQ * sumQ
				if (denom > 0) {
					const candidateScale = (32 * sumXQ - sumX * sumQ) / denom
					const candidateMin = (candidateScale * sumQ - sumX) / 32
					if (candidateScale > 0 && candidateMin >= 0) {
						rawScales[sub] = candidateScale
						rawMins[sub] = candidateMin
					} else if (candidateMin < 0 && sumQ2 > 0 && sumXQ > 0) {
						rawScales[sub] = sumXQ / sumQ2
						rawMins[sub] = 0
					} else {
						rawScales[sub] = baseScale
						rawMins[sub] = baseMin
					}
				} else {
					rawScales[sub] = baseScale
					rawMins[sub] = baseMin
				}
			}
			const subScale = rawScales[sub] ?? 0
			const subMin = rawMins[sub] ?? 0
			if (subScale > maxScale) maxScale = subScale
			if (subMin > maxMin) maxMin = subMin
		}
		const dRaw = Math.fround(maxScale / 63)
		scratch[0] = dRaw > 65_504 ? 65_504 : dRaw
		const dBits = narrowHalf(scratchBits[0] ?? 0)
		const d = widenHalf(dBits)
		const dminRaw = Math.fround(maxMin / 63)
		scratch[0] = dminRaw > 65_504 ? 65_504 : dminRaw
		const dminBits = narrowHalf(scratchBits[0] ?? 0)
		const dmin = widenHalf(dminBits)
		for (let sub = 0; sub < 8; sub += 1) {
			const sc = d > 0 ? Math.max(0, Math.min(63, roundAway((rawScales[sub] ?? 0) / d))) : 0
			const mn = dmin > 0 ? Math.max(0, Math.min(63, roundAway((rawMins[sub] ?? 0) / dmin))) : 0
			quantizedScales[sub] = sc
			quantizedMins[sub] = mn
			const step = Math.fround(d * sc)
			const shift = Math.fround(dmin * mn)
			const subOffset = valueOffset + sub * 32
			for (let lane = 0; lane < 32; lane += 1) {
				const value = values[subOffset + lane] ?? 0
				quants[sub * 32 + lane] =
					step > 0 ? Math.max(0, Math.min(15, roundAway((value + shift) / step))) : 0
			}
		}
		const outOffset = block * blockBytes
		view.setUint16(outOffset, dBits, true)
		view.setUint16(outOffset + 2, dminBits, true)
		for (let group = 0; group < 4; group += 1) {
			const scLo = quantizedScales[group] ?? 0
			const scHi = quantizedScales[group + 4] ?? 0
			const minLo = quantizedMins[group] ?? 0
			const minHi = quantizedMins[group + 4] ?? 0
			out[outOffset + 4 + group] = (scLo & 63) | ((scHi >>> 4) << 6)
			out[outOffset + 8 + group] = (minLo & 63) | ((minHi >>> 4) << 6)
			out[outOffset + 12 + group] = (scHi & 0xf) | ((minHi & 0xf) << 4)
		}
		for (let run = 0; run < 4; run += 1) {
			for (let lane = 0; lane < 32; lane += 1) {
				const low = quants[run * 64 + lane] ?? 0
				const high = quants[run * 64 + 32 + lane] ?? 0
				out[outOffset + 16 + run * 32 + lane] = (low & 0xf) | ((high & 0xf) << 4)
			}
		}
	}
	return out
}

/**
 * Encodes a single-precision tensor strip into an admitted `mergeGGUF` output format (`'F32'`,
 * `'BF16'`, `'Q8_0'`, or `'Q4_K'`).
 *
 * @remarks
 * Refuses a non-finite value, and a finite value that `'BF16'` rounds to an infinity, with the
 * `ARGUMENT` code, so no encoded tensor decodes to a non-finite weight.
 *
 * @param values - The single-precision values to encode
 * @param format - The target merged GGUF format
 * @returns The encoded little-endian tensor bytes
 *
 * @example
 * ```ts
 * encodeGGUFValues(new Float32Array(32).fill(1), 'Q8_0').length // 34
 * ```
 */
export function encodeGGUFValues(
	values: Float32Array,
	format: MergeGGUFFormat,
): Uint8Array<ArrayBuffer> {
	if (format === 'Q8_0') return encodeQ80Values(values)
	if (format === 'Q4_K') return encodeQ4KValues(values)
	const bytes = encodeSafetensorsValues(values, format)
	const index = widenTensor(bytes, format).findIndex((value) => !Number.isFinite(value))
	if (index !== -1) {
		throw new InferError(
			`The value ${String(values[index])} at index ${index} is not finite when stored as ${format}.`,
			{ code: 'ARGUMENT', context: { format, index } },
		)
	}
	return bytes
}

/**
 * Permutes `heads` head blocks of `block` floats across `outer` outer slices between Hugging Face
 * grouped order (`[keys, heads / keys]`) and GGUF tiled order (`[heads / keys, keys]`).
 *
 * @remarks
 * If `tiled` is `true`, maps Hugging Face grouped order to GGUF tiled order; if `false`, maps GGUF
 * tiled order back to Hugging Face grouped order. When `heads === keys`, returns a fresh copy with
 * identity order. Thrown with the `ARGUMENT` code when dimensions are invalid or inconsistent.
 *
 * @param values - The flat single-precision tensor slice of length `outer * heads * block`
 * @param outer - The number of outer rows preceding the head axis
 * @param heads - The number of value heads (`delta.values`)
 * @param keys - The number of key heads dividing `heads` (`delta.keys`)
 * @param block - The number of contiguous floats inside each head block
 * @param tiled - If `true`, converts grouped to tiled order; if `false`, converts tiled to grouped order
 * @returns The permuted single-precision array
 *
 * @example
 * ```ts
 * Array.from(permuteHeadBlocks(Float32Array.of(0, 1, 2, 3), 1, 4, 2, 1, true)) // [0, 2, 1, 3]
 * ```
 */
export function permuteHeadBlocks(
	values: Float32Array,
	outer: number,
	heads: number,
	keys: number,
	block: number,
	tiled: boolean,
): Float32Array<ArrayBuffer> {
	if (
		!isSafeInteger(outer) ||
		outer < 1 ||
		!isSafeInteger(heads) ||
		heads < 1 ||
		!isSafeInteger(keys) ||
		keys < 1 ||
		!isSafeInteger(block) ||
		block < 1 ||
		heads % keys !== 0 ||
		values.length !== outer * heads * block
	) {
		throw new InferError(
			'The head permutation extents are invalid for the supplied tensor slice.',
			{
				code: 'ARGUMENT',
				context: { outer, heads, keys, block, length: values.length },
			},
		)
	}
	if (heads === keys) return Float32Array.from(values)
	const ratio = heads / keys
	const out = new Float32Array(values.length)
	const sliceStride = heads * block
	for (let row = 0; row < outer; row += 1) {
		const rowOffset = row * sliceStride
		for (let dstHead = 0; dstHead < heads; dstHead += 1) {
			const srcHead = tiled
				? (dstHead % keys) * ratio + Math.floor(dstHead / keys)
				: (dstHead % ratio) * keys + Math.floor(dstHead / ratio)
			const srcStart = rowOffset + srcHead * block
			const dstStart = rowOffset + dstHead * block
			for (let offset = 0; offset < block; offset += 1) {
				out[dstStart + offset] = values[srcStart + offset] ?? 0
			}
		}
	}
	return out
}

/**
 * Permutes one Qwen3.5 Gated DeltaNet `AdapterPair` between Hugging Face grouped value-head order
 * and GGUF tiled value-head order when `architecture.delta.values !== architecture.delta.keys`.
 *
 * @remarks
 * Permutes `up` output rows on the `attn_qkv` value slice, `attn_gate`, `ssm_alpha`, and
 * `ssm_beta`, and permutes `down` input columns on `ssm_out`. Returns `pair` unchanged when
 * `architecture` omits `delta`, when `delta.values === delta.keys`, or when `pair.target` is an
 * attention or feed-forward target. Thrown with the `BINDING` code when a DeltaNet target's extents
 * disagree with `architecture.delta`.
 *
 * @param pair - The LoRA adapter pair
 * @param architecture - Optional base architecture carrying `delta` head counts
 * @param tiled - If `true`, converts Hugging Face grouped order to GGUF tiled order; if `false`, the inverse
 * @returns The permuted pair, or `pair` unchanged when identity applies
 *
 * @example
 * ```ts
 * permuteDeltaPair(pair, undefined, true) === pair // true
 * ```
 */
export function permuteDeltaPair(
	pair: AdapterPair,
	architecture: Architecture | undefined,
	tiled: boolean,
): AdapterPair {
	const delta = architecture?.delta
	if (delta === undefined || delta.values === delta.keys) return pair
	const { keys, values, head } = delta
	if (
		!isSafeInteger(keys) ||
		keys < 1 ||
		!isSafeInteger(values) ||
		values < 1 ||
		values % keys !== 0 ||
		!isSafeInteger(head) ||
		head < 1
	) {
		throw new InferError('The delta architecture head counts are invalid for permutation.', {
			code: 'FORMAT',
			context: { keys, values, head },
		})
	}
	if (pair.target === 'attn_qkv') {
		const prefixRows = 2 * keys * head
		const expectedRows = prefixRows + values * head
		if (pair.rows !== expectedRows) {
			throw new InferError(
				`The attn_qkv pair ${quoteFaultText(pair.name)} has ${pair.rows} rows; expected ${expectedRows}.`,
				{ code: 'BINDING', context: { name: pair.name, rows: pair.rows, expected: expectedRows } },
			)
		}
		const prefixFloats = prefixRows * pair.rank
		const valueSlice = permuteHeadBlocks(
			pair.up.subarray(prefixFloats),
			1,
			values,
			keys,
			head * pair.rank,
			tiled,
		)
		const up = new Float32Array(pair.up.length)
		up.set(pair.up.subarray(0, prefixFloats), 0)
		up.set(valueSlice, prefixFloats)
		return { ...pair, up }
	}
	if (pair.target === 'attn_gate') {
		const expectedRows = values * head
		if (pair.rows !== expectedRows) {
			throw new InferError(
				`The attn_gate pair ${quoteFaultText(pair.name)} has ${pair.rows} rows; expected ${expectedRows}.`,
				{ code: 'BINDING', context: { name: pair.name, rows: pair.rows, expected: expectedRows } },
			)
		}
		return {
			...pair,
			up: permuteHeadBlocks(pair.up, 1, values, keys, head * pair.rank, tiled),
		}
	}
	if (pair.target === 'ssm_alpha' || pair.target === 'ssm_beta') {
		if (pair.rows !== values) {
			throw new InferError(
				`The ${pair.target} pair ${quoteFaultText(pair.name)} has ${pair.rows} rows; expected ${values}.`,
				{ code: 'BINDING', context: { name: pair.name, rows: pair.rows, expected: values } },
			)
		}
		return {
			...pair,
			up: permuteHeadBlocks(pair.up, 1, values, keys, pair.rank, tiled),
		}
	}
	if (pair.target === 'ssm_out') {
		const expectedColumns = values * head
		if (pair.columns !== expectedColumns) {
			throw new InferError(
				`The ssm_out pair ${quoteFaultText(pair.name)} has ${pair.columns} columns; expected ${expectedColumns}.`,
				{
					code: 'BINDING',
					context: { name: pair.name, columns: pair.columns, expected: expectedColumns },
				},
			)
		}
		return {
			...pair,
			down: permuteHeadBlocks(pair.down, pair.rank, values, keys, head, tiled),
		}
	}
	return pair
}

/**
 * Reorders rows of a GGUF adjacent-pair rotary projection back into Hugging Face split-half
 * order, inverting `@orkestrel/infer`'s `interleaveRotary`.
 *
 * @remarks
 * Maps GGUF row `2j` and `2j + 1` inside each head of size `head` back to split-half rows `j` and
 * `j + head / 2`. Thrown with the `ARGUMENT` code when `heads`, `row`, or `bytes.length` do not
 * split cleanly into `heads` heads of an even row count.
 *
 * @param bytes - The row-major GGUF projection bytes
 * @param heads - The number of heads the rows split into
 * @param row - The byte length of one row
 * @returns A fresh array of the deinterleaved rows
 *
 * @example
 * ```ts
 * Array.from(deinterleaveRotary(Uint8Array.of(0, 2, 1, 3), 1, 1)) // [0, 1, 2, 3]
 * ```
 */
export function deinterleaveRotary(
	bytes: Uint8Array,
	heads: number,
	row: number,
): Uint8Array<ArrayBuffer> {
	if (!isSafeInteger(heads) || heads < 1 || !isSafeInteger(row) || row < 1) {
		throw new InferError(
			`A rotary projection requires positive integer heads (${heads}) and row byte width (${row}).`,
			{ code: 'ARGUMENT', context: { bytes: bytes.length, heads, row } },
		)
	}
	const rows = bytes.length / row
	const head = rows / heads
	if (!Number.isInteger(rows) || !Number.isInteger(head) || head < 2 || head % 2 !== 0) {
		throw new InferError(
			`A rotary projection of ${bytes.length} bytes in rows of ${row} does not split into ${heads} heads of an even size.`,
			{ code: 'ARGUMENT', context: { bytes: bytes.length, heads, row } },
		)
	}
	const half = head / 2
	const reordered = new Uint8Array(bytes.length)
	for (let index = 0; index < rows; index += 1) {
		const within = index % head
		const destination = index - within + (within % 2) * half + Math.floor(within / 2)
		reordered.set(bytes.subarray(index * row, (index + 1) * row), destination * row)
	}
	return reordered
}

/**
 * Permutes `up` output rows of one rotary-interleaved `attn_q` or `attn_k` `AdapterPair` between
 * Hugging Face split-half order and GGUF adjacent-pair order.
 *
 * @remarks
 * Uses `@orkestrel/infer`'s `interleaveRotary` when `interleaved` is `true` (PEFT to GGUF) and
 * `deinterleaveRotary` when `interleaved` is `false` (GGUF to PEFT or safetensors merge), with
 * `architecture.queries` heads on `attn_q` and `architecture.groups` heads on `attn_k`. Returns
 * `pair` unchanged when `architecture` is absent, when the family is non-interleaved (`qwen35`),
 * or when `pair.target` is neither `attn_q` nor `attn_k`. Thrown with the `BINDING` code when
 * `pair.rows` disagrees with `heads * architecture.head`.
 *
 * @param pair - The LoRA adapter pair
 * @param architecture - Optional base architecture carrying rotary head counts
 * @param interleaved - If `true`, converts Hugging Face split-half to GGUF interleaved order; if `false`, the inverse
 * @returns The permuted pair, or `pair` unchanged when no rotary permutation applies
 *
 * @example
 * ```ts
 * permuteRotaryPair(pair, undefined, true) === pair // true
 * ```
 */
export function permuteRotaryPair(
	pair: AdapterPair,
	architecture: Architecture | undefined,
	interleaved: boolean,
): AdapterPair {
	if (architecture === undefined || !ARCHITECTURE_FAMILIES[architecture.family].interleaved) {
		return pair
	}
	if (pair.target !== 'attn_q' && pair.target !== 'attn_k') return pair
	const heads = pair.target === 'attn_q' ? architecture.queries : architecture.groups
	const expectedRows = heads * architecture.head
	if (pair.rows !== expectedRows) {
		throw new InferError(
			`The ${pair.target} pair ${quoteFaultText(pair.name)} has ${pair.rows} rows; expected ${expectedRows}.`,
			{ code: 'BINDING', context: { name: pair.name, rows: pair.rows, expected: expectedRows } },
		)
	}
	const upBytes = new Uint8Array(pair.up.buffer, pair.up.byteOffset, pair.up.byteLength)
	const rowBytes = pair.rank * 4
	const reordered = interleaved
		? interleaveRotary(upBytes, heads, rowBytes)
		: deinterleaveRotary(upBytes, heads, rowBytes)
	return { ...pair, up: new Float32Array(reordered.buffer) }
}

/**
 * Refuses omitting `architecture` when an adapter targets layout-sensitive projections requiring
 * head counts: `llama` rotary projections (`attn_q`, `attn_k`) or `qwen35` DeltaNet projections
 * (`attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_out`).
 *
 * @remarks
 * Prevents silent row-order corruption when converting between GGUF and Hugging Face PEFT or
 * merging into Hugging Face safetensors. A family whose `ARCHITECTURE_FAMILIES` entry is
 * `interleaved`, `granitemoe` included, is checked as `llama` is. Thrown with the `ARGUMENT` code
 * when `architecture` is absent and any target in `targets` requires head-layout metadata.
 *
 * @param family - The decoder architecture family
 * @param targets - The LoRA targets present in the adapter
 * @param architecture - Optional base architecture supplied by the caller
 *
 * @example
 * ```ts
 * checkAdapterArchitecture('llama', ['ffn_down'], undefined)
 * ```
 */
export function checkAdapterArchitecture(
	family: ArchitectureFamily,
	targets: readonly AdapterTarget[],
	architecture: Architecture | undefined,
): void {
	if (architecture !== undefined) return
	const sensitive: readonly AdapterTarget[] = ARCHITECTURE_FAMILIES[family].interleaved
		? ['attn_q', 'attn_k']
		: ['attn_qkv', 'attn_gate', 'ssm_alpha', 'ssm_beta', 'ssm_out']
	const requiredTarget = targets.find((target) => sensitive.includes(target))
	if (requiredTarget !== undefined) {
		throw new InferError(
			`Converting or merging ${quoteFaultText(family)} target ${quoteFaultText(requiredTarget)} requires the base architecture option to preserve head layout.`,
			{ code: 'ARGUMENT', context: { family, target: requiredTarget } },
		)
	}
}

/**
 * Refuses a Hugging Face PEFT or safetensors route for a decoder family that `PEFT_TARGET_SPECS`
 * admits for no target, or for any 3D expert-stacked pair or section entry.
 *
 * @remarks
 * Admits a family only when some `PEFT_TARGET_SPECS` entry lists it, which holds for `llama` and
 * `qwen35` and not for `granitemoe`. A target carrying `experts` has no Hugging Face PEFT or
 * safetensors layout here. Thrown with the `UNSUPPORTED` code, naming GGUF as the supported route,
 * when the family is not admitted or any entry in `targets` carries `experts`.
 *
 * @param family - The decoder architecture family
 * @param targets - The adapter pairs or section entries to check for an `experts` count. Default: `[]`
 *
 * @example
 * ```ts
 * checkPEFTFamily('llama', adapter.pairs)
 * ```
 */
export function checkPEFTFamily(
	family: ArchitectureFamily,
	targets: ReadonlyArray<{ readonly experts?: number }> = [],
): void {
	const admitted = ADAPTER_TARGETS.some(
		(target) => PEFT_TARGET_SPECS[target]?.families.includes(family) ?? false,
	)
	if (!admitted) {
		throw new InferError(
			`The ${quoteFaultText(family)} family has no Hugging Face PEFT or safetensors route; use GGUF.`,
			{ code: 'UNSUPPORTED', context: { family } },
		)
	}
	const stacked = targets.find((target) => target.experts !== undefined)
	if (stacked !== undefined) {
		throw new InferError(
			`A 3D expert-stacked target has no Hugging Face PEFT or safetensors route for ${quoteFaultText(family)}; use GGUF.`,
			{ code: 'UNSUPPORTED', context: { family, experts: stacked.experts } },
		)
	}
}

/**
 * Adds a scaled LoRA delta `factor * (up[rowStart..rowStart+rowCount) @ down)` into one row strip
 * of a widened base weight matrix, accumulating in double precision and rounding each element with
 * `Math.fround`.
 *
 * @remarks
 * Operates on one strip at a time so streaming merges keep peak memory bounded independent of model
 * size. For a 3D expert pair, `expert` selects the expert-major slice of `down` at offset
 * `expert * rank * columns` and of `up` at offset `expert * rows * rank`, and the strip's rows
 * count within that expert's matrix. Thrown with the `ARGUMENT` code when strip extents, `factor`,
 * or `expert` are invalid, and when a merged weight is NaN or past the single-precision range.
 *
 * @param base - The widened base strip of length `rowCount * pair.columns`
 * @param pair - The LoRA adapter pair in the base matrix's layout
 * @param rowStart - The zero-based first output row in the expert's base matrix
 * @param rowCount - The number of rows in `base`
 * @param factor - The effective LoRA scale `scale * (pair.alpha / pair.rank)`
 * @param expert - The zero-based expert index, below `pair.experts ?? 1`. Default: `0`
 * @returns The merged single-precision strip
 *
 * @example
 * ```ts
 * addLoRAStrip(Float32Array.of(1, 2), pair, 0, 1, 1)
 * ```
 */
export function addLoRAStrip(
	base: Float32Array,
	pair: AdapterPair,
	rowStart: number,
	rowCount: number,
	factor: number,
	expert = 0,
): Float32Array<ArrayBuffer> {
	const { columns, rows, rank, down, up } = pair
	const experts = pair.experts ?? 1
	if (
		!isSafeInteger(rowStart) ||
		rowStart < 0 ||
		!isSafeInteger(rowCount) ||
		rowCount < 1 ||
		rowStart + rowCount > rows ||
		base.length !== rowCount * columns ||
		!isFiniteNumber(factor) ||
		!isSafeInteger(expert) ||
		expert < 0 ||
		expert >= experts
	) {
		throw new InferError('The LoRA merge strip extents, factor, or expert are invalid.', {
			code: 'ARGUMENT',
			context: { rowStart, rowCount, rows, columns, length: base.length, factor, expert, experts },
		})
	}
	const downStart = expert * rank * columns
	const upStart = expert * rows * rank
	const out = new Float32Array(base.length)
	for (let localRow = 0; localRow < rowCount; localRow += 1) {
		const upOffset = upStart + (rowStart + localRow) * rank
		const rowOffset = localRow * columns
		for (let column = 0; column < columns; column += 1) {
			let dot = 0
			for (let inner = 0; inner < rank; inner += 1) {
				dot += (up[upOffset + inner] ?? 0) * (down[downStart + inner * columns + column] ?? 0)
			}
			const value = Math.fround((base[rowOffset + column] ?? 0) + factor * dot)
			if (!Number.isFinite(value)) {
				throw new InferError(
					`The merged weight of ${quoteFaultText(pair.name)} at row ${rowStart + localRow}, column ${column} is ${value}; it must be finite.`,
					{
						code: 'ARGUMENT',
						context: { name: pair.name, expert, row: rowStart + localRow, column },
					},
				)
			}
			out[rowOffset + column] = value
		}
	}
	return out
}

/**
 * Serializes tensor entries and optional string metadata into one safetensors binary buffer.
 *
 * @remarks
 * Validates unique non-empty tensor names, admitted `SAFETENSORS_FORMATS` dtypes, non-negative
 * integer shapes, exact byte lengths, and the `SAFETENSORS_HEADER_LIMIT` header ceiling. Refuses
 * invalid entries with the `ARGUMENT` code.
 *
 * @param entries - The ordered tensors to serialize
 * @param metadata - Optional `__metadata__` string map stored in the safetensors header
 * @returns The serialized safetensors file bytes
 *
 * @example
 * ```ts
 * buildSafetensors([{ name: 'w', format: 'F32', shape: [1, 2], bytes: new Uint8Array(8) }]).length > 8 // true
 * ```
 */
export function buildSafetensors(
	entries: readonly SafetensorsWriteEntry[],
	metadata?: Readonly<Record<string, string>>,
): Uint8Array<ArrayBuffer> {
	const seen = new Set<string>()
	const layout: Array<{
		readonly name: string
		readonly format: SafetensorsFormat
		readonly shape: readonly number[]
		readonly bytes: Uint8Array
		readonly start: number
		readonly end: number
	}> = []
	let dataLength = 0
	for (let index = 0; index < entries.length; index += 1) {
		const entry = entries[index]
		if (entry === undefined) continue
		if (!isString(entry.name) || entry.name.length === 0 || entry.name === '__metadata__') {
			throw new InferError(
				`The safetensors tensor name ${quoteFaultText(entry.name)} is invalid.`,
				{
					code: 'ARGUMENT',
					context: { name: entry.name },
				},
			)
		}
		if (seen.has(entry.name)) {
			throw new InferError(
				`The safetensors tensor name ${quoteFaultText(entry.name)} is duplicated.`,
				{
					code: 'ARGUMENT',
					context: { name: entry.name },
				},
			)
		}
		seen.add(entry.name)
		if (!SAFETENSORS_FORMATS.some((admitted) => admitted === entry.format)) {
			throw new InferError(
				`The safetensors tensor ${quoteFaultText(entry.name)} declares unsupported format ${quoteFaultText(entry.format)}.`,
				{ code: 'ARGUMENT', context: { name: entry.name, format: entry.format } },
			)
		}
		if (
			!isArray(entry.shape) ||
			!entry.shape.every((extent) => isSafeInteger(extent) && extent >= 0)
		) {
			throw new InferError(
				`The safetensors tensor ${quoteFaultText(entry.name)} carries an invalid shape.`,
				{ code: 'ARGUMENT', context: { name: entry.name } },
			)
		}
		const elements = entry.shape.reduce((product, extent) => product * extent, 1)
		const expectedBytes = elements * GGUF_BLOCKS[entry.format].bytes
		if (!isSafeInteger(expectedBytes) || entry.bytes.byteLength !== expectedBytes) {
			throw new InferError(
				`The safetensors tensor ${quoteFaultText(entry.name)} carries ${entry.bytes.byteLength} bytes; expected ${expectedBytes}.`,
				{
					code: 'ARGUMENT',
					context: { name: entry.name, actual: entry.bytes.byteLength, expected: expectedBytes },
				},
			)
		}
		const start = dataLength
		const end = start + expectedBytes
		dataLength = end
		layout.push({
			name: entry.name,
			format: entry.format,
			shape: [...entry.shape],
			bytes: entry.bytes,
			start,
			end,
		})
	}
	const headerEntries: Array<readonly [string, unknown]> = []
	if (metadata !== undefined) {
		const metaPairs = Object.entries(metadata)
		if (!metaPairs.every(([, value]) => isString(value))) {
			throw new InferError('Safetensors __metadata__ values must be strings.', { code: 'ARGUMENT' })
		}
		if (metaPairs.length > 0) {
			headerEntries.push(['__metadata__', Object.fromEntries(metaPairs)])
		}
	}
	for (const item of layout) {
		headerEntries.push([
			item.name,
			{ dtype: item.format, shape: item.shape, data_offsets: [item.start, item.end] },
		])
	}
	const headerBytes = UTF8_ENCODER.encode(JSON.stringify(Object.fromEntries(headerEntries)))
	if (headerBytes.byteLength > SAFETENSORS_HEADER_LIMIT) {
		throw new InferError(
			`The safetensors header spans ${headerBytes.byteLength} bytes, past the ${SAFETENSORS_HEADER_LIMIT}-byte limit.`,
			{ code: 'ARGUMENT', context: { length: headerBytes.byteLength } },
		)
	}
	const total = 8 + headerBytes.byteLength + dataLength
	const out = new Uint8Array(total)
	new DataView(out.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true)
	out.set(headerBytes, 8)
	const dataStart = 8 + headerBytes.byteLength
	for (const item of layout) {
		out.set(item.bytes, dataStart + item.start)
	}
	return out
}

/**
 * Serializes validated LoRA adapter options or an `AdapterInterface` into GGUF v3 adapter bytes
 * readable by `@orkestrel/infer`'s `readAdapter`.
 *
 * @remarks
 * Writes `general.type = "adapter"`, `adapter.type = "lora"`, `general.architecture`,
 * `adapter.lora.alpha`, optional `orkestrel.base`, and `.lora_a` (`[columns, rank]`) and `.lora_b`
 * (`[rank, rows]`) tensors stored in `format` and aligned to `GGUF_ALIGNMENT`, each with a trailing
 * `experts` extent for a 3D expert pair.
 *
 * `'F32'` keeps every weight exactly, and `llama-server --lora` reads it. `'F16'` and `'BF16'` halve
 * the tensor bytes and round each weight to the nearest value, ties to even; `@orkestrel/infer`'s
 * `readAdapter` and `createAdapter` are the readers they are verified with.
 *
 * Refuses an unlisted `format`, a non-finite weight, and a finite weight that `format` rounds to an
 * infinity with the `ARGUMENT` code, and per-pair alpha drift with the `UNSUPPORTED` code.
 *
 * @param options - The validated adapter options or live adapter
 * @param format - Storage format for every LoRA tensor (`'F32'`, `'F16'`, or `'BF16'`). Default: `'F32'`
 * @returns The serialized GGUF v3 LoRA adapter bytes
 *
 * @example
 * ```ts
 * const bytes = buildAdapterGGUF(adapter, 'BF16')
 * ```
 */
export function buildAdapterGGUF(
	options: AdapterOptions | AdapterInterface,
	format: AdapterFormat = 'F32',
): Uint8Array<ArrayBuffer> {
	checkAdapterOptions(options)
	if (!ADAPTER_FORMATS.some((admitted) => admitted === format)) {
		throw new InferError(
			`The adapter format ${quoteFaultText(String(format))} must be "F32", "F16", or "BF16".`,
			{ code: 'ARGUMENT', context: { format } },
		)
	}
	const mismatchedAlpha = options.pairs.find((pair) => pair.alpha !== options.alpha)
	if (mismatchedAlpha !== undefined) {
		throw new InferError(
			`The adapter pair ${quoteFaultText(mismatchedAlpha.name)} carries alpha ${mismatchedAlpha.alpha}, differing from adapter alpha ${options.alpha}.`,
			{
				code: 'UNSUPPORTED',
				context: {
					name: mismatchedAlpha.name,
					pairAlpha: mismatchedAlpha.alpha,
					alpha: options.alpha,
				},
			},
		)
	}
	const ordered = [...options.pairs].toSorted(
		(left, right) =>
			left.layer - right.layer ||
			ADAPTER_TARGETS.indexOf(left.target) - ADAPTER_TARGETS.indexOf(right.target),
	)
	const metadata = new Map<string, GGUFValue>([
		[ADAPTER_KEYS.role, { encoding: 'string', value: 'adapter' }],
		[ADAPTER_KEYS.format, { encoding: 'string', value: 'lora' }],
		[GGUF_KEYS.architecture, { encoding: 'string', value: options.family }],
		[ADAPTER_KEYS.alpha, { encoding: 'float32', value: options.alpha }],
		...(options.base === undefined
			? []
			: [[ADAPTER_KEYS.base, { encoding: 'string', value: options.base }] as const]),
	])
	const items = ordered.flatMap((pair) => [
		{
			name: `${pair.name}.lora_a`,
			dimensions: computeStackedExtents([pair.columns, pair.rank], pair.experts),
			bytes: encodeSafetensorsValues(pair.down, format),
		},
		{
			name: `${pair.name}.lora_b`,
			dimensions: computeStackedExtents([pair.rank, pair.rows], pair.experts),
			bytes: encodeSafetensorsValues(pair.up, format),
		},
	])
	if (format !== 'F32') {
		for (const item of items) {
			const index = widenTensor(item.bytes, format).findIndex((value) => !Number.isFinite(value))
			if (index !== -1) {
				throw new InferError(
					`The adapter tensor ${quoteFaultText(item.name)} value at index ${index} rounds to an infinite ${format} value; store it as "F32".`,
					{ code: 'ARGUMENT', context: { name: item.name, format, index } },
				)
			}
		}
	}
	const tensors: GGUFTensor[] = []
	let offset = 0
	for (let index = 0; index < items.length; index += 1) {
		const item = items[index]
		if (item === undefined) continue
		tensors.push({
			name: item.name,
			dimensions: item.dimensions,
			format,
			offset,
		})
		offset = alignOffset(offset + item.bytes.byteLength, GGUF_ALIGNMENT)
	}
	const data = new Uint8Array(offset)
	for (let index = 0; index < items.length; index += 1) {
		const item = items[index]
		const tensor = tensors[index]
		if (item === undefined || tensor === undefined) continue
		data.set(item.bytes, tensor.offset)
	}
	return buildGGUF(metadata, tensors, data)
}

/**
 * Serializes validated LoRA adapter options or an `AdapterInterface` into a Hugging Face `PEFTBundle`
 * (`adapter_config.json` record and `adapter_model.safetensors` bytes).
 *
 * @remarks
 * Uses `PEFT_LAYERS_PREFIX` for `llama` and `PEFT_QWEN35_PREFIX` for `qwen35`, reverses each
 * 2-element GGUF dimension tuple to safetensors row-major shape (`[rank, columns]` and `[rows, rank]`),
 * deinterleaves `llama` `attn_q` and `attn_k` rotary `up` rows to Hugging Face split-half order,
 * and applies the inverse 4B value-head permutation when `conversion.architecture.delta` has
 * `values !== keys`. Refuses omitting `conversion.architecture` with `ARGUMENT` whenever `llama`
 * targets `attn_q`/`attn_k` or `qwen35` targets DeltaNet projections, refuses a family no
 * `PEFT_TARGET_SPECS` entry admits (`granitemoe`), any 3D expert pair, mixed ranks, or per-pair
 * alpha drift with `UNSUPPORTED`, and refuses family or target mismatches with `BINDING`.
 *
 * @param options - The validated adapter options or live adapter
 * @param conversion - Conversion context carrying `architecture` or `family`
 * @returns The serialized `PEFTBundle`
 *
 * @example
 * ```ts
 * const bundle = buildAdapterPEFT(adapter, { architecture })
 * bundle.config.peft_type // 'LORA'
 * ```
 */
export function buildAdapterPEFT(
	options: AdapterOptions | AdapterInterface,
	conversion: PEFTConversionOptions = {},
): PEFTBundle {
	checkAdapterOptions(options)
	checkPEFTFamily(options.family, options.pairs)
	if (conversion.family !== undefined && conversion.family !== options.family) {
		throw new InferError(
			`The conversion family ${quoteFaultText(conversion.family)} disagrees with adapter family ${quoteFaultText(options.family)}.`,
			{ code: 'BINDING', context: { expected: conversion.family, actual: options.family } },
		)
	}
	checkAdapterArchitecture(
		options.family,
		options.pairs.map((pair) => pair.target),
		conversion.architecture,
	)
	if (conversion.architecture !== undefined) {
		checkAdapterBinding(
			options instanceof Adapter ? options : new Adapter(options),
			conversion.architecture,
		)
	}
	const [firstPair] = options.pairs
	if (firstPair === undefined) {
		throw new InferError('The adapter holds no LoRA pairs.', { code: 'ARGUMENT' })
	}
	const rank = firstPair.rank
	const mismatchedRank = options.pairs.find((pair) => pair.rank !== rank)
	if (mismatchedRank !== undefined) {
		throw new InferError(
			`The adapter pair ${quoteFaultText(mismatchedRank.name)} has rank ${mismatchedRank.rank}, differing from PEFT rank ${rank}.`,
			{
				code: 'UNSUPPORTED',
				context: { name: mismatchedRank.name, rank: mismatchedRank.rank, expected: rank },
			},
		)
	}
	const mismatchedAlpha = options.pairs.find((pair) => pair.alpha !== options.alpha)
	if (mismatchedAlpha !== undefined) {
		throw new InferError(
			`The adapter pair ${quoteFaultText(mismatchedAlpha.name)} carries alpha ${mismatchedAlpha.alpha}, differing from adapter alpha ${options.alpha}.`,
			{
				code: 'UNSUPPORTED',
				context: {
					name: mismatchedAlpha.name,
					pairAlpha: mismatchedAlpha.alpha,
					alpha: options.alpha,
				},
			},
		)
	}
	const ordered = [...options.pairs].toSorted(
		(left, right) =>
			left.layer - right.layer ||
			ADAPTER_TARGETS.indexOf(left.target) - ADAPTER_TARGETS.indexOf(right.target),
	)
	const prefix = options.family === 'qwen35' ? PEFT_QWEN35_PREFIX : PEFT_LAYERS_PREFIX
	const leafOrder: string[] = []
	const entries: SafetensorsWriteEntry[] = []
	for (const rawPair of ordered) {
		const spec = PEFT_TARGET_SPECS[rawPair.target]
		if (spec === undefined || !spec.families.includes(options.family)) {
			throw new InferError(
				`The LoRA target ${quoteFaultText(rawPair.target)} is not admitted by family ${quoteFaultText(options.family)}.`,
				{ code: 'BINDING', context: { target: rawPair.target, family: options.family } },
			)
		}
		const pair = permuteRotaryPair(
			permuteDeltaPair(rawPair, conversion.architecture, false),
			conversion.architecture,
			false,
		)
		if (!leafOrder.includes(spec.leaf)) leafOrder.push(spec.leaf)
		const stem = `${prefix}${pair.layer}.${spec.module}`
		entries.push(
			{
				name: `${stem}.lora_A.weight`,
				format: 'F32',
				shape: [pair.rank, pair.columns],
				bytes: encodeSafetensorsValues(pair.down, 'F32'),
			},
			{
				name: `${stem}.lora_B.weight`,
				format: 'F32',
				shape: [pair.rows, pair.rank],
				bytes: encodeSafetensorsValues(pair.up, 'F32'),
			},
		)
	}
	const config: PEFTConfig = {
		peft_type: 'LORA',
		r: rank,
		lora_alpha: options.alpha,
		target_modules: leafOrder,
		bias: 'none',
		use_rslora: false,
		use_dora: false,
		task_type: 'CAUSAL_LM',
	}
	return { config, weights: buildSafetensors(entries, { format: 'pt' }) }
}

/**
 * Reads and validates a Hugging Face `PEFTBundle` into `AdapterOptions` ready for `new Adapter(...)`
 * or `buildAdapterGGUF(...)`.
 *
 * @remarks
 * Admits canonical `PEFT_LAYERS_PREFIX` for `llama` and both `PEFT_QWEN35_PREFIX` and the
 * `PEFT_LAYERS_PREFIX` alias for `qwen35`. Widens `F32`, `F16`, and `BF16` tensors to single
 * precision, interleaves `llama` `attn_q` and `attn_k` rotary `up` rows to GGUF order, applies
 * the 4B value-head permutation when `options.architecture.delta` has `values !== keys`, refuses
 * omitting `options.architecture` with `ARGUMENT` whenever `llama` targets `attn_q`/`attn_k` or
 * `qwen35` targets DeltaNet projections, refuses a requested family no `PEFT_TARGET_SPECS` entry
 * admits (`granitemoe`) and unsupported PEFT options (`use_rslora`, `use_dora`, `bias !== 'none'`,
 * `peft_type !== 'LORA'`) with `UNSUPPORTED`, and refuses malformed tensors with `FORMAT`.
 *
 * @param bundle - The PEFT configuration and safetensors weights
 * @param options - Conversion family, architecture, base digest, and abort signal
 * @returns The validated `AdapterOptions`
 *
 * @example
 * ```ts
 * const adapterOptions = await readAdapterPEFT(bundle, { architecture })
 * ```
 */
export async function readAdapterPEFT(
	bundle: PEFTBundle,
	options: PEFTConversionOptions = {},
): Promise<AdapterOptions> {
	checkSignal(options.signal, 'The PEFT adapter read')
	if (options.family !== undefined) checkPEFTFamily(options.family)
	if (options.architecture !== undefined) checkPEFTFamily(options.architecture.family)
	if (!isObject(bundle)) {
		throw new InferError('The PEFT bundle must be an object carrying config and weights.', {
			code: 'FORMAT',
		})
	}
	const config = checkPEFTConfig(Reflect.get(bundle, 'config'))
	const weights: unknown = Reflect.get(bundle, 'weights')
	if (!isUint8Array(weights)) {
		throw new InferError('The PEFT bundle requires Uint8Array weights.', { code: 'FORMAT' })
	}
	if (
		options.family !== undefined &&
		options.architecture !== undefined &&
		options.family !== options.architecture.family
	) {
		throw new InferError(
			`The conversion family ${quoteFaultText(options.family)} disagrees with architecture family ${quoteFaultText(options.architecture.family)}.`,
			{
				code: 'BINDING',
				context: { family: options.family, architecture: options.architecture.family },
			},
		)
	}
	if (options.base !== undefined && !SHA256_PATTERN.test(options.base)) {
		throw new InferError(
			`The base digest ${quoteFaultText(options.base)} must be a 64-character lowercase SHA-256 hex string.`,
			{ code: 'ARGUMENT', context: { base: options.base } },
		)
	}
	const [tensors, dataStart] = readSafetensors(weights)
	if (tensors.length === 0) {
		throw new InferError('The PEFT safetensors file holds no LoRA tensors.', { code: 'FORMAT' })
	}
	const moduleToTarget = new Map<string, AdapterTarget>(
		ADAPTER_TARGETS.flatMap((target) => {
			const spec = PEFT_TARGET_SPECS[target]
			return spec === undefined ? [] : ([[spec.module, target]] as const)
		}),
	)
	const grouped = new Map<
		string,
		{
			readonly layer: number
			readonly target: AdapterTarget
			readonly a?: SafetensorsTensor
			readonly b?: SafetensorsTensor
		}
	>()
	const languageModelFlags: boolean[] = []
	const qwenOnlyFlags: boolean[] = []
	for (const tensor of tensors) {
		const match = PEFT_TENSOR_PATTERN.exec(tensor.name)
		const languageModel = match?.[1]
		const rawLayer = match?.[2]
		const modulePath = match?.[3]
		const side = match?.[4]
		if (
			match === null ||
			rawLayer === undefined ||
			modulePath === undefined ||
			(side !== 'A' && side !== 'B')
		) {
			throw new InferError(
				`The PEFT tensor ${quoteFaultText(tensor.name)} does not name a supported LoRA target pair.`,
				{ code: 'FORMAT', context: { name: tensor.name } },
			)
		}
		const target = moduleToTarget.get(modulePath)
		if (target === undefined) {
			throw new InferError(
				`The PEFT tensor ${quoteFaultText(tensor.name)} names unsupported module ${quoteFaultText(modulePath)}.`,
				{ code: 'FORMAT', context: { name: tensor.name, module: modulePath } },
			)
		}
		const layer = Number(rawLayer)
		if (!isSafeInteger(layer) || layer < 0) {
			throw new InferError(
				`The PEFT tensor ${quoteFaultText(tensor.name)} names an out-of-range layer index.`,
				{ code: 'FORMAT', context: { name: tensor.name, layer: rawLayer } },
			)
		}
		const [dim0, dim1] = tensor.dimensions
		if (
			tensor.dimensions.length !== 2 ||
			dim0 === undefined ||
			dim1 === undefined ||
			!isSafeInteger(dim0) ||
			dim0 < 1 ||
			!isSafeInteger(dim1) ||
			dim1 < 1
		) {
			throw new InferError(
				`The PEFT tensor ${quoteFaultText(tensor.name)} has extents [${tensor.dimensions.join(', ')}]; LoRA tensors are 2D with positive extents.`,
				{ code: 'FORMAT', context: { name: tensor.name, dimensions: tensor.dimensions } },
			)
		}
		if (languageModel !== undefined) languageModelFlags.push(true)
		if (!(PEFT_TARGET_SPECS[target]?.families.includes('llama') ?? false)) qwenOnlyFlags.push(true)
		const name = `blk.${layer}.${target}.weight`
		const prior = grouped.get(name)
		if ((side === 'A' && prior?.a !== undefined) || (side === 'B' && prior?.b !== undefined)) {
			throw new InferError(
				`The PEFT adapter holds a duplicate lora_${side} tensor for ${quoteFaultText(name)}.`,
				{ code: 'FORMAT', context: { name, side } },
			)
		}
		grouped.set(name, {
			layer,
			target,
			...(prior?.a === undefined ? {} : { a: prior.a }),
			...(prior?.b === undefined ? {} : { b: prior.b }),
			...(side === 'A' ? { a: tensor } : { b: tensor }),
		})
	}
	const family: ArchitectureFamily =
		options.architecture?.family ??
		options.family ??
		(languageModelFlags.length > 0 || qwenOnlyFlags.length > 0 ? 'qwen35' : 'llama')
	if (family === 'llama' && (languageModelFlags.length > 0 || qwenOnlyFlags.length > 0)) {
		throw new InferError(
			'The PEFT adapter contains Qwen3.5 prefix or Gated DeltaNet targets incompatible with llama.',
			{ code: 'BINDING', context: { family } },
		)
	}
	const ordered = [...grouped.entries()].toSorted(
		([, left], [, right]) =>
			left.layer - right.layer ||
			ADAPTER_TARGETS.indexOf(left.target) - ADAPTER_TARGETS.indexOf(right.target),
	)
	checkAdapterArchitecture(
		family,
		ordered.map(([, entry]) => entry.target),
		options.architecture,
	)
	const pairs: AdapterPair[] = []
	for (const [name, entry] of ordered) {
		if (entry.a === undefined || entry.b === undefined) {
			throw new InferError(
				`The PEFT adapter pair ${quoteFaultText(name)} is incomplete; every LoRA target requires both lora_A and lora_B.`,
				{ code: 'FORMAT', context: { name } },
			)
		}
		const [columns, rankA] = entry.a.dimensions
		const [rankB, rows] = entry.b.dimensions
		if (
			columns === undefined ||
			rankA === undefined ||
			rankB === undefined ||
			rows === undefined ||
			rankA !== rankB ||
			rankA !== config.r
		) {
			throw new InferError(
				`The PEFT adapter pair ${quoteFaultText(name)} has ranks (${String(rankA)}, ${String(rankB)}) disagreeing with config r=${config.r}.`,
				{ code: 'FORMAT', context: { name, rankA, rankB, expected: config.r } },
			)
		}
		const down = widenTensor(
			weights.subarray(
				dataStart + entry.a.offset,
				dataStart + entry.a.offset + computeTensorBytes(entry.a),
			),
			entry.a.format,
		)
		const up = widenTensor(
			weights.subarray(
				dataStart + entry.b.offset,
				dataStart + entry.b.offset + computeTensorBytes(entry.b),
			),
			entry.b.format,
		)
		if (!down.every(Number.isFinite) || !up.every(Number.isFinite)) {
			throw new InferError(
				`The PEFT adapter pair ${quoteFaultText(name)} holds a non-finite weight value.`,
				{ code: 'FORMAT', context: { name } },
			)
		}
		const spec = ADAPTER_TARGET_SPECS[entry.target]
		const rawPair: AdapterPair = {
			name,
			layer: entry.layer,
			group: spec.group,
			slot: spec.slot,
			target: entry.target,
			columns,
			rows,
			rank: rankA,
			alpha: config.lora_alpha,
			down,
			up,
		}
		pairs.push(
			permuteRotaryPair(
				permuteDeltaPair(rawPair, options.architecture, true),
				options.architecture,
				true,
			),
		)
	}
	const ownedBytes = new Uint8Array(weights)
	const digest = await digestBytes(ownedBytes)
	checkSignal(options.signal, 'The PEFT adapter read')
	const adapterOptions: AdapterOptions = {
		digest,
		family,
		alpha: config.lora_alpha,
		...(options.base === undefined ? {} : { base: options.base }),
		pairs: Object.freeze(pairs),
	}
	if (options.architecture !== undefined) {
		checkAdapterBinding(new Adapter(adapterOptions), options.architecture)
	}
	return adapterOptions
}

/**
 * Converts a GGUF v3 LoRA adapter into a Hugging Face `PEFTBundle`.
 *
 * @remarks
 * Reads the GGUF adapter through `@orkestrel/infer`'s `readAdapter`, checks optional family and
 * architecture binding, deinterleaves `llama` `attn_q` and `attn_k` rotary `up` rows, applies the
 * inverse 4B value-head permutation when `options.architecture` has `delta.values !== delta.keys`,
 * refuses omitting `options.architecture` with `ARGUMENT` for `llama` `attn_q`/`attn_k` or
 * `qwen35` DeltaNet targets, and serializes `adapter_config.json` and `adapter_model.safetensors`.
 *
 * @param source - The GGUF v3 LoRA adapter byte source or byte array
 * @param options - Conversion family, architecture, and abort signal
 * @returns The converted `PEFTBundle`
 *
 * @example
 * ```ts
 * const bundle = await ggufToPEFT(ggufBytes, { architecture })
 * ```
 */
export async function ggufToPEFT(
	source: ByteSourceInterface | Uint8Array,
	options: PEFTConversionOptions = {},
): Promise<PEFTBundle> {
	checkSignal(options.signal, 'The GGUF-to-PEFT conversion')
	const byteSource: ByteSourceInterface = isUint8Array(source)
		? new MemorySource(new Uint8Array(source))
		: source
	const adapterOptions = await readAdapter(byteSource, options.signal)
	return buildAdapterPEFT(adapterOptions, options)
}

/**
 * Converts a Hugging Face `PEFTBundle` into GGUF v3 LoRA adapter bytes.
 *
 * @remarks
 * Validates `bundle.config` and `bundle.weights` through `readAdapterPEFT`, interleaves `llama`
 * `attn_q` and `attn_k` rotary `up` rows, applies the 4B value-head permutation when
 * `options.architecture` has `delta.values !== delta.keys`, refuses omitting `options.architecture`
 * with `ARGUMENT` for `llama` `attn_q`/`attn_k` or `qwen35` DeltaNet targets, and serializes
 * canonical `F32` GGUF v3 LoRA bytes through `buildAdapterGGUF`.
 *
 * @param bundle - The PEFT configuration and safetensors weights
 * @param options - Conversion family, architecture, base digest, and abort signal
 * @returns The serialized GGUF v3 LoRA adapter bytes
 *
 * @example
 * ```ts
 * const ggufBytes = await peftToGGUF(bundle, { architecture })
 * ```
 */
export async function peftToGGUF(
	bundle: PEFTBundle,
	options: PEFTConversionOptions = {},
): Promise<Uint8Array<ArrayBuffer>> {
	const adapterOptions = await readAdapterPEFT(bundle, options)
	return buildAdapterGGUF(adapterOptions)
}

/**
 * Streams an async chunk iterable into a `ByteSinkInterface`, closing on completion and aborting
 * the sink on error or signal cancellation.
 *
 * @remarks
 * Returns the total number of bytes written. Thrown with the `ARGUMENT` code when `sink` fails
 * `isByteSink`, and with the `ABORT` code when `signal` aborts.
 *
 * @param chunks - The async iterable of byte chunks to write
 * @param sink - The destination byte sink
 * @param signal - Cancels the write between chunks
 * @returns Total bytes written to `sink`
 *
 * @example
 * ```ts
 * const written = await writeByteSink(mergeGGUF({ source, adapter }), sink)
 * ```
 */
export async function writeByteSink(
	chunks: AsyncIterable<Uint8Array>,
	sink: ByteSinkInterface,
	signal?: AbortSignal,
): Promise<number> {
	if (!isByteSink(sink)) {
		throw new InferError('The destination must implement ByteSinkInterface.', { code: 'ARGUMENT' })
	}
	checkSignal(signal, 'The byte sink write')
	const sizes: number[] = []
	try {
		for await (const chunk of chunks) {
			checkSignal(signal, 'The byte sink write')
			await sink.write(chunk)
			sizes.push(chunk.byteLength)
		}
		checkSignal(signal, 'The byte sink write')
		await sink.close()
	} catch (error) {
		await attempt(() => sink.abort?.(error))
		throw error
	}
	return sizes.reduce((sum, length) => sum + length, 0)
}

/**
 * Reads only the safetensors JSON header from a `ByteSourceInterface` without buffering the tensor
 * payload bytes.
 *
 * @remarks
 * Validates the 8-byte little-endian header length, the `SAFETENSORS_HEADER_LIMIT` ceiling,
 * well-formed UTF-8 JSON, every tensor descriptor through `@orkestrel/infer`'s `readSafetensorsEntry`,
 * and non-overlapping byte ranges through `findTensorOverlap`.
 *
 * @param source - The safetensors byte source
 * @param signal - Cancels the header read; rejects with the `ABORT` code
 * @returns The parsed tensor descriptors, the data section start offset, and optional string metadata
 *
 * @example
 * ```ts
 * const header = await readSafetensorsHeader(source)
 * header.tensors.length // tensor count
 * ```
 */
export async function readSafetensorsHeader(
	source: ByteSourceInterface,
	signal?: AbortSignal,
): Promise<{
	readonly tensors: readonly SafetensorsTensor[]
	readonly offset: number
	readonly metadata?: Readonly<Record<string, string>>
}> {
	checkSignal(signal, 'The safetensors header read')
	if (source.size < 8) {
		throw new InferError(
			`The safetensors file holds ${source.size} bytes, fewer than its 8-byte header length.`,
			{ code: 'FORMAT', context: { size: source.size } },
		)
	}
	const prefix = await source.read(0, 8, signal)
	const declared = new DataView(prefix.buffer, prefix.byteOffset, prefix.byteLength).getBigUint64(
		0,
		true,
	)
	const maxLength = Math.min(SAFETENSORS_HEADER_LIMIT, source.size - 8)
	if (declared > BigInt(maxLength)) {
		throw new InferError(
			`The safetensors header declares ${declared} bytes, past the file or the ${SAFETENSORS_HEADER_LIMIT}-byte limit.`,
			{ code: 'FORMAT', context: { length: String(declared) } },
		)
	}
	const headerLength = Number(declared)
	const headerBytes = await source.read(8, headerLength, signal)
	const decoded = attempt(() => new TextDecoder('utf-8', { fatal: true }).decode(headerBytes))
	if (!decoded.success) {
		throw new InferError('The safetensors header is not well-formed UTF-8.', { code: 'FORMAT' })
	}
	const parsed = parseJSON(decoded.value)
	if (!isRecord(parsed)) {
		throw new InferError('The safetensors header must be a JSON object.', { code: 'FORMAT' })
	}
	const dataStart = 8 + headerLength
	const available = source.size - dataStart
	const rawMetadata = Object.hasOwn(parsed, '__metadata__') ? parsed['__metadata__'] : undefined
	if (
		rawMetadata !== undefined &&
		(!isRecord(rawMetadata) || !Object.values(rawMetadata).every(isString))
	) {
		throw new InferError('The safetensors __metadata__ member must map strings to strings.', {
			code: 'FORMAT',
		})
	}
	const metadata =
		rawMetadata === undefined
			? undefined
			: Object.fromEntries(
					Object.entries(rawMetadata).filter((entry): entry is [string, string] =>
						isString(entry[1]),
					),
				)
	const tensors = Object.entries(parsed)
		.filter(([name]) => name !== '__metadata__')
		.map(([name, entry]) => readSafetensorsEntry(name, entry, available))
	const overlap = findTensorOverlap(tensors)
	if (overlap !== undefined) {
		throw new InferError(
			`The safetensors entry ${quoteFaultText(overlap.name)} overlaps another entry.`,
			{ code: 'FORMAT', context: { name: overlap.name } },
		)
	}
	return {
		tensors,
		offset: dataStart,
		...(metadata === undefined ? {} : { metadata }),
	}
}

/**
 * Streams a LoRA- or section-merged (or combined) safetensors file from a base safetensors
 * `ByteSourceInterface`, an optional `AdapterInterface`, and an optional `SectionInterface`, never
 * holding the base file in memory.
 *
 * @remarks
 * Reads only the base header, validates all adapter and section bindings before yielding any byte,
 * refuses a family no `PEFT_TARGET_SPECS` entry admits (`granitemoe`) and any 3D expert pair or
 * entry with `UNSUPPORTED`, requires `options.architecture` (`ARGUMENT`) whenever `llama` targets
 * `attn_q`/`attn_k` or `qwen35` targets DeltaNet projections, deinterleaves `llama` `attn_q`/`attn_k` rotary rows and
 * permutes 4B DeltaNet value heads into Hugging Face layout, emits the output safetensors header
 * upfront, copies untargeted tensors in `chunk`-byte slices, and replaces full-rank `section`
 * tensors, adds scaled LoRA `adapter` deltas, or both in `strip`-row strips preserving each
 * tensor's base dtype (`F32`, `F16`, or `BF16`). When both `section` and `adapter` target the same
 * weight tensor, `section` replaces the base weight first and `adapter` adds its scaled delta on
 * top. Checks `signal` between slices and strips.
 *
 * @param options - The base byte source, optional adapter and section, architecture, optional base/scale, slice sizes, and signal
 * @returns An async generator yielding merged safetensors file chunks
 *
 * @example
 * ```ts
 * for await (const chunk of mergeSafetensors({ source, adapter, section, architecture })) {
 * 	await sink.write(chunk)
 * }
 * ```
 */
export async function* mergeSafetensors(
	options: MergeSafetensorsOptions,
): AsyncGenerator<Uint8Array<ArrayBuffer>, void, void> {
	const { source, adapter, section, architecture, base, signal } = options
	checkSignal(signal, 'The safetensors merge')
	if (adapter === undefined && section === undefined) {
		throw new InferError('The safetensors merge requires at least one of adapter or section.', {
			code: 'ARGUMENT',
		})
	}
	if (adapter !== undefined) checkPEFTFamily(adapter.family, adapter.pairs)
	if (section !== undefined) checkPEFTFamily(section.family, section.entries)
	if (adapter !== undefined && section !== undefined && adapter.family !== section.family) {
		throw new InferError(
			`The adapter targets family ${quoteFaultText(adapter.family)}, while the section targets ${quoteFaultText(section.family)}.`,
			{ code: 'BINDING', context: { adapter: adapter.family, section: section.family } },
		)
	}
	const scale = options.scale ?? adapter?.scale ?? 1
	if (!isFiniteNumber(scale)) {
		throw new InferError(`The merge scale ${scale} must be a finite number.`, {
			code: 'ARGUMENT',
			context: { scale },
		})
	}
	const chunkBytes = options.chunk ?? MERGE_CHUNK_BYTES
	if (!isSafeInteger(chunkBytes) || chunkBytes < 1) {
		throw new InferError(`The merge chunk size ${chunkBytes} must be a positive integer.`, {
			code: 'ARGUMENT',
			context: { chunk: chunkBytes },
		})
	}
	const stripRows = options.strip ?? MERGE_ROW_STRIP
	if (!isSafeInteger(stripRows) || stripRows < 1) {
		throw new InferError(`The merge strip height ${stripRows} must be a positive integer.`, {
			code: 'ARGUMENT',
			context: { strip: stripRows },
		})
	}
	if (adapter !== undefined) {
		if (base !== undefined && adapter.base !== undefined && adapter.base !== base) {
			throw new InferError(
				`The adapter binds to base ${quoteFaultText(adapter.base)}; the safetensors base is ${quoteFaultText(base)}.`,
				{ code: 'BINDING', context: { base: adapter.base, expected: base } },
			)
		}
		checkAdapterArchitecture(
			adapter.family,
			adapter.pairs.map((pair) => pair.target),
			architecture,
		)
		if (architecture !== undefined) {
			checkAdapterBinding(adapter, architecture, base)
		}
	}
	if (section !== undefined) {
		if (base !== undefined && section.base !== undefined && section.base !== base) {
			throw new InferError(
				`The section patch binds to base ${quoteFaultText(section.base)}; the safetensors base is ${quoteFaultText(base)}.`,
				{ code: 'BINDING', context: { base: section.base, expected: base } },
			)
		}
		if (architecture === undefined) {
			const sensitive = section.entries.find((entry) =>
				ARCHITECTURE_FAMILIES[section.family].interleaved
					? entry.target === 'attn_q' || entry.target === 'attn_k'
					: entry.target === 'attn_qkv' ||
						entry.target === 'attn_gate' ||
						entry.target === 'ssm_alpha' ||
						entry.target === 'ssm_beta' ||
						entry.target === 'ssm_conv1d' ||
						entry.target === 'ssm_dt' ||
						entry.target === 'ssm_a' ||
						entry.target === 'ssm_out',
			)
			if (sensitive !== undefined) {
				throw new InferError(
					`Merging ${quoteFaultText(section.family)} section target ${quoteFaultText(sensitive.target)} into safetensors requires the base architecture option to preserve head layout.`,
					{ code: 'ARGUMENT', context: { family: section.family, target: sensitive.target } },
				)
			}
		} else {
			checkSectionBinding(section, architecture, base)
		}
	}
	const header = await readSafetensorsHeader(source, signal)
	const byName = new Map<string, SafetensorsTensor>(
		header.tensors.map((tensor) => [tensor.name, tensor]),
	)
	const targetedAdapters = new Map<string, AdapterPair>()
	if (adapter !== undefined) {
		for (const rawPair of adapter.pairs) {
			const spec = PEFT_TARGET_SPECS[rawPair.target]
			if (spec === undefined || !spec.families.includes(adapter.family)) {
				throw new InferError(
					`The LoRA target ${quoteFaultText(rawPair.target)} is not admitted by family ${quoteFaultText(adapter.family)}.`,
					{ code: 'BINDING', context: { target: rawPair.target, family: adapter.family } },
				)
			}
			const canonicalName =
				adapter.family === 'qwen35'
					? `${PEFT_BASE_QWEN35_PREFIX}${rawPair.layer}.${spec.module}.weight`
					: `${PEFT_BASE_LAYERS_PREFIX}${rawPair.layer}.${spec.module}.weight`
			const aliasName = `${PEFT_BASE_LAYERS_PREFIX}${rawPair.layer}.${spec.module}.weight`
			const matched =
				byName.get(canonicalName) ??
				(adapter.family === 'qwen35' ? byName.get(aliasName) : undefined)
			if (matched === undefined) {
				throw new InferError(
					`The base safetensors file lacks target tensor ${quoteFaultText(canonicalName)}.`,
					{ code: 'BINDING', context: { name: canonicalName, pair: rawPair.name } },
				)
			}
			const [columns, rows] = matched.dimensions
			if (matched.dimensions.length !== 2 || columns !== rawPair.columns || rows !== rawPair.rows) {
				throw new InferError(
					`The adapter pair ${quoteFaultText(rawPair.name)} has shape [${rawPair.columns}, ${rawPair.rows}]; the base tensor ${quoteFaultText(matched.name)} has [${matched.dimensions.join(', ')}].`,
					{
						code: 'BINDING',
						context: {
							name: matched.name,
							dimensions: [rawPair.columns, rawPair.rows],
							expected: matched.dimensions,
						},
					},
				)
			}
			targetedAdapters.set(
				matched.name,
				permuteRotaryPair(permuteDeltaPair(rawPair, architecture, false), architecture, false),
			)
		}
	}
	const targetedSections = new Map<string, SectionEntry>()
	const appendedSections: Array<{
		readonly name: string
		readonly entry: SectionEntry
		readonly format: SafetensorsFormat
	}> = []
	if (section !== undefined) {
		const fallbackFormat = header.tensors[0]?.format ?? 'F32'
		for (const rawEntry of section.entries) {
			const spec = SECTION_SAFETENSORS_SPECS[rawEntry.target]
			if (spec === undefined || !spec.families.includes(section.family)) {
				throw new InferError(
					`The section target ${quoteFaultText(rawEntry.target)} is not admitted by family ${quoteFaultText(section.family)}.`,
					{ code: 'BINDING', context: { target: rawEntry.target, family: section.family } },
				)
			}
			const canonicalName = spec.top
				? rawEntry.target === 'output'
					? spec.suffix
					: section.family === 'qwen35'
						? `model.language_model.${spec.suffix}`
						: `model.${spec.suffix}`
				: section.family === 'qwen35'
					? `${PEFT_BASE_QWEN35_PREFIX}${rawEntry.layer}.${spec.suffix}`
					: `${PEFT_BASE_LAYERS_PREFIX}${rawEntry.layer}.${spec.suffix}`
			const aliasName = spec.top
				? rawEntry.target === 'output'
					? spec.suffix
					: `model.${spec.suffix}`
				: `${PEFT_BASE_LAYERS_PREFIX}${rawEntry.layer}.${spec.suffix}`
			const matched =
				byName.get(canonicalName) ??
				(section.family === 'qwen35' ? byName.get(aliasName) : undefined)
			const permuted = permuteSectionEntry(rawEntry, architecture, false)
			const transformed =
				rawEntry.target === 'ssm_a'
					? {
							...permuted,
							values: Float32Array.from(permuted.values, (value) => {
								if (value >= 0) {
									throw new InferError(
										`The section target ${quoteFaultText(rawEntry.name)} holds non-negative decay ${value}; Hugging Face A_log requires negative ssm_a.`,
										{ code: 'FORMAT', context: { name: rawEntry.name, value } },
									)
								}
								return Math.fround(Math.log(-value))
							}),
						}
					: permuted
			if (matched === undefined) {
				if (rawEntry.target === 'output') {
					const embed =
						byName.get('model.language_model.embed_tokens.weight') ??
						byName.get('model.embed_tokens.weight')
					if (
						embed !== undefined &&
						embed.dimensions.length === 2 &&
						embed.dimensions[0] === rawEntry.columns &&
						embed.dimensions[1] === rawEntry.rows
					) {
						appendedSections.push({
							name: canonicalName,
							entry: transformed,
							format: embed.format ?? fallbackFormat,
						})
						continue
					}
				}
				throw new InferError(
					`The base safetensors file lacks target tensor ${quoteFaultText(canonicalName)}.`,
					{ code: 'BINDING', context: { name: canonicalName, entry: rawEntry.name } },
				)
			}
			const shapeMatches =
				rawEntry.rows === 1
					? matched.dimensions.length === 1 && matched.dimensions[0] === rawEntry.columns
					: rawEntry.target === 'ssm_conv1d'
						? (matched.dimensions.length === 2 &&
								matched.dimensions[0] === rawEntry.columns &&
								matched.dimensions[1] === rawEntry.rows) ||
							(matched.dimensions.length === 3 &&
								matched.dimensions[0] === rawEntry.columns &&
								matched.dimensions[1] === 1 &&
								matched.dimensions[2] === rawEntry.rows)
						: matched.dimensions.length === 2 &&
							matched.dimensions[0] === rawEntry.columns &&
							matched.dimensions[1] === rawEntry.rows
			if (!shapeMatches) {
				throw new InferError(
					`The section entry ${quoteFaultText(rawEntry.name)} has shape [${rawEntry.columns}, ${rawEntry.rows}]; the base tensor ${quoteFaultText(matched.name)} has [${matched.dimensions.join(', ')}].`,
					{
						code: 'BINDING',
						context: {
							name: matched.name,
							dimensions: [rawEntry.columns, rawEntry.rows],
							expected: matched.dimensions,
						},
					},
				)
			}
			targetedSections.set(matched.name, transformed)
		}
	}
	const headerEntries: Array<readonly [string, unknown]> = []
	if (header.metadata !== undefined && Object.keys(header.metadata).length > 0) {
		headerEntries.push(['__metadata__', header.metadata])
	}
	const plannedSafetensors: ReadonlyArray<{
		readonly name: string
		readonly dtype: SafetensorsFormat
		readonly shape: readonly number[]
		readonly byteLength: number
	}> = [
		...header.tensors.map((tensor) => ({
			name: tensor.name,
			dtype: tensor.format,
			shape: tensor.dimensions.toReversed(),
			byteLength: computeTensorBytes(tensor),
		})),
		...appendedSections.map((appended) => ({
			name: appended.name,
			dtype: appended.format,
			shape: [appended.entry.rows, appended.entry.columns],
			byteLength: appended.entry.values.length * GGUF_BLOCKS[appended.format].bytes,
		})),
	]
	let outOffset = 0
	for (let index = 0; index < plannedSafetensors.length; index += 1) {
		const item = plannedSafetensors[index]
		if (item === undefined) continue
		headerEntries.push([
			item.name,
			{
				dtype: item.dtype,
				shape: item.shape,
				data_offsets: [outOffset, outOffset + item.byteLength],
			},
		])
		outOffset += item.byteLength
	}
	const headerBytes = UTF8_ENCODER.encode(JSON.stringify(Object.fromEntries(headerEntries)))
	if (headerBytes.byteLength > SAFETENSORS_HEADER_LIMIT) {
		throw new InferError(
			`The merged safetensors header spans ${headerBytes.byteLength} bytes, past the ${SAFETENSORS_HEADER_LIMIT}-byte limit.`,
			{ code: 'FORMAT', context: { length: headerBytes.byteLength } },
		)
	}
	const lengthPrefix = new Uint8Array(8)
	new DataView(lengthPrefix.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true)
	yield lengthPrefix
	yield headerBytes
	for (const tensor of header.tensors) {
		checkSignal(signal, 'The safetensors merge')
		const pair = scale === 0 ? undefined : targetedAdapters.get(tensor.name)
		const patchEntry = targetedSections.get(tensor.name)
		const srcStart = header.offset + tensor.offset
		const totalBytes = computeTensorBytes(tensor)
		if (pair === undefined && patchEntry === undefined) {
			for (let pos = 0; pos < totalBytes; pos += chunkBytes) {
				checkSignal(signal, 'The safetensors merge')
				const sliceLength = Math.min(chunkBytes, totalBytes - pos)
				yield await source.read(srcStart + pos, sliceLength, signal)
			}
			continue
		}
		const columns = patchEntry?.columns ?? pair?.columns ?? 1
		const rows = patchEntry?.rows ?? pair?.rows ?? 1
		const factor = pair === undefined ? 0 : scale * (pair.alpha / pair.rank)
		const rowBytes = columns * GGUF_BLOCKS[tensor.format].bytes
		for (let rowStart = 0; rowStart < rows; rowStart += stripRows) {
			checkSignal(signal, 'The safetensors merge')
			const rowCount = Math.min(stripRows, rows - rowStart)
			const baseStrip =
				patchEntry !== undefined
					? patchEntry.values.slice(rowStart * columns, (rowStart + rowCount) * columns)
					: widenTensor(
							await source.read(srcStart + rowStart * rowBytes, rowCount * rowBytes, signal),
							tensor.format,
						)
			const merged =
				pair !== undefined ? addLoRAStrip(baseStrip, pair, rowStart, rowCount, factor) : baseStrip
			const bytes = encodeSafetensorsValues(merged, tensor.format)
			const index = widenTensor(bytes, tensor.format).findIndex((value) => !Number.isFinite(value))
			if (index !== -1) {
				throw new InferError(
					`The merged tensor ${quoteFaultText(tensor.name)} value ${String(merged[index])} is not finite when stored as ${tensor.format}.`,
					{
						code: 'ARGUMENT',
						context: {
							name: tensor.name,
							format: tensor.format,
							index: rowStart * columns + index,
						},
					},
				)
			}
			yield bytes
		}
	}
	for (const appended of appendedSections) {
		const { entry, format: outFormat } = appended
		for (let rowStart = 0; rowStart < entry.rows; rowStart += stripRows) {
			checkSignal(signal, 'The safetensors merge')
			const rowCount = Math.min(stripRows, entry.rows - rowStart)
			const strip = entry.values.slice(
				rowStart * entry.columns,
				(rowStart + rowCount) * entry.columns,
			)
			const bytes = encodeSafetensorsValues(strip, outFormat)
			const index = widenTensor(bytes, outFormat).findIndex((value) => !Number.isFinite(value))
			if (index !== -1) {
				throw new InferError(
					`The merged tensor ${quoteFaultText(appended.name)} value ${String(strip[index])} is not finite when stored as ${outFormat}.`,
					{
						code: 'ARGUMENT',
						context: {
							name: appended.name,
							format: outFormat,
							index: rowStart * entry.columns + index,
						},
					},
				)
			}
			yield bytes
		}
	}
}

/**
 * Streams a LoRA- or section-merged (or combined) GGUF v3 file from a base GGUF
 * `ByteSourceInterface`, keeping untargeted quantized tensors unchanged and memory strictly
 * bounded.
 *
 * @remarks
 * Reads only the base GGUF header through `@orkestrel/infer`'s `readGGUF`, validates architecture,
 * adapter binding (`checkAdapterBinding`), and section binding (`checkSectionBinding`) before
 * yielding any byte, copies all metadata verbatim, streams untargeted quantized tensors (`Q8_0`,
 * `Q4_K`, `Q6_K`, `Q5_0`, and float formats) byte-for-byte unchanged in `chunk`-byte slices, and
 * replaces full-rank `section` tensors, adds scaled LoRA `adapter` deltas, or both row-strip by
 * row-strip into `format` (`'F32'` default, `'BF16'`, `'Q8_0'`, or `'Q4_K'`) aligned to the file's
 * GGUF alignment. 1D section tensors (normalization gains, biases, and decay factors) and 4-tap
 * convolutions keep `'F32'` when `format` is quantized so `@orkestrel/infer` and `llama.cpp` load
 * them cleanly. When both `section` and `adapter` target the same tensor, `section` replaces the
 * base weight first and `adapter` adds its scaled delta on top. A 3D expert stack (`experts` on the
 * pair or entry, GGUF extents `[columns, rows, experts]`) merges expert by expert, each expert's
 * rows strip by strip.
 *
 * @param options - The base byte source, optional adapter and section, output format, optional base/scale, slice sizes, and signal
 * @returns An async generator yielding merged GGUF v3 file chunks
 *
 * @example
 * ```ts
 * for await (const chunk of mergeGGUF({ source, adapter, section, format: 'Q8_0' })) {
 * 	await sink.write(chunk)
 * }
 * ```
 */
export async function* mergeGGUF(
	options: MergeGGUFOptions,
): AsyncGenerator<Uint8Array<ArrayBuffer>, void, void> {
	const { source, adapter, section, base, signal } = options
	checkSignal(signal, 'The GGUF merge')
	if (adapter === undefined && section === undefined) {
		throw new InferError('The GGUF merge requires at least one of adapter or section.', {
			code: 'ARGUMENT',
		})
	}
	if (adapter !== undefined && section !== undefined && adapter.family !== section.family) {
		throw new InferError(
			`The adapter targets family ${quoteFaultText(adapter.family)}, while the section targets ${quoteFaultText(section.family)}.`,
			{ code: 'BINDING', context: { adapter: adapter.family, section: section.family } },
		)
	}
	const format: MergeGGUFFormat = options.format ?? 'F32'
	if (!isMergeGGUFFormat(format)) {
		throw new InferError(
			`The GGUF merge format ${quoteFaultText(String(format))} must be "F32", "BF16", "Q8_0", or "Q4_K".`,
			{ code: 'ARGUMENT', context: { format } },
		)
	}
	const scale = options.scale ?? adapter?.scale ?? 1
	if (!isFiniteNumber(scale)) {
		throw new InferError(`The merge scale ${scale} must be a finite number.`, {
			code: 'ARGUMENT',
			context: { scale },
		})
	}
	const chunkBytes = options.chunk ?? MERGE_CHUNK_BYTES
	if (!isSafeInteger(chunkBytes) || chunkBytes < 1) {
		throw new InferError(`The merge chunk size ${chunkBytes} must be a positive integer.`, {
			code: 'ARGUMENT',
			context: { chunk: chunkBytes },
		})
	}
	const stripRows = options.strip ?? MERGE_ROW_STRIP
	if (!isSafeInteger(stripRows) || stripRows < 1) {
		throw new InferError(`The merge strip height ${stripRows} must be a positive integer.`, {
			code: 'ARGUMENT',
			context: { strip: stripRows },
		})
	}
	const headerSummary = await readGGUF(source, signal).then((header) => {
		const architecture = readArchitecture(header.metadata)
		if (adapter !== undefined) checkAdapterBinding(adapter, architecture, base)
		if (section !== undefined) checkSectionBinding(section, architecture, base)
		const alignment = resolveAlignment(header.metadata.get(GGUF_KEYS.alignment)) ?? GGUF_ALIGNMENT
		return {
			alignment,
			metadataCount: header.metadata.size,
			offset: header.offset,
			tensors: header.tensors,
		}
	})
	const { alignment, metadataCount, offset: srcOffset, tensors: srcTensors } = headerSummary
	const byName = new Map<string, GGUFTensor>(srcTensors.map((tensor) => [tensor.name, tensor]))
	const targetedAdapters = new Map<string, AdapterPair>()
	if (adapter !== undefined) {
		for (const pair of adapter.pairs) {
			const baseTensor = byName.get(pair.name)
			if (baseTensor === undefined) {
				throw new InferError(
					`The base GGUF file lacks target tensor ${quoteFaultText(pair.name)}.`,
					{ code: 'BINDING', context: { name: pair.name } },
				)
			}
			const pairExtents = computeStackedExtents([pair.columns, pair.rows], pair.experts)
			if (!matchesElements(baseTensor.dimensions, pairExtents)) {
				throw new InferError(
					`The adapter pair ${quoteFaultText(pair.name)} has shape [${pairExtents.join(', ')}]; the base GGUF tensor has [${baseTensor.dimensions.join(', ')}].`,
					{
						code: 'BINDING',
						context: {
							name: pair.name,
							dimensions: pairExtents,
							expected: baseTensor.dimensions,
						},
					},
				)
			}
			if (!MERGE_SOURCE_FORMATS.includes(baseTensor.format)) {
				throw new InferError(
					`The targeted base GGUF tensor ${quoteFaultText(pair.name)} uses unsupported format ${quoteFaultText(baseTensor.format)}.`,
					{ code: 'UNSUPPORTED', context: { name: pair.name, format: baseTensor.format } },
				)
			}
			const block = GGUF_BLOCKS[baseTensor.format]
			if (pair.columns % block.elements !== 0) {
				throw new InferError(
					`The targeted base GGUF tensor ${quoteFaultText(pair.name)} has width ${pair.columns}, not divisible by ${block.elements}.`,
					{
						code: 'FORMAT',
						context: { name: pair.name, columns: pair.columns, block: block.elements },
					},
				)
			}
			const outBlock = GGUF_BLOCKS[format]
			if (scale !== 0 && pair.columns % outBlock.elements !== 0) {
				throw new InferError(
					`The merged ${format} tensor ${quoteFaultText(pair.name)} has width ${pair.columns}, not divisible by ${outBlock.elements}.`,
					{
						code: 'FORMAT',
						context: { name: pair.name, columns: pair.columns, format, block: outBlock.elements },
					},
				)
			}
			targetedAdapters.set(pair.name, pair)
		}
	}
	const targetedSections = new Map<string, SectionEntry>()
	const appendedSections: SectionEntry[] = []
	if (section !== undefined) {
		for (const entry of section.entries) {
			const baseTensor = byName.get(entry.name)
			if (baseTensor === undefined) {
				if (entry.name === 'output.weight') {
					const embed = byName.get('token_embd.weight')
					if (
						embed !== undefined &&
						embed.dimensions.length === 2 &&
						embed.dimensions[0] === entry.columns &&
						embed.dimensions[1] === entry.rows
					) {
						const outBlock = GGUF_BLOCKS[format]
						if (entry.columns % outBlock.elements !== 0) {
							throw new InferError(
								`The merged ${format} tensor ${quoteFaultText(entry.name)} has width ${entry.columns}, not divisible by ${outBlock.elements}.`,
								{
									code: 'FORMAT',
									context: {
										name: entry.name,
										columns: entry.columns,
										format,
										block: outBlock.elements,
									},
								},
							)
						}
						appendedSections.push(entry)
						continue
					}
				}
				throw new InferError(
					`The base GGUF file lacks target tensor ${quoteFaultText(entry.name)}.`,
					{ code: 'BINDING', context: { name: entry.name } },
				)
			}
			const entryExtents = computeSectionExtents(entry)
			if (!matchesElements(baseTensor.dimensions, entryExtents)) {
				throw new InferError(
					`The section entry ${quoteFaultText(entry.name)} has shape [${entryExtents.join(', ')}]; the base GGUF tensor has [${baseTensor.dimensions.join(', ')}].`,
					{
						code: 'BINDING',
						context: {
							name: entry.name,
							dimensions: entryExtents,
							expected: baseTensor.dimensions,
						},
					},
				)
			}
			const keepFloat = entry.rows === 1 || entry.target === 'ssm_conv1d'
			const outBlock = GGUF_BLOCKS[format]
			if (!keepFloat && entry.columns % outBlock.elements !== 0) {
				throw new InferError(
					`The merged ${format} tensor ${quoteFaultText(entry.name)} has width ${entry.columns}, not divisible by ${outBlock.elements}.`,
					{
						code: 'FORMAT',
						context: {
							name: entry.name,
							columns: entry.columns,
							format,
							block: outBlock.elements,
						},
					},
				)
			}
			targetedSections.set(entry.name, entry)
		}
	}
	const plannedGGUF: ReadonlyArray<{
		readonly name: string
		readonly dimensions: readonly number[]
		readonly format: GGUFFormat
	}> = [
		...srcTensors.map((tensor) => {
			const hasAdapter = scale !== 0 && targetedAdapters.has(tensor.name)
			const patchEntry = targetedSections.get(tensor.name)
			const keepFloat =
				patchEntry !== undefined && (patchEntry.rows === 1 || patchEntry.target === 'ssm_conv1d')
			const nextFormat: GGUFFormat =
				hasAdapter || patchEntry !== undefined
					? keepFloat && (format === 'Q8_0' || format === 'Q4_K' || format === 'BF16')
						? 'F32'
						: format
					: tensor.format
			return { name: tensor.name, dimensions: tensor.dimensions, format: nextFormat }
		}),
		...appendedSections.map((entry) => ({
			name: entry.name,
			dimensions: [entry.columns, entry.rows],
			format,
		})),
	]
	const outTensors: GGUFTensor[] = []
	let outOffset = 0
	for (let index = 0; index < plannedGGUF.length; index += 1) {
		const spec = plannedGGUF[index]
		if (spec === undefined) continue
		const next: GGUFTensor = {
			name: spec.name,
			dimensions: spec.dimensions,
			format: spec.format,
			offset: outOffset,
		}
		outTensors.push(next)
		outOffset = alignOffset(outOffset + computeTensorBytes(next), alignment)
	}
	const srcTensorSection = joinBytes(srcTensors.map((tensor) => encodeGGUFTensor(tensor)))
	const tailStart = Math.max(24, srcOffset - srcTensorSection.byteLength - alignment)
	const tail = await source.read(tailStart, srcOffset - tailStart, signal)
	const maxCandidate = tail.byteLength - srcTensorSection.byteLength
	const matchedOffset = Array.from({ length: maxCandidate + 1 }, (_, index) => index).find(
		(candidate) => {
			if (
				alignOffset(tailStart + candidate + srcTensorSection.byteLength, alignment) !== srcOffset
			) {
				return false
			}
			for (let byteIndex = 0; byteIndex < srcTensorSection.byteLength; byteIndex += 1) {
				if (tail[candidate + byteIndex] !== srcTensorSection[byteIndex]) return false
			}
			for (
				let padIndex = candidate + srcTensorSection.byteLength;
				padIndex < tail.byteLength;
				padIndex += 1
			) {
				if (tail[padIndex] !== 0) return false
			}
			return true
		},
	)
	if (matchedOffset === undefined) {
		throw new InferError('The base GGUF header tensor table could not be located verbatim.', {
			code: 'FORMAT',
		})
	}
	const metadataEnd = tailStart + matchedOffset
	yield joinBytes([
		encodeGGUFNumbers('uint32', [GGUF_MAGIC, GGUF_VERSION]),
		encodeGGUFBigInts('uint64', [BigInt(outTensors.length), BigInt(metadataCount)]),
	])
	for (let pos = 24; pos < metadataEnd; pos += chunkBytes) {
		checkSignal(signal, 'The GGUF merge')
		const sliceLength = Math.min(chunkBytes, metadataEnd - pos)
		yield await source.read(pos, sliceLength, signal)
	}
	const outTensorSection = joinBytes(outTensors.map((tensor) => encodeGGUFTensor(tensor)))
	yield outTensorSection
	const headerLength = metadataEnd + outTensorSection.byteLength
	const headerPadded = alignOffset(headerLength, alignment)
	if (headerPadded > headerLength) {
		yield new Uint8Array(headerPadded - headerLength)
	}
	for (let index = 0; index < srcTensors.length; index += 1) {
		checkSignal(signal, 'The GGUF merge')
		const srcTensor = srcTensors[index]
		const outTensor = outTensors[index]
		if (srcTensor === undefined || outTensor === undefined) continue
		const srcStart = srcOffset + srcTensor.offset
		const pair = scale === 0 ? undefined : targetedAdapters.get(srcTensor.name)
		const patchEntry = targetedSections.get(srcTensor.name)
		const outBytes = computeTensorBytes(outTensor)
		if (pair === undefined && patchEntry === undefined) {
			const srcBytes = computeTensorBytes(srcTensor)
			for (let pos = 0; pos < srcBytes; pos += chunkBytes) {
				checkSignal(signal, 'The GGUF merge')
				const sliceLength = Math.min(chunkBytes, srcBytes - pos)
				yield await source.read(srcStart + pos, sliceLength, signal)
			}
		} else {
			const columns = patchEntry?.columns ?? pair?.columns ?? 1
			const rows = patchEntry?.rows ?? pair?.rows ?? 1
			const experts = patchEntry?.experts ?? pair?.experts ?? 1
			const factor = pair === undefined ? 0 : scale * (pair.alpha / pair.rank)
			const block = GGUF_BLOCKS[srcTensor.format]
			const rowBytes = (columns / block.elements) * block.bytes
			const targetFormat: MergeGGUFFormat = isMergeGGUFFormat(outTensor.format)
				? outTensor.format
				: 'F32'
			for (let expert = 0; expert < experts; expert += 1) {
				for (let rowStart = 0; rowStart < rows; rowStart += stripRows) {
					checkSignal(signal, 'The GGUF merge')
					const rowCount = Math.min(stripRows, rows - rowStart)
					const row = expert * rows + rowStart
					const baseStrip =
						patchEntry !== undefined
							? patchEntry.values.slice(row * columns, (row + rowCount) * columns)
							: widenTensor(
									await source.read(srcStart + row * rowBytes, rowCount * rowBytes, signal),
									srcTensor.format,
								)
					const merged =
						pair !== undefined
							? addLoRAStrip(baseStrip, pair, rowStart, rowCount, factor, expert)
							: baseStrip
					const encoded = attempt(() => encodeGGUFValues(merged, targetFormat))
					if (!encoded.success) {
						throw new InferError(
							`The merged tensor ${quoteFaultText(srcTensor.name)} cannot be stored as ${targetFormat}.`,
							{
								code: 'ARGUMENT',
								context: { name: srcTensor.name, format: targetFormat, row },
								cause: encoded.error,
							},
						)
					}
					yield encoded.value
				}
			}
		}
		const pad = alignOffset(outBytes, alignment) - outBytes
		if (pad > 0) yield new Uint8Array(pad)
	}
	for (let index = 0; index < appendedSections.length; index += 1) {
		const entry = appendedSections[index]
		const outTensor = outTensors[srcTensors.length + index]
		if (entry === undefined || outTensor === undefined) continue
		const outBytes = computeTensorBytes(outTensor)
		for (let rowStart = 0; rowStart < entry.rows; rowStart += stripRows) {
			checkSignal(signal, 'The GGUF merge')
			const rowCount = Math.min(stripRows, entry.rows - rowStart)
			const strip = entry.values.slice(
				rowStart * entry.columns,
				(rowStart + rowCount) * entry.columns,
			)
			const encoded = attempt(() => encodeGGUFValues(strip, format))
			if (!encoded.success) {
				throw new InferError(
					`The merged tensor ${quoteFaultText(entry.name)} cannot be stored as ${format}.`,
					{
						code: 'ARGUMENT',
						context: { name: entry.name, format, row: rowStart },
						cause: encoded.error,
					},
				)
			}
			yield encoded.value
		}
		const pad = alignOffset(outBytes, alignment) - outBytes
		if (pad > 0) yield new Uint8Array(pad)
	}
}

/**
 * Scores labelled development rows with an initial head, traces every misclassified row through
 * `traceHead`, refits a replacement head through `Trainer` over augmented training rows, and reports labelled
 * flips through `countFlips`.
 *
 * @remarks
 * Validates `record` binding (`BINDING`), `record.pooling === 'mean'`, `record.labels` parity with
 * `question`, `weights`, `calibration`, `train`, `development`, and optional `augment` before any
 * backbone forward. Each development row is embedded once, scored before and after refitting, and
 * misclassified rows are traced in row order. When `augment` is omitted, each misclassified
 * development row is appended `weight` times (default `1`), carrying `group: row.group ?? "refit:<index>"`
 * whenever `weight > 1` so duplicates remain in one cross-validation fold. Rejects with `ABORT`
 * when `signal` aborts.
 *
 * @param options - The backbone, question, initial head, training rows, development rows, and trainer options
 * @returns The refitted trainer result, misclassified row traces, flip counts, augmented rows, and predictions
 *
 * @example
 * ```ts
 * const refit = await refitTracedHead({
 * 	backbone,
 * 	question,
 * 	record,
 * 	weights,
 * 	train,
 * 	development,
 * 	folds: 3,
 * })
 * refit.flips.total === development.length // true
 * ```
 */
export async function refitTracedHead(options: RefitHeadOptions): Promise<RefitHeadResult> {
	if (!isRecord(options)) {
		throw new InferError('The head refit options must be a plain object.', { code: 'ARGUMENT' })
	}
	const {
		backbone,
		question,
		record,
		weights,
		train,
		development,
		augment,
		target,
		folds,
		repeats,
		seed,
		penalties,
		threads,
		signal,
	} = options
	checkSignal(signal, 'The head refit')
	const weight = options.weight ?? 1
	if (!matchesCount(weight, 1)) {
		throw new InferError(`The refit augmentation weight is ${weight}; pass a positive integer.`, {
			code: 'ARGUMENT',
			context: { weight },
		})
	}
	if (record.base !== backbone.digest) {
		throw new InferError(
			`The head binds base ${quoteFaultText(record.base)}, not backbone ${quoteFaultText(backbone.digest)}.`,
			{ code: 'BINDING', context: { expected: record.base, actual: backbone.digest } },
		)
	}
	if (record.pooling !== 'mean') {
		throw new InferError(
			`The head pooling is ${quoteFaultText(record.pooling)}; traced refitting requires mean pooling.`,
			{ code: 'ARGUMENT', context: { pooling: record.pooling } },
		)
	}
	const trainerOptions: TrainerOptions = {
		backbone,
		depth: record.depth,
		question,
		...(target === undefined ? {} : { target }),
		...(folds === undefined ? {} : { folds }),
		...(repeats === undefined ? {} : { repeats }),
		...(seed === undefined ? {} : { seed }),
		...(penalties === undefined ? {} : { penalties }),
		...(threads === undefined ? {} : { threads }),
	}
	const settings = resolveTrainerSettings(trainerOptions)
	const classes = settings.labels.length
	if (
		record.labels.length !== classes ||
		record.labels.some((label, index) => label !== settings.labels[index])
	) {
		throw new InferError(
			'The head record labels do not match the candidate labels of the question.',
			{ code: 'ARGUMENT', context: { record: record.labels.length, question: classes } },
		)
	}
	checkHeadWeights(weights, classes)
	const { dimension } = backbone.architecture
	if (weights.mean.length !== dimension) {
		throw new InferError(
			`The head weights have width ${weights.mean.length}; the backbone embeds width ${dimension}.`,
			{ code: 'ARGUMENT', context: { classes, dimension, width: weights.mean.length } },
		)
	}
	if (
		!Number.isFinite(record.calibration.temperature) ||
		record.calibration.temperature <= 0 ||
		record.calibration.bias.length !== classes ||
		!record.calibration.bias.every(Number.isFinite)
	) {
		throw new InferError(
			`The head calibration requires a positive finite temperature and ${classes} finite label biases.`,
			{ code: 'ARGUMENT', context: { classes } },
		)
	}
	const admittedTrain = admitRows(train)
	const admittedDev = admitRows(development)
	const admittedAugment = augment === undefined ? undefined : admitRows(augment)
	const devLabelIndexes = inferRowLabels(admittedDev, settings)
	const expected = devLabelIndexes.map((index) => settings.labels[index] ?? '')
	const devTokens = encodeStates(admittedDev, backbone.tokenizer, backbone.limit)
	const features: Float32Array[] = []
	for (const tokens of devTokens) {
		checkSignal(signal, 'The head refit')
		features.push(await backbone.embed(tokens, record.depth, signal))
	}
	const initialDistributions = computeDistributions(
		computeHeadLogits(weights, features),
		classes,
		record.calibration,
		backbone.strict,
	)
	const before = admittedDev.map((_, rowIndex) => {
		const offset = rowIndex * classes
		const scores = Array.from({ length: classes }, (__, labelIndex) => ({
			labelIndex,
			score: initialDistributions[offset + labelIndex] ?? Number.NEGATIVE_INFINITY,
		}))
		const winner = scores.reduce((best, entry) => (entry.score > best.score ? entry : best))
		return settings.labels[winner.labelIndex] ?? ''
	})
	const mistakes = expected.flatMap((label, index) => (before[index] === label ? [] : [index]))
	const traces: RefitHeadTrace[] = []
	for (const index of mistakes) {
		checkSignal(signal, 'The head refit')
		const row = admittedDev[index]
		if (row === undefined) continue
		const trace = await traceHead({
			backbone,
			record,
			weights,
			state: row.state,
			...(signal === undefined ? {} : { signal }),
		})
		traces.push({
			index,
			row,
			expected: expected[index] ?? '',
			predicted: before[index] ?? '',
			trace,
		})
	}
	const addedRows: readonly TrainerRow[] =
		admittedAugment !== undefined
			? admittedAugment
			: mistakes.flatMap((index) => {
					const row = admittedDev[index]
					if (row === undefined) return []
					if (weight === 1) return [row]
					const group = row.group ?? `refit:${index}`
					return Array.from({ length: weight }, () => ({
						state: row.state,
						label: row.label,
						group,
					}))
				})
	const augmented: readonly TrainerRow[] = [...admittedTrain, ...addedRows]
	const trainer = new Trainer(trainerOptions)
	const result = await trainer.execute(augmented, signal)
	const refittedDistributions = computeDistributions(
		computeHeadLogits(result.weights, features),
		classes,
		result.record.calibration,
		backbone.strict,
	)
	const after = admittedDev.map((_, rowIndex) => {
		const offset = rowIndex * classes
		const scores = Array.from({ length: classes }, (__, labelIndex) => ({
			labelIndex,
			score: refittedDistributions[offset + labelIndex] ?? Number.NEGATIVE_INFINITY,
		}))
		const winner = scores.reduce((best, entry) => (entry.score > best.score ? entry : best))
		return settings.labels[winner.labelIndex] ?? ''
	})
	const flips = countFlips({ expected, before, after })
	return { result, traces, flips, augmented, before, after }
}

/**
 * Recalibrates a trained linear head's scalar readout temperature and per-label biases over a
 * target-domain labelled dataset while keeping all linear projection weights frozen.
 *
 * @remarks
 * Validates `options` through strict option resolution (`resolveOptions`) and checks `record.base`,
 * `record.pooling === 'mean'`, `record.signature` parity against `question`, `record.labels`,
 * `weights`, `record.calibration`, `record.dataset`, `record.metrics`, and non-empty class coverage
 * across `rows` before embedding any row. Embeds each target row once through `backbone.embed`,
 * runs `fitCalibration` over the frozen-weight logits, writes the updated `calibration`, target
 * `dataset` digest, `metrics.calibrated`, `metrics.auc`, and `metrics.accuracy` into an updated
 * `HeadRecord`, and serializes a drop-in GGUF v3 head byte array with `buildHeadGGUF`.
 *
 * @param options - The backbone, question, source head record and frozen weights, target rows, and signal
 * @returns The serialized GGUF v3 bytes, updated `HeadRecord`, frozen weights, before/after calibrations, and per-label readings
 *
 * @example
 * ```ts
 * const calibrated = await calibrateHead({ backbone, question, record, weights, rows })
 * calibrated.weights.matrix.length === weights.matrix.length // true
 * ```
 */
export async function calibrateHead(
	options: HeadCalibrationOptions,
): Promise<HeadCalibrationResult> {
	const resolved = resolveOptions(
		options,
		{
			backbone: requiredOption(
				(value): value is BackboneInterface =>
					isObject(value) && holds(() => 'architecture' in value && isRecord(value.architecture)),
			),
			question: requiredOption(isJudgeQuestion),
			record: requiredOption(
				(value): value is HeadRecord =>
					isRecord(value) &&
					holds(() => {
						const base = value['base']
						const depth = value['depth']
						const pooling = value['pooling']
						const signature = value['signature']
						const labels = value['labels']
						const calibration = value['calibration']
						const dataset = value['dataset']
						const seed = value['seed']
						const metrics = value['metrics']
						if (
							!isString(base) ||
							!isNumber(depth) ||
							!isString(pooling) ||
							!isString(signature) ||
							!isArray(labels) ||
							!labels.every(isString) ||
							!isRecord(calibration) ||
							!isString(dataset) ||
							!isSafeInteger(seed) ||
							!isRecord(metrics)
						) {
							return false
						}
						const temperature = calibration['temperature']
						const bias = calibration['bias']
						return (
							isFiniteNumber(temperature) &&
							temperature > 0 &&
							isArray(bias) &&
							bias.every(isFiniteNumber) &&
							Object.entries(metrics).every(
								([name, metricValue]) =>
									name.length > 0 && !name.includes('.') && isFiniteNumber(metricValue),
							)
						)
					}),
				{
					normalize: (value) => {
						const copied = attempt((): HeadRecord | undefined => {
							const {
								base,
								depth,
								pooling,
								signature,
								labels,
								calibration,
								dataset,
								seed,
								metrics,
							} = value
							if (
								!isString(base) ||
								!isNumber(depth) ||
								!isString(pooling) ||
								!isString(signature) ||
								!isArray(labels) ||
								!isRecord(calibration) ||
								!isString(dataset) ||
								!isSafeInteger(seed) ||
								!isRecord(metrics)
							) {
								return undefined
							}
							const { temperature, bias } = calibration
							if (!isFiniteNumber(temperature) || temperature <= 0 || !isArray(bias)) {
								return undefined
							}
							const rawLabels = [...labels]
							const copiedLabels = rawLabels.filter(isString)
							if (copiedLabels.length !== rawLabels.length) return undefined
							const rawBias = [...bias]
							const copiedBias = rawBias.filter(isFiniteNumber)
							if (copiedBias.length !== rawBias.length) return undefined
							const rawMetrics = Object.entries(metrics)
							const validEntries = rawMetrics.filter(
								(entry): entry is [string, number] =>
									entry[0].length > 0 && !entry[0].includes('.') && isFiniteNumber(entry[1]),
							)
							if (validEntries.length !== rawMetrics.length) return undefined
							return {
								base,
								depth,
								pooling,
								signature,
								labels: copiedLabels,
								calibration: {
									temperature,
									bias: copiedBias,
								},
								dataset,
								seed,
								metrics: Object.fromEntries(validEntries),
							}
						})
						if (!copied.success) {
							throw new InferError('The head record threw while being read.', {
								code: 'ARGUMENT',
							})
						}
						if (copied.value === undefined) {
							throw new InferError('The head record failed validation while being copied.', {
								code: 'ARGUMENT',
							})
						}
						return copied.value
					},
				},
			),
			weights: requiredOption(
				(value): value is HeadWeights =>
					isRecord(value) &&
					holds(
						() =>
							isFloat32Array(value['matrix']) &&
							isFloat32Array(value['bias']) &&
							isFloat32Array(value['mean']) &&
							isFloat32Array(value['scale']),
					),
				{
					normalize: (value) => {
						const copied = attempt((): HeadWeights | undefined => {
							const { matrix, bias, mean, scale } = value
							if (
								!isFloat32Array(matrix) ||
								!isFloat32Array(bias) ||
								!isFloat32Array(mean) ||
								!isFloat32Array(scale)
							) {
								return undefined
							}
							return {
								matrix: new Float32Array(matrix),
								bias: new Float32Array(bias),
								mean: new Float32Array(mean),
								scale: new Float32Array(scale),
							}
						})
						if (!copied.success) {
							throw new InferError('The head weights threw while being read.', {
								code: 'ARGUMENT',
							})
						}
						if (copied.value === undefined) {
							throw new InferError('The head weights must hold Float32Array tensors.', {
								code: 'ARGUMENT',
							})
						}
						return copied.value
					},
				},
			),
			rows: requiredOption((value): value is readonly TrainerRow[] => isArray(value)),
			target: optionalOption(isString),
			signal: optionalOption((value): value is AbortSignal => value instanceof AbortSignal),
		},
		{
			door: 'calibrateHead',
			refuse: (fault) => {
				if (fault.reason === 'unknown') {
					return new InferError(
						`The head calibration option ${quoteFaultText(fault.key ?? '')} is not recognized.`,
						{
							code: 'ARGUMENT',
							...(fault.key === undefined ? {} : { context: { key: fault.key } }),
						},
					)
				}
				const pathText = isString(fault.path) ? fault.path : fault.path.join('.')
				return new InferError(
					`The head calibration options failed validation at ${pathText || 'options'}.`,
					{ code: 'ARGUMENT' },
				)
			},
		},
	)
	const { backbone, question, record, weights, rows, target, signal } = resolved
	checkSignal(signal, 'The head calibration')
	if (!SHA256_PATTERN.test(record.base)) {
		throw new InferError(
			`The head base digest ${quoteFaultText(record.base)} must be a 64-character lowercase SHA-256 hex digest.`,
			{ code: 'ARGUMENT' },
		)
	}
	if (record.base !== backbone.digest) {
		throw new InferError(
			`The head binds base ${quoteFaultText(record.base)}, not backbone ${quoteFaultText(backbone.digest)}.`,
			{ code: 'BINDING', context: { expected: record.base, actual: backbone.digest } },
		)
	}
	if (record.pooling !== 'mean') {
		throw new InferError(
			`The head pooling is ${quoteFaultText(record.pooling)}; head recalibration requires mean pooling.`,
			{ code: 'ARGUMENT', context: { pooling: record.pooling } },
		)
	}
	const settings = resolveTrainerSettings({
		backbone,
		depth: record.depth,
		question,
		...(target === undefined ? {} : { target }),
	})
	if (!SHA256_PATTERN.test(record.signature)) {
		throw new InferError(
			`The head signature ${quoteFaultText(record.signature)} must be a 64-character lowercase SHA-256 hex digest.`,
			{ code: 'ARGUMENT' },
		)
	}
	const expectedSignature = await computeSignature(question)
	checkSignal(signal, 'The head calibration')
	if (record.signature !== expectedSignature) {
		throw new InferError(
			`The head binds signature ${quoteFaultText(record.signature)}, not question ${quoteFaultText(expectedSignature)}.`,
			{ code: 'BINDING', context: { expected: record.signature, actual: expectedSignature } },
		)
	}
	const classes = settings.labels.length
	if (
		record.labels.length !== classes ||
		record.labels.some((label, index) => label !== settings.labels[index])
	) {
		throw new InferError(
			'The head record labels do not match the candidate labels of the question.',
			{ code: 'ARGUMENT', context: { record: record.labels.length, question: classes } },
		)
	}
	checkHeadWeights(weights, classes)
	const { dimension } = backbone.architecture
	if (weights.mean.length !== dimension) {
		throw new InferError(
			`The head weights have width ${weights.mean.length}; the backbone embeds width ${dimension}.`,
			{ code: 'ARGUMENT', context: { classes, dimension, width: weights.mean.length } },
		)
	}
	if (
		!isFiniteNumber(record.calibration.temperature) ||
		record.calibration.temperature <= 0 ||
		!isArray(record.calibration.bias) ||
		record.calibration.bias.length !== classes ||
		!record.calibration.bias.every(isFiniteNumber)
	) {
		throw new InferError(
			`The head calibration requires a positive finite temperature and ${classes} finite label biases.`,
			{ code: 'ARGUMENT', context: { classes } },
		)
	}
	if (!SHA256_PATTERN.test(record.dataset)) {
		throw new InferError(
			`The head dataset digest ${quoteFaultText(record.dataset)} must be a 64-character lowercase SHA-256 hex digest.`,
			{ code: 'ARGUMENT' },
		)
	}
	const validMetrics = Object.entries(record.metrics).every(
		([name, value]) => name.length > 0 && !name.includes('.') && isFiniteNumber(value),
	)
	if (!validMetrics) {
		throw new InferError(
			'The head metrics must map non-empty single-segment keys to finite numbers.',
			{ code: 'ARGUMENT' },
		)
	}
	const before: Calibration = {
		temperature: record.calibration.temperature,
		bias: [...record.calibration.bias],
	}
	const admitted = admitRows(rows)
	const labelIndexes = inferRowLabels(admitted, settings)
	const emptyClass = settings.labels.findIndex((_, position) => !labelIndexes.includes(position))
	if (emptyClass >= 0) {
		const missingLabel = settings.labels[emptyClass] ?? ''
		throw new InferError(
			`No calibration row reads the label ${quoteFaultText(missingLabel)}; head calibration requires at least one row for every label.`,
			{ code: 'ARGUMENT', context: { label: missingLabel } },
		)
	}
	const encoded = encodeStates(admitted, backbone.tokenizer, backbone.limit)
	const features: Float32Array[] = []
	for (const tokens of encoded) {
		checkSignal(signal, 'The head calibration')
		const feature = await backbone.embed(tokens, record.depth, signal)
		const actual = isFloat32Array(feature) ? feature.length : 0
		if (!isFloat32Array(feature) || actual !== dimension) {
			throw new InferError(
				`The backbone returned ${actual} feature values; expected ${dimension}.`,
				{ code: 'ARGUMENT', context: { dimension, actual } },
			)
		}
		features.push(feature)
	}
	checkSignal(signal, 'The head calibration')
	const logits = computeHeadLogits(weights, features)
	const calibration = fitCalibration(logits, labelIndexes, classes, backbone.strict)
	const distributions = computeDistributions(logits, classes, calibration, backbone.strict)
	const aucs = computeLabelAUCs(distributions, labelIndexes, classes)
	const accuracy = computeAccuracy(distributions, labelIndexes, classes)
	const labels: readonly TrainerLabel[] = settings.labels.map((label, position) => ({
		label,
		rows: labelIndexes.filter((value) => value === position).length,
		auc: aucs[position] ?? 0,
		table: buildOperatingTable(
			extractScores(distributions, classes, position),
			labelIndexes.map((value) => value === position),
		),
	}))
	const auc = labels.reduce((sum, reading) => sum + reading.auc, 0) / labels.length
	const dataset = await computeDatasetDigest(admitted)
	checkSignal(signal, 'The head calibration')
	const updatedRecord: HeadRecord = {
		base: record.base,
		depth: record.depth,
		pooling: record.pooling,
		signature: record.signature,
		labels: [...settings.labels],
		calibration,
		dataset,
		seed: record.seed,
		metrics: {
			...record.metrics,
			calibrated: admitted.length,
			auc,
			accuracy,
		},
	}
	const bytes = buildHeadGGUF(updatedRecord, weights)
	return {
		bytes,
		record: updatedRecord,
		weights,
		calibration,
		before,
		labels,
	}
}

/**
 * Resolves and validates `FlipWagerOptions`, filling omitted fields with the flip-wager defaults.
 *
 * @remarks
 * Reads `options` safely inside an exception boundary so throwing getters reject deterministically.
 * Thrown when `options` is defined and not a valid `FlipWagerOptions` record (code `ARGUMENT`).
 *
 * @param options - Optional wager settings to validate and default
 * @returns The resolved `rate`, `alpha`, and `batch` settings
 *
 * @example
 * ```ts
 * resolveFlipWagerOptions({ batch: 4 }).batch // 4
 * ```
 */
export function resolveFlipWagerOptions(options?: FlipWagerOptions): Required<FlipWagerOptions> {
	const resolved = resolveOptionFields(
		options,
		{
			rate: defaultOption(
				(value): value is number => isFiniteNumber(value) && value > 0 && value < 1,
				FLIP_WAGER_RATE,
			),
			alpha: defaultOption(
				(value): value is number => isFiniteNumber(value) && value > 0 && value < 1,
				FLIP_WAGER_ALPHA,
			),
			batch: defaultOption(
				(value): value is number => isSafeInteger(value) && value >= 1,
				FLIP_WAGER_BATCH,
			),
		},
		{
			door: 'resolveFlipWagerOptions',
			refuse: () =>
				new InferError(
					'The flip wager options must hold a rate and alpha inside (0, 1) and a batch of at least 1.',
					{ code: 'ARGUMENT' },
				),
		},
	)
	return {
		rate: resolved.rate,
		alpha: resolved.alpha,
		batch: resolved.batch,
	}
}

/**
 * Validates one `AdapterScaleEvaluation` returned by `calibrateAdapter`'s evaluator and returns an
 * owned copy of its predictions and optional score.
 *
 * @remarks
 * Thrown when `evaluation` is not a plain object, its `predictions` array does not hold `count`
 * strings, or its optional `score` is not a finite number (code `ARGUMENT`).
 *
 * @param evaluation - The raw evaluation result returned for one candidate or batch
 * @param count - The expected prediction count matching the evaluated rows
 * @param scale - The candidate scale reported in refusal diagnostics
 * @returns An owned `AdapterScaleEvaluation` copy
 *
 * @example
 * ```ts
 * checkAdapterScaleEvaluation({ predictions: ['met'], score: 1 }, 1, 0.5).predictions // ['met']
 * ```
 */
export function checkAdapterScaleEvaluation(
	evaluation: unknown,
	count: number,
	scale: number,
): AdapterScaleEvaluation {
	if (
		!isRecord(evaluation) ||
		!isArray(evaluation.predictions) ||
		evaluation.predictions.length !== count ||
		!evaluation.predictions.every(isString)
	) {
		throw new InferError(
			`The evaluation at scale ${scale} must return ${count} string predictions.`,
			{ code: 'ARGUMENT', context: { scale, count } },
		)
	}
	if (evaluation.score !== undefined && !isFiniteNumber(evaluation.score)) {
		throw new InferError(`The evaluation score at scale ${scale} must be a finite number.`, {
			code: 'ARGUMENT',
			context: { scale },
		})
	}
	return {
		predictions: [...evaluation.predictions],
		...(evaluation.score === undefined ? {} : { score: evaluation.score }),
	}
}

/**
 * Advances the anytime negative-flip betting e-process by one observed row, returning the next
 * immutable `FlipWager` state.
 *
 * @remarks
 * Bets against the null hypothesis that the negative flip rate is at most `rate`. The bet size
 * `lambda` is the plug-in Kelly fraction `(pHat - rate) / (rate * (1 - rate))` from the
 * Krichevsky–Trofimov estimate `pHat = (negative + 0.5) / (rows + 1)` of the rows seen before this
 * one, floored at `0` and capped at `0.95 / rate` so the wealth factor `1 + lambda * (x - rate)`
 * stays positive. Because the bet depends only on earlier rows, the wealth is a nonnegative
 * supermartingale under the null, and Ville's inequality bounds the chance it ever reaches
 * `1 / alpha` by `alpha` at any stopping time. `evidence` holds the log wealth; `rejected` turns
 * true when it reaches `Math.log(1 / alpha)`, after which the wager stays frozen. Thrown when
 * `wager` is not a valid `FlipWager`, `flipped` is not a boolean, or `options` is not a valid
 * `FlipWagerOptions` (code `ARGUMENT`).
 *
 * @param wager - The current wager state; start from `FLIP_WAGER_START`
 * @param flipped - If `true`, the row turned a correct baseline prediction wrong; if `false`, it did not
 * @param options - The tolerated rate and Type-I bound; `batch` is ignored here
 * @returns The advanced wager state, or `wager` itself after it has rejected
 *
 * @example
 * ```ts
 * const wager = [true, true, true].reduce(
 * 	(current, flipped) => advanceFlipWager(current, flipped),
 * 	FLIP_WAGER_START,
 * )
 * wager.negative // 3
 * ```
 */
export function advanceFlipWager(
	wager: FlipWager,
	flipped: boolean,
	options?: FlipWagerOptions,
): FlipWager {
	const wagerOutcome = attempt(() => (isRecord(wager) ? { ...wager } : undefined))
	const wagerSnapshot = wagerOutcome.success ? wagerOutcome.value : undefined
	if (!isFlipWager(wagerSnapshot)) {
		throw new InferError('The flip wager must be a valid FlipWager state.', { code: 'ARGUMENT' })
	}
	if (!isBoolean(flipped)) {
		throw new InferError('The flip wager observation must be a boolean.', { code: 'ARGUMENT' })
	}
	const resolved = resolveFlipWagerOptions(options)
	if (wagerSnapshot.rejected) return wager
	const { rate, alpha } = resolved
	const outcome = flipped ? 1 : 0
	const estimate = (wagerSnapshot.negative + 0.5) / (wagerSnapshot.rows + 1)
	const kelly = estimate <= rate ? 0 : (estimate - rate) / (rate * (1 - rate))
	const lambda = Math.min(kelly, 0.95 / rate)
	const factor = 1 + lambda * (outcome - rate)
	const evidence = wagerSnapshot.evidence + Math.log(Math.max(1e-12, factor))
	return {
		rows: wagerSnapshot.rows + 1,
		negative: wagerSnapshot.negative + outcome,
		evidence,
		rejected: evidence >= Math.log(1 / alpha),
	}
}

/**
 * Sweeps candidate LoRA scales through zero-copy `adapter.scaled(scale)` views over a held fold
 * verified against group leaks through `checkFolds`, selecting the highest-scoring scale with zero
 * negative flips whenever one exists.
 *
 * @remarks
 * Validates `adapter`, `rows`, `scales`, `folds`, `fold`, `seed`, and optional `assignment` through
 * `checkFolds` before invoking `evaluate` so leaked groups reject immediately with `ARGUMENT` and
 * zero evaluations. When `baseline` is omitted, `adapter.scaled(0)` is evaluated once and reused if
 * `0` also appears in `scales`. Selects the scale maximizing `score` among candidates with
 * `flips.negative === 0` (`safe: true`), breaking ties by higher `flips.positive` then smaller
 * `Math.abs(scale)`. When every candidate causes negative flips (`safe: false`), selects the scale
 * with the fewest negative flips, breaking ties by highest `score` then smaller `Math.abs(scale)`.
 *
 * When `wager` is set, each candidate scale other than a cached scale `0` evaluates the held fold
 * in batches of `wager.batch` rows, in a fixed order seeded from `seed`, and advances an
 * `advanceFlipWager` e-process over each row. A candidate whose wager rejects stops at that row: its
 * `flips` and `predictions` cover the evaluated prefix in seeded order, its `wager.rejected` is
 * true, and it never counts as safe. A candidate whose wager never rejects evaluates every held row
 * and reports `predictions` and `flips` in held order, as without `wager`. Its `score` is the
 * row-weighted mean of the batch scores when every batch returns one, else held-fold accuracy.
 *
 * @param options - The adapter, rows, held-fold evaluator, candidate scales, fold settings, wager, and signal
 * @returns The selected scale, zero-copy scaled adapter view, flip report, safety flag, and all candidates
 *
 * @example
 * ```ts
 * const calibrated = await calibrateAdapter({
 * 	adapter,
 * 	rows,
 * 	folds: 3,
 * 	evaluate: (scaled, held) => ({ predictions: held.map((row) => row.label) }),
 * })
 * calibrated.safe // true
 * ```
 */
export async function calibrateAdapter(
	options: AdapterCalibrationOptions,
): Promise<AdapterCalibrationResult> {
	if (!isRecord(options)) {
		throw new InferError('The adapter calibration options must be a plain object.', {
			code: 'ARGUMENT',
		})
	}
	const { adapter, rows, evaluate, signal } = options
	checkSignal(signal, 'The adapter calibration')
	checkAdapterOptions(adapter)
	if (typeof adapter.scaled !== 'function') {
		throw new InferError('The adapter must expose a scaled(scale) zero-copy view method.', {
			code: 'ARGUMENT',
		})
	}
	if (typeof evaluate !== 'function') {
		throw new InferError('The adapter calibration evaluate option must be a function.', {
			code: 'ARGUMENT',
		})
	}
	const scales = options.scales ?? ADAPTER_CALIBRATION_SCALES
	if (
		!isArray(scales) ||
		scales.length === 0 ||
		!scales.every((scale) => isFiniteNumber(scale)) ||
		new Set(scales).size !== scales.length
	) {
		throw new InferError(
			'The adapter calibration scales must be a non-empty array of unique finite numbers.',
			{ code: 'ARGUMENT', context: { scales: isArray(scales) ? scales.length : -1 } },
		)
	}
	const folds = options.folds ?? TRAINER_FOLDS
	if (!matchesCount(folds, 2)) {
		throw new InferError(
			`The adapter calibration runs ${folds} folds; pass an integer of at least 2.`,
			{ code: 'ARGUMENT', context: { folds } },
		)
	}
	const fold = options.fold ?? 0
	if (!isSafeInteger(fold) || fold < 0 || fold >= folds) {
		throw new InferError(
			`The held fold index is ${fold}; pass an integer from 0 to ${folds - 1}.`,
			{ code: 'ARGUMENT', context: { fold, folds } },
		)
	}
	const seed = options.seed ?? TRAINER_SEED
	if (!Number.isSafeInteger(seed)) {
		throw new InferError(`The adapter calibration seed is ${seed}; pass a safe integer.`, {
			code: 'ARGUMENT',
			context: { seed },
		})
	}
	const wagerOptions =
		options.wager === undefined ? undefined : resolveFlipWagerOptions(options.wager)
	const batch = wagerOptions?.batch ?? FLIP_WAGER_BATCH
	const admitted = admitRows(rows)
	const strata = inferStrata(admitted)
	const distinctLabels = [...new Set(admitted.map((row) => row.label))]
	const groups = admitted.some((row) => row.group !== undefined)
		? admitted.map((row) => row.group)
		: undefined
	const assignment: readonly number[] =
		options.assignment === undefined
			? assignFolds(strata, folds, seed, groups)
			: [...options.assignment]
	if (
		assignment.length !== admitted.length ||
		!assignment.every((value) => isSafeInteger(value) && value >= 0 && value < folds)
	) {
		throw new InferError(
			`The fold assignment must hold ${admitted.length} integer fold indexes from 0 to ${folds - 1}.`,
			{
				code: 'ARGUMENT',
				context: { assignment: assignment.length, rows: admitted.length, folds },
			},
		)
	}
	const foldSettings: TrainerSettings = {
		depth: 1,
		labels: distinctLabels,
		target: undefined,
		folds,
		repeats: 1,
		seed,
		penalties: [0],
	}
	checkFolds(assignment, strata, foldSettings, groups)
	const held = assignment.flatMap((value, index) => (value === fold ? [index] : []))
	const heldRows = collectRows(admitted, held)
	const expected: readonly string[] =
		options.expected === undefined ? heldRows.map((row) => row.label) : [...options.expected]
	if (expected.length !== held.length || !expected.every(isString)) {
		throw new InferError(
			`The expected held-fold labels must hold ${held.length} strings matching the held fold.`,
			{ code: 'ARGUMENT', context: { expected: expected.length, held: held.length } },
		)
	}
	const baselineProvided = options.baseline
	if (
		baselineProvided !== undefined &&
		(!isArray(baselineProvided) ||
			baselineProvided.length !== held.length ||
			!baselineProvided.every(isString))
	) {
		throw new InferError(
			`The baseline held-fold predictions must hold ${held.length} strings matching the held fold.`,
			{
				code: 'ARGUMENT',
				context: {
					baseline: isArray(baselineProvided) ? baselineProvided.length : -1,
					held: held.length,
				},
			},
		)
	}
	const cachedZero =
		baselineProvided === undefined
			? checkAdapterScaleEvaluation(
					await evaluate(adapter.scaled(0), heldRows, held, signal),
					held.length,
					0,
				)
			: undefined
	const baseline: readonly string[] =
		baselineProvided === undefined ? [...(cachedZero?.predictions ?? [])] : [...baselineProvided]
	const random = seededRandom((seed ^ 0x517cc1b7) >>> 0)
	const order: readonly number[] =
		wagerOptions === undefined
			? []
			: held
					.map((_, position) => ({ position, key: random() }))
					.toSorted((one, two) => one.key - two.key || one.position - two.position)
					.map((entry) => entry.position)
	const candidates: AdapterScaleCandidate[] = []
	for (const scale of scales) {
		checkSignal(signal, 'The adapter calibration')
		if (wagerOptions === undefined || (scale === 0 && cachedZero !== undefined)) {
			const evaluation =
				scale === 0 && cachedZero !== undefined
					? cachedZero
					: checkAdapterScaleEvaluation(
							await evaluate(adapter.scaled(scale), heldRows, held, signal),
							held.length,
							scale,
						)
			const predictions = evaluation.predictions
			const flips = countFlips({ expected, before: baseline, after: predictions })
			const score = evaluation.score ?? (flips.kept + flips.positive) / flips.total
			const settled =
				wagerOptions === undefined
					? undefined
					: order.reduce(
							(current, position) =>
								advanceFlipWager(
									current,
									baseline[position] === expected[position] &&
										predictions[position] !== expected[position],
									wagerOptions,
								),
							FLIP_WAGER_START,
						)
			candidates.push({
				scale,
				score,
				flips,
				predictions,
				...(settled === undefined ? {} : { wager: settled }),
			})
			continue
		}
		const scaled = adapter.scaled(scale)
		const batchLog: Array<{
			readonly sliceCount: number
			readonly positions: readonly number[]
			readonly predictions: readonly string[]
			readonly score: number | undefined
			readonly wager: FlipWager
		}> = []
		for (let start = 0; start < order.length; start += batch) {
			checkSignal(signal, 'The adapter calibration')
			const previousWager = batchLog.at(-1)?.wager ?? FLIP_WAGER_START
			const slice = order.slice(start, start + batch)
			const evaluation = checkAdapterScaleEvaluation(
				await evaluate(scaled, collectRows(heldRows, slice), collectRows(held, slice), signal),
				slice.length,
				scale,
			)
			const settled = slice.reduce<{
				readonly wager: FlipWager
				readonly positions: readonly number[]
				readonly predictions: readonly string[]
			}>(
				(state, position, offset) => {
					if (state.wager.rejected) return state
					const prediction = evaluation.predictions[offset] ?? ''
					const nextWager = advanceFlipWager(
						state.wager,
						baseline[position] === expected[position] && prediction !== expected[position],
						wagerOptions,
					)
					return {
						wager: nextWager,
						positions: [...state.positions, position],
						predictions: [...state.predictions, prediction],
					}
				},
				{ wager: previousWager, positions: [], predictions: [] },
			)
			batchLog.push({
				sliceCount: slice.length,
				positions: settled.positions,
				predictions: settled.predictions,
				score: evaluation.score,
				wager: settled.wager,
			})
			if (settled.wager.rejected) break
		}
		const wager = batchLog.at(-1)?.wager ?? FLIP_WAGER_START
		const byPosition = new Map<number, string>(
			batchLog.flatMap((entry) =>
				entry.positions.map((position, index): [number, string] => [
					position,
					entry.predictions[index] ?? '',
				]),
			),
		)
		const evaluatedPositions = batchLog.flatMap((entry) => entry.positions)
		const positions = wager.rejected ? evaluatedPositions : held.map((_, position) => position)
		const predictions = positions.map((position) => byPosition.get(position) ?? '')
		const flips = countFlips({
			expected: collectRows(expected, positions),
			before: collectRows(baseline, positions),
			after: predictions,
		})
		const totalSliced = batchLog.reduce((sum, entry) => sum + entry.sliceCount, 0)
		const allScored = batchLog.length > 0 && batchLog.every((entry) => entry.score !== undefined)
		const weightedScore = batchLog.reduce(
			(sum, entry) => sum + (entry.score ?? 0) * entry.sliceCount,
			0,
		)
		const score =
			allScored && totalSliced > 0
				? weightedScore / totalSliced
				: (flips.kept + flips.positive) / flips.total
		candidates.push({ scale, score, flips, predictions, wager })
	}
	const zeroFlip = candidates.filter(
		(entry) => entry.flips.negative === 0 && entry.wager?.rejected !== true,
	)
	const safe = zeroFlip.length > 0
	const pool = safe ? zeroFlip : candidates
	const chosen = pool.reduce((best, candidate) => {
		if (!safe && candidate.flips.negative !== best.flips.negative) {
			return candidate.flips.negative < best.flips.negative ? candidate : best
		}
		if (candidate.score !== best.score) {
			return candidate.score > best.score ? candidate : best
		}
		if (candidate.flips.positive !== best.flips.positive) {
			return candidate.flips.positive > best.flips.positive ? candidate : best
		}
		const bestDistance = Math.abs(best.scale)
		const candidateDistance = Math.abs(candidate.scale)
		if (candidateDistance !== bestDistance) {
			return candidateDistance < bestDistance ? candidate : best
		}
		return candidate.scale < best.scale ? candidate : best
	})
	return {
		scale: chosen.scale,
		adapter: adapter.scaled(chosen.scale),
		score: chosen.score,
		flips: chosen.flips,
		safe,
		held,
		assignment,
		candidates,
	}
}

/**
 * Streams a bounded-memory weight comparison between two GGUF `ByteSourceInterface` files,
 * reporting per-tensor Frobenius norm, relative delta, max abs delta, and raw-byte identity.
 *
 * @remarks
 * Reads only the GGUF headers upfront and compares every tensor in `chunk`-byte slices and
 * `strip`-row widened strips without loading either full weight file into memory. Untouched tensors
 * with identical format and raw bytes report `exact: true`, `bytes: 0`, `frobenius: 0`,
 * `relative: 0`, and `maximum: 0`. Refuses mismatched tensor sets or dimensions with `BINDING`,
 * unsupported widened tensor formats with `UNSUPPORTED`, invalid chunk/strip sizes with `ARGUMENT`,
 * and aborted signals with `ABORT`.
 *
 * @param options - The baseline and candidate GGUF byte sources, optional slice bounds, and signal
 * @returns Per-tensor and aggregate Frobenius, relative, maximum, and exact-match statistics
 *
 * @example
 * ```ts
 * const diff = await diffWeights({ before: baseSource, after: mergedSource })
 * diff.unchanged + diff.changed === diff.tensors.length // true
 * ```
 */
export async function diffWeights(options: WeightDiffOptions): Promise<WeightDiffResult> {
	if (!isRecord(options)) {
		throw new InferError(
			'The weight diff options must be a plain object carrying before and after.',
			{
				code: 'ARGUMENT',
			},
		)
	}
	const { before, after, signal } = options
	checkSignal(signal, 'The weight diff')
	if (
		!isObject(before) ||
		typeof Reflect.get(before, 'read') !== 'function' ||
		!isObject(after) ||
		typeof Reflect.get(after, 'read') !== 'function'
	) {
		throw new InferError(
			'The weight diff before and after inputs must implement ByteSourceInterface.',
			{ code: 'ARGUMENT' },
		)
	}
	const chunkBytes = options.chunk ?? MERGE_CHUNK_BYTES
	if (!isSafeInteger(chunkBytes) || chunkBytes < 1) {
		throw new InferError(`The weight diff chunk size ${chunkBytes} must be a positive integer.`, {
			code: 'ARGUMENT',
			context: { chunk: chunkBytes },
		})
	}
	const stripRows = options.strip ?? MERGE_ROW_STRIP
	if (!isSafeInteger(stripRows) || stripRows < 1) {
		throw new InferError(`The weight diff strip height ${stripRows} must be a positive integer.`, {
			code: 'ARGUMENT',
			context: { strip: stripRows },
		})
	}
	const beforeHeader = await readGGUF(before, signal)
	const afterHeader = await readGGUF(after, signal)
	const afterByName = new Map<string, GGUFTensor>(
		afterHeader.tensors.map((tensor) => [tensor.name, tensor]),
	)
	const beforeNames = new Set(beforeHeader.tensors.map((tensor) => tensor.name))
	const extra = afterHeader.tensors.find((tensor) => !beforeNames.has(tensor.name))
	if (extra !== undefined) {
		throw new InferError(
			`The candidate GGUF file carries extra tensor ${quoteFaultText(extra.name)} absent from baseline.`,
			{ code: 'BINDING', context: { name: extra.name } },
		)
	}
	const paired: Array<{ readonly left: GGUFTensor; readonly right: GGUFTensor }> =
		beforeHeader.tensors.map((left) => {
			const right = afterByName.get(left.name)
			if (right === undefined) {
				throw new InferError(
					`The candidate GGUF file lacks baseline tensor ${quoteFaultText(left.name)}.`,
					{ code: 'BINDING', context: { name: left.name } },
				)
			}
			if (
				left.dimensions.length !== right.dimensions.length ||
				left.dimensions.some((extent, index) => extent !== right.dimensions[index])
			) {
				throw new InferError(
					`The tensor ${quoteFaultText(left.name)} has dimensions [${left.dimensions.join(', ')}] in baseline and [${right.dimensions.join(', ')}] in candidate.`,
					{
						code: 'BINDING',
						context: { name: left.name, before: left.dimensions, after: right.dimensions },
					},
				)
			}
			return { left, right }
		})
	const records: Array<{
		readonly left: GGUFTensor
		readonly entry: TensorWeightDiff
		readonly diffSumSq: number
		readonly baseSumSq: number | undefined
	}> = []
	for (const { left, right } of paired) {
		checkSignal(signal, 'The weight diff')
		const leftBytes = computeTensorBytes(left)
		const rightBytes = computeTensorBytes(right)
		const leftStart = beforeHeader.offset + left.offset
		const rightStart = afterHeader.offset + right.offset
		const overlap = Math.min(leftBytes, rightBytes)
		let differingBytes = Math.abs(leftBytes - rightBytes)
		for (let pos = 0; pos < overlap; pos += chunkBytes) {
			checkSignal(signal, 'The weight diff')
			const sliceLength = Math.min(chunkBytes, overlap - pos)
			const leftSlice = await before.read(leftStart + pos, sliceLength, signal)
			const rightSlice = await after.read(rightStart + pos, sliceLength, signal)
			for (let byteIndex = 0; byteIndex < sliceLength; byteIndex += 1) {
				if (leftSlice[byteIndex] !== rightSlice[byteIndex]) differingBytes += 1
			}
		}
		const exact = left.format === right.format && differingBytes === 0
		if (exact) {
			records.push({
				left,
				entry: {
					name: left.name,
					dimensions: [...left.dimensions],
					before: left.format,
					after: right.format,
					exact: true,
					bytes: 0,
					frobenius: 0,
					relative: 0,
					maximum: 0,
				},
				diffSumSq: 0,
				baseSumSq: undefined,
			})
			continue
		}
		if (!MERGE_SOURCE_FORMATS.includes(left.format)) {
			throw new InferError(
				`The baseline tensor ${quoteFaultText(left.name)} uses unsupported format ${quoteFaultText(left.format)}.`,
				{ code: 'UNSUPPORTED', context: { name: left.name, format: left.format } },
			)
		}
		if (!MERGE_SOURCE_FORMATS.includes(right.format)) {
			throw new InferError(
				`The candidate tensor ${quoteFaultText(right.name)} uses unsupported format ${quoteFaultText(right.format)}.`,
				{ code: 'UNSUPPORTED', context: { name: right.name, format: right.format } },
			)
		}
		const elements = computeElements(left.dimensions)
		const leftBlock = GGUF_BLOCKS[left.format]
		const rightBlock = GGUF_BLOCKS[right.format]
		if (elements % leftBlock.elements !== 0 || elements % rightBlock.elements !== 0) {
			throw new InferError(
				`The tensor ${quoteFaultText(left.name)} element count ${elements} is not aligned to its format blocks.`,
				{
					code: 'FORMAT',
					context: {
						name: left.name,
						elements,
						before: leftBlock.elements,
						after: rightBlock.elements,
					},
				},
			)
		}
		const smallBlock = Math.min(leftBlock.elements, rightBlock.elements)
		const largeBlock = Math.max(leftBlock.elements, rightBlock.elements)
		const unitElements =
			Array.from({ length: smallBlock }, (_, index) => largeBlock * (index + 1)).find(
				(candidate) => candidate % smallBlock === 0,
			) ?? largeBlock * smallBlock
		const firstExtent = left.dimensions[0] ?? 0
		const rowAligned =
			left.dimensions.length >= 2 && firstExtent > 0 && firstExtent % unitElements === 0
		const unitBytes = Math.max(
			(unitElements / leftBlock.elements) * leftBlock.bytes,
			(unitElements / rightBlock.elements) * rightBlock.bytes,
		)
		const stripElements = rowAligned
			? Math.max(
					1,
					Math.min(
						stripRows,
						Math.max(
							1,
							Math.floor(
								chunkBytes /
									Math.max(
										(firstExtent / leftBlock.elements) * leftBlock.bytes,
										(firstExtent / rightBlock.elements) * rightBlock.bytes,
									),
							),
						),
					),
				) * firstExtent
			: Math.max(1, Math.min(stripRows, Math.max(1, Math.floor(chunkBytes / unitBytes)))) *
				unitElements
		let diffSumSq = 0
		let baseSumSq = 0
		let maxAbs = 0
		for (let elemPos = 0; elemPos < elements; elemPos += stripElements) {
			checkSignal(signal, 'The weight diff')
			const count = Math.min(stripElements, elements - elemPos)
			const leftRaw = await before.read(
				leftStart + (elemPos / leftBlock.elements) * leftBlock.bytes,
				(count / leftBlock.elements) * leftBlock.bytes,
				signal,
			)
			const rightRaw = await after.read(
				rightStart + (elemPos / rightBlock.elements) * rightBlock.bytes,
				(count / rightBlock.elements) * rightBlock.bytes,
				signal,
			)
			const leftWide = widenTensor(leftRaw, left.format)
			const rightWide = widenTensor(rightRaw, right.format)
			for (let index = 0; index < count; index += 1) {
				const leftVal = leftWide[index] ?? 0
				const rightVal = rightWide[index] ?? 0
				const delta = rightVal - leftVal
				const absDelta = Math.abs(delta)
				diffSumSq += delta * delta
				baseSumSq += leftVal * leftVal
				if (absDelta > maxAbs) maxAbs = absDelta
			}
		}
		const frobenius = Math.sqrt(diffSumSq)
		const baseNorm = Math.sqrt(baseSumSq)
		const relative =
			frobenius === 0 ? 0 : baseNorm === 0 ? Number.POSITIVE_INFINITY : frobenius / baseNorm
		records.push({
			left,
			entry: {
				name: left.name,
				dimensions: [...left.dimensions],
				before: left.format,
				after: right.format,
				exact: false,
				bytes: differingBytes,
				frobenius,
				relative,
				maximum: maxAbs,
			},
			diffSumSq,
			baseSumSq,
		})
	}
	const totalDiffSumSq = records.reduce((sum, item) => sum + item.diffSumSq, 0)
	const frobenius = Math.sqrt(totalDiffSumSq)
	const exactBaseSums: number[] = []
	if (frobenius > 0) {
		for (const item of records) {
			if (item.baseSumSq !== undefined || !MERGE_SOURCE_FORMATS.includes(item.left.format)) {
				continue
			}
			const elements = computeElements(item.left.dimensions)
			const block = GGUF_BLOCKS[item.left.format]
			if (elements % block.elements !== 0) continue
			const start = beforeHeader.offset + item.left.offset
			const firstExtent = item.left.dimensions[0] ?? 0
			const rowAligned =
				item.left.dimensions.length >= 2 && firstExtent > 0 && firstExtent % block.elements === 0
			const stripElements = rowAligned
				? Math.max(
						1,
						Math.min(
							stripRows,
							Math.max(1, Math.floor(chunkBytes / ((firstExtent / block.elements) * block.bytes))),
						),
					) * firstExtent
				: Math.max(1, Math.min(stripRows, Math.max(1, Math.floor(chunkBytes / block.bytes)))) *
					block.elements
			let baseSumSq = 0
			for (let elemPos = 0; elemPos < elements; elemPos += stripElements) {
				checkSignal(signal, 'The weight diff')
				const count = Math.min(stripElements, elements - elemPos)
				const raw = await before.read(
					start + (elemPos / block.elements) * block.bytes,
					(count / block.elements) * block.bytes,
					signal,
				)
				const widened = widenTensor(raw, item.left.format)
				for (let index = 0; index < count; index += 1) {
					const value = widened[index] ?? 0
					baseSumSq += value * value
				}
			}
			exactBaseSums.push(baseSumSq)
		}
	}
	const totalBaseSumSq =
		records.reduce((sum, item) => sum + (item.baseSumSq ?? 0), 0) +
		exactBaseSums.reduce((sum, value) => sum + value, 0)
	const totalBaseNorm = Math.sqrt(totalBaseSumSq)
	const relative =
		frobenius === 0 ? 0 : totalBaseNorm === 0 ? Number.POSITIVE_INFINITY : frobenius / totalBaseNorm
	const tensors = records.map((item) => item.entry)
	const maximum = tensors.reduce((peak, entry) => Math.max(peak, entry.maximum), 0)
	const unchanged = tensors.filter((entry) => entry.exact).length
	return {
		tensors,
		frobenius,
		relative,
		maximum,
		unchanged,
		changed: tensors.length - unchanged,
	}
}

/**
 * Combines `N >= 1` weighted `AdapterInterface` instances into one immutable `Adapter` whose
 * weight delta equals the weighted sum of every input adapter's delta.
 *
 * @remarks
 * Validates non-empty entries, finite scalar weights, compatible decoder `family`, compatible
 * `base` digests, and matching `(rows, columns, experts)` shapes per shared target. When every
 * contributor to a target shares the same rank and identical `down` basis matrix (including a
 * single contributor), performs an exact linear merge without increasing rank; otherwise performs
 * exact block-stacked rank concatenation (`down = [A_1; ...; A_m]`, `up = [s_1 B_1, ..., s_m B_m]`)
 * within each expert's slice so cross terms remain identically zero. Serializes through `buildAdapterGGUF` to derive the exact
 * SHA-256 `digest` of the returned `Adapter`. Refuses invalid inputs with `ARGUMENT`, incompatible
 * families, bases, or tensor shapes with `BINDING`, and aborted signals with `ABORT`.
 *
 * @param entries - One or more weighted adapters to combine
 * @param options - Optional combined LoRA alpha, base digest binding check, and abort signal
 * @returns The combined immutable `Adapter` instance
 *
 * @example
 * ```ts
 * const combined = await combineAdapters([
 * 	{ adapter: verdictAdapter, weight: 0.5 },
 * 	{ adapter: rewordAdapter, weight: 0.5 },
 * ])
 * combined.scale // 1
 * ```
 */
export async function combineAdapters(
	entries: readonly AdapterCombinationEntry[],
	options?: AdapterCombinationOptions,
): Promise<Adapter> {
	const signal = options?.signal
	checkSignal(signal, 'The adapter combine')
	if (!isArray(entries) || entries.length === 0) {
		throw new InferError('The adapter combine requires at least one adapter entry.', {
			code: 'ARGUMENT',
		})
	}
	if (options !== undefined && !isRecord(options)) {
		throw new InferError('The adapter combine options must be a plain object.', {
			code: 'ARGUMENT',
		})
	}
	const explicitBase = options?.base
	if (
		explicitBase !== undefined &&
		(!isString(explicitBase) || !SHA256_PATTERN.test(explicitBase))
	) {
		throw new InferError(
			`The adapter combine base digest ${quoteFaultText(String(explicitBase))} must be a 64-character lowercase SHA-256 hex string.`,
			{ code: 'ARGUMENT', context: { base: explicitBase } },
		)
	}
	const checkedEntries = entries.map((entry, index) => {
		if (!isRecord(entry) || !isObject(entry.adapter)) {
			throw new InferError(`The adapter combine entry at index ${index} must carry an adapter.`, {
				code: 'ARGUMENT',
				context: { entry: index },
			})
		}
		checkAdapterOptions(entry.adapter)
		const weight = entry.weight ?? 1
		if (!isFiniteNumber(weight)) {
			throw new InferError(
				`The adapter combine weight at index ${index} is ${weight}; pass a finite number.`,
				{ code: 'ARGUMENT', context: { entry: index, weight } },
			)
		}
		return { adapter: entry.adapter, weight }
	})
	const [firstEntry] = checkedEntries
	if (firstEntry === undefined) {
		throw new InferError('The adapter combine requires at least one adapter entry.', {
			code: 'ARGUMENT',
		})
	}
	const family = firstEntry.adapter.family
	const mismatchedFamily = checkedEntries.find((entry) => entry.adapter.family !== family)
	if (mismatchedFamily !== undefined) {
		throw new InferError(
			`The adapters target incompatible families ${quoteFaultText(family)} and ${quoteFaultText(mismatchedFamily.adapter.family)}.`,
			{ code: 'BINDING', context: { expected: family, actual: mismatchedFamily.adapter.family } },
		)
	}
	const declaredBases = [
		...new Set(
			checkedEntries.flatMap((entry) =>
				entry.adapter.base === undefined ? [] : [entry.adapter.base],
			),
		),
	]
	if (explicitBase !== undefined) {
		const wrongBase = declaredBases.find((base) => base !== explicitBase)
		if (wrongBase !== undefined) {
			throw new InferError(
				`An input adapter binds base ${quoteFaultText(wrongBase)}, differing from expected base ${quoteFaultText(explicitBase)}.`,
				{ code: 'BINDING', context: { expected: explicitBase, actual: wrongBase } },
			)
		}
	} else if (declaredBases.length > 1) {
		throw new InferError(
			`The input adapters bind conflicting bases ${declaredBases.map(quoteFaultText).join(' and ')}.`,
			{ code: 'BINDING', context: { bases: declaredBases } },
		)
	}
	const resolvedBase = explicitBase ?? declaredBases[0]
	const outAlpha = options?.alpha ?? firstEntry.adapter.alpha
	if (!isFiniteNumber(outAlpha) || outAlpha <= 0) {
		throw new InferError(
			`The combined adapter alpha is ${outAlpha}; pass a positive finite number.`,
			{ code: 'ARGUMENT', context: { alpha: outAlpha } },
		)
	}
	const grouped = new Map<
		string,
		Array<{ readonly pair: AdapterPair; readonly coefficient: number }>
	>()
	for (const entry of checkedEntries) {
		for (const pair of entry.adapter.pairs) {
			const coefficient = entry.weight * entry.adapter.scale * (pair.alpha / pair.rank)
			const bucket = grouped.get(pair.name)
			if (bucket === undefined) {
				grouped.set(pair.name, [{ pair, coefficient }])
			} else {
				bucket.push({ pair, coefficient })
			}
		}
	}
	const orderedKeys = [...grouped.keys()].toSorted((leftKey, rightKey) => {
		const leftPair = grouped.get(leftKey)?.[0]?.pair
		const rightPair = grouped.get(rightKey)?.[0]?.pair
		if (leftPair === undefined || rightPair === undefined) return leftKey.localeCompare(rightKey)
		return (
			leftPair.layer - rightPair.layer ||
			ADAPTER_TARGETS.indexOf(leftPair.target) - ADAPTER_TARGETS.indexOf(rightPair.target)
		)
	})
	const combinedPairs: readonly AdapterPair[] = orderedKeys.map((name) => {
		const bucket = grouped.get(name) ?? []
		const [head] = bucket
		if (head === undefined) {
			throw new InferError(`The combined target ${quoteFaultText(name)} holds no pairs.`, {
				code: 'ARGUMENT',
				context: { name },
			})
		}
		const { layer, group, slot, target, columns, rows, experts } = head.pair
		const slices = experts ?? 1
		const stacked = experts === undefined ? {} : { experts }
		for (const item of bucket) {
			if (
				item.pair.layer !== layer ||
				item.pair.target !== target ||
				item.pair.columns !== columns ||
				item.pair.rows !== rows ||
				item.pair.experts !== experts
			) {
				const expected = computeStackedExtents([columns, rows], experts)
				const actual = computeStackedExtents([item.pair.columns, item.pair.rows], item.pair.experts)
				throw new InferError(
					`The adapters disagree on shape for ${quoteFaultText(name)}: [${expected.join(', ')}] vs [${actual.join(', ')}].`,
					{ code: 'BINDING', context: { name, expected, actual } },
				)
			}
		}
		const matchingBasis =
			bucket.length === 1 ||
			bucket.every(
				(item) =>
					item.pair.rank === head.pair.rank &&
					item.pair.down.every((value, index) => value === head.pair.down[index]),
			)
		if (matchingBasis) {
			const rank = head.pair.rank
			const down = Float32Array.from(head.pair.down)
			const up = new Float32Array(slices * rows * rank)
			const scaleFactor = rank / outAlpha
			for (let index = 0; index < up.length; index += 1) {
				let sum = 0
				for (let itemIndex = 0; itemIndex < bucket.length; itemIndex += 1) {
					const item = bucket[itemIndex]
					if (item === undefined) continue
					sum += item.coefficient * (item.pair.up[index] ?? 0)
				}
				const value = Math.fround(scaleFactor * sum)
				if (!Number.isFinite(value)) {
					throw new InferError(
						`The combined up projection for ${quoteFaultText(name)} overflowed single precision.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
				up[index] = value
			}
			return {
				name,
				layer,
				group,
				slot,
				target,
				columns,
				rows,
				rank,
				alpha: outAlpha,
				down,
				up,
				...stacked,
			}
		}
		const totalRank = bucket.reduce((sum, item) => sum + item.pair.rank, 0)
		if (
			!isSafeInteger(totalRank) ||
			!isSafeInteger(slices * totalRank * columns) ||
			!isSafeInteger(slices * rows * totalRank)
		) {
			throw new InferError(
				`The combined rank ${totalRank} for ${quoteFaultText(name)} exceeds safe integer limits.`,
				{ code: 'ARGUMENT', context: { name, rank: totalRank } },
			)
		}
		const down = new Float32Array(slices * totalRank * columns)
		const up = new Float32Array(slices * rows * totalRank)
		let rankOffset = 0
		for (let itemIndex = 0; itemIndex < bucket.length; itemIndex += 1) {
			const item = bucket[itemIndex]
			if (item === undefined) continue
			const span = item.pair.rank * columns
			for (let expert = 0; expert < slices; expert += 1) {
				down.set(
					item.pair.down.subarray(expert * span, (expert + 1) * span),
					(expert * totalRank + rankOffset) * columns,
				)
			}
			const factor = (totalRank * item.coefficient) / outAlpha
			for (let row = 0; row < slices * rows; row += 1) {
				const dstRow = row * totalRank + rankOffset
				const srcRow = row * item.pair.rank
				for (let col = 0; col < item.pair.rank; col += 1) {
					const value = Math.fround(factor * (item.pair.up[srcRow + col] ?? 0))
					if (!Number.isFinite(value)) {
						throw new InferError(
							`The combined up projection for ${quoteFaultText(name)} overflowed single precision.`,
							{ code: 'ARGUMENT', context: { name } },
						)
					}
					up[dstRow + col] = value
				}
			}
			rankOffset += item.pair.rank
		}
		return {
			name,
			layer,
			group,
			slot,
			target,
			columns,
			rows,
			rank: totalRank,
			alpha: outAlpha,
			down,
			up,
			...stacked,
		}
	})
	checkSignal(signal, 'The adapter combine')
	const placeholderOptions: AdapterOptions = {
		digest: '0'.repeat(64),
		family,
		alpha: outAlpha,
		...(resolvedBase === undefined ? {} : { base: resolvedBase }),
		scale: 1,
		pairs: combinedPairs,
	}
	const ggufBytes = buildAdapterGGUF(placeholderOptions)
	const digest = await digestBytes(ggufBytes)
	return new Adapter({
		digest,
		family,
		alpha: outAlpha,
		...(resolvedBase === undefined ? {} : { base: resolvedBase }),
		scale: 1,
		pairs: combinedPairs,
	})
}

/**
 * Permutes one full-rank `SectionEntry` between GGUF layout and Hugging Face safetensors layout
 * for `llama` rotary projections (`attn_q`, `attn_k`) and `qwen35` grouped-value DeltaNet
 * projections (`values !== keys`).
 *
 * @remarks
 * Inverts GGUF adjacent-pair rotary rows through `deinterleaveRotary` when `toGGUF` is `false`
 * (and applies `interleaveRotary` when `toGGUF` is `true`). On `qwen35` architectures with
 * `delta.values !== delta.keys`, permutes value-head blocks across `attn_qkv`, `attn_gate`,
 * `ssm_alpha`, `ssm_beta`, `ssm_conv1d`, `ssm_dt`, `ssm_a`, and `ssm_out`. Returns `entry`
 * unchanged when `architecture` is absent or no layout transform applies.
 *
 * @param entry - The full-rank section tensor entry
 * @param architecture - Optional base decoder architecture carrying head counts
 * @param toGGUF - If `true`, converts Hugging Face order to GGUF order; if `false`, GGUF to Hugging Face
 * @returns The layout-permuted `SectionEntry`
 *
 * @example
 * ```ts
 * permuteSectionEntry(entry, undefined, false) === entry // true
 * ```
 */
export function permuteSectionEntry(
	entry: SectionEntry,
	architecture: Architecture | undefined,
	toGGUF: boolean,
): SectionEntry {
	if (architecture === undefined) return entry
	if (
		ARCHITECTURE_FAMILIES[architecture.family].interleaved &&
		(entry.target === 'attn_q' || entry.target === 'attn_k')
	) {
		const heads = entry.target === 'attn_q' ? architecture.queries : architecture.groups
		const expectedRows = heads * architecture.head
		if (entry.rows !== expectedRows) {
			throw new InferError(
				`The ${entry.target} section entry ${quoteFaultText(entry.name)} has ${entry.rows} rows; expected ${expectedRows}.`,
				{
					code: 'BINDING',
					context: { name: entry.name, rows: entry.rows, expected: expectedRows },
				},
			)
		}
		const bytes = new Uint8Array(
			entry.values.buffer,
			entry.values.byteOffset,
			entry.values.byteLength,
		)
		const rowBytes = entry.columns * 4
		const reordered = toGGUF
			? interleaveRotary(bytes, heads, rowBytes)
			: deinterleaveRotary(bytes, heads, rowBytes)
		return { ...entry, values: new Float32Array(reordered.buffer) }
	}
	const delta = architecture.delta
	if (delta === undefined || delta.values === delta.keys) return entry
	const { keys, values, head } = delta
	if (
		!isSafeInteger(keys) ||
		keys < 1 ||
		!isSafeInteger(values) ||
		values < 1 ||
		values % keys !== 0 ||
		!isSafeInteger(head) ||
		head < 1
	) {
		throw new InferError('The delta architecture head counts are invalid for permutation.', {
			code: 'FORMAT',
			context: { keys, values, head },
		})
	}
	if (entry.target === 'attn_qkv' || entry.target === 'ssm_conv1d') {
		const prefixRows = 2 * keys * head
		const expectedRows = prefixRows + values * head
		if (entry.rows !== expectedRows) {
			throw new InferError(
				`The ${entry.target} section entry ${quoteFaultText(entry.name)} has ${entry.rows} rows; expected ${expectedRows}.`,
				{
					code: 'BINDING',
					context: { name: entry.name, rows: entry.rows, expected: expectedRows },
				},
			)
		}
		const prefixFloats = prefixRows * entry.columns
		const valueSlice = permuteHeadBlocks(
			entry.values.subarray(prefixFloats),
			1,
			values,
			keys,
			head * entry.columns,
			toGGUF,
		)
		const out = new Float32Array(entry.values.length)
		out.set(entry.values.subarray(0, prefixFloats), 0)
		out.set(valueSlice, prefixFloats)
		return { ...entry, values: out }
	}
	if (entry.target === 'attn_gate') {
		const expectedRows = values * head
		if (entry.rows !== expectedRows) {
			throw new InferError(
				`The attn_gate section entry ${quoteFaultText(entry.name)} has ${entry.rows} rows; expected ${expectedRows}.`,
				{
					code: 'BINDING',
					context: { name: entry.name, rows: entry.rows, expected: expectedRows },
				},
			)
		}
		return {
			...entry,
			values: permuteHeadBlocks(entry.values, 1, values, keys, head * entry.columns, toGGUF),
		}
	}
	if (entry.target === 'ssm_alpha' || entry.target === 'ssm_beta') {
		if (entry.rows !== values) {
			throw new InferError(
				`The ${entry.target} section entry ${quoteFaultText(entry.name)} has ${entry.rows} rows; expected ${values}.`,
				{ code: 'BINDING', context: { name: entry.name, rows: entry.rows, expected: values } },
			)
		}
		return {
			...entry,
			values: permuteHeadBlocks(entry.values, 1, values, keys, entry.columns, toGGUF),
		}
	}
	if (entry.target === 'ssm_dt' || entry.target === 'ssm_a') {
		if (entry.columns !== values) {
			throw new InferError(
				`The ${entry.target} section entry ${quoteFaultText(entry.name)} has ${entry.columns} columns; expected ${values}.`,
				{
					code: 'BINDING',
					context: { name: entry.name, columns: entry.columns, expected: values },
				},
			)
		}
		return {
			...entry,
			values: permuteHeadBlocks(entry.values, 1, values, keys, 1, toGGUF),
		}
	}
	if (entry.target === 'ssm_out') {
		const expectedColumns = values * head
		if (entry.columns !== expectedColumns) {
			throw new InferError(
				`The ssm_out section entry ${quoteFaultText(entry.name)} has ${entry.columns} columns; expected ${expectedColumns}.`,
				{
					code: 'BINDING',
					context: { name: entry.name, columns: entry.columns, expected: expectedColumns },
				},
			)
		}
		return {
			...entry,
			values: permuteHeadBlocks(entry.values, entry.rows, values, keys, head, toGGUF),
		}
	}
	return entry
}

/**
 * Serializes validated full-rank section patch options or a live `SectionInterface` into a GGUF v3
 * section patch file (`general.type = "patch"`, `orkestrel.patch.version = 1`, optional
 * `orkestrel.base`) readable by `readSectionGGUF` and `@orkestrel/infer`'s `createSection`.
 *
 * @remarks
 * Admits `'F32'` (default), `'BF16'`, and `'Q8_0'`. When `format` is `'Q8_0'`, 1D tensors and
 * tensors whose column width is not a multiple of 32 are stored as `'F32'` so normalization gains,
 * biases, and 4-tap convolutions round-trip losslessly alongside `Q8_0`-compressed weight matrices.
 * An entry that carries `experts` is stored with the 3D extents `[columns, rows, experts]`. Entries
 * are ordered canonically by ascending layer and `SECTION_TARGETS` order, with top-level entries
 * trailing. Refuses a non-finite weight, and a finite weight that `format` rounds to an infinity,
 * with the `ARGUMENT` code.
 *
 * @param options - The validated section options or live section patch
 * @param format - Storage format for full-rank patch tensors (`'F32'`, `'BF16'`, or `'Q8_0'`). Default: `'F32'`
 * @returns The serialized GGUF v3 section patch bytes
 *
 * @example
 * ```ts
 * const bytes = buildSectionGGUF(section, 'BF16')
 * ```
 */
export function buildSectionGGUF(
	options: SectionOptions | SectionInterface,
	format: SectionFormat = 'F32',
): Uint8Array<ArrayBuffer> {
	const normalized: SectionOptions = {
		digest: options.digest,
		family: options.family,
		entries: options.entries,
		...(options.base === undefined ? {} : { base: options.base }),
	}
	checkSectionOptions(normalized)
	if (!isSectionFormat(format)) {
		throw new InferError(
			`The section patch format ${quoteFaultText(String(format))} must be "F32", "BF16", or "Q8_0".`,
			{ code: 'ARGUMENT', context: { format } },
		)
	}
	const ordered = [...options.entries].toSorted((left, right) => {
		const leftLayer = left.layer ?? Number.POSITIVE_INFINITY
		const rightLayer = right.layer ?? Number.POSITIVE_INFINITY
		return (
			leftLayer - rightLayer ||
			SECTION_TARGETS.indexOf(left.target) - SECTION_TARGETS.indexOf(right.target)
		)
	})
	const metadata = new Map<string, GGUFValue>([
		[SECTION_KEYS.role, { encoding: 'string', value: SECTION_PATCH_TYPE }],
		[SECTION_KEYS.version, { encoding: 'uint32', value: SECTION_PATCH_VERSION }],
		[GGUF_KEYS.architecture, { encoding: 'string', value: options.family }],
		[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
		...(options.base === undefined
			? []
			: [[SECTION_KEYS.base, { encoding: 'string', value: options.base }] as const]),
	])
	const items = ordered.map((entry) => {
		const dimensions = computeSectionExtents(entry)
		const tensorFormat: SectionFormat =
			format === 'Q8_0' && (entry.rows === 1 || entry.columns % GGUF_BLOCKS.Q8_0.elements !== 0)
				? 'F32'
				: format
		const encoded = attempt(() => encodeGGUFValues(entry.values, tensorFormat))
		if (!encoded.success) {
			throw new InferError(
				`The section entry ${quoteFaultText(entry.name)} cannot be stored as ${tensorFormat}.`,
				{
					code: 'ARGUMENT',
					context: { name: entry.name, format: tensorFormat },
					cause: encoded.error,
				},
			)
		}
		return { name: entry.name, dimensions, format: tensorFormat, bytes: encoded.value }
	})
	const tensors: GGUFTensor[] = []
	let offset = 0
	for (let index = 0; index < items.length; index += 1) {
		const item = items[index]
		if (item === undefined) continue
		tensors.push({
			name: item.name,
			dimensions: item.dimensions,
			format: item.format,
			offset,
		})
		offset = alignOffset(offset + item.bytes.byteLength, GGUF_ALIGNMENT)
	}
	const data = new Uint8Array(offset)
	for (let index = 0; index < items.length; index += 1) {
		const item = items[index]
		const tensor = tensors[index]
		if (item === undefined || tensor === undefined) continue
		data.set(item.bytes, tensor.offset)
	}
	return buildGGUF(metadata, tensors, data)
}

/**
 * Reads and validates a GGUF v3 full-rank section patch from a `ByteSourceInterface`, returning an
 * immutable `SectionInterface` and verifying optional architecture and base bindings.
 *
 * @remarks
 * Delegates GGUF v3 decoding (`general.type = "patch"`, `orkestrel.patch.version = 1`, `F32`/`BF16`/
 * `Q8_0` widening) to `@orkestrel/infer`'s `readSection`, wraps the result in `new Section(...)`,
 * and verifies `options.architecture` and `options.base` through `checkSectionBinding` (refusing
 * mismatches with `BINDING`). Works identically in Node and Chromium.
 *
 * @param source - The byte source holding the GGUF v3 section patch
 * @param options - Optional architecture binding, base digest binding, and abort signal
 * @returns The immutable `SectionInterface`
 *
 * @example
 * ```ts
 * const patch = await readSectionGGUF(new MemorySource(bytes), { architecture, base })
 * await backbone.section(patch)
 * ```
 */
export async function readSectionGGUF(
	source: ByteSourceInterface,
	options: SectionReadOptions = {},
): Promise<SectionInterface> {
	checkSignal(options.signal, 'The section patch read')
	const parsed = await readSection(source, options.signal)
	const patch = new Section(parsed)
	if (options.architecture !== undefined) {
		checkSectionBinding(patch, options.architecture, options.base)
	} else if (
		options.base !== undefined &&
		patch.base !== undefined &&
		patch.base !== options.base
	) {
		throw new InferError(
			`The section patch binds to base ${quoteFaultText(patch.base)}, not expected ${quoteFaultText(options.base)}.`,
			{ code: 'BINDING', context: { patch: patch.base, expected: options.base } },
		)
	}
	return patch
}

/**
 * Computes the learning rate for 1-based optimizer step `step` out of `total` steps under linear
 * warmup followed by `'cosine'` or `'constant'` schedule.
 *
 * @remarks
 * During warmup (`warmup > 0 && step <= warmup`), scales linearly as `rate * (step / warmup)`.
 * After warmup, `'constant'` returns `rate` and `'cosine'` decays along
 * `0.5 * rate * (1 + cos(pi * (step - warmup) / max(1, total - warmup)))`.
 *
 * @param step - The 1-based optimizer step index
 * @param total - The total planned optimizer steps
 * @param rate - The peak non-negative finite learning rate
 * @param warmup - The non-negative integer linear warmup step count
 * @param schedule - The post-warmup schedule (`'cosine'` or `'constant'`)
 * @returns The step's non-negative learning rate
 *
 * @example
 * ```ts
 * computeFinetunerRate(1, 10, 0.001, 2, 'cosine') // 0.0005
 * ```
 */
export function computeFinetunerRate(
	step: number,
	total: number,
	rate: number,
	warmup: number,
	schedule: FinetunerSchedule,
): number {
	if (!matchesCount(step, 1) || !matchesCount(total, 1)) {
		throw new InferError(
			`The step (${step}) and total (${total}) must be positive safe integers.`,
			{ code: 'ARGUMENT', context: { step, total } },
		)
	}
	if (!isFiniteNumber(rate) || rate < 0) {
		throw new InferError(`The learning rate ${rate} must be a non-negative finite number.`, {
			code: 'ARGUMENT',
			context: { rate },
		})
	}
	if (!isSafeInteger(warmup) || warmup < 0) {
		throw new InferError(`The warmup step count ${warmup} must be a non-negative integer.`, {
			code: 'ARGUMENT',
			context: { warmup },
		})
	}
	if (!isFinetunerSchedule(schedule)) {
		throw new InferError(
			`The learning rate schedule ${quoteFaultText(String(schedule))} must be "cosine" or "constant".`,
			{ code: 'ARGUMENT', context: { schedule } },
		)
	}
	if (warmup > 0 && step <= warmup) {
		return rate * (step / warmup)
	}
	if (schedule === 'constant' || total <= warmup) {
		return rate
	}
	const span = Math.max(1, total - warmup)
	const progress = Math.min(1, Math.max(0, (step - warmup) / span))
	return rate * 0.5 * (1 + Math.cos(Math.PI * progress))
}

/**
 * Validates and resolves a `FinetunerOptions` record into checked `FinetunerSettings` with every
 * default applied.
 *
 * @remarks
 * Refuses invalid modes, base digests, optimizer hyperparameters, loop bounds, fold settings,
 * mode/plan mismatches (such as `mode: 'adapter'` carrying `section` settings), or invalid
 * checkpoint intervals and identifiers with the `ARGUMENT` code.
 *
 * @param options - The finetuner configuration to validate
 * @returns The resolved `FinetunerSettings`
 *
 * @example
 * ```ts
 * resolveFinetunerSettings(options).optimizer.rate // 0.0001
 * ```
 */
export function resolveFinetunerSettings(options: FinetunerOptions): FinetunerSettings {
	const resolved = resolveOptions(
		options,
		{
			mode: requiredOption(isCheckpointMode),
			backward: requiredOption((value): value is FinetunerOptions['backward'] => isObject(value)),
			tokenizer: requiredOption((value): value is FinetunerOptions['tokenizer'] => isObject(value)),
			architecture: requiredOption((value): value is FinetunerOptions['architecture'] =>
				isObject(value),
			),
			base: requiredOption(
				(value): value is Digest => isString(value) && SHA256_PATTERN.test(value),
			),
			rows: requiredOption((value): value is FinetunerOptions['rows'] => isArray(value)),
			template: optionalOption(
				(value): value is NonNullable<FinetunerOptions['template']> =>
					isString(value) || isObject(value),
			),
			optimizer: groupOption({
				rate: defaultOption(
					(value): value is number => isFiniteNumber(value) && value >= 0,
					FINETUNER_RATE,
				),
				decay: defaultOption(
					(value): value is number => isFiniteNumber(value) && value >= 0,
					FINETUNER_DECAY,
				),
				first: defaultOption(
					(value): value is number => isFiniteNumber(value) && value >= 0 && value < 1,
					FINETUNER_FIRST,
				),
				second: defaultOption(
					(value): value is number => isFiniteNumber(value) && value >= 0 && value < 1,
					FINETUNER_SECOND,
				),
				epsilon: defaultOption(
					(value): value is number => isFiniteNumber(value) && value > 0,
					FINETUNER_EPSILON,
				),
				clip: defaultOption(
					(value): value is number => isFiniteNumber(value) && value >= 0,
					FINETUNER_CLIP,
				),
				warmup: defaultOption(
					(value): value is number => isSafeInteger(value) && value >= 0,
					FINETUNER_WARMUP,
				),
				schedule: defaultOption(isFinetunerSchedule, 'cosine'),
			}),
			loop: groupOption({
				epochs: defaultOption(
					(value): value is number => isNumber(value) && matchesCount(value, 1),
					FINETUNER_EPOCHS,
				),
				batch: defaultOption(
					(value): value is number => isNumber(value) && matchesCount(value, 1),
					FINETUNER_BATCH,
				),
				segment: defaultOption(
					(value): value is number => isNumber(value) && matchesCount(value, 1),
					BACKWARD_SEGMENT,
				),
				limit: defaultOption(
					(value): value is number => isNumber(value) && matchesCount(value, 2),
					FINETUNER_LIMIT,
				),
				steps: optionalOption(
					(value): value is number => isNumber(value) && matchesCount(value, 1),
				),
				seed: defaultOption(
					(value): value is number => isSafeInteger(value) && value >= 0 && value <= 0xffff_ffff,
					FINETUNER_SEED,
				),
				folds: optionalOption(
					(value): value is number => isNumber(value) && matchesCount(value, 2),
				),
				fold: optionalOption((value): value is number => isSafeInteger(value) && value >= 0),
			}),
			adapter: optionalGroupOption({
				rank: requiredOption(isNumber),
				alpha: requiredOption(isNumber),
				targets: optionalOption((value): value is readonly AdapterTarget[] => isArray(value), {
					normalize: (value) => {
						const copied = attempt(() => [...value])
						if (!copied.success) {
							throw new InferError('The adapter targets threw while being read.', {
								code: 'ARGUMENT',
							})
						}
						return copied.value
					},
				}),
				layers: optionalOption((value): value is readonly number[] => isArray(value), {
					normalize: (value) => {
						const copied = attempt(() => [...value])
						if (!copied.success) {
							throw new InferError('The adapter layers threw while being read.', {
								code: 'ARGUMENT',
							})
						}
						return copied.value
					},
				}),
			}),
			section: optionalGroupOption({
				blocks: optionalOption((value): value is number => isNumber(value)),
				interval: optionalOption((value): value is number => isNumber(value)),
				targets: optionalOption((value): value is readonly SectionTarget[] => isArray(value), {
					normalize: (value) => {
						const copied = attempt(() => [...value])
						if (!copied.success) {
							throw new InferError('The section targets threw while being read.', {
								code: 'ARGUMENT',
							})
						}
						return copied.value
					},
				}),
				layers: optionalOption((value): value is readonly number[] => isArray(value), {
					normalize: (value) => {
						const copied = attempt(() => [...value])
						if (!copied.success) {
							throw new InferError('The section layers threw while being read.', {
								code: 'ARGUMENT',
							})
						}
						return copied.value
					},
				}),
				norms: optionalOption(isBoolean),
				format: optionalOption(isSectionFormat),
				stochastic: optionalOption(isBoolean),
				seed: optionalOption(isSeed),
			}),
			checkpoint: optionalGroupOption({
				store: requiredOption((value): value is CheckpointStoreInterface => isObject(value)),
				id: requiredOption(isCheckpointId),
				every: requiredOption(
					(value): value is number => isNumber(value) && matchesCount(value, 1),
				),
				resume: defaultOption(isBoolean, false),
			}),
			preference: optionalOption(
				(value): value is NonNullable<FinetunerSettings['preference']> => isRecord(value),
				{ normalize: (value) => resolveFinetunerPreference(value) },
			),
			licences: optionalOption(
				(value): value is readonly string[] =>
					isArray(value) &&
					value.length > 0 &&
					value.every((entry) => isString(entry) && entry.trim().length > 0),
				{ normalize: (value) => Object.freeze([...new Set(value.map((entry) => entry.trim()))]) },
			),
			on: optionalGroupOption({
				start: optionalOption(
					(value): value is NonNullable<NonNullable<FinetunerOptions['on']>['start']> =>
						isFunction(value),
				),
				step: optionalOption(
					(value): value is NonNullable<NonNullable<FinetunerOptions['on']>['step']> =>
						isFunction(value),
				),
				row: optionalOption(
					(value): value is NonNullable<NonNullable<FinetunerOptions['on']>['row']> =>
						isFunction(value),
				),
				epoch: optionalOption(
					(value): value is NonNullable<NonNullable<FinetunerOptions['on']>['epoch']> =>
						isFunction(value),
				),
				checkpoint: optionalOption(
					(value): value is NonNullable<NonNullable<FinetunerOptions['on']>['checkpoint']> =>
						isFunction(value),
				),
				done: optionalOption(
					(value): value is NonNullable<NonNullable<FinetunerOptions['on']>['done']> =>
						isFunction(value),
				),
			}),
			error: optionalOption((value): value is NonNullable<FinetunerOptions['error']> =>
				isFunction(value),
			),
		},
		{
			door: 'Finetuner',
			refuse: (fault) => {
				if (fault.path[0] === 'adapter') {
					if (fault.reason === 'record' && fault.path.length === 1) {
						return new InferError('The adapter options must be a plain object.', {
							code: 'ARGUMENT',
						})
					}
					if (fault.reason === 'read') {
						return new InferError('An adapter option threw while being read.', {
							code: 'ARGUMENT',
						})
					}
					if (fault.reason === 'unknown') {
						return new InferError(
							`The adapter option ${quoteFaultText(fault.key ?? '')} is not recognized.`,
							{
								code: 'ARGUMENT',
								...(fault.key === undefined ? {} : { context: { key: fault.key } }),
							},
						)
					}
					if (fault.key === 'targets') {
						return new InferError('The adapter targets must be an array.', { code: 'ARGUMENT' })
					}
					if (fault.key === 'layers') {
						return new InferError('The adapter layers must be an array.', { code: 'ARGUMENT' })
					}
					return new InferError('The adapter options contain an invalid value.', {
						code: 'ARGUMENT',
					})
				}
				if (fault.path[0] === 'on') {
					if (fault.reason === 'record' && fault.path.length === 1) {
						return new InferError('The finetuner event hooks must be a plain object.', {
							code: 'ARGUMENT',
						})
					}
					if (fault.reason === 'read') {
						return new InferError('A finetuner event hook threw while being read.', {
							code: 'ARGUMENT',
						})
					}
					if (fault.reason === 'unknown') {
						return new InferError(
							`The finetuner event hook ${quoteFaultText(fault.key ?? '')} is not recognized.`,
							{
								code: 'ARGUMENT',
								...(fault.key === undefined ? {} : { context: { key: fault.key } }),
							},
						)
					}
					return new InferError(
						`The finetuner event hook ${quoteFaultText(fault.key ?? '')} must be a function.`,
						{ code: 'ARGUMENT' },
					)
				}
				if (fault.path[0] === 'section') {
					if (fault.reason === 'record' && fault.path.length === 1) {
						return new InferError('The section options must be a plain object.', {
							code: 'ARGUMENT',
						})
					}
					if (fault.reason === 'read') {
						return new InferError('A section option threw while being read.', {
							code: 'ARGUMENT',
						})
					}
					if (fault.reason === 'unknown') {
						return new InferError(
							`The section option ${quoteFaultText(fault.key ?? '')} is not recognized.`,
							{
								code: 'ARGUMENT',
								...(fault.key === undefined ? {} : { context: { key: fault.key } }),
							},
						)
					}
					if (fault.key === 'norms') {
						return new InferError('The section norms flag must be a boolean.', { code: 'ARGUMENT' })
					}
					if (fault.key === 'stochastic') {
						return new InferError('The section stochastic flag must be a boolean.', {
							code: 'ARGUMENT',
						})
					}
					if (fault.key === 'seed') {
						return new InferError(
							`The section dither seed ${renderNumber(fault.received)} must be an integer from 0 to ${SEED_LIMIT}.`,
							{
								code: 'ARGUMENT',
								...(isNumber(fault.received) ? { context: { seed: fault.received } } : {}),
							},
						)
					}
					if (fault.key === 'targets') {
						return new InferError('The section targets must be an array.', { code: 'ARGUMENT' })
					}
					if (fault.key === 'layers') {
						return new InferError('The section layers must be an array.', { code: 'ARGUMENT' })
					}
					return new InferError('The section options contain an invalid value.', {
						code: 'ARGUMENT',
					})
				}
				if (fault.path.length === 0 && fault.reason === 'record') {
					return new InferError('The finetuner options must be a plain object.', {
						code: 'ARGUMENT',
					})
				}
				if (fault.reason === 'read') {
					return new InferError('A finetuner option threw while being read.', { code: 'ARGUMENT' })
				}
				if (fault.reason === 'unknown') {
					const pathText = isString(fault.path) ? fault.path : fault.path.join('.')
					return new InferError(
						`The finetuner option ${quoteFaultText(pathText)} is not recognized.`,
						{
							code: 'ARGUMENT',
							...(fault.key === undefined ? {} : { context: { key: fault.key } }),
						},
					)
				}
				if (fault.key === 'mode') {
					return new InferError(
						`The finetuner mode ${quoteFaultText(String(fault.received))} must be "adapter" or "section".`,
						{ code: 'ARGUMENT', context: { mode: fault.received } },
					)
				}
				if (fault.key === 'base') {
					return new InferError(
						`The finetuner base digest ${quoteFaultText(String(fault.received))} must be a 64-character lowercase SHA-256 hex digest.`,
						{ code: 'ARGUMENT', context: { base: fault.received } },
					)
				}
				if (fault.path[0] === 'optimizer') {
					if (fault.key === 'rate') {
						return new InferError(
							`The optimizer rate ${String(fault.received)} must be a non-negative finite number.`,
							{ code: 'ARGUMENT', context: { rate: fault.received } },
						)
					}
					if (fault.key === 'decay') {
						return new InferError(
							`The optimizer decay ${String(fault.received)} must be a non-negative finite number.`,
							{ code: 'ARGUMENT', context: { decay: fault.received } },
						)
					}
					if (fault.key === 'first') {
						return new InferError(
							`The optimizer first moment ${String(fault.received)} must lie in [0, 1).`,
							{ code: 'ARGUMENT', context: { first: fault.received } },
						)
					}
					if (fault.key === 'second') {
						return new InferError(
							`The optimizer second moment ${String(fault.received)} must lie in [0, 1).`,
							{ code: 'ARGUMENT', context: { second: fault.received } },
						)
					}
					if (fault.key === 'epsilon') {
						return new InferError(
							`The optimizer epsilon ${String(fault.received)} must be a positive finite number.`,
							{ code: 'ARGUMENT', context: { epsilon: fault.received } },
						)
					}
					if (fault.key === 'clip') {
						return new InferError(
							`The optimizer clip ${String(fault.received)} must be a non-negative finite number.`,
							{ code: 'ARGUMENT', context: { clip: fault.received } },
						)
					}
					if (fault.key === 'warmup') {
						return new InferError(
							`The optimizer warmup ${String(fault.received)} must be a non-negative integer.`,
							{ code: 'ARGUMENT', context: { warmup: fault.received } },
						)
					}
					if (fault.key === 'schedule') {
						return new InferError(
							`The optimizer schedule ${quoteFaultText(String(fault.received))} must be "cosine" or "constant".`,
							{ code: 'ARGUMENT', context: { schedule: fault.received } },
						)
					}
				}
				if (fault.path[0] === 'loop') {
					if (fault.key === 'epochs') {
						return new InferError(
							`The loop epochs ${String(fault.received)} must be a positive integer.`,
							{ code: 'ARGUMENT', context: { epochs: fault.received } },
						)
					}
					if (fault.key === 'batch') {
						return new InferError(
							`The loop batch size ${String(fault.received)} must be a positive integer.`,
							{ code: 'ARGUMENT', context: { batch: fault.received } },
						)
					}
					if (fault.key === 'segment') {
						return new InferError(
							`The loop segment width ${String(fault.received)} must be a positive integer.`,
							{ code: 'ARGUMENT', context: { segment: fault.received } },
						)
					}
					if (fault.key === 'limit') {
						return new InferError(
							`The loop token limit ${String(fault.received)} must be an integer of at least 2.`,
							{ code: 'ARGUMENT', context: { limit: fault.received } },
						)
					}
					if (fault.key === 'steps') {
						return new InferError(
							`The loop steps cap ${String(fault.received)} must be a positive integer.`,
							{ code: 'ARGUMENT', context: { steps: fault.received } },
						)
					}
					if (fault.key === 'seed') {
						return new InferError(
							`The loop seed ${String(fault.received)} must be an unsigned 32-bit integer.`,
							{ code: 'ARGUMENT', context: { seed: fault.received } },
						)
					}
					if (fault.key === 'folds') {
						return new InferError(
							`The loop folds count ${String(fault.received)} must be an integer of at least 2.`,
							{ code: 'ARGUMENT', context: { folds: fault.received } },
						)
					}
				}
				if (fault.path[0] === 'checkpoint') {
					if (fault.key === 'store') {
						return new InferError(
							'The checkpoint configuration requires a CheckpointStoreInterface.',
							{ code: 'ARGUMENT' },
						)
					}
					if (fault.key === 'id') {
						return new InferError('The checkpoint identifier is invalid.', { code: 'ARGUMENT' })
					}
					if (fault.key === 'every') {
						return new InferError(
							`The checkpoint interval ${String(fault.received)} must be a positive integer.`,
							{ code: 'ARGUMENT', context: { every: fault.received } },
						)
					}
					if (fault.key === 'resume') {
						return new InferError('The checkpoint resume flag must be a boolean.', {
							code: 'ARGUMENT',
						})
					}
				}
				if (fault.key === 'preference') {
					return new InferError('The preference options must be a plain object.', {
						code: 'ARGUMENT',
					})
				}
				if (fault.key === 'licences') {
					return new InferError(
						'The allowed licences must be a non-empty array of non-empty SPDX strings.',
						{ code: 'ARGUMENT' },
					)
				}
				const pathText = isString(fault.path) ? fault.path : fault.path.join('.')
				return new InferError(
					`The finetuner options failed validation at ${pathText || 'options'}.`,
					{
						code: 'ARGUMENT',
					},
				)
			},
			check: (candidate) => {
				if (candidate.loop.folds !== undefined) {
					const resolvedFold = candidate.loop.fold ?? 0
					if (resolvedFold >= candidate.loop.folds) {
						throw new InferError(
							`The loop fold ${resolvedFold} must be an integer from 0 to ${candidate.loop.folds - 1}.`,
							{ code: 'ARGUMENT', context: { fold: resolvedFold, folds: candidate.loop.folds } },
						)
					}
				} else if (candidate.loop.fold !== undefined) {
					throw new InferError('The loop fold option requires loop.folds to be set.', {
						code: 'ARGUMENT',
						context: { fold: candidate.loop.fold },
					})
				}
				if (candidate.preference !== undefined) {
					if (candidate.mode !== 'adapter') {
						throw new InferError(
							'Preference optimization requires mode "adapter"; section mode is not supported.',
							{ code: 'ARGUMENT', context: { mode: candidate.mode } },
						)
					}
					for (const [rowIndex, row] of candidate.rows.entries()) {
						if (
							!isRecord(row) ||
							!isString(row['rejected']) ||
							row['rejected'].length === 0 ||
							row['rejected'] === row['completion']
						) {
							throw new InferError(
								`The finetune row at index ${rowIndex} requires a distinct non-empty "rejected" completion under preference optimization.`,
								{ code: 'ARGUMENT', context: { row: rowIndex } },
							)
						}
					}
				}
				const plan: TrainPlan = {
					mode: candidate.mode,
					segment: candidate.loop.segment,
					...pickDefined({
						adapter:
							candidate.adapter === undefined
								? undefined
								: { ...candidate.adapter, seed: candidate.loop.seed },
						section: candidate.section,
					}),
				}
				checkTrainPlan(plan, candidate.architecture)
			},
		},
	)
	return {
		mode: resolved.mode,
		base: resolved.base,
		optimizer: resolved.optimizer,
		loop: {
			epochs: resolved.loop.epochs,
			batch: resolved.loop.batch,
			segment: resolved.loop.segment,
			limit: resolved.loop.limit,
			...pickDefined({ steps: resolved.loop.steps }),
			seed: resolved.loop.seed,
			...(resolved.loop.folds === undefined
				? {}
				: { folds: resolved.loop.folds, fold: resolved.loop.fold ?? 0 }),
		},
		...pickDefined({
			adapter: resolved.adapter,
			section: resolved.section,
			checkpoint: resolved.checkpoint,
			preference: resolved.preference,
			licences: resolved.licences,
		}),
	}
}

/**
 * Validates every `FinetuneRow` (including `checkRowProvenance`), renders any `messages` row
 * through `ChatTemplate` or `@orkestrel/template`, and tokenizes `(prompt, completion)` pairs into
 * prompt-masked `TokenSpan` records before step 1.
 *
 * @remarks
 * Refuses empty row lists, malformed rows, hosted-model provenance markers, missing templates when
 * `messages` is used, empty prompt or completion encodings, and spans exceeding `limit` tokens
 * with the `ARGUMENT` code.
 *
 * @param rows - The fine-tuning rows to validate and tokenize
 * @param tokenizer - The tokenizer encoding prompts and completions
 * @param limit - The maximum admitted token length per example
 * @param template - Optional `ChatTemplateInterface`, compiled `TemplateTreeInterface`, or Jinja source
 * @returns Prompt-masked `TokenSpan` records in row order
 *
 * @example
 * ```ts
 * const spans = admitFinetuneRows(rows, backbone.tokenizer, 512)
 * spans[0]?.prompt // number of masked prompt tokens
 * ```
 */
export function admitFinetuneRows(
	rows: readonly FinetuneRow[],
	tokenizer: TokenizerInterface,
	limit: number,
	template?: ChatTemplateInterface | TemplateTreeInterface | TemplateDocument | string,
): readonly TokenSpan[] {
	if (!isArray(rows) || rows.length === 0) {
		throw new InferError('The finetuner received no rows; pass at least one supervised row.', {
			code: 'ARGUMENT',
		})
	}
	const templateDoc: TemplateDocument | undefined =
		template === undefined
			? undefined
			: isString(template)
				? compileTemplate(template)
				: isTemplateDocument(template)
					? template
					: 'document' in template && isTemplateDocument(template.document)
						? template.document
						: undefined
	const chatTemplate: ChatTemplateInterface | undefined =
		template !== undefined &&
		!isString(template) &&
		'render' in template &&
		'source' in template &&
		isFunction(template.render)
			? template
			: undefined
	return rows.map((row, index) => {
		if (!isFinetuneRow(row)) {
			throw new InferError(
				`The finetune row at index ${index} is malformed: pass either "prompt" or "messages", a string "completion", optional non-empty "group"/"label", and a local "provenance".`,
				{ code: 'ARGUMENT', context: { row: index } },
			)
		}
		checkRowProvenance(row.provenance)
		const promptText =
			row.prompt !== undefined
				? row.prompt
				: renderFinetunePrompt(row.messages ?? [], index, chatTemplate, templateDoc)
		if (
			!matchesTokenBound(tokenizer, promptText, limit) ||
			!matchesTokenBound(tokenizer, row.completion, limit)
		) {
			throw new InferError(
				`The finetune row at index ${index} exceeds the ${limit}-token UTF-8 bound.`,
				{ code: 'ARGUMENT', context: { row: index, limit } },
			)
		}
		const promptTokens = tokenizer.encode(promptText)
		const completionTokens = tokenizer.encode(row.completion)
		if (promptTokens.length === 0) {
			throw new InferError(
				`The finetune row at index ${index} encoded an empty prompt; prompt masking requires at least 1 prompt token.`,
				{ code: 'ARGUMENT', context: { row: index } },
			)
		}
		if (completionTokens.length === 0) {
			throw new InferError(
				`The finetune row at index ${index} encoded an empty completion; loss requires at least 1 completion token.`,
				{ code: 'ARGUMENT', context: { row: index } },
			)
		}
		const total = promptTokens.length + completionTokens.length
		if (total > limit) {
			throw new InferError(
				`The finetune row at index ${index} encodes to ${total} tokens, past the limit of ${limit}.`,
				{ code: 'ARGUMENT', context: { row: index, tokens: total, limit } },
			)
		}
		const tokens = new Uint32Array(total)
		tokens.set(promptTokens, 0)
		tokens.set(completionTokens, promptTokens.length)
		return { tokens, prompt: promptTokens.length }
	})
}

/**
 * Renders one chat-message fine-tuning row into prompt text through either a `ChatTemplateInterface`
 * or a compiled `@orkestrel/template` tree.
 *
 * @param messages - The conversation messages to render
 * @param rowIndex - Zero-based row index reported in error context
 * @param chatTemplate - Optional `ChatTemplateInterface`
 * @param compiledTemplate - Optional compiled `@orkestrel/template` tree
 * @returns The rendered prompt text
 *
 * @example
 * ```ts
 * renderFinetunePrompt([{ id: '1', role: 'user', content: 'hi' }], 0, undefined, tree)
 * ```
 */
export function renderFinetunePrompt(
	messages: readonly Message[],
	rowIndex: number,
	chatTemplate: ChatTemplateInterface | undefined,
	compiledTemplate: TemplateDocument | undefined,
): string {
	if (chatTemplate !== undefined) {
		return chatTemplate.render(messages, { addGenerationPrompt: true })
	}
	if (compiledTemplate !== undefined) {
		const evaluated = attempt(() =>
			evaluateTemplate(compiledTemplate, {
				messages: buildChatMessages(messages),
				add_generation_prompt: true,
			}),
		)
		if (!evaluated.success) {
			throw new InferError(
				`The finetune row at index ${rowIndex} failed template rendering: ${isTemplateError(evaluated.error) ? evaluated.error.message : String(evaluated.error)}`,
				{ code: 'ARGUMENT', context: { row: rowIndex }, cause: evaluated.error },
			)
		}
		return evaluated.value
	}
	throw new InferError(
		`The finetune row at index ${rowIndex} carries messages, which require options.template.`,
		{ code: 'ARGUMENT', context: { row: rowIndex } },
	)
}

/**
 * Computes the deterministic SHA-256 dataset digest binding a sequence of `FinetuneRow` records to
 * a resumable training checkpoint.
 *
 * @param rows - The admitted fine-tuning rows in order
 * @returns The 64-character lowercase hexadecimal SHA-256 digest
 *
 * @example
 * ```ts
 * (await computeFinetuneDatasetDigest(rows)).length // 64
 * ```
 */
export async function computeFinetuneDatasetDigest(rows: readonly FinetuneRow[]): Promise<Digest> {
	const canonical = canonicalStringify(
		rows.map((row) => ({
			...(row.prompt === undefined ? {} : { prompt: row.prompt }),
			...(row.messages === undefined ? {} : { messages: row.messages }),
			completion: row.completion,
			...(row.rejected === undefined ? {} : { rejected: row.rejected }),
			...(row.group === undefined ? {} : { group: row.group }),
			...(row.label === undefined ? {} : { label: row.label }),
			provenance: row.provenance,
		})),
	)
	return digestBytes(UTF8_ENCODER.encode(canonical ?? '[]'))
}

/**
 * Attributes per-block and per-target uncancelled empirical-Fisher sensitivity over frozen base
 * weights through a `BackwardInterface` and development `TokenSpan` rows, ranking
 * highest-sensitivity decoder blocks and targets to guide static surgical `mode: 'section'`
 * selection.
 *
 * @remarks
 * Configures the backward engine in static `mode: 'section'`, then for the `k`-th example clears
 * the gradients, accumulates that example alone, and takes a zero-rate step (`rate: 0, decay: 0,
 * clip: 0, scale: 1`) whose moment rates are `1 - 1 / k`, so Adam's first moment holds the running
 * mean gradient and its second moment the running mean squared gradient while parameters stay
 * unchanged. One snapshot then yields, per target, the mean-gradient `norm` and the empirical
 * Fisher trace `fisher` (the summed second moment), where opposite-polarity examples add rather
 * than cancel, and `coherence = min(1, norm² / fisher)`. Targets, each block's targets, and blocks
 * rank by descending `fisher`, then descending `norm`, then ascending layer and target order.
 * Refuses empty `examples` with `ARGUMENT` and respects `signal` with `ABORT`.
 *
 * @param options - The backward engine, architecture, development `TokenSpan` rows, optional layer/target filters, and signal
 * @returns Ranked per-block and per-target Fisher and gradient-norm attributions and mean cross-entropy loss
 *
 * @example
 * ```ts
 * const trace = await traceSections({ backward, architecture, examples })
 * const topLayers = trace.blocks.slice(0, 2).map((block) => block.layer)
 * ```
 */
export async function traceSections(options: SectionTraceOptions): Promise<SectionTraceResult> {
	const { backward, architecture, examples, layers, targets, norms, segment, signal } = options
	checkSignal(signal, 'The section trace')
	const definedExamples = isArray(examples)
		? examples.filter((example): example is TokenSpan => example !== undefined)
		: []
	if (definedExamples.length === 0) {
		throw new InferError('Section tracing requires at least one development TokenSpan example.', {
			code: 'ARGUMENT',
		})
	}
	const plan: TrainPlan = {
		mode: 'section',
		...(segment === undefined ? {} : { segment }),
		section: {
			...(layers === undefined ? {} : { layers }),
			...(targets === undefined ? {} : { targets }),
			...(norms === undefined ? {} : { norms }),
		},
	}
	checkTrainPlan(plan, architecture)
	await backward.configure(plan)
	const readings: Array<{ readonly loss: number; readonly count: number }> = []
	for (const [index, example] of definedExamples.entries()) {
		checkSignal(signal, 'The section trace')
		const stepNumber = index + 1
		await backward.zero()
		const reading = await backward.accumulate(example, signal)
		readings.push({ loss: reading.loss, count: reading.count })
		// Moment rates of 1 - 1/k turn Adam's moments into running means of g and g²; rate 0 freezes the weights.
		await backward.step(
			{
				step: stepNumber,
				rate: 0,
				decay: 0,
				first: 1 - 1 / stepNumber,
				second: 1 - 1 / stepNumber,
				epsilon: FINETUNER_EPSILON,
				clip: 0,
				scale: 1,
			},
			signal,
		)
	}
	const tokens = readings.reduce((sum, reading) => sum + reading.count, 0)
	const lossWeighted = readings.reduce((sum, reading) => sum + reading.loss * reading.count, 0)
	checkSignal(signal, 'The section trace')
	const states = await backward.snapshot(signal)
	const suffixToTarget = new Map<string, SectionTarget>(
		SECTION_TARGETS.map((target) => [SECTION_TARGET_SUFFIXES[target], target]),
	)
	const records = states.flatMap((state) => {
		if (state === undefined) return []
		const match = SECTION_TENSOR_PATTERN.exec(state.name)
		const rawLayer = match?.[1]
		const rawSuffix = match?.[2]
		const rawTop = match?.[3]
		const target =
			rawTop !== undefined
				? isSectionTarget(rawTop)
					? rawTop
					: undefined
				: rawSuffix === undefined
					? undefined
					: suffixToTarget.get(rawSuffix)
		if (target === undefined) return []
		const layer = rawLayer === undefined ? undefined : Number(rawLayer)
		const gradient = state.first
		const moment = state.second
		const elements = gradient.length
		let squaredSum = 0
		let peak = 0
		let fisher = 0
		for (let index = 0; index < elements; index += 1) {
			const value = gradient[index] ?? 0
			squaredSum += value * value
			fisher += moment[index] ?? 0
			const magnitude = Math.abs(value)
			if (magnitude > peak) peak = magnitude
		}
		const norm = Math.sqrt(squaredSum)
		const rms = elements > 0 ? norm / Math.sqrt(elements) : 0
		const entry: SectionTraceTarget = {
			name: state.name,
			...(layer === undefined ? {} : { layer }),
			target,
			elements,
			norm,
			rms,
			maximum: peak,
			fisher,
			coherence: fisher > 0 ? Math.min(1, squaredSum / fisher) : 0,
		}
		return [{ entry, squaredSum }]
	})
	const totalSquared = records.reduce((sum, record) => sum + record.squaredSum, 0)
	const totalFisher = records.reduce((sum, record) => sum + record.entry.fisher, 0)
	const tracedTargets = records.map((record) => record.entry)
	const sortedTargets = tracedTargets.toSorted(
		(left, right) =>
			right.fisher - left.fisher ||
			right.norm - left.norm ||
			(left.layer ?? Number.POSITIVE_INFINITY) - (right.layer ?? Number.POSITIVE_INFINITY) ||
			SECTION_TARGETS.indexOf(left.target) - SECTION_TARGETS.indexOf(right.target),
	)
	const tracedLayers = [
		...new Set(tracedTargets.flatMap((entry) => (entry.layer === undefined ? [] : [entry.layer]))),
	]
	const blocks: readonly SectionTraceBlock[] = tracedLayers
		.map((layer) => {
			const ordered = tracedTargets
				.filter((entry) => entry.layer === layer)
				.toSorted(
					(left, right) =>
						right.fisher - left.fisher ||
						right.norm - left.norm ||
						SECTION_TARGETS.indexOf(left.target) - SECTION_TARGETS.indexOf(right.target),
				)
			const blockSquared = ordered.reduce((sum, entry) => sum + entry.norm * entry.norm, 0)
			const blockFisher = ordered.reduce((sum, entry) => sum + entry.fisher, 0)
			const elements = ordered.reduce((sum, entry) => sum + entry.elements, 0)
			const norm = Math.sqrt(blockSquared)
			return {
				layer,
				norm,
				rms: elements > 0 ? norm / Math.sqrt(elements) : 0,
				elements,
				fisher: blockFisher,
				coherence: blockFisher > 0 ? Math.min(1, blockSquared / blockFisher) : 0,
				targets: ordered,
			}
		})
		.toSorted(
			(left, right) =>
				right.fisher - left.fisher || right.norm - left.norm || left.layer - right.layer,
		)
	return {
		loss: tokens > 0 ? lossWeighted / tokens : 0,
		tokens,
		total: Math.sqrt(totalSquared),
		fisher: totalFisher,
		coherence: totalFisher > 0 ? Math.min(1, totalSquared / totalFisher) : 0,
		blocks,
		targets: sortedTargets,
	}
}

/**
 * Extracts lowercase Unicode-normalized alphanumeric word tokens from text.
 *
 * @remarks
 * Applies NFKC normalization, folds case with `toLowerCase()`, and matches contiguous Unicode
 * letter and number sequences (`/[\\p{L}\\p{N}]+/gu`). Thrown when `text` is not a string (code
 * `ARGUMENT`).
 *
 * @param text - The source text to tokenize into words
 * @returns The normalized word tokens, in source order
 *
 * @example
 * ```ts
 * extractNormalizedWords('Revenue grew 12.5% in FY2024!') // ['revenue', 'grew', '12', '5', 'in', 'fy2024']
 * ```
 */
export function extractNormalizedWords(text: string): readonly string[] {
	if (!isString(text)) {
		throw new InferError('The text must be a string.', { code: 'ARGUMENT' })
	}
	if (!/[^\u0020-\u007e\r\n\t]/.test(text)) {
		return text.toLowerCase().match(/[a-z0-9]+/g) ?? []
	}
	return (
		text
			.normalize('NFKC')
			.toLowerCase()
			.match(/[\p{L}\p{N}]+/gu) ?? []
	)
}

/**
 * Admits supervised fine-tuning rows paired with inline or sidecar NDJSON provenance, verifying
 * every record through `checkRowProvenance`.
 *
 * @remarks
 * Pairs each row at zero-based index `i` with its sidecar `ProvenanceEntry` from `ledger` when
 * supplied (as an entry array or NDJSON text), or keeps the row's inline `provenance`. When both
 * inline and sidecar provenance appear on one row, all five fields must match identically. Every
 * admitted row is verified through `checkRowProvenance` and `isFinetuneRow`, and returned as an
 * owned copy. Thrown with code `ARGUMENT` when `rows` is not an array, any row lacks provenance,
 * inline and sidecar provenance disagree, an entry index is duplicated or out of range, or
 * provenance fails `checkRowProvenance`; thrown with code `FORMAT` when an NDJSON ledger record
 * fails `isProvenanceEntry` (malformed JSON lines throw `NDJSONError`).
 *
 * @param rows - The fine-tuning rows to pair and admit
 * @param ledger - Optional sidecar provenance entries or NDJSON text
 * @returns The admitted fine-tuning rows, pairing counts, and sorted distinct source identifiers
 *
 * @example
 * ```ts
 * const admitted = admitProvenanceRows(
 * 	[{ prompt: 'user: Compute margin.\nassistant: ', completion: '12.5%' }],
 * 	[{ index: 0, provenance }],
 * )
 * admitted.paired // 1
 * ```
 */
export function admitProvenanceRows(
	rows: readonly ProvenanceRow[],
	ledger?: readonly ProvenanceEntry[] | string,
): ProvenanceResult {
	if (!isArray(rows)) {
		throw new InferError('The provenance rows must be an array.', { code: 'ARGUMENT' })
	}
	if (ledger !== undefined && !isString(ledger) && !isArray(ledger)) {
		throw new InferError(
			'The provenance ledger must be an array of ProvenanceEntry records or NDJSON text.',
			{ code: 'ARGUMENT' },
		)
	}
	const parser = isString(ledger) ? createNDJSONParser() : undefined
	const entries: readonly ProvenanceEntry[] =
		ledger === undefined
			? []
			: isString(ledger) && parser !== undefined
				? [...parser.parse(ledger), ...parser.parse('\n')].map((record, position) => {
						if (!isProvenanceEntry(record)) {
							throw new InferError(
								`Sidecar provenance record ${position + 1} is malformed; every line requires a non-negative integer index and a RowProvenance record.`,
								{ code: 'FORMAT', context: { record: position + 1 } },
							)
						}
						return {
							index: record.index,
							provenance: {
								source: record.provenance.source,
								licence: record.provenance.licence,
								generator: record.provenance.generator,
								date: record.provenance.date,
								digest: record.provenance.digest,
							},
						}
					})
				: isArray(ledger)
					? ledger.map((entry, position) => {
							if (!isProvenanceEntry(entry)) {
								throw new InferError(
									`The sidecar provenance entry at position ${position} is malformed; pass a non-negative integer index and a RowProvenance record.`,
									{ code: 'ARGUMENT', context: { position } },
								)
							}
							return {
								index: entry.index,
								provenance: {
									source: entry.provenance.source,
									licence: entry.provenance.licence,
									generator: entry.provenance.generator,
									date: entry.provenance.date,
									digest: entry.provenance.digest,
								},
							}
						})
					: []
	const seenIndexes = new Set<number>(entries.map((entry) => entry.index))
	if (seenIndexes.size !== entries.length) {
		throw new InferError('The provenance ledger contains duplicate row indexes.', {
			code: 'ARGUMENT',
		})
	}
	const outOfRange = entries.find((entry) => entry.index < 0 || entry.index >= rows.length)
	if (outOfRange !== undefined) {
		throw new InferError(
			`The provenance ledger index ${outOfRange.index} is out of range for ${rows.length} rows.`,
			{ code: 'ARGUMENT', context: { index: outOfRange.index, rows: rows.length } },
		)
	}
	const byIndex = new Map<number, RowProvenance>(
		entries.map((entry) => [entry.index, entry.provenance] as const),
	)
	const admitted = rows.map((raw, index) => {
		if (!isRecord(raw)) {
			throw new InferError(`Row ${index} is not a plain object.`, {
				code: 'ARGUMENT',
				context: { index },
			})
		}
		const sidecar = byIndex.get(index)
		const inlineRaw: unknown = Object.hasOwn(raw, 'provenance') ? raw['provenance'] : undefined
		if (inlineRaw !== undefined && !isRowProvenance(inlineRaw)) {
			throw new InferError(
				`Row ${index} carries malformed inline provenance; every provenance record requires source, licence, generator, date, and digest.`,
				{ code: 'ARGUMENT', context: { index } },
			)
		}
		if (sidecar !== undefined && inlineRaw !== undefined) {
			const matches =
				sidecar.source === inlineRaw.source &&
				sidecar.licence === inlineRaw.licence &&
				sidecar.generator === inlineRaw.generator &&
				sidecar.date === inlineRaw.date &&
				sidecar.digest === inlineRaw.digest
			if (!matches) {
				throw new InferError(
					`Row ${index} inline provenance disagrees with its sidecar ledger entry.`,
					{ code: 'ARGUMENT', context: { index } },
				)
			}
		}
		const resolved = sidecar ?? inlineRaw
		if (resolved === undefined) {
			throw new InferError(
				`Row ${index} lacks provenance; supply inline provenance or a matching sidecar ledger entry.`,
				{ code: 'ARGUMENT', context: { index } },
			)
		}
		checkRowProvenance(resolved)
		const ownedProvenance: RowProvenance = {
			source: resolved.source,
			licence: resolved.licence,
			generator: resolved.generator,
			date: resolved.date,
			digest: resolved.digest,
		}
		const candidate = { ...raw, provenance: ownedProvenance }
		if (!isFinetuneRow(candidate)) {
			throw new InferError(
				`Row ${index} is not a valid FinetuneRow carrying either prompt or messages, completion, and provenance.`,
				{ code: 'ARGUMENT', context: { index } },
			)
		}
		const ownedRow: FinetuneRow = {
			...(candidate.prompt === undefined ? {} : { prompt: candidate.prompt }),
			...(candidate.messages === undefined
				? {}
				: { messages: candidate.messages.map((message) => ({ ...message })) }),
			completion: candidate.completion,
			...(candidate.rejected === undefined ? {} : { rejected: candidate.rejected }),
			...(candidate.group === undefined ? {} : { group: candidate.group }),
			...(candidate.label === undefined ? {} : { label: candidate.label }),
			provenance: ownedProvenance,
		}
		return { row: ownedRow, paired: sidecar !== undefined }
	})
	const paired = admitted.filter((entry) => entry.paired).length
	const inline = admitted.length - paired
	const sources = [...new Set(admitted.map((entry) => entry.row.provenance.source))].toSorted()
	return {
		rows: admitted.map((entry) => entry.row),
		paired,
		inline,
		sources,
	}
}

/**
 * Computes a deterministic seeded word-shingle MinHash signature over normalized text.
 *
 * @remarks
 * Extracts normalized word tokens through `extractNormalizedWords`, forms contiguous shingles of
 * width `shingle` (or one shingle over all words when fewer than `shingle` words exist), hashes
 * each unique shingle into a 64-bit pair, and takes the minimum across `permutations` seeded hash
 * permutations. An empty token sequence yields a signature filled with `0xffff_ffff`. Thrown when
 * `text` is not a string or `options` fails `isMinHashOptions` (code `ARGUMENT`).
 *
 * @param text - The text to summarize
 * @param options - Optional shingle width, permutation count, and unsigned 32-bit seed
 * @returns The `Uint32Array` MinHash signature of length `permutations`
 *
 * @example
 * ```ts
 * const signature = computeMinHashSignature('The gross margin rose from ten percent to twelve percent.')
 * signature.length // 64
 * ```
 */
export function computeMinHashSignature(text: string, options?: MinHashOptions): Uint32Array {
	if (!isString(text)) {
		throw new InferError('The MinHash text must be a string.', { code: 'ARGUMENT' })
	}
	const { shingle, permutations, seed } =
		options === undefined
			? { shingle: MINHASH_SHINGLE, permutations: MINHASH_PERMUTATIONS, seed: MINHASH_SEED }
			: resolveOptionFields(
					options,
					{
						shingle: defaultOption(
							(value): value is number => isSafeInteger(value) && value >= 1,
							MINHASH_SHINGLE,
						),
						permutations: defaultOption(
							(value): value is number => isSafeInteger(value) && value >= 1,
							MINHASH_PERMUTATIONS,
						),
						seed: defaultOption(isSeed, MINHASH_SEED),
					},
					{
						door: 'computeMinHashSignature',
						refuse: () =>
							new InferError(
								'The MinHash options must hold positive integer shingle and permutations and an unsigned 32-bit seed.',
								{ code: 'ARGUMENT' },
							),
					},
				)
	const isAscii = !/[^\u0020-\u007e\r\n\t]/.test(text)
	const words = isAscii
		? (text.toLowerCase().match(/[a-z0-9]+/g) ?? [])
		: (text
				.normalize('NFKC')
				.toLowerCase()
				.match(/[\p{L}\p{N}]+/gu) ?? [])
	if (words.length === 0) {
		const empty = new Uint32Array(permutations)
		empty.fill(0xffff_ffff)
		return empty
	}
	const random = seededRandom(seed)
	const salts = new Uint32Array(permutations * 4)
	for (let slot = 0; slot < permutations * 4; slot += 1) {
		// Force odd multipliers for full-period 32-bit mixing.
		const raw = Math.floor(random() * 0x1_0000_0000) >>> 0
		salts[slot] = (raw | 1) >>> 0
	}
	const signature = new Uint32Array(permutations)
	if (words.length <= shingle) {
		const joined = words.join(' ')
		const pair = new Uint32Array(2)
		if (isAscii) {
			let first = 0x811c9dc5
			let second = 0x9e3779b1
			for (let pos = 0; pos < joined.length; pos += 1) {
				const byte = joined.charCodeAt(pos)
				first = Math.imul(first ^ byte, 0x01000193) >>> 0
				second = Math.imul(second ^ byte, 0x85ebca6b) >>> 0
			}
			pair[0] = first
			pair[1] = second
		} else {
			const bytes = UTF8_ENCODER.encode(joined)
			let first = 0x811c9dc5
			let second = 0x9e3779b1
			for (let pos = 0; pos < bytes.length; pos += 1) {
				const byte = bytes[pos] ?? 0
				first = Math.imul(first ^ byte, 0x01000193) >>> 0
				second = Math.imul(second ^ byte, 0x85ebca6b) >>> 0
			}
			pair[0] = first
			pair[1] = second
		}
		const first = pair[0] ?? 0
		const second = pair[1] ?? 0
		for (let permutation = 0; permutation < permutations; permutation += 1) {
			const base = permutation * 4
			const combined =
				(Math.imul(first ^ (salts[base] ?? 1), salts[base + 1] ?? 1) +
					Math.imul(second ^ (salts[base + 2] ?? 1), salts[base + 3] ?? 1)) >>>
				0
			const firstMix = Math.imul(combined ^ (combined >>> 16), 0x7feb352d) >>> 0
			const secondMix = Math.imul(firstMix ^ (firstMix >>> 15), 0x846ca68b) >>> 0
			signature[permutation] = (secondMix ^ (secondMix >>> 16)) >>> 0
		}
		return signature
	}
	// Stream two independent 32-bit FNV-1a hashes per shingle into a flat Uint32Array without
	// allocating intermediate shingle strings or Sets; duplicate pairs do not affect min().
	const shingleCount = words.length - shingle + 1
	const joined = words.join(' ')
	const hashes = new Uint32Array(shingleCount * 2)
	const hashMeta = new Int32Array(1)
	if (isAscii) {
		const wordStarts = new Int32Array(words.length)
		const wordEnds = new Int32Array(words.length)
		let cursor = 0
		for (let index = 0; index < words.length; index += 1) {
			const length = (words[index] ?? '').length
			wordStarts[index] = cursor
			wordEnds[index] = cursor + length
			cursor += length + 1
		}
		let writePos = 0
		for (let start = 0; start < shingleCount; start += 1) {
			const from = wordStarts[start] ?? 0
			const until = wordEnds[start + shingle - 1] ?? joined.length
			let first = 0x811c9dc5
			let second = 0x9e3779b1
			for (let pos = from; pos < until; pos += 1) {
				const byte = joined.charCodeAt(pos)
				first = Math.imul(first ^ byte, 0x01000193) >>> 0
				second = Math.imul(second ^ byte, 0x85ebca6b) >>> 0
			}
			if (writePos === 0 || hashes[writePos - 2] !== first || hashes[writePos - 1] !== second) {
				hashes[writePos] = first
				hashes[writePos + 1] = second
				writePos += 2
			}
		}
		hashMeta[0] = writePos
	} else {
		const allBytes = UTF8_ENCODER.encode(joined)
		const byteStarts = new Int32Array(words.length)
		const byteEnds = new Int32Array(words.length)
		let wordIndex = 0
		for (let pos = 0; pos < allBytes.length; pos += 1) {
			if (allBytes[pos] === 0x20) {
				byteEnds[wordIndex] = pos
				wordIndex += 1
				byteStarts[wordIndex] = pos + 1
			}
		}
		byteEnds[wordIndex] = allBytes.length
		let writePos = 0
		for (let start = 0; start < shingleCount; start += 1) {
			const from = byteStarts[start] ?? 0
			const until = byteEnds[start + shingle - 1] ?? allBytes.length
			let first = 0x811c9dc5
			let second = 0x9e3779b1
			for (let pos = from; pos < until; pos += 1) {
				const byte = allBytes[pos] ?? 0
				first = Math.imul(first ^ byte, 0x01000193) >>> 0
				second = Math.imul(second ^ byte, 0x85ebca6b) >>> 0
			}
			if (writePos === 0 || hashes[writePos - 2] !== first || hashes[writePos - 1] !== second) {
				hashes[writePos] = first
				hashes[writePos + 1] = second
				writePos += 2
			}
		}
		hashMeta[0] = writePos
	}
	const writePos = hashMeta[0] ?? 0
	for (let permutation = 0; permutation < permutations; permutation += 1) {
		const base = permutation * 4
		const firstSalt = salts[base] ?? 1
		const secondSalt = salts[base + 1] ?? 1
		const thirdSalt = salts[base + 2] ?? 1
		const fourthSalt = salts[base + 3] ?? 1
		let minimum = 0xffff_ffff
		for (let pair = 0; pair < writePos; pair += 2) {
			const firstHash = hashes[pair] ?? 0
			const secondHash = hashes[pair + 1] ?? 0
			const combined =
				(Math.imul(firstHash ^ firstSalt, secondSalt) +
					Math.imul(secondHash ^ thirdSalt, fourthSalt)) >>>
				0
			const firstMix = Math.imul(combined ^ (combined >>> 16), 0x7feb352d) >>> 0
			const secondMix = Math.imul(firstMix ^ (firstMix >>> 15), 0x846ca68b) >>> 0
			const mixed = (secondMix ^ (secondMix >>> 16)) >>> 0
			if (mixed < minimum) minimum = mixed
		}
		signature[permutation] = minimum
	}
	return signature
}

/**
 * Filters exact and seeded MinHash/LSH near-duplicate fine-tuning rows while preserving group
 * integrity.
 *
 * @remarks
 * Evaluates groups in order of first appearance (interleaved rows sharing one group are evaluated
 * together at that group's first appearance; ungrouped rows evaluate individually). Within one
 * group, exact canonical duplicates and near-duplicates drop only the later duplicate row while
 * retaining the group. Across distinct groups, when `atomic` is `true` (default), any exact or
 * near-duplicate collision against an earlier kept group drops every row of the colliding later
 * group together with `match` pointing to the earlier kept row; when `atomic` is `false`, only
 * colliding rows drop. Near-duplicate candidates are retrieved through locality-sensitive hashing
 * over `computeMinHashSignature` bands and verified by exact shingle Jaccard similarity against
 * `threshold`. Thrown when `rows` is not an array of valid `FinetuneRow` records or `options` is
 * malformed (code `ARGUMENT`).
 *
 * @param rows - The fine-tuning rows to deduplicate
 * @param options - Optional MinHash signature, LSH band count, similarity threshold, and atomicity settings
 * @returns The kept rows in original order, kept indexes, drop witnesses, and drop counts
 *
 * @example
 * ```ts
 * const deduplicated = deduplicateFinetuneRows([row, row])
 * deduplicated.exact // 1
 * ```
 */
export function deduplicateFinetuneRows(
	rows: readonly FinetuneRow[],
	options?: DeduplicateOptions,
): DeduplicateResult {
	if (!isArray(rows)) {
		throw new InferError('The rows to deduplicate must be an array.', { code: 'ARGUMENT' })
	}
	const {
		signature: { shingle, permutations, seed },
		bands,
		threshold,
		atomic,
	} = resolveOptions(
		options,
		{
			signature: groupOption({
				shingle: defaultOption(
					(value): value is number => isSafeInteger(value) && value >= 1,
					MINHASH_SHINGLE,
				),
				permutations: defaultOption(
					(value): value is number => isSafeInteger(value) && value >= 1,
					MINHASH_PERMUTATIONS,
				),
				seed: defaultOption(isSeed, MINHASH_SEED),
			}),
			bands: defaultOption(
				(value): value is number => isSafeInteger(value) && value >= 1,
				MINHASH_BANDS,
			),
			threshold: defaultOption(
				(value): value is number => isFiniteNumber(value) && value > 0 && value <= 1,
				MINHASH_THRESHOLD,
			),
			atomic: defaultOption(isBoolean, true),
		},
		{
			door: 'deduplicateFinetuneRows',
			refuse: (fault) => {
				if (fault.path[0] === 'signature') {
					return new InferError(
						'The deduplicate signature options must be a valid MinHashOptions record.',
						{ code: 'ARGUMENT' },
					)
				}
				if (fault.reason === 'unknown') {
					return new InferError('The deduplicate options carry an undeclared member.', {
						code: 'ARGUMENT',
					})
				}
				if (fault.key === 'bands') {
					return new InferError('The LSH band count must be a positive integer.', {
						code: 'ARGUMENT',
					})
				}
				if (fault.key === 'threshold') {
					return new InferError(
						'The near-duplicate Jaccard threshold must be a finite number in (0, 1].',
						{ code: 'ARGUMENT' },
					)
				}
				if (fault.key === 'atomic') {
					return new InferError('The deduplicate atomic option must be a boolean.', {
						code: 'ARGUMENT',
					})
				}
				return new InferError('The deduplicate options must be a plain object.', {
					code: 'ARGUMENT',
				})
			},
			check: (candidate) => {
				if (candidate.signature.permutations % candidate.bands !== 0) {
					throw new InferError(
						`The LSH band count must be a positive integer dividing permutations (${candidate.signature.permutations}).`,
						{ code: 'ARGUMENT', context: { permutations: candidate.signature.permutations } },
					)
				}
			},
		},
	)
	const ownedRows = rows.map((row, index) => {
		if (!isFinetuneRow(row)) {
			throw new InferError(`Row ${index} is not a valid FinetuneRow.`, {
				code: 'ARGUMENT',
				context: { index },
			})
		}
		return {
			...(row.prompt === undefined ? {} : { prompt: row.prompt }),
			...(row.messages === undefined
				? {}
				: { messages: row.messages.map((message) => ({ ...message })) }),
			completion: row.completion,
			...(row.rejected === undefined ? {} : { rejected: row.rejected }),
			...(row.group === undefined ? {} : { group: row.group }),
			...(row.label === undefined ? {} : { label: row.label }),
			provenance: {
				source: row.provenance.source,
				licence: row.provenance.licence,
				generator: row.provenance.generator,
				date: row.provenance.date,
				digest: row.provenance.digest,
			},
		} satisfies FinetuneRow
	})
	const rowsPerBand = permutations / bands
	const prepared = ownedRows.map((row, index) => {
		const promptText =
			row.prompt !== undefined
				? row.prompt
				: (row.messages ?? [])
						.map((message) => {
							const role = isString(message.role) ? message.role : ''
							const content = isString(message.content)
								? message.content
								: canonicalStringify(message.content)
							return `${role}: ${content}`
						})
						.join('\n')
		const combined =
			row.rejected === undefined
				? `${promptText}\n${row.completion}`
				: `${promptText}\n${row.completion}\n${row.rejected}`
		const words = extractNormalizedWords(combined)
		const exactKey =
			words.length > 0
				? words.join(' ')
				: combined.normalize('NFKC').trim().replace(/\s+/gu, ' ').toLowerCase()
		const shingles = buildWordShingleSet(words, shingle)
		const signature = computeMinHashSignature(combined, { shingle, permutations, seed })
		const bandKeys = Array.from({ length: bands }, (_, band) => {
			const start = band * rowsPerBand
			if (rowsPerBand === 4) {
				return `${band}:${signature[start] ?? 0},${signature[start + 1] ?? 0},${signature[start + 2] ?? 0},${signature[start + 3] ?? 0}`
			}
			const parts: string[] = []
			for (let offset = 0; offset < rowsPerBand; offset += 1) {
				parts.push(String(signature[start + offset] ?? 0))
			}
			return `${band}:${parts.join(',')}`
		})
		return { index, row, exactKey, shingles, bandKeys }
	})
	const groups = Map.groupBy(prepared, (entry) =>
		entry.row.group === undefined ? `r:${entry.index}` : `g:${entry.row.group}`,
	)
	const slotted = [...groups.values()].flat().map((entry, slot) => ({ ...entry, slot }))
	const exactBuckets = Map.groupBy(slotted, (entry) => entry.exactKey)
	const bandBuckets = Map.groupBy(
		slotted.flatMap((entry) =>
			entry.bandKeys.map((key) => ({ key, index: entry.index, slot: entry.slot })),
		),
		(entry) => entry.key,
	)
	const rowLog: Array<
		| { readonly outcome: 'kept'; readonly index: number }
		| { readonly outcome: 'dropped'; readonly index: number; readonly drop: DeduplicateDrop }
	> = []
	for (const groupEntries of groups.values()) {
		const internal = groupEntries.reduce<{
			readonly unique: ReadonlyArray<(typeof prepared)[number]>
			readonly drops: readonly DeduplicateDrop[]
		}>(
			(state, entry) => {
				const exactPrior = state.unique.find((prior) => prior.exactKey === entry.exactKey)
				if (exactPrior !== undefined) {
					return {
						unique: state.unique,
						drops: [
							...state.drops,
							{ index: entry.index, match: exactPrior.index, reason: 'exact', similarity: 1 },
						],
					}
				}
				const nearPrior = state.unique
					.map((prior) => {
						const bandHit = entry.bandKeys.some((key, band) => prior.bandKeys[band] === key)
						if (!bandHit) return undefined
						const [small, large] =
							entry.shingles.size <= prior.shingles.size
								? [entry.shingles, prior.shingles]
								: [prior.shingles, entry.shingles]
						if (small.size === 0) return undefined
						const intersection = [...small].filter((token) => large.has(token)).length
						const union = entry.shingles.size + prior.shingles.size - intersection
						const similarity = union === 0 ? 0 : intersection / union
						return similarity >= threshold ? { match: prior.index, similarity } : undefined
					})
					.find((hit) => hit !== undefined)
				if (nearPrior !== undefined) {
					return {
						unique: state.unique,
						drops: [
							...state.drops,
							{
								index: entry.index,
								match: nearPrior.match,
								reason: 'near',
								similarity: nearPrior.similarity,
							},
						],
					}
				}
				return { unique: [...state.unique, entry], drops: state.drops }
			},
			{ unique: [], drops: [] },
		)
		const crossHits = internal.unique.map((entry) => {
			const exactMatch = (exactBuckets.get(entry.exactKey) ?? []).find(
				(candidate) =>
					candidate.index !== entry.index && rowLog[candidate.slot]?.outcome === 'kept',
			)
			if (exactMatch !== undefined) {
				return {
					entry,
					hit: {
						index: entry.index,
						match: exactMatch.index,
						reason: 'exact' as const,
						similarity: 1,
					},
				}
			}
			const candidateIndexes = [
				...new Set(
					entry.bandKeys.flatMap((key) =>
						(bandBuckets.get(key) ?? [])
							.filter((bucket) => rowLog[bucket.slot]?.outcome === 'kept')
							.map((bucket) => bucket.index),
					),
				),
			].toSorted((left, right) => left - right)
			const nearMatch = candidateIndexes
				.map((candidateIndex) => {
					const prior = prepared[candidateIndex]
					if (prior === undefined) return undefined
					const [small, large] =
						entry.shingles.size <= prior.shingles.size
							? [entry.shingles, prior.shingles]
							: [prior.shingles, entry.shingles]
					if (small.size === 0) return undefined
					const intersection = [...small].filter((token) => large.has(token)).length
					const union = entry.shingles.size + prior.shingles.size - intersection
					const similarity = union === 0 ? 0 : intersection / union
					return similarity >= threshold ? { match: candidateIndex, similarity } : undefined
				})
				.find((hit) => hit !== undefined)
			if (nearMatch !== undefined) {
				return {
					entry,
					hit: {
						index: entry.index,
						match: nearMatch.match,
						reason: 'near' as const,
						similarity: nearMatch.similarity,
					},
				}
			}
			return { entry, hit: undefined }
		})
		const firstCollision = crossHits.find((checked) => checked.hit !== undefined)?.hit
		if (atomic && firstCollision !== undefined) {
			const directByIndex = new Map<number, DeduplicateDrop>(
				crossHits.flatMap(({ entry, hit }) =>
					hit === undefined ? [] : ([[entry.index, hit]] as const),
				),
			)
			for (const entry of groupEntries) {
				const drop: DeduplicateDrop = directByIndex.get(entry.index) ?? {
					index: entry.index,
					match: firstCollision.match,
					reason: 'group',
					similarity: firstCollision.similarity,
				}
				rowLog.push({ outcome: 'dropped', index: entry.index, drop })
			}
			continue
		}
		const dropByIndex = new Map<number, DeduplicateDrop>(
			[
				...internal.drops,
				...crossHits.flatMap((checked) => (checked.hit === undefined ? [] : [checked.hit])),
			].map((drop) => [drop.index, drop] as const),
		)
		for (const entry of groupEntries) {
			const drop = dropByIndex.get(entry.index)
			rowLog.push(
				drop === undefined
					? { outcome: 'kept', index: entry.index }
					: { outcome: 'dropped', index: entry.index, drop },
			)
		}
	}
	const kept = rowLog
		.filter((record) => record.outcome === 'kept')
		.map((record) => record.index)
		.toSorted((left, right) => left - right)
	const keptRows = kept.flatMap((index) => {
		const row = ownedRows[index]
		return row === undefined ? [] : [row]
	})
	const dropped = rowLog
		.flatMap((record) => (record.outcome === 'dropped' ? [record.drop] : []))
		.toSorted((left, right) => left.index - right.index)
	return {
		rows: keptRows,
		kept,
		dropped,
		exact: dropped.filter((drop) => drop.reason === 'exact').length,
		near: dropped.filter((drop) => drop.reason === 'near').length,
		grouped: dropped.filter((drop) => drop.reason === 'group').length,
	}
}

/**
 * Scans candidate texts for exact contiguous normalized word-window overlaps against sealed texts
 * without throwing on overlap.
 *
 * @remarks
 * Normalizes both `candidates` and `sealed` through `extractNormalizedWords`, indexes every
 * contiguous `window`-word shingle present in `sealed`, and reports every matching candidate
 * window witness in ascending candidate and word-offset order. Texts containing fewer than
 * `window` normalized words yield zero windows and produce no matches. Thrown when `candidates` or
 * `sealed` is not an array of strings or `window` is not a positive safe integer (code
 * `ARGUMENT`).
 *
 * @param candidates - The candidate texts to scan
 * @param sealed - The sealed texts indexed as forbidden overlap sources
 * @param window - The contiguous normalized word window length. Default: `OVERLAP_WINDOW` (`13`)
 * @returns The cleanliness flag, counts, flagged candidate indexes, and structured overlap witnesses
 *
 * @example
 * ```ts
 * const report = scanSealedOverlap(['alpha beta gamma'], ['alpha beta gamma'], 3)
 * report.clean // false
 * ```
 */
export function scanSealedOverlap(
	candidates: readonly string[],
	sealed: readonly string[],
	window = OVERLAP_WINDOW,
): SealedOverlapResult {
	if (!isArray(candidates) || !candidates.every(isString)) {
		throw new InferError('The candidate texts must be an array of strings.', { code: 'ARGUMENT' })
	}
	if (!isArray(sealed) || !sealed.every(isString)) {
		throw new InferError('The sealed texts must be an array of strings.', { code: 'ARGUMENT' })
	}
	if (!matchesCount(window, 1)) {
		throw new InferError(`The overlap window is ${window}; pass a positive integer.`, {
			code: 'ARGUMENT',
			context: { window },
		})
	}
	const sealedEntries = sealed.flatMap((text, sealedIndex) => {
		const words = extractNormalizedWords(text)
		if (words.length < window) return []
		return Array.from(
			{ length: words.length - window + 1 },
			(_, offset) => [words.slice(offset, offset + window).join(' '), sealedIndex] as const,
		)
	})
	// Reverse before constructing the map so the earliest sealed text index wins on duplicate shingles.
	const sealedIndex = new Map<string, number>(sealedEntries.toReversed())
	const matches: readonly SealedOverlapMatch[] = candidates.flatMap((text, candidateIndex) => {
		const words = extractNormalizedWords(text)
		if (words.length < window) return []
		return Array.from({ length: words.length - window + 1 }, (_, offset) => {
			const shingle = words.slice(offset, offset + window).join(' ')
			const matchedSealed = sealedIndex.get(shingle)
			return matchedSealed === undefined
				? undefined
				: { candidate: candidateIndex, sealed: matchedSealed, offset, shingle }
		}).filter((match): match is SealedOverlapMatch => match !== undefined)
	})
	const flagged = [...new Set(matches.map((match) => match.candidate))]
	return {
		clean: matches.length === 0,
		window,
		scanned: candidates.length,
		indexed: sealed.length,
		flagged,
		matches,
	}
}

/**
 * Computes a cluster-aware paired bootstrap delta, percentile confidence interval, two-sided null
 * probability, and seeded label-shuffle control.
 *
 * @remarks
 * Partitions paired observations into clusters by `options.groups` (treating omitted or
 * `undefined` entries as singleton clusters), draws `resamples` cluster resamples with replacement
 * under `seededRandom(seed)` using the ratio estimator over resampled cluster sums and sizes, and
 * forms the percentile confidence interval at `confidence`. Computes the two-sided `probability`
 * through `permutations` cluster-level paired sign flips (`(1 + extreme) / (permutations + 1)`),
 * and produces `control` as one seeded cluster sign-flip draw scored against `permutations`
 * sign-flip permutations from the same stream. Thrown when `baseline` or `candidate` is empty,
 * lengths disagree, any score is non-finite, or `options` is invalid (code `ARGUMENT`).
 *
 * @param baseline - The baseline observation scores
 * @param candidate - The paired candidate observation scores aligned with `baseline`
 * @param options - Optional cluster groups, resample count, confidence level, seed, and permutation count
 * @returns The paired delta, interval, standard error, two-sided null probability, and null control
 *
 * @example
 * ```ts
 * const report = computePairedBootstrap([0, 0, 1, 0], [1, 1, 1, 1], { resamples: 200, seed: 0 })
 * report.delta // 0.75
 * ```
 */
export function computePairedBootstrap(
	baseline: readonly number[],
	candidate: readonly number[],
	options?: BootstrapOptions,
): BootstrapResult {
	if (!isArray(baseline) || baseline.length === 0 || !baseline.every(isFiniteNumber)) {
		throw new InferError('The baseline scores must be a non-empty array of finite numbers.', {
			code: 'ARGUMENT',
		})
	}
	if (!isArray(candidate) || candidate.length === 0 || !candidate.every(isFiniteNumber)) {
		throw new InferError('The candidate scores must be a non-empty array of finite numbers.', {
			code: 'ARGUMENT',
		})
	}
	if (baseline.length !== candidate.length) {
		throw new InferError(
			`The baseline (${baseline.length}) and candidate (${candidate.length}) score counts must match.`,
			{ code: 'ARGUMENT', context: { baseline: baseline.length, candidate: candidate.length } },
		)
	}
	const { groups, resamples, confidence, seed, permutations } = resolveOptions(
		options,
		{
			groups: optionalOption(
				(value): value is ReadonlyArray<string | undefined> =>
					isArray(value) && value.every((entry) => entry === undefined || isNonEmptyString(entry)),
			),
			resamples: defaultOption(
				(value): value is number => isSafeInteger(value) && value >= 1,
				BOOTSTRAP_RESAMPLES,
			),
			confidence: defaultOption(
				(value): value is number => isFiniteNumber(value) && value > 0 && value < 1,
				BOOTSTRAP_CONFIDENCE,
			),
			seed: defaultOption(isSeed, BOOTSTRAP_SEED),
			permutations: defaultOption(
				(value): value is number => isSafeInteger(value) && value >= 1,
				BOOTSTRAP_PERMUTATIONS,
			),
		},
		{
			door: 'computePairedBootstrap',
			refuse: () =>
				new InferError(
					'The bootstrap options must hold valid groups, positive resamples and permutations, confidence in (0, 1), and an unsigned 32-bit seed.',
					{ code: 'ARGUMENT' },
				),
			check: (parsed) => {
				if (parsed.groups !== undefined && parsed.groups.length !== baseline.length) {
					throw new InferError(
						`The bootstrap received ${parsed.groups.length} groups for ${baseline.length} observations; pass one group entry per observation.`,
						{
							code: 'ARGUMENT',
							context: { groups: parsed.groups.length, observations: baseline.length },
						},
					)
				}
			},
		},
	)
	const observations = baseline.length
	const grouped = Map.groupBy(
		baseline.map((_, index) => index),
		(index) => {
			const group = groups?.[index]
			return group === undefined ? `r:${index}` : `g:${group}`
		},
	)
	const clusterDifferences = new Float64Array(grouped.size)
	const clusterSizes = new Float64Array(grouped.size)
	const clusterLists = [...grouped.values()]
	for (let cluster = 0; cluster < clusterLists.length; cluster += 1) {
		const members = clusterLists[cluster] ?? []
		let differenceSum = 0
		for (let position = 0; position < members.length; position += 1) {
			const row = members[position] ?? 0
			differenceSum += (candidate[row] ?? 0) - (baseline[row] ?? 0)
		}
		clusterDifferences[cluster] = differenceSum
		clusterSizes[cluster] = members.length
	}
	const clusters = clusterLists.length
	const baselineMean = baseline.reduce((sum, value) => sum + value, 0) / observations
	const candidateMean = candidate.reduce((sum, value) => sum + value, 0) / observations
	let totalDifference = 0
	for (let cluster = 0; cluster < clusters; cluster += 1) {
		totalDifference += clusterDifferences[cluster] ?? 0
	}
	const delta = totalDifference / observations
	const bootstrapRandom = seededRandom(seed)
	const draws = new Float64Array(resamples)
	for (let draw = 0; draw < resamples; draw += 1) {
		const picks = Array.from({ length: clusters }, () => Math.floor(bootstrapRandom() * clusters))
		const sumDifference = picks.reduce((sum, chosen) => sum + (clusterDifferences[chosen] ?? 0), 0)
		const sumSize = picks.reduce((sum, chosen) => sum + (clusterSizes[chosen] ?? 0), 0)
		draws[draw] = sumSize > 0 ? sumDifference / sumSize : 0
	}
	const sorted = Float64Array.from(draws).sort()
	const alpha = 1 - confidence
	const lowerPosition = (alpha / 2) * (resamples - 1)
	const lowerFloor = Math.floor(lowerPosition)
	const lowerCeil = Math.min(resamples - 1, Math.ceil(lowerPosition))
	const lowerFraction = lowerPosition - lowerFloor
	const lower =
		(sorted[lowerFloor] ?? delta) * (1 - lowerFraction) +
		(sorted[lowerCeil] ?? delta) * lowerFraction
	const upperPosition = (1 - alpha / 2) * (resamples - 1)
	const upperFloor = Math.floor(upperPosition)
	const upperCeil = Math.min(resamples - 1, Math.ceil(upperPosition))
	const upperFraction = upperPosition - upperFloor
	const upper =
		(sorted[upperFloor] ?? delta) * (1 - upperFraction) +
		(sorted[upperCeil] ?? delta) * upperFraction
	let drawSum = 0
	for (let draw = 0; draw < resamples; draw += 1) drawSum += draws[draw] ?? 0
	const drawMean = drawSum / resamples
	let varianceSum = 0
	for (let draw = 0; draw < resamples; draw += 1) {
		const offset = (draws[draw] ?? 0) - drawMean
		varianceSum += offset * offset
	}
	const error = resamples > 1 ? Math.sqrt(varianceSum / (resamples - 1)) : 0
	const permutationRandom = seededRandom((seed ^ 0x517cc1b7) >>> 0)
	const targetMagnitude = Math.abs(delta)
	const targetFloor = targetMagnitude * (1 - 1e-12)
	const extreme = Array.from({ length: permutations }, () => {
		let signedSum = 0
		for (let cluster = 0; cluster < clusters; cluster += 1) {
			const sign = permutationRandom() < 0.5 ? -1 : 1
			signedSum += sign * (clusterDifferences[cluster] ?? 0)
		}
		return Math.abs(signedSum / observations) >= targetFloor ? 1 : 0
	}).reduce<number>((sum, hit) => sum + hit, 0)
	const probability = (1 + extreme) / (permutations + 1)
	const controlSeed = (seed ^ 0x9e3779b9) >>> 0
	const controlRandom = seededRandom(controlSeed)
	let controlSum = 0
	for (let cluster = 0; cluster < clusters; cluster += 1) {
		const sign = controlRandom() < 0.5 ? -1 : 1
		controlSum += sign * (clusterDifferences[cluster] ?? 0)
	}
	const controlDelta = controlSum / observations
	const controlMagnitude = Math.abs(controlDelta)
	const controlFloor = controlMagnitude * (1 - 1e-12)
	const controlExtreme = Array.from({ length: permutations }, () => {
		let signedSum = 0
		for (let cluster = 0; cluster < clusters; cluster += 1) {
			const sign = controlRandom() < 0.5 ? -1 : 1
			signedSum += sign * (clusterDifferences[cluster] ?? 0)
		}
		return Math.abs(signedSum / observations) >= controlFloor ? 1 : 0
	}).reduce<number>((sum, hit) => sum + hit, 0)
	const controlProbability = (1 + controlExtreme) / (permutations + 1)
	return {
		delta,
		baseline: baselineMean,
		candidate: candidateMean,
		error,
		interval: { lower, upper, level: confidence },
		probability,
		observations,
		clusters,
		control: { delta: controlDelta, probability: controlProbability, seed: controlSeed },
	}
}

/**
 * Executes multi-round checked self-correction, sampling and checking candidates, refitting from
 * the pinned base, enforcing optional per-round label balance and real-anchor shares, sweeping
 * optional ordered fallback recipes, and gating each round on keep-set flips and unseen score.
 *
 * @remarks
 * Validates `base`, `anchors`, `prompts`, `provenance`, `rounds`, `seed`, `balance`, `ratio`,
 * `recipes`, `keep`, and `unseen` before round 1. Every round samples candidate completions from the
 * active model through `sample`, admits candidates where `check` returns `true`, attaches verified
 * local provenance, applies `balance` and `ratio` caps if configured, merges them with `anchors`
 * and prior accepted checked rows, and calls `fit` with the pinned `base` digest—refusing any
 * fitted model whose returned `base` differs with `InferError` code `BINDING`. When `recipes` is
 * set, recipes run in order until one clears every keep and unseen gate, seeding the keep-set wager
 * with `(seed + round + attemptIndex * 997) >>> 0`. Rejected rounds leave the active model and
 * cumulative training set unchanged while recording the rejecting gate (`'empty'`, `'wager'`,
 * `'flips'`, or `'unseen'`) in the audit trail. Thrown with code `ARGUMENT` on invalid options or
 * callback outputs, `BINDING` on base-digest drift, and `ABORT` when `signal` aborts.
 *
 * @typeParam TModel - The domain model handle returned by fitting from the pinned base
 * @typeParam TLabel - The label type compared on the keep-set
 * @typeParam TRecipe - Optional deterministic recipe configuration type when `recipes` is supplied
 * @param options - The pinned base, initial model, anchors, prompts, provenance, callbacks, and gates
 * @returns The final accepted model, cumulative accepted rows, scores, and per-round audit trail
 *
 * @example
 * ```ts
 * const result = await executeCheckedCorrection(options)
 * result.base === options.base // true
 * ```
 */
export async function executeCheckedCorrection<
	TModel = unknown,
	TLabel = string,
	TRecipe = undefined,
>(options: CorrectionOptions<TModel, TLabel, TRecipe>): Promise<CorrectionResult<TModel, TRecipe>> {
	if (!isRecord(options)) {
		throw new InferError('The checked correction options must be a plain object.', {
			code: 'ARGUMENT',
		})
	}
	const {
		base,
		initial,
		anchors,
		prompts,
		provenance,
		rounds: roundCount,
		balance,
		ratio,
		recipes,
		sample,
		check,
		fit,
		keep,
		unseen,
		signal,
	} = options
	checkSignal(signal, 'The checked correction')
	if (!isString(base) || !SHA256_PATTERN.test(base)) {
		const rendered = isString(base) ? quoteFaultText(base) : String(base)
		throw new InferError(
			`The correction base digest ${rendered} must be a 64-character lowercase SHA-256 hex digest.`,
			{ code: 'ARGUMENT' },
		)
	}
	if (!isArray(anchors)) {
		throw new InferError('The correction anchors must be an array of FinetuneRow records.', {
			code: 'ARGUMENT',
		})
	}
	const ownedAnchors: readonly FinetuneRow[] = anchors.map((anchor, index) => {
		if (!isFinetuneRow(anchor)) {
			throw new InferError(`Anchor row ${index} is not a valid FinetuneRow.`, {
				code: 'ARGUMENT',
				context: { index },
			})
		}
		checkRowProvenance(anchor.provenance)
		return {
			...(anchor.prompt === undefined ? {} : { prompt: anchor.prompt }),
			...(anchor.messages === undefined
				? {}
				: { messages: anchor.messages.map((message) => ({ ...message })) }),
			completion: anchor.completion,
			...(anchor.rejected === undefined ? {} : { rejected: anchor.rejected }),
			...(anchor.group === undefined ? {} : { group: anchor.group }),
			...(anchor.label === undefined ? {} : { label: anchor.label }),
			provenance: {
				source: anchor.provenance.source,
				licence: anchor.provenance.licence,
				generator: anchor.provenance.generator,
				date: anchor.provenance.date,
				digest: anchor.provenance.digest,
			},
		}
	})
	if (!isArray(prompts) || prompts.length === 0) {
		throw new InferError('The correction prompts must be a non-empty array.', {
			code: 'ARGUMENT',
		})
	}
	const ownedPrompts: readonly CorrectionPrompt[] = prompts.map((prompt, index) => {
		if (!isCorrectionPrompt(prompt)) {
			throw new InferError(`Correction prompt ${index} is not a valid CorrectionPrompt.`, {
				code: 'ARGUMENT',
				context: { index },
			})
		}
		return {
			...(prompt.prompt === undefined ? {} : { prompt: prompt.prompt }),
			...(prompt.messages === undefined
				? {}
				: { messages: prompt.messages.map((message) => ({ ...message })) }),
			...(prompt.group === undefined ? {} : { group: prompt.group }),
			...(prompt.label === undefined ? {} : { label: prompt.label }),
		}
	})
	checkRowProvenance(provenance)
	const ownedProvenance: RowProvenance = {
		source: provenance.source,
		licence: provenance.licence,
		generator: provenance.generator,
		date: provenance.date,
		digest: provenance.digest,
	}
	if (!matchesCount(roundCount, 1)) {
		throw new InferError(`The correction rounds count is ${roundCount}; pass a positive integer.`, {
			code: 'ARGUMENT',
			context: { rounds: roundCount },
		})
	}
	const seed = options.seed ?? CORRECTION_SEED
	if (!isSeed(seed)) {
		throw new InferError(`The correction seed must be an integer from 0 to ${SEED_LIMIT}.`, {
			code: 'ARGUMENT',
		})
	}
	if (balance !== undefined && !isBoolean(balance)) {
		throw new InferError('The correction balance option must be a boolean.', {
			code: 'ARGUMENT',
		})
	}
	const balanceEnabled = balance ?? false
	if (ratio !== undefined && (!isFiniteNumber(ratio) || ratio <= 0 || ratio > 1)) {
		throw new InferError(
			`The correction real-anchor ratio is ${String(ratio)}; pass a finite number inside (0, 1].`,
			{ code: 'ARGUMENT', context: { ratio } },
		)
	}
	if (ratio !== undefined && ownedAnchors.length === 0) {
		throw new InferError('The correction real-anchor ratio requires at least one anchor row.', {
			code: 'ARGUMENT',
			context: { ratio },
		})
	}
	if (recipes !== undefined && (!isArray(recipes) || recipes.length === 0)) {
		throw new InferError('The correction recipes option must be a non-empty array.', {
			code: 'ARGUMENT',
		})
	}
	const ownedRecipes: readonly TRecipe[] | undefined =
		recipes === undefined ? undefined : [...recipes]
	const anchorLabels = new Set(
		ownedAnchors.flatMap((anchor) => (anchor.label === undefined ? [] : [anchor.label])),
	)
	if (!isFunction(sample) || !isFunction(check) || !isFunction(fit)) {
		throw new InferError('The correction options must provide sample, check, and fit callbacks.', {
			code: 'ARGUMENT',
		})
	}
	if (!isRecord(keep)) {
		throw new InferError(
			'The correction keep gate must provide non-empty expected labels and a predict callback.',
			{ code: 'ARGUMENT' },
		)
	}
	const {
		expected: rawKeepExpected,
		baseline: rawKeepBaseline,
		wager: keepWager,
		limit: keepLimit,
		predict: keepPredict,
	} = keep
	if (!isArray(rawKeepExpected) || rawKeepExpected.length === 0 || !isFunction(keepPredict)) {
		throw new InferError(
			'The correction keep gate must provide non-empty expected labels and a predict callback.',
			{ code: 'ARGUMENT' },
		)
	}
	if (
		rawKeepBaseline !== undefined &&
		(!isArray(rawKeepBaseline) || rawKeepBaseline.length !== rawKeepExpected.length)
	) {
		throw new InferError(
			`The keep baseline length must match expected (${rawKeepExpected.length}).`,
			{ code: 'ARGUMENT', context: { expected: rawKeepExpected.length } },
		)
	}
	if (keepLimit !== undefined && (!isSafeInteger(keepLimit) || keepLimit < 0)) {
		throw new InferError('The keep negative-flip limit must be a non-negative integer.', {
			code: 'ARGUMENT',
		})
	}
	const resolvedWager = resolveFlipWagerOptions(keepWager)
	if (!isRecord(unseen)) {
		throw new InferError('The correction unseen gate must provide a score callback.', {
			code: 'ARGUMENT',
		})
	}
	const { baseline: rawUnseenBaseline, margin: unseenMargin, score: unseenScore } = unseen
	if (!isFunction(unseenScore)) {
		throw new InferError('The correction unseen gate must provide a score callback.', {
			code: 'ARGUMENT',
		})
	}
	if (rawUnseenBaseline !== undefined && !isFiniteNumber(rawUnseenBaseline)) {
		throw new InferError('The unseen baseline score must be a finite number.', {
			code: 'ARGUMENT',
		})
	}
	if (unseenMargin !== undefined && (!isFiniteNumber(unseenMargin) || unseenMargin < 0)) {
		throw new InferError('The unseen gain margin must be a non-negative finite number.', {
			code: 'ARGUMENT',
		})
	}
	const keepExpected = [...rawKeepExpected]
	const resolvedBaseline =
		rawKeepBaseline !== undefined ? rawKeepBaseline : await keepPredict(initial, 0, signal)
	if (!isArray(resolvedBaseline) || resolvedBaseline.length !== keepExpected.length) {
		throw new InferError(
			`The baseline keep predictions must return an array of ${keepExpected.length} entries.`,
			{ code: 'ARGUMENT', context: { expected: keepExpected.length } },
		)
	}
	const keepBaseline = [...resolvedBaseline]
	checkSignal(signal, 'The checked correction')
	const unseenBaseline =
		rawUnseenBaseline !== undefined ? rawUnseenBaseline : await unseenScore(initial, 0, signal)
	if (!isFiniteNumber(unseenBaseline)) {
		throw new InferError('The unseen baseline score callback must return a finite number.', {
			code: 'ARGUMENT',
		})
	}
	const steps: Array<{
		readonly round: CorrectionRound<TModel, TRecipe>
		readonly added: readonly FinetuneRow[]
	}> = []
	const roundNumbers = Array.from({ length: roundCount }, (_, index) => index + 1)
	for (const round of roundNumbers) {
		checkSignal(signal, 'The checked correction')
		const latestAccepted = steps.findLast((entry) => entry.round.accepted)
		const activeModel = latestAccepted?.round.model ?? initial
		const activeScore = latestAccepted?.round.score ?? unseenBaseline
		const cumulativeRows: readonly FinetuneRow[] = [
			...ownedAnchors,
			...steps.flatMap((entry) => (entry.round.accepted ? entry.added : [])),
		]
		const sampledRaw = await sample(activeModel, ownedPrompts, round, signal)
		checkSignal(signal, 'The checked correction')
		if (!isArray(sampledRaw)) {
			throw new InferError(`Round ${round} sample callback must return an array of candidates.`, {
				code: 'ARGUMENT',
				context: { round },
			})
		}
		const candidates: readonly CorrectionCandidate[] = sampledRaw.map((candidate, position) => {
			if (!isCorrectionCandidate(candidate) || candidate.index >= ownedPrompts.length) {
				throw new InferError(
					`Round ${round} candidate ${position} is malformed or references an out-of-range prompt index.`,
					{ code: 'ARGUMENT', context: { round, position } },
				)
			}
			if (candidate.provenance !== undefined) checkRowProvenance(candidate.provenance)
			return {
				index: candidate.index,
				completion: candidate.completion,
				...(candidate.provenance === undefined
					? {}
					: {
							provenance: {
								source: candidate.provenance.source,
								licence: candidate.provenance.licence,
								generator: candidate.provenance.generator,
								date: candidate.provenance.date,
								digest: candidate.provenance.digest,
							},
						}),
			}
		})
		const checkedLog: FinetuneRow[] = []
		for (const candidate of candidates) {
			checkSignal(signal, 'The checked correction')
			const prompt = ownedPrompts[candidate.index]
			if (prompt === undefined) continue
			const verdict = await check(candidate, prompt, round, signal)
			if (!isBoolean(verdict)) {
				throw new InferError(`Round ${round} check predicate must return a boolean.`, {
					code: 'ARGUMENT',
					context: { round, index: candidate.index },
				})
			}
			if (!verdict) continue
			const builtRow: FinetuneRow = {
				...(prompt.prompt === undefined ? {} : { prompt: prompt.prompt }),
				...(prompt.messages === undefined
					? {}
					: { messages: prompt.messages.map((message) => ({ ...message })) }),
				completion: candidate.completion,
				...(prompt.group === undefined ? {} : { group: prompt.group }),
				...(prompt.label === undefined ? {} : { label: prompt.label }),
				provenance: candidate.provenance ?? ownedProvenance,
			}
			if (!isFinetuneRow(builtRow)) {
				throw new InferError(
					`Round ${round} candidate ${candidate.index} produced an invalid FinetuneRow.`,
					{ code: 'ARGUMENT', context: { round, index: candidate.index } },
				)
			}
			checkedLog.push(builtRow)
		}
		const checkedEntries = checkedLog.map((row, rowIndex) => ({ row, rowIndex }))
		const labelledGroups = Map.groupBy(
			checkedEntries.filter((entry) => entry.row.label !== undefined),
			(entry) => entry.row.label ?? '',
		)
		const perLabelCap = !balanceEnabled
			? Number.POSITIVE_INFINITY
			: labelledGroups.size === 0
				? Number.POSITIVE_INFINITY
				: labelledGroups.size === 1
					? anchorLabels.size >= 2
						? 0
						: Number.POSITIVE_INFINITY
					: Math.min(...[...labelledGroups.values()].map((group) => group.length))
		const balancedLabelIndexes = new Set(
			[...labelledGroups.values()].flatMap((group) =>
				(Number.isFinite(perLabelCap) ? group.slice(0, perLabelCap) : group).map(
					(entry) => entry.rowIndex,
				),
			),
		)
		const balancedEntries = !balanceEnabled
			? checkedEntries
			: checkedEntries.filter(
					(entry) => entry.row.label === undefined || balancedLabelIndexes.has(entry.rowIndex),
				)
		const rawMax = ratio === undefined ? Number.POSITIVE_INFINITY : ownedAnchors.length / ratio
		const flooredMax = Math.floor(rawMax)
		const ratioMaxTotal =
			ratio === undefined || !Number.isFinite(rawMax) || flooredMax >= Number.MAX_SAFE_INTEGER
				? Number.POSITIVE_INFINITY
				: ([flooredMax + 1, flooredMax, Math.max(ownedAnchors.length, flooredMax - 1)].find(
						(total) => ownedAnchors.length / total >= ratio,
					) ?? ownedAnchors.length)
		const ratioBudget = Number.isFinite(ratioMaxTotal)
			? Math.max(0, ratioMaxTotal - cumulativeRows.length)
			: Number.POSITIVE_INFINITY
		const balancedLabelGroups = Map.groupBy(
			balancedEntries.filter((entry) => entry.row.label !== undefined),
			(entry) => entry.row.label ?? '',
		)
		const classCount = balancedLabelGroups.size
		const balancedCount =
			classCount > 0
				? Math.min(...[...balancedLabelGroups.values()].map((group) => group.length))
				: 0
		const capPerClass =
			classCount > 0 ? Math.min(balancedCount, Math.floor(ratioBudget / classCount)) : 0
		const unlabeledCap = Math.max(0, ratioBudget - capPerClass * classCount)
		const ratioKeptIndexes =
			balancedEntries.length <= ratioBudget || !balanceEnabled || classCount <= 1
				? undefined
				: new Set<number>([
						...[...balancedLabelGroups.values()].flatMap((group) =>
							group.slice(0, capPerClass).map((entry) => entry.rowIndex),
						),
						...balancedEntries
							.filter((entry) => entry.row.label === undefined)
							.slice(0, unlabeledCap)
							.map((entry) => entry.rowIndex),
					])
		const selectedRows: readonly FinetuneRow[] =
			balancedEntries.length <= ratioBudget
				? balancedEntries.map((entry) => entry.row)
				: !balanceEnabled || classCount <= 1
					? balancedEntries.slice(0, ratioBudget).map((entry) => entry.row)
					: balancedEntries
							.filter((entry) => ratioKeptIndexes?.has(entry.rowIndex) ?? false)
							.map((entry) => entry.row)
		if (selectedRows.length === 0) {
			steps.push({
				round: {
					round,
					accepted: false,
					reason: 'empty',
					base,
					sampled: candidates.length,
					admitted: 0,
					total: cumulativeRows.length,
				},
				added: [],
			})
			continue
		}
		const mergedRows: readonly FinetuneRow[] = [...cumulativeRows, ...selectedRows]
		const recipeEntries: ReadonlyArray<readonly [number, TRecipe]> | undefined =
			ownedRecipes === undefined ? undefined : ownedRecipes.map((recipe, index) => [index, recipe])
		const attemptCount = recipeEntries === undefined ? 1 : recipeEntries.length
		let lastOutcome:
			| {
					readonly attempt: number
					readonly flips: FlipCountResult
					readonly wager: FlipWager
					readonly score: number
					readonly delta: number
					readonly model: TModel
					readonly reason: CorrectionReason | undefined
					readonly entry?: readonly [number, TRecipe]
			  }
			| undefined = undefined
		for (let trial = 0; trial < attemptCount; trial += 1) {
			checkSignal(signal, 'The checked correction')
			const recipeEntry = recipeEntries?.[trial]
			const fitted =
				recipeEntry !== undefined
					? await fit(mergedRows, base, round, signal, recipeEntry[1])
					: await fit(mergedRows, base, round, signal)
			checkSignal(signal, 'The checked correction')
			if (!isRecord(fitted) || !Object.hasOwn(fitted, 'model') || !isString(fitted.base)) {
				throw new InferError(
					`Round ${round} fit callback must return a CorrectionFit carrying model and base.`,
					{ code: 'ARGUMENT', context: { round } },
				)
			}
			if (fitted.base !== base) {
				throw new InferError(
					`Round ${round} refitted from base ${quoteFaultText(fitted.base)}, not pinned base ${quoteFaultText(base)}.`,
					{ code: 'BINDING', context: { round, expected: base, actual: fitted.base } },
				)
			}
			const keepPredictions = await keepPredict(fitted.model, round, signal)
			checkSignal(signal, 'The checked correction')
			if (!isArray(keepPredictions) || keepPredictions.length !== keepExpected.length) {
				throw new InferError(
					`Round ${round} keep predictions must return ${keepExpected.length} entries.`,
					{ code: 'ARGUMENT', context: { round, expected: keepExpected.length } },
				)
			}
			const flips = countFlips({
				expected: keepExpected,
				before: keepBaseline,
				after: keepPredictions,
			})
			const negativeSet = new Set<number>(flips.indexes.negative)
			const orderRandom = seededRandom((seed + round + trial * 997) >>> 0)
			const order = Array.from({ length: keepExpected.length }, (_, index) => ({
				index,
				key: orderRandom(),
			}))
				.toSorted((left, right) => left.key - right.key)
				.map((entry) => entry.index)
			const wager = order.reduce(
				(current, rowIndex) => advanceFlipWager(current, negativeSet.has(rowIndex), resolvedWager),
				FLIP_WAGER_START,
			)
			const score = await unseenScore(fitted.model, round, signal)
			checkSignal(signal, 'The checked correction')
			if (!isFiniteNumber(score)) {
				throw new InferError(`Round ${round} unseen score callback must return a finite number.`, {
					code: 'ARGUMENT',
					context: { round },
				})
			}
			const delta = score - activeScore
			const unseenPassed = unseenMargin === undefined ? score > activeScore : delta >= unseenMargin
			const reason: CorrectionReason | undefined = wager.rejected
				? 'wager'
				: keepLimit !== undefined && flips.negative > keepLimit
					? 'flips'
					: !unseenPassed
						? 'unseen'
						: undefined
			lastOutcome = {
				attempt: trial,
				flips,
				wager,
				score,
				delta,
				model: fitted.model,
				reason,
				...(recipeEntry === undefined ? {} : { entry: recipeEntry }),
			}
			if (reason === undefined) break
		}
		if (lastOutcome === undefined) {
			throw new InferError(`Round ${round} evaluated zero recipe attempts.`, {
				code: 'ARGUMENT',
				context: { round },
			})
		}
		const accepted = lastOutcome.reason === undefined
		steps.push({
			round: {
				round,
				accepted,
				...(lastOutcome.reason === undefined ? {} : { reason: lastOutcome.reason }),
				base,
				sampled: candidates.length,
				admitted: selectedRows.length,
				total: mergedRows.length,
				...(lastOutcome.entry !== undefined
					? { attempts: lastOutcome.attempt + 1, recipe: lastOutcome.entry[1] }
					: {}),
				flips: lastOutcome.flips,
				wager: lastOutcome.wager,
				score: lastOutcome.score,
				delta: lastOutcome.delta,
				model: lastOutcome.model,
			},
			added: selectedRows,
		})
	}
	const finalAccepted = steps.findLast((entry) => entry.round.accepted)
	const finalRows: readonly FinetuneRow[] = [
		...ownedAnchors,
		...steps.flatMap((entry) => (entry.round.accepted ? entry.added : [])),
	]
	return {
		model: finalAccepted?.round.model ?? initial,
		base,
		baseline: unseenBaseline,
		score: finalAccepted?.round.score ?? unseenBaseline,
		rows: finalRows,
		promotions: steps.filter((entry) => entry.round.accepted).length,
		rounds: steps.map((entry) => entry.round),
	}
}

/**
 * Validates and populates defaults for discriminated `FinetunerPreferenceOptions`.
 *
 * @param raw - Candidate `FinetunerOptions.preference` value
 * @returns Validated preference settings with default coefficients populated
 *
 * @example
 * ```ts
 * resolveFinetunerPreference({ loss: 'orpo' }) // { loss: 'orpo', weight: 0.1 }
 * ```
 */
export function resolveFinetunerPreference(
	raw: unknown,
): NonNullable<FinetunerSettings['preference']> {
	const resolved = resolveOptions(
		raw,
		{
			loss: requiredOption(isPreferenceLoss),
			weight: optionalOption((value): value is number => isFiniteNumber(value) && value > 0),
			beta: optionalOption((value): value is number => isFiniteNumber(value) && value > 0),
			margin: optionalOption((value): value is number => isFiniteNumber(value) && value >= 0),
		},
		{
			door: 'resolveFinetunerPreference',
			refuse: (fault) => {
				if (fault.key === 'loss' || (fault.path.length === 0 && fault.reason === 'record')) {
					return new InferError('The preference options must specify loss as "orpo" or "simpo".', {
						code: 'ARGUMENT',
					})
				}
				if (fault.key === 'weight') {
					return new InferError(
						`The ORPO preference weight ${renderNumber(fault.received)} must be a positive finite number.`,
						{ code: 'ARGUMENT', context: { weight: fault.received } },
					)
				}
				if (fault.key === 'beta') {
					return new InferError(
						`The SimPO preference beta ${renderNumber(fault.received)} must be a positive finite number.`,
						{ code: 'ARGUMENT', context: { beta: fault.received } },
					)
				}
				if (fault.key === 'margin') {
					return new InferError(
						`The SimPO preference margin ${renderNumber(fault.received)} must be a non-negative finite number.`,
						{ code: 'ARGUMENT', context: { margin: fault.received } },
					)
				}
				return new InferError(
					'The preference options accept only "loss" ("orpo" with optional "weight", or "simpo" with optional "beta" and "margin").',
					{ code: 'ARGUMENT' },
				)
			},
			check: (candidate) => {
				if (
					candidate.loss === 'orpo' &&
					(candidate.beta !== undefined || candidate.margin !== undefined)
				) {
					throw new InferError(
						'The ORPO preference options accept only "loss" and optional "weight".',
						{ code: 'ARGUMENT' },
					)
				}
				if (candidate.loss === 'simpo' && candidate.weight !== undefined) {
					throw new InferError(
						'The SimPO preference options accept only "loss", optional "beta", and optional "margin".',
						{ code: 'ARGUMENT' },
					)
				}
			},
		},
	)
	if (resolved.loss === 'orpo') {
		return { loss: 'orpo', weight: resolved.weight ?? PREFERENCE_WEIGHT }
	}
	return {
		loss: 'simpo',
		beta: resolved.beta ?? PREFERENCE_BETA,
		margin: resolved.margin ?? PREFERENCE_MARGIN,
	}
}

/**
 * Validates `RewriteReference` and resolves `RewriteRuleOptions` defaults using `resolveOptions`.
 *
 * @param reference - Canonical reference strings shared across rewrite checks
 * @param options - Optional rule subset, bounds, verification callback, and abort signal
 * @returns Normalized word metrics and validated options with defaults populated
 *
 * @example
 * ```ts
 * resolveRewriteOptions({ line: 'Loan approval holds.', source: 'Score 700.', cues: ['holds'], values: ['700'] }, { rules: ['opener'] }).rules // ['opener']
 * ```
 */
export function resolveRewriteOptions(
	reference: RewriteReference,
	options?: RewriteRuleOptions,
): RewriteSettings {
	if (
		!isRecord(reference) ||
		!isString(reference['line']) ||
		!isString(reference['source']) ||
		!isArray(reference['cues']) ||
		!reference['cues'].every(isString) ||
		!isArray(reference['values']) ||
		!reference['values'].every(isString)
	) {
		throw new InferError(
			'The rewrite reference must carry string line/source and string[] cues/values.',
			{ code: 'ARGUMENT' },
		)
	}
	const lineWords = extractNormalizedWords(reference.line).length
	if (lineWords === 0) {
		throw new InferError('The rewrite reference line must carry at least one word.', {
			code: 'ARGUMENT',
		})
	}
	const resolved = resolveOptions(
		options,
		{
			verify: optionalOption((value): value is NonNullable<RewriteRuleOptions['verify']> =>
				isFunction(value),
			),
			rules: defaultOption(
				(value): value is readonly RewriteRule[] => isArray(value) && value.every(isRewriteRule),
				REWRITE_RULES,
			),
			ratio: defaultOption(
				(value): value is number => isFiniteNumber(value) && value > 0,
				REWRITE_RATIO,
			),
			window: defaultOption(
				(value): value is number => isSafeInteger(value) && value >= 1,
				REWRITE_WINDOW,
			),
			hedges: defaultOption(
				(value): value is readonly string[] => isArray(value) && value.every(isString),
				REWRITE_HEDGES,
			),
			signal: optionalOption((value): value is AbortSignal => value instanceof AbortSignal),
		},
		{
			door: 'scanRewriteRules',
			refuse: (fault) => {
				if (fault.reason === 'record' && fault.path.length === 0) {
					return new InferError('The rewrite rule options must be a plain object.', {
						code: 'ARGUMENT',
					})
				}
				if (fault.reason === 'unknown') {
					return new InferError(
						`The rewrite rule option ${quoteFaultText(fault.key ?? '')} is not recognized.`,
						{ code: 'ARGUMENT', context: { key: fault.key } },
					)
				}
				if (fault.key === 'verify') {
					return new InferError('The rewrite verify option must be a callback function.', {
						code: 'ARGUMENT',
					})
				}
				if (fault.key === 'rules') {
					return new InferError('The rewrite rule list must carry valid RewriteRule names.', {
						code: 'ARGUMENT',
					})
				}
				if (fault.key === 'ratio') {
					return new InferError(
						'The rewrite length ratio bound must be a positive finite number.',
						{ code: 'ARGUMENT' },
					)
				}
				if (fault.key === 'window') {
					return new InferError('The rewrite copy window must be a positive integer.', {
						code: 'ARGUMENT',
					})
				}
				if (fault.key === 'hedges') {
					return new InferError('The rewrite hedge list must carry strings.', {
						code: 'ARGUMENT',
					})
				}
				return new InferError('The rewrite abort signal must be an AbortSignal instance.', {
					code: 'ARGUMENT',
				})
			},
			check: (candidate) => {
				const activeSet = new Set<RewriteRule>(candidate.rules)
				if ((activeSet.has('verify') || activeSet.has('ground')) && !isFunction(candidate.verify)) {
					throw new InferError(
						'The rewrite verify callback is required when "verify" or "ground" is active.',
						{ code: 'ARGUMENT' },
					)
				}
			},
		},
	)
	checkSignal(resolved.signal, 'The rewrite rule scan')
	return {
		words: lineWords,
		source: extractNormalizedWords(reference.source),
		rules: resolved.rules,
		ratio: resolved.ratio,
		window: resolved.window,
		hedges: resolved.hedges,
		...pickDefined({ verify: resolved.verify, signal: resolved.signal }),
	}
}

/**
 * Evaluates a candidate rewrite against deterministic structural rules and optional caller
 * read-back verification without throwing on failing text.
 *
 * @param text - Candidate rewrite text to scan
 * @param reference - Canonical line, source account, expected verdict cues, and formatted values
 * @param options - Rule subset, length ratio cap, copy window, hedges, verification callback, and abort signal
 * @returns Finding summary carrying pass status, ordered failed rules, word count, and length ratio
 *
 * @example
 * ```ts
 * const result = await scanRewriteRules('Loan approval holds.', { line: 'Loan approval holds.', source: 'Loan approval holds.', cues: ['holds'], values: [] }, { rules: ['opener', 'hedge', 'question', 'length'] })
 * result.passed // true
 * ```
 */
export async function scanRewriteRules(
	text: string,
	reference: RewriteReference,
	options?: RewriteRuleOptions,
): Promise<RewriteRuleResult> {
	if (!isString(text)) {
		throw new InferError('The rewrite candidate text must be a string.', { code: 'ARGUMENT' })
	}
	const {
		words: lineWords,
		source: sourceWords,
		rules: activeRules,
		ratio: maxRatio,
		window: copyWindow,
		hedges,
		verify: verifyCallback,
		signal,
	} = resolveRewriteOptions(reference, options)
	const activeSet = new Set<RewriteRule>(activeRules)
	const needsVerifier = activeSet.has('verify') || activeSet.has('ground')

	const textWords = extractNormalizedWords(text)
	const words = textWords.length
	const ratio = words / lineWords
	const verification =
		needsVerifier && verifyCallback !== undefined ? await verifyCallback(text, signal) : undefined
	checkSignal(signal, 'The rewrite rule scan')
	if (needsVerifier && !isRewriteVerification(verification)) {
		throw new InferError(
			'The rewrite verify callback must return a valid RewriteVerification object.',
			{ code: 'ARGUMENT' },
		)
	}

	const openingEnd = text.search(/[?!\n]|\.(?=\s|$)/u)
	const openingLower = (openingEnd >= 0 ? text.slice(0, openingEnd) : text).toLowerCase()
	const textLower = text.toLowerCase()

	const failed = REWRITE_RULES.filter((rule) => {
		if (!activeSet.has(rule)) return false
		switch (rule) {
			case 'verify':
				return verification?.passed !== true
			case 'ground':
				return (verification?.unexpected ?? 0) > 0
			case 'opener': {
				const nonEmptyCues = reference.cues.filter((cue) => cue.trim().length > 0)
				if (nonEmptyCues.length === 0) return false
				return !nonEmptyCues.some((cue) =>
					new RegExp(
						`(?<![\\p{L}\\p{N}])${escapeRegExp(cue.toLowerCase())}(?![\\p{L}\\p{N}])`,
						'u',
					).test(openingLower),
				)
			}
			case 'hedge':
				return hedges.some(
					(phrase) =>
						phrase.trim().length > 0 &&
						new RegExp(
							`(?<![\\p{L}\\p{N}])${escapeRegExp(phrase.toLowerCase())}(?![\\p{L}\\p{N}])`,
							'u',
						).test(textLower),
				)
			case 'question':
				return text.includes('?')
			case 'length':
				return words === 0 || ratio > maxRatio
			case 'repeat': {
				const allowedCounts = new Map<string, number>()
				for (const val of reference.values) {
					if (val.trim().length === 0) continue
					allowedCounts.set(val, (allowedCounts.get(val) ?? 0) + 1)
				}
				const claimed = new Uint8Array(text.length)
				for (const [val, maxCount] of [...allowedCounts.entries()].toSorted(
					([left], [right]) => right.length - left.length,
				)) {
					const pattern = new RegExp(
						`(?<![\\w]|\\d[.,])${escapeRegExp(val)}(?![\\w]|[.,]\\d)`,
						'gu',
					)
					const fresh = [...text.matchAll(pattern)].filter((match) => {
						const start = match.index
						const end = start + match[0].length
						return !claimed.subarray(start, end).some((flag) => flag !== 0)
					})
					if (fresh.length > maxCount) return true
					for (const match of fresh) {
						claimed.fill(1, match.index, match.index + match[0].length)
					}
				}
				return false
			}
			case 'copy': {
				if (copyWindow > textWords.length || copyWindow > sourceWords.length) return false
				const sourceWindows = new Set<string>(
					Array.from({ length: sourceWords.length - copyWindow + 1 }, (_, start) =>
						sourceWords.slice(start, start + copyWindow).join('\u0000'),
					),
				)
				for (let start = 0; start <= textWords.length - copyWindow; start += 1) {
					if (sourceWindows.has(textWords.slice(start, start + copyWindow).join('\u0000'))) {
						return true
					}
				}
				return false
			}
		}
	})
	return { passed: failed.length === 0, failed, words, ratio }
}

/**
 * Selects the shortest rule-passing rewrite candidate (word count, then character count, then index).
 *
 * @param texts - Candidate rewrites in generation order
 * @param reference - Canonical reference strings shared across candidates
 * @param options - Deterministic rule options and verification callback
 * @returns Selected candidate index/text (when any passed), passing count, and per-candidate findings
 *
 * @example
 * ```ts
 * const picked = await selectRewrite(['Perhaps holds.', 'Holds.'], { line: 'Holds.', source: 'Holds.', cues: ['holds'], values: [] }, { rules: ['opener', 'hedge'] })
 * picked.index // 1
 * ```
 */
export async function selectRewrite(
	texts: readonly string[],
	reference: RewriteReference,
	options?: RewriteRuleOptions,
): Promise<RewriteSelection> {
	if (!isArray(texts) || !texts.every(isString)) {
		throw new InferError('The rewrite candidates must be an array of strings.', {
			code: 'ARGUMENT',
		})
	}
	resolveRewriteOptions(reference, options)
	const results: RewriteRuleResult[] = []
	for (const candidate of texts) {
		results.push(await scanRewriteRules(candidate, reference, options))
	}
	const passing = results
		.map((result, index) => ({ result, index, text: texts[index] ?? '' }))
		.filter((item) => item.result.passed)
		.toSorted(
			(left, right) =>
				left.result.words - right.result.words ||
				left.text.length - right.text.length ||
				left.index - right.index,
		)
	const best = passing[0]
	return {
		...pickDefined({ index: best?.index, text: best?.text }),
		passed: passing.length,
		results,
	}
}

/**
 * Formats a shared context and two ordered candidate completions into one judge head input state.
 *
 * @param context - Non-empty source context
 * @param first - Non-empty candidate presented in slot one
 * @param second - Non-empty candidate presented in slot two
 * @returns Canonical judge prompt ending at `Preference:`
 *
 * @example
 * ```ts
 * renderPreferenceState('Loan', 'Clear.', 'Passes.')
 * ```
 */
export function renderPreferenceState(context: string, first: string, second: string): string {
	if (
		!isNonEmptyString(context) ||
		!isNonEmptyString(first) ||
		!isNonEmptyString(second) ||
		context.trim().length === 0 ||
		first.trim().length === 0 ||
		second.trim().length === 0
	) {
		throw new InferError('The preference context, first, and second texts must be non-empty.', {
			code: 'ARGUMENT',
		})
	}
	return `Context:\n${context}\n\nFirst:\n${first}\n\nSecond:\n${second}\n\nPreference:`
}

/**
 * Converts blind pairwise `PreferenceRow` judgments into order-balanced `TrainerRow` records
 * keeping both `(first, second)` and `(second, first)` inside one shared `group` fold.
 *
 * @param rows - Blind preference rows with local provenance and distinct candidates
 * @returns Two order-balanced `TrainerRow` entries per input row
 *
 * @example
 * ```ts
 * buildPreferenceRows([{ context: 'A', first: 'B', second: 'C', choice: 'first', group: 'g1', provenance }]).length // 2
 * ```
 */
export function buildPreferenceRows(rows: readonly PreferenceRow[]): readonly TrainerRow[] {
	if (!isArray(rows) || rows.length === 0) {
		throw new InferError('The preference rows must be a non-empty array.', { code: 'ARGUMENT' })
	}
	return rows.flatMap((row, index): readonly TrainerRow[] => {
		if (!isPreferenceRow(row)) {
			throw new InferError(
				`The preference row at index ${index} is malformed: pass non-empty context, distinct first/second, non-empty group, valid choice, and provenance.`,
				{ code: 'ARGUMENT', context: { row: index } },
			)
		}
		checkRowProvenance(row.provenance)
		return [
			{
				state: renderPreferenceState(row.context, row.first, row.second),
				label: row.choice,
				group: row.group,
			},
			{
				state: renderPreferenceState(row.context, row.second, row.first),
				label: row.choice === 'first' ? 'second' : 'first',
				group: row.group,
			},
		]
	})
}

/**
 * Summarizes order-averaged preference agreement, slot-swap flips, slot-1 lean, length affinity,
 * and best fixed-length baseline across paired forward and reverse judge readings.
 *
 * @param comparisons - Paired forward/reverse probabilities, reference choices, and word lengths
 * @returns Order consistency, position bias, and length bias summary
 *
 * @example
 * ```ts
 * computePreferenceBias([{ forward: 0.8, reverse: 0.2, choice: 'first', lengths: [10, 14] }]).agreement // 1
 * ```
 */
export function computePreferenceBias(
	comparisons: readonly PreferenceComparison[],
): PreferenceBiasResult {
	if (
		!isArray(comparisons) ||
		comparisons.length === 0 ||
		!comparisons.every(isPreferenceComparison)
	) {
		throw new InferError('The preference comparisons must be a non-empty array of valid records.', {
			code: 'ARGUMENT',
		})
	}
	const pairs = comparisons.length
	const stats = comparisons.reduce(
		(acc, item) => {
			const forwardPickFirst = item.forward >= 0.5
			const reversePickFirst = item.reverse < 0.5
			const flipped = forwardPickFirst !== reversePickFirst
			const avgFirst = 0.5 * (item.forward + (1 - item.reverse))
			const winner: PreferenceRow['choice'] = avgFirst >= 0.5 ? 'first' : 'second'
			const agreed = winner === item.choice
			const leanDelta = 0.5 * (item.forward + item.reverse) - 0.5
			const [lenFirst, lenSecond] = item.lengths
			const unequal = lenFirst !== lenSecond
			const pickedLonger =
				unequal &&
				((winner === 'first' && lenFirst > lenSecond) ||
					(winner === 'second' && lenSecond > lenFirst))
			const shorterHit = !unequal
				? 0.5
				: (item.choice === 'first' && lenFirst < lenSecond) ||
					  (item.choice === 'second' && lenSecond < lenFirst)
					? 1
					: 0
			const longerHit = !unequal
				? 0.5
				: (item.choice === 'first' && lenFirst > lenSecond) ||
					  (item.choice === 'second' && lenSecond > lenFirst)
					? 1
					: 0
			return {
				agreed: acc.agreed + (agreed ? 1 : 0),
				flips: acc.flips + (flipped ? 1 : 0),
				leanSum: acc.leanSum + leanDelta,
				unequal: acc.unequal + (unequal ? 1 : 0),
				longerPicks: acc.longerPicks + (pickedLonger ? 1 : 0),
				shorterHits: acc.shorterHits + shorterHit,
				longerHits: acc.longerHits + longerHit,
			}
		},
		{
			agreed: 0,
			flips: 0,
			leanSum: 0,
			unequal: 0,
			longerPicks: 0,
			shorterHits: 0,
			longerHits: 0,
		},
	)
	return {
		pairs,
		agreement: stats.agreed / pairs,
		flips: stats.flips,
		rate: stats.flips / pairs,
		lean: stats.leanSum / pairs,
		longer: stats.unequal === 0 ? 0 : stats.longerPicks / stats.unequal,
		baseline: Math.max(stats.shorterHits, stats.longerHits) / pairs,
	}
}

/**
 * Computes exact ORPO or SimPO pairwise loss, margin, and analytical backward multipliers
 * `(chosen, rejected)` from current per-token mean negative log-likelihoods.
 *
 * @param chosenLoss - Mean token cross-entropy NLL (`>= 0`) of the preferred completion
 * @param rejectedLoss - Mean token cross-entropy NLL (`>= 0`) of the dispreferred completion
 * @param options - Preference objective configuration (`'orpo'` default with `PREFERENCE_WEIGHT`)
 * @returns Signed gradient multipliers (`chosen >= 0`, `rejected <= 0`), objective loss, and margin
 *
 * @example
 * ```ts
 * computePreferenceScale(1.2, 1.5, { loss: 'simpo', beta: 2, margin: 0.5 }).rejected < 0 // true
 * ```
 */
export function computePreferenceScale(
	chosenLoss: number,
	rejectedLoss: number,
	options?: FinetunerOptions['preference'],
): PreferenceScale {
	if (!isFiniteNumber(chosenLoss) || chosenLoss < 0) {
		throw new InferError(
			`The chosen preference loss ${renderNumber(chosenLoss)} must be a non-negative finite number.`,
			{ code: 'ARGUMENT', context: { chosenLoss } },
		)
	}
	if (!isFiniteNumber(rejectedLoss) || rejectedLoss < 0) {
		throw new InferError(
			`The rejected preference loss ${renderNumber(rejectedLoss)} must be a non-negative finite number.`,
			{ code: 'ARGUMENT', context: { rejectedLoss } },
		)
	}
	const resolved = resolveFinetunerPreference(
		options ?? { loss: 'orpo', weight: PREFERENCE_WEIGHT },
	)
	if (resolved.loss === 'orpo') {
		const lw = Math.max(PREFERENCE_FLOOR, chosenLoss)
		const ll = Math.max(PREFERENCE_FLOOR, rejectedLoss)
		const oneMinusPw = -Math.expm1(-lw)
		const oneMinusPl = -Math.expm1(-ll)
		const delta = -lw - Math.log(oneMinusPw) - (-ll - Math.log(oneMinusPl))
		const q = delta >= 0 ? Math.exp(-delta) / (1 + Math.exp(-delta)) : 1 / (1 + Math.exp(delta))
		const logSig = delta >= 0 ? -Math.log1p(Math.exp(-delta)) : delta - Math.log1p(Math.exp(delta))
		const chosen = 1 + (resolved.weight * q) / oneMinusPw
		const rawRejected = -(resolved.weight * q) / oneMinusPl
		const rejected = rawRejected === 0 ? 0 : rawRejected
		const loss = chosenLoss - resolved.weight * logSig
		return { chosen, rejected, loss, margin: delta }
	}
	const z = resolved.beta * (rejectedLoss - chosenLoss) - resolved.margin
	const q = z >= 0 ? Math.exp(-z) / (1 + Math.exp(-z)) : 1 / (1 + Math.exp(z))
	const logSig = z >= 0 ? -Math.log1p(Math.exp(-z)) : z - Math.log1p(Math.exp(z))
	const scale = resolved.beta * q
	return {
		chosen: scale === 0 ? 0 : scale,
		rejected: scale === 0 ? 0 : -scale,
		loss: -logSig,
		margin: z,
	}
}

/**
 * Extracts distinct lowercased unigram and bigram tokens with numeric literals replaced by
 * `SHORTCUT_NUMBER_TOKEN`.
 *
 * @param text - Passage text to tokenize without numeric magnitude cues
 * @returns Ordered distinct unigrams and adjacent bigrams
 *
 * @example
 * ```ts
 * extractShortcutFeatures('Draft holds 11.2 m.') // ['draft', 'draft holds', 'holds', 'holds <NUM>', '<NUM>', '<NUM> m', 'm']
 * ```
 */
export function extractShortcutFeatures(text: string): readonly string[] {
	if (!isString(text)) {
		throw new InferError('The shortcut feature text must be a string.', { code: 'ARGUMENT' })
	}
	const tokens: string[] = []
	for (const match of text
		.toLowerCase()
		.matchAll(/([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)|([a-z_]+)/gu)) {
		if (match[1] !== undefined) {
			tokens.push(SHORTCUT_NUMBER_TOKEN)
		} else if (match[2] !== undefined) {
			tokens.push(match[2])
		}
	}
	const features = new Set<string>()
	for (let index = 0; index < tokens.length; index += 1) {
		const token = tokens[index]
		if (token === undefined) continue
		features.add(token)
		const next = tokens[index + 1]
		if (next !== undefined) {
			features.add(`${token} ${next}`)
		}
	}
	return [...features]
}

/**
 * Resolves lexical shortcut classifier hyperparameters into complete defaults.
 *
 * @param options - Optional step, rate, penalty, ceiling, and top feature count overrides
 * @returns Resolved `ShortcutSettings`
 *
 * @example
 * ```ts
 * resolveShortcutOptions({ ceiling: 0.6 }).ceiling // 0.6
 * ```
 */
export function resolveShortcutOptions(options?: ShortcutOptions): ShortcutSettings {
	if (options !== undefined && !isRecord(options)) {
		throw new InferError('The shortcut options must be an object.', { code: 'ARGUMENT' })
	}
	return resolveOptions(
		options ?? {},
		{
			steps: defaultOption(
				(value): value is number => isSafeInteger(value) && value >= 1,
				SHORTCUT_STEPS,
			),
			rate: defaultOption(
				(value): value is number => isFiniteNumber(value) && value > 0,
				SHORTCUT_RATE,
			),
			penalty: defaultOption(
				(value): value is number => isFiniteNumber(value) && value >= 0,
				SHORTCUT_PENALTY,
			),
			ceiling: defaultOption(
				(value): value is number => isFiniteNumber(value) && value >= 0 && value <= 1,
				SHORTCUT_CEILING,
			),
			top: defaultOption(
				(value): value is number => isSafeInteger(value) && value >= 0,
				SHORTCUT_TOP,
			),
		},
		{
			door: 'resolveShortcutOptions',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'resolveShortcutOptions')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
		},
	)
}

/**
 * Fits a deterministic L2-regularized number-blind logistic classifier on `training`, scores every
 * split in `splits`, and checks whether split accuracies stay within `settings.ceiling`.
 *
 * @param training - Non-empty labelled number-blind training examples
 * @param splits - Held-out splits keyed by split name
 * @param options - Optional optimization and gate thresholds
 * @returns Accuracy summaries, gate status, and top positive/negative feature tokens
 *
 * @example
 * ```ts
 * const trainRows = [{ text: 'a x', positive: true }, { text: 'a y', positive: false }]
 * const report = computeShortcutAudit(trainRows, { eval: [{ text: 'a x', positive: false }] }, { ceiling: 0.65 })
 * report.passed // true
 * ```
 */
export function computeShortcutAudit(
	training: readonly ShortcutRow[],
	splits: Readonly<Record<string, readonly ShortcutRow[]>>,
	options?: ShortcutOptions,
): ShortcutResult {
	if (!isArray(training) || training.length === 0 || !training.every(isShortcutRow)) {
		throw new InferError(
			'The shortcut training examples must be a non-empty array of ShortcutRow records.',
			{ code: 'ARGUMENT' },
		)
	}
	if (!isRecord(splits)) {
		throw new InferError('The shortcut evaluation splits must be a plain record.', {
			code: 'ARGUMENT',
		})
	}
	const splitEntries = Object.entries(splits)
	for (const [name, rows] of splitEntries) {
		if (
			!isString(name) ||
			name.trim().length === 0 ||
			!isArray(rows) ||
			!rows.every(isShortcutRow)
		) {
			throw new InferError(
				`Shortcut split "${name}" must hold an array of valid ShortcutRow records.`,
				{
					code: 'ARGUMENT',
					context: { split: name },
				},
			)
		}
	}
	const settings = resolveShortcutOptions(options)
	const vocabSet = new Set<string>()
	const trainFeatures = training.map((row) => {
		const extracted = extractShortcutFeatures(row.text)
		for (const token of extracted) vocabSet.add(token)
		return extracted
	})
	const vocabulary = [...vocabSet].sort()
	const featureIndex = new Map<string, number>(vocabulary.map((token, index) => [token, index]))
	const encoded = training.map((row, rowIndex) => {
		const tokens = trainFeatures[rowIndex] ?? []
		const indices: number[] = []
		for (const token of tokens) {
			const index = featureIndex.get(token)
			if (index !== undefined) indices.push(index)
		}
		return { indices, label: row.positive ? 1 : 0 }
	})
	const weights = new Float64Array(vocabulary.length)
	const grad = new Float64Array(vocabulary.length)
	const biasState = { value: 0 }
	const rowCount = encoded.length
	for (let step = 0; step < settings.steps; step += 1) {
		grad.fill(0)
		const biasGradState = { value: 0 }
		for (const example of encoded) {
			const logitState = { sum: biasState.value }
			for (const index of example.indices) {
				logitState.sum += weights[index] ?? 0
			}
			const clamped = Math.max(-30, Math.min(30, logitState.sum))
			const probability = 1 / (1 + Math.exp(-clamped))
			const error = probability - example.label
			biasGradState.value += error
			for (const index of example.indices) {
				grad[index] = (grad[index] ?? 0) + error
			}
		}
		biasState.value -= settings.rate * (biasGradState.value / rowCount)
		for (let index = 0; index < vocabulary.length; index += 1) {
			const weight = weights[index] ?? 0
			const gradient = (grad[index] ?? 0) / rowCount + settings.penalty * weight
			weights[index] = weight - settings.rate * gradient
		}
	}
	if (!Number.isFinite(biasState.value) || !weights.every(Number.isFinite)) {
		throw new InferError('The shortcut classifier diverged; lower the rate.', {
			code: 'ARGUMENT',
			context: { rate: settings.rate },
		})
	}
	const passState = { passed: true }
	const scoredSplits: Readonly<Record<string, ShortcutSplit>> = Object.fromEntries(
		splitEntries.map(([name, rows]): readonly [string, ShortcutSplit] => {
			const counts = { positive: 0, negative: 0, correct: 0 }
			const groupCounts = new Map<string, { total: number; correct: number }>()
			for (const row of rows) {
				const logitState = { sum: biasState.value }
				for (const token of extractShortcutFeatures(row.text)) {
					const index = featureIndex.get(token)
					if (index !== undefined) logitState.sum += weights[index] ?? 0
				}
				const predicted = logitState.sum >= 0
				if (row.positive) counts.positive += 1
				else counts.negative += 1
				const hit = predicted === row.positive
				if (hit) counts.correct += 1
				if (row.group !== undefined) {
					const entry = groupCounts.get(row.group) ?? { total: 0, correct: 0 }
					entry.total += 1
					if (hit) entry.correct += 1
					groupCounts.set(row.group, entry)
				}
			}
			const accuracy = rows.length === 0 ? 0 : counts.correct / rows.length
			const groups = Object.fromEntries(
				[...groupCounts.entries()]
					.sort(([left], [right]) => (left < right ? -1 : left > right ? 1 : 0))
					.map(([groupName, stats]) => [groupName, stats.correct / stats.total]),
			)
			if (rows.length > 0 && accuracy > settings.ceiling) {
				passState.passed = false
			}
			return [
				name,
				{
					count: rows.length,
					positive: counts.positive,
					negative: counts.negative,
					accuracy,
					groups,
				},
			]
		}),
	)
	const weighted: readonly ShortcutFeature[] = vocabulary.map((token, index) => ({
		token,
		weight: weights[index] ?? 0,
	}))
	const positive = [...weighted]
		.sort((left, right) =>
			right.weight !== left.weight
				? right.weight - left.weight
				: left.token < right.token
					? -1
					: left.token > right.token
						? 1
						: 0,
		)
		.slice(0, settings.top)
	const negative = [...weighted]
		.sort((left, right) =>
			left.weight !== right.weight
				? left.weight - right.weight
				: left.token < right.token
					? -1
					: left.token > right.token
						? 1
						: 0,
		)
		.slice(0, settings.top)
	return {
		count: training.length,
		vocabulary: vocabulary.length,
		settings,
		splits: scoredSplits,
		passed: passState.passed,
		positive,
		negative,
	}
}

/**
 * Formats a think-trace fine-tuning completion closing the think trace with `THINK_CLOSE` ahead of
 * `answer` without emitting duplicate or nested think delimiters.
 *
 * @param input - Reasoning trace lines or text, answer text, open-tag toggle, and separator
 * @returns Formatted completion text closing reasoning ahead of `answer`
 *
 * @example
 * ```ts
 * renderThinkCompletion({ trace: ['conflict: none'], answer: '{"abstain":false}' })
 * // 'conflict: none\n</think>\n{"abstain":false}'
 * ```
 */
export function renderThinkCompletion(input: ThinkCompletionInput): string {
	const resolved = resolveOptions(
		input,
		{
			trace: requiredOption(
				(value): value is string | readonly string[] =>
					(isString(value) && value.trim().length > 0) ||
					(isArray(value) &&
						value.length > 0 &&
						value.every((line) => isString(line) && line.trim().length > 0)),
			),
			answer: requiredOption(
				(value): value is string => isString(value) && value.trim().length > 0,
			),
			open: defaultOption(isBoolean, false),
			separator: defaultOption(
				(value): value is string => isString(value) && value.length > 0,
				'\n',
			),
		},
		{
			door: 'renderThinkCompletion',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'renderThinkCompletion')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
		},
	)
	const traceText = isString(resolved.trace)
		? resolved.trace.trim()
		: resolved.trace.map((line) => line.trim()).join(resolved.separator)
	const answerText = resolved.answer.trim()
	if (
		traceText.includes(THINK_OPEN) ||
		traceText.includes(THINK_CLOSE) ||
		answerText.includes(THINK_OPEN) ||
		answerText.includes(THINK_CLOSE)
	) {
		throw new InferError(
			'The think trace and answer must not contain embedded <think> or </think> delimiters.',
			{ code: 'ARGUMENT' },
		)
	}
	return `${resolved.open ? `${THINK_OPEN}\n` : ''}${traceText}\n${THINK_CLOSE}\n${answerText}`
}

/**
 * Compares two finite numeric arrays as unordered multisets within `tolerance`.
 *
 * @param actual - Extracted finite numbers
 * @param expected - Ground-truth or source finite numbers
 * @param tolerance - Maximum absolute difference admitted per paired element (`>= 0`)
 * @returns True when lengths match and every expected number pairs one-to-one with a distinct actual number
 *
 * @example
 * ```ts
 * matchesNumberMultiset([138, 11.2], [11.2, 138]) // true
 * ```
 */
export function matchesNumberMultiset(
	actual: readonly number[],
	expected: readonly number[],
	tolerance = GROUNDED_TOLERANCE,
): boolean {
	if (!isArray(actual) || !actual.every(isFiniteNumber)) {
		throw new InferError('The actual numbers must be an array of finite numbers.', {
			code: 'ARGUMENT',
		})
	}
	if (!isArray(expected) || !expected.every(isFiniteNumber)) {
		throw new InferError('The expected numbers must be an array of finite numbers.', {
			code: 'ARGUMENT',
		})
	}
	if (!isFiniteNumber(tolerance) || tolerance < 0) {
		throw new InferError(`The numeric tolerance ${renderNumber(tolerance)} must be non-negative.`, {
			code: 'ARGUMENT',
			context: { tolerance },
		})
	}
	if (actual.length !== expected.length) return false
	const sortedActual = actual.toSorted((left, right) => left - right)
	const sortedExpected = expected.toSorted((left, right) => left - right)
	for (let index = 0; index < sortedActual.length; index += 1) {
		const actualValue = sortedActual[index]
		const expectedValue = sortedExpected[index]
		if (
			actualValue === undefined ||
			expectedValue === undefined ||
			Math.abs(actualValue - expectedValue) > tolerance
		) {
			return false
		}
	}
	return true
}

/**
 * Verifies unlabeled numeric grounding and `flag: true => null` consistency across `fields` of a
 * candidate record against numeric literals present in `source`.
 *
 * @param input - Candidate record, grounded source literals, checked field keys, and optional flag/tolerance
 * @returns Grounding status, abstention state, and ordered fault list
 *
 * @example
 * ```ts
 * scanGroundedRecord({ candidate: { abstain: false, draft: 11.2 }, source: [11.2], fields: ['draft'] }).valid // true
 * ```
 */
export function scanGroundedRecord(input: GroundedRecordInput): GroundedRecordResult {
	const resolved = resolveOptions(
		input,
		{
			candidate: requiredOption(isRecord),
			source: requiredOption(
				(value): value is readonly number[] => isArray(value) && value.every(isFiniteNumber),
			),
			fields: requiredOption(
				(value): value is readonly string[] =>
					isArray(value) && value.every((field) => isString(field) && field.trim().length > 0),
			),
			flag: defaultOption(
				(value): value is string => isString(value) && value.trim().length > 0,
				GROUNDED_RECORD_FLAG,
			),
			tolerance: defaultOption(
				(value): value is number => isFiniteNumber(value) && value >= 0,
				GROUNDED_TOLERANCE,
			),
			counted: defaultOption(isBoolean, false),
		},
		{
			door: 'scanGroundedRecord',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'scanGroundedRecord')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
		},
	)
	const { candidate, source, fields, flag, tolerance, counted } = resolved
	const abstained = Object.hasOwn(candidate, flag) && candidate[flag] === true
	const used = counted ? new Array<boolean>(source.length).fill(false) : undefined
	const faults: GroundedRecordFault[] = []
	for (const field of fields) {
		const raw = Object.hasOwn(candidate, field) ? candidate[field] : undefined
		if (abstained) {
			if (raw !== null) {
				faults.push({
					field,
					reason: 'nonnull',
					...pickDefined({ value: isFiniteNumber(raw) ? raw : undefined }),
				})
			}
			continue
		}
		if (typeof raw === 'number') {
			if (!Number.isFinite(raw)) {
				faults.push({ field, reason: 'nonfinite' })
			} else if (used === undefined) {
				if (!source.some((entry) => Math.abs(entry - raw) <= tolerance)) {
					faults.push({ field, reason: 'ungrounded', value: raw })
				}
			} else {
				const best = { index: -1, distance: Number.POSITIVE_INFINITY }
				for (let index = 0; index < source.length; index += 1) {
					if (used[index] === true) continue
					const entry = source[index]
					if (entry === undefined) continue
					const distance = Math.abs(entry - raw)
					if (distance <= tolerance && distance < best.distance) {
						best.distance = distance
						best.index = index
					}
				}
				if (best.index >= 0) {
					used[best.index] = true
				} else {
					faults.push({ field, reason: 'ungrounded', value: raw })
				}
			}
			continue
		}
		faults.push({ field, reason: 'nonfinite' })
	}
	return {
		valid: faults.length === 0,
		abstained,
		faults,
	}
}

/**
 * Admits local-provenance fine-tuning rows while verifying zero cross-split exact or n-gram
 * leakage and running the optional number-blind lexical shortcut gate.
 *
 * @param input - Provenance-paired rows, training texts, held-out splits, and optional shortcut corpus
 * @returns Owned rows, provenance totals, split overlap matrix, optional shortcut result, and `clean` status
 *
 * @example
 * ```ts
 * const admitted = admitCorpus({ rows: [], texts: ['Harbor log reads 11.2 m.'], splits: [{ name: 'seen', texts: ['Berth note reads 9.4 m.'] }] })
 * admitted.clean // true
 * ```
 */
export function admitCorpus(input: CorpusInput): CorpusResult {
	const resolved = resolveOptions(
		input,
		{
			rows: requiredOption((value): value is readonly ProvenanceRow[] => isArray(value)),
			texts: requiredOption(
				(value): value is readonly string[] => isArray(value) && value.every(isString),
			),
			splits: requiredOption(
				(value): value is readonly CorpusSplit[] =>
					isArray(value) && value.length > 0 && value.every(isCorpusSplit),
			),
			examples: optionalOption(
				(value): value is readonly ShortcutRow[] =>
					isArray(value) && value.length > 0 && value.every(isShortcutRow),
			),
			windows: defaultOption(
				(value): value is readonly number[] =>
					isArray(value) &&
					value.length > 0 &&
					value.every((window) => isSafeInteger(window) && matchesCount(window, 1)),
				CORPUS_WINDOWS,
			),
			shortcut: optionalOption(isShortcutOptions),
			ledger: optionalOption(
				(value): value is readonly ProvenanceEntry[] | string => isString(value) || isArray(value),
			),
		},
		{
			door: 'admitCorpus',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'admitCorpus')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				if (
					candidate.examples === undefined &&
					(candidate.shortcut !== undefined ||
						candidate.splits.some((split) => split.examples !== undefined))
				) {
					throw new InferError('Shortcut options and split examples require training examples.', {
						code: 'ARGUMENT',
					})
				}
				if (
					candidate.examples !== undefined &&
					candidate.splits.some(
						(split) => split.examples === undefined || split.examples.length === 0,
					)
				) {
					throw new InferError(
						'Every corpus split requires non-empty shortcut examples when training examples are supplied.',
						{ code: 'ARGUMENT' },
					)
				}
			},
		},
	)
	const splitNames = new Set(resolved.splits.map((split) => split.name))
	if (splitNames.size !== resolved.splits.length) {
		throw new InferError('Corpus split names must be distinct.', { code: 'ARGUMENT' })
	}
	const provenance = admitProvenanceRows(resolved.rows, resolved.ledger)
	const trainNormalized = new Set(
		resolved.texts.map((text) => extractNormalizedWords(text).join(' ')),
	)
	const overlaps: readonly CorpusOverlap[] = resolved.splits.map((split) => {
		const exact = split.texts.filter((text) =>
			trainNormalized.has(extractNormalizedWords(text).join(' ')),
		).length
		const windows = Object.fromEntries(
			resolved.windows.map((window) => [
				window,
				scanSealedOverlap(split.texts, resolved.texts, window).matches.length,
			]),
		)
		return {
			split: split.name,
			exact,
			windows,
		}
	})
	const shortcutResult =
		resolved.examples === undefined
			? undefined
			: computeShortcutAudit(
					resolved.examples,
					Object.fromEntries(resolved.splits.map((split) => [split.name, split.examples ?? []])),
					resolved.shortcut,
				)
	const clean =
		overlaps.every(
			(entry) =>
				entry.exact === 0 && Object.values(entry.windows).every((colliding) => colliding === 0),
		) &&
		(shortcutResult === undefined || shortcutResult.passed)
	return {
		rows: provenance.rows,
		provenance,
		overlaps,
		...pickDefined({ shortcut: shortcutResult }),
		clean,
	}
}

/**
 * Trains a deterministic byte-level BPE vocabulary over input texts and formats a Hugging Face
 * `tokenizer.json` string using the `smollm` pre-tokenizer.
 *
 * @remarks
 * Starts the vocabulary with all 256 GPT-2 byte-table entries, splits each text with
 * `TOKENIZER_PATTERNS.smollm` in order, merges the most frequent adjacent pair greedily with
 * lexicographical tie-breaking (preferring counts of at least 2 and continuing with count 1 when
 * needed to reach `vocabulary`), and appends `specials` as special `added_tokens`. Thrown with the
 * `ARGUMENT` code when options are invalid, `specials` holds duplicates or byte-table collisions,
 * `vocabulary` is smaller than `256 + specials.length`, or the texts lack enough mergeable pairs.
 *
 * @param options - Training texts, target vocabulary size, and optional special token texts
 * @returns The serialized `tokenizer.json` string
 *
 * @example
 * ```ts
 * const json = buildTokenizerJSON({ texts: ['hello hello world'], vocabulary: 260, specials: ['<|eos|>'] })
 * JSON.parse(json).model.type // 'BPE'
 * ```
 */
export function buildTokenizerJSON(options: TokenizerJSONOptions): string {
	const byteTable = buildByteTable()
	const byteSet = new Set(byteTable)
	const resolved = resolveOptions(
		options,
		{
			texts: requiredOption(
				(value): value is readonly string[] => isArray(value) && value.every(isString),
			),
			vocabulary: requiredOption((value): value is number => isSafeInteger(value) && value >= 256),
			specials: defaultOption(
				(value): value is readonly string[] => isArray(value) && value.every(isNonEmptyString),
				[],
			),
		},
		{
			door: 'buildTokenizerJSON',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'buildTokenizerJSON')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				const specialSet = new Set(candidate.specials)
				if (specialSet.size !== candidate.specials.length) {
					throw new InferError('The tokenizer special tokens must be distinct.', {
						code: 'ARGUMENT',
						context: { field: 'specials' },
					})
				}
				const colliding = candidate.specials.find((token) => byteSet.has(token))
				if (colliding !== undefined) {
					throw new InferError(
						`The special token ${quoteFaultText(colliding)} collides with a byte-level base token.`,
						{ code: 'ARGUMENT', context: { field: 'specials', token: colliding } },
					)
				}
				const minimum = byteTable.length + candidate.specials.length
				if (candidate.vocabulary < minimum) {
					throw new InferError(
						`The tokenizer vocabulary size (${candidate.vocabulary}) must be at least ${minimum}.`,
						{
							code: 'ARGUMENT',
							context: { field: 'vocabulary', vocabulary: candidate.vocabulary, minimum },
						},
					)
				}
			},
		},
	)
	const specialSet = new Set(resolved.specials)
	const [digitPattern, bytePattern] = TOKENIZER_PATTERNS.smollm
	const pieceCounts = new Map<string, number>()
	for (const text of resolved.texts) {
		const digitChunks = digitPattern === undefined ? [text] : splitPieces(text, digitPattern)
		for (const chunk of digitChunks) {
			const leafPieces = bytePattern === undefined ? [chunk] : splitPieces(chunk, bytePattern)
			for (const piece of leafPieces) {
				if (piece.length === 0) continue
				pieceCounts.set(piece, (pieceCounts.get(piece) ?? 0) + 1)
			}
		}
	}
	const wordEntries = Array.from(pieceCounts).flatMap(([piece, count]) => {
		const bytes = UTF8_ENCODER.encode(piece)
		if (bytes.length < 2) return []
		const symbols = Array.from(bytes, (byte) => byteTable[byte] ?? '')
		return [{ symbols, count }]
	})
	const wordSymbols: Array<readonly string[]> = wordEntries.map((entry) => entry.symbols)
	const wordCounts: readonly number[] = wordEntries.map((entry) => entry.count)
	const pairCounts = new Map<string, number>()
	const pairWords = new Map<string, Set<number>>()
	for (let wordIndex = 0; wordIndex < wordSymbols.length; wordIndex += 1) {
		const symbols = wordSymbols[wordIndex]
		const count = wordCounts[wordIndex]
		if (symbols === undefined || count === undefined) continue
		for (let symIndex = 0; symIndex < symbols.length - 1; symIndex += 1) {
			const left = symbols[symIndex]
			const right = symbols[symIndex + 1]
			if (left === undefined || right === undefined) continue
			const key = `${left} ${right}`
			pairCounts.set(key, (pairCounts.get(key) ?? 0) + count)
			const bucket = pairWords.get(key)
			if (bucket !== undefined) {
				bucket.add(wordIndex)
			} else {
				pairWords.set(key, new Set([wordIndex]))
			}
		}
	}
	const vocab = new Map<string, number>(byteTable.map((token, id) => [token, id]))
	const merges: string[] = []
	const targetMerges = resolved.vocabulary - byteTable.length - resolved.specials.length
	for (let mergeIndex = 0; mergeIndex < targetMerges; mergeIndex += 1) {
		const entries = Array.from(pairCounts)
		let bestKey: string | undefined = undefined
		let bestCount = 0
		for (let entryIndex = 0; entryIndex < entries.length; entryIndex += 1) {
			const entry = entries[entryIndex]
			if (entry === undefined) continue
			const [key, count] = entry
			if (count < 1) continue
			const space = key.indexOf(' ')
			if (space === -1) continue
			const merged = `${key.slice(0, space)}${key.slice(space + 1)}`
			if (vocab.has(merged) || specialSet.has(merged)) continue
			if (count > bestCount || (count === bestCount && bestKey !== undefined && key < bestKey)) {
				bestKey = key
				bestCount = count
			}
		}
		if (bestKey === undefined) {
			throw new InferError(
				`The texts produced only ${mergeIndex} BPE merges, fewer than the ${targetMerges} needed for vocabulary size ${resolved.vocabulary}.`,
				{
					code: 'ARGUMENT',
					context: { merges: mergeIndex, required: targetMerges, vocabulary: resolved.vocabulary },
				},
			)
		}
		const splitAt = bestKey.indexOf(' ')
		const bestLeft = bestKey.slice(0, splitAt)
		const bestRight = bestKey.slice(splitAt + 1)
		const mergedSymbol = `${bestLeft}${bestRight}`
		vocab.set(mergedSymbol, byteTable.length + mergeIndex)
		merges.push(bestKey)
		const affected = Array.from(pairWords.get(bestKey) ?? [])
		for (let affectedIndex = 0; affectedIndex < affected.length; affectedIndex += 1) {
			const wordIndex = affected[affectedIndex]
			if (wordIndex === undefined) continue
			const symbols = wordSymbols[wordIndex]
			const count = wordCounts[wordIndex]
			if (symbols === undefined || count === undefined) continue
			for (let symIndex = 0; symIndex < symbols.length - 1; symIndex += 1) {
				const left = symbols[symIndex]
				const right = symbols[symIndex + 1]
				if (left === undefined || right === undefined) continue
				const oldKey = `${left} ${right}`
				const nextTotal = (pairCounts.get(oldKey) ?? 0) - count
				if (nextTotal > 0) {
					pairCounts.set(oldKey, nextTotal)
				} else {
					pairCounts.delete(oldKey)
				}
				const bucket = pairWords.get(oldKey)
				if (bucket !== undefined) {
					bucket.delete(wordIndex)
					if (bucket.size === 0) pairWords.delete(oldKey)
				}
			}
			const nextSymbols: string[] = []
			let pending: string | undefined = undefined
			for (let symIndex = 0; symIndex < symbols.length; symIndex += 1) {
				const current = symbols[symIndex]
				if (current === undefined) continue
				if (pending !== undefined) {
					if (pending === bestLeft && current === bestRight) {
						nextSymbols.push(mergedSymbol)
						pending = undefined
					} else {
						nextSymbols.push(pending)
						pending = current
					}
				} else {
					pending = current
				}
			}
			if (pending !== undefined) nextSymbols.push(pending)
			wordSymbols[wordIndex] = nextSymbols
			for (let symIndex = 0; symIndex < nextSymbols.length - 1; symIndex += 1) {
				const left = nextSymbols[symIndex]
				const right = nextSymbols[symIndex + 1]
				if (left === undefined || right === undefined) continue
				const newKey = `${left} ${right}`
				pairCounts.set(newKey, (pairCounts.get(newKey) ?? 0) + count)
				const bucket = pairWords.get(newKey)
				if (bucket !== undefined) {
					bucket.add(wordIndex)
				} else {
					pairWords.set(newKey, new Set([wordIndex]))
				}
			}
		}
	}
	const specialStart = byteTable.length + targetMerges
	const addedTokens = resolved.specials.map((content, offset) => ({
		id: specialStart + offset,
		content,
		single_word: false,
		lstrip: false,
		rstrip: false,
		normalized: false,
		special: true,
	}))
	return JSON.stringify({
		version: '1.0',
		truncation: null,
		padding: null,
		added_tokens: addedTokens,
		normalizer: null,
		pre_tokenizer: {
			type: 'Sequence',
			pretokenizers: [
				{ type: 'Digits', individual_digits: true },
				{ type: 'ByteLevel', add_prefix_space: false, use_regex: true },
			],
		},
		post_processor: null,
		decoder: {
			type: 'ByteLevel',
			add_prefix_space: false,
			trim_offsets: true,
			use_regex: true,
		},
		model: {
			type: 'BPE',
			vocab: Object.fromEntries(vocab),
			merges,
		},
	})
}

/**
 * Builds a deterministic GGUF v3 `F32` base file for a tied `llama` architecture with unit
 * normalization weights and Box-Muller Gaussian `N(0, deviation)` weight noise.
 *
 * @remarks
 * Refuses non-`llama` architectures, architectures carrying `delta` or `moe`, invalid numeric
 * geometry, non-positive `context` or `deviation`, invalid `seed`, non-Map `metadata`, or
 * `metadata` overriding `general.alignment` away from `GGUF_ALIGNMENT` with the `ARGUMENT` code.
 *
 * @param options - Architecture, context length, optional extra metadata, seed, and optional
 * weight standard deviation
 * @returns The serialized GGUF v3 file bytes
 *
 * @example
 * ```ts
 * const bytes = buildInitialGGUF({ architecture, context: 1024, seed: 1 })
 * readGGUFHeader(bytes).tensors.some((tensor) => tensor.name === 'output.weight') // false
 * ```
 */
export function buildInitialGGUF(options: InitialGGUFOptions): Uint8Array<ArrayBuffer> {
	const resolved = resolveOptions(
		options,
		{
			architecture: requiredOption((value): value is Architecture => {
				if (!isRecord(value)) return false
				if (value['family'] !== 'llama') return false
				if (value['delta'] !== undefined || value['moe'] !== undefined) return false
				const dimension = value['dimension']
				const layers = value['layers']
				const queries = value['queries']
				const groups = value['groups']
				const width = value['width']
				const head = value['head']
				const rotary = value['rotary']
				const vocabulary = value['vocabulary']
				const theta = value['theta']
				const epsilon = value['epsilon']
				if (
					!isSafeInteger(dimension) ||
					dimension <= 0 ||
					!isSafeInteger(layers) ||
					layers <= 0 ||
					!isSafeInteger(queries) ||
					queries <= 0 ||
					!isSafeInteger(groups) ||
					groups <= 0 ||
					!isSafeInteger(width) ||
					width <= 0 ||
					!isSafeInteger(head) ||
					head <= 0 ||
					!isSafeInteger(rotary) ||
					rotary <= 0 ||
					!isSafeInteger(vocabulary) ||
					vocabulary <= 0 ||
					!isFiniteNumber(theta) ||
					theta <= 0 ||
					!isFiniteNumber(epsilon) ||
					epsilon <= 0
				) {
					return false
				}
				return (
					dimension === queries * head &&
					queries % groups === 0 &&
					rotary % 2 === 0 &&
					rotary <= head
				)
			}),
			context: requiredOption((value): value is number => isSafeInteger(value) && value > 0),
			metadata: defaultOption(
				(value): value is ReadonlyMap<string, GGUFValue> => value instanceof Map,
				new Map<string, GGUFValue>(),
			),
			seed: requiredOption(isSeed),
			deviation: defaultOption(
				(value): value is number => isFiniteNumber(value) && value > 0,
				INITIAL_DEVIATION,
			),
		},
		{
			door: 'buildInitialGGUF',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'buildInitialGGUF')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
			check: (candidate) => {
				const alignment = candidate.metadata.get(GGUF_KEYS.alignment)
				if (
					alignment !== undefined &&
					(alignment.encoding !== 'uint32' || alignment.value !== GGUF_ALIGNMENT)
				) {
					throw new InferError(
						`The ${GGUF_KEYS.alignment} metadata entry must be uint32 ${GGUF_ALIGNMENT}.`,
						{ code: 'ARGUMENT', context: { field: 'metadata', key: GGUF_KEYS.alignment } },
					)
				}
			},
		},
	)
	const { architecture } = resolved
	const specs = listLlamaTensors(architecture, true)
	const tensorValues: Float32Array[] = []
	let state = resolved.seed
	for (let tensorIndex = 0; tensorIndex < specs.length; tensorIndex += 1) {
		const spec = specs[tensorIndex]
		if (spec === undefined) continue
		const [, target, dimensions] = spec
		const count = computeElements(dimensions)
		const values = new Float32Array(count)
		if (target.endsWith('_norm.weight')) {
			values.fill(1)
		} else {
			for (let elementIndex = 0; elementIndex < count; elementIndex += 2) {
				const [u1, next1] = stepRandom(state)
				const [u2, next2] = stepRandom(next1)
				state = next2
				const safeU1 = u1 > 0 ? u1 : 1 / 4294967296
				const magnitude = resolved.deviation * Math.sqrt(-2 * Math.log(safeU1))
				const angle = 2 * Math.PI * u2
				values[elementIndex] = Math.fround(magnitude * Math.cos(angle))
				if (elementIndex + 1 < count) {
					values[elementIndex + 1] = Math.fround(magnitude * Math.sin(angle))
				}
			}
		}
		tensorValues.push(values)
	}
	const descriptors: GGUFTensor[] = []
	let totalBytes = 0
	for (let tensorIndex = 0; tensorIndex < specs.length; tensorIndex += 1) {
		const spec = specs[tensorIndex]
		const values = tensorValues[tensorIndex]
		if (spec === undefined || values === undefined) continue
		const offset = alignOffset(totalBytes, GGUF_ALIGNMENT)
		descriptors.push({
			name: spec[1],
			dimensions: spec[2],
			format: 'F32',
			offset,
		})
		totalBytes = offset + values.byteLength
	}
	const data = new Uint8Array(totalBytes)
	for (let tensorIndex = 0; tensorIndex < descriptors.length; tensorIndex += 1) {
		const descriptor = descriptors[tensorIndex]
		const values = tensorValues[tensorIndex]
		if (descriptor === undefined || values === undefined) continue
		data.set(encodeSafetensorsValues(values, 'F32'), descriptor.offset)
	}
	const metadata = new Map<string, GGUFValue>([
		[GGUF_KEYS.architecture, { encoding: 'string', value: architecture.family }],
		[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
		[
			renderArchitectureKey(architecture.family, 'context'),
			{ encoding: 'uint32', value: resolved.context },
		],
		[
			renderArchitectureKey(architecture.family, 'dimension'),
			{ encoding: 'uint32', value: architecture.dimension },
		],
		[
			renderArchitectureKey(architecture.family, 'layers'),
			{ encoding: 'uint32', value: architecture.layers },
		],
		[
			renderArchitectureKey(architecture.family, 'width'),
			{ encoding: 'uint32', value: architecture.width },
		],
		[
			renderArchitectureKey(architecture.family, 'queries'),
			{ encoding: 'uint32', value: architecture.queries },
		],
		[
			renderArchitectureKey(architecture.family, 'groups'),
			{ encoding: 'uint32', value: architecture.groups },
		],
		[
			renderArchitectureKey(architecture.family, 'head'),
			{ encoding: 'uint32', value: architecture.head },
		],
		[
			renderArchitectureKey(architecture.family, 'value'),
			{ encoding: 'uint32', value: architecture.head },
		],
		[
			renderArchitectureKey(architecture.family, 'rotary'),
			{ encoding: 'uint32', value: architecture.rotary },
		],
		[
			renderArchitectureKey(architecture.family, 'vocabulary'),
			{ encoding: 'uint32', value: architecture.vocabulary },
		],
		[
			renderArchitectureKey(architecture.family, 'theta'),
			{ encoding: 'float32', value: architecture.theta },
		],
		[
			renderArchitectureKey(architecture.family, 'epsilon'),
			{ encoding: 'float32', value: architecture.epsilon },
		],
	])
	for (const [key, entry] of resolved.metadata) {
		metadata.set(key, entry)
	}
	return buildGGUF(metadata, descriptors, data)
}

/**
 * Verifies that a local provenance record carries both valid non-hosted provenance and a licence
 * identifier admitted by `allowed`.
 *
 * @param provenance - The provenance metadata record to validate
 * @param allowed - The non-empty list of permitted SPDX licence identifiers
 *
 * @example
 * ```ts
 * checkRowLicence(
 * 	{ source: 'synth', licence: 'MIT', generator: 'local', date: '2026-12-15', digest: '0'.repeat(64) },
 * 	['MIT', 'Apache-2.0'],
 * )
 * ```
 */
export function checkRowLicence(provenance: RowProvenance, allowed: readonly string[]): void {
	checkRowProvenance(provenance)
	if (
		!isArray(allowed) ||
		allowed.length === 0 ||
		!allowed.every((entry) => isString(entry) && entry.trim().length > 0)
	) {
		throw new InferError(
			'The allowed licences must be a non-empty array of non-empty SPDX identifiers.',
			{ code: 'ARGUMENT' },
		)
	}
	const admitted = allowed.map((entry) => entry.trim().toLowerCase())
	if (!admitted.includes(provenance.licence.trim().toLowerCase())) {
		throw new InferError(
			`The provenance licence ${quoteFaultText(provenance.licence)} is not admitted; expected one of ${allowed.map((entry) => quoteFaultText(entry.trim())).join(', ')}.`,
			{ code: 'ARGUMENT', context: { licence: provenance.licence } },
		)
	}
}

/**
 * Builds the deduplicated contiguous normalized word-shingle set of width `shingle` from
 * normalized words.
 *
 * @param words - Normalized lowercase words
 * @param shingle - Positive integer shingle word width
 * @returns Immutable set of space-joined word shingles (empty when `words` is empty)
 *
 * @example
 * ```ts
 * buildWordShingleSet(['alpha', 'beta', 'gamma'], 2) // Set { 'alpha beta', 'beta gamma' }
 * ```
 */
export function buildWordShingleSet(
	words: readonly string[],
	shingle: number,
): ReadonlySet<string> {
	if (words.length === 0) return new Set<string>()
	const joined = words.join(' ')
	if (words.length <= shingle) return new Set<string>([joined])
	const wordStarts = new Int32Array(words.length)
	const wordEnds = new Int32Array(words.length)
	let cursor = 0
	for (let index = 0; index < words.length; index += 1) {
		const length = (words[index] ?? '').length
		wordStarts[index] = cursor
		wordEnds[index] = cursor + length
		cursor += length + 1
	}
	const result = new Set<string>()
	const limit = words.length - shingle
	for (let start = 0; start <= limit; start += 1) {
		result.add(joined.slice(wordStarts[start] ?? 0, wordEnds[start + shingle - 1] ?? joined.length))
	}
	return result
}

/**
 * Computes exact Jaccard similarity (`|A ∩ B| / |A ∪ B|`) between two word-shingle sets, returning `0`
 * when either set is empty.
 *
 * @param left - First shingle set
 * @param right - Second shingle set
 * @returns Jaccard similarity in `[0, 1]`
 *
 * @example
 * ```ts
 * computeShingleJaccard(new Set(['a b']), new Set(['a b', 'b c'])) // 0.5
 * ```
 */
export function computeShingleJaccard(
	left: ReadonlySet<string>,
	right: ReadonlySet<string>,
): number {
	const [small, large] = left.size <= right.size ? [left, right] : [right, left]
	if (small.size === 0) return 0
	const iterator = small.values()
	let intersection = 0
	for (let index = 0; index < small.size; index += 1) {
		const entry = iterator.next()
		if (!entry.done && large.has(entry.value)) intersection += 1
	}
	const union = left.size + right.size - intersection
	return union === 0 ? 0 : intersection / union
}

/**
 * Streams validated `FinetuneRow` records from UTF-8 NDJSON text chunks through `@orkestrel/ndjson`,
 * verifying inline provenance (and optional SPDX `licences`) per row as it arrives.
 *
 * @param chunks - The iterable or async iterable of NDJSON text chunks
 * @param options - Optional licence filter (`{ licences }`)
 * @param signal - Cancels the stream read; rejects with the `ABORT` code
 * @returns An async generator yielding owned validated `FinetuneRow` records
 *
 * @example
 * ```ts
 * for await (const row of streamProvenanceRows(['{"prompt":"hi","completion":"ok","provenance":{"source":"s","licence":"MIT","generator":"g","date":"2026-12-15","digest":"' + '0'.repeat(64) + '"}}\n'])) {
 * 	row.provenance.licence // 'MIT'
 * }
 * ```
 */
export async function* streamProvenanceRows(
	chunks: AsyncIterable<string> | Iterable<string>,
	options?: { readonly licences?: readonly string[] },
	signal?: AbortSignal,
): AsyncGenerator<FinetuneRow, void, void> {
	checkSignal(signal, 'The provenance stream')
	if (
		typeof chunks !== 'object' ||
		chunks === null ||
		(!(Symbol.asyncIterator in chunks) && !(Symbol.iterator in chunks))
	) {
		throw new InferError(
			'The provenance chunks must be an iterable or async iterable of strings.',
			{ code: 'ARGUMENT' },
		)
	}
	const resolved = resolveOptions(
		options,
		{
			licences: optionalOption(
				(value): value is readonly string[] =>
					isArray(value) &&
					value.length > 0 &&
					value.every((entry) => isString(entry) && entry.trim().length > 0),
				{ normalize: (value) => Object.freeze([...new Set(value.map((entry) => entry.trim()))]) },
			),
		},
		{
			door: 'streamProvenanceRows',
			refuse: (fault) =>
				fault.key === 'licences'
					? new InferError(
							'The allowed licences must be a non-empty array of non-empty SPDX strings.',
							{ code: 'ARGUMENT' },
						)
					: new InferError('The provenance stream options must be a plain object.', {
							code: 'ARGUMENT',
						}),
		},
	)
	const parser = createNDJSONParser()
	const counts = [0]
	for await (const chunk of chunks) {
		checkSignal(signal, 'The provenance stream')
		for (const record of parser.parse(chunk)) {
			counts[0] = (counts[0] ?? 0) + 1
			const recordIndex = counts[0] ?? 1
			if (!isFinetuneRow(record)) {
				throw new InferError(
					`The provenance stream record ${recordIndex} is malformed; every row requires "prompt" or "messages", "completion", and valid "provenance".`,
					{ code: 'FORMAT', context: { record: recordIndex } },
				)
			}
			checkRowProvenance(record.provenance)
			if (resolved.licences !== undefined) {
				checkRowLicence(record.provenance, resolved.licences)
			}
			yield {
				...(record.prompt === undefined ? {} : { prompt: record.prompt }),
				...(record.messages === undefined
					? {}
					: { messages: record.messages.map((message) => ({ ...message })) }),
				completion: record.completion,
				...(record.rejected === undefined ? {} : { rejected: record.rejected }),
				...(record.group === undefined ? {} : { group: record.group }),
				...(record.label === undefined ? {} : { label: record.label }),
				provenance: {
					source: record.provenance.source,
					licence: record.provenance.licence,
					generator: record.provenance.generator,
					date: record.provenance.date,
					digest: record.provenance.digest,
				},
			}
		}
	}
	checkSignal(signal, 'The provenance stream')
	for (const record of parser.parse('\n')) {
		counts[0] = (counts[0] ?? 0) + 1
		const recordIndex = counts[0] ?? 1
		if (!isFinetuneRow(record)) {
			throw new InferError(
				`The provenance stream record ${recordIndex} is malformed; every row requires "prompt" or "messages", "completion", and valid "provenance".`,
				{ code: 'FORMAT', context: { record: recordIndex } },
			)
		}
		checkRowProvenance(record.provenance)
		if (resolved.licences !== undefined) {
			checkRowLicence(record.provenance, resolved.licences)
		}
		yield {
			...(record.prompt === undefined ? {} : { prompt: record.prompt }),
			...(record.messages === undefined
				? {}
				: { messages: record.messages.map((message) => ({ ...message })) }),
			completion: record.completion,
			...(record.rejected === undefined ? {} : { rejected: record.rejected }),
			...(record.group === undefined ? {} : { group: record.group }),
			...(record.label === undefined ? {} : { label: record.label }),
			provenance: {
				source: record.provenance.source,
				licence: record.provenance.licence,
				generator: record.provenance.generator,
				date: record.provenance.date,
				digest: record.provenance.digest,
			},
		}
	}
}

/**
 * Builds a deterministic quantized `"OSV1"` static word-embedding vectorizer from a GGUF base
 * model's `token_embd.weight` tensor and a background text corpus, requiring zero runtime BPE
 * tokenizer.
 */
export async function buildStaticVectorizer(
	options: StaticVectorizerBuildOptions,
): Promise<StaticVectorizerBuildResult> {
	const resolved = resolveOptionFields(
		options,
		{
			source: requiredOption(
				(value: unknown): value is ByteSourceInterface =>
					holds(
						() =>
							isObject(value) &&
							isFunction(Reflect.get(value, 'read')) &&
							isFiniteNumber(Reflect.get(value, 'size')) &&
							Number(Reflect.get(value, 'size')) >= 0,
					),
				{ limit: 'a ByteSourceInterface' },
			),
			corpus: requiredOption(
				(value: unknown): value is readonly string[] =>
					holds(() => isArray(value) && value.every((entry) => isString(entry))),
				{ limit: 'an array of strings' },
			),
			dimension: defaultOption(
				(value: unknown): value is number =>
					isSafeInteger(value) && !Object.is(value, -0) && value >= 1,
				DEFAULT_STATIC_VECTORIZER_DIMENSION,
				{ limit: 'a positive safe integer' },
			),
			vocabulary: defaultOption(
				(value: unknown): value is number =>
					isSafeInteger(value) && !Object.is(value, -0) && value >= 1,
				DEFAULT_STATIC_VECTORIZER_VOCABULARY,
				{ limit: 'a positive safe integer' },
			),
			sifAlpha: defaultOption(
				(value: unknown): value is number =>
					isFiniteNumber(value) && !Object.is(value, -0) && value > 0,
				DEFAULT_STATIC_VECTORIZER_SIF_ALPHA,
				{ limit: 'a finite positive number' },
			),
			dropComponents: defaultOption(
				(value: unknown): value is number =>
					isSafeInteger(value) && !Object.is(value, -0) && value >= 0,
				DEFAULT_STATIC_VECTORIZER_DROP_COMPONENTS,
				{ limit: 'a non-negative safe integer' },
			),
			whitenPower: defaultOption(
				(value: unknown): value is number =>
					isFiniteNumber(value) && !Object.is(value, -0) && value >= 0,
				DEFAULT_STATIC_VECTORIZER_WHITEN_POWER,
				{ limit: 'a finite non-negative number' },
			),
			seed: defaultOption(
				(value: unknown): value is number => isSafeInteger(value) && !Object.is(value, -0),
				1,
				{ limit: 'a safe integer' },
			),
			signal: optionalOption(
				(value: unknown): value is AbortSignal => value instanceof AbortSignal,
			),
		},
		{
			door: 'buildStaticVectorizer',
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'buildStaticVectorizer')
				return new InferError(cause.message, {
					code: 'ARGUMENT',
					...(fault.key === undefined ? {} : { context: { field: fault.key } }),
					cause,
				})
			},
		},
	)

	checkSignal(resolved.signal, 'The static vectorizer build')
	const header = await readGGUF(resolved.source, resolved.signal)
	const embdTensor = header.tensors.find((tensor) => tensor.name === 'token_embd.weight')
	if (embdTensor === undefined) {
		throw new InferError('GGUF source omits token_embd.weight.', { code: 'RECORD' })
	}
	if (embdTensor.dimensions.length !== 2) {
		throw new InferError('token_embd.weight must be a 2D tensor.', { code: 'RECORD' })
	}
	const embedWidth = embdTensor.dimensions[0] ?? 0
	const vocabSize = embdTensor.dimensions[1] ?? 0
	const block = GGUF_BLOCKS[embdTensor.format]
	if (embedWidth <= 0 || vocabSize <= 0 || embedWidth % block.elements !== 0) {
		throw new InferError('token_embd.weight has invalid dimensions for its format.', {
			code: 'RECORD',
		})
	}
	const rowBytes = (embedWidth / block.elements) * block.bytes
	const rawTokens = readMetadataStrings(header.metadata, GGUF_KEYS.tokens)
	if (rawTokens === undefined || rawTokens.length === 0) {
		throw new InferError('GGUF metadata omits tokenizer vocabulary tokens.', { code: 'RECORD' })
	}
	const tokenizer = createTokenizer(header.metadata)

	const exactTokenMap = new Map<string, number>()
	const prefixedTokenMap = new Map<string, number>()
	const tokState = { id: 0 }
	while (tokState.id < rawTokens.length && tokState.id < vocabSize) {
		const piece = rawTokens[tokState.id] ?? ''
		if (piece.length > 0 && !exactTokenMap.has(piece)) {
			exactTokenMap.set(piece, tokState.id)
		}
		if (piece.startsWith('\u2581') || piece.startsWith('\u0120')) {
			const clean = piece.slice(1)
			if (clean.length > 0 && !prefixedTokenMap.has(clean)) {
				prefixedTokenMap.set(clean, tokState.id)
			}
		}
		tokState.id += 1
	}

	const counts = new Map<string, number>()
	const freqState = { total: 0 }
	const docState = { index: 0 }
	while (docState.index < resolved.corpus.length) {
		const text = (resolved.corpus[docState.index] ?? '').toLowerCase()
		const hits = text.match(/[a-z]{2,}/gu)
		if (hits !== null) {
			const hitState = { index: 0 }
			while (hitState.index < hits.length) {
				const word = hits[hitState.index] ?? ''
				if (word.length >= 2 && word.length <= 32) {
					counts.set(word, (counts.get(word) ?? 0) + 1)
					freqState.total += 1
				}
				hitState.index += 1
			}
		}
		docState.index += 1
	}

	if (counts.size === 0) {
		const fbState = { id: 0 }
		while (fbState.id < rawTokens.length && fbState.id < vocabSize) {
			const raw = rawTokens[fbState.id] ?? ''
			const stripped = raw.startsWith('\u2581') || raw.startsWith('\u0120') ? raw.slice(1) : raw
			const lower = stripped.toLowerCase()
			if (lower.length >= 2 && lower.length <= 32 && /^[a-z]{2,}$/u.test(lower)) {
				if (!counts.has(lower)) {
					counts.set(lower, 1)
					freqState.total += 1
				}
			}
			fbState.id += 1
		}
	}
	if (counts.size === 0) {
		throw new InferError('No eligible lowercase alpha words found for static vectorizer.', {
			code: 'ARGUMENT',
		})
	}
	const sourceWords = counts.size
	const ranked = [...counts.entries()].sort((left, right) => {
		if (right[1] !== left[1]) return right[1] - left[1]
		return left[0] < right[0] ? -1 : left[0] > right[0] ? 1 : 0
	})
	const topSlice = ranked.slice(0, resolved.vocabulary)
	const fitLimit = topSlice.length < 2048 ? topSlice.length : 2048
	const fitWordSet = new Set<string>()
	for (let fi = 0; fi < fitLimit; fi += 1) {
		const entry = topSlice[fi]
		if (entry !== undefined) fitWordSet.add(entry[0])
	}
	const selected = topSlice.sort((left, right) =>
		left[0] < right[0] ? -1 : left[0] > right[0] ? 1 : 0,
	)

	const wordCount = selected.length
	const tensorBytes = vocabSize * rowBytes
	const bulkBytes =
		tensorBytes <= 256 * 1024 * 1024
			? await resolved.source.read(header.offset + embdTensor.offset, tensorBytes, resolved.signal)
			: undefined
	const rowCache = new Map<number, Float32Array>()
	const rawMatrix = new Float32Array(wordCount * embedWidth)
	const meanVec = new Float64Array(embedWidth)
	const fitIndices = new Int32Array(fitLimit)
	let fitCount = 0
	let validRows = 0

	for (let wi = 0; wi < wordCount; wi += 1) {
		checkSignal(resolved.signal, 'The static vectorizer build')
		const word = selected[wi]?.[0] ?? ''
		if (fitWordSet.has(word) && fitCount < fitLimit) {
			fitIndices[fitCount] = wi
			fitCount += 1
		}
		const directId = exactTokenMap.get(word) ?? prefixedTokenMap.get(word)
		const pieceIds: number[] = []
		if (directId !== undefined && directId >= 0 && directId < vocabSize) {
			pieceIds.push(directId)
		} else {
			const encoded = tokenizer.encode(word)
			for (let ei = 0; ei < encoded.length; ei += 1) {
				const tokenId = encoded[ei] ?? -1
				if (tokenId >= 0 && tokenId < vocabSize) pieceIds.push(tokenId)
			}
		}
		const baseOffset = wi * embedWidth
		if (pieceIds.length > 0) {
			for (let pi = 0; pi < pieceIds.length; pi += 1) {
				const tokenId = pieceIds[pi] ?? 0
				const cached = rowCache.get(tokenId)
				const rowVec =
					cached !== undefined
						? cached
						: widenTensor(
								bulkBytes !== undefined
									? bulkBytes.subarray(tokenId * rowBytes, (tokenId + 1) * rowBytes)
									: await resolved.source.read(
											header.offset + embdTensor.offset + tokenId * rowBytes,
											rowBytes,
											resolved.signal,
										),
								embdTensor.format,
							)
				if (cached === undefined) rowCache.set(tokenId, rowVec)
				for (let col = 0; col < embedWidth; col += 1) {
					rawMatrix[baseOffset + col] = (rawMatrix[baseOffset + col] ?? 0) + (rowVec[col] ?? 0)
				}
			}
			const inv = 1 / pieceIds.length
			for (let col = 0; col < embedWidth; col += 1) {
				const val = (rawMatrix[baseOffset + col] ?? 0) * inv
				rawMatrix[baseOffset + col] = val
				meanVec[col] = (meanVec[col] ?? 0) + val
			}
			validRows += 1
		}
	}

	if (validRows > 0) {
		const invRows = 1 / validRows
		for (let col = 0; col < embedWidth; col += 1) {
			meanVec[col] = (meanVec[col] ?? 0) * invRows
		}
		for (let row = 0; row < wordCount; row += 1) {
			const baseOffset = row * embedWidth
			for (let col = 0; col < embedWidth; col += 1) {
				rawMatrix[baseOffset + col] = (rawMatrix[baseOffset + col] ?? 0) - (meanVec[col] ?? 0)
			}
		}
	}

	const fitRows = fitCount > 0 ? fitCount : wordCount
	const fitMatrix = new Float32Array(fitRows * embedWidth)
	for (let fi = 0; fi < fitRows; fi += 1) {
		const srcRow = fitCount > 0 ? (fitIndices[fi] ?? 0) : fi
		fitMatrix.set(
			rawMatrix.subarray(srcRow * embedWidth, (srcRow + 1) * embedWidth),
			fi * embedWidth,
		)
	}

	const maxRank = fitRows < embedWidth ? fitRows : embedWidth
	const targetK =
		resolved.dimension + resolved.dropComponents < maxRank
			? resolved.dimension + resolved.dropComponents
			: maxRank
	const effectiveDrop =
		resolved.dropComponents < targetK ? resolved.dropComponents : targetK > 0 ? targetK - 1 : 0
	const outDim =
		targetK - effectiveDrop < resolved.dimension
			? targetK - effectiveDrop > 0
				? targetK - effectiveDrop
				: 1
			: resolved.dimension
	const sketchWidth = targetK + 16 < maxRank ? targetK + 16 : maxRank

	// Contiguous transposed layout: omegaT [sketchWidth x embedWidth], qT [sketchWidth x fitRows], zT [sketchWidth x embedWidth]
	const prng = seededRandom(resolved.seed)
	const omegaT = new Float64Array(sketchWidth * embedWidth)
	for (let oi = 0; oi < omegaT.length; oi += 1) {
		const u1 = prng()
		const u2 = prng()
		const safeU1 = u1 <= 1e-12 ? 1e-12 : u1
		omegaT[oi] = Math.sqrt(-2 * Math.log(safeU1)) * Math.cos(2 * Math.PI * u2)
	}

	const qT = new Float64Array(sketchWidth * fitRows)
	for (let j = 0; j < sketchWidth; j += 1) {
		const oOff = j * embedWidth
		const qOff = j * fitRows
		for (let i = 0; i < fitRows; i += 1) {
			const xOff = i * embedWidth
			let sum = 0
			for (let d = 0; d < embedWidth; d += 1) {
				sum += (fitMatrix[xOff + d] ?? 0) * (omegaT[oOff + d] ?? 0)
			}
			qT[qOff + i] = sum
		}
	}

	for (let j = 0; j < sketchWidth; j += 1) {
		const qOff = j * fitRows
		for (let round = 0; round < 2; round += 1) {
			for (let p = 0; p < j; p += 1) {
				const pOff = p * fitRows
				let sum = 0
				for (let i = 0; i < fitRows; i += 1) {
					sum += (qT[pOff + i] ?? 0) * (qT[qOff + i] ?? 0)
				}
				for (let i = 0; i < fitRows; i += 1) {
					qT[qOff + i] = (qT[qOff + i] ?? 0) - sum * (qT[pOff + i] ?? 0)
				}
			}
		}
		let nrm = 0
		for (let i = 0; i < fitRows; i += 1) {
			const v = qT[qOff + i] ?? 0
			nrm += v * v
		}
		const invLen = nrm > 1e-24 ? 1 / Math.sqrt(nrm) : 0
		for (let i = 0; i < fitRows; i += 1) {
			qT[qOff + i] = (qT[qOff + i] ?? 0) * invLen
		}
	}

	const zT = new Float64Array(sketchWidth * embedWidth)
	for (let iter = 0; iter < 2; iter += 1) {
		zT.fill(0)
		for (let j = 0; j < sketchWidth; j += 1) {
			const qOff = j * fitRows
			const zOff = j * embedWidth
			for (let i = 0; i < fitRows; i += 1) {
				const qVal = qT[qOff + i] ?? 0
				if (qVal === 0) continue
				const xOff = i * embedWidth
				for (let d = 0; d < embedWidth; d += 1) {
					zT[zOff + d] = (zT[zOff + d] ?? 0) + qVal * (fitMatrix[xOff + d] ?? 0)
				}
			}
		}
		for (let j = 0; j < sketchWidth; j += 1) {
			const zOff = j * embedWidth
			for (let round = 0; round < 2; round += 1) {
				for (let p = 0; p < j; p += 1) {
					const pOff = p * embedWidth
					let sum = 0
					for (let d = 0; d < embedWidth; d += 1) {
						sum += (zT[pOff + d] ?? 0) * (zT[zOff + d] ?? 0)
					}
					for (let d = 0; d < embedWidth; d += 1) {
						zT[zOff + d] = (zT[zOff + d] ?? 0) - sum * (zT[pOff + d] ?? 0)
					}
				}
			}
			let nrm = 0
			for (let d = 0; d < embedWidth; d += 1) {
				const v = zT[zOff + d] ?? 0
				nrm += v * v
			}
			const invLen = nrm > 1e-24 ? 1 / Math.sqrt(nrm) : 0
			for (let d = 0; d < embedWidth; d += 1) {
				zT[zOff + d] = (zT[zOff + d] ?? 0) * invLen
			}
		}

		for (let j = 0; j < sketchWidth; j += 1) {
			const zOff = j * embedWidth
			const qOff = j * fitRows
			for (let i = 0; i < fitRows; i += 1) {
				const xOff = i * embedWidth
				let sum = 0
				for (let d = 0; d < embedWidth; d += 1) {
					sum += (fitMatrix[xOff + d] ?? 0) * (zT[zOff + d] ?? 0)
				}
				qT[qOff + i] = sum
			}
		}
		for (let j = 0; j < sketchWidth; j += 1) {
			const qOff = j * fitRows
			for (let round = 0; round < 2; round += 1) {
				for (let p = 0; p < j; p += 1) {
					const pOff = p * fitRows
					let sum = 0
					for (let i = 0; i < fitRows; i += 1) {
						sum += (qT[pOff + i] ?? 0) * (qT[qOff + i] ?? 0)
					}
					for (let i = 0; i < fitRows; i += 1) {
						qT[qOff + i] = (qT[qOff + i] ?? 0) - sum * (qT[pOff + i] ?? 0)
					}
				}
			}
			let nrm = 0
			for (let i = 0; i < fitRows; i += 1) {
				const v = qT[qOff + i] ?? 0
				nrm += v * v
			}
			const invLen = nrm > 1e-24 ? 1 / Math.sqrt(nrm) : 0
			for (let i = 0; i < fitRows; i += 1) {
				qT[qOff + i] = (qT[qOff + i] ?? 0) * invLen
			}
		}
	}

	// Form B = Q^T * fitMatrix [sketchWidth x embedWidth]
	const bMat = zT
	bMat.fill(0)
	for (let j = 0; j < sketchWidth; j += 1) {
		const qOff = j * fitRows
		const bOff = j * embedWidth
		for (let i = 0; i < fitRows; i += 1) {
			const qVal = qT[qOff + i] ?? 0
			if (qVal === 0) continue
			const xOff = i * embedWidth
			for (let d = 0; d < embedWidth; d += 1) {
				bMat[bOff + d] = (bMat[bOff + d] ?? 0) + qVal * (fitMatrix[xOff + d] ?? 0)
			}
		}
	}

	// Symmetric PSD Gram G = B * B^T [sketchWidth x sketchWidth] + cyclic Jacobi eigendecomposition
	const gram = new Float64Array(sketchWidth * sketchWidth)
	const eigenVecs = new Float64Array(sketchWidth * sketchWidth)
	for (let i = 0; i < sketchWidth; i += 1) {
		eigenVecs[i * sketchWidth + i] = 1
		const biOff = i * embedWidth
		for (let j = i; j < sketchWidth; j += 1) {
			const bjOff = j * embedWidth
			let sum = 0
			for (let d = 0; d < embedWidth; d += 1) {
				sum += (bMat[biOff + d] ?? 0) * (bMat[bjOff + d] ?? 0)
			}
			gram[i * sketchWidth + j] = sum
			gram[j * sketchWidth + i] = sum
		}
	}

	for (let sweep = 0; sweep < 30; sweep += 1) {
		let maxOff = 0
		for (let p = 0; p < sketchWidth; p += 1) {
			for (let q = p + 1; q < sketchWidth; q += 1) {
				const apq = gram[p * sketchWidth + q] ?? 0
				const absApq = Math.abs(apq)
				if (absApq > maxOff) maxOff = absApq
				if (absApq > 1e-12) {
					const app = gram[p * sketchWidth + p] ?? 0
					const aqq = gram[q * sketchWidth + q] ?? 0
					const tau = (aqq - app) / (2 * apq)
					const t =
						tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau))
					const c = 1 / Math.sqrt(1 + t * t)
					const s = t * c
					for (let k = 0; k < sketchWidth; k += 1) {
						if (k !== p && k !== q) {
							const akp = gram[k * sketchWidth + p] ?? 0
							const akq = gram[k * sketchWidth + q] ?? 0
							const nkp = c * akp - s * akq
							const nkq = s * akp + c * akq
							gram[k * sketchWidth + p] = nkp
							gram[p * sketchWidth + k] = nkp
							gram[k * sketchWidth + q] = nkq
							gram[q * sketchWidth + k] = nkq
						}
						const vkp = eigenVecs[k * sketchWidth + p] ?? 0
						const vkq = eigenVecs[k * sketchWidth + q] ?? 0
						eigenVecs[k * sketchWidth + p] = c * vkp - s * vkq
						eigenVecs[k * sketchWidth + q] = s * vkp + c * vkq
					}
					gram[p * sketchWidth + p] = c * c * app - 2 * s * c * apq + s * s * aqq
					gram[q * sketchWidth + q] = s * s * app + 2 * s * c * apq + c * c * aqq
					gram[p * sketchWidth + q] = 0
					gram[q * sketchWidth + p] = 0
				}
			}
		}
		if (maxOff <= 1e-11) break
	}

	const eigPairs: Array<{ readonly value: number; readonly index: number }> = []
	for (let i = 0; i < sketchWidth; i += 1) {
		const rawEig = gram[i * sketchWidth + i] ?? 0
		eigPairs.push({ value: rawEig > 0 ? rawEig : 0, index: i })
	}
	eigPairs.sort((left, right) => right.value - left.value)
	const eigenvalues = Object.freeze(eigPairs.slice(0, targetK).map((pair) => pair.value))

	// Contiguous basisT [outDim x embedWidth] for L3-cache-resident row projections across all wordCount rows
	const basisT = new Float32Array(outDim * embedWidth)
	for (let c = 0; c < outDim; c += 1) {
		const pair = eigPairs[effectiveDrop + c]
		const sigma = pair === undefined ? 0 : Math.sqrt(pair.value)
		if (pair !== undefined && sigma > 1e-12) {
			const whiten = resolved.whitenPower === 0 ? 1 : sigma ** -resolved.whitenPower
			const scale = whiten / sigma
			const cOff = c * embedWidth
			for (let j = 0; j < sketchWidth; j += 1) {
				const coeff = (eigenVecs[j * sketchWidth + pair.index] ?? 0) * scale
				if (coeff === 0) continue
				const bOff = j * embedWidth
				for (let d = 0; d < embedWidth; d += 1) {
					basisT[cOff + d] = (basisT[cOff + d] ?? 0) + coeff * (bMat[bOff + d] ?? 0)
				}
			}
		}
	}

	// Project 4 basis rows per word pass so rawMatrix[xOff + d] stays hot in registers, then maxAbs-scale to [-127, 127]
	const quantMatrix = new Int8Array(wordCount * outDim)
	const rowScales = new Float32Array(wordCount)
	const projected = new Float64Array(outDim)
	for (let wi = 0; wi < wordCount; wi += 1) {
		const xOff = wi * embedWidth
		const quadEnd = outDim - (outDim % 4)
		for (let c = 0; c < quadEnd; c += 4) {
			const b0 = c * embedWidth
			const b1 = (c + 1) * embedWidth
			const b2 = (c + 2) * embedWidth
			const b3 = (c + 3) * embedWidth
			let s0 = 0
			let s1 = 0
			let s2 = 0
			let s3 = 0
			for (let d = 0; d < embedWidth; d += 1) {
				const xVal = rawMatrix[xOff + d] ?? 0
				s0 += xVal * (basisT[b0 + d] ?? 0)
				s1 += xVal * (basisT[b1 + d] ?? 0)
				s2 += xVal * (basisT[b2 + d] ?? 0)
				s3 += xVal * (basisT[b3 + d] ?? 0)
			}
			projected[c] = s0
			projected[c + 1] = s1
			projected[c + 2] = s2
			projected[c + 3] = s3
		}
		for (let c = quadEnd; c < outDim; c += 1) {
			const bOff = c * embedWidth
			let s = 0
			for (let d = 0; d < embedWidth; d += 1) {
				s += (rawMatrix[xOff + d] ?? 0) * (basisT[bOff + d] ?? 0)
			}
			projected[c] = s
		}
		let peak = 0
		let normSq = 0
		for (let col = 0; col < outDim; col += 1) {
			const v = projected[col] ?? 0
			const a = v < 0 ? -v : v
			if (a > peak) peak = a
			normSq += v * v
		}
		const mOff = wi * outDim
		if (peak > 1e-12 && normSq > 1e-24) {
			const scale = 127 / peak
			rowScales[wi] = peak / Math.sqrt(normSq)
			for (let col = 0; col < outDim; col += 1) {
				const scaled = Math.round((projected[col] ?? 0) * scale)
				quantMatrix[mOff + col] = scaled > 127 ? 127 : scaled < -127 ? -127 : scaled
			}
		}
	}

	const encodedWords = selected.map((entry) => UTF8_ENCODER.encode(entry[0]))
	let lexiconBytes = 0
	for (let i = 0; i < encodedWords.length; i += 1) {
		lexiconBytes += encodedWords[i]?.byteLength ?? 0
	}
	const offsetsBytes = (wordCount + 1) * 4
	const weightsStart = STATIC_VECTORIZER_BUILD_HEADER_BYTES + offsetsBytes
	const weightsEnd = weightsStart + wordCount * 4
	const lexiconStart = (weightsEnd + quantMatrix.byteLength + 3) & ~3
	const totalBytes = lexiconStart + lexiconBytes
	const outBytes = new Uint8Array(totalBytes)
	const view = new DataView(outBytes.buffer, outBytes.byteOffset, outBytes.byteLength)

	view.setUint32(0, STATIC_VECTORIZER_BUILD_MAGIC, true)
	view.setUint32(4, STATIC_VECTORIZER_BUILD_VERSION, true)
	view.setUint32(8, wordCount, true)
	view.setUint32(12, outDim, true)
	view.setUint32(16, lexiconBytes, true)
	view.setUint32(20, 0, true)

	view.setUint32(STATIC_VECTORIZER_BUILD_HEADER_BYTES, 0, true)
	const denomTotal = freqState.total > 0 ? freqState.total : 1
	let offset = 0
	for (let i = 0; i < wordCount; i += 1) {
		const wordBytes = encodedWords[i] ?? new Uint8Array()
		outBytes.set(wordBytes, lexiconStart + offset)
		offset += wordBytes.byteLength
		view.setUint32(STATIC_VECTORIZER_BUILD_HEADER_BYTES + (i + 1) * 4, offset, true)
		const freq = selected[i]?.[1] ?? 1
		const sifWeight = resolved.sifAlpha / (resolved.sifAlpha + freq / denomTotal)
		const rowFactor = rowScales[i] ?? 0
		view.setFloat32(weightsStart + i * 4, rowFactor > 0 ? sifWeight * rowFactor : sifWeight, true)
	}
	for (let i = 0; i < quantMatrix.length; i += 1) {
		view.setInt8(weightsEnd + i, quantMatrix[i] ?? 0)
	}

	return Object.freeze({
		bytes: outBytes,
		words: wordCount,
		dimension: outDim,
		eigenvalues,
		sourceWords,
	})
}
