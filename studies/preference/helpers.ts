import type {
	FinetuneRow,
	FinetunerOptions,
	PreferenceComparison,
	PreferenceRow,
	PreferenceState,
	RewriteReference,
	RowProvenance,
} from '@orkestrel/train'
import type { StudyPromptSpec, StudyRecordRow } from '../records/index.ts'
import type {
	StudyWebGpuJudgeItem,
	StudyWebGpuScorePairItem,
	StudyWebGpuScorePairsOutcome,
	StudyWebGpuSession,
} from '../shared/index.ts'
import type { RewritePermitReading, RewritePlainEntryContext } from '../rewrite/index.ts'
import type {
	PreferenceArmName,
	PreferenceArmReading,
	PreferenceFitBundle,
	PreferenceHeadArmReading,
	PreferenceHeadEvaluation,
	PreferenceSealedBaseline,
	PreferenceSealedEvalOutcome,
	PreferenceSealedSummary,
	PreferenceStackDecision,
	PreferenceStudyDataset,
	PreferenceStudyPairEntry,
	PreferenceStudyReport,
	PreferenceTransitionInput,
} from './types.ts'
import { escapeRegExp, seededRandom } from '@orkestrel/contract'
import { Adapter, MemorySource, readAdapter } from '@orkestrel/infer'
import {
	buildAdapterGGUF,
	buildPreferenceRows,
	checkRowProvenance,
	combineAdapters,
	computePairedBootstrap,
	computePreferenceBias,
	countFlips,
	OVERLAP_WINDOW,
	renderPreferenceState,
	scanRewriteRules,
	scanSealedOverlap,
} from '@orkestrel/train'
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import {
	buildStudyBasePrompts,
	generateStudyRecordsBundle,
	readStudySealManifest,
} from '../records/index.ts'
import {
	buildRewriteCorpus,
	buildRewritePlainContexts,
	buildRewriteProvenance,
	collectRewriteDecisiveChecks,
	countRewriteWords,
	evaluateRewriteBasePromptMatches,
	evaluateRewriteShipmentRewordGreedy,
	predictRewriteVerdictSet,
	renderRewriteCell,
	REWRITE_BOOTSTRAP_CONFIDENCE,
	REWRITE_BOOTSTRAP_PERMUTATIONS,
	REWRITE_BOOTSTRAP_RESAMPLES,
	REWRITE_CALIBRATION_SCALES,
	REWRITE_INSTRUCTION,
	REWRITE_SEQUENCE_LIMIT,
	scoreRewritePermitPredictions,
	verifyRewriteComposite,
} from '../rewrite/index.ts'
import {
	computeStudyBytesSHA256,
	computeStudyCalibrationStats,
	findStudyHostedMarkers,
	openStudyWebGpuSession,
	roundStudyMetric,
} from '../shared/index.ts'
import {
	PREFERENCE_HEAD_DEPTH,
	PREFERENCE_HEAD_FOLDS,
	PREFERENCE_HEAD_PENALTIES,
	PREFERENCE_HEAD_QUESTION,
	PREFERENCE_HEAD_REPEATS,
	PREFERENCE_LORA_SPEC,
	PREFERENCE_MAX_FLIP_RATE,
	PREFERENCE_MAX_POSITION_LEAN,
	PREFERENCE_ORPO_OPTIONS,
	PREFERENCE_REPEAT_COUNT,
	PREFERENCE_REPEAT_MIN_RATE,
	PREFERENCE_RULE_CUES_MET,
	PREFERENCE_RULE_CUES_UNMET,
	PREFERENCE_SIMPO_OPTIONS,
	PREFERENCE_STUDY_DATE,
	PREFERENCE_STUDY_GENERATOR,
	PREFERENCE_STUDY_SEED,
} from './constants.ts'
import { isPreferenceStudyReport } from './validators.ts'

/**
 * Counts canonical decisive values against `ctx.reasonsText` to preserve expected multiplicity.
 *
 * @param accountValues - Decisive formatted values extracted from the account tree
 * @param canonicalAccountText - Canonical `account:reasons` string
 * @returns Repeated expected value list matching canonical occurrence counts
 *
 * @example
 * ```ts
 * buildAccountMultiplicityValues(['12'], 'Value is 12 and 12.') // ['12', '12']
 * ```
 */
export function buildAccountMultiplicityValues(
	accountValues: readonly string[],
	canonicalAccountText: string,
): readonly string[] {
	const distinct = [...new Set(accountValues.filter((val) => val.trim().length > 0))]
	const repeated: string[] = []
	for (const val of distinct) {
		const pattern = new RegExp(`(?<![\\w]|\\d[.,])${escapeRegExp(val)}(?![\\w]|[.,]\\d)`, 'gu')
		const canonicalCount = Math.max(1, [...canonicalAccountText.matchAll(pattern)].length)
		for (let copy = 0; copy < canonicalCount; copy += 1) {
			repeated.push(val)
		}
	}
	return repeated
}

/**
 * Generates a deterministic index permutation using `seededRandom`.
 *
 * @param length - Number of items to permute
 * @param seed - Unsigned 32-bit PRNG seed
 * @returns Permuted array indices
 *
 * @example
 * ```ts
 * buildShuffledIndices(3, 1).length // 3
 * ```
 */
export function buildShuffledIndices(length: number, seed: number): readonly number[] {
	const rng = seededRandom(seed >>> 0)
	return Array.from({ length }, (_, index) => ({ index, key: rng() }))
		.toSorted((left, right) => left.key - right.key)
		.map((item) => item.index)
}

/**
 * Builds judge-head evaluation items in forward or swapped candidate order.
 *
 * @param entries - Preference study pairs to format
 * @param reverse - When true, places `row.second` before `row.first`
 * @returns Study judge items ready for `evalHead`
 *
 * @example
 * ```ts
 * buildHeadItemsForPairs([], false) // []
 * ```
 */
export function buildHeadItemsForPairs(
	entries: readonly PreferenceStudyPairEntry[],
	reverse: boolean,
): readonly StudyWebGpuJudgeItem[] {
	return entries.map((entry) => ({
		id: `${entry.row.group}-${reverse ? 'rev' : 'fwd'}`,
		state: reverse
			? renderPreferenceState(entry.row.context, entry.row.second, entry.row.first)
			: renderPreferenceState(entry.row.context, entry.row.first, entry.row.second),
		question: PREFERENCE_HEAD_QUESTION,
	}))
}

/**
 * Pairs forward and reverse judge-head probabilities with candidate word lengths.
 *
 * @param entries - Preference pairs under evaluation
 * @param forwardFirstProbs - Predicted `P('first')` in forward presentation
 * @param reverseFirstProbs - Predicted `P('first')` in swapped presentation
 * @returns Normalized {@link PreferenceComparison} entries for `computePreferenceBias`
 *
 * @example
 * ```ts
 * buildPreferenceComparisons([], [], []) // []
 * ```
 */
export function buildPreferenceComparisons(
	entries: readonly PreferenceStudyPairEntry[],
	forwardFirstProbs: readonly number[],
	reverseFirstProbs: readonly number[],
): readonly PreferenceComparison[] {
	return entries.map((entry, index) => {
		const lenFirst = countRewriteWords(entry.row.first)
		const lenSecond = countRewriteWords(entry.row.second)
		return {
			forward: forwardFirstProbs[index] ?? 0.5,
			reverse: reverseFirstProbs[index] ?? 0.5,
			choice: entry.row.choice,
			lengths: [lenFirst, lenSecond],
		}
	})
}

/**
 * Computes order-averaged binary agreement (`0` or `1`) per preference comparison.
 *
 * @param comparisons - Forward/reverse comparison outcomes
 * @returns Binary agreement indicator per pair
 *
 * @example
 * ```ts
 * computeComparisonPerPairAgreement([]) // []
 * ```
 */
export function computeComparisonPerPairAgreement(
	comparisons: readonly PreferenceComparison[],
): readonly number[] {
	return comparisons.map((item) => {
		const avgFirst = 0.5 * (item.forward + (1 - item.reverse))
		const picked = avgFirst >= 0.5 ? 'first' : 'second'
		return picked === item.choice ? 1 : 0
	})
}

/**
 * Computes the stronger trivial length-only baseline per-pair agreement vector.
 *
 * @param entries - Preference pairs carrying `[chosenWords, rejectedWords]`
 * @returns Per-pair score (`1`, `0.5` tie, or `0`) matching the stronger length heuristic
 *
 * @example
 * ```ts
 * computeLengthBaselinePerPairAgreement([]) // []
 * ```
 */
export function computeLengthBaselinePerPairAgreement(
	entries: readonly PreferenceStudyPairEntry[],
): readonly number[] {
	const totals = entries.reduce(
		(acc, entry) => {
			const [chosenWords, rejectedWords] = entry.lengths
			if (chosenWords === rejectedWords) {
				return { shorter: acc.shorter + 0.5, longer: acc.longer + 0.5 }
			}
			if (chosenWords < rejectedWords) {
				return { shorter: acc.shorter + 1, longer: acc.longer }
			}
			return { shorter: acc.shorter, longer: acc.longer + 1 }
		},
		{ shorter: 0, longer: 0 },
	)
	const preferLonger = totals.longer >= totals.shorter
	return entries.map((entry) => {
		const [chosenWords, rejectedWords] = entry.lengths
		if (chosenWords === rejectedWords) return 0.5
		return (preferLonger ? chosenWords > rejectedWords : chosenWords < rejectedWords) ? 1 : 0
	})
}

/**
 * Builds and validates local MIT provenance metadata for one Wave 3B preference pair.
 *
 * @param group - Subject group identifier
 * @param tag - Domain tag suffix
 * @param chosenText - Chosen rewrite string
 * @param rejectedText - Rejected rewrite string
 * @returns Verified local provenance metadata
 *
 * @example
 * ```ts
 * buildPreferencePairProvenance('berth-001', 'berth', 'A.', 'B.').licence // 'MIT'
 * ```
 */
export function buildPreferencePairProvenance(
	group: string,
	tag: string,
	chosenText: string,
	rejectedText: string,
): RowProvenance {
	const provenance = buildRewriteProvenance(
		`orkestrel-train-preference-${tag}`,
		PREFERENCE_STUDY_GENERATOR,
		JSON.stringify({ group, tag, chosenText, rejectedText }),
	)
	checkRowProvenance(provenance)
	return provenance
}

/**
 * Evaluates one `'today'` preference workflow step matching `tests/fixtures/matrices/preference.md`.
 *
 * @param input - Current preference state and gate outcomes
 * @returns Next {@link PreferenceState} ruled for today (`orthogonal: 'absent'` when Track B is omitted)
 *
 * @example
 * ```ts
 * evaluatePreferenceTransition({ phase: 'chosen', repeat: 'unsteady', head: 'met' }) // 'rejected'
 * ```
 */
export function evaluatePreferenceTransition(input: PreferenceTransitionInput): PreferenceState {
	switch (input.phase) {
		case 'paired':
			if (input.rules === 'fail' || input.provenance === 'hosted' || input.overlap === 'flagged') {
				return 'rejected'
			}
			if (input.rules === 'pass' && input.provenance === 'local' && input.overlap === 'clean') {
				return 'chosen'
			}
			break
		case 'chosen':
			if (input.repeat === 'unsteady' || input.head === 'unmet') return 'rejected'
			if (input.repeat === 'steady' && input.head === 'met') return 'judged'
			break
		case 'judged':
			return 'fitted'
		case 'fitted':
			if (input.wager === 'unsafe') return 'rejected'
			if (input.wager === 'safe') return 'scaled'
			break
		case 'scaled':
			if (input.alone === 'some') return 'rejected'
			if (input.alone === 'zero') return 'sealed'
			break
		case 'sealed':
			if (input.stack === 'zero') return 'stacked'
			if (input.stack === 'some' && input.orthogonal === 'absent') return 'rejected'
			break
		case 'stacked':
			if (input.control === 'unbeaten') return 'rejected'
			if (input.control === 'beaten') return 'kept'
			break
		case 'kept':
			return 'kept'
		case 'rejected':
			return 'rejected'
		case 'merged':
			break
	}
	throw new Error(`Invalid 'today' preference transition input for phase ${input.phase}.`)
}

/**
 * Constructs and verifies the deterministic 160-pair local Wave 3B dataset (`120` train over
 * `berth+loan+lease`, `40` held-out unseen `shipment`, and `160` sealed `permit` verdicts), checking
 * all 8 `scanRewriteRules` rules, Wave 3A composite verification, 13-word overlap hygiene,
 * swapped repeat self-consistency, and length-balance statistics.
 *
 * @param seed - Sealed records PRNG seed (`STUDY_RECORDS_SEED`)
 * @returns Verified train/test preference pairs, shuffled controls, and summary counts
 *
 * @example
 * ```ts
 * (await buildPreferenceStudyDataset()).summary.trainPairs // 120
 * ```
 */
export async function buildPreferenceStudyDataset(
	seed: number = 20_261_201,
): Promise<PreferenceStudyDataset> {
	const corpus = buildRewriteCorpus(seed)
	const bundle = generateStudyRecordsBundle(seed)
	const nonPermit = corpus.filter((entry) => entry.domain !== 'permit')
	const plainContexts = buildRewritePlainContexts(nonPermit)

	const rewordByGroup = new Map<string, StudyRecordRow>()
	for (const domain of ['berth', 'loan', 'lease', 'shipment'] as const) {
		for (const row of bundle.rowsByDomain[domain]) {
			if (row.task === 'reword') {
				rewordByGroup.set(row.group, row)
			}
		}
	}

	const trainIndices = nonPermit.flatMap((entry, idx) => (entry.domain === 'shipment' ? [] : [idx]))
	const testIndices = nonPermit.flatMap((entry, idx) => (entry.domain === 'shipment' ? [idx] : []))
	const trainPerm = buildShuffledIndices(trainIndices.length, PREFERENCE_STUDY_SEED)
	const testPerm = buildShuffledIndices(testIndices.length, PREFERENCE_STUDY_SEED + 7)
	const chosenFirstByPos = new Set([
		...trainPerm
			.slice(0, Math.floor(trainIndices.length / 2))
			.map((permIdx) => trainIndices[permIdx] ?? -1),
		...testPerm
			.slice(0, Math.floor(testIndices.length / 2))
			.map((permIdx) => testIndices[permIdx] ?? -1),
	])

	const entries: PreferenceStudyPairEntry[] = []
	const counts = { cleanPassed: 0, chosenLonger: 0, rejectedLonger: 0, ties: 0 }

	for (const [index, entry] of nonPermit.entries()) {
		const ctx = plainContexts.get(entry.group)
		const rewordRow = rewordByGroup.get(entry.group)
		if (ctx === undefined || rewordRow === undefined) {
			throw new Error(`Missing rewrite context or reword row for ${entry.group}.`)
		}
		const chosenText = renderRewriteCell(ctx.account, ctx.narrator, 'account:line')
		const rejectedText = ctx.plainText
		const canonicalPlainReasons = renderRewriteCell(ctx.account, ctx.narrator, 'account:reasons')

		const values = buildAccountMultiplicityValues(
			collectRewriteDecisiveChecks(ctx.account, ctx.narrator).map((check) => check.formatted),
			canonicalPlainReasons,
		)
		const cues = entry.conclusion === 'met' ? PREFERENCE_RULE_CUES_MET : PREFERENCE_RULE_CUES_UNMET
		// `line` is the independent canonical expected summary; `source` stays the prompt instruction to block instruction parroting without blocking source facts.
		const reference: RewriteReference = {
			line: rewordRow.expected,
			source: REWRITE_INSTRUCTION,
			cues,
			values,
		}
		const chosenScan = await scanRewriteRules(chosenText, reference, {
			verify: (text) => {
				const outcome = verifyRewriteComposite(
					text,
					entry.definition,
					entry.result,
					ctx.account,
					ctx.narrator,
					entry.subject,
					ctx.lexicon,
				)
				return { passed: outcome.passed, unexpected: outcome.reading.values.unexpected.length }
			},
		})
		const rejectedScan = await scanRewriteRules(rejectedText, reference, {
			verify: (text) => {
				const outcome = verifyRewriteComposite(
					text,
					entry.definition,
					entry.result,
					ctx.account,
					ctx.narrator,
					entry.subject,
					ctx.lexicon,
				)
				return { passed: outcome.passed, unexpected: outcome.reading.values.unexpected.length }
			},
		})
		if (chosenScan.passed) counts.cleanPassed += 1
		if (rejectedScan.passed) counts.cleanPassed += 1
		const rulesPassed = chosenScan.passed && rejectedScan.passed

		const chosenWords = countRewriteWords(chosenText)
		const rejectedWords = countRewriteWords(rejectedText)
		if (chosenWords > rejectedWords) counts.chosenLonger += 1
		else if (rejectedWords > chosenWords) counts.rejectedLonger += 1
		else counts.ties += 1

		const putChosenFirst = chosenFirstByPos.has(index)
		const provenance = buildPreferencePairProvenance(
			entry.group,
			entry.domain,
			chosenText,
			rejectedText,
		)
		const row: PreferenceRow = {
			context: rewordRow.prompt,
			first: putChosenFirst ? chosenText : rejectedText,
			second: putChosenFirst ? rejectedText : chosenText,
			choice: putChosenFirst ? 'first' : 'second',
			group: entry.group,
			provenance,
		}
		const finetuneRow: FinetuneRow = {
			prompt: rewordRow.prompt,
			completion: ` ${chosenText}\n`,
			rejected: ` ${rejectedText}\n`,
			group: entry.group,
			label: entry.conclusion,
			provenance,
		}
		entries.push({
			split: entry.domain === 'shipment' ? 'test' : 'train',
			group: entry.group,
			prompt: rewordRow.prompt,
			chosenText,
			rejectedText,
			reference,
			row,
			finetuneRow,
			lengths: [chosenWords, rejectedWords],
			rulesPassed,
		})
	}

	const trainEntries = entries.filter((entry) => entry.split === 'train')
	const testEntries = entries.filter((entry) => entry.split === 'test')
	const sealedRows = [...bundle.rowsByDomain.shipment, ...bundle.rowsByDomain.permit]
	const sealedTargets = sealedRows.flatMap((row) => [row.prompt, row.expected])
	const trainTexts = trainEntries.flatMap((entry) => [
		entry.finetuneRow.completion ?? '',
		entry.finetuneRow.rejected ?? '',
	])
	const overlapClean = scanSealedOverlap(trainTexts, sealedTargets, OVERLAP_WINDOW).clean

	// Check 30 swapped repeat pairs through buildPreferenceRows: verify forward and reverse orders stay balanced and unambiguous
	const repeatSlice = trainEntries.slice(0, PREFERENCE_REPEAT_COUNT)
	const repeatConsistentCount = repeatSlice.filter((entry) => {
		if (!entry.rulesPassed) return false
		const [forwardRow, reverseRow] = buildPreferenceRows([entry.row])
		if (forwardRow === undefined || reverseRow === undefined) return false
		const forwardWinnerText = forwardRow.label === 'first' ? entry.row.first : entry.row.second
		const reverseWinnerText = reverseRow.label === 'first' ? entry.row.second : entry.row.first
		return (
			forwardRow.label !== reverseRow.label &&
			forwardWinnerText === entry.chosenText &&
			reverseWinnerText === entry.chosenText
		)
	}).length

	// Seeded label shuffle control preserving slot balance and valid groups
	const shuffleChoiceOrder = buildShuffledIndices(trainEntries.length, PREFERENCE_STUDY_SEED + 17)
	const shuffledSecondHalf = new Set(
		shuffleChoiceOrder.slice(0, Math.floor(trainEntries.length / 2)),
	)
	const shuffledPreferenceRows: readonly PreferenceRow[] = trainEntries.map((entry, idx) => ({
		...entry.row,
		choice: shuffledSecondHalf.has(idx) ? 'second' : 'first',
		provenance: buildPreferencePairProvenance(
			entry.group,
			'shuffled-head',
			entry.chosenText,
			entry.rejectedText,
		),
	}))

	// Seeded 50% pair-flip control preserving length distribution and objective validity
	const flipFinetuneOrder = buildShuffledIndices(trainEntries.length, PREFERENCE_STUDY_SEED + 31)
	const flippedFinetuneSet = new Set(
		flipFinetuneOrder.slice(0, Math.floor(trainEntries.length / 2)),
	)
	const shuffledFinetuneRows: readonly FinetuneRow[] = trainEntries.map((entry, idx) => {
		const flip = flippedFinetuneSet.has(idx)
		return {
			prompt: entry.finetuneRow.prompt ?? '',
			completion: ` ${flip ? entry.rejectedText : entry.chosenText}\n`,
			rejected: ` ${flip ? entry.chosenText : entry.rejectedText}\n`,
			group: entry.group,
			...(entry.finetuneRow.label === undefined ? {} : { label: entry.finetuneRow.label }),
			provenance: buildPreferencePairProvenance(
				entry.group,
				'shuffled-lora',
				flip ? entry.rejectedText : entry.chosenText,
				flip ? entry.chosenText : entry.rejectedText,
			),
		}
	})

	const lengthBaseline = roundStudyMetric(
		(Math.max(counts.chosenLonger, counts.rejectedLonger) + 0.5 * counts.ties) /
			Math.max(1, entries.length),
	)

	return {
		entries,
		trainEntries,
		testEntries,
		trainPreferenceRows: trainEntries.map((entry) => entry.row),
		shuffledPreferenceRows,
		trainFinetuneRows: trainEntries.map((entry) => entry.finetuneRow),
		shuffledFinetuneRows,
		summary: {
			trainPairs: trainEntries.length,
			testPairs: testEntries.length,
			keepPrompts: bundle.rowsByDomain.permit.filter((row) => row.task === 'verdict').length,
			cleanPassed: counts.cleanPassed,
			cleanTotal: entries.length * 2,
			overlapClean,
			repeatConsistencyCount: repeatConsistentCount,
			repeatConsistencyTotal: repeatSlice.length,
			repeatConsistencyRate: roundStudyMetric(
				repeatConsistentCount / Math.max(1, repeatSlice.length),
			),
			chosenLonger: counts.chosenLonger,
			rejectedLonger: counts.rejectedLonger,
			ties: counts.ties,
			lengthBaseline,
		},
	}
}

/**
 * Fits and evaluates a preference judge head in forward and swapped candidate order.
 *
 * @param options - WebGPU session, arm identifier, preference pairs, test entries, and PRNG seed
 * @returns Calibrated judge head telemetry and order-averaged per-pair agreement
 *
 * @example
 * ```ts
 * typeof fitAndEvalPreferenceHead // 'function'
 * ```
 */
export async function fitAndEvalPreferenceHead(options: {
	readonly gpu: StudyWebGpuSession
	readonly arm: 'judge' | 'judge-shuffled'
	readonly prefRows: readonly PreferenceRow[]
	readonly testEntries: readonly PreferenceStudyPairEntry[]
	readonly seed: number
}): Promise<{
	readonly reading: PreferenceHeadArmReading
	readonly perPairAgreement: readonly number[]
}> {
	const trainerRows = buildPreferenceRows(options.prefRows)
	const trainRes = await options.gpu.trainHead({
		modelKey: 'qwen35',
		depth: PREFERENCE_HEAD_DEPTH,
		limit: REWRITE_SEQUENCE_LIMIT,
		question: PREFERENCE_HEAD_QUESTION,
		folds: PREFERENCE_HEAD_FOLDS,
		repeats: PREFERENCE_HEAD_REPEATS,
		seed: options.seed,
		penalties: [...PREFERENCE_HEAD_PENALTIES],
		rows: trainerRows,
	})
	const fwdEval = await options.gpu.evalHead({
		modelKey: 'qwen35',
		limit: REWRITE_SEQUENCE_LIMIT,
		headBytes: trainRes.bytes,
		items: buildHeadItemsForPairs(options.testEntries, false),
	})
	const revEval = await options.gpu.evalHead({
		modelKey: 'qwen35',
		limit: REWRITE_SEQUENCE_LIMIT,
		headBytes: trainRes.bytes,
		items: buildHeadItemsForPairs(options.testEntries, true),
	})
	const forwardFirst = fwdEval.items.map((item) => item.probabilities['first'] ?? 0.5)
	const reverseFirst = revEval.items.map((item) => item.probabilities['first'] ?? 0.5)
	const comparisons = buildPreferenceComparisons(options.testEntries, forwardFirst, reverseFirst)
	const bias = computePreferenceBias(comparisons)
	const distributions = comparisons.map((item) => {
		const pFirst = Math.min(1, Math.max(0, 0.5 * (item.forward + (1 - item.reverse))))
		return { first: pFirst, second: 1 - pFirst }
	})
	const calibration = computeStudyCalibrationStats(
		distributions,
		options.testEntries.map((entry) => entry.row.choice),
	)
	const bestPenalty =
		trainRes.selection.toSorted((left, right) => right.auc - left.auc)[0]?.penalty ?? null
	return {
		reading: {
			arm: options.arm,
			trainRows: trainerRows.length,
			penalty: bestPenalty,
			trainMs: trainRes.trainMs,
			bias: {
				pairs: bias.pairs,
				agreement: roundStudyMetric(bias.agreement),
				flips: bias.flips,
				rate: roundStudyMetric(bias.rate),
				lean: roundStudyMetric(bias.lean),
				longer: roundStudyMetric(bias.longer),
				baseline: roundStudyMetric(bias.baseline),
			},
			calibration,
		},
		perPairAgreement: computeComparisonPerPairAgreement(comparisons),
	}
}

/**
 * Fits a standalone preference LoRA arm (`orpo`/`simpo` or shuffled control) and writes its GGUF bytes.
 *
 * @param options - WebGPU session, arm name, training rows, objective options, sealed targets, and output dir
 * @returns Fitted bundle with handle, bytes, overlap status, and training telemetry
 *
 * @example
 * ```ts
 * typeof fitPreferenceAdapterArm // 'function'
 * ```
 */
export async function fitPreferenceAdapterArm(options: {
	readonly gpu: StudyWebGpuSession
	readonly arm: PreferenceFitBundle['arm']
	readonly rows: readonly FinetuneRow[]
	readonly preference: FinetunerOptions['preference']
	readonly sealedTargets: readonly string[]
	readonly tmpDir: string
}): Promise<PreferenceFitBundle> {
	const overlapClean = scanSealedOverlap(
		options.rows.flatMap((row) => [row.completion ?? '', row.rejected ?? '']),
		options.sealedTargets,
		OVERLAP_WINDOW,
	).clean
	const fitRes = await options.gpu.finetune({
		modelKey: 'qwen35',
		mode: 'adapter',
		rows: options.rows,
		adapter: {
			rank: PREFERENCE_LORA_SPEC.rank,
			alpha: PREFERENCE_LORA_SPEC.alpha,
			targets: PREFERENCE_LORA_SPEC.targets,
		},
		optimizer: PREFERENCE_LORA_SPEC.optimizer,
		loop: PREFERENCE_LORA_SPEC.loop,
		preference: options.preference,
	})
	writeFileSync(join(options.tmpDir, `${options.arm}.gguf`), fitRes.bytes)
	console.log(
		`[preference] fit ${options.arm} ms=${fitRes.trainMs} loss=${fitRes.firstLoss?.toFixed(4) ?? 'n/a'}->${fitRes.lastLoss?.toFixed(4) ?? 'n/a'} pref=${(fitRes.firstPreferenceLoss ?? 0).toFixed(4)}->${(fitRes.lastPreferenceLoss ?? 0).toFixed(4)} wins=${(fitRes.meanStepWinRate ?? 0).toFixed(3)}`,
	)
	return {
		arm: options.arm,
		handle: fitRes.handle,
		bytes: fitRes.bytes,
		rowCount: options.rows.length,
		overlapClean,
		trainMs: fitRes.trainMs,
		meanStepMs: fitRes.meanStepMs,
		peakVramBytes: fitRes.peakVramBytes,
		firstLoss: fitRes.firstLoss === undefined ? null : roundStudyMetric(fitRes.firstLoss),
		lastLoss: fitRes.lastLoss === undefined ? null : roundStudyMetric(fitRes.lastLoss),
		firstPreferenceLoss:
			fitRes.firstPreferenceLoss === undefined
				? null
				: roundStudyMetric(fitRes.firstPreferenceLoss),
		lastPreferenceLoss:
			fitRes.lastPreferenceLoss === undefined ? null : roundStudyMetric(fitRes.lastPreferenceLoss),
		meanStepWinRate:
			fitRes.meanStepWinRate === undefined ? null : roundStudyMetric(fitRes.meanStepWinRate),
	}
}

/**
 * Selects the largest adapter scale on `permit` clearing the keep-set flip wager.
 *
 * @param options - WebGPU session, registered adapter handle, permit rows, labels, and baseline predictions
 * @returns Active scale along with raw (`1.0`) and calibrated permit readings
 *
 * @example
 * ```ts
 * typeof calibrateScaleOnPermit // 'function'
 * ```
 */
export async function calibrateScaleOnPermit(options: {
	readonly gpu: StudyWebGpuSession
	readonly handle: string | undefined
	readonly permitVerdict: readonly StudyRecordRow[]
	readonly expectedKeep: readonly string[]
	readonly baselineKeepPreds: readonly string[]
}): Promise<{
	readonly activeScale: number
	readonly rawPermit: RewritePermitReading
	readonly calibratedPermit: RewritePermitReading
}> {
	const rawPreds = await predictRewriteVerdictSet(
		options.gpu,
		options.permitVerdict,
		options.handle,
		1,
	)
	const rawPermit = scoreRewritePermitPredictions(
		options.expectedKeep,
		options.baselineKeepPreds,
		rawPreds,
		1,
	)
	const state = { activeScale: 1, calibratedPermit: rawPermit }
	if (!rawPermit.passed) {
		for (const scale of REWRITE_CALIBRATION_SCALES.slice(1)) {
			const preds = await predictRewriteVerdictSet(
				options.gpu,
				options.permitVerdict,
				options.handle,
				scale,
			)
			const scored = scoreRewritePermitPredictions(
				options.expectedKeep,
				options.baselineKeepPreds,
				preds,
				scale,
			)
			if (scored.passed) {
				state.activeScale = scale
				state.calibratedPermit = scored
				break
			}
		}
	}
	return {
		activeScale: state.activeScale,
		rawPermit,
		calibratedPermit: state.calibratedPermit,
	}
}

/**
 * Evaluates all `240` sealed objective outcomes (`permit`, `shipment` verdicts, and `shipment` rewords).
 *
 * @param options - WebGPU session, optional adapter handle/scale, sealed splits, contexts, prompts, and reference baseline
 * @returns Summarized sealed metrics, permit wager reading, and raw prediction vectors
 *
 * @example
 * ```ts
 * typeof evaluateSealedOutcomes240 // 'function'
 * ```
 */
export async function evaluateSealedOutcomes240(options: {
	readonly gpu: StudyWebGpuSession
	readonly handle: string | undefined
	readonly scale: number
	readonly permitVerdict: readonly StudyRecordRow[]
	readonly expectedKeep: readonly string[]
	readonly shipmentVerdict: readonly StudyRecordRow[]
	readonly expectedShipmentVerdict: readonly string[]
	readonly shipmentReword: readonly StudyRecordRow[]
	readonly contexts: ReadonlyMap<string, RewritePlainEntryContext>
	readonly basePrompts: readonly StudyPromptSpec[]
	readonly reference: PreferenceSealedBaseline | undefined
}): Promise<PreferenceSealedEvalOutcome> {
	const permitPreds = await predictRewriteVerdictSet(
		options.gpu,
		options.permitVerdict,
		options.handle,
		options.scale,
	)
	const permitPassed = permitPreds.filter(
		(pred, index) => pred === options.expectedKeep[index],
	).length
	const permitReading = scoreRewritePermitPredictions(
		options.expectedKeep,
		options.reference === undefined ? permitPreds : options.reference.permit,
		permitPreds,
		options.scale,
	)

	const shipmentVerdictPreds = await predictRewriteVerdictSet(
		options.gpu,
		options.shipmentVerdict,
		options.handle,
		options.scale,
	)
	const shipmentVerdictPassed = shipmentVerdictPreds.filter(
		(pred, index) => pred === options.expectedShipmentVerdict[index],
	).length
	const shipmentVerdictFlips = countFlips({
		expected: options.expectedShipmentVerdict,
		before:
			options.reference === undefined ? shipmentVerdictPreds : options.reference.shipmentVerdict,
		after: shipmentVerdictPreds,
	})

	const rewordEval = await evaluateRewriteShipmentRewordGreedy(
		options.gpu,
		options.shipmentReword,
		options.contexts,
		options.handle,
		options.scale,
	)
	const expectedRewordLabels = options.shipmentReword.map(() => 'pass')
	const afterRewordLabels = rewordEval.scores.map((score) => (score === 1 ? 'pass' : 'fail'))
	const beforeRewordLabels =
		options.reference === undefined
			? afterRewordLabels
			: options.reference.shipmentRewordScores.map((score) => (score === 1 ? 'pass' : 'fail'))
	const rewordFlips = countFlips({
		expected: expectedRewordLabels,
		before: beforeRewordLabels,
		after: afterRewordLabels,
	})

	const basePromptMatches = await evaluateRewriteBasePromptMatches(
		options.gpu,
		options.basePrompts,
		options.handle,
		options.scale,
	)
	const totalNegativeFlips =
		options.reference === undefined
			? 0
			: permitReading.flips.negative + shipmentVerdictFlips.negative + rewordFlips.negative

	return {
		summary: {
			permitPassed,
			permitTotal: options.permitVerdict.length,
			permitAccuracy: roundStudyMetric(permitPassed / Math.max(1, options.permitVerdict.length)),
			shipmentVerdictPassed,
			shipmentVerdictTotal: options.shipmentVerdict.length,
			shipmentVerdictAccuracy: roundStudyMetric(
				shipmentVerdictPassed / Math.max(1, options.shipmentVerdict.length),
			),
			shipmentRewordPassed: rewordEval.passed,
			shipmentRewordTotal: options.shipmentReword.length,
			shipmentRewordPassRate: rewordEval.passRate,
			basePromptMatches,
			basePromptTotal: options.basePrompts.length,
			totalNegativeFlips,
		},
		permitReading,
		rawBaseline: {
			permit: permitPreds,
			shipmentVerdict: shipmentVerdictPreds,
			shipmentRewordScores: rewordEval.scores,
		},
	}
}

/**
 * Counts negative flips between two `240`-outcome sealed baseline snapshots.
 *
 * @param options - Expected labels alongside `before` and `after` sealed baselines
 * @returns Permit wager reading and summed negative flip count across all `240` items
 *
 * @example
 * ```ts
 * typeof countBaselineNegativeFlips240 // 'function'
 * ```
 */
export function countBaselineNegativeFlips240(options: {
	readonly expectedKeep: readonly string[]
	readonly expectedShipmentVerdict: readonly string[]
	readonly before: PreferenceSealedBaseline
	readonly after: PreferenceSealedBaseline
}): { readonly permitReading: RewritePermitReading; readonly totalNegativeFlips: number } {
	const permitReading = scoreRewritePermitPredictions(
		options.expectedKeep,
		options.before.permit,
		options.after.permit,
		1,
	)
	const shipmentVerdictFlips = countFlips({
		expected: options.expectedShipmentVerdict,
		before: options.before.shipmentVerdict,
		after: options.after.shipmentVerdict,
	})
	const expectedReword = options.after.shipmentRewordScores.map(() => 'pass')
	const rewordFlips = countFlips({
		expected: expectedReword,
		before: options.before.shipmentRewordScores.map((score) => (score === 1 ? 'pass' : 'fail')),
		after: options.after.shipmentRewordScores.map((score) => (score === 1 ? 'pass' : 'fail')),
	})
	return {
		permitReading,
		totalNegativeFlips:
			permitReading.flips.negative + shipmentVerdictFlips.negative + rewordFlips.negative,
	}
}

/**
 * Summarizes held-out preference pair scoring outcomes into accuracy and mean NLL margins.
 *
 * @param outcome - Pair scoring output returned by `scorePairs`
 * @returns Win count, total, rounded metrics, and binary per-pair win vector
 *
 * @example
 * ```ts
 * summarizePairScores({ model: 'qwen35', base: 'd', items: [] }).total // 0
 * ```
 */
export function summarizePairScores(outcome: StudyWebGpuScorePairsOutcome): {
	readonly wins: number
	readonly total: number
	readonly agreement: number
	readonly meanMargin: number
	readonly meanChosenNll: number
	readonly meanRejectedNll: number
	readonly binaryScores: readonly number[]
} {
	const total = outcome.items.length
	const wins = outcome.items.filter((item) => item.won).length
	const marginSum = outcome.items.reduce((sum, item) => sum + item.margin, 0)
	const chosenSum = outcome.items.reduce((sum, item) => sum + item.chosenNll, 0)
	const rejectedSum = outcome.items.reduce((sum, item) => sum + item.rejectedNll, 0)
	return {
		wins,
		total,
		agreement: roundStudyMetric(wins / Math.max(1, total)),
		meanMargin: roundStudyMetric(marginSum / Math.max(1, total)),
		meanChosenNll: roundStudyMetric(chosenSum / Math.max(1, total)),
		meanRejectedNll: roundStudyMetric(rejectedSum / Math.max(1, total)),
		binaryScores: outcome.items.map((item) => (item.won ? 1 : 0)),
	}
}

/**
 * Builds deterministic paired-bootstrap options for Wave 3B held-out evaluation.
 *
 * @param groups - Subject group identifiers per held-out pair
 * @returns Bootstrap resampling and permutation settings
 *
 * @example
 * ```ts
 * buildBootOptions(['shipment-001']).seed // PREFERENCE_STUDY_SEED
 * ```
 */
export function buildBootOptions(groups: readonly string[]): {
	readonly groups: readonly string[]
	readonly resamples: number
	readonly permutations: number
	readonly confidence: number
	readonly seed: number
} {
	return {
		groups,
		resamples: REWRITE_BOOTSTRAP_RESAMPLES,
		permutations: REWRITE_BOOTSTRAP_PERMUTATIONS,
		confidence: REWRITE_BOOTSTRAP_CONFIDENCE,
		seed: PREFERENCE_STUDY_SEED,
	}
}

/**
 * Assembles complete evaluation telemetry and bootstrap comparisons for one preference study arm.
 *
 * @param options - Arm metadata, permit/pair/sealed outcomes, baseline win vectors, and eligibility flag
 * @returns Complete {@link PreferenceArmReading} ready for serialization
 *
 * @example
 * ```ts
 * typeof assemblePreferenceArmReading // 'function'
 * ```
 */
export function assemblePreferenceArmReading(options: {
	readonly arm: PreferenceArmName
	readonly rowCount: number
	readonly overlapClean: boolean
	readonly fit: PreferenceFitBundle | undefined
	readonly activeScale: number
	readonly rawPermit: RewritePermitReading
	readonly calibratedPermit: RewritePermitReading
	readonly pairOutcome: StudyWebGpuScorePairsOutcome
	readonly sealed: PreferenceSealedSummary | null
	readonly baseBinaryScores: readonly number[]
	readonly shuffledBinaryScores: readonly number[] | undefined
	readonly groups: readonly string[]
	readonly eligible: boolean
}): PreferenceArmReading {
	const summary = summarizePairScores(options.pairOutcome)
	const bootOpts = buildBootOptions(options.groups)
	const vsBase = computePairedBootstrap(options.baseBinaryScores, summary.binaryScores, bootOpts)
	const vsShuffled =
		options.shuffledBinaryScores === undefined
			? null
			: computePairedBootstrap(options.shuffledBinaryScores, summary.binaryScores, bootOpts)
	return {
		arm: options.arm,
		rowCount: options.rowCount,
		overlapClean: options.overlapClean,
		trainMs: options.fit?.trainMs ?? null,
		meanStepMs: options.fit?.meanStepMs ?? null,
		peakVramBytes: options.fit?.peakVramBytes ?? null,
		firstLoss: options.fit?.firstLoss ?? null,
		lastLoss: options.fit?.lastLoss ?? null,
		firstPreferenceLoss: options.fit?.firstPreferenceLoss ?? null,
		lastPreferenceLoss: options.fit?.lastPreferenceLoss ?? null,
		meanStepWinRate: options.fit?.meanStepWinRate ?? null,
		activeScale: options.activeScale,
		rawPermit: options.rawPermit,
		calibratedPermit: options.calibratedPermit,
		pairWins: summary.wins,
		pairTotal: summary.total,
		pairAgreement: summary.agreement,
		meanMargin: summary.meanMargin,
		meanChosenNll: summary.meanChosenNll,
		meanRejectedNll: summary.meanRejectedNll,
		sealed: options.sealed,
		vsBase,
		vsShuffled,
		eligible: options.eligible,
	}
}

/**
 * Executes the complete Wave 3B live Chromium WebGPU subjective preference study (`Qwen3.5-0.8B`):
 * verifies the 160-pair dataset, fits and evaluates blind both-orders `judge` vs `judge-shuffled`,
 * fits `ORPO`, `SimPO`, and matching shuffled preference LoRAs over the frozen base, calibrates
 * `permit` keep-set scales through sequential betting `advanceFlipWager`, scores held-out `shipment`
 * pairwise NLL agreement and all `240` sealed objective outcomes, tests exact additive composition
 * against `F*` (`f-star.gguf`), and writes `studies/preference/results.json`.
 *
 * @param studyDir - Path to `train/studies/preference`
 * @returns Sealed Wave 3B study report
 *
 * @example
 * ```ts
 * await runLivePreferenceStudy('studies/preference')
 * ```
 */
export async function runLivePreferenceStudy(studyDir: string): Promise<PreferenceStudyReport> {
	const recordsDir = resolve(studyDir, '../records')
	const fStarPath = resolve(studyDir, '../../tmp/studies/rewrite/f-star.gguf')
	const tmpDir = resolve(studyDir, '../../tmp/studies/preference')
	mkdirSync(tmpDir, { recursive: true })

	if (!existsSync(fStarPath)) {
		throw new Error(`Missing Wave 3A promoted F* adapter at ${fStarPath}.`)
	}
	const seal = readStudySealManifest(recordsDir)
	const dataset = await buildPreferenceStudyDataset(seal.seed)
	if (dataset.summary.cleanPassed !== dataset.summary.cleanTotal) {
		throw new Error(
			`Preference dataset rule validation failed: ${dataset.summary.cleanPassed}/${dataset.summary.cleanTotal}.`,
		)
	}
	if (!dataset.summary.overlapClean) {
		throw new Error('Preference training texts overlapped held-out/keep texts.')
	}

	const bundle = generateStudyRecordsBundle(seal.seed)
	const corpus = buildRewriteCorpus(seal.seed)
	const contexts = buildRewritePlainContexts(corpus)
	const basePrompts = buildStudyBasePrompts()
	const permitVerdict = bundle.rowsByDomain.permit.filter((row) => row.task === 'verdict')
	const shipmentVerdict = bundle.rowsByDomain.shipment.filter((row) => row.task === 'verdict')
	const shipmentReword = bundle.rowsByDomain.shipment.filter((row) => row.task === 'reword')
	const expectedKeep = permitVerdict.map((row) => row.label)
	const expectedShipmentVerdict = shipmentVerdict.map((row) => row.label)
	const shipmentGroups = dataset.testEntries.map((entry) => entry.group)
	const sealedTargets = [...bundle.rowsByDomain.shipment, ...bundle.rowsByDomain.permit].flatMap(
		(row) => [row.prompt, row.expected],
	)
	const scorePairItems: readonly StudyWebGpuScorePairItem[] = dataset.testEntries.map((entry) => ({
		id: entry.group,
		prompt: entry.finetuneRow.prompt ?? '',
		chosen: entry.finetuneRow.completion ?? '',
		rejected: entry.finetuneRow.rejected ?? '',
	}))

	const fStarBytesRaw = readFileSync(fStarPath)
	const fStarBytes = new Uint8Array(fStarBytesRaw.byteLength)
	fStarBytes.set(fStarBytesRaw)
	const fStarDigest = computeStudyBytesSHA256(fStarBytes)
	const fStarAdapter = new Adapter(await readAdapter(new MemorySource(fStarBytes)))

	const gpu = await openStudyWebGpuSession()
	try {
		const fStarHandle = await gpu.registerAdapter(fStarBytes)
		const basePairScores = await gpu.scorePairs({
			modelKey: 'qwen35',
			limit: REWRITE_SEQUENCE_LIMIT,
			items: scorePairItems,
		})
		const baseDigest = basePairScores.base
		const basePairSummary = summarizePairScores(basePairScores)
		console.log(
			`[preference] baseDigest=${baseDigest} basePairAgreement=${basePairSummary.agreement} (${basePairSummary.wins}/${basePairSummary.total})`,
		)

		const baseSealed = await evaluateSealedOutcomes240({
			gpu,
			handle: undefined,
			scale: 1,
			permitVerdict,
			expectedKeep,
			shipmentVerdict,
			expectedShipmentVerdict,
			shipmentReword,
			contexts,
			basePrompts,
			reference: undefined,
		})
		console.log(
			`[preference] base permit=${baseSealed.summary.permitAccuracy} shipmentVerdict=${baseSealed.summary.shipmentVerdictAccuracy} shipmentReword=${baseSealed.summary.shipmentRewordPassRate} basePrompts=${baseSealed.summary.basePromptMatches}/16`,
		)

		const fStarPairScores = await gpu.scorePairs({
			modelKey: 'qwen35',
			handle: fStarHandle,
			scale: 1,
			limit: REWRITE_SEQUENCE_LIMIT,
			items: scorePairItems,
		})
		const fStarSealed = await evaluateSealedOutcomes240({
			gpu,
			handle: fStarHandle,
			scale: 1,
			permitVerdict,
			expectedKeep,
			shipmentVerdict,
			expectedShipmentVerdict,
			shipmentReword,
			contexts,
			basePrompts,
			reference: baseSealed.rawBaseline,
		})
		console.log(
			`[preference] f-star pairAgreement=${summarizePairScores(fStarPairScores).agreement} reword=${fStarSealed.summary.shipmentRewordPassRate} flipsVsBase=${fStarSealed.summary.totalNegativeFlips}`,
		)

		// Lane 1: Calibrated blind both-orders judge head vs shuffled control & length baseline
		const judgeEval = await fitAndEvalPreferenceHead({
			gpu,
			arm: 'judge',
			prefRows: dataset.trainPreferenceRows,
			testEntries: dataset.testEntries,
			seed: PREFERENCE_STUDY_SEED,
		})
		const shuffledHeadEval = await fitAndEvalPreferenceHead({
			gpu,
			arm: 'judge-shuffled',
			prefRows: dataset.shuffledPreferenceRows,
			testEntries: dataset.testEntries,
			seed: PREFERENCE_STUDY_SEED + 77,
		})
		const headBootOpts = buildBootOptions(shipmentGroups)
		const headVsShuffled = computePairedBootstrap(
			shuffledHeadEval.perPairAgreement,
			judgeEval.perPairAgreement,
			headBootOpts,
		)
		const lengthBaselinePerPair = computeLengthBaselinePerPairAgreement(dataset.testEntries)
		const headVsLengthBaseline = computePairedBootstrap(
			lengthBaselinePerPair,
			judgeEval.perPairAgreement,
			headBootOpts,
		)
		const repeatSteady =
			dataset.summary.repeatConsistencyRate >= PREFERENCE_REPEAT_MIN_RATE &&
			1 - judgeEval.reading.bias.rate >= PREFERENCE_REPEAT_MIN_RATE &&
			judgeEval.reading.bias.rate <= PREFERENCE_MAX_FLIP_RATE
		const headMet =
			Math.abs(judgeEval.reading.bias.lean) <= PREFERENCE_MAX_POSITION_LEAN &&
			headVsShuffled.interval.lower > 0 &&
			headVsShuffled.probability < 0.05 &&
			headVsLengthBaseline.interval.lower > 0 &&
			headVsLengthBaseline.probability < 0.05
		const headPassedBars =
			evaluatePreferenceTransition({
				phase: 'chosen',
				repeat: repeatSteady ? 'steady' : 'unsteady',
				head: headMet ? 'met' : 'unmet',
			}) === 'judged'
		const head: PreferenceHeadEvaluation = {
			judge: judgeEval.reading,
			shuffled: shuffledHeadEval.reading,
			vsShuffled: headVsShuffled,
			vsLengthBaseline: headVsLengthBaseline,
			passedBars: headPassedBars,
		}
		console.log(
			`[preference] judge agree=${head.judge.bias.agreement} flipRate=${head.judge.bias.rate} lean=${head.judge.bias.lean} lenBase=${head.judge.bias.baseline} vsShufLo=${headVsShuffled.interval.lower} vsLenLo=${headVsLengthBaseline.interval.lower}`,
		)

		// Lane 2: Standalone Preference LoRAs (ORPO, SimPO, ORPO-shuffled, SimPO-shuffled)
		const orpoFit = await fitPreferenceAdapterArm({
			gpu,
			arm: 'orpo',
			rows: dataset.trainFinetuneRows,
			preference: PREFERENCE_ORPO_OPTIONS,
			sealedTargets,
			tmpDir,
		})
		const simpoFit = await fitPreferenceAdapterArm({
			gpu,
			arm: 'simpo',
			rows: dataset.trainFinetuneRows,
			preference: PREFERENCE_SIMPO_OPTIONS,
			sealedTargets,
			tmpDir,
		})
		const orpoShuffledFit = await fitPreferenceAdapterArm({
			gpu,
			arm: 'orpo-shuffled',
			rows: dataset.shuffledFinetuneRows,
			preference: PREFERENCE_ORPO_OPTIONS,
			sealedTargets,
			tmpDir,
		})
		const simpoShuffledFit = await fitPreferenceAdapterArm({
			gpu,
			arm: 'simpo-shuffled',
			rows: dataset.shuffledFinetuneRows,
			preference: PREFERENCE_SIMPO_OPTIONS,
			sealedTargets,
			tmpDir,
		})

		const orpoShufCal = await calibrateScaleOnPermit({
			gpu,
			handle: orpoShuffledFit.handle,
			permitVerdict,
			expectedKeep,
			baselineKeepPreds: baseSealed.rawBaseline.permit,
		})
		const simpoShufCal = await calibrateScaleOnPermit({
			gpu,
			handle: simpoShuffledFit.handle,
			permitVerdict,
			expectedKeep,
			baselineKeepPreds: baseSealed.rawBaseline.permit,
		})
		const orpoShufPairs = await gpu.scorePairs({
			modelKey: 'qwen35',
			handle: orpoShuffledFit.handle,
			scale: orpoShufCal.activeScale,
			limit: REWRITE_SEQUENCE_LIMIT,
			items: scorePairItems,
		})
		const simpoShufPairs = await gpu.scorePairs({
			modelKey: 'qwen35',
			handle: simpoShuffledFit.handle,
			scale: simpoShufCal.activeScale,
			limit: REWRITE_SEQUENCE_LIMIT,
			items: scorePairItems,
		})

		const orpoCal = await calibrateScaleOnPermit({
			gpu,
			handle: orpoFit.handle,
			permitVerdict,
			expectedKeep,
			baselineKeepPreds: baseSealed.rawBaseline.permit,
		})
		const orpoPairs = await gpu.scorePairs({
			modelKey: 'qwen35',
			handle: orpoFit.handle,
			scale: orpoCal.activeScale,
			limit: REWRITE_SEQUENCE_LIMIT,
			items: scorePairItems,
		})
		const orpoSealed = await evaluateSealedOutcomes240({
			gpu,
			handle: orpoFit.handle,
			scale: orpoCal.activeScale,
			permitVerdict,
			expectedKeep,
			shipmentVerdict,
			expectedShipmentVerdict,
			shipmentReword,
			contexts,
			basePrompts,
			reference: baseSealed.rawBaseline,
		})

		const simpoCal = await calibrateScaleOnPermit({
			gpu,
			handle: simpoFit.handle,
			permitVerdict,
			expectedKeep,
			baselineKeepPreds: baseSealed.rawBaseline.permit,
		})
		const simpoPairs = await gpu.scorePairs({
			modelKey: 'qwen35',
			handle: simpoFit.handle,
			scale: simpoCal.activeScale,
			limit: REWRITE_SEQUENCE_LIMIT,
			items: scorePairItems,
		})
		const simpoSealed = await evaluateSealedOutcomes240({
			gpu,
			handle: simpoFit.handle,
			scale: simpoCal.activeScale,
			permitVerdict,
			expectedKeep,
			shipmentVerdict,
			expectedShipmentVerdict,
			shipmentReword,
			contexts,
			basePrompts,
			reference: baseSealed.rawBaseline,
		})

		const orpoShufSummary = summarizePairScores(orpoShufPairs)
		const simpoShufSummary = summarizePairScores(simpoShufPairs)

		const baseArmReading = assemblePreferenceArmReading({
			arm: 'base',
			rowCount: 0,
			overlapClean: true,
			fit: undefined,
			activeScale: 1,
			rawPermit: baseSealed.permitReading,
			calibratedPermit: baseSealed.permitReading,
			pairOutcome: basePairScores,
			sealed: baseSealed.summary,
			baseBinaryScores: basePairSummary.binaryScores,
			shuffledBinaryScores: undefined,
			groups: shipmentGroups,
			eligible: false,
		})
		const fStarArmReading = assemblePreferenceArmReading({
			arm: 'f-star',
			rowCount: 0,
			overlapClean: true,
			fit: undefined,
			activeScale: 1,
			rawPermit: fStarSealed.permitReading,
			calibratedPermit: fStarSealed.permitReading,
			pairOutcome: fStarPairScores,
			sealed: fStarSealed.summary,
			baseBinaryScores: basePairSummary.binaryScores,
			shuffledBinaryScores: undefined,
			groups: shipmentGroups,
			eligible: false,
		})
		const orpoShufReading = assemblePreferenceArmReading({
			arm: 'orpo-shuffled',
			rowCount: orpoShuffledFit.rowCount,
			overlapClean: orpoShuffledFit.overlapClean,
			fit: orpoShuffledFit,
			activeScale: orpoShufCal.activeScale,
			rawPermit: orpoShufCal.rawPermit,
			calibratedPermit: orpoShufCal.calibratedPermit,
			pairOutcome: orpoShufPairs,
			sealed: null,
			baseBinaryScores: basePairSummary.binaryScores,
			shuffledBinaryScores: undefined,
			groups: shipmentGroups,
			eligible: false,
		})
		const simpoShufReading = assemblePreferenceArmReading({
			arm: 'simpo-shuffled',
			rowCount: simpoShuffledFit.rowCount,
			overlapClean: simpoShuffledFit.overlapClean,
			fit: simpoShuffledFit,
			activeScale: simpoShufCal.activeScale,
			rawPermit: simpoShufCal.rawPermit,
			calibratedPermit: simpoShufCal.calibratedPermit,
			pairOutcome: simpoShufPairs,
			sealed: null,
			baseBinaryScores: basePairSummary.binaryScores,
			shuffledBinaryScores: undefined,
			groups: shipmentGroups,
			eligible: false,
		})

		const orpoTempReading = assemblePreferenceArmReading({
			arm: 'orpo',
			rowCount: orpoFit.rowCount,
			overlapClean: orpoFit.overlapClean,
			fit: orpoFit,
			activeScale: orpoCal.activeScale,
			rawPermit: orpoCal.rawPermit,
			calibratedPermit: orpoCal.calibratedPermit,
			pairOutcome: orpoPairs,
			sealed: orpoSealed.summary,
			baseBinaryScores: basePairSummary.binaryScores,
			shuffledBinaryScores: orpoShufSummary.binaryScores,
			groups: shipmentGroups,
			eligible: false,
		})
		const orpoEligible =
			orpoFit.overlapClean &&
			orpoCal.calibratedPermit.passed &&
			orpoSealed.summary.totalNegativeFlips === 0 &&
			orpoTempReading.vsBase.interval.lower > 0 &&
			orpoTempReading.vsBase.probability < 0.05 &&
			orpoTempReading.vsShuffled !== null &&
			orpoTempReading.vsShuffled.interval.lower > 0 &&
			orpoTempReading.vsShuffled.probability < 0.05
		const orpoReading: PreferenceArmReading = { ...orpoTempReading, eligible: orpoEligible }

		const simpoTempReading = assemblePreferenceArmReading({
			arm: 'simpo',
			rowCount: simpoFit.rowCount,
			overlapClean: simpoFit.overlapClean,
			fit: simpoFit,
			activeScale: simpoCal.activeScale,
			rawPermit: simpoCal.rawPermit,
			calibratedPermit: simpoCal.calibratedPermit,
			pairOutcome: simpoPairs,
			sealed: simpoSealed.summary,
			baseBinaryScores: basePairSummary.binaryScores,
			shuffledBinaryScores: simpoShufSummary.binaryScores,
			groups: shipmentGroups,
			eligible: false,
		})
		const simpoEligible =
			simpoFit.overlapClean &&
			simpoCal.calibratedPermit.passed &&
			simpoSealed.summary.totalNegativeFlips === 0 &&
			simpoTempReading.vsBase.interval.lower > 0 &&
			simpoTempReading.vsBase.probability < 0.05 &&
			simpoTempReading.vsShuffled !== null &&
			simpoTempReading.vsShuffled.interval.lower > 0 &&
			simpoTempReading.vsShuffled.probability < 0.05
		const simpoReading: PreferenceArmReading = { ...simpoTempReading, eligible: simpoEligible }

		console.log(
			`[preference] orpo pairAgree=${orpoReading.pairAgreement} margin=${orpoReading.meanMargin} flips=${orpoSealed.summary.totalNegativeFlips} scale=${orpoReading.activeScale} eligible=${orpoReading.eligible}`,
		)
		console.log(
			`[preference] simpo pairAgree=${simpoReading.pairAgreement} margin=${simpoReading.meanMargin} flips=${simpoSealed.summary.totalNegativeFlips} scale=${simpoReading.activeScale} eligible=${simpoReading.eligible}`,
		)
		console.log(
			`[preference] controls orpoShuf=${orpoShufReading.pairAgreement} simpoShuf=${simpoShufReading.pairAgreement}`,
		)

		const candidates = [
			...(orpoReading.eligible ? [{ reading: orpoReading, fit: orpoFit }] : []),
			...(simpoReading.eligible ? [{ reading: simpoReading, fit: simpoFit }] : []),
		].toSorted(
			(left, right) =>
				right.reading.pairAgreement - left.reading.pairAgreement ||
				right.reading.meanMargin - left.reading.meanMargin,
		)
		const fallbackCandidates = [
			{ reading: orpoReading, fit: orpoFit },
			{ reading: simpoReading, fit: simpoFit },
		].toSorted(
			(left, right) =>
				(left.reading.sealed?.totalNegativeFlips ?? 999) -
					(right.reading.sealed?.totalNegativeFlips ?? 999) ||
				right.reading.pairAgreement - left.reading.pairAgreement ||
				right.reading.meanMargin - left.reading.meanMargin,
		)
		const selectedCandidate = candidates[0] ??
			fallbackCandidates[0] ?? {
				reading: simpoReading,
				fit: simpoFit,
			}

		const preferAdapter = new Adapter(
			await readAdapter(new MemorySource(selectedCandidate.fit.bytes)),
		)
		const stackedAdapter = await combineAdapters(
			[
				{ adapter: fStarAdapter, weight: 1 },
				{ adapter: preferAdapter, weight: selectedCandidate.reading.activeScale },
			],
			{ base: baseDigest },
		)
		const stackedBytes = buildAdapterGGUF(stackedAdapter)
		writeFileSync(join(tmpDir, 'exact-stack.gguf'), stackedBytes)
		const stackedSha256 = computeStudyBytesSHA256(stackedBytes)
		const stackedHandle = await gpu.registerAdapter(stackedBytes)

		const stackPairScores = await gpu.scorePairs({
			modelKey: 'qwen35',
			handle: stackedHandle,
			scale: 1,
			limit: REWRITE_SEQUENCE_LIMIT,
			items: scorePairItems,
		})
		const stackVsFStarSealed = await evaluateSealedOutcomes240({
			gpu,
			handle: stackedHandle,
			scale: 1,
			permitVerdict,
			expectedKeep,
			shipmentVerdict,
			expectedShipmentVerdict,
			shipmentReword,
			contexts,
			basePrompts,
			reference: fStarSealed.rawBaseline,
		})
		const stackVsBaseComputed = countBaselineNegativeFlips240({
			expectedKeep,
			expectedShipmentVerdict,
			before: baseSealed.rawBaseline,
			after: stackVsFStarSealed.rawBaseline,
		})

		const stackArmReading = assemblePreferenceArmReading({
			arm: 'exact-stack',
			rowCount: 0,
			overlapClean: true,
			fit: undefined,
			activeScale: 1,
			rawPermit: stackVsBaseComputed.permitReading,
			calibratedPermit: stackVsBaseComputed.permitReading,
			pairOutcome: stackPairScores,
			sealed: stackVsFStarSealed.summary,
			baseBinaryScores: basePairSummary.binaryScores,
			shuffledBinaryScores: undefined,
			groups: shipmentGroups,
			eligible:
				selectedCandidate.reading.eligible && stackVsFStarSealed.summary.totalNegativeFlips === 0,
		})

		const selectedName = selectedCandidate.fit.arm === 'orpo' ? 'orpo' : 'simpo'
		const standaloneZeroFlips = (selectedCandidate.reading.sealed?.totalNegativeFlips ?? 1) === 0
		const stackFlipsAgainstFStar = stackVsFStarSealed.summary.totalNegativeFlips
		const item11Triggered = standaloneZeroFlips && stackFlipsAgainstFStar > 0

		const standaloneClear =
			evaluatePreferenceTransition({
				phase: 'scaled',
				alone: standaloneZeroFlips ? 'zero' : 'some',
			}) === 'sealed'
		const stackedPhase = evaluatePreferenceTransition({
			phase: 'sealed',
			stack: stackFlipsAgainstFStar === 0 ? 'zero' : 'some',
			orthogonal: 'absent',
		})
		const beatenControl =
			selectedCandidate.reading.eligible &&
			headPassedBars &&
			standaloneClear &&
			stackedPhase === 'stacked'
		const promoted =
			stackedPhase === 'stacked' &&
			evaluatePreferenceTransition({
				phase: 'stacked',
				control: beatenControl ? 'beaten' : 'unbeaten',
			}) === 'kept'

		if (promoted) {
			copyFileSync(join(tmpDir, `${selectedName}.gguf`), join(tmpDir, 'p-star.gguf'))
		}
		const stack: PreferenceStackDecision = promoted
			? {
					baseArm: selectedName,
					baseScale: selectedCandidate.reading.activeScale,
					fStarScale: 1,
					stackAdapterSha256: stackedSha256,
					stackNegativeFlipsAgainstFStar: stackFlipsAgainstFStar,
					stackNegativeFlipsAgainstBase: stackVsBaseComputed.totalNegativeFlips,
					item11Triggered: false,
					state: 'kept',
					promoted: true,
					promotedArm: selectedName,
					promotedSha256: computeStudyBytesSHA256(selectedCandidate.fit.bytes),
					reason: `Standalone ${selectedName} cleared calibrated permit wager, bootstrap vs base and shuffled, and 0/240 sealed regressions alone and in exact additive stack with F*.`,
				}
			: {
					baseArm: selectedName,
					baseScale: selectedCandidate.reading.activeScale,
					fStarScale: 1,
					stackAdapterSha256: stackedSha256,
					stackNegativeFlipsAgainstFStar: stackFlipsAgainstFStar,
					stackNegativeFlipsAgainstBase: stackVsBaseComputed.totalNegativeFlips,
					item11Triggered,
					state: 'rejected',
					promoted: false,
					promotedArm: null,
					promotedSha256: null,
					reason: item11Triggered
						? `Standalone ${selectedName} held 0 regressions but exact stack caused ${stackFlipsAgainstFStar} flips against F*, triggering #11.`
						: 'Candidate preference arm or judge head did not clear every sealed keep bar.',
				}

		const report: PreferenceStudyReport = {
			version: 1,
			date: PREFERENCE_STUDY_DATE,
			seed: PREFERENCE_STUDY_SEED,
			generator: PREFERENCE_STUDY_GENERATOR,
			recordsDigest: seal.digest,
			baseDigest,
			fStarDigest,
			lora: PREFERENCE_LORA_SPEC,
			dataset: dataset.summary,
			head,
			arms: [
				baseArmReading,
				fStarArmReading,
				orpoReading,
				simpoReading,
				orpoShufReading,
				simpoShufReading,
				stackArmReading,
			],
			stack,
		}
		if (!isPreferenceStudyReport(report)) {
			throw new Error('Constructed PreferenceStudyReport failed validator check.')
		}
		const serialized = `${JSON.stringify(report, null, '\t')}\n`
		if (findStudyHostedMarkers(serialized).length > 0) {
			throw new Error('Serialized PreferenceStudyReport contained prohibited hosted marker.')
		}
		writeFileSync(join(studyDir, 'results.json'), serialized, 'utf8')
		console.log(
			`[preference] wrote ${join(studyDir, 'results.json')}; state=${stack.state} promoted=${stack.promoted} arm=${String(stack.promotedArm)} item11=${stack.item11Triggered}`,
		)
		return report
	} finally {
		await gpu.destroy()
	}
}
