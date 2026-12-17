import type { Digest } from '@orkestrel/infer'
import type {
	CorrectionCandidate,
	CorrectionPrompt,
	FinetuneRow,
	ProvenanceRow,
} from '@orkestrel/train'
import type { StudyHoldoutRow } from '../holdout/index.ts'
import type { StudyGeneratedBundle, StudyRecordLabel, StudyRecordRow } from '../records/index.ts'
import type { StudyWebGpuSession } from '../shared/index.ts'
import type {
	CorrectionHoldoutDomainSummary,
	CorrectionHoldoutSummary,
	CorrectionLiveRoundSummary,
	CorrectionModelHandle,
	CorrectionPlantedControlSummary,
	CorrectionRecipe,
	CorrectionStudyReport,
	ShipmentGroundTruth,
} from './types.ts'
import { isArray, isRecord, isString, parseJSON, seededRandom } from '@orkestrel/contract'
import { isInferError } from '@orkestrel/infer'
import { createNarrator } from '@orkestrel/interpret'
import { createLogicalReasoner } from '@orkestrel/reason'
import {
	advanceFlipWager,
	checkRowProvenance,
	countFlips,
	executeCheckedCorrection,
	FLIP_WAGER_START,
	isFinetuneRow,
} from '@orkestrel/train'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import {
	generateStudyHoldoutBundle,
	readStudyHoldoutFiles,
	readStudyHoldoutSealManifest,
	verifyStudyHoldoutSeal,
} from '../holdout/index.ts'
import {
	buildStudyDomainSpecs,
	buildStudySubject,
	generateStudyRecordsBundle,
	parseStudyVerdictOutput,
	readStudySealManifest,
	STUDY_RECORDS_TRAIN_DOMAINS,
} from '../records/index.ts'
import {
	computeStudyTextSHA256,
	openStudyWebGpuSession,
	roundStudyMetric,
} from '../shared/index.ts'
import {
	CORRECTION_ANCHOR_RATIO,
	CORRECTION_DEFAULT_PROVENANCE,
	CORRECTION_FLIP_WAGER_ALPHA,
	CORRECTION_KEEP_FLIP_LIMIT,
	CORRECTION_LORA_SPEC,
	CORRECTION_RECIPES,
	CORRECTION_ROLLOUT_MODES,
	CORRECTION_SEQUENCE_LIMIT,
	CORRECTION_STUDY_DATE,
	CORRECTION_STUDY_SEED,
} from './constants.ts'

/** Reconstructs `@orkestrel/reason` definitions, subjects, and `Narrator` instances for all `shipment` groups. */
export function buildShipmentGroundTruthMap(
	seed: number,
): ReadonlyMap<string, ShipmentGroundTruth> {
	const specs = buildStudyDomainSpecs()
	const shipmentOffset = specs.findIndex((spec) => spec.domain === 'shipment')
	const spec = specs[shipmentOffset]
	if (shipmentOffset < 0 || spec === undefined) {
		throw new Error('Missing shipment specification in buildStudyDomainSpecs().')
	}
	const reasoner = createLogicalReasoner()
	const narrator = createNarrator({ glossary: spec.glossary })
	const random = seededRandom(seed + (shipmentOffset + 1) * 1009)
	const map = new Map<string, ShipmentGroundTruth>()
	for (const index of Array.from({ length: spec.subjects }, (_, idx) => idx)) {
		const target: StudyRecordLabel = index % 2 === 0 ? 'met' : 'unmet'
		const subject = buildStudySubject('shipment', index, target, random)
		const result = reasoner.reason(subject, spec.definition)
		if (result.reasoning !== 'logical' || !result.success || result.conclusion !== target) {
			throw new Error(`Shipment subject ${index} failed logical verification.`)
		}
		const group = `shipment-${String(index + 1).padStart(3, '0')}`
		map.set(group, {
			group,
			definition: spec.definition,
			subject,
			result,
			narrator,
			expectedVerdict: target,
		})
	}
	return map
}

/** Partitions 40 `shipment` subject groups into completely disjoint `s1`, `s2`, `sVal`, and `sFinal` slices. */
export function partitionShipmentRows(shipmentRows: readonly StudyRecordRow[]): {
	readonly s1: readonly StudyRecordRow[]
	readonly s2: readonly StudyRecordRow[]
	readonly sVal: readonly StudyRecordRow[]
	readonly sFinal: readonly StudyRecordRow[]
	readonly s1Groups: readonly string[]
	readonly s2Groups: readonly string[]
	readonly sValGroups: readonly string[]
	readonly sFinalGroups: readonly string[]
} {
	const groups = [...new Set(shipmentRows.map((row) => row.group))].toSorted()
	const s1Groups = groups.slice(0, 10)
	const s2Groups = groups.slice(10, 20)
	const sValGroups = groups.slice(20, 28)
	const sFinalGroups = groups.slice(28, 40)

	const s1Set = new Set(s1Groups)
	const s2Set = new Set(s2Groups)
	const sValSet = new Set(sValGroups)
	const sFinalSet = new Set(sFinalGroups)

	return {
		s1: shipmentRows.filter((row) => s1Set.has(row.group)),
		s2: shipmentRows.filter((row) => s2Set.has(row.group)),
		sVal: shipmentRows.filter((row) => sValSet.has(row.group)),
		sFinal: shipmentRows.filter((row) => sFinalSet.has(row.group)),
		s1Groups,
		s2Groups,
		sValGroups,
		sFinalGroups,
	}
}

/** Converts `berth+loan+lease` `verdict` + `reword` rows into verified anchor `FinetuneRow` records. */
export function buildRecordsAnchorRows(bundle: StudyGeneratedBundle): readonly FinetuneRow[] {
	const rows = STUDY_RECORDS_TRAIN_DOMAINS.flatMap((domain) => bundle.rowsByDomain[domain]).map(
		(row) => {
			checkRowProvenance(row.provenance)
			const built: FinetuneRow = {
				prompt: row.prompt,
				completion: row.task === 'verdict' ? ` ${row.expected}` : ` ${row.expected}\n`,
				group: row.group,
				label: row.label,
				provenance: row.provenance,
			}
			if (!isFinetuneRow(built)) {
				throw new Error(`Invalid anchor FinetuneRow for ${row.id}.`)
			}
			return built
		},
	)
	return rows
}

/** Checks one sampled `shipment` completion with strict no-`<think>`, `@orkestrel/reason`, and `Narrator.verify`. */
export function checkShipmentCandidate(options: {
	readonly row: StudyRecordRow
	readonly completion: string
	readonly groundTruth: ShipmentGroundTruth
}): { readonly passed: boolean; readonly thinkDetected: boolean } {
	const { row, completion, groundTruth } = options
	if (completion.includes('<think>')) {
		return { passed: false, thinkDetected: true }
	}
	const trimmed = completion.trim()
	if (trimmed.length === 0) {
		return { passed: false, thinkDetected: false }
	}
	if (row.task === 'verdict') {
		const parsed = parseStudyVerdictOutput(trimmed)
		return {
			passed: parsed !== null && parsed === groundTruth.expectedVerdict,
			thinkDetected: false,
		}
	}
	const verify = groundTruth.narrator.verify(trimmed, groundTruth.definition, groundTruth.result, {
		subject: groundTruth.subject,
		labels: true,
	})
	return {
		passed: verify.passed && trimmed.length <= 360 && !trimmed.includes('\n'),
		thinkDetected: false,
	}
}

/** Normalizes an accepted completion for storage inside a `FinetuneRow`. */
export function normalizeAcceptedCompletion(
	task: 'verdict' | 'reword',
	completion: string,
): string {
	const clean = completion.trim()
	return task === 'verdict' ? ` ${clean}` : ` ${clean}\n`
}

/** Builds checked `CorrectionPrompt` descriptors across `S_1` + `S_2`, labelling verdict rows for balanced admission. */
export function buildCorrectionPromptSpecs(
	rows: readonly StudyRecordRow[],
): readonly CorrectionPrompt[] {
	return rows.map((row) => ({
		prompt: row.prompt,
		group: row.group,
		...(row.task === 'verdict' ? { label: row.label } : {}),
	}))
}

/** Probes `executeCheckedCorrection` with a deliberately mismatched `fit()` base digest expecting `BINDING`. */
export async function probeCorrectionBindingMismatch(options: {
	readonly baseDigest: Digest
	readonly wrongBaseDigest: Digest
	readonly anchors: readonly FinetuneRow[]
	readonly prompts: readonly CorrectionPrompt[]
	readonly provenance: ProvenanceRow['provenance'] & { readonly digest: string }
	readonly keepExpected: readonly string[]
}): Promise<{ readonly code: string | null }> {
	try {
		await executeCheckedCorrection({
			base: options.baseDigest,
			initial: 'initial-model',
			anchors: options.anchors,
			prompts: options.prompts,
			provenance: options.provenance,
			rounds: 1,
			seed: CORRECTION_STUDY_SEED,
			sample: () => [{ index: 0, completion: ' met' }],
			check: () => true,
			fit: async () => ({ model: 'unpinned-candidate', base: options.wrongBaseDigest }),
			keep: {
				expected: options.keepExpected,
				wager: { alpha: CORRECTION_FLIP_WAGER_ALPHA },
				limit: CORRECTION_KEEP_FLIP_LIMIT,
				predict: () => options.keepExpected,
			},
			unseen: {
				score: (model) => (model === 'initial-model' ? 0.5 : 0.9),
			},
		})
		return { code: null }
	} catch (error) {
		return { code: isInferError(error) ? error.code : null }
	}
}

/** Executes the 4 planted falsification controls through shipped `executeCheckedCorrection`. */
export async function runPlantedCorrectionControls(
	baseDigest: Digest,
): Promise<readonly CorrectionPlantedControlSummary[]> {
	const keepExpected = Array.from({ length: 160 }, (_, idx) => (idx % 2 === 0 ? 'met' : 'unmet'))
	const anchorProv = {
		...CORRECTION_DEFAULT_PROVENANCE,
		digest: computeStudyTextSHA256('planted-anchor'),
	}
	const anchors: readonly FinetuneRow[] = [
		{
			prompt: 'Check rule A. Verdict:',
			completion: ' met',
			group: 'anchor-1',
			label: 'met',
			provenance: anchorProv,
		},
	]
	const prompts: readonly CorrectionPrompt[] = [
		{ prompt: 'Check rule B. Verdict:', group: 'probe-1', label: 'met' },
	]
	const defaultProv = {
		...CORRECTION_DEFAULT_PROVENANCE,
		date: CORRECTION_STUDY_DATE,
		digest: computeStudyTextSHA256('planted-candidate'),
	}

	// Control 1: Keep-set negative flips trigger anytime wager + flips limit rejection and retain initial model.
	const wagerResult = await executeCheckedCorrection({
		base: baseDigest,
		initial: 'initial-model',
		anchors,
		prompts,
		provenance: defaultProv,
		rounds: 1,
		seed: CORRECTION_STUDY_SEED,
		sample: () => [{ index: 0, completion: ' met' }],
		check: () => true,
		fit: async (_rows, base) => ({ model: 'corrupted-candidate', base }),
		keep: {
			expected: keepExpected,
			wager: { alpha: CORRECTION_FLIP_WAGER_ALPHA },
			limit: CORRECTION_KEEP_FLIP_LIMIT,
			predict: (model) =>
				model === 'initial-model'
					? keepExpected
					: keepExpected.map((val, idx) => (idx < 25 ? (val === 'met' ? 'unmet' : 'met') : val)),
		},
		unseen: {
			score: (model) => (model === 'initial-model' ? 0.5 : 0.9),
		},
	})
	const wagerRound = wagerResult.rounds[0]
	const wagerPassed =
		wagerRound?.accepted === false &&
		(wagerRound.reason === 'wager' || wagerRound.reason === 'flips') &&
		wagerResult.promotions === 0 &&
		wagerResult.model === 'initial-model'

	// Control 2: Wrong base digest returned from fit refuses with InferError code 'BINDING'.
	const wrongBaseDigest = baseDigest.startsWith('0')
		? `1${baseDigest.slice(1)}`
		: `0${baseDigest.slice(1)}`
	const bindingOutcome = await probeCorrectionBindingMismatch({
		baseDigest,
		wrongBaseDigest,
		anchors,
		prompts,
		provenance: defaultProv,
		keepExpected,
	})

	// Control 3: Zero admitted candidates stops round cleanly with reason 'empty' and retains initial model.
	const emptyResult = await executeCheckedCorrection({
		base: baseDigest,
		initial: 'initial-model',
		anchors,
		prompts,
		provenance: defaultProv,
		rounds: 1,
		seed: CORRECTION_STUDY_SEED,
		sample: () => [{ index: 0, completion: '<think> bad completion' }],
		check: () => false,
		fit: async (_rows, base) => ({ model: 'never-reached', base }),
		keep: {
			expected: keepExpected,
			wager: { alpha: CORRECTION_FLIP_WAGER_ALPHA },
			limit: CORRECTION_KEEP_FLIP_LIMIT,
			predict: () => keepExpected,
		},
		unseen: {
			score: () => 0.5,
		},
	})
	const emptyRound = emptyResult.rounds[0]
	const emptyPassed =
		emptyRound?.accepted === false &&
		emptyRound.reason === 'empty' &&
		emptyRound.admitted === 0 &&
		emptyResult.promotions === 0 &&
		emptyResult.model === 'initial-model'

	// Control 4: Exhausting all fallback recipes retains the initial model and records full attempt count.
	const recipeExhaustionResult = await executeCheckedCorrection<string, string, CorrectionRecipe>({
		base: baseDigest,
		initial: 'initial-model',
		anchors,
		prompts,
		provenance: defaultProv,
		rounds: 1,
		seed: CORRECTION_STUDY_SEED,
		recipes: CORRECTION_RECIPES,
		sample: () => [{ index: 0, completion: ' met' }],
		check: () => true,
		fit: async (_rows, base, _round, _signal, recipe) => ({
			model: `exhausted-${recipe?.scale ?? 0}`,
			base,
		}),
		keep: {
			expected: keepExpected,
			wager: { alpha: CORRECTION_FLIP_WAGER_ALPHA },
			limit: CORRECTION_KEEP_FLIP_LIMIT,
			predict: (model) =>
				model === 'initial-model'
					? keepExpected
					: keepExpected.map((val, idx) => (idx < 10 ? (val === 'met' ? 'unmet' : 'met') : val)),
		},
		unseen: {
			score: (model) => (model === 'initial-model' ? 0.5 : 0.8),
		},
	})
	const exhaustionRound = recipeExhaustionResult.rounds[0]
	const finalRecipe = CORRECTION_RECIPES[CORRECTION_RECIPES.length - 1]
	const exhaustionPassed =
		exhaustionRound?.accepted === false &&
		exhaustionRound.attempts === CORRECTION_RECIPES.length &&
		exhaustionRound.recipe?.rate === finalRecipe?.rate &&
		exhaustionRound.recipe?.scale === finalRecipe?.scale &&
		recipeExhaustionResult.promotions === 0 &&
		recipeExhaustionResult.model === 'initial-model'

	return [
		{
			name: 'wager-flips-rejection',
			passed: wagerPassed,
			observedCode: null,
			observedReason: wagerRound?.reason ?? null,
			promotions: wagerResult.promotions,
			retainedInitialModel: wagerResult.model === 'initial-model',
			detail: `25 negative keep-set flips triggered ${wagerRound?.reason ?? 'none'} rejection (wagerRejected=${String(wagerRound?.wager?.rejected)}).`,
		},
		{
			name: 'binding-mismatch-refusal',
			passed: bindingOutcome.code === 'BINDING',
			observedCode: bindingOutcome.code,
			observedReason: null,
			promotions: 0,
			retainedInitialModel: true,
			detail: `Unpinned fit base refused with InferError code ${String(bindingOutcome.code)}.`,
		},
		{
			name: 'empty-batch-stop',
			passed: emptyPassed,
			observedCode: null,
			observedReason: emptyRound?.reason ?? null,
			promotions: emptyResult.promotions,
			retainedInitialModel: emptyResult.model === 'initial-model',
			detail: `All candidates refused by checker; round recorded reason=${String(emptyRound?.reason)} admitted=${String(emptyRound?.admitted)}.`,
		},
		{
			name: 'recipe-exhaustion-retention',
			passed: exhaustionPassed,
			observedCode: null,
			observedReason: exhaustionRound?.reason ?? null,
			promotions: recipeExhaustionResult.promotions,
			retainedInitialModel: recipeExhaustionResult.model === 'initial-model',
			detail: `Exhausted ${String(exhaustionRound?.attempts)} recipes (final scale=${String(exhaustionRound?.recipe?.scale)}) and retained initial model.`,
		},
	]
}

/** Resolves the temporary output directory for `studies/correction` artifacts. */
export function resolveCorrectionTmpDir(studyDir: string): string {
	return resolve(studyDir, '../../tmp/studies/correction')
}

/** Evaluates all `shipment` (`S_val` or `S_final`) items on WebGPU under an optional scaled adapter handle. */
export async function evaluateCorrectionSlice(
	gpu: StudyWebGpuSession,
	groundTruthMap: ReadonlyMap<string, ShipmentGroundTruth>,
	model: CorrectionModelHandle,
	rows: readonly StudyRecordRow[],
): Promise<{
	readonly score: number
	readonly verdictAccuracy: number
	readonly rewordPassRate: number
	readonly thinkLeakRate: number
}> {
	const gen = await gpu.generate({
		modelKey: 'qwen35',
		...(model === undefined ? {} : { handle: model.handle, scale: model.scale }),
		limit: CORRECTION_SEQUENCE_LIMIT,
		items: rows.map((row) => ({
			id: row.id,
			prompt: row.prompt,
			maxTokens: row.task === 'verdict' ? 6 : 88,
			...(row.task === 'verdict' ? { stopPattern: '\\n' } : {}),
			temperature: 0,
		})),
	})
	const results = gen.items.map(
		(
			item,
			idx,
		): {
			readonly task: 'verdict' | 'reword'
			readonly passed: boolean
			readonly thinkDetected: boolean
		} => {
			const row = rows[idx]
			const gt = row === undefined ? undefined : groundTruthMap.get(row.group)
			if (row === undefined || gt === undefined) {
				return { task: 'verdict', passed: false, thinkDetected: false }
			}
			const checked = checkShipmentCandidate({ row, completion: item.text, groundTruth: gt })
			return {
				task: row.task,
				passed: checked.passed,
				thinkDetected: checked.thinkDetected,
			}
		},
	)
	const verdictItems = results.filter((r) => r.task === 'verdict')
	const rewordItems = results.filter((r) => r.task === 'reword')
	const verdictAccuracy =
		verdictItems.filter((r) => r.passed).length / Math.max(1, verdictItems.length)
	const rewordPassRate =
		rewordItems.filter((r) => r.passed).length / Math.max(1, rewordItems.length)
	const thinkLeakRate = results.filter((r) => r.thinkDetected).length / Math.max(1, results.length)
	return {
		score: roundStudyMetric(0.5 * verdictAccuracy + 0.5 * rewordPassRate),
		verdictAccuracy: roundStudyMetric(verdictAccuracy),
		rewordPassRate: roundStudyMetric(rewordPassRate),
		thinkLeakRate: roundStudyMetric(thinkLeakRate),
	}
}

/** Evaluates binary verdict prompts (`permit` or `holdout`) using greedy WebGPU decoding. */
export async function predictCorrectionVerdictRows(
	gpu: StudyWebGpuSession,
	verdictRows: ReadonlyArray<{ readonly id: string; readonly prompt: string }>,
	model: CorrectionModelHandle,
): Promise<readonly string[]> {
	const gen = await gpu.generate({
		modelKey: 'qwen35',
		...(model === undefined ? {} : { handle: model.handle, scale: model.scale }),
		limit: CORRECTION_SEQUENCE_LIMIT,
		items: verdictRows.map((row) => ({
			id: row.id,
			prompt: row.prompt,
			maxTokens: 6,
			stopPattern: '\\n',
			temperature: 0,
		})),
	})
	return gen.items.map((item) => {
		const trimmed = item.text.trim().toLowerCase()
		if (trimmed.includes('<think>')) return 'think'
		const word = trimmed.match(/\b(met|unmet)\b/iu)?.[1]?.toLowerCase()
		return word ?? 'unparseable'
	})
}

/** Evaluates all `permit` keep-set verdict prompts (`N = 160`) using greedy WebGPU decoding. */
export async function predictCorrectionKeepSet(
	gpu: StudyWebGpuSession,
	permitVerdict: readonly StudyRecordRow[],
	model: CorrectionModelHandle,
): Promise<readonly string[]> {
	return predictCorrectionVerdictRows(gpu, permitVerdict, model)
}

/** Summarizes baseline-vs-final accuracy and negative flips over one sealed `studies/holdout/` domain verdict set. */
export async function evaluateCorrectionHoldoutDomain(
	gpu: StudyWebGpuSession,
	rows: readonly StudyHoldoutRow[],
	baselinePreds: readonly string[],
	finalModel: CorrectionModelHandle,
): Promise<CorrectionHoldoutDomainSummary> {
	const verdictRows = rows.filter((row) => row.task === 'verdict')
	const expected = verdictRows.map((row) => row.label)
	const after = await predictCorrectionVerdictRows(gpu, verdictRows, finalModel)
	const baselineCorrect = baselinePreds.filter((pred, idx) => pred === expected[idx]).length
	const finalCorrect = after.filter((pred, idx) => pred === expected[idx]).length
	const flips = countFlips({ expected, before: baselinePreds, after })
	return {
		count: verdictRows.length,
		baselineAccuracy: roundStudyMetric(baselineCorrect / Math.max(1, verdictRows.length)),
		finalAccuracy: roundStudyMetric(finalCorrect / Math.max(1, verdictRows.length)),
		flips,
	}
}

/** Resolves the Qwen3.5 GGUF digest from `results.json` or `studies/records/headroom.json` for offline controls. */
export function resolveControlsBaseDigest(studyDir: string): string {
	const resultsPath = join(studyDir, 'results.json')
	if (existsSync(resultsPath)) {
		const parsed = parseJSON(readFileSync(resultsPath, 'utf8'))
		if (isRecord(parsed) && isString(parsed['baseDigest'])) {
			return parsed['baseDigest']
		}
	}
	const headroomPath = resolve(studyDir, '../records/headroom.json')
	if (existsSync(headroomPath)) {
		const headroom = parseJSON(readFileSync(headroomPath, 'utf8'))
		if (
			isRecord(headroom) &&
			isArray(headroom['models']) &&
			isRecord(headroom['models'][1]) &&
			isString(headroom['models'][1]['digest'])
		) {
			return headroom['models'][1]['digest']
		}
	}
	throw new Error('Cannot resolve baseDigest from results.json or studies/records/headroom.json.')
}

/** Executes the full 2-round WebGPU `executeCheckedCorrection` study and planted controls. */
export async function runLiveCorrectionStudy(studyDir: string): Promise<CorrectionStudyReport> {
	const recordsDir = resolve(studyDir, '../records')
	const tmpDir = resolveCorrectionTmpDir(studyDir)
	mkdirSync(tmpDir, { recursive: true })

	const seal = readStudySealManifest(recordsDir)
	const bundle = generateStudyRecordsBundle(seal.seed)
	const groundTruthMap = buildShipmentGroundTruthMap(seal.seed)
	const anchors = buildRecordsAnchorRows(bundle)

	const shipmentRows = bundle.rowsByDomain.shipment
	const { s1, s2, sVal, sFinal, s1Groups, s2Groups, sValGroups, sFinalGroups } =
		partitionShipmentRows(shipmentRows)

	const permitVerdict = bundle.rowsByDomain.permit.filter((row) => row.task === 'verdict')
	const expectedKeep = permitVerdict.map((row) => row.label)

	// Prompts list is S_1 followed by S_2 so round 1 samples [0..s1.length) and round 2 samples [s1.length..).
	const allRoundRows = [...s1, ...s2]
	const prompts = buildCorrectionPromptSpecs(allRoundRows)

	const defaultProvenance = {
		...CORRECTION_DEFAULT_PROVENANCE,
		digest: computeStudyTextSHA256(`${seal.digest}:shipment-checked`),
	}

	const holdoutDir = resolve(studyDir, '../holdout')
	const holdoutSeal = readStudyHoldoutSealManifest(holdoutDir)
	const holdoutViolations = verifyStudyHoldoutSeal(
		holdoutSeal,
		readStudyHoldoutFiles(holdoutDir, holdoutSeal),
	)
	if (holdoutViolations.length > 0) {
		throw new Error(`Holdout seal check failed: ${holdoutViolations.join(' ')}`)
	}
	const holdoutBundle = generateStudyHoldoutBundle(holdoutSeal.seed)
	const holdoutAuditVerdicts = holdoutBundle.rows.audit.filter((row) => row.task === 'verdict')
	const holdoutFreightVerdicts = holdoutBundle.rows.freight.filter((row) => row.task === 'verdict')

	const gpu = await openStudyWebGpuSession()
	try {
		const cachedFits = new Map<
			string,
			{
				readonly handle: string
				readonly base: Digest
				readonly bytes: Uint8Array<ArrayBuffer>
				readonly admittedVerdict: number
				readonly admittedReword: number
				readonly refitTrainMs: number
				readonly peakVramBytes: number | null
				readonly meanStepMs: number | null
			}
		>()
		const roundFitTelemetry = new Map<
			number,
			{
				readonly admittedVerdict: number
				readonly admittedReword: number
				readonly refitTrainMs: number
				readonly peakVramBytes: number | null
				readonly meanStepMs: number | null
			}
		>()
		const taskByPrompt = new Map<string, 'verdict' | 'reword'>()
		for (const row of allRoundRows) {
			taskByPrompt.set(row.prompt, row.task)
		}

		// Measure true base digest on a single WebGPU generation probe before starting baseline sweeps.
		const probe = await gpu.generate({
			modelKey: 'qwen35',
			limit: CORRECTION_SEQUENCE_LIMIT,
			items: [{ id: 'base-probe', prompt: '7 + 8 =', maxTokens: 4, temperature: 0 }],
		})
		const liveBaseDigest = probe.base
		console.log(`[correction] baseDigest=${liveBaseDigest} baseline eval start`)

		const baselineKeepPreds = await predictCorrectionKeepSet(gpu, permitVerdict, undefined)
		const baselineKeepAcc =
			baselineKeepPreds.filter((pred, idx) => pred === expectedKeep[idx]).length /
			Math.max(1, expectedKeep.length)
		const baselineVal = await evaluateCorrectionSlice(gpu, groundTruthMap, undefined, sVal)
		const baselineFinal = await evaluateCorrectionSlice(gpu, groundTruthMap, undefined, sFinal)
		const baselineHoldoutAuditPreds = await predictCorrectionVerdictRows(
			gpu,
			holdoutAuditVerdicts,
			undefined,
		)
		const baselineHoldoutFreightPreds = await predictCorrectionVerdictRows(
			gpu,
			holdoutFreightVerdicts,
			undefined,
		)
		console.log(
			`[correction] baseline permitAcc=${roundStudyMetric(baselineKeepAcc)} val=${baselineVal.score} final=${baselineFinal.score}`,
		)

		const correctionResult = await executeCheckedCorrection<
			CorrectionModelHandle,
			string,
			CorrectionRecipe
		>({
			base: liveBaseDigest,
			initial: undefined,
			anchors,
			prompts,
			provenance: defaultProvenance,
			rounds: 2,
			seed: CORRECTION_STUDY_SEED,
			balance: true,
			ratio: CORRECTION_ANCHOR_RATIO,
			recipes: CORRECTION_RECIPES,
			sample: async (activeModel, _allPrompts, round) => {
				const sliceRows = round === 1 ? s1 : s2
				const offset = round === 1 ? 0 : s1.length
				const sliceName = round === 1 ? 'S_1' : 'S_2'
				const candidates: CorrectionCandidate[] = []
				const seenKeys = new Set<string>()
				for (const mode of CORRECTION_ROLLOUT_MODES) {
					const seedVal =
						mode.seedOffset === null
							? undefined
							: CORRECTION_STUDY_SEED + round * 1000 + mode.seedOffset
					const gen = await gpu.generate({
						modelKey: 'qwen35',
						...(activeModel === undefined
							? {}
							: { handle: activeModel.handle, scale: activeModel.scale }),
						limit: CORRECTION_SEQUENCE_LIMIT,
						items: sliceRows.map((row) => ({
							id: `${row.id}-r${round}-${mode.seedOffset ?? 'g'}`,
							prompt: row.prompt,
							maxTokens: row.task === 'verdict' ? 6 : 88,
							...(row.task === 'verdict' ? { stopPattern: '\\n' } : {}),
							temperature: mode.temperature,
							...(mode.topK === undefined ? {} : { topK: mode.topK }),
							...(seedVal === undefined ? {} : { seed: seedVal }),
						})),
					})
					for (const [idx, item] of gen.items.entries()) {
						const row = sliceRows[idx]
						if (row === undefined) continue
						const gt = groundTruthMap.get(row.group)
						if (gt === undefined) continue
						const checked = checkShipmentCandidate({
							row,
							completion: item.text,
							groundTruth: gt,
						})
						const normalized = checked.passed
							? normalizeAcceptedCompletion(row.task, item.text)
							: item.text
						const dedupKey = `${offset + idx}:${normalized}`
						if (seenKeys.has(dedupKey)) continue
						seenKeys.add(dedupKey)
						const rowDigest = computeStudyTextSHA256(
							JSON.stringify({ id: row.id, round, text: item.text }),
						)
						candidates.push({
							index: offset + idx,
							completion: normalized,
							provenance: {
								...CORRECTION_DEFAULT_PROVENANCE,
								digest: rowDigest,
							},
						})
					}
				}
				console.log(
					`[correction] round ${round} sampled ${candidates.length} candidates on ${sliceName}`,
				)
				return candidates
			},
			check: (candidate, prompt) => {
				const row = allRoundRows[candidate.index]
				if (row === undefined || row.prompt !== prompt.prompt || row.group !== prompt.group) {
					return false
				}
				const gt = groundTruthMap.get(row.group)
				if (gt === undefined) return false
				return checkShipmentCandidate({ row, completion: candidate.completion, groundTruth: gt })
					.passed
			},
			fit: async (rows, _pinnedBase, round, _signal, recipe) => {
				const rate = recipe?.rate ?? CORRECTION_LORA_SPEC.optimizer.rate
				const scale = recipe?.scale ?? 1
				const cacheKey = `${round}:${rate}`
				const existing = cachedFits.get(cacheKey)
				if (existing !== undefined) {
					roundFitTelemetry.set(round, {
						admittedVerdict: existing.admittedVerdict,
						admittedReword: existing.admittedReword,
						refitTrainMs: existing.refitTrainMs,
						peakVramBytes: existing.peakVramBytes,
						meanStepMs: existing.meanStepMs,
					})
					console.log(`[correction] round ${round} reusing cached rate=${rate} at scale=${scale}`)
					return { model: { handle: existing.handle, scale }, base: existing.base }
				}
				// Always refits a fresh rank-8 LoRA directly from the pinned base (never stacking adapters).
				const fitRes = await gpu.finetune({
					modelKey: 'qwen35',
					mode: 'adapter',
					rows,
					adapter: {
						rank: CORRECTION_LORA_SPEC.rank,
						alpha: CORRECTION_LORA_SPEC.alpha,
						targets: CORRECTION_LORA_SPEC.targets,
					},
					optimizer: {
						...CORRECTION_LORA_SPEC.optimizer,
						rate,
					},
					loop: {
						...CORRECTION_LORA_SPEC.loop,
						seed: CORRECTION_STUDY_SEED + round * 17,
					},
				})
				writeFileSync(join(tmpDir, `round-${round}.gguf`), fitRes.bytes)
				const slicePromptSet = new Set((round === 1 ? s1 : s2).map((row) => row.prompt))
				const admittedRows = rows
					.slice(anchors.length)
					.filter((r) => slicePromptSet.has(r.prompt ?? ''))
				const admittedVerdict = admittedRows.filter(
					(r) => taskByPrompt.get(r.prompt ?? '') === 'verdict',
				).length
				const admittedReword = admittedRows.filter(
					(r) => taskByPrompt.get(r.prompt ?? '') === 'reword',
				).length
				const telemetry = {
					admittedVerdict,
					admittedReword,
					refitTrainMs: fitRes.trainMs,
					peakVramBytes: fitRes.peakVramBytes,
					meanStepMs: fitRes.meanStepMs,
				}
				cachedFits.set(cacheKey, {
					handle: fitRes.handle,
					base: fitRes.base,
					bytes: fitRes.bytes,
					...telemetry,
				})
				roundFitTelemetry.set(round, telemetry)
				console.log(
					`[correction] round ${round} refit rate=${rate} scale=${scale} ms=${fitRes.trainMs} stepMs=${fitRes.meanStepMs} vramBytes=${fitRes.peakVramBytes} lastLoss=${fitRes.lastLoss ?? 'n/a'}`,
				)
				return { model: { handle: fitRes.handle, scale }, base: fitRes.base }
			},
			keep: {
				expected: expectedKeep,
				baseline: baselineKeepPreds,
				wager: { alpha: CORRECTION_FLIP_WAGER_ALPHA },
				limit: CORRECTION_KEEP_FLIP_LIMIT,
				predict: async (model) => predictCorrectionKeepSet(gpu, permitVerdict, model),
			},
			unseen: {
				baseline: baselineVal.score,
				score: async (model) =>
					(await evaluateCorrectionSlice(gpu, groundTruthMap, model, sVal)).score,
			},
		})

		const finalKeepPreds = await predictCorrectionKeepSet(
			gpu,
			permitVerdict,
			correctionResult.model,
		)
		const finalKeepFlips = countFlips({
			expected: expectedKeep,
			before: baselineKeepPreds,
			after: finalKeepPreds,
		})
		const negSet = new Set(finalKeepFlips.indexes.negative)
		const wagerOrderRng = seededRandom((CORRECTION_STUDY_SEED + 99) >>> 0)
		const finalWagerOrder = expectedKeep
			.map((_, idx) => ({ idx, k: wagerOrderRng() }))
			.toSorted((a, b) => a.k - b.k)
			.map((entry) => entry.idx)
		const finalWager = finalWagerOrder.reduce(
			(w, idx) => advanceFlipWager(w, negSet.has(idx), { alpha: CORRECTION_FLIP_WAGER_ALPHA }),
			FLIP_WAGER_START,
		)
		const finalSliceMetrics = await evaluateCorrectionSlice(
			gpu,
			groundTruthMap,
			correctionResult.model,
			sFinal,
		)
		const holdoutAudit = await evaluateCorrectionHoldoutDomain(
			gpu,
			holdoutAuditVerdicts,
			baselineHoldoutAuditPreds,
			correctionResult.model,
		)
		const holdoutFreight = await evaluateCorrectionHoldoutDomain(
			gpu,
			holdoutFreightVerdicts,
			baselineHoldoutFreightPreds,
			correctionResult.model,
		)
		const holdoutSummary: CorrectionHoldoutSummary = {
			sealHoldoutDigest: holdoutSeal.digest,
			audit: holdoutAudit,
			freight: holdoutFreight,
			totalNegativeFlips: holdoutAudit.flips.negative + holdoutFreight.flips.negative,
		}

		const roundSummaries: readonly CorrectionLiveRoundSummary[] = correctionResult.rounds.map(
			(r) => {
				const meta = roundFitTelemetry.get(r.round)
				return {
					round: r.round,
					accepted: r.accepted,
					...(r.reason === undefined ? {} : { reason: r.reason }),
					...(r.attempts === undefined ? {} : { attempts: r.attempts }),
					...(r.recipe === undefined ? {} : { recipe: r.recipe }),
					sliceName: r.round === 1 ? 'S_1' : 'S_2',
					promptCount: (r.round === 1 ? s1 : s2).length,
					sampled: r.sampled,
					admitted: r.admitted,
					admittedVerdict: meta?.admittedVerdict ?? 0,
					admittedReword: meta?.admittedReword ?? 0,
					totalTrainRows: r.total,
					refitTrainMs: meta?.refitTrainMs ?? null,
					peakVramBytes: meta?.peakVramBytes ?? null,
					meanStepMs: meta?.meanStepMs ?? null,
					...(r.flips === undefined ? {} : { flips: r.flips }),
					...(r.wager === undefined
						? {}
						: {
								wagerRejected: r.wager.rejected,
								wagerBalance: roundStudyMetric(r.wager.evidence),
							}),
					...(r.score === undefined ? {} : { valScore: r.score }),
					...(r.delta === undefined ? {} : { valDelta: roundStudyMetric(r.delta) }),
				}
			},
		)

		const plantedControls = await runPlantedCorrectionControls(liveBaseDigest)

		const report: CorrectionStudyReport = {
			version: 1,
			date: CORRECTION_STUDY_DATE,
			sealRecordsDigest: seal.digest,
			baseDigest: liveBaseDigest,
			lora: {
				rank: CORRECTION_LORA_SPEC.rank,
				alpha: CORRECTION_LORA_SPEC.alpha,
				targets: CORRECTION_LORA_SPEC.targets,
				steps: CORRECTION_LORA_SPEC.loop.steps,
				batch: CORRECTION_LORA_SPEC.loop.batch,
				limit: CORRECTION_LORA_SPEC.loop.limit,
			},
			slices: {
				anchorsCount: anchors.length,
				s1Groups,
				s2Groups,
				sValGroups,
				sFinalGroups,
				permitKeepCount: expectedKeep.length,
			},
			baseline: {
				valScore: baselineVal.score,
				finalScore: baselineFinal.score,
				finalVerdictAccuracy: baselineFinal.verdictAccuracy,
				finalRewordPassRate: baselineFinal.rewordPassRate,
				finalThinkLeakRate: baselineFinal.thinkLeakRate,
				permitBaselineAccuracy: roundStudyMetric(baselineKeepAcc),
			},
			finalAccepted: {
				promotions: correctionResult.promotions,
				cumulativeRows: correctionResult.rows.length,
				valScore: correctionResult.score,
				finalScore: finalSliceMetrics.score,
				finalVerdictAccuracy: finalSliceMetrics.verdictAccuracy,
				finalRewordPassRate: finalSliceMetrics.rewordPassRate,
				finalThinkLeakRate: finalSliceMetrics.thinkLeakRate,
				permitFinalFlips: finalKeepFlips,
				permitFinalWager: finalWager,
			},
			rounds: roundSummaries,
			plantedControls,
			strategy: {
				balance: true,
				ratio: CORRECTION_ANCHOR_RATIO,
				recipes: CORRECTION_RECIPES,
			},
			holdout: holdoutSummary,
		}

		writeFileSync(join(studyDir, 'results.json'), `${JSON.stringify(report, null, '\t')}\n`, 'utf8')
		console.log(
			JSON.stringify(
				{
					phase: 'correction',
					promotions: report.finalAccepted.promotions,
					baselineFinal: report.baseline.finalScore,
					acceptedFinal: report.finalAccepted.finalScore,
					permitFlipsNeg: report.finalAccepted.permitFinalFlips.negative,
					plantedPassed: plantedControls.every((c) => c.passed),
				},
				null,
				2,
			),
		)
		return report
	} finally {
		await gpu.destroy()
	}
}
