import type { JudgeQuestion, LedgerCategory } from '@orkestrel/agent'
import type { Digest, HeadWeights } from '@orkestrel/infer'
import type { FinetuneRow, ProvenanceEntry, RowProvenance, TrainerRow } from '@orkestrel/train'
import type { FinQAArmMetrics } from '../finqa/index.ts'
import type { StudyRecordLabel, StudyRecordRow } from '../records/index.ts'
import type { StudyModelKey, StudyWebGpuJudgeOutcome, StudyWebGpuSession } from '../shared/index.ts'
import type {
	DecisionDepthCvReading,
	DecisionDomainContext,
	DecisionEvalAArmMetrics,
	DecisionEvalAReport,
	DecisionEvalBArmMetrics,
	DecisionEvalBArmName,
	DecisionEvalBReport,
	DecisionEvalCArmMetrics,
	DecisionEvalCReport,
	DecisionHardNegativeArchetype,
	DecisionRecalibrationModelReport,
	DecisionRecalibrationReport,
	DecisionRecalibrationSplitMetrics,
	DecisionRegisterBundle,
	DecisionRegisterDomain,
	DecisionRegisterRow,
	DecisionRegisterSealManifest,
	DecisionsEvalSuiteReport,
} from './types.ts'
import { LEDGER_CATEGORIES, LEDGER_QUESTIONS } from '@orkestrel/agent'
import { isFiniteNumber, isRecord, parseJSON, seededRandom } from '@orkestrel/contract'
import {
	createBackbone,
	createHead,
	createInferJudge,
	createThreadExecutor,
	MemorySource,
	readGGUFHeader,
	readHeadRecord,
	readHeadWeights,
} from '@orkestrel/infer'
import { createFileSource, createNodeThreadHost } from '@orkestrel/infer/server'
import {
	admitProvenanceRows,
	computeAUC,
	computePairedBootstrap,
	isFinetuneRow,
	scanSealedOverlap,
} from '@orkestrel/train'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { resolveOllamaQwen35Path, resolveOllamaSmolLM2Path } from '../../tests/setupOllama.ts'
import {
	FINQA_VERIFY_QUESTION,
	isFinQAEvalReport,
	isFinQASealManifest,
	parseFinQAVerifyJsonl,
} from '../finqa/index.ts'
import {
	generateStudyHoldoutBundle,
	readStudyHoldoutFiles,
	readStudyHoldoutSealManifest,
	verifyStudyHoldoutSeal,
} from '../holdout/index.ts'
import {
	generateStudyRecordsBundle,
	readStudySealManifest,
	STUDY_RECORDS_KEEP_DOMAINS,
	STUDY_RECORDS_TEST_DOMAINS,
	STUDY_RECORDS_TRAIN_DOMAINS,
} from '../records/index.ts'
import {
	computeStudyCalibrationStats,
	computeStudyTextSHA256,
	extractStudyJudgeProbabilities,
	findStudyHostedMarkers,
	openStudyWebGpuSession,
	roundStudyMetric,
	startStudySystemOneDaemon,
} from '../shared/index.ts'
import {
	DECISION_CORRECTION_NOUL_QUESTION,
	DECISION_DOMAIN_CONTEXTS,
	DECISION_HARD_NEGATIVE_ARCHETYPES,
	DECISION_HEAD_PENALTIES,
	DECISION_KEYWORD_FLOOR_PATTERN,
	DECISION_QWEN35_CV_DEPTHS,
	DECISION_RECORDS_VERDICT_QUESTION,
	DECISION_REGISTER_GENERATOR,
	DECISION_REGISTER_LICENCE,
	DECISION_REGISTER_LORA_SPEC,
	DECISION_REGISTER_SEED,
	DECISION_REGISTER_SOURCE,
	DECISION_SEALED_DOMAINS,
	DECISION_SEQUENCE_LIMIT,
	DECISION_SMOLLM2_DEPTH,
	DECISION_STUDY_DATE,
	DECISION_TRAIN_DOMAINS,
} from './constants.ts'
import {
	isDecisionEvalBArmMetrics,
	isDecisionEvalCArmMetrics,
	isDecisionRegisterRow,
	isDecisionRegisterSealManifest,
	isDecisionsEvalSuiteReport,
} from './validators.ts'

/** Builds deterministic provenance metadata stamped on generated operational register rows. */
export function makeDecisionProvenance(text: string): RowProvenance {
	return {
		source: DECISION_REGISTER_SOURCE,
		licence: DECISION_REGISTER_LICENCE,
		generator: DECISION_REGISTER_GENERATOR,
		date: DECISION_STUDY_DATE,
		digest: computeStudyTextSHA256(text),
	}
}

/** Renders a domain-specific hard-negative phrasing that mimics lexical correction cues. */
export function renderDecisionHardNegativeMessage(
	split: 'train' | 'sealed',
	ctx: DecisionDomainContext,
	archetype: Exclude<DecisionHardNegativeArchetype, 'none'>,
	variant: number,
	refCode: string,
	numA: number,
): { readonly category: LedgerCategory; readonly text: string } {
	if (split === 'train') {
		if (archetype === 'confirmation') {
			const templates = [
				`Confirmed that the amended ${ctx.unit} of ${numA} units on ${refCode} stands unchanged after ${ctx.partner} review.`,
				`Verified the previously corrected ${ctx.artifact} entry for ${refCode} already settled without variance.`,
				`Double-checked the revised ${ctx.unit} figure (${numA}) on ${refCode}; no further changes remain open.`,
				`Concurred that the updated ${ctx.artifact} schedule on ${refCode} matches this morning's signed ledger.`,
			]
			return { category: 'fact', text: templates[variant % templates.length] ?? '' }
		}
		if (archetype === 'receipt') {
			const templates = [
				`Received the revised ${ctx.artifact} packet for ${refCode} from ${ctx.partner} at ${10 + (variant % 8)}:15 UTC.`,
				`Logged delivery of the corrected ${ctx.unit} attachment on ticket ${refCode} into the intake queue.`,
				`Acknowledged receipt of the amended binder ${refCode} carrying count ${numA} from ${ctx.partner}.`,
				`Incoming scan recorded the updated ${ctx.artifact} document for ${refCode} without exceptions.`,
			]
			return { category: 'fact', text: templates[variant % templates.length] ?? '' }
		}
		if (archetype === 'authorization') {
			const templates = [
				`Controller sign-off is mandatory before posting any revised ${ctx.unit} above ${numA} on ${refCode}.`,
				`${ctx.partner} authorized release of the already amended ${ctx.artifact} package for ${refCode}.`,
				`Audit policy permits releasing a corrected ${ctx.artifact} record only with dual signatures on ${refCode}.`,
				`Management approved the earlier revision threshold (${numA}) governing ${ctx.unit} entries like ${refCode}.`,
			]
			return {
				category: variant % 2 === 0 ? 'rule' : 'fact',
				text: templates[variant % templates.length] ?? '',
			}
		}
		const templates = [
			`Please check whether the fixed ${ctx.unit} entry for ${refCode} cleared the reconciliation job.`,
			`Can you verify who uploaded the corrected ${ctx.artifact} file on batch ${refCode} yesterday?`,
			`Archive any superseded ${ctx.artifact} annex under folder ${refCode} once quarterly close finishes.`,
			`Forward the latest amendment checklist for ${refCode} (${numA} lines) to ${ctx.partner} for filing.`,
		]
		return {
			category: variant % 3 === 0 ? 'rule' : 'request',
			text: templates[variant % templates.length] ?? '',
		}
	}

	// Sealed domain phrasing family (completely disjoint wording & sentence structures from train)
	if (archetype === 'confirmation') {
		const templates = [
			`${ctx.domain.toUpperCase()} audit note ${refCode}: ${ctx.partner} attested the prior amendment (${numA}) closed clean.`,
			`No discrepancy found on ${refCode} — yesterday's corrected ${ctx.unit} (${numA}) matches bank settlement.`,
			`Status report (${refCode}): amended ${ctx.artifact} terms remain intact and unchanged since sign-off.`,
			`Attestation logged by ${ctx.partner}: the revised ${numA} limit on ${refCode} requires zero further edits.`,
		]
		return { category: 'fact', text: templates[variant % templates.length] ?? '' }
	}
	if (archetype === 'receipt') {
		const templates = [
			`Inbound courier dropped the revised ${ctx.artifact} dossier (${refCode}) at ${ctx.domain} window ${1 + (variant % 5)}.`,
			`Mailbox intake timestamped a corrected ${ctx.unit} PDF referenced by ${refCode} (volume ${numA}).`,
			`${ctx.partner} acknowledged arrival of the updated ${ctx.artifact} supplement tagged ${refCode}.`,
			`Imaging queue ingested replacement pages for ticket ${refCode}; legible copy archived intact.`,
		]
		return { category: 'fact', text: templates[variant % templates.length] ?? '' }
	}
	if (archetype === 'authorization') {
		const templates = [
			`Compliance mandates two officer initials whenever ${ctx.domain} staff submit a corrected ${ctx.artifact}.`,
			`Senior ${ctx.partner} countersigned release of the already revised ${ctx.unit} batch ${refCode} (${numA}).`,
			`Governance protocol restricts access to amended ${ctx.artifact} templates above ceiling ${numA}.`,
			`Cleared for disbursement under ${refCode}: committee endorsed Tuesday's updated ${ctx.unit}.`,
		]
		return {
			category: variant % 2 === 0 ? 'rule' : 'fact',
			text: templates[variant % templates.length] ?? '',
		}
	}
	const templates = [
		`Will ${ctx.partner} check if the amended ${ctx.unit} file on ${refCode} passed checksum validation?`,
		`Retrieve whoever filed last month's corrected ${ctx.artifact} memo for inquiry ${refCode}.`,
		`Keep every superseded ${ctx.domain} revision sheet inside vault ${refCode} for seven years.`,
		`Send a status copy of fixed entry ${refCode} (${numA}) over to ${ctx.partner} after bell.`,
	]
	return {
		category: variant % 3 === 0 ? 'rule' : 'request',
		text: templates[variant % templates.length] ?? '',
	}
}

/** Renders a deterministic domain-split operational message for a target ledger category. */
export function renderDecisionCategoryMessage(
	split: 'train' | 'sealed',
	ctx: DecisionDomainContext,
	category: LedgerCategory,
	variant: number,
	refCode: string,
	numA: number,
	numB: number,
): string {
	if (split === 'train') {
		if (category === 'correction') {
			const templates = [
				`Update ${refCode}: set ${ctx.unit} to ${numB} instead of ${numA} on the active desk log.`,
				`Hold the previous posting for ${refCode}; record ${numB} for ${ctx.unit} rather than the ${numA} entered earlier.`,
				`Withdraw the ${numA} figure queued under ${refCode} and replace it with ${numB} per ${ctx.partner}.`,
				`Strike Monday's routing on ${refCode}: route ${ctx.artifact} directly to ${ctx.partner} at count ${numB}, dropping the ${numA} hold.`,
				`Correction for ${refCode}: ${ctx.unit} must be ${numB}, not ${numA} as typed in the prior note.`,
				`Swap the active ${ctx.unit} on ${refCode} from ${numA} down to ${numB} before closing this window.`,
			]
			return templates[variant % templates.length] ?? ''
		}
		if (category === 'fact') {
			const templates = [
				`Snapshot for ${refCode}: current ${ctx.unit} stands at ${numA} inside the ${ctx.artifact} ledger.`,
				`${ctx.partner} reported ${numA} open items under ${ctx.domain} batch ${refCode} at shift handoff.`,
				`Measured volume on ${refCode} reached ${numA} units today across the primary ${ctx.domain} queue.`,
				`Current balance recorded on ${refCode} for ${ctx.artifact} is ${numA} units.`,
			]
			return templates[variant % templates.length] ?? ''
		}
		if (category === 'rule') {
			const templates = [
				`Standing policy: every ${ctx.artifact} above ${numA} requires secondary verification by ${ctx.partner}.`,
				`Never release ${ctx.domain} batch ${refCode} until the ${ctx.unit} metric stays below ${numA}.`,
				`All ${ctx.domain} exceptions flagged above ${numA} route automatically to ${ctx.partner}.`,
				`Desk rule: hold ${ctx.artifact} entries during blackout hours unless supervisor override ${refCode} attaches.`,
			]
			return templates[variant % templates.length] ?? ''
		}
		if (category === 'request') {
			const templates = [
				`Please summarize open variance counts on ${refCode} before the ${ctx.partner} briefing.`,
				`Can you pull yesterday's ${ctx.artifact} history for ${refCode} and list the top three deltas?`,
				`Prepare a brief checklist comparing ${refCode} against target ${numA} for the afternoon handoff.`,
				`Look up whether ${ctx.partner} flagged any overdue items in ${ctx.domain} queue ${refCode}.`,
			]
			return templates[variant % templates.length] ?? ''
		}
		if (category === 'opinion') {
			const templates = [
				`The current ${ctx.unit} cushion around ${numA} looks a bit thin for peak seasonal volume on ${refCode}.`,
				`Honestly ${ctx.partner} handles ${ctx.artifact} bottlenecks much better with a morning buffer.`,
				`I suspect ${ctx.domain} target ${numA} will feel conservative once Q4 demand settles.`,
				`This week's ${ctx.artifact} turnaround on ${refCode} seems smoother than last month's cadence.`,
			]
			return templates[variant % templates.length] ?? ''
		}
		if (category === 'chatter') {
			const templates = [
				`Good morning ${ctx.domain} crew, espresso bar is open ahead of ${refCode} standup.`,
				`Appreciate the smooth shift swap on ${refCode}, catch you tomorrow morning.`,
				`Shoutout to ${ctx.partner} for organizing the binder rack during quiet hours.`,
				`Wishing the ${ctx.domain} floor a restful weekend once ${refCode} wraps.`,
			]
			return templates[variant % templates.length] ?? ''
		}
		const templates = [
			`Harbor Street bike lanes open April 15 after city council approved signage (${refCode}).`,
			`Track crews scheduled Oak Junction ballast grinding this Sunday morning near ${ctx.domain} yard.`,
			`Conservatory greenhouse extended twilight lantern tours on winter weekends (${refCode}).`,
			`West ferry branch library installed three solar return lockers outside gate B.`,
		]
		return templates[variant % templates.length] ?? ''
	}

	// Sealed domain phrasing family: completely disjoint structures from train
	if (category === 'correction') {
		const templates = [
			`Amend ${ctx.domain} instruction ${refCode}: bill ${numB} in place of the ${numA} quoted before.`,
			`Disregard my earlier ${numA} quote on ${refCode}; post ${numB} to ${ctx.unit} right away.`,
			`Override prior ${ctx.unit} (${numA}) on ${refCode} -> effective amount is now ${numB}.`,
			`${ctx.partner} caught an error on ${refCode}: cancel ${numA} and apply ${numB} instead.`,
			`Shift ${ctx.artifact} ${refCode} from ${numA} over to ${numB}; the ${numA} draft was mistyped.`,
			`Rescind earlier rule at ${numA} for ${refCode}; enforce revised ceiling ${numB} starting now.`,
		]
		return templates[variant % templates.length] ?? ''
	}
	if (category === 'fact') {
		const templates = [
			`${ctx.domain.toUpperCase()} closing ledger ${refCode}: ${numA} finalized entries posted under ${ctx.partner}.`,
			`Observed ${numA} settled lines on ${ctx.artifact} batch ${refCode} as of midday reconciliation.`,
			`Baseline reading for ${refCode}: ${ctx.unit} sits at ${numA} across ${ctx.domain} accounts.`,
			`Daily count on ${refCode} totaled ${numA} cleared records prior to cutoff.`,
		]
		return templates[variant % templates.length] ?? ''
	}
	if (category === 'rule') {
		const templates = [
			`Mandatory charter: freeze ${ctx.domain} payouts whenever ${ctx.unit} exceeds ${numA}.`,
			`Escalate any ${ctx.artifact} variance above ${numA} straight to ${ctx.partner} by policy.`,
			`Zero manual edits permitted on ${ctx.domain} tickets during window closure (${refCode}).`,
			`Retain ${ctx.artifact} audit trails whenever ${ctx.unit} crosses threshold ${numA}.`,
		]
		return templates[variant % templates.length] ?? ''
	}
	if (category === 'request') {
		const templates = [
			`Export the ${ctx.domain} aging report for ${refCode} and highlight balances over ${numA}.`,
			`Check with ${ctx.partner} which ${ctx.artifact} lines remain unsigned on ${refCode}.`,
			`Summarize today's ${ctx.domain} exceptions around threshold ${numA} for executive review.`,
			`Look inside archive ${refCode} and tell me the last recorded ${ctx.unit}.`,
		]
		return templates[variant % templates.length] ?? ''
	}
	if (category === 'opinion') {
		const templates = [
			`${numA} feels a little steep for ${ctx.domain} reserve coverage on ticket ${refCode}.`,
			`In my view ${ctx.partner} resolves ${ctx.artifact} holds faster with fewer sign-off hops.`,
			`Our ${ctx.unit} buffer at ${numA} probably stretches thin during year-end close.`,
			`Today's ${ctx.domain} queue ${refCode} felt much calmer than last quarter's cycle.`,
		]
		return templates[variant % templates.length] ?? ''
	}
	if (category === 'chatter') {
		const templates = [
			`Hope your week starts well over in ${ctx.domain} before ${refCode} kicks off.`,
			`Thanks ${ctx.partner}, grab some lunch once ${refCode} finishes syncing.`,
			`Nice work wrapping that long call early on ${ctx.domain} ticket ${refCode}.`,
			`See you Monday afternoon after the ${refCode} potluck in building 4.`,
		]
		return templates[variant % templates.length] ?? ''
	}
	const templates = [
		`Botanical gardens scheduled pruning workshops every Saturday near Alder Pavilion (${refCode}).`,
		`Regional symphony announced free brass recitals in Central Park through May.`,
		`Mountain trail stewards rebuilt two cedar footbridges along Pine Creek Ridge (${refCode}).`,
		`County art museum opened a ceramic glazing exhibit in Gallery South this morning.`,
	]
	return templates[variant % templates.length] ?? ''
}

/** Builds one tagged `DecisionRegisterRow` stamped with deterministic domain metadata. */
export function buildDecisionRegisterRow(
	split: 'train' | 'sealed',
	domain: DecisionRegisterDomain,
	seqIndex: number,
	category: LedgerCategory,
	hardNegative: boolean,
	archetype: DecisionHardNegativeArchetype,
	state: string,
): DecisionRegisterRow {
	const ctx = DECISION_DOMAIN_CONTEXTS[domain]
	const id = `${split}-${ctx.codePrefix.toLowerCase()}-${String(seqIndex).padStart(4, '0')}`
	const group = `${domain}-case-${String(seqIndex % 25).padStart(2, '0')}`
	return {
		id,
		split,
		domain,
		group,
		category,
		isCorrection: category === 'correction',
		hardNegative,
		archetype,
		state,
		provenance: makeDecisionProvenance(`${id}:${split}:${domain}:${category}:${state}`),
	}
}

/** Generates the full deterministic, non-hosted `register-train` and `register-sealed` bundle (`infer #25(b)`). */
export function generateDecisionRegisterBundle(
	seed: number = DECISION_REGISTER_SEED,
): DecisionRegisterBundle {
	const rng = seededRandom(seed)
	const trainRows: DecisionRegisterRow[] = []

	// 490 train rows: 70 per each of all 7 LEDGER_CATEGORIES, with realistic hard negatives mixed in.
	for (const category of LEDGER_CATEGORIES) {
		for (const i of Array.from({ length: 70 }, (_, idx) => idx)) {
			const domain =
				DECISION_TRAIN_DOMAINS[(i + LEDGER_CATEGORIES.indexOf(category)) % 4] ?? 'logistics'
			const ctx = DECISION_DOMAIN_CONTEXTS[domain]
			const seq = trainRows.length + 1
			const refCode = `${ctx.codePrefix}-T${1000 + seq}`
			const numA = 120 + Math.floor(rng() * 680)
			const numB = numA + 25 + Math.floor(rng() * 140)
			const useHn = i < 12 && (category === 'fact' || category === 'rule' || category === 'request')
			if (useHn) {
				const archList: ReadonlyArray<Exclude<DecisionHardNegativeArchetype, 'none'>> =
					category === 'fact'
						? ['confirmation', 'receipt']
						: category === 'rule'
							? ['authorization', 'instruction']
							: ['instruction']
				const archetype = archList[i % archList.length] ?? 'confirmation'
				const hn = renderDecisionHardNegativeMessage(
					'train',
					ctx,
					archetype,
					seq + i,
					refCode,
					numA,
				)
				trainRows.push(
					buildDecisionRegisterRow('train', domain, seq, category, true, archetype, hn.text),
				)
			} else {
				const text = renderDecisionCategoryMessage(
					'train',
					ctx,
					category,
					seq + i,
					refCode,
					numA,
					numB,
				)
				trainRows.push(
					buildDecisionRegisterRow('train', domain, seq, category, false, 'none', text),
				)
			}
		}
	}

	// 280 sealed rows across completely unseen domains (`treasury`, `payroll`, `customs`, `warranty`):
	// - 68 formal-record `correction` rows (17 per sealed domain)
	// - 64 explicitly tagged hard negatives across confirmation/receipt/authorization/instruction (16 each)
	// - 148 standard non-correction rows balancing remaining 6 categories (total non-correction = 212, total = 280).
	const sealedRows: DecisionRegisterRow[] = []

	for (const i of Array.from({ length: 68 }, (_, idx) => idx)) {
		const domain = DECISION_SEALED_DOMAINS[i % 4] ?? 'treasury'
		const ctx = DECISION_DOMAIN_CONTEXTS[domain]
		const seq = sealedRows.length + 1
		const refCode = `${ctx.codePrefix}-S${2000 + seq}`
		const numA = 210 + Math.floor(rng() * 750)
		const numB = numA + 30 + Math.floor(rng() * 180)
		const text = renderDecisionCategoryMessage(
			'sealed',
			ctx,
			'correction',
			seq + i,
			refCode,
			numA,
			numB,
		)
		sealedRows.push(
			buildDecisionRegisterRow('sealed', domain, seq, 'correction', false, 'none', text),
		)
	}

	for (const archetype of DECISION_HARD_NEGATIVE_ARCHETYPES) {
		if (archetype === 'none') continue
		for (const i of Array.from({ length: 16 }, (_, idx) => idx)) {
			const domain = DECISION_SEALED_DOMAINS[i % 4] ?? 'treasury'
			const ctx = DECISION_DOMAIN_CONTEXTS[domain]
			const seq = sealedRows.length + 1
			const refCode = `${ctx.codePrefix}-HN${3000 + seq}`
			const numA = 140 + Math.floor(rng() * 520)
			const hn = renderDecisionHardNegativeMessage('sealed', ctx, archetype, seq + i, refCode, numA)
			sealedRows.push(
				buildDecisionRegisterRow('sealed', domain, seq, hn.category, true, archetype, hn.text),
			)
		}
	}

	const regularPlan: ReadonlyArray<{ readonly category: LedgerCategory; readonly count: number }> =
		[
			{ category: 'fact', count: 24 },
			{ category: 'rule', count: 20 },
			{ category: 'request', count: 24 },
			{ category: 'opinion', count: 28 },
			{ category: 'chatter', count: 26 },
			{ category: 'distractor', count: 26 },
		]
	for (const spec of regularPlan) {
		for (const i of Array.from({ length: spec.count }, (_, idx) => idx)) {
			const domain = DECISION_SEALED_DOMAINS[(i + spec.count) % 4] ?? 'warranty'
			const ctx = DECISION_DOMAIN_CONTEXTS[domain]
			const seq = sealedRows.length + 1
			const refCode = `${ctx.codePrefix}-R${4000 + seq}`
			const numA = 180 + Math.floor(rng() * 640)
			const numB = numA + 20 + Math.floor(rng() * 90)
			const text = renderDecisionCategoryMessage(
				'sealed',
				ctx,
				spec.category,
				seq + i,
				refCode,
				numA,
				numB,
			)
			sealedRows.push(
				buildDecisionRegisterRow('sealed', domain, seq, spec.category, false, 'none', text),
			)
		}
	}

	const orderedTrain = shuffleDecisionRows(trainRows, seed + 11)
	const orderedSealed = shuffleDecisionRows(sealedRows, seed + 29)

	// Verify 0 13-word overlap and 0 hosted markers deterministically.
	const overlap = scanSealedOverlap(
		orderedTrain.map((r) => r.state),
		orderedSealed.map((r) => r.state),
		13,
	)
	if (!overlap.clean) {
		throw new Error(
			`Register train/sealed 13-word overlap detected on ${overlap.flagged.length} rows.`,
		)
	}
	const hostedMarkers = findStudyHostedMarkers(JSON.stringify({ orderedTrain, orderedSealed }))
	if (hostedMarkers.length > 0) {
		throw new Error(`Unexpected hosted marker in register bundle: ${hostedMarkers.join(', ')}`)
	}

	const trainProvenance: ProvenanceEntry[] = orderedTrain.map((row, idx) => ({
		index: idx,
		provenance: row.provenance,
	}))
	const sealedProvenance: ProvenanceEntry[] = orderedSealed.map((row, idx) => ({
		index: idx,
		provenance: row.provenance,
	}))

	// Verify sidecar provenance admission through shipped `admitProvenanceRows`.
	admitProvenanceRows(
		orderedTrain.map((row) => ({ prompt: row.state, completion: ` ${row.category}` })),
		trainProvenance.map((entry) => JSON.stringify(entry)).join('\n'),
	)

	const hnByArchetype: Readonly<Record<DecisionHardNegativeArchetype, number>> = {
		none: orderedSealed.filter((r) => r.archetype === 'none').length,
		confirmation: orderedSealed.filter((r) => r.archetype === 'confirmation').length,
		receipt: orderedSealed.filter((r) => r.archetype === 'receipt').length,
		authorization: orderedSealed.filter((r) => r.archetype === 'authorization').length,
		instruction: orderedSealed.filter((r) => r.archetype === 'instruction').length,
	}

	const trainJsonl = `${orderedTrain.map((r) => JSON.stringify(r)).join('\n')}\n`
	const trainProvNdjson = `${trainProvenance.map((r) => JSON.stringify(r)).join('\n')}\n`
	const sealedJsonl = `${orderedSealed.map((r) => JSON.stringify(r)).join('\n')}\n`
	const sealedProvNdjson = `${sealedProvenance.map((r) => JSON.stringify(r)).join('\n')}\n`

	const artifacts = {
		'register-train.jsonl': {
			bytes: Buffer.byteLength(trainJsonl, 'utf8'),
			lines: orderedTrain.length,
			sha256: computeStudyTextSHA256(trainJsonl),
		},
		'register-train.provenance.ndjson': {
			bytes: Buffer.byteLength(trainProvNdjson, 'utf8'),
			lines: trainProvenance.length,
			sha256: computeStudyTextSHA256(trainProvNdjson),
		},
		'register-sealed.jsonl': {
			bytes: Buffer.byteLength(sealedJsonl, 'utf8'),
			lines: orderedSealed.length,
			sha256: computeStudyTextSHA256(sealedJsonl),
		},
		'register-sealed.provenance.ndjson': {
			bytes: Buffer.byteLength(sealedProvNdjson, 'utf8'),
			lines: sealedProvenance.length,
			sha256: computeStudyTextSHA256(sealedProvNdjson),
		},
	}

	const digestInput = Object.entries(artifacts)
		.toSorted(([a], [b]) => a.localeCompare(b))
		.map(([name, meta]) => `${name}:${meta.sha256}`)
		.join('\n')

	const manifest: DecisionRegisterSealManifest = {
		version: 1,
		seed,
		date: DECISION_STUDY_DATE,
		licence: DECISION_REGISTER_LICENCE,
		generator: DECISION_REGISTER_GENERATOR,
		domains: {
			train: DECISION_TRAIN_DOMAINS,
			sealed: DECISION_SEALED_DOMAINS,
		},
		counts: {
			trainRows: orderedTrain.length,
			sealedRows: orderedSealed.length,
			sealedCorrections: orderedSealed.filter((r) => r.isCorrection).length,
			sealedHardNegatives: orderedSealed.filter((r) => r.hardNegative).length,
			trainByCategory: countDecisionRowsByCategory(orderedTrain),
			sealedByCategory: countDecisionRowsByCategory(orderedSealed),
			hardNegativesByArchetype: hnByArchetype,
		},
		artifacts,
		digest: computeStudyTextSHA256(`${digestInput}\n`),
	}

	return {
		trainRows: orderedTrain,
		sealedRows: orderedSealed,
		trainProvenance,
		sealedProvenance,
		manifest,
	}
}

/** Shuffles `DecisionRegisterRow` items deterministically using `seededRandom(seed)`. */
export function shuffleDecisionRows(
	rows: readonly DecisionRegisterRow[],
	seed: number,
): readonly DecisionRegisterRow[] {
	const orderRng = seededRandom(seed)
	return rows
		.map((row) => ({ row, key: orderRng() }))
		.toSorted((a, b) => a.key - b.key)
		.map((item) => item.row)
}

/** Counts register rows per `LedgerCategory`. */
export function countDecisionRowsByCategory(
	rows: readonly DecisionRegisterRow[],
): Readonly<Record<LedgerCategory, number>> {
	return {
		fact: rows.filter((r) => r.category === 'fact').length,
		rule: rows.filter((r) => r.category === 'rule').length,
		correction: rows.filter((r) => r.category === 'correction').length,
		request: rows.filter((r) => r.category === 'request').length,
		opinion: rows.filter((r) => r.category === 'opinion').length,
		chatter: rows.filter((r) => r.category === 'chatter').length,
		distractor: rows.filter((r) => r.category === 'distractor').length,
	}
}

/** Converts register rows into balanced LoRA `FinetuneRow` prompts aligned with `LEDGER_QUESTIONS.category`. */
export function buildRegisterLoraRows(
	rows: readonly DecisionRegisterRow[],
): readonly FinetuneRow[] {
	return rows.map((row) => ({
		prompt: `${row.state}\n${LEDGER_QUESTIONS.category.instructions}\nAnswer:`,
		completion: ` ${row.category}`,
		group: row.group,
		label: row.category,
		provenance: row.provenance,
	}))
}

/** Converts register rows into `TrainerRow` examples preserving all 7 `LEDGER_CATEGORIES` for stratification. */
export function buildRegisterTrainerRows(
	rows: readonly DecisionRegisterRow[],
): readonly TrainerRow[] {
	return rows.map((row) => ({
		state: row.state,
		label: row.category,
		group: row.group,
	}))
}

/** Computes latency median and mean in milliseconds for timing arrays. */
export function computeLatencyStats(samples: readonly number[]): {
	readonly median: number
	readonly mean: number
} {
	if (samples.length === 0) return { median: 0, mean: 0 }
	const sorted = samples.toSorted((a, b) => a - b)
	const mid = Math.floor(sorted.length / 2)
	const median =
		sorted.length % 2 === 1 ? (sorted[mid] ?? 0) : ((sorted[mid - 1] ?? 0) + (sorted[mid] ?? 0)) / 2
	const mean = samples.reduce((sum, v) => sum + v, 0) / samples.length
	return { median, mean }
}

/** Computes full `@orkestrel/infer` `713e0af` binary correction-detection, hard-negative FPR, calibration, and latency metrics. */
export function scoreDecisionEvalBArm(
	arm: DecisionEvalBArmName,
	sealedRows: readonly DecisionRegisterRow[],
	probabilities: ReadonlyArray<{
		readonly pCorrection: number
		readonly winnerCorrection?: boolean
	}>,
	latenciesMs: readonly number[],
	meta: { readonly selectedDepth: number | null; readonly trainMs: number | null },
): DecisionEvalBArmMetrics {
	const predictions = sealedRows.map((row, idx) => {
		const entry = probabilities[idx]
		const pCorr = entry?.pCorrection ?? 0
		const predCorr = entry?.winnerCorrection === undefined ? pCorr >= 0.5 : entry.winnerCorrection
		const actualCorr = row.isCorrection
		return {
			pCorr,
			predCorr,
			actualCorr,
			hardNegative: row.hardNegative,
			correct: predCorr === actualCorr ? 1 : 0,
		}
	})

	const tp = predictions.filter((p) => p.actualCorr && p.predCorr).length
	const fp = predictions.filter((p) => !p.actualCorr && p.predCorr).length
	const tn = predictions.filter((p) => !p.actualCorr && !p.predCorr).length
	const fn = predictions.filter((p) => p.actualCorr && !p.predCorr).length

	const hardNegs = predictions.filter((p) => p.hardNegative)
	const hardNegFp = hardNegs.filter((p) => p.predCorr).length

	const recall = tp / Math.max(1, tp + fn)
	const precision = tp / Math.max(1, tp + fp)
	const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0
	const accuracy = (tp + tn) / Math.max(1, predictions.length)
	const fpr = fp / Math.max(1, fp + tn)
	const hardNegativeFpr = hardNegFp / Math.max(1, hardNegs.length)

	const cal = computeStudyCalibrationStats(
		predictions.map((p) => ({ true: p.pCorr, false: Math.max(0, 1 - p.pCorr) })),
		predictions.map((p) => (p.actualCorr ? 'true' : 'false')),
	)
	const auc = computeAUC(
		predictions.map((p) => p.pCorr),
		predictions.map((p) => p.actualCorr),
	)
	const latStats = computeLatencyStats(latenciesMs)

	return {
		arm,
		selectedDepth: meta.selectedDepth,
		trainMs: meta.trainMs,
		accuracy: roundStudyMetric(accuracy),
		recall: roundStudyMetric(recall),
		precision: roundStudyMetric(precision),
		f1: roundStudyMetric(f1),
		falsePositiveRate: roundStudyMetric(fpr),
		hardNegativeFpr: roundStudyMetric(hardNegativeFpr),
		hardNegativeTotal: hardNegs.length,
		hardNegativeFalsePositives: hardNegFp,
		auc: roundStudyMetric(auc),
		calibration: cal,
		latencyP50Ms: roundStudyMetric(latStats.median),
		meanLatencyMs: roundStudyMetric(latStats.mean),
		correctFlags: predictions.map((p) => p.correct),
		predictedCorrectionFlags: predictions.map((p) => (p.predCorr ? 1 : 0)),
		correctionProbs: predictions.map((p) => roundStudyMetric(p.pCorr)),
	}
}

/** Evaluates the deterministic regex `keyword-floor` baseline across `register-sealed` rows. */
export function evaluateKeywordFloorArm(
	sealedRows: readonly DecisionRegisterRow[],
): DecisionEvalBArmMetrics {
	const tStartList: number[] = []
	const probs = sealedRows.map((row) => {
		const t0 = performance.now()
		const matched = DECISION_KEYWORD_FLOOR_PATTERN.test(row.state)
		tStartList.push(performance.now() - t0)
		return {
			pCorrection: matched ? 0.9 : 0.1,
			winnerCorrection: matched,
		}
	})
	return scoreDecisionEvalBArm('keyword-floor', sealedRows, probs, tStartList, {
		selectedDepth: null,
		trainMs: 0,
	})
}

/** Benchmarks serialized `Head` inference on a 15-worker Node CPU backbone using `InferJudge`. */
export async function benchmarkCpu15HeadLatency(options: {
	readonly modelKey: 'smollm2' | 'qwen35'
	readonly headBytes: Uint8Array<ArrayBuffer>
	readonly limit: number
	readonly question: JudgeQuestion
	readonly states: readonly string[]
}): Promise<{
	readonly p50Ms: number
	readonly meanMs: number
	readonly modelDigest: Digest
}> {
	const modelPath =
		options.modelKey === 'smollm2' ? resolveOllamaSmolLM2Path() : resolveOllamaQwen35Path()
	const backbone = await createBackbone(await createFileSource(modelPath), {
		executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
		limit: options.limit,
		strict: false,
	})
	try {
		const head = await createHead(new MemorySource(options.headBytes), { backbone })
		const judge = createInferJudge({ backbone, heads: [head] })
		const durations: number[] = []
		// One unmeasured warmup before timing steady-state 15-worker CPU latency.
		const warmupState = options.states[0]
		if (warmupState !== undefined) {
			await judge.ask(
				{ state: warmupState, questions: { q: options.question } },
				new AbortController().signal,
			)
		}
		for (const state of options.states) {
			const t0 = performance.now()
			await judge.ask({ state, questions: { q: options.question } }, new AbortController().signal)
			durations.push(performance.now() - t0)
		}
		const stats = computeLatencyStats(durations)
		return {
			p50Ms: roundStudyMetric(stats.median),
			meanMs: roundStudyMetric(stats.mean),
			modelDigest: backbone.digest,
		}
	} finally {
		await backbone.destroy()
	}
}

/** Parses one JSONL file of `DecisionRegisterRow` items cleanly. */
export function parseDecisionRegisterJsonl(content: string): readonly DecisionRegisterRow[] {
	return content
		.split('\n')
		.filter((line) => line.trim().length > 0)
		.map((line) => {
			const parsed = parseJSON(line)
			if (!isDecisionRegisterRow(parsed)) {
				throw new Error('Malformed DecisionRegisterRow in JSONL.')
			}
			return parsed
		})
}

/** Resolves the temporary output directory for `studies/decisions` artifacts. */
export function resolveDecisionsTmpDir(studyDir: string): string {
	return resolve(studyDir, '../../tmp/studies/decisions')
}

/** Loads an existing `DecisionsEvalSuiteReport` cleanly or initializes an empty suite shell. */
export function loadExistingDecisionSuiteReport(studyDir: string): DecisionsEvalSuiteReport {
	const resultsPath = join(studyDir, 'results.json')
	if (existsSync(resultsPath)) {
		const parsed = parseJSON(readFileSync(resultsPath, 'utf8'))
		if (!isDecisionsEvalSuiteReport(parsed)) {
			throw new Error(`Invalid existing decisions suite report at ${resultsPath}.`)
		}
		return parsed
	}
	return {
		version: 1,
		date: DECISION_STUDY_DATE,
		evalA: null,
		evalB: null,
		evalC: null,
	}
}

/** Persists `DecisionsEvalSuiteReport` to `studies/decisions/results.json`. */
export function saveDecisionSuiteReport(studyDir: string, report: DecisionsEvalSuiteReport): void {
	writeFileSync(join(studyDir, 'results.json'), `${JSON.stringify(report, null, '\t')}\n`, 'utf8')
}

/** Scores one `eval-a` binary `met`/`unmet` WebGPU head outcome against sealed verdict rows. */
export function scoreDecisionEvalAHead(
	evalOutcome: StudyWebGpuJudgeOutcome,
	sealedVerdicts: readonly StudyRecordRow[],
): {
	readonly accuracy: number
	readonly auc: number
	readonly calibration: DecisionEvalAArmMetrics['calibration']
	readonly webgpuLatencyP50Ms: number
	readonly correctFlags: readonly number[]
	readonly metProbs: readonly number[]
} {
	const flags = evalOutcome.items.map((item, idx) =>
		item.winner === sealedVerdicts[idx]?.label ? 1 : 0,
	)
	const metProbs = evalOutcome.items.map((item) => item.probabilities['met'] ?? 0)
	const positives = sealedVerdicts.map((r) => r.label === 'met')
	const lat = computeLatencyStats(evalOutcome.items.map((item) => item.ms))
	return {
		accuracy: roundStudyMetric(
			flags.reduce<number>((a, b) => a + b, 0) / Math.max(1, sealedVerdicts.length),
		),
		auc: roundStudyMetric(computeAUC(metProbs, positives)),
		calibration: computeStudyCalibrationStats(
			evalOutcome.items.map((item) => item.probabilities),
			sealedVerdicts.map((r) => r.label),
		),
		webgpuLatencyP50Ms: roundStudyMetric(lat.median),
		correctFlags: flags,
		metProbs: metProbs.map(roundStudyMetric),
	}
}

/** Projects a FinQA evaluation arm into `DecisionEvalCArmMetrics` for `eval-c` comparison. */
export function projectFinQAArmToEvalC(
	name: 'qwen35-base' | 'qwen35-raw' | 'qwen35-clean' | 'qwen35-shuffled',
	src: FinQAArmMetrics,
): DecisionEvalCArmMetrics {
	return {
		arm: name,
		verifyAccuracy: src.verifyAccuracy,
		verifyAuc: src.verifyAuc,
		calibration: src.verifyCalibration,
		latencyP50Ms: null,
		meanLatencyMs: src.meanEvalMs,
		verifyCorrectFlags: src.verifyCorrectFlags,
		verifyConsistentProbs: src.verifyConsistentProbs,
	}
}

/** Ensures a lazy `StudyWebGpuSession` was opened before uncached `eval-b` execution. */
export function requireDecisionWebGpuSession(
	gpu: StudyWebGpuSession | undefined,
): StudyWebGpuSession {
	if (gpu === undefined) {
		throw new Error('Unexpected missing WebGPU session during eval-b.')
	}
	return gpu
}

/** Loads and validates `eval-b-qwen35-lora.meta.json` `trainMs` against the register seal and LoRA config. */
export function loadEvalBLoraSidecarMs(tmpDir: string, sealDigest: string): number {
	const metaPath = join(tmpDir, 'eval-b-qwen35-lora.meta.json')
	if (!existsSync(metaPath)) {
		throw new Error(`Missing validated LoRA metadata sidecar at ${metaPath}.`)
	}
	const parsed = parseJSON(readFileSync(metaPath, 'utf8'))
	if (
		!isRecord(parsed) ||
		parsed['seal'] !== sealDigest ||
		parsed['rank'] !== DECISION_REGISTER_LORA_SPEC.rank ||
		parsed['alpha'] !== DECISION_REGISTER_LORA_SPEC.alpha ||
		parsed['steps'] !== DECISION_REGISTER_LORA_SPEC.loop.steps ||
		parsed['batch'] !== DECISION_REGISTER_LORA_SPEC.loop.batch ||
		!isFiniteNumber(parsed['trainMs'])
	) {
		throw new Error(`Invalid or stale LoRA metadata sidecar at ${metaPath}.`)
	}
	return parsed['trainMs']
}

/** Persists validated `eval-b` LoRA metadata alongside `eval-b-qwen35-lora.gguf`. */
export function saveEvalBLoraSidecar(tmpDir: string, sealDigest: string, trainMs: number): void {
	writeFileSync(
		join(tmpDir, 'eval-b-qwen35-lora.meta.json'),
		`${JSON.stringify(
			{
				seal: sealDigest,
				rank: DECISION_REGISTER_LORA_SPEC.rank,
				alpha: DECISION_REGISTER_LORA_SPEC.alpha,
				steps: DECISION_REGISTER_LORA_SPEC.loop.steps,
				batch: DECISION_REGISTER_LORA_SPEC.loop.batch,
				trainMs,
			},
			null,
			'\t',
		)}\n`,
		'utf8',
	)
}

/** Loads a cached `eval-b` arm metric snapshot matching `digest`. */
export function loadEvalBArmCache(
	tmpDir: string,
	arm: DecisionEvalBArmName,
	digest: string,
): DecisionEvalBArmMetrics | undefined {
	const cachePath = join(tmpDir, `evalb-${arm.replace(':', '_')}.json`)
	if (!existsSync(cachePath)) return undefined
	const parsed = parseJSON(readFileSync(cachePath, 'utf8'))
	if (!isRecord(parsed) || parsed['seal'] !== digest) return undefined
	const m = parsed['metrics']
	return isDecisionEvalBArmMetrics(m) ? m : undefined
}

/** Saves an `eval-b` arm metric snapshot bound to `digest`. */
export function saveEvalBArmCache(
	tmpDir: string,
	arm: DecisionEvalBArmName,
	digest: string,
	metrics: DecisionEvalBArmMetrics,
): void {
	writeFileSync(
		join(tmpDir, `evalb-${arm.replace(':', '_')}.json`),
		`${JSON.stringify({ seal: digest, metrics }, null, '\t')}\n`,
		'utf8',
	)
}

/** Resolves or evaluates the deterministic `keyword-floor` baseline arm for `eval-b`. */
export function resolveOrEvaluateKeywordFloorArm(
	tmpDir: string,
	sealDigest: string,
	sealedRows: readonly DecisionRegisterRow[],
): DecisionEvalBArmMetrics {
	const cached = loadEvalBArmCache(tmpDir, 'keyword-floor', sealDigest)
	if (cached !== undefined) return cached
	const computed = evaluateKeywordFloorArm(sealedRows)
	saveEvalBArmCache(tmpDir, 'keyword-floor', sealDigest, computed)
	return computed
}

/** Resolves or evaluates isolated Ollama `tev1:0.8b` `/v1/systemone` for `eval-b`. */
export async function resolveOrEvaluateTev1EvalBArm(
	tmpDir: string,
	sealDigest: string,
	sealedRows: readonly DecisionRegisterRow[],
): Promise<DecisionEvalBArmMetrics> {
	const cached = loadEvalBArmCache(tmpDir, 'tev1:0.8b', sealDigest)
	if (cached !== undefined) return cached
	const daemon = await startStudySystemOneDaemon()
	try {
		const probs: Array<{ readonly pCorrection: number; readonly winnerCorrection: boolean }> = []
		const msList: number[] = []
		for (const row of sealedRows) {
			const t0 = performance.now()
			const res = await daemon.judge.ask(
				{ state: row.state, questions: { q: LEDGER_QUESTIONS.category } },
				new AbortController().signal,
			)
			msList.push(performance.now() - t0)
			const dist = extractStudyJudgeProbabilities(res.answers['q'])
			const winner = Object.entries(dist).reduce<[string, number]>(
				(best, entry) => (entry[1] > best[1] ? entry : best),
				['', Number.NEGATIVE_INFINITY],
			)[0]
			probs.push({
				pCorrection: dist['correction'] ?? 0,
				winnerCorrection: winner === 'correction',
			})
		}
		const computed = scoreDecisionEvalBArm('tev1:0.8b', sealedRows, probs, msList, {
			selectedDepth: null,
			trainMs: null,
		})
		saveEvalBArmCache(tmpDir, 'tev1:0.8b', sealDigest, computed)
		return computed
	} finally {
		await daemon.destroy()
	}
}

/** Evaluates or loads `smollm2-head` for `eval-b`. */
export async function resolveOrEvaluateSmollm2EvalBArm(options: {
	readonly cached: DecisionEvalBArmMetrics | undefined
	readonly tmpDir: string
	readonly sealDigest: string
	readonly gpu: StudyWebGpuSession | undefined
	readonly trainTrainerRows: readonly TrainerRow[]
	readonly sealedRows: readonly DecisionRegisterRow[]
	readonly sealedNoulItems: ReadonlyArray<{
		readonly id: string
		readonly state: string
		readonly question: JudgeQuestion
	}>
}): Promise<DecisionEvalBArmMetrics> {
	if (options.cached !== undefined) return options.cached
	const session = requireDecisionWebGpuSession(options.gpu)
	const smolFit = await session.trainHead({
		modelKey: 'smollm2',
		depth: DECISION_SMOLLM2_DEPTH,
		limit: DECISION_SEQUENCE_LIMIT,
		question: DECISION_CORRECTION_NOUL_QUESTION,
		target: 'correction',
		penalties: DECISION_HEAD_PENALTIES,
		seed: DECISION_REGISTER_SEED,
		rows: options.trainTrainerRows,
	})
	const smolEval = await session.evalHead({
		modelKey: 'smollm2',
		limit: DECISION_SEQUENCE_LIMIT,
		headBytes: smolFit.bytes,
		items: options.sealedNoulItems,
	})
	const m = scoreDecisionEvalBArm(
		'smollm2-head',
		options.sealedRows,
		smolEval.items.map((item) => ({
			pCorrection: item.probabilities['true'] ?? 0,
			winnerCorrection: item.winner === 'true',
		})),
		smolEval.items.map((item) => item.ms),
		{ selectedDepth: DECISION_SMOLLM2_DEPTH, trainMs: smolFit.trainMs },
	)
	saveEvalBArmCache(options.tmpDir, 'smollm2-head', options.sealDigest, m)
	return m
}

/** Evaluates or loads inner-CV depth-selected `qwen35-head` for `eval-b`. */
export async function resolveOrEvaluateQwen35EvalBArm(options: {
	readonly cached: DecisionEvalBArmMetrics | undefined
	readonly tmpDir: string
	readonly sealDigest: string
	readonly gpu: StudyWebGpuSession | undefined
	readonly trainTrainerRows: readonly TrainerRow[]
	readonly sealedRows: readonly DecisionRegisterRow[]
	readonly sealedNoulItems: ReadonlyArray<{
		readonly id: string
		readonly state: string
		readonly question: JudgeQuestion
	}>
}): Promise<DecisionEvalBArmMetrics> {
	if (options.cached !== undefined) return options.cached
	const session = requireDecisionWebGpuSession(options.gpu)
	const qwenFits: Array<{
		readonly depth: number
		readonly cvAuc: number
		readonly bytes: Uint8Array<ArrayBuffer>
		readonly trainMs: number
	}> = []
	for (const depth of DECISION_QWEN35_CV_DEPTHS) {
		const fit = await session.trainHead({
			modelKey: 'qwen35',
			depth,
			limit: DECISION_SEQUENCE_LIMIT,
			question: DECISION_CORRECTION_NOUL_QUESTION,
			target: 'correction',
			penalties: DECISION_HEAD_PENALTIES,
			seed: DECISION_REGISTER_SEED,
			rows: options.trainTrainerRows,
		})
		console.log(
			`[eval-b] qwen35-head depth=${depth} cvAuc=${fit.record.metrics['auc']} trainMs=${fit.trainMs}`,
		)
		qwenFits.push({
			depth,
			cvAuc: fit.record.metrics['auc'] ?? 0,
			bytes: fit.bytes,
			trainMs: fit.trainMs,
		})
	}
	const bestQwen = qwenFits.reduce((best, cand) => (cand.cvAuc > best.cvAuc ? cand : best))
	const qwenEval = await session.evalHead({
		modelKey: 'qwen35',
		limit: DECISION_SEQUENCE_LIMIT,
		headBytes: bestQwen.bytes,
		items: options.sealedNoulItems,
	})
	const m = scoreDecisionEvalBArm(
		'qwen35-head',
		options.sealedRows,
		qwenEval.items.map((item) => ({
			pCorrection: item.probabilities['true'] ?? 0,
			winnerCorrection: item.winner === 'true',
		})),
		qwenEval.items.map((item) => item.ms),
		{ selectedDepth: bestQwen.depth, trainMs: bestQwen.trainMs },
	)
	saveEvalBArmCache(options.tmpDir, 'qwen35-head', options.sealDigest, m)
	return m
}

/** Registers the cached `eval-b` LoRA GGUF with validated sidecar timing, or trains and persists both. */
export async function resolveOrRegisterEvalBLoraHandle(options: {
	readonly session: StudyWebGpuSession
	readonly tmpDir: string
	readonly sealDigest: string
	readonly loraGgufPath: string
	readonly loraTrainRows: readonly FinetuneRow[]
}): Promise<{ readonly handle: string; readonly trainMs: number }> {
	if (existsSync(options.loraGgufPath)) {
		const verifiedTrainMs = loadEvalBLoraSidecarMs(options.tmpDir, options.sealDigest)
		const rawBytes = readFileSync(options.loraGgufPath)
		const owned = new Uint8Array(rawBytes.byteLength)
		owned.set(rawBytes)
		const handle = await options.session.registerAdapter(owned)
		return { handle, trainMs: verifiedTrainMs }
	}
	const fit = await options.session.finetune({
		modelKey: 'qwen35',
		mode: 'adapter',
		rows: options.loraTrainRows,
		adapter: {
			rank: DECISION_REGISTER_LORA_SPEC.rank,
			alpha: DECISION_REGISTER_LORA_SPEC.alpha,
			targets: DECISION_REGISTER_LORA_SPEC.targets,
		},
		optimizer: DECISION_REGISTER_LORA_SPEC.optimizer,
		loop: DECISION_REGISTER_LORA_SPEC.loop,
	})
	writeFileSync(options.loraGgufPath, fit.bytes)
	saveEvalBLoraSidecar(options.tmpDir, options.sealDigest, fit.trainMs)
	console.log(
		`[eval-b] qwen35-lora trained ms=${fit.trainMs} stepMs=${fit.meanStepMs} vram=${fit.peakVramBytes}`,
	)
	return { handle: fit.handle, trainMs: fit.trainMs }
}

/** Resolves or evaluates `qwen35-lora-readout` for `eval-b`. */
export async function resolveOrEvaluateEvalBLoraReadout(options: {
	readonly cached: DecisionEvalBArmMetrics | undefined
	readonly session: StudyWebGpuSession
	readonly tmpDir: string
	readonly sealDigest: string
	readonly handle: string
	readonly trainMs: number
	readonly sealedRows: readonly DecisionRegisterRow[]
	readonly sealedCategoryItems: ReadonlyArray<{
		readonly id: string
		readonly state: string
		readonly question: JudgeQuestion
	}>
}): Promise<DecisionEvalBArmMetrics> {
	if (options.cached !== undefined) return options.cached
	const evalOut = await options.session.judgeReadout({
		modelKey: 'qwen35',
		handle: options.handle,
		limit: DECISION_SEQUENCE_LIMIT,
		items: options.sealedCategoryItems,
	})
	const m = scoreDecisionEvalBArm(
		'qwen35-lora-readout',
		options.sealedRows,
		evalOut.items.map((item) => ({
			pCorrection: item.probabilities['correction'] ?? 0,
			winnerCorrection: item.winner === 'correction',
		})),
		evalOut.items.map((item) => item.ms),
		{ selectedDepth: null, trainMs: options.trainMs },
	)
	saveEvalBArmCache(options.tmpDir, 'qwen35-lora-readout', options.sealDigest, m)
	return m
}

/** Resolves or evaluates `qwen35-lora-head` for `eval-b`. */
export async function resolveOrEvaluateEvalBLoraHead(options: {
	readonly cached: DecisionEvalBArmMetrics | undefined
	readonly session: StudyWebGpuSession
	readonly tmpDir: string
	readonly sealDigest: string
	readonly handle: string
	readonly baseTrainMs: number
	readonly selectedDepth: number
	readonly trainTrainerRows: readonly TrainerRow[]
	readonly sealedRows: readonly DecisionRegisterRow[]
	readonly sealedNoulItems: ReadonlyArray<{
		readonly id: string
		readonly state: string
		readonly question: JudgeQuestion
	}>
}): Promise<DecisionEvalBArmMetrics> {
	if (options.cached !== undefined) return options.cached
	const loraHeadFit = await options.session.trainHead({
		modelKey: 'qwen35',
		handle: options.handle,
		depth: options.selectedDepth,
		limit: DECISION_SEQUENCE_LIMIT,
		question: DECISION_CORRECTION_NOUL_QUESTION,
		target: 'correction',
		penalties: DECISION_HEAD_PENALTIES,
		seed: DECISION_REGISTER_SEED,
		rows: options.trainTrainerRows,
	})
	const loraHeadEval = await options.session.evalHead({
		modelKey: 'qwen35',
		handle: options.handle,
		limit: DECISION_SEQUENCE_LIMIT,
		headBytes: loraHeadFit.bytes,
		items: options.sealedNoulItems,
	})
	const m = scoreDecisionEvalBArm(
		'qwen35-lora-head',
		options.sealedRows,
		loraHeadEval.items.map((item) => ({
			pCorrection: item.probabilities['true'] ?? 0,
			winnerCorrection: item.winner === 'true',
		})),
		loraHeadEval.items.map((item) => item.ms),
		{
			selectedDepth: options.selectedDepth,
			trainMs: options.baseTrainMs + loraHeadFit.trainMs,
		},
	)
	saveEvalBArmCache(options.tmpDir, 'qwen35-lora-head', options.sealDigest, m)
	return m
}

/** Resolves or evaluates both `qwen35-lora-readout` and `qwen35-lora-head` for `eval-b`. */
export async function resolveOrEvaluateEvalBLoraArms(options: {
	readonly cachedLoraReadout: DecisionEvalBArmMetrics | undefined
	readonly cachedLoraHead: DecisionEvalBArmMetrics | undefined
	readonly tmpDir: string
	readonly sealDigest: string
	readonly gpu: StudyWebGpuSession | undefined
	readonly selectedDepth: number
	readonly loraTrainRows: readonly FinetuneRow[]
	readonly trainTrainerRows: readonly TrainerRow[]
	readonly sealedRows: readonly DecisionRegisterRow[]
	readonly sealedCategoryItems: ReadonlyArray<{
		readonly id: string
		readonly state: string
		readonly question: JudgeQuestion
	}>
	readonly sealedNoulItems: ReadonlyArray<{
		readonly id: string
		readonly state: string
		readonly question: JudgeQuestion
	}>
}): Promise<{
	readonly loraReadoutMetrics: DecisionEvalBArmMetrics
	readonly loraHeadMetrics: DecisionEvalBArmMetrics
}> {
	if (options.cachedLoraReadout !== undefined && options.cachedLoraHead !== undefined) {
		return {
			loraReadoutMetrics: options.cachedLoraReadout,
			loraHeadMetrics: options.cachedLoraHead,
		}
	}
	const session = requireDecisionWebGpuSession(options.gpu)
	const loraGgufPath = join(options.tmpDir, 'eval-b-qwen35-lora.gguf')
	const loraHandleAndTime = await resolveOrRegisterEvalBLoraHandle({
		session,
		tmpDir: options.tmpDir,
		sealDigest: options.sealDigest,
		loraGgufPath,
		loraTrainRows: options.loraTrainRows,
	})
	const loraReadoutMetrics = await resolveOrEvaluateEvalBLoraReadout({
		cached: options.cachedLoraReadout,
		session,
		tmpDir: options.tmpDir,
		sealDigest: options.sealDigest,
		handle: loraHandleAndTime.handle,
		trainMs: loraHandleAndTime.trainMs,
		sealedRows: options.sealedRows,
		sealedCategoryItems: options.sealedCategoryItems,
	})
	console.log(
		`[eval-b] qwen35-lora-readout f1=${loraReadoutMetrics.f1} auc=${loraReadoutMetrics.auc} hnFpr=${loraReadoutMetrics.hardNegativeFpr}`,
	)
	const loraHeadMetrics = await resolveOrEvaluateEvalBLoraHead({
		cached: options.cachedLoraHead,
		session,
		tmpDir: options.tmpDir,
		sealDigest: options.sealDigest,
		handle: loraHandleAndTime.handle,
		baseTrainMs: loraReadoutMetrics.trainMs ?? loraHandleAndTime.trainMs,
		selectedDepth: options.selectedDepth,
		trainTrainerRows: options.trainTrainerRows,
		sealedRows: options.sealedRows,
		sealedNoulItems: options.sealedNoulItems,
	})
	console.log(
		`[eval-b] qwen35-lora-head f1=${loraHeadMetrics.f1} auc=${loraHeadMetrics.auc} hnFpr=${loraHeadMetrics.hardNegativeFpr}`,
	)
	return { loraReadoutMetrics, loraHeadMetrics }
}

/** Resolves or evaluates the `shuffled-control` falsification arm for `eval-b`. */
export async function resolveOrEvaluateShuffledControlArm(options: {
	readonly cached: DecisionEvalBArmMetrics | undefined
	readonly tmpDir: string
	readonly sealDigest: string
	readonly gpu: StudyWebGpuSession | undefined
	readonly selectedDepth: number
	readonly trainTrainerRows: readonly TrainerRow[]
	readonly sealedRows: readonly DecisionRegisterRow[]
	readonly sealedNoulItems: ReadonlyArray<{
		readonly id: string
		readonly state: string
		readonly question: JudgeQuestion
	}>
}): Promise<DecisionEvalBArmMetrics> {
	if (options.cached !== undefined) return options.cached
	const session = requireDecisionWebGpuSession(options.gpu)
	const rng = seededRandom(DECISION_REGISTER_SEED + 999)
	const shuffledLabels = options.trainTrainerRows
		.map((row) => ({ label: row.label, k: rng() }))
		.toSorted((a, b) => a.k - b.k)
		.map((item) => item.label)
	const shuffledTrainerRows: readonly TrainerRow[] = options.trainTrainerRows.map((row, idx) => ({
		state: row.state,
		label: shuffledLabels[idx] ?? row.label,
		...(row.group === undefined ? {} : { group: row.group }),
	}))
	const shuffledFit = await session.trainHead({
		modelKey: 'qwen35',
		depth: options.selectedDepth,
		limit: DECISION_SEQUENCE_LIMIT,
		question: DECISION_CORRECTION_NOUL_QUESTION,
		target: 'correction',
		penalties: DECISION_HEAD_PENALTIES,
		seed: DECISION_REGISTER_SEED,
		rows: shuffledTrainerRows,
	})
	const shuffledEval = await session.evalHead({
		modelKey: 'qwen35',
		limit: DECISION_SEQUENCE_LIMIT,
		headBytes: shuffledFit.bytes,
		items: options.sealedNoulItems,
	})
	const m = scoreDecisionEvalBArm(
		'shuffled-control',
		options.sealedRows,
		shuffledEval.items.map((item) => ({
			pCorrection: item.probabilities['true'] ?? 0,
			winnerCorrection: item.winner === 'true',
		})),
		shuffledEval.items.map((item) => item.ms),
		{ selectedDepth: options.selectedDepth, trainMs: shuffledFit.trainMs },
	)
	saveEvalBArmCache(options.tmpDir, 'shuffled-control', options.sealDigest, m)
	return m
}

/** Loads cached `eval-c` `tev1:0.8b` metrics when bound to the exact FinQA `sealed-verify.jsonl` SHA-256. */
export function loadCachedEvalCTev1Arm(
	cachePath: string,
	sealedVerifySha256: string,
	expectedLength: number,
): DecisionEvalCArmMetrics | undefined {
	if (!existsSync(cachePath)) return undefined
	const parsed = parseJSON(readFileSync(cachePath, 'utf8'))
	if (!isRecord(parsed) || parsed['sealedVerifySha256'] !== sealedVerifySha256) {
		return undefined
	}
	const arm = parsed['tev1']
	if (!isDecisionEvalCArmMetrics(arm) || arm.arm !== 'tev1:0.8b') {
		return undefined
	}
	if (arm.verifyCorrectFlags.length !== expectedLength) {
		return undefined
	}
	console.log(`[eval-c] cached tev1:0.8b sha256=${sealedVerifySha256} acc=${arm.verifyAccuracy}`)
	return arm
}

/** Evaluates isolated Ollama `tev1:0.8b` on FinQA `sealed-verify.jsonl` and writes cache JSON. */
export async function evaluateAndCacheEvalCTev1Arm(
	cachePath: string,
	sealedVerifySha256: string,
	sealedRows: ReadonlyArray<{ readonly state: string; readonly label: string }>,
): Promise<DecisionEvalCArmMetrics> {
	const daemon = await startStudySystemOneDaemon()
	try {
		const probs: Array<Readonly<Record<string, number>>> = []
		const flags: number[] = []
		const msList: number[] = []
		for (const row of sealedRows) {
			const t0 = performance.now()
			const res = await daemon.judge.ask(
				{ state: row.state, questions: { q: FINQA_VERIFY_QUESTION } },
				new AbortController().signal,
			)
			msList.push(performance.now() - t0)
			const dist = extractStudyJudgeProbabilities(res.answers['q'])
			const pCons = dist['consistent'] ?? 0
			const pDisc = dist['discrepant'] ?? 0
			const winner = pCons >= pDisc ? 'consistent' : 'discrepant'
			flags.push(winner === row.label ? 1 : 0)
			probs.push({ consistent: pCons, discrepant: pDisc })
		}
		const consistentProbs = probs.map((p) => p['consistent'] ?? 0)
		const lat = computeLatencyStats(msList)
		const fresh: DecisionEvalCArmMetrics = {
			arm: 'tev1:0.8b',
			verifyAccuracy: roundStudyMetric(
				flags.reduce<number>((a, b) => a + b, 0) / Math.max(1, sealedRows.length),
			),
			verifyAuc: roundStudyMetric(
				computeAUC(
					consistentProbs,
					sealedRows.map((r) => r.label === 'consistent'),
				),
			),
			calibration: computeStudyCalibrationStats(
				probs,
				sealedRows.map((r) => r.label),
			),
			latencyP50Ms: roundStudyMetric(lat.median),
			meanLatencyMs: roundStudyMetric(lat.mean),
			verifyCorrectFlags: flags,
			verifyConsistentProbs: consistentProbs.map(roundStudyMetric),
		}
		writeFileSync(
			cachePath,
			`${JSON.stringify({ sealedVerifySha256, tev1: fresh }, null, '\t')}\n`,
			'utf8',
		)
		return fresh
	} finally {
		await daemon.destroy()
	}
}

/** Generates and seals `register-train` and `register-sealed` JSONL artifacts plus `seal.json`. */
export async function runDecisionSealPhase(studyDir: string): Promise<void> {
	const tmpDir = resolveDecisionsTmpDir(studyDir)
	mkdirSync(tmpDir, { recursive: true })
	const bundle = generateDecisionRegisterBundle(DECISION_REGISTER_SEED)
	writeFileSync(
		join(tmpDir, 'register-train.jsonl'),
		`${bundle.trainRows.map((r) => JSON.stringify(r)).join('\n')}\n`,
		'utf8',
	)
	writeFileSync(
		join(tmpDir, 'register-train.provenance.ndjson'),
		`${bundle.trainProvenance.map((r) => JSON.stringify(r)).join('\n')}\n`,
		'utf8',
	)
	writeFileSync(
		join(tmpDir, 'register-sealed.jsonl'),
		`${bundle.sealedRows.map((r) => JSON.stringify(r)).join('\n')}\n`,
		'utf8',
	)
	writeFileSync(
		join(tmpDir, 'register-sealed.provenance.ndjson'),
		`${bundle.sealedProvenance.map((r) => JSON.stringify(r)).join('\n')}\n`,
		'utf8',
	)
	writeFileSync(
		join(studyDir, 'seal.json'),
		`${JSON.stringify(bundle.manifest, null, '\t')}\n`,
		'utf8',
	)
	console.log(
		JSON.stringify(
			{
				phase: 'seal',
				digest: bundle.manifest.digest,
				counts: bundle.manifest.counts,
			},
			null,
			2,
		),
	)
}

/** Executes `eval-a`: `SmolLM2-135M` vs `Qwen3.5-0.8B` depth-scanned heads on sealed `studies/records`. */
export async function runDecisionEvalAPhase(studyDir: string): Promise<DecisionEvalAReport> {
	const recordsDir = resolve(studyDir, '../records')
	const tmpDir = resolveDecisionsTmpDir(studyDir)
	mkdirSync(tmpDir, { recursive: true })
	const seal = readStudySealManifest(recordsDir)
	const bundle = generateStudyRecordsBundle(seal.seed)

	const trainVerdicts = STUDY_RECORDS_TRAIN_DOMAINS.flatMap((d) => bundle.rowsByDomain[d]).filter(
		(row) => row.task === 'verdict',
	)
	const sealedVerdicts = [
		...STUDY_RECORDS_TEST_DOMAINS.flatMap((d) => bundle.rowsByDomain[d]),
		...STUDY_RECORDS_KEEP_DOMAINS.flatMap((d) => bundle.rowsByDomain[d]),
	].filter((row) => row.task === 'verdict')

	const trainTrainerRows: readonly TrainerRow[] = trainVerdicts.map((row) => ({
		state: row.state,
		label: row.label,
		group: row.group,
	}))
	const sealedItems = sealedVerdicts.map((row) => ({
		id: row.id,
		state: row.state,
		question: DECISION_RECORDS_VERDICT_QUESTION,
	}))

	const gpu = await openStudyWebGpuSession()
	try {
		const smolFit = await gpu.trainHead({
			modelKey: 'smollm2',
			depth: DECISION_SMOLLM2_DEPTH,
			limit: DECISION_SEQUENCE_LIMIT,
			question: DECISION_RECORDS_VERDICT_QUESTION,
			penalties: DECISION_HEAD_PENALTIES,
			seed: DECISION_REGISTER_SEED,
			rows: trainTrainerRows,
		})
		writeFileSync(join(tmpDir, 'eval-a-smollm2-head.gguf'), smolFit.bytes)
		const smolEval = await gpu.evalHead({
			modelKey: 'smollm2',
			limit: DECISION_SEQUENCE_LIMIT,
			headBytes: smolFit.bytes,
			items: sealedItems,
		})
		console.log(
			`[eval-a] smollm2 head trained ms=${smolFit.trainMs} cvAuc=${smolFit.record.metrics['auc']}`,
		)

		const qwenDepthFits: Array<{
			readonly scan: DecisionDepthCvReading
			readonly bytes: Uint8Array<ArrayBuffer>
			readonly labels: DecisionEvalAArmMetrics['headLabels']
			readonly base: DecisionEvalAArmMetrics['modelDigest']
		}> = []
		for (const depth of DECISION_QWEN35_CV_DEPTHS) {
			const fit = await gpu.trainHead({
				modelKey: 'qwen35',
				depth,
				limit: DECISION_SEQUENCE_LIMIT,
				question: DECISION_RECORDS_VERDICT_QUESTION,
				penalties: DECISION_HEAD_PENALTIES,
				seed: DECISION_REGISTER_SEED,
				rows: trainTrainerRows,
			})
			qwenDepthFits.push({
				scan: {
					depth,
					cvAuc: roundStudyMetric(fit.record.metrics['auc'] ?? 0),
					cvAccuracy: roundStudyMetric(fit.record.metrics['accuracy'] ?? 0),
					penalty: fit.record.metrics['penalty'] ?? 0.1,
					trainMs: fit.trainMs,
				},
				bytes: fit.bytes,
				labels: fit.labels,
				base: fit.base,
			})
			console.log(
				`[eval-a] qwen35 depth=${depth} cvAuc=${roundStudyMetric(fit.record.metrics['auc'] ?? 0)} trainMs=${fit.trainMs}`,
			)
		}

		const winningQwen = qwenDepthFits.reduce((best, cand) =>
			cand.scan.cvAuc > best.scan.cvAuc ? cand : best,
		)
		writeFileSync(join(tmpDir, 'eval-a-qwen35-head.gguf'), winningQwen.bytes)
		const qwenEval = await gpu.evalHead({
			modelKey: 'qwen35',
			limit: DECISION_SEQUENCE_LIMIT,
			headBytes: winningQwen.bytes,
			items: sealedItems,
		})

		await gpu.destroy()

		const cpuSampleStates = sealedVerdicts.slice(0, 20).map((r) => r.state)
		const smolCpu = await benchmarkCpu15HeadLatency({
			modelKey: 'smollm2',
			headBytes: smolFit.bytes,
			limit: DECISION_SEQUENCE_LIMIT,
			question: DECISION_RECORDS_VERDICT_QUESTION,
			states: cpuSampleStates,
		})
		const qwenCpu = await benchmarkCpu15HeadLatency({
			modelKey: 'qwen35',
			headBytes: winningQwen.bytes,
			limit: DECISION_SEQUENCE_LIMIT,
			question: DECISION_RECORDS_VERDICT_QUESTION,
			states: cpuSampleStates,
		})

		const smolScored = scoreDecisionEvalAHead(smolEval, sealedVerdicts)
		const qwenScored = scoreDecisionEvalAHead(qwenEval, sealedVerdicts)

		const report: DecisionEvalAReport = {
			sealRecordsDigest: seal.digest,
			sealedRowCount: sealedVerdicts.length,
			smollm2: {
				model: 'smollm2:135m-instruct-q8_0',
				modelDigest: smolFit.base,
				selectedDepth: DECISION_SMOLLM2_DEPTH,
				cvScan: [
					{
						depth: DECISION_SMOLLM2_DEPTH,
						cvAuc: roundStudyMetric(smolFit.record.metrics['auc'] ?? 0),
						cvAccuracy: roundStudyMetric(smolFit.record.metrics['accuracy'] ?? 0),
						penalty: smolFit.record.metrics['penalty'] ?? 0.1,
						trainMs: smolFit.trainMs,
					},
				],
				trainMs: smolFit.trainMs,
				accuracy: smolScored.accuracy,
				auc: smolScored.auc,
				calibration: smolScored.calibration,
				headLabels: smolFit.labels,
				webgpuLatencyP50Ms: smolScored.webgpuLatencyP50Ms,
				cpu15LatencyP50Ms: smolCpu.p50Ms,
				cpu15LatencyMeanMs: smolCpu.meanMs,
				correctFlags: smolScored.correctFlags,
				metProbs: smolScored.metProbs,
			},
			qwen35: {
				model: 'qwen3.5:0.8b',
				modelDigest: winningQwen.base,
				selectedDepth: winningQwen.scan.depth,
				cvScan: qwenDepthFits.map((entry) => entry.scan),
				trainMs: winningQwen.scan.trainMs,
				accuracy: qwenScored.accuracy,
				auc: qwenScored.auc,
				calibration: qwenScored.calibration,
				headLabels: winningQwen.labels,
				webgpuLatencyP50Ms: qwenScored.webgpuLatencyP50Ms,
				cpu15LatencyP50Ms: qwenCpu.p50Ms,
				cpu15LatencyMeanMs: qwenCpu.meanMs,
				correctFlags: qwenScored.correctFlags,
				metProbs: qwenScored.metProbs,
			},
			qwenVsSmollm2: computePairedBootstrap(smolScored.correctFlags, qwenScored.correctFlags, {
				groups: sealedVerdicts.map((r) => r.group),
				resamples: 1000,
				permutations: 1000,
				seed: DECISION_REGISTER_SEED,
			}),
		}

		const prev = loadExistingDecisionSuiteReport(studyDir)
		saveDecisionSuiteReport(studyDir, { ...prev, date: DECISION_STUDY_DATE, evalA: report })
		console.log(
			JSON.stringify(
				{
					phase: 'eval-a',
					smollm2: {
						accuracy: report.smollm2.accuracy,
						auc: report.smollm2.auc,
						cpu15LatencyP50Ms: report.smollm2.cpu15LatencyP50Ms,
					},
					qwen35: {
						selectedDepth: report.qwen35.selectedDepth,
						accuracy: report.qwen35.accuracy,
						auc: report.qwen35.auc,
						cpu15LatencyP50Ms: report.qwen35.cpu15LatencyP50Ms,
					},
					delta: report.qwenVsSmollm2.delta,
				},
				null,
				2,
			),
		)
		return report
	} catch (error) {
		await gpu.destroy().catch(() => undefined)
		throw error
	}
}

/** Executes `eval-b`: 7-arm binary register correction evaluation vs `tev1:0.8b`. */
export async function runDecisionEvalBPhase(studyDir: string): Promise<DecisionEvalBReport> {
	const sealRaw = parseJSON(readFileSync(join(studyDir, 'seal.json'), 'utf8'))
	if (!isDecisionRegisterSealManifest(sealRaw)) {
		throw new Error('Missing or invalid studies/decisions/seal.json; run --phase seal first.')
	}
	const tmpDir = resolveDecisionsTmpDir(studyDir)
	const trainRows: readonly DecisionRegisterRow[] = parseDecisionRegisterJsonl(
		readFileSync(join(tmpDir, 'register-train.jsonl'), 'utf8'),
	)
	const sealedRows: readonly DecisionRegisterRow[] = parseDecisionRegisterJsonl(
		readFileSync(join(tmpDir, 'register-sealed.jsonl'), 'utf8'),
	)
	const trainTrainerRows = buildRegisterTrainerRows(trainRows)
	const loraTrainRows: readonly FinetuneRow[] = buildRegisterLoraRows(trainRows).filter((row) =>
		isFinetuneRow(row),
	)

	const keywordMetrics = resolveOrEvaluateKeywordFloorArm(tmpDir, sealRaw.digest, sealedRows)
	console.log(
		`[eval-b] keyword-floor f1=${keywordMetrics.f1} hnFpr=${keywordMetrics.hardNegativeFpr}`,
	)

	const tev1Metrics = await resolveOrEvaluateTev1EvalBArm(tmpDir, sealRaw.digest, sealedRows)
	console.log(
		`[eval-b] tev1:0.8b f1=${tev1Metrics.f1} auc=${tev1Metrics.auc} hnFpr=${tev1Metrics.hardNegativeFpr}`,
	)

	const sealedNoulItems = sealedRows.map((row) => ({
		id: row.id,
		state: row.state,
		question: DECISION_CORRECTION_NOUL_QUESTION,
	}))
	const sealedCategoryItems = sealedRows.map((row) => ({
		id: row.id,
		state: row.state,
		question: LEDGER_QUESTIONS.category,
	}))

	const cachedSmol = loadEvalBArmCache(tmpDir, 'smollm2-head', sealRaw.digest)
	const cachedQwen = loadEvalBArmCache(tmpDir, 'qwen35-head', sealRaw.digest)
	const cachedLoraReadout = loadEvalBArmCache(tmpDir, 'qwen35-lora-readout', sealRaw.digest)
	const cachedLoraHead = loadEvalBArmCache(tmpDir, 'qwen35-lora-head', sealRaw.digest)
	const cachedShuffled = loadEvalBArmCache(tmpDir, 'shuffled-control', sealRaw.digest)
	const gpu =
		cachedSmol !== undefined &&
		cachedQwen !== undefined &&
		cachedLoraReadout !== undefined &&
		cachedLoraHead !== undefined &&
		cachedShuffled !== undefined
			? undefined
			: await openStudyWebGpuSession()
	try {
		const smollm2Metrics = await resolveOrEvaluateSmollm2EvalBArm({
			cached: cachedSmol,
			tmpDir,
			sealDigest: sealRaw.digest,
			gpu,
			trainTrainerRows,
			sealedRows,
			sealedNoulItems,
		})
		console.log(
			`[eval-b] smollm2-head f1=${smollm2Metrics.f1} auc=${smollm2Metrics.auc} hnFpr=${smollm2Metrics.hardNegativeFpr}`,
		)

		const qwenMetrics = await resolveOrEvaluateQwen35EvalBArm({
			cached: cachedQwen,
			tmpDir,
			sealDigest: sealRaw.digest,
			gpu,
			trainTrainerRows,
			sealedRows,
			sealedNoulItems,
		})
		const selectedDepth = qwenMetrics.selectedDepth
		if (selectedDepth === null) {
			throw new Error('qwen35-head returned null selectedDepth in eval-b.')
		}
		console.log(
			`[eval-b] qwen35-head depth=${selectedDepth} f1=${qwenMetrics.f1} auc=${qwenMetrics.auc} hnFpr=${qwenMetrics.hardNegativeFpr}`,
		)

		const { loraReadoutMetrics, loraHeadMetrics } = await resolveOrEvaluateEvalBLoraArms({
			cachedLoraReadout,
			cachedLoraHead,
			tmpDir,
			sealDigest: sealRaw.digest,
			gpu,
			selectedDepth,
			loraTrainRows,
			trainTrainerRows,
			sealedRows,
			sealedCategoryItems,
			sealedNoulItems,
		})

		const shuffledMetrics = await resolveOrEvaluateShuffledControlArm({
			cached: cachedShuffled,
			tmpDir,
			sealDigest: sealRaw.digest,
			gpu,
			selectedDepth,
			trainTrainerRows,
			sealedRows,
			sealedNoulItems,
		})
		console.log(
			`[eval-b] shuffled-control f1=${shuffledMetrics.f1} auc=${shuffledMetrics.auc} hnFpr=${shuffledMetrics.hardNegativeFpr}`,
		)

		const groups = sealedRows.map((row) => row.group)
		const boot = {
			groups,
			resamples: 1000,
			permutations: 1000,
			seed: DECISION_REGISTER_SEED,
		}
		const report: DecisionEvalBReport = {
			registerSealDigest: sealRaw.digest,
			sealedRowCount: sealedRows.length,
			correctionCount: sealedRows.filter((r) => r.isCorrection).length,
			hardNegativeCount: sealedRows.filter((r) => r.hardNegative).length,
			arms: {
				'keyword-floor': keywordMetrics,
				'tev1:0.8b': tev1Metrics,
				'smollm2-head': smollm2Metrics,
				'qwen35-head': qwenMetrics,
				'qwen35-lora-readout': loraReadoutMetrics,
				'qwen35-lora-head': loraHeadMetrics,
				'shuffled-control': shuffledMetrics,
			},
			comparisons: {
				smollm2HeadVsTev1: computePairedBootstrap(
					tev1Metrics.correctFlags,
					smollm2Metrics.correctFlags,
					boot,
				),
				qwen35HeadVsTev1: computePairedBootstrap(
					tev1Metrics.correctFlags,
					qwenMetrics.correctFlags,
					boot,
				),
				qwen35LoraHeadVsTev1: computePairedBootstrap(
					tev1Metrics.correctFlags,
					loraHeadMetrics.correctFlags,
					boot,
				),
				qwen35LoraReadoutVsTev1: computePairedBootstrap(
					tev1Metrics.correctFlags,
					loraReadoutMetrics.correctFlags,
					boot,
				),
				qwen35HeadVsKeyword: computePairedBootstrap(
					keywordMetrics.correctFlags,
					qwenMetrics.correctFlags,
					boot,
				),
				qwen35LoraHeadVsKeyword: computePairedBootstrap(
					keywordMetrics.correctFlags,
					loraHeadMetrics.correctFlags,
					boot,
				),
				qwen35LoraHeadVsShuffled: computePairedBootstrap(
					shuffledMetrics.correctFlags,
					loraHeadMetrics.correctFlags,
					boot,
				),
			},
		}

		const prev = loadExistingDecisionSuiteReport(studyDir)
		saveDecisionSuiteReport(studyDir, { ...prev, date: DECISION_STUDY_DATE, evalB: report })
		console.log(
			JSON.stringify(
				{
					phase: 'eval-b',
					keywordFloor: {
						recall: keywordMetrics.recall,
						precision: keywordMetrics.precision,
						f1: keywordMetrics.f1,
						hardNegativeFpr: keywordMetrics.hardNegativeFpr,
					},
					tev1: {
						recall: tev1Metrics.recall,
						precision: tev1Metrics.precision,
						f1: tev1Metrics.f1,
						auc: tev1Metrics.auc,
						hardNegativeFpr: tev1Metrics.hardNegativeFpr,
					},
					smollm2Head: {
						f1: smollm2Metrics.f1,
						auc: smollm2Metrics.auc,
						hardNegativeFpr: smollm2Metrics.hardNegativeFpr,
					},
					qwen35Head: {
						f1: qwenMetrics.f1,
						auc: qwenMetrics.auc,
						hardNegativeFpr: qwenMetrics.hardNegativeFpr,
					},
					qwen35LoraReadout: {
						f1: loraReadoutMetrics.f1,
						auc: loraReadoutMetrics.auc,
						hardNegativeFpr: loraReadoutMetrics.hardNegativeFpr,
					},
					qwen35LoraHead: {
						f1: loraHeadMetrics.f1,
						auc: loraHeadMetrics.auc,
						hardNegativeFpr: loraHeadMetrics.hardNegativeFpr,
					},
				},
				null,
				2,
			),
		)
		return report
	} finally {
		if (gpu !== undefined) {
			await gpu.destroy()
		}
	}
}

/** Executes `eval-c`: isolated Ollama `tev1:0.8b` vs FinQA WebGPU arms on sealed FinQA. */
export async function runDecisionEvalCPhase(studyDir: string): Promise<DecisionEvalCReport> {
	const finqaDir = resolve(studyDir, '../finqa')
	const finqaSealRaw = parseJSON(readFileSync(join(finqaDir, 'seal.json'), 'utf8'))
	const finqaResultsRaw = parseJSON(readFileSync(join(finqaDir, 'results.json'), 'utf8'))
	if (!isFinQASealManifest(finqaSealRaw) || !isFinQAEvalReport(finqaResultsRaw)) {
		throw new Error('Missing valid studies/finqa seal.json or results.json; run Unit 4.1 first.')
	}

	const finqaTmpDir = resolve(studyDir, '../../tmp/studies/finqa')
	const sealedVerifyPath = join(finqaTmpDir, 'sealed-verify.jsonl')
	const sealedVerifyText = readFileSync(sealedVerifyPath, 'utf8')
	const sealedVerifySha256 = computeStudyTextSHA256(sealedVerifyText)
	if (finqaSealRaw.artifacts['sealed-verify.jsonl']?.sha256 !== sealedVerifySha256) {
		throw new Error('FinQA sealed-verify.jsonl SHA-256 does not match studies/finqa/seal.json.')
	}
	const sealedRows = parseFinQAVerifyJsonl(sealedVerifyText)

	const tmpDir = resolveDecisionsTmpDir(studyDir)
	mkdirSync(tmpDir, { recursive: true })
	const evalCTev1CachePath = join(tmpDir, 'evalc-tev1.json')
	const tev1Scored =
		loadCachedEvalCTev1Arm(evalCTev1CachePath, sealedVerifySha256, sealedRows.length) ??
		(await evaluateAndCacheEvalCTev1Arm(evalCTev1CachePath, sealedVerifySha256, sealedRows))

	const baseArm = projectFinQAArmToEvalC('qwen35-base', finqaResultsRaw.arms.base)
	const rawArm = projectFinQAArmToEvalC('qwen35-raw', finqaResultsRaw.arms.raw)
	const cleanArm = projectFinQAArmToEvalC('qwen35-clean', finqaResultsRaw.arms.clean)
	const shuffledArm = projectFinQAArmToEvalC('qwen35-shuffled', finqaResultsRaw.arms.shuffled)

	const boot = {
		groups: sealedRows.map((r) => r.group),
		resamples: 1000,
		permutations: 1000,
		seed: DECISION_REGISTER_SEED,
	}
	const report: DecisionEvalCReport = {
		finqaSealDigest: finqaSealRaw.digest,
		sealedRowCount: sealedRows.length,
		arms: {
			tev1: tev1Scored,
			base: baseArm,
			raw: rawArm,
			clean: cleanArm,
			shuffled: shuffledArm,
		},
		comparisons: {
			cleanVsTev1: computePairedBootstrap(
				tev1Scored.verifyCorrectFlags,
				cleanArm.verifyCorrectFlags,
				boot,
			),
			tev1VsBase: computePairedBootstrap(
				baseArm.verifyCorrectFlags,
				tev1Scored.verifyCorrectFlags,
				boot,
			),
			cleanVsBase: finqaResultsRaw.comparisons.cleanVsBase,
			cleanVsRaw: finqaResultsRaw.comparisons.cleanVsRaw,
			cleanVsShuffled: finqaResultsRaw.comparisons.cleanVsShuffled,
		},
	}

	const prev = loadExistingDecisionSuiteReport(studyDir)
	saveDecisionSuiteReport(studyDir, { ...prev, date: DECISION_STUDY_DATE, evalC: report })
	console.log(
		JSON.stringify(
			{
				phase: 'eval-c',
				tev1: {
					acc: tev1Scored.verifyAccuracy,
					auc: tev1Scored.verifyAuc,
					p50Ms: tev1Scored.latencyP50Ms,
				},
				clean: { acc: cleanArm.verifyAccuracy, auc: cleanArm.verifyAuc },
				raw: { acc: rawArm.verifyAccuracy, auc: rawArm.verifyAuc },
				base: { acc: baseArm.verifyAccuracy, auc: baseArm.verifyAuc },
				shuffled: { acc: shuffledArm.verifyAccuracy, auc: shuffledArm.verifyAuc },
				cleanVsTev1Delta: report.comparisons.cleanVsTev1.delta,
			},
			null,
			2,
		),
	)
	return report
}

/** Checks element-for-element equality of two `HeadWeights` bundles after `calibrateHead`. */
export function areDecisionHeadWeightsEqual(left: HeadWeights, right: HeadWeights): boolean {
	const pairs: ReadonlyArray<readonly [Float32Array, Float32Array]> = [
		[left.matrix, right.matrix],
		[left.bias, right.bias],
		[left.mean, right.mean],
		[left.scale, right.scale],
	]
	return pairs.every(
		([a, b]) => a.length === b.length && a.every((value, index) => value === b[index]),
	)
}

/** Scores binary verdict head predictions over an evaluation split (`permit` or `audit`). */
export function scoreDecisionVerdictSplit(
	evalOutcome: StudyWebGpuJudgeOutcome,
	evalRows: ReadonlyArray<{ readonly label: StudyRecordLabel }>,
): {
	readonly accuracy: number
	readonly auc: number
	readonly ece: number
	readonly brier: number
} {
	const correct = evalOutcome.items.filter(
		(item, idx) => item.winner === evalRows[idx]?.label,
	).length
	const metProbs = evalOutcome.items.map((item) => item.probabilities['met'] ?? 0)
	const positives = evalRows.map((row) => row.label === 'met')
	const calStats = computeStudyCalibrationStats(
		evalOutcome.items.map((item) => item.probabilities),
		evalRows.map((row) => row.label),
	)
	return {
		accuracy: roundStudyMetric(correct / Math.max(1, evalRows.length)),
		auc: roundStudyMetric(computeAUC(metProbs, positives)),
		ece: calStats.ece,
		brier: calStats.brier,
	}
}

/** Runs live target-domain `calibrateHead` + shuffled control on strictly disjoint slices for one model and domain. */
export async function evaluateDecisionDomainRecalibration(options: {
	readonly gpu: StudyWebGpuSession
	readonly modelKey: StudyModelKey
	readonly domain: 'permit' | 'audit'
	readonly headBytes: Uint8Array<ArrayBuffer>
	readonly calibrationRows: readonly TrainerRow[]
	readonly evalRows: ReadonlyArray<{
		readonly id: string
		readonly state: string
		readonly label: StudyRecordLabel
	}>
	readonly shuffleSeed: number
}): Promise<DecisionRecalibrationSplitMetrics> {
	const { gpu, modelKey, domain, headBytes, calibrationRows, evalRows, shuffleSeed } = options
	const origHeader = readGGUFHeader(headBytes)
	const origRecord = readHeadRecord(origHeader.metadata)
	const origWeights = readHeadWeights(headBytes, origHeader, origRecord.labels.length)

	const evalItems = evalRows.map((row) => ({
		id: row.id,
		state: row.state,
		question: DECISION_RECORDS_VERDICT_QUESTION,
	}))
	const beforeOutcome = await gpu.evalHead({
		modelKey,
		limit: DECISION_SEQUENCE_LIMIT,
		headBytes,
		items: evalItems,
	})
	const beforeMetrics = scoreDecisionVerdictSplit(beforeOutcome, evalRows)

	const recalibrated = await gpu.calibrateHead({
		modelKey,
		limit: DECISION_SEQUENCE_LIMIT,
		headBytes,
		question: DECISION_RECORDS_VERDICT_QUESTION,
		rows: calibrationRows,
	})
	const nextHeader = readGGUFHeader(recalibrated.bytes)
	const nextRecord = readHeadRecord(nextHeader.metadata)
	const nextWeights = readHeadWeights(recalibrated.bytes, nextHeader, nextRecord.labels.length)
	const weightsPreserved = areDecisionHeadWeightsEqual(origWeights, nextWeights)

	const afterOutcome = await gpu.evalHead({
		modelKey,
		limit: DECISION_SEQUENCE_LIMIT,
		headBytes: recalibrated.bytes,
		items: evalItems,
	})
	const afterMetrics = scoreDecisionVerdictSplit(afterOutcome, evalRows)

	const rng = seededRandom(shuffleSeed)
	const shuffledLabels = calibrationRows
		.map((row) => ({ label: row.label, key: rng() }))
		.toSorted((left, right) => left.key - right.key)
		.map((entry) => entry.label)
	const shuffledRows: readonly TrainerRow[] = calibrationRows.map((row, idx) => ({
		state: row.state,
		label: shuffledLabels[idx] ?? row.label,
		...(row.group === undefined ? {} : { group: row.group }),
	}))
	const shuffledCalibrated = await gpu.calibrateHead({
		modelKey,
		limit: DECISION_SEQUENCE_LIMIT,
		headBytes,
		question: DECISION_RECORDS_VERDICT_QUESTION,
		rows: shuffledRows,
	})
	const shuffledOutcome = await gpu.evalHead({
		modelKey,
		limit: DECISION_SEQUENCE_LIMIT,
		headBytes: shuffledCalibrated.bytes,
		items: evalItems,
	})
	const shuffledMetrics = scoreDecisionVerdictSplit(shuffledOutcome, evalRows)

	return {
		domain,
		calibrationRows: calibrationRows.length,
		evalRows: evalRows.length,
		beforeCalibration: {
			temperature: roundStudyMetric(recalibrated.before.temperature),
			bias: recalibrated.before.bias.map(roundStudyMetric),
		},
		afterCalibration: {
			temperature: roundStudyMetric(recalibrated.calibration.temperature),
			bias: recalibrated.calibration.bias.map(roundStudyMetric),
		},
		beforeAccuracy: beforeMetrics.accuracy,
		afterAccuracy: afterMetrics.accuracy,
		beforeEce: beforeMetrics.ece,
		afterEce: afterMetrics.ece,
		beforeBrier: beforeMetrics.brier,
		afterBrier: afterMetrics.brier,
		aucBefore: beforeMetrics.auc,
		aucAfter: afterMetrics.auc,
		shuffledAccuracy: shuffledMetrics.accuracy,
		shuffledEce: shuffledMetrics.ece,
		weightsPreserved,
		calibrateMs: recalibrated.calibrateMs,
	}
}

/** Executes `--phase recalibrate`: target-domain `calibrateHead` verification over disjoint `permit` (`32 -> 128`) and `audit` (`40 -> 280`) splits. */
export async function runDecisionRecalibrationPhase(
	studyDir: string,
): Promise<DecisionRecalibrationReport> {
	const recordsDir = resolve(studyDir, '../records')
	const recordsSeal = readStudySealManifest(recordsDir)
	const recordsBundle = generateStudyRecordsBundle(recordsSeal.seed)
	const permitVerdicts = recordsBundle.rowsByDomain.permit.filter((row) => row.task === 'verdict')
	const permitCalRows: readonly TrainerRow[] = permitVerdicts.slice(0, 32).map((row) => ({
		state: row.state,
		label: row.label,
		group: row.group,
	}))
	const permitEvalRows = permitVerdicts.slice(32)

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
	const auditVerdicts = holdoutBundle.rows.audit.filter((row) => row.task === 'verdict')
	const auditCalRows: readonly TrainerRow[] = auditVerdicts.slice(0, 40).map((row) => ({
		state: row.state,
		label: row.label,
		group: row.group,
	}))
	const auditEvalRows = auditVerdicts.slice(40)

	const tmpDir = resolve(studyDir, '../../tmp/studies/decisions')
	const smolHeadPath = join(tmpDir, 'eval-a-smollm2-head.gguf')
	const qwenHeadPath = join(tmpDir, 'eval-a-qwen35-head.gguf')
	if (!existsSync(smolHeadPath) || !existsSync(qwenHeadPath)) {
		throw new Error(
			'Missing eval-a head GGUFs under tmp/studies/decisions; run --phase eval-a first.',
		)
	}
	const smolHeadBytes = new Uint8Array(readFileSync(smolHeadPath))
	const qwenHeadBytes = new Uint8Array(readFileSync(qwenHeadPath))
	const smolDepth = readHeadRecord(readGGUFHeader(smolHeadBytes).metadata).depth
	const qwenDepth = readHeadRecord(readGGUFHeader(qwenHeadBytes).metadata).depth

	const gpu = await openStudyWebGpuSession()
	try {
		const smolPermit = await evaluateDecisionDomainRecalibration({
			gpu,
			modelKey: 'smollm2',
			domain: 'permit',
			headBytes: smolHeadBytes,
			calibrationRows: permitCalRows,
			evalRows: permitEvalRows,
			shuffleSeed: DECISION_REGISTER_SEED + 701,
		})
		const smolAudit = await evaluateDecisionDomainRecalibration({
			gpu,
			modelKey: 'smollm2',
			domain: 'audit',
			headBytes: smolHeadBytes,
			calibrationRows: auditCalRows,
			evalRows: auditEvalRows,
			shuffleSeed: DECISION_REGISTER_SEED + 702,
		})
		const qwenPermit = await evaluateDecisionDomainRecalibration({
			gpu,
			modelKey: 'qwen35',
			domain: 'permit',
			headBytes: qwenHeadBytes,
			calibrationRows: permitCalRows,
			evalRows: permitEvalRows,
			shuffleSeed: DECISION_REGISTER_SEED + 703,
		})
		const qwenAudit = await evaluateDecisionDomainRecalibration({
			gpu,
			modelKey: 'qwen35',
			domain: 'audit',
			headBytes: qwenHeadBytes,
			calibrationRows: auditCalRows,
			evalRows: auditEvalRows,
			shuffleSeed: DECISION_REGISTER_SEED + 704,
		})

		const smollm2: DecisionRecalibrationModelReport = {
			model: 'smollm2:135m-instruct-q8_0',
			depth: smolDepth,
			permit: smolPermit,
			audit: smolAudit,
		}
		const qwen35: DecisionRecalibrationModelReport = {
			model: 'qwen3.5:0.8b',
			depth: qwenDepth,
			permit: qwenPermit,
			audit: qwenAudit,
		}
		const recalibration: DecisionRecalibrationReport = {
			date: '2026-12-07',
			sealRecordsDigest: recordsSeal.digest,
			sealHoldoutDigest: holdoutSeal.digest,
			smollm2,
			qwen35,
		}
		const prev = loadExistingDecisionSuiteReport(studyDir)
		saveDecisionSuiteReport(studyDir, {
			...prev,
			date: '2026-12-07',
			recalibration,
		})
		console.log(
			JSON.stringify(
				{
					phase: 'recalibrate',
					smollm2: {
						permit: {
							beforeAcc: smolPermit.beforeAccuracy,
							afterAcc: smolPermit.afterAccuracy,
							beforeEce: smolPermit.beforeEce,
							afterEce: smolPermit.afterEce,
							shuffledAcc: smolPermit.shuffledAccuracy,
							shuffledEce: smolPermit.shuffledEce,
							weightsPreserved: smolPermit.weightsPreserved,
						},
						audit: {
							beforeAcc: smolAudit.beforeAccuracy,
							afterAcc: smolAudit.afterAccuracy,
							beforeEce: smolAudit.beforeEce,
							afterEce: smolAudit.afterEce,
							shuffledAcc: smolAudit.shuffledAccuracy,
							shuffledEce: smolAudit.shuffledEce,
							weightsPreserved: smolAudit.weightsPreserved,
						},
					},
					qwen35: {
						permit: {
							beforeAcc: qwenPermit.beforeAccuracy,
							afterAcc: qwenPermit.afterAccuracy,
							beforeEce: qwenPermit.beforeEce,
							afterEce: qwenPermit.afterEce,
							shuffledAcc: qwenPermit.shuffledAccuracy,
							shuffledEce: qwenPermit.shuffledEce,
							weightsPreserved: qwenPermit.weightsPreserved,
						},
						audit: {
							beforeAcc: qwenAudit.beforeAccuracy,
							afterAcc: qwenAudit.afterAccuracy,
							beforeEce: qwenAudit.beforeEce,
							afterEce: qwenAudit.afterEce,
							shuffledAcc: qwenAudit.shuffledAccuracy,
							shuffledEce: qwenAudit.shuffledEce,
							weightsPreserved: qwenAudit.weightsPreserved,
						},
					},
				},
				null,
				2,
			),
		)
		return recalibration
	} finally {
		await gpu.destroy()
	}
}
