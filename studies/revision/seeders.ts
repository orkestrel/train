import type { JSONValue, RandomFunction } from '@orkestrel/contract'
import type { ChatFormatInterface, Digest } from '@orkestrel/infer'
import type { NarratorInterface } from '@orkestrel/interpret'
import type { Subject } from '@orkestrel/reason'
import type { FinetuneRow, RowProvenance, ShortcutRow } from '@orkestrel/train'
import type {
	ExtractionDomain,
	ExtractionNumberScanner,
	ExtractionOverlapSummary,
} from '../extraction/types.ts'
import type {
	RevisionAnchor,
	RevisionAudit,
	RevisionBundle,
	RevisionCorpusOptions,
	RevisionDistractor,
	RevisionDistractorCategory,
	RevisionDistractorResult,
	RevisionDocument,
	RevisionDocumentInput,
	RevisionDocumentObservation,
	RevisionDocumentRowsResult,
	RevisionFillerPoolName,
	RevisionFinetuneSet,
	RevisionGold,
	RevisionLadderDocument,
	RevisionLadderOptions,
	RevisionLadderPlan,
	RevisionLayout,
	RevisionLayoutAudit,
	RevisionLayoutBundle,
	RevisionLayoutContent,
	RevisionLayoutCorpusOptions,
	RevisionLayoutDocumentInput,
	RevisionLayoutDocumentResult,
	RevisionLayoutFact,
	RevisionLayoutPairResult,
	RevisionLayoutPlan,
	RevisionLayoutSplit,
	RevisionOverlapEntry,
	RevisionPair,
	RevisionPlanKind,
	RevisionPolarity,
	RevisionRecord,
	RevisionRole,
	RevisionShortcutMode,
	RevisionShuffledThinkSeed,
	RevisionSplit,
	RevisionTier,
	RevisionVerdict,
	RevisionWire,
} from './types.ts'
import { THINK_OPEN } from '@orkestrel/agent'
import { isBoolean, isFiniteNumber, isString, seededRandom } from '@orkestrel/contract'
import { createQwen35Format, InferError } from '@orkestrel/infer'
import { createNarrator, renderSubject, scanNumbers } from '@orkestrel/interpret'
import {
	admitCorpus,
	checkRowProvenance,
	computeShortcutAudit,
	renderThinkCompletion,
} from '@orkestrel/train'
import {
	EXTRACTION_DOMAIN_SPECS,
	EXTRACTION_DOMAINS,
	EXTRACTION_HOLDOUT_DOMAINS,
	EXTRACTION_SUBJECT_CONTRACTS,
	EXTRACTION_TRAIN_DOMAINS,
} from '../extraction/constants.ts'
import { drawStudyInt, drawStudyTenth } from '../records/helpers.ts'
import { computeStudyTextSHA256, findStudyHostedMarkers } from '../shared/helpers.ts'
import {
	REVISION_ANCHORS_PER_DOMAIN,
	REVISION_CONFLICT_SPANS,
	REVISION_DEV_LAYOUTS,
	REVISION_DISTRACTOR_CATEGORIES,
	REVISION_DISTRACTOR_TEMPLATES,
	REVISION_FILLER_POOLS,
	REVISION_HOLDOUT_LAYOUTS,
	REVISION_IDENTIFIER_LETTERS,
	REVISION_IDENTIFIER_PREFIXES,
	REVISION_NEEDLE_POSITIONS,
	REVISION_QUOTAS,
	REVISION_RELATIONS,
	REVISION_SHORTCUT_CEILING,
	REVISION_SKELETONS,
	REVISION_SPLITS,
	REVISION_STUDY_SEED,
	REVISION_STUDY_VERSION,
	REVISION_TIER_CONTEXT_LIMITS,
	REVISION_TIER_TOKEN_OVERHEAD,
	REVISION_TIER_TOKEN_SLOPE,
	REVISION_TIER_WORD_TARGETS,
	REVISION_TRAIN_LAYOUTS,
	REVISION_V53_SEED,
} from './constants.ts'
import {
	buildRevisionDocumentPrompt,
	buildRevisionJoinPrompt,
	buildRevisionPDF,
	buildRevisionPrompt,
	buildRevisionThinkCompletion,
	checkRevisionWireGrounding,
	evaluateRevisionConclusion,
	evaluateRevisionGate,
	extractRevisionPDFText,
	findRevisionFreeNumber,
	hasRevisionConflictWitness,
	layoutRevisionLadder,
	pickRevisionFreeNumber,
	readRevisionRange,
	renderRevisionPDFLayout,
	renderRevisionWireJSON,
	scanRevisionDuplicateLabels,
	splitRevisionThinkCompletion,
} from './helpers.ts'

/** Picks deterministic `train`-only phrasing variant (`0..2`) per `(pair, field)` key with SHA-256 without touching PRNG state. */
export function selectRevisionFieldVariant(variant: number, field: string): number {
	return Number.parseInt(computeStudyTextSHA256(`v5.0:${variant}:${field}`).slice(0, 8), 16) % 3
}

/** Builds the direct row, the think row, and the shuffled-control parts of one document after checking its provenance. */
export function buildRevisionDocumentRows(
	format: ChatFormatInterface,
	id: string,
	domain: ExtractionDomain,
	prompt: string,
	record: RevisionRecord | undefined,
	provenance: RowProvenance,
	observation?: RevisionDocumentObservation,
): RevisionDocumentRowsResult {
	const message = { id, role: 'user' as const, content: prompt }
	const directPrompt = format.render([message], { think: false })
	const thinkPrompt = format.render([message], { think: true })
	const answer = renderRevisionWireJSON(domain, record, record === undefined)
	const completion = buildRevisionThinkCompletion(domain, record, false, observation)
	const split = splitRevisionThinkCompletion(completion)
	checkRowProvenance(provenance)
	return Object.freeze({
		direct: Object.freeze({ prompt: directPrompt, completion: answer, provenance }),
		think: Object.freeze({ prompt: thinkPrompt, completion, provenance }),
		prompt: thinkPrompt,
		trace: split.think ?? completion,
		answer,
	})
}

/** Builds Option A provenance-verified `FinetuneRow` corpora with Template v4 exact observations for any bundle carrying train pairs, anchors, and gold. */
export function buildRevisionFinetuneRows(
	bundle: Pick<RevisionBundle, 'train' | 'anchors' | 'gold'>,
): RevisionFinetuneSet {
	const format = createQwen35Format()
	const goldByPair = new Map<string, RevisionGold>(bundle.gold.map((entry) => [entry.pair, entry]))
	const direct: FinetuneRow[] = []
	const think: FinetuneRow[] = []
	const dual: FinetuneRow[] = []
	const join: FinetuneRow[] = []
	const thinkRecords: RevisionShuffledThinkSeed[] = []
	for (const pair of bundle.train) {
		const gold = goldByPair.get(pair.id)
		if (gold === undefined) continue
		const roles: ReadonlyArray<
			readonly [
				RevisionRole,
				RevisionDocument,
				RevisionRecord | undefined,
				RevisionDocumentObservation | undefined,
			]
		> = [
			['A', pair.first, gold.first, gold.observations?.first],
			['B', pair.second, gold.second, gold.observations?.second],
		]
		for (const [role, doc, record, obs] of roles) {
			const rows = buildRevisionDocumentRows(
				format,
				doc.id,
				pair.domain,
				buildRevisionPrompt(pair, role),
				record,
				doc.provenance,
				obs,
			)
			direct.push(rows.direct)
			think.push(rows.think)
			dual.push(rows.direct, rows.think)
			thinkRecords.push({
				domain: pair.domain,
				group: pair.id,
				prompt: rows.prompt,
				trace: rows.trace,
				answer: rows.answer,
				provenance: doc.provenance,
			})
		}
		const joinPrompt = format.render(
			[{ id: pair.id, role: 'user', content: buildRevisionJoinPrompt(pair) }],
			{ think: false },
		)
		const joinAbstain = gold.verdict === 'abstain'
		const joinRef = gold.second?.reference ?? gold.first.reference
		const joinValues: Record<string, number | string | boolean> = {}
		for (const [k, v] of Object.entries(gold.subject)) {
			if (isFiniteNumber(v) || isString(v) || isBoolean(v)) joinValues[k] = v
		}
		const joinRecord: RevisionRecord | undefined = joinAbstain
			? undefined
			: Object.freeze({
					serial: gold.second?.serial ?? gold.first.serial,
					...(joinRef === undefined ? {} : { reference: joinRef }),
					values: Object.freeze(joinValues),
				})
		const joinAnswer = renderRevisionWireJSON(pair.domain, joinRecord, joinAbstain)
		const joinProvenance: RowProvenance = Object.freeze({
			...pair.first.provenance,
			digest: computeStudyTextSHA256(
				`${pair.first.provenance.digest}:${pair.second.provenance.digest}`,
			),
		})
		checkRowProvenance(joinProvenance)
		join.push(
			Object.freeze({
				prompt: joinPrompt,
				completion: joinAnswer,
				provenance: joinProvenance,
			}),
		)
	}
	for (const anchor of bundle.anchors) {
		const meta = EXTRACTION_DOMAIN_SPECS[anchor.domain]
		const anchorValues: Record<string, number | string | boolean> = {}
		for (const field of meta.numericFields) {
			const val = anchor.subject[field]
			if (isFiniteNumber(val)) anchorValues[field] = val
		}
		if (meta.enumField !== undefined) {
			const val = anchor.subject[meta.enumField.field]
			if (isString(val)) anchorValues[meta.enumField.field] = val
		}
		const boolVal = anchor.subject[meta.booleanField.field]
		if (isBoolean(boolVal)) anchorValues[meta.booleanField.field] = boolVal
		const anchorRecord: RevisionRecord = Object.freeze({
			serial: anchor.serial,
			values: Object.freeze(anchorValues),
		})
		const rows = buildRevisionDocumentRows(
			format,
			anchor.id,
			anchor.domain,
			buildRevisionDocumentPrompt(anchor.domain, anchor.text),
			anchorRecord,
			anchor.provenance,
		)
		direct.push(rows.direct)
		think.push(rows.think)
		dual.push(rows.direct, rows.think)
		thinkRecords.push({
			domain: anchor.domain,
			group: anchor.id,
			prompt: rows.prompt,
			trace: rows.trace,
			answer: rows.answer,
			provenance: anchor.provenance,
		})
	}
	const indicesByDomain = new Map<ExtractionDomain, number[]>()
	for (let idx = 0; idx < thinkRecords.length; idx += 1) {
		const entry = thinkRecords[idx]
		if (entry === undefined) continue
		const bucket = indicesByDomain.get(entry.domain) ?? []
		bucket.push(idx)
		indicesByDomain.set(entry.domain, bucket)
	}
	const shuffled: FinetuneRow[] = thinkRecords.map((entry, idx) => {
		const sameDomain = indicesByDomain.get(entry.domain) ?? []
		const distinctGroupIndices = sameDomain.filter(
			(candidateIdx) => thinkRecords[candidateIdx]?.group !== entry.group,
		)
		if (distinctGroupIndices.length === 0) {
			throw new InferError(
				`Cannot construct cross-pair shuffledThink control for domain "${entry.domain}" with fewer than two distinct groups.`,
				{ code: 'ARGUMENT' },
			)
		}
		const shift = Math.max(1, Math.floor(distinctGroupIndices.length / 2))
		const posInDomain = sameDomain.indexOf(idx)
		const donorIdx =
			distinctGroupIndices[(posInDomain + shift) % distinctGroupIndices.length] ??
			distinctGroupIndices[0]
		const donor = donorIdx === undefined ? undefined : thinkRecords[donorIdx]
		if (donor === undefined || donor.group === entry.group) {
			throw new InferError('Shuffled control failed cross-pair derangement invariant.', {
				code: 'ARGUMENT',
			})
		}
		const swapped = renderThinkCompletion({
			trace: donor.trace.replace(THINK_OPEN, '').trim(),
			answer: entry.answer,
		})
		return Object.freeze({
			prompt: entry.prompt,
			completion: swapped,
			provenance: entry.provenance,
		})
	})
	return Object.freeze({
		direct: Object.freeze(direct),
		think: Object.freeze(think),
		dual: Object.freeze(dual),
		join: Object.freeze(join),
		shuffled: Object.freeze(shuffled),
	})
}

/** Renders one split-disjoint domain field clause without shared 8-word shingles or reference trigger collisions. */
export function renderRevisionSplitFieldClause(
	domain: ExtractionDomain,
	split: RevisionSplit,
	field: string,
	value: number | string | boolean,
	doubleCheckValue?: number,
	variant = 0,
	checkVariant = variant,
): string {
	const checkPhrases = [
		` alongside audit ${doubleCheckValue}`,
		` second tally ${doubleCheckValue}`,
		` recount gives ${doubleCheckValue}`,
	]
	const checkIdx = ((checkVariant % 3) + 3) % 3
	const checkPart =
		doubleCheckValue === undefined
			? ''
			: split === 'train'
				? (checkPhrases[checkIdx] ?? checkPhrases[0] ?? '')
				: split === 'dev'
					? ` paired check ${doubleCheckValue}`
					: split === 'seen'
						? ` duplicate gauge ${doubleCheckValue}`
						: split === 'unseen'
							? ` verified reading ${doubleCheckValue}`
							: ` mirror count ${doubleCheckValue}`
	const phrase = ((variant % 3) + 3) % 3
	if (domain === 'berth') {
		if (field === 'draft') {
			if (split === 'train') {
				const phrasings = [
					`vessel draft reads ${value}${checkPart} meters`,
					`waterline depth records ${value}${checkPart} m`,
					`submerged depth lists ${value}${checkPart} meters`,
				]
				return phrasings[phrase] ?? phrasings[0] ?? ''
			}
			if (split === 'dev') return `keel gauge shows ${value}${checkPart} mtr`
			if (split === 'narrow') return `plimsoll depth reaches ${value}${checkPart} meter`
			return `hull immersion notes ${value}${checkPart} m`
		}
		if (field === 'length') {
			if (split === 'train') {
				const phrasings = [
					`vessel length measures ${value}${checkPart} meters`,
					`ship length totals ${value}${checkPart} m`,
					`craft length runs ${value}${checkPart} meters`,
				]
				return phrasings[phrase] ?? phrasings[0] ?? ''
			}
			if (split === 'dev') return `span extent stands at ${value}${checkPart} mtr`
			if (split === 'narrow') return `hull extent stays ${value}${checkPart} meter`
			return `overall beam length ${value}${checkPart} m`
		}
		if (field === 'cargo') {
			if (split === 'train') {
				const phrasings = [
					`goods type is ${value}`,
					`consignment kind reads ${value}`,
					`stowage profile lists ${value}`,
				]
				return phrasings[phrase] ?? phrasings[0] ?? ''
			}
			if (split === 'dev') return `freight class equals ${value}`
			if (split === 'narrow') return `manifest goods ${value}`
			return `load category ${value}`
		}
		if (split === 'train') {
			const phrasings = [
				`berthing escort ${value ? 'arranged' : 'refused'}`,
				`navigation guide ${value ? 'aboard' : 'unavailable'}`,
				`docking conductor ${value ? 'engaged' : 'unassigned'}`,
			]
			return phrasings[phrase] ?? phrasings[0] ?? ''
		}
		if (split === 'dev') return `pilotage status ${value ? 'confirmed' : 'declined'}`
		if (split === 'narrow') return `pilot boat ${value ? 'assigned' : 'withheld'}`
		return `harbor pilotage ${value ? 'cleared' : 'absent'}`
	}
	if (domain === 'loan') {
		if (field === 'score') {
			if (split === 'train') {
				const phrasings = [
					`credit index stands at ${value}${checkPart} points`,
					`applicant score lists ${value}${checkPart} points`,
					`credit standing totals ${value}${checkPart} points`,
				]
				return phrasings[phrase] ?? phrasings[0] ?? ''
			}
			if (split === 'dev') return `rating points mark ${value}${checkPart} pts`
			if (split === 'narrow') return `underwriting grade sits at ${value}${checkPart} points`
			return `borrower credit score ${value}${checkPart} points`
		}
		if (field === 'ratio') {
			if (split === 'train') {
				const phrasings = [
					`debt proportion reads ${value}${checkPart} percent`,
					`repayment load records ${value}${checkPart} percent`,
					`debt burden marks ${value}${checkPart} percent`,
				]
				return phrasings[phrase] ?? phrasings[0] ?? ''
			}
			if (split === 'dev') return `leverage band indicates ${value}${checkPart} pct`
			if (split === 'narrow') return `service load carries ${value}${checkPart} pct`
			return `obligation share ${value}${checkPart} percent`
		}
		if (field === 'years') {
			if (split === 'train') {
				const phrasings = [
					`operating tenure reaches ${value}${checkPart} years`,
					`trading age spans ${value}${checkPart} years`,
					`company track runs ${value}${checkPart} years`,
				]
				return phrasings[phrase] ?? phrasings[0] ?? ''
			}
			if (split === 'dev') return `business history counts ${value}${checkPart} yrs`
			if (split === 'narrow') return `corporate longevity hits ${value}${checkPart} yr`
			return `firm duration equals ${value}${checkPart} years`
		}
		if (split === 'train') {
			const phrasings = [
				`lien holding ${value ? 'lodged' : 'unlodged'}`,
				`asset guarantee ${value ? 'posted' : 'withdrawn'}`,
				`charge registry ${value ? 'filed' : 'vacant'}`,
			]
			return phrasings[phrase] ?? phrasings[0] ?? ''
		}
		if (split === 'dev') return `pledge backing ${value ? 'active' : 'missing'}`
		if (split === 'narrow') return `pledged asset ${value ? 'secured' : 'absent'}`
		return `security pledge ${value ? 'verified' : 'lacking'}`
	}
	if (domain === 'lease') {
		if (field === 'income') {
			if (split === 'train') {
				const phrasings = [
					`monthly revenue registers ${value}${checkPart} USD`,
					`monthly salary lists ${value}${checkPart} USD`,
					`monthly pay records ${value}${checkPart} USD`,
				]
				return phrasings[phrase] ?? phrasings[0] ?? ''
			}
			if (split === 'dev') return `tenant earnings record ${value}${checkPart} dollars`
			if (split === 'narrow') return `household receipts post ${value}${checkPart} usd`
			return `gross monthly inflow ${value}${checkPart} USD`
		}
		if (field === 'deposit') {
			if (split === 'train') {
				const phrasings = [
					`security escrow holds ${value}${checkPart} USD`,
					`upfront retainer keeps ${value}${checkPart} USD`,
					`security deposit totals ${value}${checkPart} USD`,
				]
				return phrasings[phrase] ?? phrasings[0] ?? ''
			}
			if (split === 'dev') return `reserve bond carries ${value}${checkPart} dollars`
			if (split === 'narrow') return `escrow balance keeps ${value}${checkPart} usd`
			return `deposit balance shows ${value}${checkPart} USD`
		}
		if (field === 'term') {
			if (split === 'train') {
				const phrasings = [
					`tenancy schedule runs ${value}${checkPart} months`,
					`lease window lasts ${value}${checkPart} months`,
					`rental period covers ${value}${checkPart} months`,
				]
				return phrasings[phrase] ?? phrasings[0] ?? ''
			}
			if (split === 'dev') return `occupancy cycle spans ${value}${checkPart} mos`
			if (split === 'narrow') return `agreement duration holds ${value}${checkPart} mo`
			return `contract duration ${value}${checkPart} months`
		}
		if (split === 'train') {
			const phrasings = [
				`damage protection ${value ? 'held' : 'lapsed'}`,
				`renter indemnity ${value ? 'current' : 'expired'}`,
				`peril plan ${value ? 'maintained' : 'cancelled'}`,
			]
			return phrasings[phrase] ?? phrasings[0] ?? ''
		}
		if (split === 'dev') return `coverage bond ${value ? 'active' : 'absent'}`
		if (split === 'narrow') return `policy shield ${value ? 'effective' : 'inactive'}`
		return `insurance certificate ${value ? 'valid' : 'void'}`
	}
	if (domain === 'shipment') {
		if (split === 'narrow') {
			if (field === 'temperature') return `cold hold sensor displays ${value}${checkPart} celsius`
			if (field === 'weight') return `pallet gross tonnage shows ${value}${checkPart} kg`
			if (field === 'zone') return `freight lane ${value}`
			return `security clasp ${value ? 'locked' : 'opened'}`
		}
		if (field === 'temperature') return `container thermal probe logs ${value}${checkPart} celsius`
		if (field === 'weight') return `crate mass weighs ${value}${checkPart} kilograms`
		if (field === 'zone') return `transit corridor ${value}`
		return `tamper lock ${value ? 'intact' : 'broken'}`
	}
	if (split === 'narrow') {
		if (field === 'area') return `site floor footprint hits ${value}${checkPart} sqm`
		if (field === 'noise') return `sound ceiling stands at ${value}${checkPart} db`
		if (field === 'hours') return `workday duration spans ${value}${checkPart} hrs`
		if (field === 'district') return `municipal precinct ${value}`
		return `operator guarantee ${value ? 'posted' : 'unposted'}`
	}
	if (field === 'area') return `worksite footprint spans ${value}${checkPart} square meters`
	if (field === 'noise') return `acoustic ceiling measures ${value}${checkPart} decibels`
	if (field === 'hours') return `shift window lasts ${value}${checkPart} hours`
	if (field === 'district') return `zoning sector ${value}`
	return `contractor surety ${value ? 'bonded' : 'unbonded'}`
}

/** Builds ground-truth per-slot numeric readings observation matching rendered field clauses. */
export function buildRevisionDocumentObservation(
	domain: ExtractionDomain,
	serial: number,
	reference: number,
	values: Readonly<Record<string, number | string | boolean>>,
	checkField?: string,
	checkValue?: number,
): RevisionDocumentObservation {
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const slots: Record<string, readonly number[]> = {}
	for (const field of meta.numericFields) {
		const rawVal = values[field]
		if (!isFiniteNumber(rawVal)) {
			slots[field] = Object.freeze([])
		} else if (field === checkField && checkValue !== undefined) {
			slots[field] = Object.freeze([rawVal, checkValue])
		} else {
			slots[field] = Object.freeze([rawVal])
		}
	}
	const primaryVal = checkField === undefined ? undefined : values[checkField]
	return Object.freeze({
		serial,
		reference,
		slots: Object.freeze(slots),
		...(checkField !== undefined && checkValue !== undefined && isFiniteNumber(primaryVal)
			? {
					check: Object.freeze({
						field: checkField,
						values: Object.freeze([primaryVal, checkValue] as const),
					}),
				}
			: {}),
	})
}

/** Renders a full split document passage using `REVISION_SKELETONS[split][role]`, shuffled clauses, and local provenance. */
export function buildRevisionDocumentFromFields(input: RevisionDocumentInput): RevisionDocument {
	const { id, domain, split, role, template, serial, reference, values } = input
	const skeletons = REVISION_SKELETONS[split][role]
	const chosen = skeletons[template % skeletons.length] ?? skeletons[0] ?? ''
	const baseVariant = input.variant ?? 0
	const checkVariant = selectRevisionFieldVariant(baseVariant, '#check')
	const entries = Object.entries(values)
	const shuffleRng = seededRandom((baseVariant * 37 + (role === 'A' ? 11 : 23)) >>> 0)
	for (let i = entries.length - 1; i > 0; i -= 1) {
		const j = Math.floor(shuffleRng() * (i + 1))
		const tmp = entries[i]
		const pick = entries[j]
		if (tmp !== undefined && pick !== undefined) {
			entries[i] = pick
			entries[j] = tmp
		}
	}
	const clauses = entries.map(([field, val]) =>
		renderRevisionSplitFieldClause(
			domain,
			split,
			field,
			val,
			field === input.field ? input.check : undefined,
			selectRevisionFieldVariant(baseVariant, field),
			checkVariant,
		),
	)
	const connector =
		split === 'train'
			? '; '
			: split === 'dev'
				? ' | '
				: split === 'seen'
					? ' -- '
					: split === 'unseen'
						? ' / '
						: ' :: '
	const body = clauses.join(connector)
	const text = chosen
		.replace('{S}', String(serial))
		.replace('{R}', String(reference))
		.replace('{BODY}', body)
	const provenance: RowProvenance = Object.freeze({
		source: `orkestrel-revision-${split}-${domain}`,
		licence: 'MIT',
		generator: 'orkestrel-revision-v5-deterministic',
		date: '2026-12-10',
		digest: computeStudyTextSHA256(text),
	})
	checkRowProvenance(provenance)
	return Object.freeze({ id, domain, text, provenance })
}

/** Generates valid (`met`) or numeric-threshold (`unmet`) domain subject fields. */
export function buildBalancedRevisionSubject(
	domain: ExtractionDomain,
	target: RevisionPolarity,
	random: RandomFunction,
	allowDiscreteFault = false,
): Subject {
	if (domain === 'berth') {
		const validDraft = drawStudyTenth(random, 5.5, 11.8)
		const validLength = drawStudyInt(random, 95, 215)
		const validCargo = random() < 0.5 ? 'general' : 'bulk'
		if (target === 'met') {
			return Object.freeze({
				draft: validDraft,
				length: validLength,
				cargo: validCargo,
				pilot: true,
			})
		}
		if (allowDiscreteFault) {
			return random() < 0.5
				? Object.freeze({ draft: validDraft, length: validLength, cargo: 'hazard', pilot: true })
				: Object.freeze({ draft: validDraft, length: validLength, cargo: validCargo, pilot: false })
		}
		const failDraft = random() < 0.5
		return Object.freeze({
			draft: failDraft ? drawStudyTenth(random, 12.2, 16.5) : validDraft,
			length: failDraft ? validLength : drawStudyInt(random, 222, 310),
			cargo: validCargo,
			pilot: true,
		})
	}
	if (domain === 'loan') {
		const validScore = drawStudyInt(random, 685, 820)
		const validRatio = drawStudyTenth(random, 14.0, 39.5)
		const validYears = drawStudyInt(random, 3, 18)
		if (target === 'met') {
			return Object.freeze({
				score: validScore,
				ratio: validRatio,
				years: validYears,
				collateral: true,
			})
		}
		if (allowDiscreteFault) {
			return Object.freeze({
				score: validScore,
				ratio: validRatio,
				years: validYears,
				collateral: false,
			})
		}
		const failScore = random() < 0.5
		return Object.freeze({
			score: failScore ? drawStudyInt(random, 520, 675) : validScore,
			ratio: failScore ? validRatio : drawStudyTenth(random, 40.5, 64.0),
			years: validYears,
			collateral: true,
		})
	}
	if (domain === 'lease') {
		const validIncome = drawStudyInt(random, 12500, 48000)
		const validDeposit = drawStudyInt(random, 3100, 12000)
		const validTerm = drawStudyInt(random, 12, 60)
		if (target === 'met') {
			return Object.freeze({
				income: validIncome,
				deposit: validDeposit,
				term: validTerm,
				insured: true,
			})
		}
		if (allowDiscreteFault) {
			return Object.freeze({
				income: validIncome,
				deposit: validDeposit,
				term: validTerm,
				insured: false,
			})
		}
		const failIncome = random() < 0.5
		return Object.freeze({
			income: failIncome ? drawStudyInt(random, 4000, 11800) : validIncome,
			deposit: failIncome ? validDeposit : drawStudyInt(random, 500, 2900),
			term: validTerm,
			insured: true,
		})
	}
	if (domain === 'shipment') {
		const validTemp = drawStudyTenth(random, 2.2, 7.8)
		const validWeight = drawStudyInt(random, 2500, 17800)
		const validZone = random() < 0.5 ? 'domestic' : 'regional'
		if (target === 'met') {
			return Object.freeze({
				temperature: validTemp,
				weight: validWeight,
				zone: validZone,
				seal: true,
			})
		}
		if (allowDiscreteFault) {
			return random() < 0.5
				? Object.freeze({
						temperature: validTemp,
						weight: validWeight,
						zone: 'restricted',
						seal: true,
					})
				: Object.freeze({
						temperature: validTemp,
						weight: validWeight,
						zone: validZone,
						seal: false,
					})
		}
		const failTemp = random() < 0.5
		return Object.freeze({
			temperature: failTemp ? drawStudyTenth(random, 8.2, 15.0) : validTemp,
			weight: failTemp ? validWeight : drawStudyInt(random, 18200, 26000),
			zone: validZone,
			seal: true,
		})
	}
	const validArea = drawStudyInt(random, 400, 4900)
	const validNoise = drawStudyInt(random, 48, 74)
	const validHours = drawStudyInt(random, 2, 10)
	const validDistrict = random() < 0.5 ? 'industrial' : 'commercial'
	if (target === 'met') {
		return Object.freeze({
			area: validArea,
			noise: validNoise,
			hours: validHours,
			district: validDistrict,
			bonded: true,
		})
	}
	if (allowDiscreteFault) {
		return random() < 0.5
			? Object.freeze({
					area: validArea,
					noise: validNoise,
					hours: validHours,
					district: 'historic',
					bonded: true,
				})
			: Object.freeze({
					area: validArea,
					noise: validNoise,
					hours: validHours,
					district: validDistrict,
					bonded: false,
				})
	}
	const failArea = random() < 0.5
	return Object.freeze({
		area: failArea ? drawStudyInt(random, 5100, 9500) : validArea,
		noise: failArea ? validNoise : drawStudyInt(random, 76, 98),
		hours: validHours,
		district: validDistrict,
		bonded: true,
	})
}

/** Shifts one numeric domain slot cleanly to guarantee a distinct post-revision/contested figure. */
export function shiftRevisionNumericSlot(
	domain: ExtractionDomain,
	target: RevisionPolarity,
	random: RandomFunction,
): number {
	if (domain === 'berth') {
		return target === 'met' ? drawStudyTenth(random, 5.5, 11.8) : drawStudyTenth(random, 12.2, 16.5)
	}
	if (domain === 'loan') {
		return target === 'met' ? drawStudyInt(random, 685, 820) : drawStudyInt(random, 520, 675)
	}
	if (domain === 'lease') {
		return target === 'met' ? drawStudyInt(random, 12500, 48000) : drawStudyInt(random, 4000, 11800)
	}
	if (domain === 'shipment') {
		return target === 'met' ? drawStudyTenth(random, 2.2, 7.8) : drawStudyTenth(random, 8.2, 15.0)
	}
	return target === 'met' ? drawStudyInt(random, 400, 4900) : drawStudyInt(random, 5100, 9500)
}

/** Summarizes lexical overlap results matching `ExtractionOverlapSummary` from an `admitCorpus` split entry. */
export function buildRevisionOverlapSummary(
	overlap: RevisionOverlapEntry,
): ExtractionOverlapSummary {
	return Object.freeze({
		exactCollisions: overlap.exact,
		thirteenWordCollisions: overlap.windows['13'] ?? 0,
		eightWordCollisions: overlap.windows['8'] ?? 0,
		sampleCollisions: Object.freeze([]),
	})
}

/** Balances positive and negative shortcut rows 1:1 WITHIN each `group` (domain) with strided negative sampling. */
export function balanceRevisionShortcutRows(rows: readonly ShortcutRow[]): readonly ShortcutRow[] {
	const groups = new Map<string, { readonly pos: ShortcutRow[]; readonly neg: ShortcutRow[] }>()
	for (const row of rows) {
		const key = row.group ?? '_all'
		const existing = groups.get(key) ?? { pos: [], neg: [] }
		if (row.positive) existing.pos.push(row)
		else existing.neg.push(row)
		groups.set(key, existing)
	}
	const orderedKeys = [...groups.keys()].sort()
	const balanced: ShortcutRow[] = []
	for (const key of orderedKeys) {
		const entry = groups.get(key)
		if (entry === undefined) continue
		const count = Math.min(entry.pos.length, entry.neg.length)
		if (count === 0) continue
		const stride = entry.neg.length / count
		for (let i = 0; i < count; i += 1) {
			const p = entry.pos[i]
			const negIdx = Math.min(entry.neg.length - 1, Math.floor((i + 0.5) * stride))
			const n = entry.neg[negIdx]
			if (p !== undefined) balanced.push(p)
			if (n !== undefined) balanced.push(n)
		}
	}
	return Object.freeze(balanced)
}

/** Computes a stratified 50/50 within-split shortcut audit over every split of the map to catch split-local leaks. */
export function computeRevisionLocalAudit(
	bySplit: ReadonlyMap<string, readonly ShortcutRow[]>,
	ceiling = REVISION_SHORTCUT_CEILING,
) {
	const trainRows: ShortcutRow[] = []
	const evalSplits: Record<string, readonly ShortcutRow[]> = {}
	for (const [split, splitRows] of bySplit) {
		const balanced = balanceRevisionShortcutRows(splitRows)
		const halfA: ShortcutRow[] = []
		const halfB: ShortcutRow[] = []
		for (let i = 0; i < balanced.length; i += 1) {
			const row = balanced[i]
			if (row === undefined) continue
			if (Math.floor(i / 2) % 2 === 0) halfA.push(row)
			else halfB.push(row)
		}
		trainRows.push(...halfA)
		evalSplits[split] = halfB
	}
	return computeShortcutAudit(trainRows, evalSplits, { ceiling })
}

/** Generates the sealed `v5` 5-split multi-document corpus (`train`/`dev`/`M4`/`#15 narrow`) with zero shortcut leaks. */
export function buildRevisionSkeletonCorpus(options: RevisionCorpusOptions): RevisionBundle {
	const seed = options.seed ?? REVISION_STUDY_SEED
	const { reason, definitions, specs } = options
	const random = seededRandom(seed)
	const trainPairs: RevisionPair[] = []
	const devPairs: RevisionPair[] = []
	const seenPairs: RevisionPair[] = []
	const unseenPairs: RevisionPair[] = []
	const narrowPairs: RevisionPair[] = []
	const goldList: RevisionGold[] = []
	const anchors: RevisionAnchor[] = []
	const singleRowsBySplit = new Map<RevisionSplit, ShortcutRow[]>(
		REVISION_SPLITS.map((split) => [split, []]),
	)
	const pairRowsBySplit = new Map<RevisionSplit, ShortcutRow[]>(
		REVISION_SPLITS.map((split) => [split, []]),
	)
	const reverseRowsBySplit = new Map<RevisionSplit, ShortcutRow[]>(
		REVISION_SPLITS.map((split) => [split, []]),
	)
	const contrastRowsBySplit = new Map<RevisionSplit, ShortcutRow[]>(
		REVISION_SPLITS.map((split) => [split, []]),
	)
	const polarityRowsBySplit = new Map<RevisionSplit, ShortcutRow[]>(
		REVISION_SPLITS.map((split) => [split, []]),
	)
	const seq = { pair: 0, serialBase: 90100 }
	for (const split of REVISION_SPLITS) {
		const quota = REVISION_QUOTAS[split]
		const domains =
			split === 'unseen'
				? EXTRACTION_HOLDOUT_DOMAINS
				: split === 'narrow'
					? EXTRACTION_DOMAINS
					: EXTRACTION_TRAIN_DOMAINS
		const bucket =
			split === 'train'
				? trainPairs
				: split === 'dev'
					? devPairs
					: split === 'seen'
						? seenPairs
						: split === 'unseen'
							? unseenPairs
							: narrowPairs
		for (const domain of domains) {
			const meta = EXTRACTION_DOMAIN_SPECS[domain]
			const primaryNumeric = meta.numericFields[0] ?? 'draft'
			for (let relationIdx = 0; relationIdx < REVISION_RELATIONS.length; relationIdx += 1) {
				const relation = REVISION_RELATIONS[relationIdx]
				if (relation === undefined) continue
				const relationCount = quota[relation]
				for (let index = 0; index < relationCount; index += 1) {
					seq.pair += 1
					seq.serialBase += 6
					const pairId = `${split}-${domain}-${String(seq.pair).padStart(4, '0')}`
					const serialUp = index % 2 === 0
					const serialA = serialUp ? seq.serialBase + 1 : seq.serialBase + 3
					const serialB = serialUp ? seq.serialBase + 3 : seq.serialBase + 1
					const refA = index % 4 < 2 ? seq.serialBase : seq.serialBase + 4
					const unlinkedLowerRef = serialB - 1
					const unlinkedHigherRef = serialB + 1
					const unlinkedChoice = serialUp ? unlinkedLowerRef : unlinkedHigherRef
					const unlinkedSafe = unlinkedChoice === serialA ? serialB + 2 : unlinkedChoice
					const templateIdx = seq.pair % REVISION_SKELETONS[split].A.length
					const skeletonId = `${split}:${templateIdx}`
					const thueMorseBit =
						((index & 1) +
							((index >> 1) & 1) +
							((index >> 2) & 1) +
							((index >> 3) & 1) +
							((index >> 4) & 1)) %
						2
					const targetPolarity: RevisionPolarity = thueMorseBit === 0 ? 'met' : 'unmet'
					const isDiscreteFlip =
						(relation === 'revised' || relation === 'contested') && Math.floor(index / 2) % 3 === 1
					const subjectBase = buildBalancedRevisionSubject(domain, targetPolarity, random, false)
					const fullValues: Record<string, number | string | boolean> = {}
					for (const [k, v] of Object.entries(subjectBase)) {
						if (isFiniteNumber(v) || isString(v) || isBoolean(v)) fullValues[k] = v
					}
					const numShift = seq.pair % meta.numericFields.length
					const rotatedNumerics = [
						...meta.numericFields.slice(numShift),
						...meta.numericFields.slice(0, numShift),
					]
					const takeFirstCount =
						rotatedNumerics.length >= 3 && seq.pair % 2 === 1 ? rotatedNumerics.length - 1 : 1
					const firstHalfNums = rotatedNumerics.slice(0, takeFirstCount)
					const secondHalfNums = rotatedNumerics.slice(takeFirstCount)
					const firstHalfKeys =
						meta.enumField !== undefined
							? [
									...firstHalfNums,
									...(seq.pair % 2 === 0 ? [meta.enumField.field] : [meta.booleanField.field]),
								]
							: seq.pair % 2 === 0
								? [...firstHalfNums]
								: [...firstHalfNums, meta.booleanField.field]
					const remainingKeys =
						meta.enumField !== undefined
							? [
									...secondHalfNums,
									...(seq.pair % 2 === 0 ? [meta.booleanField.field] : [meta.enumField.field]),
								]
							: seq.pair % 2 === 0
								? [...secondHalfNums, meta.booleanField.field]
								: [...secondHalfNums]
					const subsetAValues: Record<string, number | string | boolean> = {}
					for (const key of firstHalfKeys) {
						const val = fullValues[key]
						if (val !== undefined) subsetAValues[key] = val
					}
					const subsetBValues: Record<string, number | string | boolean> = {}
					for (const key of remainingKeys) {
						const val = fullValues[key]
						if (val !== undefined) subsetBValues[key] = val
					}
					const rotatedCheckField =
						meta.numericFields[(seq.pair + relationIdx) % meta.numericFields.length] ??
						primaryNumeric
					const docBSubsetCheckField =
						secondHalfNums[seq.pair % secondHalfNums.length] ?? secondHalfNums[0] ?? primaryNumeric
					if (relation === 'corroborated') {
						const isDecoy = index % 2 === 1
						const docBRef = isDecoy ? refA : unlinkedSafe
						const docA = buildRevisionDocumentFromFields({
							id: `${pairId}-a`,
							domain,
							split,
							role: 'A',
							template: templateIdx,
							serial: serialA,
							reference: refA,
							values: fullValues,
							variant: seq.pair,
						})
						const rotatedCheckVal = Number(fullValues[rotatedCheckField])
						const docB = buildRevisionDocumentFromFields({
							id: `${pairId}-b`,
							domain,
							split,
							role: 'B',
							template: templateIdx,
							serial: serialB,
							reference: docBRef,
							values: fullValues,
							field: rotatedCheckField,
							check: rotatedCheckVal,
							variant: seq.pair,
						})
						const verdict = evaluateRevisionConclusion(domain, subjectBase, reason, definitions)
						bucket.push(
							Object.freeze({
								id: pairId,
								domain,
								split,
								skeleton: skeletonId,
								...(isDecoy ? { decoy: true } : {}),
								first: docA,
								second: docB,
							}),
						)
						goldList.push(
							Object.freeze({
								pair: pairId,
								relation,
								verdict,
								subject: subjectBase,
								first: Object.freeze({
									serial: serialA,
									reference: refA,
									values: Object.freeze(fullValues),
								}),
								second: Object.freeze({
									serial: serialB,
									reference: docBRef,
									values: Object.freeze(fullValues),
								}),
								observations: Object.freeze({
									first: buildRevisionDocumentObservation(domain, serialA, refA, fullValues),
									second: buildRevisionDocumentObservation(
										domain,
										serialB,
										docBRef,
										fullValues,
										rotatedCheckField,
										rotatedCheckVal,
									),
								}),
							}),
						)
						singleRowsBySplit
							.get(split)
							?.push({ text: docB.text, positive: false, group: `${split}-${domain}` })
						pairRowsBySplit.get(split)?.push({
							text: `${docA.text}\n${docB.text}`,
							positive: true,
							group: `${split}-${domain}`,
						})
						reverseRowsBySplit.get(split)?.push({
							text: `${docB.text}\n${docA.text}`,
							positive: true,
							group: `${split}-${domain}`,
						})
						polarityRowsBySplit.get(split)?.push({
							text: `${docA.text}\n${docB.text}`,
							positive: verdict === 'met',
							group: `${split}-${domain}`,
						})
					} else if (relation === 'extended') {
						const docA = buildRevisionDocumentFromFields({
							id: `${pairId}-a`,
							domain,
							split,
							role: 'A',
							template: templateIdx,
							serial: serialA,
							reference: refA,
							values: subsetAValues,
							variant: seq.pair,
						})
						const checkVal = Number(subsetBValues[docBSubsetCheckField])
						const docB = buildRevisionDocumentFromFields({
							id: `${pairId}-b`,
							domain,
							split,
							role: 'B',
							template: templateIdx,
							serial: serialB,
							reference: unlinkedSafe,
							values: subsetBValues,
							field: docBSubsetCheckField,
							check: checkVal,
							variant: seq.pair,
						})
						const verdict = evaluateRevisionConclusion(domain, subjectBase, reason, definitions)
						bucket.push(
							Object.freeze({
								id: pairId,
								domain,
								split,
								skeleton: skeletonId,
								first: docA,
								second: docB,
							}),
						)
						goldList.push(
							Object.freeze({
								pair: pairId,
								relation,
								verdict,
								subject: subjectBase,
								first: Object.freeze({
									serial: serialA,
									reference: refA,
									values: Object.freeze(subsetAValues),
								}),
								second: Object.freeze({
									serial: serialB,
									reference: unlinkedSafe,
									values: Object.freeze(subsetBValues),
								}),
								observations: Object.freeze({
									first: buildRevisionDocumentObservation(domain, serialA, refA, subsetAValues),
									second: buildRevisionDocumentObservation(
										domain,
										serialB,
										unlinkedSafe,
										subsetBValues,
										docBSubsetCheckField,
										checkVal,
									),
								}),
							}),
						)
						singleRowsBySplit
							.get(split)
							?.push({ text: docB.text, positive: false, group: `${split}-${domain}` })
						pairRowsBySplit.get(split)?.push({
							text: `${docA.text}\n${docB.text}`,
							positive: true,
							group: `${split}-${domain}`,
						})
						reverseRowsBySplit.get(split)?.push({
							text: `${docB.text}\n${docA.text}`,
							positive: true,
							group: `${split}-${domain}`,
						})
						polarityRowsBySplit.get(split)?.push({
							text: `${docA.text}\n${docB.text}`,
							positive: verdict === 'met',
							group: `${split}-${domain}`,
						})
					} else if (relation === 'revised' || relation === 'contested') {
						const validBaseline = buildBalancedRevisionSubject(domain, 'met', random, false)
						const validBaseValues: Record<string, number | string | boolean> = {}
						for (const [k, v] of Object.entries(validBaseline)) {
							if (isFiniteNumber(v) || isString(v) || isBoolean(v)) validBaseValues[k] = v
						}
						const initialPolarity: RevisionPolarity = targetPolarity === 'met' ? 'unmet' : 'met'
						const revisedVal = shiftRevisionNumericSlot(domain, targetPolarity, random)
						const otherPrimary = shiftRevisionNumericSlot(domain, initialPolarity, random)
						const firstValues: Record<string, number | string | boolean> = isDiscreteFlip
							? meta.enumField !== undefined && Math.floor(index / 6) % 2 === 1
								? {
										...validBaseValues,
										[meta.enumField.field]:
											targetPolarity === 'met'
												? (meta.enumField.values[2] ?? 'hazard')
												: (meta.enumField.values[0] ?? 'general'),
									}
								: { ...validBaseValues, [meta.booleanField.field]: targetPolarity !== 'met' }
							: { ...validBaseValues, [primaryNumeric]: otherPrimary }
						const secondValues: Record<string, number | string | boolean> = isDiscreteFlip
							? meta.enumField !== undefined && Math.floor(index / 6) % 2 === 1
								? {
										...validBaseValues,
										[meta.enumField.field]:
											targetPolarity === 'met'
												? (meta.enumField.values[0] ?? 'general')
												: (meta.enumField.values[2] ?? 'hazard'),
									}
								: { ...validBaseValues, [meta.booleanField.field]: targetPolarity === 'met' }
							: {
									...validBaseValues,
									[primaryNumeric]: revisedVal === otherPrimary ? revisedVal + 1 : revisedVal,
								}
						const postSubjectRaw: Record<string, JSONValue> = { ...secondValues }
						const postSubject = EXTRACTION_SUBJECT_CONTRACTS[domain].is(postSubjectRaw)
							? Object.freeze({ ...postSubjectRaw })
							: validBaseline
						const isDecoy = relation === 'contested' && index % 2 === 1
						const docBRef = relation === 'revised' ? serialA : isDecoy ? refA : unlinkedSafe
						const docA = buildRevisionDocumentFromFields({
							id: `${pairId}-a`,
							domain,
							split,
							role: 'A',
							template: templateIdx,
							serial: serialA,
							reference: refA,
							values: firstValues,
							variant: seq.pair,
						})
						const rotatedRevCheck = Number(secondValues[rotatedCheckField])
						const docB = buildRevisionDocumentFromFields({
							id: `${pairId}-b`,
							domain,
							split,
							role: 'B',
							template: templateIdx,
							serial: serialB,
							reference: docBRef,
							values: secondValues,
							field: rotatedCheckField,
							check: rotatedRevCheck,
							variant: seq.pair,
						})
						const verdict: RevisionVerdict =
							relation === 'revised'
								? evaluateRevisionConclusion(domain, postSubject, reason, definitions)
								: 'abstain'
						bucket.push(
							Object.freeze({
								id: pairId,
								domain,
								split,
								skeleton: skeletonId,
								...(isDecoy ? { decoy: true } : {}),
								first: docA,
								second: docB,
							}),
						)
						goldList.push(
							Object.freeze({
								pair: pairId,
								relation,
								verdict,
								subject: postSubject,
								first: Object.freeze({
									serial: serialA,
									reference: refA,
									values: Object.freeze(firstValues),
								}),
								second: Object.freeze({
									serial: serialB,
									reference: docBRef,
									values: Object.freeze(secondValues),
								}),
								observations: Object.freeze({
									first: buildRevisionDocumentObservation(domain, serialA, refA, firstValues),
									second: buildRevisionDocumentObservation(
										domain,
										serialB,
										docBRef,
										secondValues,
										rotatedCheckField,
										rotatedRevCheck,
									),
								}),
							}),
						)
						const joined = `${docA.text}\n${docB.text}`
						const reversed = `${docB.text}\n${docA.text}`
						singleRowsBySplit
							.get(split)
							?.push({ text: docB.text, positive: false, group: `${split}-${domain}` })
						pairRowsBySplit.get(split)?.push({
							text: joined,
							positive: relation === 'revised',
							group: `${split}-${domain}`,
						})
						reverseRowsBySplit.get(split)?.push({
							text: reversed,
							positive: relation === 'revised',
							group: `${split}-${domain}`,
						})
						contrastRowsBySplit.get(split)?.push({
							text: joined,
							positive: relation === 'revised',
							group: `${split}-${domain}`,
						})
						if (relation === 'revised') {
							polarityRowsBySplit.get(split)?.push({
								text: joined,
								positive: verdict === 'met',
								group: `${split}-${domain}`,
							})
						}
					} else {
						const partialVariant = index % 3 === 0
						const docAValues = partialVariant ? subsetAValues : fullValues
						const docBValues = partialVariant ? subsetBValues : fullValues
						const targetCheckField = partialVariant ? docBSubsetCheckField : rotatedCheckField
						const baseNum = Number(docBValues[targetCheckField])
						const isDecimalSlot =
							targetCheckField === 'draft' ||
							targetCheckField === 'ratio' ||
							targetCheckField === 'temperature'
						const conflictingNum = isDecimalSlot
							? Number((baseNum + 3.4).toFixed(1))
							: Math.round(baseNum + 25)
						const docA = buildRevisionDocumentFromFields({
							id: `${pairId}-a`,
							domain,
							split,
							role: 'A',
							template: templateIdx,
							serial: serialA,
							reference: refA,
							values: docAValues,
							variant: seq.pair,
						})
						const docB = buildRevisionDocumentFromFields({
							id: `${pairId}-b`,
							domain,
							split,
							role: 'B',
							template: templateIdx,
							serial: serialB,
							reference: unlinkedSafe,
							values: docBValues,
							field: targetCheckField,
							check: conflictingNum,
							variant: seq.pair,
						})
						bucket.push(
							Object.freeze({
								id: pairId,
								domain,
								split,
								skeleton: skeletonId,
								first: docA,
								second: docB,
							}),
						)
						goldList.push(
							Object.freeze({
								pair: pairId,
								relation,
								verdict: 'abstain',
								subject: subjectBase,
								first: Object.freeze({
									serial: serialA,
									reference: refA,
									values: Object.freeze(docAValues),
								}),
								observations: Object.freeze({
									first: buildRevisionDocumentObservation(domain, serialA, refA, docAValues),
									second: buildRevisionDocumentObservation(
										domain,
										serialB,
										unlinkedSafe,
										docBValues,
										targetCheckField,
										conflictingNum,
									),
								}),
							}),
						)
						singleRowsBySplit
							.get(split)
							?.push({ text: docB.text, positive: true, group: `${split}-${domain}` })
						pairRowsBySplit.get(split)?.push({
							text: `${docA.text}\n${docB.text}`,
							positive: false,
							group: `${split}-${domain}`,
						})
						reverseRowsBySplit.get(split)?.push({
							text: `${docB.text}\n${docA.text}`,
							positive: false,
							group: `${split}-${domain}`,
						})
					}
				}
			}
		}
	}
	for (const domain of EXTRACTION_TRAIN_DOMAINS) {
		const spec = specs.get(domain)
		if (spec === undefined) continue
		const narrator = createNarrator({ glossary: spec.glossary })
		for (let idx = 0; idx < REVISION_ANCHORS_PER_DOMAIN; idx += 1) {
			const polarity: RevisionPolarity = idx % 2 === 0 ? 'met' : 'unmet'
			const subject = buildBalancedRevisionSubject(domain, polarity, random, idx % 6 === 1)
			const verdict = evaluateRevisionConclusion(domain, subject, reason, definitions)
			const subjectText = renderSubject(subject, narrator)
			const serialAnchor = 98000 + anchors.length + 1
			const text = `Anchor docket ${serialAnchor}: ${subjectText}.`
			const provenance: RowProvenance = Object.freeze({
				source: `orkestrel-revision-anchor-${domain}`,
				licence: 'MIT',
				generator: 'orkestrel-revision-v5-interpret',
				date: '2026-12-10',
				digest: computeStudyTextSHA256(text),
			})
			checkRowProvenance(provenance)
			anchors.push(
				Object.freeze({
					id: `anchor-${domain}-${String(idx + 1).padStart(2, '0')}`,
					domain,
					serial: serialAnchor,
					verdict,
					subject,
					text,
					provenance,
				}),
			)
		}
	}
	const trainTexts = [
		...trainPairs.flatMap((pair) => [pair.first.text, pair.second.text]),
		...anchors.map((anchor) => anchor.text),
	]
	const devTexts = devPairs.flatMap((pair) => [pair.first.text, pair.second.text])
	const seenTexts = seenPairs.flatMap((pair) => [pair.first.text, pair.second.text])
	const unseenTexts = unseenPairs.flatMap((pair) => [pair.first.text, pair.second.text])
	const narrowTexts = narrowPairs.flatMap((pair) => [pair.first.text, pair.second.text])
	const docRows = [
		...trainPairs.flatMap((pair) => [pair.first, pair.second]),
		...devPairs.flatMap((pair) => [pair.first, pair.second]),
		...seenPairs.flatMap((pair) => [pair.first, pair.second]),
		...unseenPairs.flatMap((pair) => [pair.first, pair.second]),
		...narrowPairs.flatMap((pair) => [pair.first, pair.second]),
	]
	const provenanceTotal = docRows.length + anchors.length
	const singleTrain = balanceRevisionShortcutRows(singleRowsBySplit.get('train') ?? [])
	const singleDev = balanceRevisionShortcutRows(singleRowsBySplit.get('dev') ?? [])
	const singleSeen = balanceRevisionShortcutRows(singleRowsBySplit.get('seen') ?? [])
	const singleUnseen = balanceRevisionShortcutRows(singleRowsBySplit.get('unseen') ?? [])
	const singleNarrow = balanceRevisionShortcutRows(singleRowsBySplit.get('narrow') ?? [])
	const admission = admitCorpus({
		rows: [],
		texts: trainTexts,
		splits: [
			{ name: 'dev', texts: devTexts, examples: singleDev },
			{ name: 'seen', texts: seenTexts, examples: singleSeen },
			{ name: 'unseen', texts: unseenTexts, examples: singleUnseen },
			{ name: 'narrow', texts: narrowTexts, examples: singleNarrow },
		],
		examples: singleTrain,
		windows: [8, 13],
		shortcut: { ceiling: REVISION_SHORTCUT_CEILING },
	})
	const partitionAdmission = admitCorpus({
		rows: [],
		texts: [...seenTexts, ...unseenTexts],
		splits: [{ name: 'narrow', texts: narrowTexts }],
		windows: [8, 13],
	})
	const devAdmission = admitCorpus({
		rows: [],
		texts: devTexts,
		splits: [
			{ name: 'seen', texts: seenTexts },
			{ name: 'unseen', texts: unseenTexts },
			{ name: 'narrow', texts: narrowTexts },
		],
		windows: [8, 13],
	})
	if (!admission.clean || !partitionAdmission.clean || !devAdmission.clean) {
		throw new InferError(
			'Revision corpus admission detected cross-split leakage or single shortcut breach.',
			{
				code: 'FORMAT',
			},
		)
	}
	const shortcutOpts = { ceiling: REVISION_SHORTCUT_CEILING }
	const singleAudit =
		admission.shortcut ??
		computeShortcutAudit(
			singleTrain,
			{ dev: singleDev, seen: singleSeen, unseen: singleUnseen, narrow: singleNarrow },
			shortcutOpts,
		)
	const pairAudit = computeShortcutAudit(
		balanceRevisionShortcutRows(pairRowsBySplit.get('train') ?? []),
		{
			dev: balanceRevisionShortcutRows(pairRowsBySplit.get('dev') ?? []),
			seen: balanceRevisionShortcutRows(pairRowsBySplit.get('seen') ?? []),
			unseen: balanceRevisionShortcutRows(pairRowsBySplit.get('unseen') ?? []),
			narrow: balanceRevisionShortcutRows(pairRowsBySplit.get('narrow') ?? []),
		},
		shortcutOpts,
	)
	const reverseAudit = computeShortcutAudit(
		balanceRevisionShortcutRows(reverseRowsBySplit.get('train') ?? []),
		{
			dev: balanceRevisionShortcutRows(reverseRowsBySplit.get('dev') ?? []),
			seen: balanceRevisionShortcutRows(reverseRowsBySplit.get('seen') ?? []),
			unseen: balanceRevisionShortcutRows(reverseRowsBySplit.get('unseen') ?? []),
			narrow: balanceRevisionShortcutRows(reverseRowsBySplit.get('narrow') ?? []),
		},
		shortcutOpts,
	)
	const contrastAudit = computeShortcutAudit(
		balanceRevisionShortcutRows(contrastRowsBySplit.get('train') ?? []),
		{
			dev: balanceRevisionShortcutRows(contrastRowsBySplit.get('dev') ?? []),
			seen: balanceRevisionShortcutRows(contrastRowsBySplit.get('seen') ?? []),
			unseen: balanceRevisionShortcutRows(contrastRowsBySplit.get('unseen') ?? []),
			narrow: balanceRevisionShortcutRows(contrastRowsBySplit.get('narrow') ?? []),
		},
		shortcutOpts,
	)
	const polarityAudit = computeShortcutAudit(
		balanceRevisionShortcutRows(polarityRowsBySplit.get('train') ?? []),
		{
			dev: balanceRevisionShortcutRows(polarityRowsBySplit.get('dev') ?? []),
			seen: balanceRevisionShortcutRows(polarityRowsBySplit.get('seen') ?? []),
			unseen: balanceRevisionShortcutRows(polarityRowsBySplit.get('unseen') ?? []),
			narrow: balanceRevisionShortcutRows(polarityRowsBySplit.get('narrow') ?? []),
		},
		shortcutOpts,
	)
	const localAudit = Object.freeze({
		single: computeRevisionLocalAudit(singleRowsBySplit),
		pair: computeRevisionLocalAudit(pairRowsBySplit),
		contrast: computeRevisionLocalAudit(contrastRowsBySplit),
		polarity: computeRevisionLocalAudit(polarityRowsBySplit),
	})
	const devOverlap = admission.overlaps.find((entry) => entry.split === 'dev') ?? {
		exact: 0,
		windows: { '8': 0, '13': 0 },
	}
	const seenOverlap = admission.overlaps.find((entry) => entry.split === 'seen') ?? {
		exact: 0,
		windows: { '8': 0, '13': 0 },
	}
	const unseenOverlap = admission.overlaps.find((entry) => entry.split === 'unseen') ?? {
		exact: 0,
		windows: { '8': 0, '13': 0 },
	}
	const narrowOverlap = admission.overlaps.find((entry) => entry.split === 'narrow') ?? {
		exact: 0,
		windows: { '8': 0, '13': 0 },
	}
	const partitionOverlap = partitionAdmission.overlaps.find(
		(entry) => entry.split === 'narrow',
	) ?? {
		exact: 0,
		windows: { '8': 0, '13': 0 },
	}
	const markerHits = [
		...trainTexts,
		...devTexts,
		...seenTexts,
		...unseenTexts,
		...narrowTexts,
	].reduce((sum, text) => sum + findStudyHostedMarkers(text).length, 0)
	const digests: Readonly<Record<RevisionSplit, Digest>> = Object.freeze({
		train: computeStudyTextSHA256(JSON.stringify(trainPairs)),
		dev: computeStudyTextSHA256(JSON.stringify(devPairs)),
		seen: computeStudyTextSHA256(JSON.stringify(seenPairs)),
		unseen: computeStudyTextSHA256(JSON.stringify(unseenPairs)),
		narrow: computeStudyTextSHA256(JSON.stringify(narrowPairs)),
	})
	const audit: RevisionAudit = Object.freeze({
		single: singleAudit,
		pair: pairAudit,
		reverse: reverseAudit,
		contrast: contrastAudit,
		polarity: polarityAudit,
		local: localAudit,
		dev: buildRevisionOverlapSummary(devOverlap),
		seen: buildRevisionOverlapSummary(seenOverlap),
		unseen: buildRevisionOverlapSummary(unseenOverlap),
		narrow: buildRevisionOverlapSummary(narrowOverlap),
		partition: buildRevisionOverlapSummary(partitionOverlap),
		digests,
		provenance: Object.freeze({ passed: provenanceTotal, total: provenanceTotal }),
		markers: markerHits,
	})
	return Object.freeze({
		version: REVISION_STUDY_VERSION,
		seed,
		audit,
		train: Object.freeze(trainPairs),
		dev: Object.freeze(devPairs),
		seen: Object.freeze(seenPairs),
		unseen: Object.freeze(unseenPairs),
		narrow: Object.freeze(narrowPairs),
		anchors: Object.freeze(anchors),
		gold: Object.freeze(goldList),
	})
}

/** Builds the narrator that writes digit-free filler sentences through one glossary template. */
export function buildRevisionFillerNarrator(): NarratorInterface {
	return createNarrator({
		glossary: {
			labels: {},
			templates: {
				'filler.sentence':
					'The {{adj1}} {{noun1}} {{verb}} the {{adj2}} {{noun2}} near the {{adj3}} {{noun3}} during the {{adj4}} {{noun4}}.',
			},
		},
	})
}

/** Builds one fifteen-word filler sentence from the vocabulary of `pool`; the two pools share no slot word, so no eight-word run repeats across them. */
export function buildRevisionFillerSentence(
	narrator: NarratorInterface,
	pool: RevisionFillerPoolName,
	random: RandomFunction,
): string {
	const words = REVISION_FILLER_POOLS[pool]
	const slots = Object.fromEntries(
		Object.entries(words).map(([slot, list]) => [
			slot,
			list[Math.min(list.length - 1, Math.floor(random() * list.length))] ?? '',
		]),
	)
	const text = narrator.line('filler.sentence', slots)
	if (!/^The(?: [a-z]+){14}\.$/u.test(text)) {
		throw new InferError(`The narrator wrote an unusable filler sentence: "${text}".`, {
			code: 'FORMAT',
		})
	}
	return text
}

/** Builds the filler sentences that pad one document up to the word target of `tier`. */
export function buildRevisionFillerSentences(
	narrator: NarratorInterface,
	pool: RevisionFillerPoolName,
	tier: RevisionTier,
	random: RandomFunction,
): readonly string[] {
	const count = tier === 'short' ? 0 : Math.ceil(REVISION_TIER_WORD_TARGETS[tier] / 15)
	return Object.freeze(
		Array.from({ length: count }, () => buildRevisionFillerSentence(narrator, pool, random)),
	)
}

/** Builds one carrier sentence for a distractor `category` plus the exact values a trace must list as ignored; `lure` reuses a conflicting number to make a minimal pair. */
export function buildRevisionDistractor(
	split: RevisionLayoutSplit,
	category: RevisionDistractorCategory,
	domain: ExtractionDomain,
	field: string,
	taken: ReadonlySet<number>,
	random: RandomFunction,
	lure?: number,
): RevisionDistractorResult {
	const templates = REVISION_DISTRACTOR_TEMPLATES[split][category]
	const choice = Math.min(templates.length - 1, Math.floor(random() * templates.length))
	const template = templates[choice] ?? templates[0] ?? ''
	const unit = EXTRACTION_DOMAIN_SPECS[domain].numericUnits[field] ?? ''
	if (category === 'date') {
		const month = String(drawStudyInt(random, 1, 12)).padStart(2, '0')
		const day = String(drawStudyInt(random, 1, 28)).padStart(2, '0')
		const sentence: RevisionDistractor = Object.freeze({
			category,
			value: 2026,
			text: template.replace('{V}', `2026-${month}-${day}`),
		})
		return Object.freeze({ sentence, ignored: Object.freeze([sentence]) })
	}
	if (category === 'range') {
		const low = findRevisionFreeNumber(lure ?? drawStudyInt(random, 2, 40), 1, taken)
		const high = findRevisionFreeNumber(
			low + drawStudyInt(random, 3, 30),
			1,
			new Set([...taken, low]),
		)
		const joiner = template.includes('between {V}') ? 'and' : 'to'
		const text = template.replace('{V}', `${low} ${joiner} ${high}${unit === '' ? '' : ` ${unit}`}`)
		const sentence: RevisionDistractor = Object.freeze({ category, value: low, text })
		return Object.freeze({
			sentence,
			ignored: Object.freeze([sentence, Object.freeze({ category, value: high, text })]),
		})
	}
	if (category === 'ambient') {
		const value = findRevisionFreeNumber(lure ?? drawStudyInt(random, 3, 29), 1, taken)
		const sentence: RevisionDistractor = Object.freeze({
			category,
			value,
			text: template.replace('{V}', choice === 0 ? `${value} degrees` : String(value)),
		})
		return Object.freeze({ sentence, ignored: Object.freeze([sentence]) })
	}
	const prefix =
		REVISION_IDENTIFIER_PREFIXES[
			Math.min(
				REVISION_IDENTIFIER_PREFIXES.length - 1,
				Math.floor(random() * REVISION_IDENTIFIER_PREFIXES.length),
			)
		]
	const letter =
		REVISION_IDENTIFIER_LETTERS[
			Math.min(
				REVISION_IDENTIFIER_LETTERS.length - 1,
				Math.floor(random() * REVISION_IDENTIFIER_LETTERS.length),
			)
		]
	const value = findRevisionFreeNumber(
		lure === undefined ? drawStudyInt(random, 100, 899) : Math.round(lure),
		1,
		taken,
	)
	const sentence: RevisionDistractor = Object.freeze({
		category,
		value,
		text: template.replace('{V}', `${prefix ?? 'Sheet'} ID ${letter ?? 'BX'}-${value}`),
	})
	return Object.freeze({ sentence, ignored: Object.freeze([sentence]) })
}

/** Builds one intrinsic distractor whose value is the free number the layout picks near `base`. */
export function buildRevisionIntrinsicEntry(
	content: RevisionLayoutContent,
	category: RevisionDistractorCategory,
	base: number,
	text: string,
): RevisionDistractor {
	return Object.freeze({ category, value: pickRevisionFreeNumber(base, content, 1), text })
}

/** Lists the numbers a layout prints on its own (ambient readings, sheet identifiers, prose ranges) so a trace can name them as ignored. */
export function buildRevisionIntrinsicIgnored(
	layout: RevisionLayout,
	content: RevisionLayoutContent,
): readonly RevisionDistractor[] {
	if (layout === 'L06') {
		return Object.freeze([
			buildRevisionIntrinsicEntry(content, 'ambient', 11, 'Ambient temperature on site'),
			buildRevisionIntrinsicEntry(content, 'ambient', 6, 'Staff on duty'),
			buildRevisionIntrinsicEntry(content, 'ambient', 21, 'Gate transits logged today'),
			buildRevisionIntrinsicEntry(content, 'identifier', 300, 'Sheet ID'),
		])
	}
	if (layout === 'L07') {
		return Object.freeze([
			buildRevisionIntrinsicEntry(content, 'ambient', 4, 'Crew assigned to this schedule'),
		])
	}
	if (layout === 'L12') {
		return Object.freeze([buildRevisionIntrinsicEntry(content, 'ambient', 2, 'Copies distributed')])
	}
	if (layout === 'L11' || layout === 'L23') {
		const first = content.facts.find((fact) => fact.numeric)
		if (first === undefined) return Object.freeze([])
		const range = readRevisionRange(content, first)
		const ends: readonly RevisionDistractor[] = [
			{ category: 'range', value: range.low, text: 'Prose range' },
			{ category: 'range', value: range.high, text: 'Prose range' },
		]
		return Object.freeze(ends)
	}
	return Object.freeze([])
}

/** Renders a fact label with the split qualifier in front, so label runs differ across splits. */
export function renderRevisionQualifiedLabel(qualifier: string, label: string): string {
	return `${qualifier} ${label.charAt(0).toLowerCase()}${label.slice(1)}`
}

/** Selects the distractor category of a cell, rotating by `spin` plus `shift`. */
export function selectRevisionDistractorCategory(
	spin: number,
	shift: number,
): RevisionDistractorCategory {
	return (
		REVISION_DISTRACTOR_CATEGORIES[(spin + shift) % REVISION_DISTRACTOR_CATEGORIES.length] ?? 'date'
	)
}

/** Builds the labeled facts of one document; a `second` reading repeats the `field` label, adjacent to it or at the end. */
export function buildRevisionLayoutFacts(
	domain: ExtractionDomain,
	values: Readonly<Record<string, number | string | boolean>>,
	qualifier: string,
	field: string,
	second: number | undefined,
	adjacent: boolean,
): readonly RevisionLayoutFact[] {
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const numeric: readonly RevisionLayoutFact[] = meta.numericFields.map((key) => ({
		field: key,
		label: renderRevisionQualifiedLabel(qualifier, meta.numericLabels[key] ?? key),
		value: String(values[key]),
		unit: meta.numericUnits[key] ?? '',
		numeric: true,
	}))
	const rest: readonly RevisionLayoutFact[] = [
		...(meta.enumField === undefined
			? []
			: [
					{
						field: meta.enumField.field,
						label: renderRevisionQualifiedLabel(qualifier, meta.enumField.label),
						value: String(values[meta.enumField.field]),
						unit: '',
						numeric: false,
					},
				]),
		{
			field: meta.booleanField.field,
			label: renderRevisionQualifiedLabel(qualifier, meta.booleanField.label),
			value: values[meta.booleanField.field] === true ? 'yes' : 'no',
			unit: '',
			numeric: false,
		},
	]
	const original = numeric.find((fact) => fact.field === field)
	if (second === undefined || original === undefined) return Object.freeze([...numeric, ...rest])
	const repeat: RevisionLayoutFact = { ...original, value: String(second) }
	if (adjacent) {
		return Object.freeze([
			...numeric.flatMap((fact) => (fact === original ? [fact, repeat] : [fact])),
			...rest,
		])
	}
	return Object.freeze([...numeric, ...rest, repeat])
}

/** Checks that a generated document holds the faults a gold label promises: a conflict witness for `conflict`, and zero Gate 3A, 3B, 3C faults and a valid grounding for every other tally. */
export function checkRevisionLayoutDocument(
	id: string,
	domain: ExtractionDomain,
	text: string,
	record: RevisionRecord | undefined,
	observation: RevisionDocumentObservation,
	scan: ExtractionNumberScanner,
): void {
	if (record === undefined) {
		if (!hasRevisionConflictWitness(domain, text)) {
			throw new InferError(`Abstain document "${id}" shows no same-field conflict witness.`, {
				code: 'FORMAT',
			})
		}
		return
	}
	const duplicates = scanRevisionDuplicateLabels(domain, text)
	const wire: RevisionWire = Object.assign(
		{ abstain: false, serial: record.serial, reference: record.reference ?? null },
		record.values,
	)
	const completion = buildRevisionThinkCompletion(domain, record, false, observation)
	const grounding = checkRevisionWireGrounding(domain, wire, text, scan)
	const gate = evaluateRevisionGate(domain, wire, completion, text, scan)
	if (
		!grounding.valid ||
		duplicates.length > 0 ||
		gate.trace.length > 0 ||
		gate.clauses.length > 0 ||
		(gate.duplicates?.length ?? 0) > 0
	) {
		throw new InferError(
			`Commit document "${id}" fails grounding or a gate: ${grounding.messages.join(' ')} trace=${gate.trace.length} clauses=${gate.clauses.length} duplicates=${duplicates.length}.`,
			{ code: 'FORMAT' },
		)
	}
}

/** Checks that a document fits the context budget of its tier at the measured token density of the layout corpus. */
export function checkRevisionTierBudget(id: string, tier: RevisionTier, text: string): void {
	const words = text.split(/\s+/u).filter((word) => word.length > 0).length
	const tokens = Math.ceil(words * REVISION_TIER_TOKEN_SLOPE) + REVISION_TIER_TOKEN_OVERHEAD
	if (tokens > REVISION_TIER_CONTEXT_LIMITS[tier]) {
		throw new InferError(
			`Document "${id}" needs about ${tokens} tokens, over the ${tier} limit of ${REVISION_TIER_CONTEXT_LIMITS[tier]}.`,
			{ code: 'ARGUMENT' },
		)
	}
}

/** Renders, extracts, and verifies one PDF document, returning its linearized `RevisionDocument` beside the exact observation a trace needs. */
export async function buildRevisionLayoutDocument(
	input: RevisionLayoutDocumentInput,
): Promise<RevisionLayoutDocumentResult> {
	const { id, layout, split, domain, serial, reference, values, field, tally } = input
	const mode = input.mode ?? 'layout'
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const primary = Number(values[field])
	if (tally === 'conflict' && input.conflict === undefined) {
		throw new InferError(`Conflict document "${id}" needs a conflicting reading.`, {
			code: 'ARGUMENT',
		})
	}
	if (mode === 'layout' && layout === undefined) {
		throw new InferError(`Layout document "${id}" requires a named layout.`, {
			code: 'ARGUMENT',
		})
	}
	const second = tally === 'conflict' ? input.conflict : tally === 'agree' ? primary : undefined
	const reserved = [
		serial,
		reference,
		...meta.numericFields.map((key) => Number(values[key])),
		...(input.conflict === undefined ? [] : [input.conflict]),
	]
	const extra = buildRevisionDistractor(
		split,
		input.category,
		domain,
		field,
		new Set(reserved),
		input.random,
		input.lure,
	)
	const content: RevisionLayoutContent = {
		id,
		title: meta.title,
		serial,
		reference,
		facts: buildRevisionLayoutFacts(domain, values, input.qualifier, field, second, input.adjacent),
		taken: [...reserved, ...extra.ignored.map((entry) => entry.value)],
		salt: input.salt,
		filler: input.filler,
		distractors: [extra.sentence],
		...(input.position === undefined ? {} : { position: input.position }),
		...(input.span === undefined ? {} : { span: input.span }),
	}
	const pages =
		mode === 'ladder' || layout === undefined
			? layoutRevisionLadder(input.tier, content)
			: renderRevisionPDFLayout(layout, content)
	const extracted = await extractRevisionPDFText(buildRevisionPDF(pages))
	if (extracted.unmapped > 0 || extracted.text.trim() === '') {
		throw new InferError(`PDF extraction of "${id}" left unmapped glyphs or no text.`, {
			code: 'FORMAT',
		})
	}
	const text = extracted.text
	const intrinsic =
		mode === 'layout' && layout !== undefined ? buildRevisionIntrinsicIgnored(layout, content) : []
	const base = buildRevisionDocumentObservation(
		domain,
		serial,
		reference,
		values,
		tally === 'conflict' ? field : undefined,
		tally === 'conflict' ? input.conflict : undefined,
	)
	const observation: RevisionDocumentObservation = Object.freeze({
		...base,
		slots: Object.freeze(
			tally === 'agree'
				? { ...base.slots, [field]: Object.freeze([primary, primary]) }
				: base.slots,
		),
		ignored: Object.freeze([...extra.ignored, ...intrinsic]),
	})
	const record: RevisionRecord | undefined =
		tally === 'conflict'
			? undefined
			: Object.freeze({ serial, reference, values: Object.freeze({ ...values }) })
	checkRevisionLayoutDocument(id, domain, text, record, observation, scanNumbers)
	checkRevisionTierBudget(id, input.tier, text)
	const provenance: RowProvenance = Object.freeze({
		source: `orkestrel-revision-${split}-${domain}`,
		licence: 'MIT',
		generator: 'orkestrel-revision-v53-pdf',
		date: '2026-12-11',
		digest: computeStudyTextSHA256(text),
	})
	checkRowProvenance(provenance)
	const document: RevisionDocument = Object.freeze({ id, domain, text, provenance })
	return Object.freeze({ document, observation })
}

/** Plans the pairs of one layout split: `8` minimal-pair cells per layout and train domain, `1` per layout and domain for `dev`, and `6` per layout and domain for `holdout`. */
export function buildRevisionLayoutPlans(
	split: RevisionLayoutSplit,
): readonly RevisionLayoutPlan[] {
	const layouts: readonly RevisionLayout[] =
		split === 'train'
			? REVISION_TRAIN_LAYOUTS
			: split === 'dev'
				? REVISION_DEV_LAYOUTS
				: REVISION_HOLDOUT_LAYOUTS
	const domains = split === 'train' ? EXTRACTION_TRAIN_DOMAINS : EXTRACTION_DOMAINS
	const cells = split === 'train' ? 8 : split === 'dev' ? 1 : 6
	return layouts.flatMap((layout, layoutIdx) =>
		domains.flatMap((domain, domainIdx) =>
			Array.from({ length: cells }, (_, cell) => cell).flatMap((cell) => {
				const kinds: readonly RevisionPlanKind[] =
					split === 'holdout' ? [cell % 2 === 0 ? 'abstain' : 'commit'] : ['abstain', 'commit']
				const medium = split === 'holdout' && cell >= 3
				const tier: RevisionTier = medium ? 'medium' : 'short'
				const pairStep = split === 'holdout' ? Math.floor(cell / 2) : cell
				const spin =
					split === 'train'
						? Math.floor(cell / 2) + layoutIdx + domainIdx
						: Math.floor(layoutIdx / 2) + domainIdx + pairStep
				const polarity: RevisionPolarity =
					(layoutIdx + domainIdx + pairStep) % 2 === 0 ? 'met' : 'unmet'
				return kinds.map((kind, kindIdx) => ({
					split,
					layout,
					domain,
					kind,
					cell,
					tier,
					index: ((layoutIdx * domains.length + domainIdx) * cells + cell) * 2 + kindIdx,
					spin,
					polarity,
					...(medium
						? {
								position: REVISION_NEEDLE_POSITIONS[(cell - 3) % 3] ?? 'head',
								span: REVISION_CONFLICT_SPANS[(layoutIdx + cell) % 2] ?? 'adjacent',
							}
						: {}),
				}))
			}),
		),
	)
}

/** Builds one pair (an abstain pair with a same-field conflict, or a commit twin with an agreeing repeat) from a plan, with its gold label. */
export async function buildRevisionLayoutPair(
	plan: RevisionLayoutPlan,
	reason: RevisionLayoutCorpusOptions['reason'],
	definitions: RevisionLayoutCorpusOptions['definitions'],
	narrator: NarratorInterface,
	random: RandomFunction,
): Promise<RevisionLayoutPairResult> {
	const { split, layout, domain, kind, index } = plan
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const offset = split === 'train' ? 120000 : split === 'dev' ? 140000 : 160000
	const serialBase = offset + index * 10
	const subject = buildBalancedRevisionSubject(domain, plan.polarity, random, false)
	const values: Record<string, number | string | boolean> = {}
	for (const [key, value] of Object.entries(subject)) {
		if (isFiniteNumber(value) || isString(value) || isBoolean(value)) values[key] = value
	}
	const field = meta.numericFields[(plan.cell + plan.index) % meta.numericFields.length]
	if (field === undefined) {
		throw new InferError(`Missing numeric field for layout pair in domain "${domain}".`, {
			code: 'ARGUMENT',
		})
	}
	const primary = Number(values[field])
	const decimal = field === 'draft' || field === 'ratio' || field === 'temperature'
	const conflict = decimal ? Number((primary + 3.4).toFixed(1)) : Math.round(primary + 25)
	const abstain = kind === 'abstain'
	const pairId = `v53-${split}-${layout.toLowerCase()}-${domain}-${String(index).padStart(4, '0')}`
	const qualifier = split === 'train' ? 'Filed' : split === 'dev' ? 'Posted' : 'Logged'
	const shared = {
		layout,
		split,
		domain,
		values,
		field,
		adjacent: plan.span !== 'cross',
		qualifier,
		tier: plan.tier,
		...(plan.position === undefined ? {} : { position: plan.position }),
		...(plan.span === undefined ? {} : { span: plan.span }),
		random,
	}
	const first = await buildRevisionLayoutDocument({
		...shared,
		id: `${pairId}-a`,
		serial: serialBase + 1,
		reference: serialBase + 2,
		tally: 'single',
		category: selectRevisionDistractorCategory(plan.spin, 2),
		filler: buildRevisionFillerSentences(narrator, 'holdout', plan.tier, random),
		salt: index * 2,
	})
	const second = await buildRevisionLayoutDocument({
		...shared,
		id: `${pairId}-b`,
		serial: serialBase + 3,
		reference: serialBase + 4,
		tally: abstain ? 'conflict' : 'agree',
		category: selectRevisionDistractorCategory(plan.spin, 0),
		...(abstain ? { conflict } : { lure: conflict }),
		filler: buildRevisionFillerSentences(narrator, 'holdout', plan.tier, random),
		salt: index * 2 + 1,
	})
	const pairSplit: RevisionSplit =
		split === 'holdout'
			? EXTRACTION_TRAIN_DOMAINS.some((entry) => entry === domain)
				? 'seen'
				: 'unseen'
			: split
	const pair: RevisionPair = Object.freeze({
		id: pairId,
		domain,
		split: pairSplit,
		skeleton: `${split}:${layout}`,
		layout,
		tier: plan.tier,
		...(plan.position === undefined ? {} : { position: plan.position }),
		...(plan.span === undefined ? {} : { span: plan.span }),
		first: first.document,
		second: second.document,
	})
	const verdict: RevisionVerdict = abstain
		? 'abstain'
		: evaluateRevisionConclusion(domain, subject, reason, definitions)
	const firstRecord: RevisionRecord = Object.freeze({
		serial: serialBase + 1,
		reference: serialBase + 2,
		values: Object.freeze({ ...values }),
	})
	const gold: RevisionGold = Object.freeze({
		pair: pairId,
		relation: abstain ? 'ambiguous' : 'corroborated',
		verdict,
		subject,
		first: firstRecord,
		...(abstain
			? {}
			: {
					second: Object.freeze({
						serial: serialBase + 3,
						reference: serialBase + 4,
						values: Object.freeze({ ...values }),
					}),
				}),
		observations: Object.freeze({ first: first.observation, second: second.observation }),
	})
	return Object.freeze({ split, pair, gold })
}

/** Builds every pair of one layout split in plan order, one document render at a time. */
export async function buildRevisionLayoutPairs(
	split: RevisionLayoutSplit,
	reason: RevisionLayoutCorpusOptions['reason'],
	definitions: RevisionLayoutCorpusOptions['definitions'],
	narrator: NarratorInterface,
	random: RandomFunction,
): Promise<readonly RevisionLayoutPairResult[]> {
	const built: RevisionLayoutPairResult[] = []
	for (const plan of buildRevisionLayoutPlans(split)) {
		built.push(await buildRevisionLayoutPair(plan, reason, definitions, narrator, random))
	}
	return built
}

/** Builds the single-document `@orkestrel/interpret` anchors of the seen domains for the layout corpus. */
export function buildRevisionLayoutAnchors(
	options: RevisionLayoutCorpusOptions,
	random: RandomFunction,
): readonly RevisionAnchor[] {
	return Object.freeze(
		EXTRACTION_TRAIN_DOMAINS.flatMap((domain, domainIdx) => {
			const spec = options.specs.get(domain)
			if (spec === undefined) return []
			const narrator = createNarrator({ glossary: spec.glossary })
			return Array.from({ length: REVISION_ANCHORS_PER_DOMAIN }, (_, idx) => {
				const subject = buildBalancedRevisionSubject(
					domain,
					idx % 2 === 0 ? 'met' : 'unmet',
					random,
					idx % 6 === 1,
				)
				const serial = 99000 + domainIdx * REVISION_ANCHORS_PER_DOMAIN + idx + 1
				const text = `Anchor docket ${serial}: ${renderSubject(subject, narrator)}.`
				const provenance: RowProvenance = Object.freeze({
					source: `orkestrel-revision-anchor-${domain}`,
					licence: 'MIT',
					generator: 'orkestrel-revision-v53-interpret',
					date: '2026-12-11',
					digest: computeStudyTextSHA256(text),
				})
				checkRowProvenance(provenance)
				return Object.freeze({
					id: `anchor-${domain}-${String(idx + 1).padStart(2, '0')}`,
					domain,
					serial,
					verdict: evaluateRevisionConclusion(domain, subject, options.reason, options.definitions),
					subject,
					text,
					provenance,
				})
			})
		}),
	)
}

/** Lists the first and second document texts of every built pair. */
export function listRevisionLayoutTexts(
	entries: readonly RevisionLayoutPairResult[],
): readonly string[] {
	return entries.flatMap((entry) => [entry.pair.first.text, entry.pair.second.text])
}

/** Builds number-blind shortcut rows for built pairs: `single` rows hold the second document, `pair` rows both documents (positive means abstain), and `polarity` rows hold commit pairs only (positive means `met`). */
export function buildRevisionLayoutRows(
	entries: readonly RevisionLayoutPairResult[],
	mode: RevisionShortcutMode,
): readonly ShortcutRow[] {
	return entries
		.filter((entry) => mode !== 'polarity' || entry.gold.verdict !== 'abstain')
		.map((entry) => ({
			text:
				mode === 'single'
					? entry.pair.second.text
					: `${entry.pair.first.text}\n${entry.pair.second.text}`,
			positive:
				mode === 'polarity' ? entry.gold.verdict === 'met' : entry.gold.verdict === 'abstain',
			group: `${entry.split}-${entry.pair.domain}`,
		}))
}

/** Maps each layout split name to its shortcut rows for one `mode`. */
export function buildRevisionLayoutSplitRows(
	train: readonly RevisionLayoutPairResult[],
	dev: readonly RevisionLayoutPairResult[],
	holdout: readonly RevisionLayoutPairResult[],
	mode: RevisionShortcutMode,
): ReadonlyMap<string, readonly ShortcutRow[]> {
	return new Map<string, readonly ShortcutRow[]>([
		['train', buildRevisionLayoutRows(train, mode)],
		['dev', buildRevisionLayoutRows(dev, mode)],
		['holdout', buildRevisionLayoutRows(holdout, mode)],
	])
}

/** Generates the `v5.3` PDF layout corpus (`train` `T01`-`T04`, `dev` `L01`-`L12`, `holdout` `L13`-`L24`) on an isolated seed, verifying every document and the whole corpus before returning. */
export async function buildRevisionLayoutCorpus(
	options: RevisionLayoutCorpusOptions,
): Promise<RevisionLayoutBundle> {
	const seed = options.seed ?? REVISION_V53_SEED
	const random = seededRandom(seed)
	const narrator = buildRevisionFillerNarrator()
	const { reason, definitions } = options
	const trainBuilt = await buildRevisionLayoutPairs('train', reason, definitions, narrator, random)
	const devBuilt = await buildRevisionLayoutPairs('dev', reason, definitions, narrator, random)
	const holdoutBuilt = await buildRevisionLayoutPairs(
		'holdout',
		reason,
		definitions,
		narrator,
		random,
	)
	const anchors = buildRevisionLayoutAnchors(options, random)
	const built = [...trainBuilt, ...devBuilt, ...holdoutBuilt]
	const trainTexts = [
		...listRevisionLayoutTexts(trainBuilt),
		...anchors.map((anchor) => anchor.text),
	]
	const devTexts = listRevisionLayoutTexts(devBuilt)
	const holdoutTexts = listRevisionLayoutTexts(holdoutBuilt)
	const singleTrain = balanceRevisionShortcutRows(buildRevisionLayoutRows(trainBuilt, 'single'))
	const singleDev = balanceRevisionShortcutRows(buildRevisionLayoutRows(devBuilt, 'single'))
	const singleHoldout = balanceRevisionShortcutRows(buildRevisionLayoutRows(holdoutBuilt, 'single'))
	const admission = admitCorpus({
		rows: [],
		texts: trainTexts,
		splits: [
			{ name: 'dev', texts: devTexts, examples: singleDev },
			{ name: 'holdout', texts: holdoutTexts, examples: singleHoldout },
		],
		examples: singleTrain,
		windows: [8, 13],
		shortcut: { ceiling: REVISION_SHORTCUT_CEILING },
	})
	const partition = admitCorpus({
		rows: [],
		texts: devTexts,
		splits: [{ name: 'holdout', texts: holdoutTexts }],
		windows: [8, 13],
	})
	const existing = options.existing ?? []
	const external =
		existing.length === 0
			? undefined
			: admitCorpus({
					rows: [],
					texts: [...trainTexts, ...devTexts, ...holdoutTexts],
					splits: [{ name: 'existing', texts: existing }],
					windows: [8, 13],
				})
	if (!admission.clean || !partition.clean || external?.clean === false) {
		throw new InferError(
			'Layout corpus admission detected cross-split leakage, overlap with existing texts, or a shortcut breach.',
			{ code: 'FORMAT' },
		)
	}
	const shortcutOpts = { ceiling: REVISION_SHORTCUT_CEILING }
	const pairAudit = computeShortcutAudit(
		balanceRevisionShortcutRows(buildRevisionLayoutRows(trainBuilt, 'pair')),
		{
			dev: balanceRevisionShortcutRows(buildRevisionLayoutRows(devBuilt, 'pair')),
			holdout: balanceRevisionShortcutRows(buildRevisionLayoutRows(holdoutBuilt, 'pair')),
		},
		shortcutOpts,
	)
	const singleAudit =
		admission.shortcut ??
		computeShortcutAudit(singleTrain, { dev: singleDev, holdout: singleHoldout }, shortcutOpts)
	if (!singleAudit.passed || !pairAudit.passed) {
		throw new InferError('Layout corpus shortcut audit exceeds the number-blind ceiling.', {
			code: 'FORMAT',
		})
	}
	const local = Object.freeze({
		single: computeRevisionLocalAudit(
			buildRevisionLayoutSplitRows(trainBuilt, devBuilt, holdoutBuilt, 'single'),
		),
		pair: computeRevisionLocalAudit(
			buildRevisionLayoutSplitRows(trainBuilt, devBuilt, holdoutBuilt, 'pair'),
		),
		polarity: computeRevisionLocalAudit(
			buildRevisionLayoutSplitRows(trainBuilt, devBuilt, holdoutBuilt, 'polarity'),
		),
	})
	const devOverlap = admission.overlaps.find((entry) => entry.split === 'dev')
	const holdoutOverlap = admission.overlaps.find((entry) => entry.split === 'holdout')
	if (devOverlap === undefined || holdoutOverlap === undefined) {
		throw new InferError(
			'Layout corpus admission did not return dev and holdout overlap entries.',
			{
				code: 'FORMAT',
			},
		)
	}
	const documents = built.flatMap((entry) => [entry.pair.first, entry.pair.second])
	const markers = [...trainTexts, ...devTexts, ...holdoutTexts].reduce(
		(sum, text) => sum + findStudyHostedMarkers(text).length,
		0,
	)
	const train = trainBuilt.map((entry) => entry.pair)
	const dev = devBuilt.map((entry) => entry.pair)
	const holdout = holdoutBuilt.map((entry) => entry.pair)
	const audit: RevisionLayoutAudit = Object.freeze({
		single: singleAudit,
		pair: pairAudit,
		local,
		dev: buildRevisionOverlapSummary(devOverlap),
		holdout: buildRevisionOverlapSummary(holdoutOverlap),
		digests: Object.freeze({
			train: computeStudyTextSHA256(JSON.stringify(train)),
			dev: computeStudyTextSHA256(JSON.stringify(dev)),
			holdout: computeStudyTextSHA256(JSON.stringify(holdout)),
		}),
		provenance: Object.freeze({
			passed: documents.length + anchors.length,
			total: documents.length + anchors.length,
		}),
		markers,
	})
	return Object.freeze({
		version: 53,
		seed,
		audit,
		train: Object.freeze(train),
		dev: Object.freeze(dev),
		holdout: Object.freeze(holdout),
		anchors,
		gold: Object.freeze(built.map((entry) => entry.gold)),
	})
}

/** Plans the length-ladder pairs: tier x needle position x conflict span x domain, with one abstain and one commit pair per cell. */
export function buildRevisionLadderPlans(
	tiers: readonly RevisionTier[],
): readonly RevisionLadderPlan[] {
	return tiers.flatMap((tier, tierIdx) =>
		REVISION_NEEDLE_POSITIONS.flatMap((position, positionIdx) =>
			REVISION_CONFLICT_SPANS.flatMap((span, spanIdx) =>
				EXTRACTION_DOMAINS.flatMap((domain, domainIdx) => {
					const cell =
						((tierIdx * 3 + positionIdx) * 2 + spanIdx) * EXTRACTION_DOMAINS.length + domainIdx
					const kinds: readonly RevisionPlanKind[] = ['abstain', 'commit']
					return kinds.map((kind, kindIdx) => ({
						tier,
						position,
						span,
						domain,
						kind,
						cell,
						index: cell * 2 + kindIdx,
					}))
				}),
			),
		),
	)
}

/** Generates the `v5.3` length-ladder break-test documents (default tiers `short`, `medium`, `long`, `haystack`), carrying exact gold `verdict` and optional `record`. */
export async function buildRevisionLengthLadder(
	options: RevisionLadderOptions,
): Promise<readonly RevisionLadderDocument[]> {
	const tiers: readonly RevisionTier[] = options.tiers ?? ['short', 'medium', 'long', 'haystack']
	if (tiers.includes('deep')) {
		throw new InferError(
			`The deep tier is unallocated: REVISION_TIER_CONTEXT_LIMITS.deep (${REVISION_TIER_CONTEXT_LIMITS.deep}) needs the decoupled KV cache before any document may use it.`,
			{ code: 'ARGUMENT' },
		)
	}
	const missing = EXTRACTION_DOMAINS.filter((domain) => !options.specs.has(domain))
	if (missing.length > 0) {
		throw new InferError(`The ladder needs a domain spec for: ${missing.join(', ')}.`, {
			code: 'ARGUMENT',
		})
	}
	const random = seededRandom(options.seed ?? REVISION_V53_SEED + 1)
	const narrator = buildRevisionFillerNarrator()
	const documents: RevisionLadderDocument[] = []
	for (const plan of buildRevisionLadderPlans(tiers)) {
		const { tier, domain, kind, index } = plan
		const meta = EXTRACTION_DOMAIN_SPECS[domain]
		const polarity: RevisionPolarity = plan.cell % 2 === 0 ? 'met' : 'unmet'
		const subject = buildBalancedRevisionSubject(domain, polarity, random)
		const values: Record<string, number | string | boolean> = {}
		for (const [key, value] of Object.entries(subject)) {
			if (isFiniteNumber(value) || isString(value) || isBoolean(value)) values[key] = value
		}
		const field = meta.numericFields[plan.cell % meta.numericFields.length]
		if (field === undefined) {
			throw new InferError(`Missing numeric field for ladder plan in domain "${domain}".`, {
				code: 'ARGUMENT',
			})
		}
		const primary = Number(values[field])
		const decimal = field === 'draft' || field === 'ratio' || field === 'temperature'
		const conflict = decimal ? Number((primary + 3.4).toFixed(1)) : Math.round(primary + 25)
		const abstain = kind === 'abstain'
		const pair = `v53-ladder-${tier}-${plan.position}-${plan.span}-${domain}-${kind}`
		const serialBase = 180000 + index * 10
		const split: RevisionLayoutSplit = 'holdout'
		const shared = {
			mode: 'ladder' as const,
			split,
			domain,
			values,
			field,
			adjacent: plan.span !== 'cross',
			qualifier: 'Entered',
			tier,
			position: plan.position,
			span: plan.span,
			random,
		}
		const first = await buildRevisionLayoutDocument({
			...shared,
			id: `${pair}-a`,
			serial: serialBase + 1,
			reference: serialBase + 2,
			tally: 'single',
			category: selectRevisionDistractorCategory(plan.cell, 2),
			filler: buildRevisionFillerSentences(narrator, 'ladder', tier, random),
			salt: index * 2,
		})
		const second = await buildRevisionLayoutDocument({
			...shared,
			id: `${pair}-b`,
			serial: serialBase + 3,
			reference: serialBase + 4,
			tally: abstain ? 'conflict' : 'agree',
			category: selectRevisionDistractorCategory(plan.cell, 0),
			...(abstain ? { conflict } : { lure: conflict }),
			filler: buildRevisionFillerSentences(narrator, 'ladder', tier, random),
			salt: index * 2 + 1,
		})
		const firstRecord: RevisionRecord = Object.freeze({
			serial: serialBase + 1,
			reference: serialBase + 2,
			values: Object.freeze({ ...values }),
		})
		const secondRecord: RevisionRecord | undefined = abstain
			? undefined
			: Object.freeze({
					serial: serialBase + 3,
					reference: serialBase + 4,
					values: Object.freeze({ ...values }),
				})
		const roles: ReadonlyArray<
			readonly [RevisionRole, RevisionDocument, RevisionVerdict, RevisionRecord | undefined]
		> = [
			['A', first.document, polarity, firstRecord],
			['B', second.document, abstain ? 'abstain' : polarity, secondRecord],
		]
		for (const [role, document, verdict, record] of roles) {
			documents.push(
				Object.freeze({
					id: document.id,
					pair,
					role,
					domain,
					tier,
					position: plan.position,
					span: plan.span,
					text: document.text,
					verdict,
					...(record === undefined ? {} : { record }),
					provenance: document.provenance,
				}),
			)
		}
	}
	return Object.freeze(documents)
}
