import type { JSONValue, RandomFunction } from '@orkestrel/contract'
import type { Digest } from '@orkestrel/infer'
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
	RevisionDocument,
	RevisionDocumentInput,
	RevisionDocumentObservation,
	RevisionFinetuneSet,
	RevisionGold,
	RevisionPair,
	RevisionRecord,
	RevisionRole,
	RevisionSplit,
	RevisionVerdict,
} from './types.ts'
import { THINK_CLOSE, THINK_OPEN } from '@orkestrel/agent'
import { isBoolean, isFiniteNumber, isString, seededRandom } from '@orkestrel/contract'
import { createQwen35Format, InferError } from '@orkestrel/infer'
import { createNarrator, renderSubject } from '@orkestrel/interpret'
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
	REVISION_QUOTAS,
	REVISION_RELATIONS,
	REVISION_SHORTCUT_CEILING,
	REVISION_SKELETONS,
	REVISION_SPLITS,
	REVISION_STUDY_SEED,
	REVISION_STUDY_VERSION,
} from './constants.ts'
import {
	buildRevisionDocumentPrompt,
	buildRevisionJoinPrompt,
	buildRevisionPrompt,
	buildRevisionThinkCompletion,
	evaluateRevisionConclusion,
	renderRevisionWireJSON,
} from './helpers.ts'

/** Picks deterministic `train`-only phrasing variant (`0..2`) per `(pair, field)` key with SHA-256 without touching PRNG state. */
export function selectRevisionFieldVariant(variant: number, field: string): number {
	return Number.parseInt(computeStudyTextSHA256(`v5.0:${variant}:${field}`).slice(0, 8), 16) % 3
}

/** Builds Option A provenance-verified `FinetuneRow` corpora with Template v3 exact observations. */
export function buildRevisionFinetuneRows(
	bundle: RevisionBundle,
	scan: ExtractionNumberScanner,
): RevisionFinetuneSet {
	const format = createQwen35Format()
	const goldByPair = new Map<string, RevisionGold>(bundle.gold.map((entry) => [entry.pair, entry]))
	const direct: FinetuneRow[] = []
	const think: FinetuneRow[] = []
	const dual: FinetuneRow[] = []
	const join: FinetuneRow[] = []
	const thinkRecords: Array<{
		readonly domain: ExtractionDomain
		readonly group: string
		readonly prompt: string
		readonly trace: string
		readonly answer: string
		readonly provenance: RowProvenance
	}> = []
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
			const prompt = buildRevisionPrompt(pair, role)
			const directPrompt = format.render([{ id: doc.id, role: 'user', content: prompt }], {
				think: false,
			})
			const thinkPrompt = format.render([{ id: doc.id, role: 'user', content: prompt }], {
				think: true,
			})
			const directAnswer = renderRevisionWireJSON(pair.domain, record, record === undefined)
			const thinkAnswer = buildRevisionThinkCompletion(
				pair.domain,
				record,
				doc.text,
				scan,
				false,
				obs,
			)
			const closeIdx = thinkAnswer.indexOf(THINK_CLOSE)
			const traceBody = closeIdx >= 0 ? thinkAnswer.slice(0, closeIdx).trim() : thinkAnswer
			checkRowProvenance(doc.provenance)
			direct.push(
				Object.freeze({
					prompt: directPrompt,
					completion: directAnswer,
					provenance: doc.provenance,
				}),
			)
			think.push(
				Object.freeze({
					prompt: thinkPrompt,
					completion: thinkAnswer,
					provenance: doc.provenance,
				}),
			)
			dual.push(
				Object.freeze({
					prompt: directPrompt,
					completion: directAnswer,
					provenance: doc.provenance,
				}),
				Object.freeze({
					prompt: thinkPrompt,
					completion: thinkAnswer,
					provenance: doc.provenance,
				}),
			)
			thinkRecords.push({
				domain: pair.domain,
				group: pair.id,
				prompt: thinkPrompt,
				trace: traceBody,
				answer: directAnswer,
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
		const prompt = buildRevisionDocumentPrompt(anchor.domain, anchor.text)
		const directPrompt = format.render([{ id: anchor.id, role: 'user', content: prompt }], {
			think: false,
		})
		const thinkPrompt = format.render([{ id: anchor.id, role: 'user', content: prompt }], {
			think: true,
		})
		const directAnswer = renderRevisionWireJSON(anchor.domain, anchorRecord, false)
		const thinkAnswer = buildRevisionThinkCompletion(anchor.domain, anchorRecord, anchor.text, scan)
		const closeIdx = thinkAnswer.indexOf(THINK_CLOSE)
		const traceBody = closeIdx >= 0 ? thinkAnswer.slice(0, closeIdx).trim() : thinkAnswer
		checkRowProvenance(anchor.provenance)
		direct.push(
			Object.freeze({
				prompt: directPrompt,
				completion: directAnswer,
				provenance: anchor.provenance,
			}),
		)
		think.push(
			Object.freeze({
				prompt: thinkPrompt,
				completion: thinkAnswer,
				provenance: anchor.provenance,
			}),
		)
		dual.push(
			Object.freeze({
				prompt: directPrompt,
				completion: directAnswer,
				provenance: anchor.provenance,
			}),
			Object.freeze({
				prompt: thinkPrompt,
				completion: thinkAnswer,
				provenance: anchor.provenance,
			}),
		)
		thinkRecords.push({
			domain: anchor.domain,
			group: anchor.id,
			prompt: thinkPrompt,
			trace: traceBody,
			answer: directAnswer,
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
	target: 'met' | 'unmet',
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
	target: 'met' | 'unmet',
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
export function buildRevisionOverlapSummary(overlap: {
	readonly exact: number
	readonly windows: Readonly<Record<string, number>>
}): ExtractionOverlapSummary {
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

/** Executes a stratified 50/50 within-split shortcut audit over all splits to catch split-local leaks. */
export function runWithinSplitShortcutAudit(
	bySplit: ReadonlyMap<RevisionSplit, readonly ShortcutRow[]>,
	ceiling = REVISION_SHORTCUT_CEILING,
) {
	const trainRows: ShortcutRow[] = []
	const evalSplits: Record<string, readonly ShortcutRow[]> = {}
	for (const split of REVISION_SPLITS) {
		const balanced = balanceRevisionShortcutRows(bySplit.get(split) ?? [])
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
					const targetPolarity: 'met' | 'unmet' = thueMorseBit === 0 ? 'met' : 'unmet'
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
						const initialPolarity: 'met' | 'unmet' = targetPolarity === 'met' ? 'unmet' : 'met'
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
			const polarity: 'met' | 'unmet' = idx % 2 === 0 ? 'met' : 'unmet'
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
		single: runWithinSplitShortcutAudit(singleRowsBySplit),
		pair: runWithinSplitShortcutAudit(pairRowsBySplit),
		contrast: runWithinSplitShortcutAudit(contrastRowsBySplit),
		polarity: runWithinSplitShortcutAudit(polarityRowsBySplit),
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
