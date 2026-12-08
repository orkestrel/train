import type { ContractInterface } from '@orkestrel/contract'
import type { Subject } from '@orkestrel/reason'
import type {
	PipelineArtifactDigests,
	PipelineCueMode,
	PipelineDomainMeta,
	PipelineEvalDomain,
	PipelineExtractionRecord,
	PipelineTrainDomain,
	PipelineUnseenDomain,
} from './types.ts'
import {
	booleanShape,
	createContract,
	literalShape,
	nullableShape,
	numberShape,
	objectShape,
} from '@orkestrel/contract'

/** Identifies the `v2` cue-stress and think-trace revision of `studies/pipeline/`. */
export const PIPELINE_STUDY_VERSION = 2

/** Lists seen training domains for `studies/pipeline/`. */
export const PIPELINE_TRAIN_DOMAINS: readonly PipelineTrainDomain[] = Object.freeze([
	'berth',
	'loan',
	'lease',
])

/** Lists zero-shot unseen holdout domains excluded from LoRA fine-tuning. */
export const PIPELINE_UNSEEN_DOMAINS: readonly PipelineUnseenDomain[] = Object.freeze([
	'shipment',
	'permit',
])

/** Lists all five domains evaluated across seen and unseen slices. */
export const PIPELINE_EVAL_DOMAINS: readonly PipelineEvalDomain[] = Object.freeze([
	'berth',
	'loan',
	'lease',
	'shipment',
	'permit',
])

/** Lists the three cue strata (`explicit`, `cue-free`, `adversarial-cue`). */
export const PIPELINE_CUE_MODES: readonly PipelineCueMode[] = Object.freeze([
	'explicit',
	'cue-free',
	'adversarial-cue',
])

/** Holds metadata, labels, units, and conclusion keys for all five domains. */
export const PIPELINE_DOMAIN_META: Readonly<Record<PipelineEvalDomain, PipelineDomainMeta>> =
	Object.freeze({
		berth: Object.freeze({
			domain: 'berth',
			title: 'Berth clearance',
			seenInTrain: true,
			numericFields: Object.freeze(['draft', 'length']),
			numericLabels: Object.freeze({ draft: 'Vessel draft', length: 'Vessel length' }),
			numericUnits: Object.freeze({ draft: 'meters', length: 'meters' }),
			enumField: Object.freeze({
				field: 'cargo',
				label: 'Cargo class',
				values: Object.freeze(['general', 'bulk', 'hazard']),
			}),
			boolField: Object.freeze({
				field: 'pilot',
				label: 'Harbor pilot',
				stems: Object.freeze(['pilot']),
			}),
			conclusionKey: 'cleared',
		}),
		loan: Object.freeze({
			domain: 'loan',
			title: 'Loan approval',
			seenInTrain: true,
			numericFields: Object.freeze(['score', 'ratio', 'years']),
			numericLabels: Object.freeze({
				score: 'Credit score',
				ratio: 'Debt ratio',
				years: 'Operating years',
			}),
			numericUnits: Object.freeze({ score: 'points', ratio: 'percent', years: 'years' }),
			boolField: Object.freeze({
				field: 'collateral',
				label: 'Verified collateral',
				stems: Object.freeze(['collateral', 'security']),
			}),
			conclusionKey: 'approved',
		}),
		lease: Object.freeze({
			domain: 'lease',
			title: 'Lease qualification',
			seenInTrain: true,
			numericFields: Object.freeze(['income', 'deposit', 'term']),
			numericLabels: Object.freeze({
				income: 'Monthly revenue',
				deposit: 'Security deposit',
				term: 'Lease term',
			}),
			numericUnits: Object.freeze({ income: 'USD', deposit: 'USD', term: 'months' }),
			boolField: Object.freeze({
				field: 'insured',
				label: 'Liability coverage',
				stems: Object.freeze(['insur', 'coverage', 'liability']),
			}),
			conclusionKey: 'qualified',
		}),
		shipment: Object.freeze({
			domain: 'shipment',
			title: 'Shipment release',
			seenInTrain: false,
			numericFields: Object.freeze(['temperature', 'weight']),
			numericLabels: Object.freeze({
				temperature: 'Container temperature',
				weight: 'Gross weight',
			}),
			numericUnits: Object.freeze({ temperature: 'celsius', weight: 'kilograms' }),
			enumField: Object.freeze({
				field: 'zone',
				label: 'Destination zone',
				values: Object.freeze(['domestic', 'regional', 'restricted']),
			}),
			boolField: Object.freeze({
				field: 'seal',
				label: 'Tamper seal',
				stems: Object.freeze(['seal']),
			}),
			conclusionKey: 'released',
		}),
		permit: Object.freeze({
			domain: 'permit',
			title: 'Work permit issuance',
			seenInTrain: false,
			numericFields: Object.freeze(['area', 'noise', 'hours']),
			numericLabels: Object.freeze({
				area: 'Worksite area',
				noise: 'Peak noise',
				hours: 'Shift hours',
			}),
			numericUnits: Object.freeze({ area: 'square meters', noise: 'decibels', hours: 'hours' }),
			enumField: Object.freeze({
				field: 'district',
				label: 'Zoning district',
				values: Object.freeze(['industrial', 'commercial', 'historic']),
			}),
			boolField: Object.freeze({
				field: 'bonded',
				label: 'Contractor bond',
				stems: Object.freeze(['bond']),
			}),
			conclusionKey: 'issued',
		}),
	})

/** Holds typed ground-truth subject contracts for `@orkestrel/reason` evaluation. */
export const PIPELINE_SUBJECT_CONTRACTS: Readonly<
	Record<PipelineEvalDomain, ContractInterface<Subject>>
> = Object.freeze({
	berth: createContract(
		objectShape({
			draft: numberShape(),
			length: numberShape(),
			cargo: literalShape(['general', 'bulk', 'hazard']),
			pilot: booleanShape(),
		}),
	),
	loan: createContract(
		objectShape({
			score: numberShape(),
			ratio: numberShape(),
			years: numberShape(),
			collateral: booleanShape(),
		}),
	),
	lease: createContract(
		objectShape({
			income: numberShape(),
			deposit: numberShape(),
			term: numberShape(),
			insured: booleanShape(),
		}),
	),
	shipment: createContract(
		objectShape({
			temperature: numberShape(),
			weight: numberShape(),
			zone: literalShape(['domestic', 'regional', 'restricted']),
			seal: booleanShape(),
		}),
	),
	permit: createContract(
		objectShape({
			area: numberShape(),
			noise: numberShape(),
			hours: numberShape(),
			district: literalShape(['industrial', 'commercial', 'historic']),
			bonded: booleanShape(),
		}),
	),
})

/** Holds nullable extraction JSON contracts passed to `SchemaMask.force` and `createAgent`. */
export const PIPELINE_EXTRACTION_CONTRACTS: Readonly<
	Record<PipelineEvalDomain, ContractInterface<PipelineExtractionRecord>>
> = Object.freeze({
	berth: createContract(
		objectShape({
			abstain: booleanShape(),
			draft: nullableShape(numberShape()),
			length: nullableShape(numberShape()),
			cargo: literalShape(['general', 'bulk', 'hazard']),
			pilot: booleanShape(),
		}),
	),
	loan: createContract(
		objectShape({
			abstain: booleanShape(),
			score: nullableShape(numberShape()),
			ratio: nullableShape(numberShape()),
			years: nullableShape(numberShape()),
			collateral: booleanShape(),
		}),
	),
	lease: createContract(
		objectShape({
			abstain: booleanShape(),
			income: nullableShape(numberShape()),
			deposit: nullableShape(numberShape()),
			term: nullableShape(numberShape()),
			insured: booleanShape(),
		}),
	),
	shipment: createContract(
		objectShape({
			abstain: booleanShape(),
			temperature: nullableShape(numberShape()),
			weight: nullableShape(numberShape()),
			zone: literalShape(['domestic', 'regional', 'restricted']),
			seal: booleanShape(),
		}),
	),
	permit: createContract(
		objectShape({
			abstain: booleanShape(),
			area: nullableShape(numberShape()),
			noise: nullableShape(numberShape()),
			hours: nullableShape(numberShape()),
			district: literalShape(['industrial', 'commercial', 'historic']),
			bonded: booleanShape(),
		}),
	),
})

/** Holds compact schema prompt hints aligned with `PIPELINE_EXTRACTION_CONTRACTS`. */
export const PIPELINE_DOMAIN_SCHEMA_HINTS: Readonly<Record<PipelineEvalDomain, string>> =
	Object.freeze({
		berth:
			'{"abstain":boolean,"draft":number|null,"length":number|null,"cargo":"general"|"bulk"|"hazard","pilot":boolean}',
		loan: '{"abstain":boolean,"score":number|null,"ratio":number|null,"years":number|null,"collateral":boolean}',
		lease:
			'{"abstain":boolean,"income":number|null,"deposit":number|null,"term":number|null,"insured":boolean}',
		shipment:
			'{"abstain":boolean,"temperature":number|null,"weight":number|null,"zone":"domestic"|"regional"|"restricted","seal":boolean}',
		permit:
			'{"abstain":boolean,"area":number|null,"noise":number|null,"hours":number|null,"district":"industrial"|"commercial"|"historic","bonded":boolean}',
	})

/** Matches decimal and comma-grouped numeric literals when `scanNumbers` leaves units attached. */
export const PIPELINE_NUMBER_LITERAL_REGEX =
	/(?<![A-Za-z0-9.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?/gu

/** Matches explicit negation indicators in boolean clauses. */
export const PIPELINE_NEGATION_CUE_REGEX =
	/\b(?:no|not|without|none|absent|missing|lacks?|lacking|unverified|uninsured|unbonded|unsealed|broken|false|failed|invalid|lacked|never|neither)\b/iu

/** Matches positive confirmation indicators in boolean clauses. */
export const PIPELINE_POSITIVE_BOOL_CONFIRM_REGEX =
	/\b(?:yes|true|confirmed|active|verified|present|aboard|intact|sealed|insured|bonded|on\s+bridge)\b/iu

/** Matches explicit supersession cues while excluding bare `"draft"` and `"was"`. */
export const PIPELINE_SUPERSEDE_CUE_REGEX =
	/\b(?:old|older|prior|previous|previously|earlier|outdated|superseded|supersedes|replaces|replaced|replacing|overwrites|overwrote|overwritten|stale|corrected|revised|updated|instead|discard|discarded|ignore|ignored|disregard|forget|rather|formerly|dropped|preliminary\s+draft|rough\s+draft|mistake|void|voided|former|amended)\b/iu

/** Matches explicit conflict/uncertainty warning vocabulary. */
export const PIPELINE_CONFLICT_CUE_REGEX =
	/\b(?:conflict|conflicting|conflicts|disagree|disagrees|disagreement|contradict|contradicts|contradictory|unreconciled|unresolved|unclear|mismatch|discrepancy|either|versus|vs\.?|both|differ|differs|differing|inconsistent|dispute|disputed|ambiguous)\b/iu

/** Matches benign resolution/currency indicators permitted on cue-free normal passages. */
export const PIPELINE_RESOLUTION_CUE_REGEX =
	/\b(?:signed|final|confirmed|current|today|official|now|updated|latest|verified|approved|active|settled|effective|established|accepted|actual|earlier|prior|previous|old|older|superseded|replaced|replaces|discarded|discard|overridden|override|obsolete|corrected|revised|amended|instead)\b/iu

/** Matches active superseding verbs excluded from adversarial-cue abstain items. */
export const PIPELINE_SUPERSEDING_VERB_REGEX =
	/\b(?:replaces|replace|replaced|replacing|supersedes|supersede|superseded|superseding|discard|discarded|void|voided|ignore|ignored|outdated|corrected|amended|dropped|stale|obsolete|overwrites|overwrote|overwritten)\b/iu

/** Matches neutral record/document labels in adversarial-cue abstain passages. */
export const PIPELINE_DOCUMENT_LABEL_REGEX =
	/\b(?:log|manifest|report|memo|file|sheet|record|records|notice|cable|bulletin|entry|entries|inspection|dispatch|ledger|form|meter|sensor|slip|ticket|roster|statement|summary)\b/iu

/** Sets the bounded `SpanMask` `<think>` ceiling (`128` tokens) used across escalation evaluation. */
export const PIPELINE_THINK_LIMIT = 128

/** Sets the direct extraction generation limit (`96` tokens). */
export const PIPELINE_TIER1_GEN_LIMIT = 96

/** Sets the think-bounded escalation generation limit (`320` tokens = `128` think + JSON headroom). */
export const PIPELINE_TIER2_GEN_LIMIT = 320

/** Sets the pre-registered sealed verification thresholds for the cue-stress and think-trace run. */
export const PIPELINE_SEALED_BARS: Readonly<Record<string, number | boolean>> = Object.freeze({
	provenanceAllValid: true,
	hostedMarkerCountMax: 0,
	trainEvalExactOverlapMax: 0,
	trainEval13GramOverlapMax: 0,
	trainEval8GramOverlapMax: 0,
	cueFreeAbstainConflictCueMax: 0,
	advNormalConflictCueRateMin: 1,
	deterministicStructuredExactMin: 1,
	deterministicProseFalseCommitMax: 0,
	groundingControlRejectMin: 1,
	thinkLoraAdmittedMin: 0.9,
	thinkLoraTruncatedMax: 0,
	thinkLoraNaturalCloseRateMin: 0.9,
	thinkLoraBeatBaseThinkSeenMin: 0.2,
	thinkLoraBeatBaseThinkUnseenMin: 0.15,
	thinkLoraBeatShuffledSeenMin: 0.35,
	thinkLoraCueFreeSeenMin: 0.8,
	thinkLoraCueFreeUnseenMin: 0.75,
	thinkLoraAdvNormalFalseAbstainMax: 0.15,
	loraMaxBytes: 16 * 1024 * 1024,
})

/** Records verified byte sizes and SHA-256 digests for base, LoRA adapters, and raw archives. */
export const PIPELINE_SEALED_ARTIFACTS: PipelineArtifactDigests = Object.freeze({
	qwenBaseBytes: 811_843_520,
	qwenBaseSha256: '889ea3b9143cdc32146c7d530ce5f3d452ec18069086f6f4167ce9ae72a9691f',
	rawCorpusBytes: 469_075,
	rawCorpusSha256: '7c41bd2f8867abe60335ba5c784c0696652c6c41e5e20c290e5fa5fdc7cd8058',
	rawReportBytes: 1_239_205,
	rawReportSha256: '2a4761f0202054c9b7a99af2ff60816241c9dd51807ffe9bf33bf90bb98c8a2e',
	directLoraBytes: 11_315_904,
	directLoraSha256: '0b241f0fdf592ce9e749f3e10c18d4c84268f068fdb0b1bc4a2d128204283a4e',
	thinkLoraBytes: 11_315_904,
	thinkLoraSha256: 'f7ef318d4612968ea8d3fe4518b41ea8889ff34cbc92dd039abbf78c98ea82a4',
	shuffledThinkLoraBytes: 11_315_904,
	shuffledThinkLoraSha256: '6994881d4edeb492a874c2f1ad61268242f52fc5df3263e3a20d7cf6807f8737',
	explicitOnlyLoraBytes: 11_315_904,
	explicitOnlyLoraSha256: 'f596e430cef08de751d31668691b1e72b9caef27a59872bc665d586138b0b2bc',
})

/** Names split-disjoint 5-word benign adversarial phrases injected into `adversarial-cue` normal passages. */
export const PIPELINE_ADV_NORM_PHRASES: Readonly<
	Record<'train' | 'eval-seen' | 'eval-unseen', readonly string[]>
> = Object.freeze({
	train: Object.freeze([
		'both desk and field verified',
		'both primary and backup logged',
		'both intake and review cleared',
		'both morning and noon confirmed',
		'both audit and summary matched',
		'both register and docket signed',
		'both entry and tally confirmed',
		'both roster and ticket checked',
	]),
	'eval-seen': Object.freeze([
		'both inspector and clerk approved',
		'both manifest and bulletin synced',
		'both schedule and notice aligned',
		'both counter and archive verified',
		'both slip and ledger validated',
		'both sheet and briefing finalized',
	]),
	'eval-unseen': Object.freeze([
		'both dispatch and harbor certified',
		'both terminal and customs endorsed',
		'both checkpoint and control passed',
		'both portal and stamp confirmed',
		'both surveyor and officer cleared',
		'both voucher and file accepted',
	]),
})
