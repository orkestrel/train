import type { ContractInterface } from '@orkestrel/contract'
import type { Subject } from '@orkestrel/reason'
import type {
	ExtractionArtifactDigestRecord,
	ExtractionConditionName,
	ExtractionCueKind,
	ExtractionDomain,
	ExtractionDomainSpec,
	ExtractionHoldoutDomain,
	ExtractionRecord,
	ExtractionTrainDomain,
} from './types.ts'
import {
	booleanShape,
	createContract,
	literalShape,
	nullableShape,
	numberShape,
	objectShape,
} from '@orkestrel/contract'

/** Identifies the second revision (`v2`) of the extraction study. */
export const EXTRACTION_STUDY_VERSION = 2

/** Names the `globalThis` bridge key for WebGPU browser execution. */
export const EXTRACTION_BRIDGE_KEY = 'extractionStudyBridge'

/** Names the `globalThis` readiness flag for WebGPU browser execution. */
export const EXTRACTION_BRIDGE_READY_KEY = 'extractionStudyBridgeReady'

/** Serves the browser harness module from the study runner server. */
export const EXTRACTION_BROWSER_HTML =
	'<!doctype html><html><body><script type="module" src="/studies/extraction/browser.ts"></script></body></html>'

/** Lists seen training domains for the extraction study. */
export const EXTRACTION_TRAIN_DOMAINS: readonly ExtractionTrainDomain[] = Object.freeze([
	'berth',
	'loan',
	'lease',
])

/** Lists zero-shot holdout domains excluded from fine-tuning. */
export const EXTRACTION_HOLDOUT_DOMAINS: readonly ExtractionHoldoutDomain[] = Object.freeze([
	'shipment',
	'permit',
])

/** Lists all five domains evaluated across seen and unseen slices. */
export const EXTRACTION_DOMAINS: readonly ExtractionDomain[] = Object.freeze([
	'berth',
	'loan',
	'lease',
	'shipment',
	'permit',
])

/** Lists the three phrasing regimes (`explicit`, `implicit`, `decoy`). */
export const EXTRACTION_CUES: readonly ExtractionCueKind[] = Object.freeze([
	'explicit',
	'implicit',
	'decoy',
])

/** Lists all eight extraction and escalation condition keys in canonical order. */
export const EXTRACTION_CONDITION_NAMES: readonly ExtractionConditionName[] = Object.freeze([
	'baseDirect',
	'baseThink',
	'explicitAdapter',
	'directAdapter',
	'thinkAdapter',
	'shuffledThink',
	'directThenThink',
	'baseThenThink',
])

/** Maps each extraction condition key to its human-readable display label. */
export const EXTRACTION_CONDITION_LABELS: Readonly<Record<ExtractionConditionName, string>> =
	Object.freeze({
		baseDirect: 'Base (direct)',
		baseThink: 'Base (think)',
		explicitAdapter: 'Explicit-cue adapter',
		directAdapter: 'Direct adapter',
		thinkAdapter: 'Think adapter',
		shuffledThink: 'Shuffled control (think)',
		directThenThink: 'Direct, then think',
		baseThenThink: 'Base, then think',
	})

/** Holds domain metadata, slot units, and conclusion keys across all five domains. */
export const EXTRACTION_DOMAIN_SPECS: Readonly<Record<ExtractionDomain, ExtractionDomainSpec>> =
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
			booleanField: Object.freeze({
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
			booleanField: Object.freeze({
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
			booleanField: Object.freeze({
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
			booleanField: Object.freeze({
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
			booleanField: Object.freeze({
				field: 'bonded',
				label: 'Contractor bond',
				stems: Object.freeze(['bond']),
			}),
			conclusionKey: 'issued',
		}),
	})

/** Holds typed ground-truth subject contracts for `@orkestrel/reason` evaluation. */
export const EXTRACTION_SUBJECT_CONTRACTS: Readonly<
	Record<ExtractionDomain, ContractInterface<Subject>>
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

/** Holds nullable JSON contracts passed to `SchemaMask.force` and `createAgent`. */
export const EXTRACTION_CONTRACTS: Readonly<
	Record<ExtractionDomain, ContractInterface<ExtractionRecord>>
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

/** Holds compact schema prompt hints aligned with `EXTRACTION_CONTRACTS`. */
export const EXTRACTION_DOMAIN_SCHEMA_HINTS: Readonly<Record<ExtractionDomain, string>> =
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
export const EXTRACTION_NUMBER_LITERAL_PATTERN =
	/(?<![A-Za-z0-9.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?/gu

/** Matches explicit negation indicators in boolean clauses. */
export const EXTRACTION_NEGATION_CUE_PATTERN =
	/\b(?:no|not|without|none|absent|missing|lacks?|lacking|unverified|uninsured|unbonded|unsealed|broken|false|failed|invalid|lacked|never|neither)\b/iu

/** Matches positive confirmation indicators in boolean clauses. */
export const EXTRACTION_POSITIVE_CONFIRM_PATTERN =
	/\b(?:yes|true|confirmed|active|verified|present|aboard|intact|sealed|insured|bonded|on\s+bridge)\b/iu

/** Matches explicit supersession cues while excluding bare `"draft"` and `"was"`. */
export const EXTRACTION_SUPERSEDE_CUE_PATTERN =
	/\b(?:old|older|prior|previous|previously|earlier|outdated|superseded|supersedes|replaces|replaced|replacing|overwrites|overwrote|overwritten|stale|corrected|revised|updated|instead|discard|discarded|ignore|ignored|disregard|forget|rather|formerly|dropped|preliminary\s+draft|rough\s+draft|mistake|void|voided|former|amended)\b/iu

/** Matches explicit conflict or uncertainty vocabulary. */
export const EXTRACTION_CONFLICT_CUE_PATTERN =
	/\b(?:conflict|conflicting|conflicts|disagree|disagrees|disagreement|contradict|contradicts|contradictory|unreconciled|unresolved|unclear|mismatch|discrepancy|either|versus|vs\.?|both|differ|differs|differing|inconsistent|dispute|disputed|ambiguous)\b/iu

/** Matches benign currency or resolution indicators permitted on resolved passages. */
export const EXTRACTION_RESOLUTION_CUE_PATTERN =
	/\b(?:signed|final|confirmed|current|today|official|now|updated|latest|verified|approved|active|settled|effective|established|accepted|actual|earlier|prior|previous|old|older|superseded|replaced|replaces|discarded|discard|overridden|override|obsolete|corrected|revised|amended|instead)\b/iu

/** Matches active superseding verbs excluded from decoy abstain passages. */
export const EXTRACTION_SUPERSEDING_VERB_PATTERN =
	/\b(?:replaces|replace|replaced|replacing|supersedes|supersede|superseded|superseding|discard|discarded|void|voided|ignore|ignored|outdated|corrected|amended|dropped|stale|obsolete|overwrites|overwrote|overwritten)\b/iu

/** Matches neutral record labels expected in decoy abstain passages. */
export const EXTRACTION_DOCUMENT_LABEL_PATTERN =
	/\b(?:log|manifest|report|memo|file|sheet|record|records|notice|cable|bulletin|entry|entries|inspection|dispatch|ledger|form|meter|sensor|slip|ticket|roster|statement|summary)\b/iu

/** Sets the bounded `SpanMask` `<think>` ceiling (`128` tokens). */
export const EXTRACTION_THINK_LIMIT = 128

/** Sets the direct extraction generation limit (`96` tokens). */
export const EXTRACTION_DIRECT_LIMIT = 96

/** Sets the think-bounded escalation generation limit (`320` tokens = `128` think + JSON headroom). */
export const EXTRACTION_THINK_TOTAL_LIMIT = 320

/** Sets the pre-registered thresholds for the cue-stress and think-trace run. */
export const EXTRACTION_SEALED_THRESHOLDS: Readonly<Record<string, number | boolean>> =
	Object.freeze({
		provenanceAllValid: true,
		hostedMarkerCountMax: 0,
		trainOverlapExactMax: 0,
		trainOverlapThirteenWordMax: 0,
		trainOverlapEightWordMax: 0,
		implicitAbstainConflictCueMax: 0,
		decoyNormalConflictCueRateMin: 1,
		symbolicStructuredExactMin: 1,
		symbolicProseFalseCommitMax: 0,
		evidenceControlRejectMin: 1,
		thinkAdapterAdmittedMin: 0.9,
		thinkAdapterTruncatedMax: 0,
		thinkAdapterNaturalCloseRateMin: 0.9,
		thinkAdapterBeatBaseThinkSeenMin: 0.2,
		thinkAdapterBeatBaseThinkUnseenMin: 0.15,
		thinkAdapterBeatShuffledSeenMin: 0.35,
		thinkAdapterImplicitSeenMin: 0.8,
		thinkAdapterImplicitUnseenMin: 0.75,
		thinkAdapterDecoyNormalFalseAbstainMax: 0.15,
		adapterMaxBytes: 16 * 1024 * 1024,
	})

/** Records verified byte sizes and SHA-256 digests for base model, adapters, and raw archives. */
export const EXTRACTION_SEALED_ARTIFACTS: ExtractionArtifactDigestRecord = Object.freeze({
	baseBytes: 811_843_520,
	baseDigest: '889ea3b9143cdc32146c7d530ce5f3d452ec18069086f6f4167ce9ae72a9691f',
	rawCorpusBytes: 469_075,
	rawCorpusDigest: '7c41bd2f8867abe60335ba5c784c0696652c6c41e5e20c290e5fa5fdc7cd8058',
	rawReportBytes: 1_239_205,
	rawReportDigest: '2a4761f0202054c9b7a99af2ff60816241c9dd51807ffe9bf33bf90bb98c8a2e',
	directBytes: 11_315_904,
	directDigest: '0b241f0fdf592ce9e749f3e10c18d4c84268f068fdb0b1bc4a2d128204283a4e',
	thinkBytes: 11_315_904,
	thinkDigest: 'f7ef318d4612968ea8d3fe4518b41ea8889ff34cbc92dd039abbf78c98ea82a4',
	shuffledThinkBytes: 11_315_904,
	shuffledThinkDigest: '6994881d4edeb492a874c2f1ad61268242f52fc5df3263e3a20d7cf6807f8737',
	explicitBytes: 11_315_904,
	explicitDigest: 'f596e430cef08de751d31668691b1e72b9caef27a59872bc665d586138b0b2bc',
})

/** Records the four independent falsification caveats preserved alongside the GO verdict. */
export const EXTRACTION_AUDIT_CAVEATS: readonly string[] = Object.freeze([
	'Residual lexical and template asymmetry in implicit and decoy passages (prompt-injected time/source tags, inverted benign-cue placement, and absent distractor-free normal rows) allows a bag-of-words classifier to separate isAbstain at 97.22% seen / 100.00% unseen; queued for symmetric-template study v3.',
	'Direct adapter outperformed think adapter on single-passage extraction (seen 0.9815 vs 0.9537; unseen 0.9861 vs 0.9722), and direct-then-think escalation improved 0 of 180 items while regressing 2; base-then-think improved 37 items.',
	'Paraphrase generation introduced 1 polarity inversion on eval-seen-loan-adversarial-cue-norm-5 and 1 dropped source label on eval-unseen-shipment-cue-free-abst-1; queued for stricter paraphrase rules in v3.',
	'Scoring counts schema rejections toward conflict catch (0 impact on directAdapter 89/89 or thinkAdapter 88/88, but 54/63 on baseDirect and 20/20 on baseThink); shuffledThink omitted per-step timing (null, 417,393 ms total) while directAdapter (338,626 ms, 2085.227 ms/step) and thinkAdapter (411,582 ms, 2534.601 ms/step) recorded full timings; raw archive metadata cited reason@0.0.27 vs installed 0.0.26.',
])

/** Lists split-disjoint five-word benign phrases injected into `decoy` normal passages. */
export const EXTRACTION_DECOY_NORMAL_PHRASES: Readonly<
	Record<'train' | 'seen' | 'unseen', readonly string[]>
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
	seen: Object.freeze([
		'both inspector and clerk approved',
		'both manifest and bulletin synced',
		'both schedule and notice aligned',
		'both counter and archive verified',
		'both slip and ledger validated',
		'both sheet and briefing finalized',
	]),
	unseen: Object.freeze([
		'both dispatch and harbor certified',
		'both terminal and customs endorsed',
		'both checkpoint and control passed',
		'both portal and stamp confirmed',
		'both surveyor and officer cleared',
		'both voucher and file accepted',
	]),
})

/** Bounds the optional leading `Check:` line span before enforcing JSON schema masking. */
export const EXTRACTION_TYPED_SPAN_LIMIT = 40

/** Bounds per-provider and per-tokenizer cached schema mask entries. */
export const EXTRACTION_MASK_CACHE_LIMIT = 64

/** Lists canonical lowercase words recognized as `true` for boolean document bindings. */
export const EXTRACTION_BOOL_TRUE_WORDS: readonly string[] = Object.freeze([
	'true',
	'yes',
	'confirmed',
	'present',
])

/** Lists canonical lowercase words recognized as `false` for boolean document bindings. */
export const EXTRACTION_BOOL_FALSE_WORDS: readonly string[] = Object.freeze([
	'false',
	'no',
	'absent',
	'none',
	'negated',
])

/** Matches generic ASCII wrappers, arbitrary operator punctuation, and prose verbs after a schema key. */
export const EXTRACTION_GENERIC_KEY_SEPARATOR_PATTERN =
	'^(?:[\\]\\}>)"\'*~^!%$@?#`:;/\\\\|&+]+|==|--|\\+\\+|<<|>>|\\|\\|)?\\s*(?:[!#$%&*+,/:;<=>?@^|~(\\t-]+\\s+|(?:-*[!#$%&*+,/:;<=>?@^|~(\\t]+)(?=[-+\\dA-Za-z."\'`(\\[]|\\s)|\\s+(?:was\\s+(?:recorded|reported|noted|logged)\\s+at|is\\s+(?:set\\s+to|recorded\\s+at)|showed|reads|read|equals|is|as)\\s+)\\s*["\'`(\\[]*'
