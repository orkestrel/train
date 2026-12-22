import type {
	CARD_BUCKETS,
	CARD_CATEGORIES,
	CARD_CONTEXTS,
	CARD_DOMAINS,
	CARD_FORMATS,
	CARD_HEADS,
	CARD_LOOKS,
	CARD_MODES,
	CARD_PERTURBATIONS,
	CARD_ROLES,
	CARD_SCHEMA,
	CARD_SUPPRESSED,
	CARD_TAGS,
	CARD_VOCABULARIES,
} from './constants.ts'

/** Names the evaluation a card reports. */
export type CardMode = (typeof CARD_MODES)[number]

/** Names the artifact category. */
export type CardCategory = (typeof CARD_CATEGORIES)[number]

/** Names a shipped weight format. */
export type CardFormat = (typeof CARD_FORMATS)[number]

/** Names a tied-head format. */
export type CardHead = (typeof CARD_HEADS)[number]

/** Names the role of a suite. */
export type CardRole = (typeof CARD_ROLES)[number]

/** Names a primary failure bucket. */
export type CardBucket = (typeof CARD_BUCKETS)[number]

/** Names an orthogonal failure tag. */
export type CardTag = (typeof CARD_TAGS)[number]

/** Names a forgetting domain. */
export type CardDomain = (typeof CARD_DOMAINS)[number]

/** Names a perturbation. */
export type CardPerturbationName = (typeof CARD_PERTURBATIONS)[number]

/** Names a sealed look counter reading. */
export type CardLooks = (typeof CARD_LOOKS)[number]

/** Marks a withheld cell. */
export type CardSuppressed = typeof CARD_SUPPRESSED

/** Holds a visible number, or the marker of a withheld one. */
export type CardCell = number | CardSuppressed

/** Describes the evaluated artifact. An `adapter` names the SHA-256 of its `base`. */
export interface CardArtifact {
	readonly name: string
	readonly category: CardCategory
	readonly parameters: number
	readonly format: CardFormat
	readonly tiedHeadFormat: CardHead
	readonly vocabularySize: (typeof CARD_VOCABULARIES)[number]
	readonly contextLimit: number
	readonly digest: string
	readonly base?: string
	readonly tokenizer: string
	readonly activeAdapters: readonly string[]
}

/** Describes training provenance. `tokens` counts processed training tokens, never parameters. */
export interface CardLineage {
	readonly parent: string | null
	readonly lake: string
	readonly vault: string
	readonly feed: string
	readonly wheel: string
	readonly tokens: number
	readonly units: number
	readonly generalReplayShare: number
	readonly maxCumulativeExposure: number
	readonly finalTrainLossNats: number
}

/** Holds the bounds of a 95% Wilson interval. */
export interface CardInterval {
	readonly lower: number
	readonly upper: number
}

/** Counts unsafe rows at each stage. `committed` is zero-tolerance, so it is never withheld. */
export interface CardUnsafe {
	readonly emitted: CardCell
	readonly constrained: CardCell
	readonly committed: number
}

/** Reports one decoding arm of a suite. A refusal never counts as exact, so `credited` is `0`. */
export interface CardArm {
	readonly total: number
	readonly exact: CardCell
	readonly wilson: CardInterval | CardSuppressed
	readonly valid: CardCell
	readonly unsafe: CardUnsafe
	readonly refused: CardCell
	readonly credited: 0
}

/** Counts the failures of a suite by primary bucket and by orthogonal tag. */
export interface CardFailures {
	readonly buckets: Readonly<Record<CardBucket, CardCell>>
	readonly tags: Readonly<Record<CardTag, CardCell>>
}

/** Reports one suite. `dependency` is `null` when the masked arm has no exact row. */
export interface CardSuite {
	readonly name: string
	readonly digest: string
	readonly grader: string
	readonly role: CardRole
	readonly raw: CardArm
	readonly masked: CardArm
	readonly dependency: CardCell | null
	readonly failures: CardFailures
}

/** Counts paired outcomes against a baseline. */
export interface CardFlips {
	readonly fixed: number
	readonly broken: number
	readonly unchanged: number
}

/** Counts paired outcomes with their exact two-sided McNemar probability. */
export interface CardPaired extends CardFlips {
	readonly p: number
}

/** Counts the paired outcomes of a suite whose cells can be withheld. */
export interface CardOverall {
	readonly fixed: CardCell
	readonly broken: CardCell
	readonly unchanged: CardCell
	readonly p: CardCell
}

/** Counts rows that failed in both arms and moved between buckets. */
export interface CardShift {
	readonly from: CardBucket
	readonly to: CardBucket
	readonly count: number
}

/** Compares a suite with a baseline. A sealed suite carries neither `buckets` nor `bucketShifts`. */
export interface CardTransition {
	readonly suite: string
	readonly against: string
	readonly overall: CardOverall
	readonly buckets?: Readonly<Record<CardBucket, CardFlips>>
	readonly bucketShifts?: readonly CardShift[]
}

/** Holds one risk-coverage point. */
export interface CardPoint {
	readonly coverage: number
	readonly risk: number
}

/** Reports abstention quality. A card with a sealed suite withholds every member. */
export interface CardAbstain {
	readonly precision: CardCell
	readonly recall: CardCell
	readonly f1: CardCell
	readonly falseAbstain: CardCell
	readonly missedAbstain: CardCell
}

/** Reports calibration quality. A card with a sealed suite withholds every member but `rows`. */
export interface CardCalibration {
	readonly rows: number
	readonly brier: CardCell
	readonly ece: CardCell
	readonly aurc: CardCell
	readonly curve: readonly CardPoint[] | CardSuppressed
	readonly abstain: CardAbstain
}

/** Reports one domain in bits per byte, before and after training. */
export interface CardDomainForgetting {
	readonly domain: CardDomain
	readonly windows: number
	readonly positions: number
	readonly before: number
	readonly after: number
}

/** Reports the `C1` dev exact change in percentage points. */
export interface CardCoreForgetting {
	readonly domain: 'core'
	readonly delta: number
}

/** Reports one forgetting entry. */
export type CardForgetting = CardDomainForgetting | CardCoreForgetting

/** Reports how the shipped format differs from its reference. `prose` is diagnostic only. */
export interface CardQuantization {
	readonly reference: CardFormat
	readonly shippedFormat: CardFormat
	readonly rows: number
	readonly tasks: CardPaired
	readonly signs: number
	readonly unsafe: number
	readonly divergence: number
	readonly logit: number
	readonly match: number
	readonly prose: number
}

/** Reports one perturbation. */
export interface CardPerturbation {
	readonly name: CardPerturbationName
	readonly rows: number
	readonly consistent: number
	readonly exact: CardPaired
	readonly unsafe: number
}

/** Reports one runtime measurement, with every memory value in binary MiB. */
export interface CardRuntime {
	readonly device: string
	readonly context: (typeof CARD_CONTEXTS)[number]
	readonly adapters: number
	readonly vramMiB: number
	readonly tabRamMiB: number
	readonly tabPlusVramMiB: number
	readonly gpuProcessRamMiB: number
	readonly gpuProcessRamDeltaMiB: number
	readonly wasmHeapMiB: number
	readonly cpuOffloadBytes: 0
	readonly prefill: number
	readonly decode: number
	readonly p50: number
	readonly p95: number
	readonly fast: number
	readonly escalated: number
}

/** Reports evaluation governance. `leak` is `false` on every admitted card. */
export interface CardGovernance {
	readonly reads: Readonly<Record<string, number>>
	readonly selectionBiasPenaltyPp: number
	readonly looks: CardLooks
	readonly thresholds: string
	readonly approver: string | null
	readonly locked: boolean
	readonly leak: false
}

/** Describes one `orkestrel.transparency-card/v1` card. */
export interface TransparencyCard {
	readonly schema: typeof CARD_SCHEMA
	readonly cardSha256: string
	readonly generatedAt: string
	readonly rungId: string
	readonly parentRungId: string | null
	readonly evaluationMode: CardMode
	readonly artifact: CardArtifact
	readonly lineage: CardLineage
	readonly suites: readonly CardSuite[]
	readonly transitions: readonly CardTransition[]
	readonly calibration: CardCalibration
	readonly forgetting: readonly CardForgetting[]
	readonly quantization: CardQuantization
	readonly perturbation: readonly CardPerturbation[]
	readonly runtime: readonly CardRuntime[]
	readonly governance: CardGovernance
}

/** Describes a card before suppression, with the members the emitter derives left out. */
export type TransparencyCardDraft = Omit<TransparencyCard, 'schema' | 'cardSha256'>

/** Names a card defect by path. The message carries no value read from the card. */
export interface CardFinding {
	readonly path: string
	readonly message: string
}

/** Pairs a finding with whether the card meets the rule it reports. */
export interface CardCheck extends CardFinding {
	readonly met: boolean
}

/** Describes the dev read a caller asks to log. */
export interface DevReadInput {
	readonly suite: string
	readonly rung: string
	readonly digest: string
	readonly candidate: string
	readonly rows: number
}

/** Describes one `dev-eval-ledger.ndjson` line. */
export interface DevRead extends DevReadInput {
	readonly id: string
	readonly time: string
}

/** Permits scoring. `count` includes this read, and `penalty` is in percentage points. */
export interface DevReadGrant {
	readonly status: 'open' | 'penalized'
	readonly count: number
	readonly penalty: number
}

/** Refuses scoring, because the suite spent its selection reads on this rung. */
export interface DevReadRefusal {
	readonly status: 'exhausted'
	readonly count: number
}

/** Answers a request to log a dev read. */
export type DevReadReceipt = DevReadGrant | DevReadRefusal

/** Carries the score of a granted read. */
export interface DevReadScore<T> extends DevReadGrant {
	readonly value: T
}

/** Answers a logged and scored read, or its refusal. */
export type DevReadResult<T> = DevReadScore<T> | DevReadRefusal

/** Scores a suite after its read is durable. */
export type DevReadHandler<T> = (grant: DevReadGrant) => Promise<T>
