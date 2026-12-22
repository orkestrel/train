import type {
	DECONTAM_BUCKETS,
	DECONTAM_CATEGORIES,
	DECONTAM_PLANTS,
	DECONTAM_PROVENANCES,
} from './constants.ts'

/** Names a `v7` bucket the canary samples. */
export type DecontamBucket = (typeof DECONTAM_BUCKETS)[number]

/** Names the rule category a dropped row reports. It never names the matched holdout row. */
export type DecontamCategory = (typeof DECONTAM_CATEGORIES)[number]

/** Names a planted copy the canary must catch. */
export type DecontamPlant = (typeof DECONTAM_PLANTS)[number]

/** Names where clean canary rows came from. */
export type DecontamProvenance = (typeof DECONTAM_PROVENANCES)[number]

/** Describes a schema whose keys and literals are removed before any comparison. */
export interface DecontamSchema {
	readonly id: string
	readonly keys: readonly string[]
	readonly literals: Readonly<Record<string, readonly string[]>>
}

/** Holds one training or holdout row. A `B3` row holds code. */
export interface DecontamRow {
	readonly id: string
	readonly bucket: DecontamBucket
	readonly prompt: string
	readonly completion: string
}

/** Holds the comparison forms of one row field, with the schema envelope removed. */
export interface DecontamField {
	readonly text: string
	readonly words: readonly string[]
	readonly lexemes: readonly string[]
	readonly symbols: readonly string[]
	readonly tables: ReadonlyArray<readonly string[]>
}

/** Locates one JSON envelope inside a text. `end` is exclusive. */
export interface DecontamSpan {
	readonly start: number
	readonly end: number
}

/** Holds the comparison forms of one row. `full` keeps the schema envelope. */
export interface DecontamView {
	readonly code: boolean
	readonly full: string
	readonly words: readonly string[]
	readonly lexemes: readonly string[]
	readonly prompt: DecontamField
	readonly completion: DecontamField
}

/**
 * Holds keyed digests of the holdout rows, and none of their text.
 *
 * @remarks
 * `grams` maps an 8-gram digest to the ordinals of the holdout rows that contain it, and `sizes`
 * holds the distinct 8-grams of each ordinal.
 */
export interface DecontamIndex {
	readonly key: Uint8Array
	readonly stripped: boolean
	readonly exact: ReadonlySet<string>
	readonly runs: ReadonlySet<string>
	readonly answers: ReadonlySet<string>
	readonly grams: ReadonlyMap<string, readonly number[]>
	readonly sizes: readonly number[]
	readonly fingerprints: ReadonlySet<string>
	readonly structures: ReadonlySet<string>
	readonly symbols: ReadonlySet<string>
	readonly tables: ReadonlySet<string>
}

/** Pairs a digest with the ordinal of the holdout row it came from. */
export interface DecontamGram {
	readonly digest: string
	readonly ordinal: number
}

/** Reports whether a submitted row is dropped, keyed by its own id. */
export interface DecontamVerdict {
	readonly id: string
	readonly dropped: boolean
	readonly category?: DecontamCategory
}

/** Holds a synthetic row beside the code and the invented identifiers it contains. */
export interface DecontamSample {
	readonly row: DecontamRow
	readonly code: string
	readonly symbols: readonly string[]
}

/** Pairs a planted copy with the way it was changed. */
export interface DecontamPlantedRow {
	readonly plant: DecontamPlant
	readonly row: DecontamRow
}

/** Holds the synthetic holdout rows and the controls planted against them. */
export interface DecontamControls {
	readonly holdouts: readonly DecontamSample[]
	readonly pairs: readonly DecontamRow[]
	readonly planted: readonly DecontamPlantedRow[]
	readonly paraphrases: readonly DecontamRow[]
}

/**
 * Describes one real clean-row source.
 *
 * @remarks
 * `divisor` admits one row in `divisor` by the digest of its text. `group` keeps only rows whose
 * `group` starts with it.
 */
export interface DecontamSource {
	readonly bucket: DecontamBucket
	readonly provenance: DecontamProvenance
	readonly path: string
	readonly group?: string
	readonly divisor: number
}

/** Holds an admitted source row beside the digest that orders it. */
export interface DecontamCandidate {
	readonly digest: string
	readonly row: DecontamRow
}

/** Holds the clean rows drawn for one bucket, and how many of them came from each origin. */
export interface DecontamDraw {
	readonly bucket: DecontamBucket
	readonly rows: readonly DecontamRow[]
	readonly origins: readonly DecontamOrigin[]
}

/** Reports how many canary rows one origin supplied. */
export interface DecontamOrigin {
	readonly bucket: DecontamBucket
	readonly provenance: DecontamProvenance
	readonly path?: string
	readonly rows: number
}

/** Counts dropped rows in a population. */
export interface DecontamTally {
	readonly rows: number
	readonly dropped: number
	readonly categories: Readonly<Record<string, number>>
}

/** Counts normalized texts. `refused` texts still change after the last pass. */
export interface DecontamStability {
	readonly texts: number
	readonly stable: number
	readonly refused: number
}

/** Holds the counts a canary run measures. */
export interface CanaryMeasures {
	readonly clean: Readonly<Record<DecontamBucket, DecontamTally>>
	readonly pairs: DecontamTally
	readonly planted: Readonly<Record<DecontamPlant, DecontamTally>>
	readonly normalizer: DecontamStability
	readonly synthetic: boolean
}

/** Configures how a canary verdict is graded. */
export interface CanaryOptions {
	/** If `true`, clean rows that are synthetic can pass. Default: `false` */
	readonly fallback?: boolean
}

/** Names each condition a canary run must meet. */
export interface CanaryChecks {
	readonly provenance: boolean
	readonly rows: boolean
	readonly clean: boolean
	readonly pairs: boolean
	readonly planted: boolean
	readonly normalizer: boolean
}

/** Holds the rates of a canary run and whether every check passed. */
export interface CanaryVerdict {
	readonly cleanDropRate: number
	readonly envelopeDropRate: number
	readonly plantedCopyCatchRate: number
	readonly idempotenceRate: number
	readonly checks: CanaryChecks
	readonly passed: boolean
}

/** Holds the `v2` guard envelope-marking canary results beside the `v3` report. */
export interface CanaryGuardReport {
	readonly cleanDropRate: number
	readonly envelopeDropRate: number
	readonly plantedCopyCatchRate: number
	readonly checks: {
		readonly clean: boolean
		readonly pairs: boolean
		readonly planted: boolean
	}
	readonly passed: boolean
	readonly clean: CanaryMeasures['clean']
	readonly pairs: DecontamTally
	readonly planted: CanaryMeasures['planted']
}

/** Counts serialized digest entries inside a read-only keyed `v2` sidecar index. */
export interface DecontamSidecarCounts {
	readonly exact: number
	readonly runs: number
	readonly answers: number
	readonly grams: number
	readonly sizes: number
	readonly fingerprints: number
	readonly structures: number
	readonly symbols: number
	readonly tables: number
}

/** Holds a versioned, zero-plaintext keyed `v2` sidecar payload serialized from a stripped index. */
export interface DecontamSidecarPayload {
	readonly schema: string
	readonly generatedAt: string
	readonly sourceV2Digest: string
	readonly stripped: true
	readonly normalizerVersion: string
	readonly envelopeVersion: string
	readonly envelopeDigest: string
	readonly keyCheckHmac: string
	readonly indexDigest: string
	readonly counts: DecontamSidecarCounts
	readonly exact: readonly string[]
	readonly runs: readonly string[]
	readonly answers: readonly string[]
	readonly grams: ReadonlyArray<readonly [string, readonly number[]]>
	readonly sizes: readonly number[]
	readonly fingerprints: readonly string[]
	readonly structures: readonly string[]
	readonly symbols: readonly string[]
	readonly tables: readonly string[]
}

/** Holds the owner-approved keyed `v2` sidecar canary results plus the raw unstripped baseline. */
export interface CanaryV2Report extends CanaryGuardReport {
	readonly mode: 'keyed-sidecar'
	readonly sidecarDigest: string
	readonly directImmutableEnvelopeMarking: CanaryGuardReport
}

/** Holds the inputs of a canary report. */
export interface CanaryInput extends CanaryOptions {
	readonly draws: readonly DecontamDraw[]
	readonly controls: DecontamControls
	readonly key: Uint8Array
	readonly sidecarKey?: Uint8Array
	readonly generatedAt: string
}

/**
 * Describes the `orkestrel.decontam-canary/v1` report. It holds counts, and no row text or row id.
 *
 * @remarks
 * `unstripped` repeats the clean checks with the schema envelope kept, which shows the rows that
 * `P0-1` would drop. `v2` exercises the immutable `v2` envelope-marking path of spec §1.5.
 * `synthetic` is `true` when an invented row fills a clean quota.
 */
export interface CanaryReport extends CanaryVerdict {
	readonly schema: string
	readonly generatedAt: string
	readonly normalizer: DecontamStability & { readonly version: string; readonly passes: number }
	readonly envelope: { readonly version: string; readonly digest: string }
	readonly rules: Readonly<Record<string, number>>
	readonly provenance: readonly DecontamOrigin[]
	readonly synthetic: boolean
	readonly holdouts: number
	readonly clean: CanaryMeasures['clean']
	readonly pairs: DecontamTally
	readonly planted: CanaryMeasures['planted']
	readonly paraphrases: DecontamTally
	readonly unstripped: { readonly clean: DecontamTally; readonly pairs: DecontamTally }
	readonly v2: CanaryV2Report
	readonly unverified: readonly string[]
}
