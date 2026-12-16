import type { Digest } from '@orkestrel/infer'
import type { CorpusOverlap, FinetunerRowEvent, OverlapWitness } from '@orkestrel/train'
import type {
	FOUNDRY_CAUSES,
	FOUNDRY_DIAGNOSTIC_BUCKETS,
	FOUNDRY_ERROR_CODES,
	FOUNDRY_FORMATS,
	FOUNDRY_HYGIENE,
	FOUNDRY_OPERATIONS,
	FOUNDRY_ORIGINS,
	FOUNDRY_REVOCATIONS,
	FOUNDRY_SCOPES,
	FOUNDRY_TIERS,
	FOUNDRY_TRACKS,
} from './constants.ts'

/** Configures optional version and digest metadata for a Foundry quality scorer. */
export interface FoundryScorerOptions {
	readonly version?: string
	readonly config?: Digest
}

/** Pairs a Foundry hygiene defect dimension with the pattern that locates spans in text. */
export interface FoundryHygieneRule {
	readonly code: FoundryHygiene
	readonly pattern: RegExp
}

/** Records cached metadata for the latest uploaded Foundry checkpoint. */
export interface FoundryCandidateChunkTotals {
	readonly used: number
	readonly replayUsed: number
}

/** Names one Foundry curation track: symbolic verification or domain language. */
export type FoundryTrack = (typeof FOUNDRY_TRACKS)[number]

/** Names one admission licence scope: sovereign scratch, adapter tuning, or evaluation only. */
export type FoundryScope = (typeof FOUNDRY_SCOPES)[number]

/** Names the provenance origin of a curated training record. */
export type FoundryOrigin = (typeof FOUNDRY_ORIGINS)[number]

/** Names the curation operation that produced a Foundry record. */
export type FoundryOperation = (typeof FOUNDRY_OPERATIONS)[number]

/** Names the structural text shape of a curated record. */
export type FoundryFormat = (typeof FOUNDRY_FORMATS)[number]

/** Names the quality tier assigned after gate admission. */
export type FoundryTier = (typeof FOUNDRY_TIERS)[number]

/** Names one deterministic hygiene finding dimension scanned by Foundry. */
export type FoundryHygiene = (typeof FOUNDRY_HYGIENE)[number]

/** Names one append-only revocation cause recorded on a tombstone. */
export type FoundryRevocation = (typeof FOUNDRY_REVOCATIONS)[number]

/** Names one admission acceptance or refusal reason code. */
export type FoundryCause = (typeof FOUNDRY_CAUSES)[number]

/** Names one structured `FoundryError` failure code. */
export type FoundryErrorCode = (typeof FOUNDRY_ERROR_CODES)[number]

/** Describes the SPDX licence metadata and evidence attached to a source dataset. */
export interface FoundryLicence {
	readonly identifier: string
	readonly evidence: string
	readonly attribution?: string
}

/** Describes one upstream dataset source ingested by Foundry. */
export interface FoundrySource {
	readonly name: string
	readonly locator: string
	readonly digest: Digest
	readonly date: string
	readonly licence: FoundryLicence
}

/** Describes the deterministic or model transform step that produced a record. */
export interface FoundryTransform {
	readonly operation: FoundryOperation
	readonly generator: string
	readonly version: string
	readonly date: string
}

/** Records one immutable, content-addressed Foundry corpus example. */
export interface FoundryRecord {
	readonly id: Digest
	readonly parent?: Digest
	readonly transform: FoundryTransform
	readonly origin: FoundryOrigin
	readonly source: FoundrySource
	readonly format: FoundryFormat
	readonly prompt?: string
	readonly completion: string
	readonly group?: string
}

/** Carries the unhashed payload used to compute a content-addressed `FoundryRecord`. */
export type FoundryRecordInput = Omit<FoundryRecord, 'id'>

/** Locates one scanned hygiene defect span inside a record text. */
export interface FoundryFinding {
	readonly code: string
	readonly span: readonly [start: number, end: number]
}

/** Carries continuous metric readings and defect spans emitted by one scorer. */
export interface FoundryScore {
	readonly metrics: Readonly<Record<string, number>>
	readonly findings: readonly FoundryFinding[]
}

/** Binds one `FoundryScore` observation to its immutable record, scorer config, and date. */
export interface FoundryObservation extends FoundryScore {
	readonly record: Digest
	readonly scorer: string
	readonly version: string
	readonly config: Digest
	readonly date: string
}

/** Computes deterministic or model-based quality metrics over a single `FoundryRecord`. */
export interface FoundryScorerInterface {
	readonly name: string
	readonly version: string
	readonly config: Digest
	score(record: FoundryRecord): FoundryScore | Promise<FoundryScore>
}

/** Records an immutable append-only revocation against a record digest. */
export interface FoundryTombstone {
	readonly record: Digest
	readonly revocation: FoundryRevocation
	readonly evidence: string
	readonly date: string
}

/** Defines one numeric floor or ceiling requirement bound to a named scorer configuration. */
export interface FoundryBar {
	readonly scorer: string
	readonly version: string
	readonly config: Digest
	readonly metric: string
	readonly floor?: number
	readonly ceiling?: number
}

/** Defines one admission tier's eligible origins, quality bars, and target mix bounds. */
export interface FoundryGrade {
	readonly tier: FoundryTier
	readonly origins: readonly FoundryOrigin[]
	readonly bars: readonly FoundryBar[]
	readonly share: readonly [floor: number, ceiling: number]
}

/** Defines the declarative, content-addressed curation policy governing one Foundry run. */
export interface FoundryPolicy {
	readonly name: string
	readonly version: number
	readonly track: FoundryTrack
	readonly scope: FoundryScope
	readonly bars: readonly FoundryBar[]
	readonly grades: readonly FoundryGrade[]
}

/** Bundles lineage ancestors, recorded observations, and active tombstones for admission. */
export interface FoundryEvidence {
	readonly ancestors: readonly FoundryRecord[]
	readonly observations: readonly FoundryObservation[]
	readonly tombstones: readonly FoundryTombstone[]
}

/** Records one structured admission cause alongside the triggering scorer metric value. */
export interface FoundryReason {
	readonly cause: FoundryCause
	readonly scorer?: string
	readonly metric?: string
	readonly value?: number
}

/** Captures the deterministic admission decision (`tier !== undefined` implies admitted) for one record. */
export interface FoundryAdmission {
	readonly record: Digest
	readonly policy: Digest
	readonly tier?: FoundryTier
	readonly reasons: readonly FoundryReason[]
}

/** Represents one admitted record candidate available for chunk assembly. */
export interface FoundryCandidate {
	readonly record: Digest
	readonly tier: FoundryTier
	readonly tokens: number
	readonly group?: string
}

/** Configures deterministic mix-quota assembly for a single training chunk. */
export interface FoundryChunkOptions {
	readonly budget: number
	readonly seed: number
	readonly spent?: readonly Digest[]
	readonly replay?: { readonly records: readonly Digest[]; readonly share: number }
}

/** Records one assembled training chunk, its tier token tally, and distinct group count. */
export interface FoundryChunk {
	readonly digest: Digest
	readonly records: readonly Digest[]
	readonly replay: readonly Digest[]
	readonly tokens: Readonly<Record<FoundryTier, number>>
	readonly groups: number
}

/** Carries the unhashed payload used to compute a content-addressed `FoundryChunk`. */
export type FoundryChunkInput = Omit<FoundryChunk, 'digest'>

/** Records the complete deterministic dataset manifest produced from a policy, tokenizer, and seed. */
export interface FoundryManifest {
	readonly digest: Digest
	readonly policy: Digest
	readonly tokenizer: Digest
	readonly seed: number
	readonly chunks: readonly FoundryChunk[]
	readonly overlaps: readonly CorpusOverlap[]
}

/** Carries the unhashed payload used to compute a content-addressed `FoundryManifest`. */
export type FoundryManifestInput = Omit<FoundryManifest, 'digest'>

/** Summarizes evaluation exactness and unsafe commit share on one pinned suite. */
export interface FoundryEvaluation {
	readonly suite: Digest
	readonly rows: number
	readonly score: number
	readonly unsafe: number
}

/** Records per-chunk causal traceback influence delta and gradient alignment. */
export interface FoundryTrace {
	readonly chunk: Digest
	readonly delta: number
	readonly alignment: number
}

/** Records end-to-end training, evaluation, and causal chunk traceback provenance for one run. */
export interface FoundryReceipt {
	readonly digest: Digest
	readonly manifests: readonly Digest[]
	readonly base: Digest
	readonly parent?: Digest
	readonly checkpoint: Digest
	readonly config: Digest
	readonly seed: number
	readonly dev: FoundryEvaluation
	readonly keep: FoundryEvaluation
	readonly looks: number
	readonly traces: readonly FoundryTrace[]
}

/** Carries the unhashed payload used to compute a content-addressed `FoundryReceipt`. */
export type FoundryReceiptInput = Omit<FoundryReceipt, 'digest'>

/** Configures a structured `FoundryError` with code, optional context, and underlying cause. */
export interface FoundryErrorOptions {
	readonly code: FoundryErrorCode
	readonly context?: Readonly<Record<string, unknown>>
	readonly cause?: unknown
}

/** Configures a `Foundry` controller instance with policy, stamp date, and injected domain scorers. */
export interface FoundryOptions {
	readonly policy: FoundryPolicy
	readonly date: string
	readonly scorers?: readonly FoundryScorerInterface[]
}

/** Exposes the stateful curation store, admission engine, and seeded chunk assembler. */
export interface FoundryInterface {
	readonly policy: FoundryPolicy
	record(id: Digest): FoundryRecord | undefined
	records(): readonly FoundryRecord[]
	add(record: FoundryRecord): Promise<boolean>
	observe(observation: FoundryObservation): boolean
	revoke(tombstone: FoundryTombstone): boolean
	score(id: Digest): Promise<readonly FoundryObservation[]>
	admit(id: Digest): Promise<FoundryAdmission>
	assemble(options: FoundryChunkOptions): Promise<FoundryChunk>
	clear(): void
}

/** Configures contiguous word-window overlap scanning across Foundry records and held splits. */
export interface FoundryOverlapGateOptions {
	readonly windows?: readonly number[]
}

/** Summarizes exact and windowed overlap findings between Foundry records and reference splits. */
export interface FoundryOverlapGateResult {
	readonly overlaps: readonly CorpusOverlap[]
	readonly witnesses: readonly OverlapWitness[]
	readonly clean: boolean
}

/** Records one near-duplicate Foundry record dropped during MinHash deduplication. */
export interface FoundryDedupDrop {
	readonly record: Digest
	readonly duplicateOf: Digest
	readonly similarity: number
}

/** Captures deterministic kept records and near-duplicate drop witnesses from `deduplicateFoundryRecords`. */
export interface FoundryDedupResult {
	readonly kept: readonly FoundryRecord[]
	readonly dropped: readonly FoundryDedupDrop[]
}

/** Names why a candidate paraphrase failed deterministic Foundry semantic-drift checks. */
export type FoundrySemanticDriftReason = 'hygiene' | 'number_multiset' | 'polarity' | 'enum'

/** Captures deterministic hygiene, numeric multiset, and token invariance checks between texts. */
export interface FoundrySemanticDriftResult {
	readonly clean: boolean
	readonly reason?: FoundrySemanticDriftReason
	readonly expectedNumbers: readonly number[]
	readonly actualNumbers: readonly number[]
}

/** Configures chunk-level causal traceback computation over `FinetunerRowEvent` loss streams. */
export interface FoundryTracebackInput {
	readonly events: readonly FinetunerRowEvent[]
	readonly chunks: readonly FoundryChunk[]
	readonly preScore: number
	readonly postScore: number
}

/** Names one Foundry verification gate. */
export type FoundryGateName = 'k1' | 'k2' | 'k3' | 'k4' | 'k6'

/** Summarizes one deterministic off-GPU Foundry verification gate execution, confirming sealed-look ledger integrity. */
export interface FoundryGateReport {
	readonly gate: FoundryGateName
	readonly generatedAt: string
	readonly unchanged: boolean
	readonly passed: boolean
	readonly checks: Readonly<Record<string, boolean>>
	readonly metrics: Readonly<Record<string, unknown>>
}

/** Names one orthogonal diagnostic bucket pairing text hygiene with structural `interpret` coverage. */
export type FoundryDiagnosticBucket = (typeof FOUNDRY_DIAGNOSTIC_BUCKETS)[number]

/**
 * Configures optional version, digest, coverage, and length limit metadata for `InterpretScorer`.
 *
 * @remarks
 * `coverage` sets the minimum declaration-to-eligible-number ratio in `[0, 1]` (default `0.5`);
 * `length` sets the maximum input character length accepted before failing closed (default `32_768`).
 */
export interface FoundryInterpretScorerOptions extends FoundryScorerOptions {
	readonly coverage?: number
	readonly length?: number
}

/** Records non-sealed numeric diagnostic witness metadata emitted for structural or hygiene review. */
export interface FoundryInterpretWitness {
	readonly record: Digest
	readonly bucket: FoundryDiagnosticBucket
	readonly reason: string
	readonly numbers: number
	readonly declarations: number
	readonly coverage: number
	readonly expected: number
	readonly unexplained: number
}
