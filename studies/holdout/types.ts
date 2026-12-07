import type { Digest } from '@orkestrel/infer'
import type { Glossary } from '@orkestrel/interpret'
import type { LogicalDefinition } from '@orkestrel/reason'
import type { RowProvenance } from '@orkestrel/train'
import type {
	StudyRecordLabel,
	StudyRecordSplit,
	StudyRecordTask,
	StudySealFile,
} from '../records/types.ts'

/** Names one of the two Track B disjoint holdout study domains. */
export type StudyHoldoutDomain = 'audit' | 'freight'

/** Carries one holdout domain's logical definition, glossary, split assignment, and subject quota. */
export interface StudyHoldoutDomainSpec {
	/** Holds the holdout domain identifier. */
	readonly domain: StudyHoldoutDomain
	/** Holds the split assignment (`test` or `keep`). */
	readonly split: Exclude<StudyRecordSplit, 'train'>
	/** Holds the number of distinct subjects generated for this domain. */
	readonly subjects: number
	/** Holds the `@orkestrel/reason` logical definition for this domain. */
	readonly definition: LogicalDefinition
	/** Holds the `@orkestrel/interpret` glossary covering every field and unit of the definition. */
	readonly glossary: Glossary
}

/** Carries one sealed Track B holdout JSONL row produced from a domain subject. */
export interface StudyHoldoutRow {
	/** Holds the unique deterministic row identifier. */
	readonly id: string
	/** Holds the split (`test` or `keep`). */
	readonly split: Exclude<StudyRecordSplit, 'train'>
	/** Holds the source holdout domain (`audit` or `freight`). */
	readonly domain: StudyHoldoutDomain
	/** Holds the supervised task (`verdict` or `reword`). */
	readonly task: StudyRecordTask
	/** Holds the subject-level group identifier shared across tasks for fold isolation. */
	readonly group: string
	/** Holds the prompt text supplied to the model. */
	readonly prompt: string
	/** Holds the state text passed to head training and fold verification. */
	readonly state: string
	/** Holds the expected target output text (`met`/`unmet` for verdict, canonical line for reword). */
	readonly expected: string
	/** Holds the stratification label (`met` or `unmet`). */
	readonly label: StudyRecordLabel
	/** Holds the verified local provenance record. */
	readonly provenance: RowProvenance
}

/** Carries the row and group inventory of one sealed holdout domain. */
export interface StudyHoldoutDomainCount {
	/** Holds the split assignment for this holdout domain. */
	readonly split: Exclude<StudyRecordSplit, 'train'>
	/** Holds the total number of rows across both tasks (`verdict` and `reword`). */
	readonly total: number
	/** Holds the number of verdict rows. */
	readonly verdict: number
	/** Holds the number of reword rows. */
	readonly reword: number
	/** Holds the number of rows labelled `met`. */
	readonly met: number
	/** Holds the number of rows labelled `unmet`. */
	readonly unmet: number
	/** Holds the number of distinct subject groups. */
	readonly groups: number
}

/** Carries the serialized `seal.json` manifest binding Track B holdout JSONL files to seed and counts. */
export interface StudyHoldoutSealManifest {
	/** Holds the schema version (`1`). */
	readonly version: 1
	/** Holds the deterministic PRNG seed recorded at generation time. */
	readonly seed: number
	/** Holds the ISO date stamped on provenance and manifest records. */
	readonly date: string
	/** Holds the local generator identifier. */
	readonly generator: string
	/** Holds the holdout domain membership partitioned by split (`test` and `keep`). */
	readonly domains: {
		/** Holds the unseen held-out test domains. */
		readonly test: readonly StudyHoldoutDomain[]
		/** Holds the regression keep domains. */
		readonly keep: readonly StudyHoldoutDomain[]
	}
	/** Holds the supervised tasks emitted for every subject. */
	readonly tasks: readonly StudyRecordTask[]
	/** Holds aggregate row counts (`320` keep verdicts, `640` keep total, `80` unseen, `720` total) and per-domain counts. */
	readonly counts: {
		/** Holds total holdout rows across all domains (`720`). */
		readonly total: number
		/** Holds holdout keep-split verdict rows (`320`). */
		readonly verdicts: number
		/** Holds holdout keep-split rows across both tasks (`640`). */
		readonly keep: number
		/** Holds holdout unseen test-split rows (`80`). */
		readonly unseen: number
		/** Holds per-domain row counts. */
		readonly domains: Readonly<Record<StudyHoldoutDomain, StudyHoldoutDomainCount>>
	}
	/** Holds per-file byte counts, line counts, and SHA-256 digests. */
	readonly files: Readonly<Record<string, StudySealFile>>
	/** Holds the canonical SHA-256 digest over the sorted `<file>:<sha256>` entries. */
	readonly digest: Digest
}

/** Carries the complete in-memory generated Track B holdout bundle before or after disk sealing. */
export interface StudyHoldoutBundle {
	/** Holds rows indexed by holdout domain. */
	readonly rows: Readonly<Record<StudyHoldoutDomain, readonly StudyHoldoutRow[]>>
	/** Holds exact JSONL text indexed by filename. */
	readonly files: Readonly<Record<string, string>>
	/** Holds the sealed `seal.json` manifest matching `files`. */
	readonly seal: StudyHoldoutSealManifest
}
