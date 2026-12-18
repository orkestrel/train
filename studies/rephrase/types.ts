import type { Subject } from '@orkestrel/reason'
import type {
	ExtractionConclusion,
	ExtractionCueKind,
	ExtractionDomain,
} from '../extraction/index.ts'
import type { REPHRASE_RECORD_ORIGINS, REPHRASE_TASK_KINDS } from './constants.ts'

/** Names one supported supervised task family inside the curated prompt-rephrase lake. */
export type RephraseTaskKind = (typeof REPHRASE_TASK_KINDS)[number]

/** Names one allowed provenance origin on a prompt-rephrase seed or child record. */
export type RephraseRecordOrigin = (typeof REPHRASE_RECORD_ORIGINS)[number]

/** Names a deterministic verification failure raised when qualifying a paraphrased prompt. */
export type RephraseFaultCode =
	| 'self_poisoning_parent'
	| 'completion_mutated'
	| 'header_mutated'
	| 'table_mutated'
	| 'cue_line_mutated'
	| 'cue_boundary_changed'
	| 'extraction_candidate_invalid'
	| 'word_number_multiset_mismatch'
	| 'conflict_pair_mismatch'
	| 'binding_integrity_mismatch'
	| 'typed_gate_refused'
	| 'reason_conclusion_mismatch'
	| 'finqa_question_numbers_mismatch'
	| 'finqa_direction_polarity_changed'
	| 'finqa_source_only_failed'
	| 'hosted_marker'
	| 'near_duplicate'
	| 'dev_overlap'
	| 'fanout_exceeded'
	| 'length_out_of_bounds'

/** Holds the immutable human or symbolic seed record used to qualify one rephrase family. */
export interface RephraseParentSeed {
	/** Holds the unique seed record identifier. */
	readonly id: string
	/** Names the origin of the parent seed (`'human'` or `'symbolic'`; `'model'` is refused). */
	readonly origin: RephraseRecordOrigin
	/** Selects which task-specific deterministic qualification rules apply. */
	readonly task: RephraseTaskKind
	/** Identifies the shared split cluster or ticker group pinning parent and children together. */
	readonly group: string
	/** Holds the original unmodified parent prompt. */
	readonly prompt: string
	/** Holds the canonical gold completion copied byte-for-byte to qualified children. */
	readonly completion: string
	/** Carries optional external conflicting cues excluded from the primary source body. */
	readonly notes?: readonly string[]
	/** Pins canonical caller source text when segmenting FinQA evidence. */
	readonly explicitSourceText?: string
	/** Supplies the closed 5-domain identifier when `task === 'extraction-closed'`. */
	readonly domain?: ExtractionDomain
	/** Supplies the cue regime when `task === 'extraction-closed'`. */
	readonly cue?: ExtractionCueKind
	/** Supplies canonical extraction slot values for `@orkestrel/reason` conclusion parity. */
	readonly subject?: Subject
	/** Marks whether the parent example expects an abstention (`true`) or commit (`false`). */
	readonly isAbstain?: boolean
	/** Holds the superseded distractor numeric figure when present in closed extraction. */
	readonly distractorValue?: number
	/** Holds the conflicted numeric field name when `isAbstain === true` in closed extraction. */
	readonly conflictField?: string
	/** Holds the unresolved `[subjectValue, secondReading]` conflict pair when `isAbstain === true`. */
	readonly conflictPair?: readonly [number, number]
	/** Holds the `@orkestrel/reason` expected conclusion for closed extraction parity. */
	readonly expectedConclusion?: ExtractionConclusion
}

/** Supplies one candidate model-generated prompt rephrase and its audit context. */
export interface RephraseCandidateInput {
	/** Supplies the immutable parent seed record. */
	readonly parent: RephraseParentSeed
	/** Holds the candidate paraphrased prompt string. */
	readonly candidatePrompt: string
	/** Holds the candidate completion string (must match `parent.completion` byte-for-byte). */
	readonly candidateCompletion: string
	/** Names the un-adapted teacher generator (`teacher:<model>@<digest>`). */
	readonly generator: string
	/** Holds the ISO date string (`YYYY-MM-DD`). */
	readonly date: string
	/** Lists prompts of already admitted sibling children for this `parent.id`. */
	readonly acceptedSiblings?: readonly string[]
	/** Lists held dev/eval prompt texts checked against 8-gram and 13-gram overlap. */
	readonly blockedDevTexts?: readonly string[]
}

/** Reports deterministic qualification outcomes, faults, and lexical similarity for one candidate. */
export interface RephraseVerificationResult {
	/** Indicates whether every hard structural, semantic, and isolation gate passed. */
	readonly ok: boolean
	/** Lists canonical failure codes when `ok === false`. */
	readonly faults: readonly RephraseFaultCode[]
	/** Lists machine-readable details explaining each rejected invariant. */
	readonly details: readonly string[]
	/** Holds maximum n-gram Jaccard similarity observed against the parent and accepted siblings. */
	readonly similarity: number
}

/** Separates immutable table/cue lines from paraphrasable FinQA question and prose lines. */
export interface RephraseFinQAStructure {
	/** Holds pipe-delimited tabular lines locked byte-for-byte. */
	readonly tableLines: readonly string[]
	/** Holds external conflicting cue lines locked byte-for-byte. */
	readonly cueLines: readonly string[]
	/** Holds question lines (`Q:` / `Question:`) verified for numeric and direction parity. */
	readonly questionLines: readonly string[]
	/** Holds surrounding non-table, non-cue narrative lines. */
	readonly proseLines: readonly string[]
}

/** Summarizes automated mutant rejection checks across admitted prompt-rephrase candidates. */
export interface RephraseMutantAuditReport {
	/** Counts deterministic single-defect mutants evaluated. */
	readonly tested: number
	/** Counts mutants rejected by `verifyRephraseCandidate`. */
	readonly rejected: number
	/** Indicates whether every injected mutant was rejected (`escapedIds.length === 0`). */
	readonly passed: boolean
	/** Lists identifiers of any mutants that unexpectedly escaped verification. */
	readonly escapedIds: readonly string[]
}

/** Summarizes yield, fault distribution, and feed-share bounds for a rephrase curation batch. */
export interface RephraseBatchSummary {
	/** Counts evaluated candidate records. */
	readonly totalCandidates: number
	/** Counts admitted candidate records. */
	readonly admitted: number
	/** Counts rejected candidate records. */
	readonly rejected: number
	/** Holds admission yield (`admitted / totalCandidates`). */
	readonly yieldRate: number
	/** Tallies occurrence counts per `RephraseFaultCode`. */
	readonly faultCounts: Readonly<Record<string, number>>
	/** Holds model-origin fraction (`admitted / (canonicalCount + admitted)`). */
	readonly modelShare: number
	/** Indicates whether `modelShare` satisfies the `REPHRASE_MAX_MODEL_FEED_SHARE` ceiling. */
	readonly modelShareCapOk: boolean
}
