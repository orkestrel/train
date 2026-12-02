import type { LogicalDefinition } from '@orkestrel/reason'
import type { Glossary } from '@orkestrel/interpret'
import type { Digest } from '@orkestrel/infer'
import type { RowProvenance } from '@orkestrel/train'

/** Names the split a study domain belongs to: training, held-out test, or regression keep. */
export type StudyRecordSplit = 'train' | 'test' | 'keep'

/** Names one of the five sealed study domains. */
export type StudyRecordDomain = 'berth' | 'loan' | 'lease' | 'shipment' | 'permit'

/** Names one of the two supervised study tasks generated from every subject. */
export type StudyRecordTask = 'verdict' | 'reword'

/** Names one of the two logical verdict labels emitted by `@orkestrel/reason`. */
export type StudyRecordLabel = 'met' | 'unmet'

/** Names one of the four fixed base-capability prompt categories. */
export type StudyPromptCategory = 'arithmetic' | 'geography' | 'logic' | 'sequence'

/** Names one of the two quantized base models measured for untrained headroom. */
export type StudyHeadroomModel = 'smollm2:135m-instruct-q8_0' | 'qwen3.5:0.8b'

/** Carries one domain's logical definition, glossary, split assignment, and subject quota. */
export interface StudyDomainSpec {
	/** Holds the domain identifier. */
	readonly domain: StudyRecordDomain
	/** Holds the split assignment (`train`, `test`, or `keep`). */
	readonly split: StudyRecordSplit
	/** Holds the number of distinct subjects generated for this domain. */
	readonly subjects: number
	/** Holds the `@orkestrel/reason` logical definition for this domain. */
	readonly definition: LogicalDefinition
	/** Holds the `@orkestrel/interpret` glossary covering every field and unit of the definition. */
	readonly glossary: Glossary
}

/** Carries one sealed JSONL training or evaluation row produced from a domain subject. */
export interface StudyRecordRow {
	/** Holds the unique deterministic row identifier. */
	readonly id: string
	/** Holds the split (`train`, `test`, or `keep`). */
	readonly split: StudyRecordSplit
	/** Holds the source domain (`berth`, `loan`, `lease`, `shipment`, or `permit`). */
	readonly domain: StudyRecordDomain
	/** Holds the task (`verdict` or `reword`). */
	readonly task: StudyRecordTask
	/** Holds the subject-level group identifier shared across tasks for fold isolation. */
	readonly group: string
	/** Holds the prompt text supplied to the model. */
	readonly prompt: string
	/** Holds the state text passed to `@orkestrel/train` head training and fold checks. */
	readonly state: string
	/** Holds the expected target output text (`met`/`unmet` for verdict, canonical line for reword). */
	readonly expected: string
	/** Holds the stratification label (`met` or `unmet`). */
	readonly label: StudyRecordLabel
	/** Holds the verified local provenance record. */
	readonly provenance: RowProvenance
}

/** Carries one fixed base-capability prompt specification for continuation logprob tracking. */
export interface StudyPromptSpec {
	/** Holds the unique deterministic prompt identifier. */
	readonly id: string
	/** Holds the base-capability category. */
	readonly category: StudyPromptCategory
	/** Holds the subject-level group identifier. */
	readonly group: string
	/** Holds the prompt prefix evaluated on the base model. */
	readonly prompt: string
	/** Holds the expected continuation string whose token logprobs are measured. */
	readonly target: string
	/** Holds the verified local provenance record. */
	readonly provenance: RowProvenance
}

/** Carries the byte length, line count, and SHA-256 digest of one sealed JSONL file. */
export interface StudySealFile {
	/** Holds the exact UTF-8 byte count of the file. */
	readonly bytes: number
	/** Holds the number of JSONL lines in the file. */
	readonly lines: number
	/** Holds the lowercase 64-character SHA-256 digest of the file bytes. */
	readonly sha256: Digest
}

/** Carries the row and group inventory of one sealed domain. */
export interface StudyDomainCount {
	/** Holds the split assignment for this domain. */
	readonly split: StudyRecordSplit
	/** Holds the total number of rows across both tasks. */
	readonly total: number
	/** Holds the number of verdict-determination rows. */
	readonly verdict: number
	/** Holds the number of faithful-rewording rows. */
	readonly reword: number
	/** Holds the number of rows labelled `met`. */
	readonly met: number
	/** Holds the number of rows labelled `unmet`. */
	readonly unmet: number
	/** Holds the number of distinct subject groups. */
	readonly groups: number
}

/** Carries the sealed dataset manifest written to `studies/records/seal.json` before inference. */
export interface StudySealManifest {
	/** Holds the seal manifest schema version. */
	readonly version: 1
	/** Holds the integer seed passed to `seededRandom`. */
	readonly seed: number
	/** Holds the recording date in `YYYY-MM-DD` format. */
	readonly date: string
	/** Holds the deterministic generator identifier. */
	readonly generator: string
	/** Holds the domain lists partitioned by split. */
	readonly domains: {
		readonly train: readonly StudyRecordDomain[]
		readonly test: readonly StudyRecordDomain[]
		readonly keep: readonly StudyRecordDomain[]
	}
	/** Holds the covered task names. */
	readonly tasks: readonly StudyRecordTask[]
	/** Holds the row, task, label, and group counts across domains and base prompts. */
	readonly counts: {
		readonly totalRows: number
		readonly prompts: number
		readonly domains: Readonly<Record<StudyRecordDomain, StudyDomainCount>>
	}
	/** Holds the SHA-256 digest and byte/line counts of every sealed JSONL file. */
	readonly files: Readonly<Record<string, StudySealFile>>
	/** Holds the overall SHA-256 digest binding every sealed file name and SHA-256 together. */
	readonly digest: Digest
}

/** Carries one generated in-memory dataset bundle alongside its computed seal manifest. */
export interface StudyGeneratedBundle {
	/** Holds the generated domain rows keyed by domain name. */
	readonly rowsByDomain: Readonly<Record<StudyRecordDomain, readonly StudyRecordRow[]>>
	/** Holds the generated fixed base-capability prompts. */
	readonly prompts: readonly StudyPromptSpec[]
	/** Holds the exact UTF-8 JSONL text keyed by filename (LF-terminated). */
	readonly jsonlByFile: Readonly<Record<string, string>>
	/** Holds the computed seal manifest matching `jsonlByFile`. */
	readonly seal: StudySealManifest
}

/** Carries one strict greedy verdict evaluation record in `headroom.json`. */
export interface StudyVerdictSample {
	/** Holds the sealed row identifier. */
	readonly id: string
	/** Holds the domain name. */
	readonly domain: StudyRecordDomain
	/** Holds the split name. */
	readonly split: StudyRecordSplit
	/** Holds the expected verdict label (`met` or `unmet`). */
	readonly expected: StudyRecordLabel
	/** Holds the raw strict greedy text decoded from generated tokens. */
	readonly output: string
	/** Holds the parsed verdict token (`met` or `unmet`), or `null` when unparseable. */
	readonly parsed: StudyRecordLabel | null
	/** Holds whether `parsed` equals `expected`. */
	readonly correct: boolean
}

/** Carries one strict greedy faithful-rewording evaluation record in `headroom.json`. */
export interface StudyRewordSample {
	/** Holds the sealed row identifier. */
	readonly id: string
	/** Holds the domain name. */
	readonly domain: StudyRecordDomain
	/** Holds the split name. */
	readonly split: StudyRecordSplit
	/** Holds the expected verdict polarity (`met` or `unmet`). */
	readonly label: StudyRecordLabel
	/** Holds the canonical single-line summary expected from `@orkestrel/interpret`. */
	readonly expected: string
	/** Holds the raw strict greedy text decoded from generated tokens. */
	readonly output: string
	/** Holds whether the trimmed output matches `expected` verbatim. */
	readonly exact: boolean
	/** Holds the case-insensitive word-set F1 overlap rounded to 6 decimal places. */
	readonly overlap: number
	/** Holds whether the output states the expected verdict polarity (`holds` vs `does not hold`). */
	readonly verdictPreserved: boolean
}

/** Carries one base-capability prompt logprob measurement in `headroom.json`. */
export interface StudyPromptSample {
	/** Holds the sealed prompt identifier. */
	readonly id: string
	/** Holds the base-capability category. */
	readonly category: StudyPromptCategory
	/** Holds the exact continuation token count evaluated under the model's tokenizer. */
	readonly targetTokens: number
	/** Holds the sum of natural log-probabilities across `targetTokens`, rounded to 6 decimals. */
	readonly sumLogprob: number
	/** Holds the mean per-token natural log-probability across `targetTokens`, rounded to 6 decimals. */
	readonly meanLogprob: number
	/** Holds the greedy argmax token id at the prompt boundary. */
	readonly topTokenId: number
	/** Holds the decoded text of `topTokenId`. */
	readonly topTokenText: string
	/** Holds whether `topTokenId` equals the first token id of the expected target continuation. */
	readonly firstTargetMatch: boolean
}

/** Carries domain-level or split-level accuracy summary counts. */
export interface StudyAccuracyBucket {
	/** Holds the number of evaluated samples in this bucket. */
	readonly count: number
	/** Holds the number of exact-match correct samples in this bucket. */
	readonly correct: number
	/** Holds the accuracy (`correct / count`) rounded to 6 decimal places. */
	readonly accuracy: number
}

/** Carries one base model's complete untrained strict greedy headroom report. */
export interface StudyModelHeadroom {
	/** Holds the model name (`smollm2:135m-instruct-q8_0` or `qwen3.5:0.8b`). */
	readonly model: StudyHeadroomModel
	/** Holds the quantization tag (`q8_0`). */
	readonly quantization: 'q8_0'
	/** Holds the SHA-256 digest of the GGUF base file measured. */
	readonly backboneDigest: Digest
	/** Holds the strict greedy verdict-determination measurements. */
	readonly verdict: {
		readonly sampleCount: number
		readonly maxTokens: number
		readonly exactMatch: number
		readonly accuracy: number
		readonly parseable: number
		readonly parseableRate: number
		readonly byDomain: Readonly<Record<StudyRecordDomain, StudyAccuracyBucket>>
		readonly bySplit: Readonly<Record<StudyRecordSplit, StudyAccuracyBucket>>
		readonly samples: readonly StudyVerdictSample[]
	}
	/** Holds the strict greedy faithful-rewording measurements. */
	readonly reword: {
		readonly sampleCount: number
		readonly maxTokens: number
		readonly exactMatch: number
		readonly accuracy: number
		readonly meanTokenOverlap: number
		readonly verdictPreserved: number
		readonly verdictPreservedRate: number
		readonly samples: readonly StudyRewordSample[]
	}
	/** Holds the fixed base-capability prompt continuation logprob measurements. */
	readonly prompts: {
		readonly sampleCount: number
		readonly meanSumLogprob: number
		readonly meanTokenLogprob: number
		readonly exactNextTokenMatch: number
		readonly exactNextTokenRate: number
		readonly samples: readonly StudyPromptSample[]
	}
}

/** Carries the complete untrained headroom report written to `studies/records/headroom.json`. */
export interface StudyHeadroomReport {
	/** Holds the headroom report schema version. */
	readonly version: 1
	/** Holds the `seal.json` overall digest this headroom reading is bound to. */
	readonly seal: Digest
	/** Holds the recording date in `YYYY-MM-DD` format. */
	readonly date: string
	/** Holds whether strict deterministic CPU arithmetic was enabled (`true`). */
	readonly strict: true
	/** Holds the deterministic evaluation slice sizes per domain and overall. */
	readonly slice: {
		readonly verdictPerDomain: number
		readonly rewordPerDomain: number
		readonly promptsTotal: number
	}
	/** Holds the untrained baseline measurements keyed by model identifier. */
	readonly models: Readonly<Record<StudyHeadroomModel, StudyModelHeadroom>>
}
