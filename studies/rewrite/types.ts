import type { Digest } from '@orkestrel/infer'
import type {
	Account,
	AccountDetail,
	Glossary,
	Lexicon,
	NarratorInterface,
	ProseLayout,
	ReadbackResult,
} from '@orkestrel/interpret'
import type {
	CheckState,
	Comparison,
	LogicalDefinition,
	LogicalResult,
	Subject,
} from '@orkestrel/reason'
import type { BootstrapResult, FlipCountResult, FlipWager } from '@orkestrel/train'
import type { StudyLoRASpec } from '../shared/index.ts'
import type { StudyRecordDomain, StudyRecordLabel, StudyRecordSplit } from '../records/index.ts'

/** Names one of the four `@orkestrel/interpret` discourse registers the probe measures. */
export type RewriteRegister = 'standard' | 'plain' | 'concise' | 'clause'

/** Names one account or prose rendering of a narrated result, as `kind:detail[:layout]`. */
export type RewriteRenderer =
	| 'account:line'
	| 'account:reasons'
	| 'account:full'
	| 'prose:line:sentence'
	| 'prose:reasons:sentence'
	| 'prose:reasons:paragraph'

/** Names one of the eleven planted adversarial control classes. */
export type RewriteControlClass =
	| 'polarity'
	| 'subrule'
	| 'swap'
	| 'number'
	| 'drop'
	| 'label'
	| 'comparator'
	| 'boolean'
	| 'cross'
	| 'extra'
	| 'wrapper'

/** Names one of the three structural wrapper faults the `wrapper` control plants. */
export type RewriteWrapperKind = 'think' | 'hedge' | 'length'

/** Carries one probed register and renderer pairing and whether it may be admitted. */
export interface RewriteCellSpec {
	/** Holds the discourse register the narrator renders in. */
	readonly register: RewriteRegister
	/** Holds the account or prose rendering applied to each narrated result. */
	readonly renderer: RewriteRenderer
	/** Holds whether the cell is a Stage 1 candidate (`true`) or a diagnostic cell (`false`). */
	readonly candidate: boolean
	/** Holds the `register/renderer` label reported for the cell. */
	readonly label: string
}

/** Carries how one renderer maps onto `renderAccount` or `renderProse` options. */
export interface RewriteRendererSpec {
	/** Holds whether the renderer calls `renderAccount` or `renderProse`. */
	readonly kind: 'account' | 'prose'
	/** Holds the account detail passed to the renderer. */
	readonly detail: AccountDetail
	/** Holds the prose layout, present only on a prose renderer. */
	readonly layout?: ProseLayout
}

/** Carries one rebuilt sealed-records subject with its definition, glossary, and logical result. */
export interface RewriteCorpusEntry {
	/** Holds the source domain. */
	readonly domain: StudyRecordDomain
	/** Holds the split the domain belongs to. */
	readonly split: StudyRecordSplit
	/** Holds the subject group identifier shared with the sealed rows (`berth-001`). */
	readonly group: string
	/** Holds the zero-based subject index inside its domain. */
	readonly index: number
	/** Holds the domain's `@orkestrel/reason` logical definition. */
	readonly definition: LogicalDefinition
	/** Holds the domain's `@orkestrel/interpret` glossary. */
	readonly glossary: Glossary
	/** Holds the generated subject record. */
	readonly subject: Subject
	/** Holds the logical result reasoned over `subject`. */
	readonly result: LogicalResult
	/** Holds the logical conclusion (`met` or `unmet`). */
	readonly conclusion: StudyRecordLabel
}

/** Carries one located `label link value` mention of a subject field inside a rendered text. */
export interface RewriteFieldAnchor {
	/** Holds the subject field key. */
	readonly field: string
	/** Holds the field's glossary label. */
	readonly label: string
	/** Holds the field's value as the narrator renders it. */
	readonly value: string
	/** Holds the raw subject value. */
	readonly raw: unknown
	/** Holds the offset where the label starts. */
	readonly start: number
	/** Holds the offset where the rendered value starts. */
	readonly from: number
	/** Holds the offset one past the rendered value's last character. */
	readonly to: number
}

/** Carries one text span a mutation replaces, with its replacement. */
export interface RewriteSpan {
	/** Holds the offset where the replaced span starts. */
	readonly from: number
	/** Holds the offset one past the replaced span's last character. */
	readonly to: number
	/** Holds the text written in place of the span. */
	readonly replacement: string
}

/** Carries one corpus entry rendered inside one probed cell. */
export interface RewriteRenderedEntry {
	/** Holds the corpus entry. */
	readonly entry: RewriteCorpusEntry
	/** Holds the cell's narrator for the entry's domain. */
	readonly narrator: NarratorInterface
	/** Holds the account the narrator wrote for the entry. */
	readonly account: Account
	/** Holds the rendered clean text. */
	readonly text: string
	/** Holds every subject field mention located in `text`, in text order. */
	readonly anchors: readonly RewriteFieldAnchor[]
}

/** Carries one decisive field comparison extracted from a narrated account. */
export interface RewriteDecisiveCheck {
	/** Holds the subject field key. */
	readonly field: string
	/** Holds the field's glossary label. */
	readonly label: string
	/** Holds the comparison operator tested by the premise. */
	readonly operator: Comparison
	/** Holds whether the premise evaluated to `met`, `unmet`, or `unread`. */
	readonly state: CheckState
	/** Holds the raw subject value read for the check. */
	readonly actual: unknown
	/** Holds the narrator-formatted value for the check. */
	readonly formatted: string
}

/** Carries one verification outcome over `Narrator.verify` (`@orkestrel/interpret@^0.0.41`). */
export interface RewriteCompositeVerifyOutcome {
	/** Holds the raw read-back reading. */
	readonly reading: ReadbackResult
	/** Holds whether raw `Narrator.verify` passed with zero ungrounded numbers. */
	readonly rawPassed: boolean
	/** Holds any supplementary clause faults (empty under native `@orkestrel/interpret@^0.0.41`). */
	readonly clauseFaults: readonly string[]
	/** Holds whether verification passed. */
	readonly passed: boolean
}

/** Carries the outcome of one planted control on one rendered entry. */
export interface RewriteControlOutcome {
	/** Holds the control class. */
	readonly control: RewriteControlClass
	/** Holds whether the composite verifier skipped, caught, or passed the fault. */
	readonly status: 'skipped' | 'caught' | 'passed'
	/** Holds whether native `Narrator.verify` skipped, caught, or passed the fault. */
	readonly rawStatus: 'skipped' | 'caught' | 'passed'
	/** Holds the group-prefixed mutated text, empty when skipped. */
	readonly sample: string
}

/** Carries everything one planted mutation reads to rewrite a clean rendered text. */
export interface RewriteMutationContext {
	/** Holds the clean rendered text. */
	readonly text: string
	/** Holds the corpus entry the text narrates. */
	readonly entry: RewriteCorpusEntry
	/** Holds the account the text was rendered from. */
	readonly account: Account
	/** Holds the narrator that wrote and verifies the text. */
	readonly narrator: NarratorInterface
	/** Holds the fully resolved lexicon of the narrator's register and overrides. */
	readonly lexicon: Lexicon
	/** Holds every subject field mention located in `text`, in text order. */
	readonly anchors: readonly RewriteFieldAnchor[]
	/** Holds a deterministic non-negative integer draw for choices among candidates. */
	readonly pick: number
	/** Holds the same-cell text of the next same-verdict subject whose values differ, if any. */
	readonly peer: string | undefined
}

/** Carries one `Narrator.verify` reading and the strict pass the probe scores. */
export interface RewriteVerifyOutcome {
	/** Holds the raw read-back reading. */
	readonly reading: ReadbackResult
	/** Holds whether `reading.passed` holds and no ungrounded number was read. */
	readonly passed: boolean
}

/** Carries one control class reading inside one probed cell. */
export interface RewriteControlReading {
	/** Holds the control class. */
	readonly control: RewriteControlClass
	/** Holds the number of subjects whose text the control could mutate. */
	readonly tested: number
	/** Holds the number of subjects the control could not mutate. */
	readonly skipped: number
	/** Holds the number of mutated texts that passed the composite verifier. */
	readonly falsePasses: number
	/** Holds the number of mutated texts that passed native `Narrator.verify`. */
	readonly rawFalsePasses: number
	/** Holds `falsePasses / tested`, rounded to six decimals (`0` when nothing was tested). */
	readonly rate: number
	/** Holds whether the class carries a zero false-pass bar. */
	readonly zeroBar: boolean
	/** Holds up to three mutated texts that passed the composite verifier, each prefixed by its group. */
	readonly sampleFailures: readonly string[]
}

/** Carries the full Stage 1 reading of one probed cell. */
export interface RewriteCellProbeReading {
	/** Holds the discourse register. */
	readonly register: RewriteRegister
	/** Holds the renderer. */
	readonly renderer: RewriteRenderer
	/** Holds whether the cell was a candidate. */
	readonly candidate: boolean
	/** Holds the number of clean subjects verified. */
	readonly cleanCount: number
	/** Holds the number of clean texts that failed verification. */
	readonly falseRejections: number
	/** Holds `falseRejections / cleanCount`, rounded to six decimals. */
	readonly falseRejectionRate: number
	/** Holds the number of clean texts carrying an excluded phrase. */
	readonly excludedHits: number
	/** Holds the mutations tested across the ten verifying classes. */
	readonly controlTotalTested: number
	/** Holds the false passes scored by the composite verifier across the ten verifying classes. */
	readonly controlTotalFalsePasses: number
	/** Holds the false passes scored by raw `Narrator.verify` across the ten verifying classes. */
	readonly rawControlTotalFalsePasses: number
	/** Holds the composite pooled false-pass rate across the ten verifying classes. */
	readonly pooledFalsePassRate: number
	/** Holds the raw `Narrator.verify` pooled false-pass rate across the ten verifying classes. */
	readonly rawPooledFalsePassRate: number
	/** Holds the number of zero-bar classes with at least one composite false pass. */
	readonly zeroBarViolations: number
	/** Holds whether the cell clears every Stage 1 admission bar. */
	readonly admitted: boolean
	/** Holds one reason per failed bar (empty when admitted). */
	readonly reasons: readonly string[]
	/** Holds every control reading, in canonical class order. */
	readonly controls: readonly RewriteControlReading[]
	/** Holds the structural wrapper reading, repeated from `controls` for direct reading. */
	readonly wrapper: RewriteControlReading
	/** Holds up to five clean rejections, each with its group and read-back faults. */
	readonly sampleRejections: readonly string[]
}

/** Carries the complete Stage 1 probe report written to `tmp/phase6/wave3a-probe.json`. */
export interface RewriteProbeReport {
	/** Holds the study date in `YYYY-MM-DD` form. */
	readonly date: string
	/** Holds the seed driving every deterministic mutation choice. */
	readonly seed: number
	/** Holds the deterministic generator identifier. */
	readonly generator: string
	/** Holds the sealed `studies/records/seal.json` digest the corpus was rebuilt against. */
	readonly recordsDigest: string
	/** Holds the number of probed cells. */
	readonly totalCells: number
	/** Holds the labels of every admitted cell. */
	readonly admittedCells: readonly string[]
	/** Holds the labels of every held cell. */
	readonly heldCells: readonly string[]
	/** Holds every cell reading, in probe order. */
	readonly cells: readonly RewriteCellProbeReading[]
}

/** Names one evaluated arm of the Wave 3A Stage 2 rewrite study. */
export type RewriteArmName = 'base' | 'sft-anchor' | 'plain' | 'picked' | 'shuffled'

/** Configures one greedy or seeded rollout pass in `pick@K` generation. */
export interface RewriteRolloutMode {
	/** Holds whether the pass is greedy (`temperature === 0`) or sampled. */
	readonly source: 'greedy' | 'sampled'
	/** Holds the decoding temperature. */
	readonly temperature: number
	/** Holds optional `topK` sampling cutoff. */
	readonly topK?: number
	/** Holds optional per-attempt seed offset (`null` for greedy). */
	readonly seedOffset: number | null
}

/** Carries one point on the `pick@K` yield curve. */
export interface RewritePickCurvePoint {
	/** Holds `K` (drafts sampled per prompt). */
	readonly k: number
	/** Holds how many prompts yielded at least one passing draft within `K`. */
	readonly covered: number
	/** Holds the total evaluated prompts. */
	readonly total: number
	/** Holds `covered / total`, rounded to six decimals. */
	readonly rate: number
	/** Holds marginal gain over the previous `K` (`rate` for `K = 1`). */
	readonly deltaFromPrev: number
	/** Holds whether gain dipped below `REWRITE_PICK_STOP_DELTA` after `K > 1`. */
	readonly stopTriggered: boolean
}

/** Carries one planted negative-control check of `verifyRewriteCandidate`. */
export interface RewritePlantedControlResult {
	/** Holds the control identifier. */
	readonly name: string
	/** Holds whether the planted bad draft was refused (`true`) or falsely admitted (`false`). */
	readonly passed: boolean
	/** Holds a concise summary of the refusal reason. */
	readonly detail: string
}

/** Carries one `permit` (`N = 160`) keep-set verdict evaluation at a single adapter scale. */
export interface RewritePermitReading {
	/** Holds the evaluated adapter scale (`1` for base or uncalibrated fit). */
	readonly scale: number
	/** Holds verdict accuracy across the `160` `permit` rows. */
	readonly accuracy: number
	/** Holds `countFlips` telemetry against `base`. */
	readonly flips: FlipCountResult
	/** Holds the sequential betting flip-wager state over shuffled row order. */
	readonly wager: FlipWager
	/** Holds `flips.negative === 0 && !wager.rejected`. */
	readonly passed: boolean
}

/** Carries Stage 2 training and sealed evaluation metrics for one arm. */
export interface RewriteArmReading {
	/** Holds the evaluated arm name. */
	readonly arm: RewriteArmName
	/** Holds the training row count (`0` for `base`). */
	readonly rowCount: number
	/** Holds whether `scanSealedOverlap` passed (`clean === true`) with zero test/keep overlap. */
	readonly overlapClean: boolean
	/** Holds training wall-clock duration in ms (`null` for `base`). */
	readonly trainMs: number | null
	/** Holds mean step latency in ms (`null` for `base`). */
	readonly meanStepMs: number | null
	/** Holds peak WebGPU VRAM allocation delta in bytes when available. */
	readonly peakVramBytes: number | null
	/** Holds initial step training loss (`null` for `base`). */
	readonly firstLoss: number | null
	/** Holds final step training loss (`null` for `base`). */
	readonly lastLoss: number | null
	/** Holds the active adapter scale (`safeScale` after keep-set calibration, `1` for `base`). */
	readonly activeScale: number
	/** Holds uncalibrated `scale = 1` `permit` keep-set reading. */
	readonly rawPermit: RewritePermitReading
	/** Holds calibrated `permit` keep-set reading at `activeScale`. */
	readonly calibratedPermit: RewritePermitReading
	/** Holds how many unseen `shipment` rewords (`N = 40`) passed `verifyRewriteCandidate`. */
	readonly shipmentPassed: number
	/** Holds the total `shipment` reword prompt count (`40`). */
	readonly shipmentTotal: number
	/** Holds `shipmentPassed / shipmentTotal`, rounded to six decimals. */
	readonly shipmentPassRate: number
	/** Holds unseen `shipment` verdict accuracy (`N = 40`). */
	readonly shipmentVerdictAccuracy: number
	/** Holds `<think>` leak count across `shipment` reword outputs. */
	readonly shipmentThinkLeaks: number
	/** Holds mean UTF-16 character length across `shipment` reword outputs. */
	readonly shipmentMeanChars: number
	/** Holds exact prefix matches on the `16` fixed `prompts.jsonl` checks. */
	readonly basePromptMatches: number
	/** Holds total base-capability prompt count (`16`). */
	readonly basePromptTotal: number
	/** Holds `computePairedBootstrap` against `base` on `shipment` reword pass outcomes (`null` for `base`). */
	readonly vsBase: BootstrapResult | null
	/** Holds `computePairedBootstrap` against `shuffled` on `shipment` reword pass outcomes (`null` for `base` and `shuffled`). */
	readonly vsShuffled: BootstrapResult | null
	/** Holds whether every promotion bar held for this arm. */
	readonly promotedEligible: boolean
}

/** Carries the Stage 2 `pick` distillation summary across the `120` training prompts. */
export interface RewritePickSummary {
	/** Holds which fitted arm generated the local `K = 8` drafts. */
	readonly sourceArm: RewriteArmName
	/** Holds the number of training reword prompts sampled (`120`). */
	readonly promptsTotal: number
	/** Holds drafts generated per prompt (`8`). */
	readonly draftsPerPrompt: number
	/** Holds how many prompts yielded at least one passing local draft. */
	readonly coveredPrompts: number
	/** Holds `coveredPrompts / promptsTotal`, rounded to six decimals. */
	readonly yieldRate: number
	/** Holds `yieldRate >= REWRITE_MIN_PICK_RATE`. */
	readonly passedMinYield: boolean
	/** Holds mean passing drafts per prompt. */
	readonly meanPassedPerPrompt: number
	/** Holds mean word count of the shortest selected passing drafts. */
	readonly chosenMeanWords: number
	/** Holds mean character length of the shortest selected passing drafts. */
	readonly chosenMeanChars: number
	/** Holds train-split prompts (`berth+loan+lease`) yielding >= 2 distinct passing drafts for Wave 3B. */
	readonly trainPairPrompts: number
	/** Holds test-split prompts (`shipment`) yielding >= 2 distinct passing drafts for Wave 3B. */
	readonly shipmentPairPrompts: number
}

/** Carries the `F*` adapter promotion ruling closing Wave 3A. */
export interface RewritePromotionDecision {
	/** Holds whether a local rewrite adapter passed every keep bar and became `F*`. */
	readonly promoted: boolean
	/** Holds the winning arm name, or `null` when Wave 3B continues over the bare base. */
	readonly arm: RewriteArmName | null
	/** Holds the winning active scale, or `null` when unpromoted. */
	readonly scale: number | null
	/** Holds SHA-256 hex digest of the exported GGUF bytes, or `null` when unpromoted. */
	readonly adapterSha256: string | null
	/** Holds unseen `shipment` pass rate of `F*`, or `null` when unpromoted. */
	readonly shipmentPassRate: number | null
	/** Holds a concise summary of why `F*` was promoted or held back. */
	readonly reason: string
}

/** Carries the Stage 1 summary embedded in the sealed Stage 2 report. */
export interface RewriteStage1Summary {
	/** Holds the total Stage 1 cells probed (`16`). */
	readonly totalCells: number
	/** Holds the labels of admitted cells (`5`). */
	readonly admittedCells: readonly string[]
	/** Holds the labels of held cells (`11`). */
	readonly heldCells: readonly string[]
	/** Holds native `Narrator.verify` `comparator` false passes observed on `plain/prose:reasons:sentence`. */
	readonly rawComparatorLeaksPlainSentence: number
	/** Holds native `Narrator.verify` `label` false passes observed on `plain/prose:reasons:sentence`. */
	readonly rawLabelLeaksPlainSentence: number
	/** Holds maximum composite pooled false-pass rate across all admitted cells. */
	readonly compositeFalsePassRateAdmittedMax: number
}

/** Carries the complete Wave 3A study report written to `studies/rewrite/results.json`. */
export interface RewriteStudyReport {
	/** Holds report schema version (`1`). */
	readonly version: number
	/** Holds study date (`YYYY-MM-DD`). */
	readonly date: string
	/** Holds deterministic seed governing Stage 2 rollouts and bootstrap. */
	readonly seed: number
	/** Holds deterministic generator identifier. */
	readonly generator: string
	/** Holds sealed `studies/records/seal.json` SHA-256 digest. */
	readonly recordsDigest: string
	/** Holds pinned `Qwen3.5-0.8B` GGUF SHA-256 digest reported by WebGPU. */
	readonly baseDigest: Digest
	/** Holds shared LoRA configuration used across Stage 2 fit arms. */
	readonly lora: StudyLoRASpec
	/** Holds Stage 1 probe admission summary. */
	readonly stage1Probe: RewriteStage1Summary
	/** Holds clean calibration check count and false rejections across `berth+loan+lease+shipment`. */
	readonly cleanCalibration: {
		/** Holds total clean narrations tested across both registers (`320`). */
		readonly tested: number
		/** Holds false rejections counted (`0`). */
		readonly falseRejections: number
	}
	/** Holds planted bad-draft verifier control outcomes (`3`). */
	readonly plantedControls: readonly RewritePlantedControlResult[]
	/** Holds base-model `pick@K` yield curve on unseen `shipment` (`N = 40`). */
	readonly basePickCurve: readonly RewritePickCurvePoint[]
	/** Holds Stage 2 local `pick` yield and pair-pool summary. */
	readonly pickSummary: RewritePickSummary
	/** Holds evaluated Stage 2 arms (`base`, `sft-anchor`, `plain`, `picked`, `shuffled`). */
	readonly arms: readonly RewriteArmReading[]
	/** Holds final `F*` adapter promotion decision. */
	readonly promotion: RewritePromotionDecision
}

/** Carries precomputed plain narrator context and rendered target texts for one subject group. */
export interface RewritePlainEntryContext {
	/** Holds the source corpus entry. */
	readonly entry: RewriteCorpusEntry
	/** Holds the plain discourse narrator. */
	readonly narrator: NarratorInterface
	/** Holds the resolved plain lexicon with Wave 3A exclusions applied. */
	readonly lexicon: Lexicon
	/** Holds the narrated account tree. */
	readonly account: Account
	/** Holds canonical `account:reasons` rendering. */
	readonly reasonsText: string
	/** Holds canonical `prose:reasons:sentence` rendering. */
	readonly plainText: string
}

/** Carries one local draft rollout sampled during `pick@K` distillation. */
export interface RewriteCollectedDraft {
	/** Holds zero-based attempt index. */
	readonly attempt: number
	/** Holds rendered draft completion text. */
	readonly text: string
	/** Holds tokenized word count. */
	readonly words: number
	/** Holds UTF-16 character length. */
	readonly chars: number
}

/** Carries one prompt with multiple distinct verified rewrites for preference pair construction. */
export interface RewritePairPoolEntry {
	/** Holds split (`'train'` or `'test'`). */
	readonly split: 'train' | 'test'
	/** Holds domain identifier. */
	readonly domain: StudyRecordDomain
	/** Holds subject group identifier. */
	readonly group: string
	/** Holds shared prompt string. */
	readonly prompt: string
	/** Holds distinct passing candidate texts. */
	readonly candidates: readonly string[]
}

/** Carries fitted WebGPU adapter metadata before sealed calibration. */
export interface RewriteFitBundle {
	/** Holds arm identifier. */
	readonly arm: RewriteArmName
	/** Holds registered WebGPU adapter handle. */
	readonly handle: string
	/** Holds serialized GGUF adapter bytes. */
	readonly bytes: Uint8Array<ArrayBuffer>
	/** Holds deduplicated training row count. */
	readonly rowCount: number
	/** Holds whether `scanSealedOverlap` passed. */
	readonly overlapClean: boolean
	/** Holds wall-clock fine-tuning duration in ms. */
	readonly trainMs: number
	/** Holds mean optimizer step latency in ms when metered. */
	readonly meanStepMs: number | null
	/** Holds peak WebGPU VRAM allocation delta in bytes when metered. */
	readonly peakVramBytes: number | null
	/** Holds initial step cross-entropy loss (`null` when unavailable). */
	readonly firstLoss: number | null
	/** Holds final step cross-entropy loss (`null` when unavailable). */
	readonly lastLoss: number | null
}
