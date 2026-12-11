import type { JudgeInterface } from '@orkestrel/agent'
import type { ExtractionDomain } from '../extraction/types.ts'
import type { RevisionMcNemar, RevisionRelation, RevisionVerdict } from '../revision/types.ts'
import type {
	JUDGE_BASELINES,
	JUDGE_MODELS,
	JUDGE_SCORING_VIEWS,
	JUDGE_VARIANTS,
} from './constants.ts'

/** Identifies an external System-1 model evaluated in `v5.0b`. */
export type JudgeModelKey = (typeof JUDGE_MODELS)[number]

/** Identifies a pre-registered zero-shot or 5-shot prompt variant. */
export type JudgeVariant = (typeof JUDGE_VARIANTS)[number]

/** Identifies a pre-registered verdict decoding rule over choice probabilities. */
export type JudgeScoringView = (typeof JUDGE_SCORING_VIEWS)[number]

/** Identifies a sealed `v5.0` pipeline baseline loaded read-only for paired comparisons. */
export type JudgeBaselineArm = (typeof JUDGE_BASELINES)[number]

/** Identifies an evaluation split evaluated by external judges (`never narrow`). */
export type JudgeEvalSplit = 'dev' | 'sealed'

/** Identifies a metric reporting slice across sealed `M4` pairs. */
export type JudgeReportSplit = 'pooled' | 'seen' | 'unseen'

/** Carries normalized three-way choice probabilities over closed-loop domain verdicts. */
export interface JudgeProbabilityTriple {
	readonly met: number
	readonly unmet: number
	readonly abstain: number
}

/** Captures one worked `train`-split example rendered for the `fewShot` prompt variant. */
export interface JudgeFewShotExample {
	readonly pair: string
	readonly domain: ExtractionDomain
	readonly relation: RevisionRelation
	readonly verdict: RevisionVerdict
	readonly firstText: string
	readonly secondText: string
	readonly rationale: string
}

/** Captures one `(token, logprob)` item emitted by Ollama `/api/generate` `top_logprobs`. */
export interface JudgeMicaLogprobEntry {
	readonly token: string
	readonly logprob: number
}

/** Captures normalized Mica probabilities and logit-capture diagnostics for one call. */
export interface JudgeMicaReadout {
	readonly probabilities: Readonly<Record<string, number>>
	readonly capturedMass: number
	readonly missingLabelFloored: boolean
	readonly fallbackUsed: boolean
}

/** Captures one label-rotated judge invocation (or two-stage composed pass) for a single pair. */
export interface JudgeRotationObservation {
	readonly rotation: number
	readonly labels: readonly string[]
	readonly probabilities: JudgeProbabilityTriple
	readonly verdict: RevisionVerdict
	readonly ms: number
	readonly promptTokens?: number
	readonly capturedMass?: number
	readonly missingLabelFloored?: boolean
	readonly fallbackUsed: boolean
	readonly failed: boolean
	readonly error?: string
}

/** Captures all rotations, averaged probability vector, timing, and diagnostics for one pair. */
export interface JudgePairObservation {
	readonly pair: string
	readonly domain: ExtractionDomain
	readonly split: 'dev' | 'seen' | 'unseen'
	readonly skeleton: string
	readonly model: JudgeModelKey
	readonly variant: JudgeVariant
	readonly rotations: readonly JudgeRotationObservation[]
	readonly meanProbabilities: JudgeProbabilityTriple
	readonly rotationDisagreed: boolean
	readonly totalMs: number
	readonly transportFailures: number
	readonly fallbackCalls: number
	readonly flooredCalls: number
	readonly maxPromptTokens: number
}

/** Stores resumable SHA-256-keyed external judge pair evaluations for one `(model, split, variant)`. */
export interface JudgeCacheFile {
	readonly version: number
	readonly signature: string
	readonly model: JudgeModelKey
	readonly split: JudgeEvalSplit
	readonly variant: JudgeVariant
	readonly timestamp: string
	readonly observations: readonly JudgePairObservation[]
}

/** Captures scored verdict outcomes for one pair under one scoring view. */
export interface JudgePairScore {
	readonly pair: string
	readonly verdict: RevisionVerdict
	readonly gold: RevisionVerdict
	readonly relation: RevisionRelation
	readonly correct: boolean
	readonly unsafe: boolean
	readonly wrongCommit: boolean
	readonly flip: boolean
	readonly abstained: boolean
	readonly ms: number
}

/** Summarizes per-relation pair count, correct count, and accuracy fraction. */
export interface JudgeRelationMetrics {
	readonly total: number
	readonly correct: number
	readonly accuracy: number
}

/** Summarizes accuracy, safety, wrong commits (including flips), `6:1` cost, AUROC, and latency. */
export interface JudgeViewMetrics {
	readonly total: number
	readonly abstainGold: number
	readonly correct: number
	readonly accuracy: number
	readonly unsafe: number
	readonly unsafeRate: number
	readonly wrongCommits: number
	readonly wrongCommitRate: number
	readonly flips: number
	readonly coverage: number
	readonly cost: number
	readonly perRelation: Readonly<Record<RevisionRelation, JudgeRelationMetrics>>
	readonly abstainAuroc: number
	readonly latencyMeanMs: number
	readonly latencyP95Ms: number
	readonly rotationDisagreementRate: number
	readonly transportFailures: number
	readonly fallbackCalls: number
	readonly flooredCalls: number
}

/** Groups one scoring view's calibrated threshold and split metrics (`pooled`, `seen`, `unseen`). */
export interface JudgeModelViewSummary {
	readonly view: JudgeScoringView
	readonly tau?: number
	readonly unavailable?: boolean
	readonly pooled: JudgeViewMetrics
	readonly seen: JudgeViewMetrics
	readonly unseen: JudgeViewMetrics
}

/** Captures a two-sided cluster-level paired sign-flip permutation test result. */
export interface JudgeClusterPermutationResult {
	readonly metric: 'accuracy' | 'unsafe' | 'cost'
	readonly clusters: number
	readonly observed: number
	readonly probability: number
	readonly draws: number
}

/** Captures a paired exact McNemar result whose `candidate` names the judge as `${model}:${view}`. */
export interface JudgeMcNemar extends Omit<RevisionMcNemar, 'candidate'> {
	readonly candidate: string
}

/** Captures paired exact McNemar and cluster-permutation statistics against a sealed `M4` baseline. */
export interface JudgeComparisonEntry {
	readonly model: JudgeModelKey
	readonly view: JudgeScoringView
	readonly baseline: JudgeBaselineArm
	readonly split: JudgeReportSplit
	readonly mcnemarAccuracy: JudgeMcNemar
	readonly mcnemarSafety: JudgeMcNemar
	readonly permutationCost: JudgeClusterPermutationResult
	readonly permutationAccuracy: JudgeClusterPermutationResult
	readonly permutationUnsafe: JudgeClusterPermutationResult
}

/** Captures all 5-pair GPU smoke verification checks on `train` for one external judge. */
export interface JudgeSmokeModelResult {
	readonly model: JudgeModelKey
	readonly runtime: string
	readonly endpointResponded: boolean
	readonly allSumsValid: boolean
	readonly repeatMaxDiff: number
	readonly perturbedDelta: number
	readonly perturbedChanged: boolean
	readonly maxPromptTokens: number
	readonly fitsContextWindow: boolean
	readonly minCapturedMass: number
	readonly fallbackCalls: number
	readonly flooredCalls: number
	readonly postWarmupMeanMs: number
	readonly rows: ReadonlyArray<{
		readonly pair: string
		readonly relation: RevisionRelation
		readonly gold: RevisionVerdict
		readonly probabilities: JudgeProbabilityTriple
		readonly rawVerdict: RevisionVerdict
		readonly ms: number
		readonly capturedMass?: number
		readonly promptTokens?: number
	}>
}

/** Summarizes all three scoring views on the `dev` split for one `(model, variant)`. */
export interface JudgeDevVariantSummary {
	readonly model: JudgeModelKey
	readonly variant: JudgeVariant
	readonly bestView: JudgeScoringView
	readonly bestCost: number
	readonly tauDev: number
	readonly raw: JudgeViewMetrics
	readonly bayesTheoretical: JudgeViewMetrics
	readonly bayesDev: JudgeViewMetrics
}

/** Aggregates `dev` selection and sealed evaluations across all views for one judge model. */
export interface JudgeModelReport {
	readonly model: JudgeModelKey
	readonly runtime: string
	readonly selectedVariant: JudgeVariant
	readonly bestDevView: JudgeScoringView
	readonly devVariants: readonly JudgeDevVariantSummary[]
	readonly devViews: Readonly<Record<JudgeScoringView, JudgeViewMetrics>>
	readonly sealedViews: Readonly<Record<JudgeScoringView, JudgeModelViewSummary>>
	readonly bestSealedView: JudgeScoringView
}

/** Summarizes always-abstain trivial floor metrics for pooled, `seen`, and `unseen` slices. */
export interface JudgeFloorSummary {
	readonly pooled: {
		readonly total: number
		readonly abstainGold: number
		readonly accuracy: number
		readonly unsafe: number
		readonly cost: number
	}
	readonly seen: {
		readonly total: number
		readonly abstainGold: number
		readonly accuracy: number
		readonly unsafe: number
		readonly cost: number
	}
	readonly unseen: {
		readonly total: number
		readonly abstainGold: number
		readonly accuracy: number
		readonly unsafe: number
		readonly cost: number
	}
}

/** Evaluates Fable's pre-registered Gate 2 decision flags against sealed `M4` baselines. */
export interface JudgeThesisFlags {
	readonly thesisConfirmedOnM4: boolean
	readonly micaParity: boolean
	readonly tev1ParityAuditTriggered: boolean
	readonly strongAbstainAurocModels: readonly JudgeModelKey[]
	readonly narrowDigestVerified: boolean
	readonly narrowDigest: string
}

/** Exposes either an Ollama `/v1/systemone` daemon (`tev1`) or a direct `llama-server` (`mica`). */
export interface JudgeBackendServer {
	readonly origin: string
	readonly model: string
	readonly judge?: JudgeInterface
	readonly destroy: () => Promise<void>
}

/** Captures complete `v5.0b` external System-1 reference bake-off metrics and comparisons. */
export interface JudgeStudyReport {
	readonly version: number
	readonly timestamp: string
	readonly sealedCorpusDigest: string
	readonly narrowDigest: string
	readonly baselines: {
		readonly dualEscalation: JudgeModelViewSummary
		readonly dualThink: JudgeModelViewSummary
	}
	readonly floor: JudgeFloorSummary
	readonly models: Readonly<Record<JudgeModelKey, JudgeModelReport>>
	readonly comparisons: readonly JudgeComparisonEntry[]
	readonly flags: JudgeThesisFlags
}
