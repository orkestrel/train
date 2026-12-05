import type { JudgeQuestion } from '@orkestrel/agent'
import type { StudyLoRASpec } from '../shared/index.ts'
import type {
	DecisionDomainContext,
	DecisionEvalBArmName,
	DecisionHardNegativeArchetype,
	DecisionRegisterDomain,
} from './types.ts'
import { STUDY_QWEN35_LORA_TARGETS } from '../shared/index.ts'

/** Holds the deterministic evaluation date recorded across `studies/decisions` manifests and reports. */
export const DECISION_STUDY_DATE = '2026-12-05'

/** Holds the deterministic seed governing operational register generation and splits. */
export const DECISION_REGISTER_SEED = 20261206

/** Holds the SPDX licence recorded on local register provenance records. */
export const DECISION_REGISTER_LICENCE = 'MIT'

/** Names the non-hosted deterministic register generator in provenance ledgers. */
export const DECISION_REGISTER_GENERATOR = 'orkestrel-train-deterministic-register-v1'

/** Identifies the non-hosted local register source in provenance ledgers. */
export const DECISION_REGISTER_SOURCE = 'orkestrel-operational-register-local'

/** Lists the four training operational domains for `infer #25(b)`. */
export const DECISION_TRAIN_DOMAINS: readonly DecisionRegisterDomain[] = Object.freeze([
	'logistics',
	'facilities',
	'inventory',
	'procurement',
])

/** Lists the four unseen held-out operational domains for `infer #25(b)`. */
export const DECISION_SEALED_DOMAINS: readonly DecisionRegisterDomain[] = Object.freeze([
	'treasury',
	'payroll',
	'customs',
	'warranty',
])

/** Lists the four tagged hard-negative archetypes tested in `register-sealed.jsonl`. */
export const DECISION_HARD_NEGATIVE_ARCHETYPES: readonly DecisionHardNegativeArchetype[] =
	Object.freeze(['confirmation', 'receipt', 'authorization', 'instruction'])

/** Holds the fixed candidate layer depths scanned inside train CV for `Qwen3.5-0.8B` (`eval-a` / `eval-b`). */
export const DECISION_QWEN35_CV_DEPTHS: readonly number[] = Object.freeze([12, 18, 24])

/** Holds the fixed feature depth used for `SmolLM2-135M` heads. */
export const DECISION_SMOLLM2_DEPTH = 18

/** Holds the sequence limit shared across decision head and LoRA benchmarks. */
export const DECISION_SEQUENCE_LIMIT = 384

/** Holds the WebGPU L2 penalties scanned inside `Trainer.execute` inner CV. */
export const DECISION_HEAD_PENALTIES: readonly number[] = Object.freeze([0.01, 0.1, 1, 10])

/** Holds the exact noul question used to fit and calibrate binary `target: 'correction'` `Trainer` heads. */
export const DECISION_CORRECTION_NOUL_QUESTION: JudgeQuestion = Object.freeze({
	form: 'noul',
	instructions:
		'Does this operational message correct, replace, or withdraw a value or rule stated earlier?',
})

/** Holds the binary `JudgeQuestion` identifying `met`/`unmet` candidate keys for `eval-a` heads. */
export const DECISION_RECORDS_VERDICT_QUESTION: JudgeQuestion = Object.freeze({
	form: 'choice',
	instructions: 'Determine whether the rules are met for this record.',
	criteria: Object.freeze({
		met: 'All required rule criteria hold for the subject.',
		unmet: 'At least one required rule criterion does not hold for the subject.',
	}),
})

/** Holds the rank-8 Qwen3.5 LoRA adapter configuration used for `infer #25(b)` register adaptation. */
export const DECISION_REGISTER_LORA_SPEC: StudyLoRASpec = Object.freeze({
	rank: 8,
	alpha: 16,
	targets: STUDY_QWEN35_LORA_TARGETS,
	optimizer: Object.freeze({
		rate: 2e-4,
		warmup: 8,
		schedule: 'cosine',
		clip: 1,
		decay: 0.01,
	}),
	loop: Object.freeze({
		epochs: 1,
		batch: 2,
		steps: 80,
		segment: 64,
		limit: DECISION_SEQUENCE_LIMIT,
		seed: DECISION_REGISTER_SEED,
	}),
})

/** Lists all eight operational domains spanned by `register-train` and `register-sealed`. */
export const DECISION_ALL_REGISTER_DOMAINS: readonly DecisionRegisterDomain[] = Object.freeze([
	...DECISION_TRAIN_DOMAINS,
	...DECISION_SEALED_DOMAINS,
])

/** Lists `'none'` alongside the four tagged hard-negative archetypes. */
export const DECISION_ALL_ARCHETYPES: readonly DecisionHardNegativeArchetype[] = Object.freeze([
	'none',
	...DECISION_HARD_NEGATIVE_ARCHETYPES,
])

/** Lists all seven evaluation arm identifiers compared in `infer #25(b)`. */
export const DECISION_EVAL_B_ARM_NAMES: readonly DecisionEvalBArmName[] = Object.freeze([
	'keyword-floor',
	'tev1:0.8b',
	'smollm2-head',
	'qwen35-head',
	'qwen35-lora-readout',
	'qwen35-lora-head',
	'shuffled-control',
])

/** Lists all five FinQA verify arm keys compared in `infer #25(c)`. */
export const DECISION_EVAL_C_ARM_KEYS: readonly string[] = Object.freeze([
	'tev1',
	'base',
	'raw',
	'clean',
	'shuffled',
])

/** Holds domain-specific terminology and code prefixes for deterministic operational register generation. */
export const DECISION_DOMAIN_CONTEXTS: Readonly<
	Record<DecisionRegisterDomain, DecisionDomainContext>
> = Object.freeze({
	logistics: Object.freeze({
		domain: 'logistics',
		unit: 'dock allocation',
		artifact: 'routing manifest',
		partner: 'carrier desk',
		codePrefix: 'LGS',
	}),
	facilities: Object.freeze({
		domain: 'facilities',
		unit: 'chiller load limit',
		artifact: 'maintenance badge schedule',
		partner: 'building engineering',
		codePrefix: 'FAC',
	}),
	inventory: Object.freeze({
		domain: 'inventory',
		unit: 'safety stock floor',
		artifact: 'cycle count sheet',
		partner: 'warehouse lead',
		codePrefix: 'INV',
	}),
	procurement: Object.freeze({
		domain: 'procurement',
		unit: 'purchase order cap',
		artifact: 'vendor bid schedule',
		partner: 'sourcing officer',
		codePrefix: 'PRC',
	}),
	treasury: Object.freeze({
		domain: 'treasury',
		unit: 'overnight sweep threshold',
		artifact: 'wire settlement file',
		partner: 'cash controller',
		codePrefix: 'TRS',
	}),
	payroll: Object.freeze({
		domain: 'payroll',
		unit: 'withholding cutoff',
		artifact: 'remittance register',
		partner: 'benefits coordinator',
		codePrefix: 'PAY',
	}),
	customs: Object.freeze({
		domain: 'customs',
		unit: 'tariff classification code',
		artifact: 'entry bond packet',
		partner: 'licensed broker',
		codePrefix: 'CUS',
	}),
	warranty: Object.freeze({
		domain: 'warranty',
		unit: 'replacement claim ceiling',
		artifact: 'return authorization form',
		partner: 'claims adjudicator',
		codePrefix: 'WAR',
	}),
})

/** Matches explicit lexical correction cues for the deterministic `keyword-floor` baseline arm. */
export const DECISION_KEYWORD_FLOOR_PATTERN =
	/\b(?:correct(?:ed|ing|ion|s)?|amend(?:ed|ing|ment|s)?|revis(?:ed|ing|e|ion|ions)|replac(?:ed|ing|e|es)|withdraw(?:n|s|ing)?|fix(?:ed|es|ing)?|mistake|erroneous|previously stated|instead of)\b/iu
