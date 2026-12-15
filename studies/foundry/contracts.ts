import {
	arrayShape,
	createContract,
	integerShape,
	literalShape,
	numberShape,
	objectShape,
	optionalShape,
	recordShape,
	stringShape,
} from '@orkestrel/contract'
import {
	FOUNDRY_FORMATS,
	FOUNDRY_ORIGINS,
	FOUNDRY_REVOCATIONS,
	FOUNDRY_SCOPES,
	FOUNDRY_TRACKS,
} from './constants.ts'
import {
	foundryBarShape,
	foundryDigestShape,
	foundryEvaluationShape,
	foundryFindingShape,
	foundryGradeShape,
	foundryIsoDateShape,
	foundryNonEmptyTextShape,
	foundrySourceShape,
	foundryTraceShape,
	foundryTransformShape,
} from './shapers.ts'

/** Validates a single Foundry quality bar descriptor. */
export const FOUNDRY_BAR_CONTRACT = createContract(foundryBarShape)

/** Validates a single Foundry admission grade rule. */
export const FOUNDRY_GRADE_CONTRACT = createContract(foundryGradeShape)

/** Validates declarative `FoundryPolicy` definitions. */
export const FOUNDRY_POLICY_CONTRACT = createContract(
	objectShape({
		name: foundryNonEmptyTextShape,
		version: integerShape({ min: 1 }),
		track: literalShape(FOUNDRY_TRACKS),
		scope: literalShape(FOUNDRY_SCOPES),
		bars: arrayShape(foundryBarShape),
		grades: arrayShape(foundryGradeShape, { min: 1 }),
	}),
)

/** Validates immutable `FoundryRecord` entries. */
export const FOUNDRY_RECORD_CONTRACT = createContract(
	objectShape({
		id: foundryDigestShape,
		parent: optionalShape(foundryDigestShape),
		transform: foundryTransformShape,
		origin: literalShape(FOUNDRY_ORIGINS),
		source: foundrySourceShape,
		format: literalShape(FOUNDRY_FORMATS),
		prompt: optionalShape(stringShape()),
		completion: stringShape(),
		group: optionalShape(stringShape()),
	}),
)

/** Validates `FoundryObservation` scorer records. */
export const FOUNDRY_OBSERVATION_CONTRACT = createContract(
	objectShape({
		metrics: recordShape(numberShape()),
		findings: arrayShape(foundryFindingShape),
		record: foundryDigestShape,
		scorer: foundryNonEmptyTextShape,
		version: foundryNonEmptyTextShape,
		config: foundryDigestShape,
		date: foundryIsoDateShape,
	}),
)

/** Validates append-only `FoundryTombstone` revocations. */
export const FOUNDRY_TOMBSTONE_CONTRACT = createContract(
	objectShape({
		record: foundryDigestShape,
		revocation: literalShape(FOUNDRY_REVOCATIONS),
		evidence: foundryNonEmptyTextShape,
		date: foundryIsoDateShape,
	}),
)

/** Validates assembled `FoundryChunk` records. */
export const FOUNDRY_CHUNK_CONTRACT = createContract(
	objectShape({
		digest: foundryDigestShape,
		records: arrayShape(foundryDigestShape),
		replay: arrayShape(foundryDigestShape),
		tokens: objectShape({
			verified: integerShape({ min: 0 }),
			audited: integerShape({ min: 0 }),
			synthetic: integerShape({ min: 0 }),
		}),
		groups: integerShape({ min: 0 }),
	}),
)

/** Validates end-to-end `FoundryReceipt` provenance records. */
export const FOUNDRY_RECEIPT_CONTRACT = createContract(
	objectShape({
		digest: foundryDigestShape,
		manifests: arrayShape(foundryDigestShape, { min: 1 }),
		base: foundryDigestShape,
		parent: optionalShape(foundryDigestShape),
		checkpoint: foundryDigestShape,
		config: foundryDigestShape,
		seed: integerShape({ min: 0 }),
		dev: foundryEvaluationShape,
		keep: foundryEvaluationShape,
		looks: integerShape({ min: 0 }),
		traces: arrayShape(foundryTraceShape),
	}),
)

/** Groups all schema contracts for Foundry data structures. */
export const FOUNDRY_CONTRACTS = Object.freeze({
	policy: FOUNDRY_POLICY_CONTRACT,
	record: FOUNDRY_RECORD_CONTRACT,
	observation: FOUNDRY_OBSERVATION_CONTRACT,
	tombstone: FOUNDRY_TOMBSTONE_CONTRACT,
	chunk: FOUNDRY_CHUNK_CONTRACT,
	receipt: FOUNDRY_RECEIPT_CONTRACT,
})
