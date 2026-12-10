import type {
	RevisionAnchor,
	RevisionArm,
	RevisionAudit,
	RevisionBundle,
	RevisionDocument,
	RevisionFault,
	RevisionGold,
	RevisionLocalAudit,
	RevisionOperation,
	RevisionPair,
	RevisionRecord,
	RevisionRelation,
	RevisionSplit,
	RevisionStatus,
	RevisionVerdict,
} from './types.ts'
import {
	isArray,
	isBoolean,
	isFiniteNumber,
	isNonEmptyString,
	isRecord,
	isSafeInteger,
	isString,
} from '@orkestrel/contract'
import { isRowProvenance } from '@orkestrel/train'
import { EXTRACTION_SUBJECT_CONTRACTS } from '../extraction/constants.ts'
import { isExtractionDomain, isExtractionOverlapSummary } from '../extraction/validators.ts'
import {
	REVISION_ARMS,
	REVISION_FAULTS,
	REVISION_OPERATIONS,
	REVISION_RELATIONS,
	REVISION_SPLITS,
	REVISION_STATUSES,
	REVISION_STUDY_VERSION,
	REVISION_VERDICTS,
} from './constants.ts'

/** Validates that a value is a scalar claim slot literal (`number | string | boolean`). */
export function isRevisionSlotValue(value: unknown): value is number | string | boolean {
	return isFiniteNumber(value) || isString(value) || isBoolean(value)
}

/** Validates that a value is one of the five multi-document pair relations. */
export function isRevisionRelation(value: unknown): value is RevisionRelation {
	return isString(value) && REVISION_RELATIONS.some((relation) => relation === value)
}

/** Validates that a value is one of the four pair splits (`train`, `dev`, `seen`, `unseen`). */
export function isRevisionSplit(value: unknown): value is RevisionSplit {
	return isString(value) && REVISION_SPLITS.some((split) => split === value)
}

/** Validates that a value is one of the three closed-loop domain verdicts. */
export function isRevisionVerdict(value: unknown): value is RevisionVerdict {
	return isString(value) && REVISION_VERDICTS.some((verdict) => verdict === value)
}

/** Validates that a value is one of the three deterministic store operations. */
export function isRevisionOperation(value: unknown): value is RevisionOperation {
	return isString(value) && REVISION_OPERATIONS.some((operation) => operation === value)
}

/** Validates that a value is one of the four belief claim lifecycle statuses. */
export function isRevisionStatus(value: unknown): value is RevisionStatus {
	return isString(value) && REVISION_STATUSES.some((status) => status === value)
}

/** Validates that a value is one of the offline scorer fault classes. */
export function isRevisionFault(value: unknown): value is RevisionFault {
	return isString(value) && REVISION_FAULTS.some((fault) => fault === value)
}

/** Validates that a value is one of the experimental arm identifiers. */
export function isRevisionArm(value: unknown): value is RevisionArm {
	return isString(value) && REVISION_ARMS.some((arm) => arm === value)
}

/** Validates one normalized multi-document `RevisionDocument` payload. */
export function isRevisionDocument(value: unknown): value is RevisionDocument {
	return (
		isRecord(value) &&
		isNonEmptyString(value['id']) &&
		isExtractionDomain(value['domain']) &&
		isString(value['text']) &&
		isRowProvenance(value['provenance'])
	)
}

/** Validates one normalized non-abstained `RevisionRecord` value map. */
export function isRevisionRecord(value: unknown): value is RevisionRecord {
	if (
		!isRecord(value) ||
		!isFiniteNumber(value['serial']) ||
		!isRecord(value['values']) ||
		(value['reference'] !== undefined && !isFiniteNumber(value['reference']))
	) {
		return false
	}
	return Object.values(value['values']).every(isRevisionSlotValue)
}

/** Validates one unlabeled `RevisionPair` case handed to extractors. */
export function isRevisionPair(value: unknown): value is RevisionPair {
	return (
		isRecord(value) &&
		isNonEmptyString(value['id']) &&
		isExtractionDomain(value['domain']) &&
		isRevisionSplit(value['split']) &&
		isNonEmptyString(value['skeleton']) &&
		(value['decoy'] === undefined || isBoolean(value['decoy'])) &&
		isRevisionDocument(value['first']) &&
		isRevisionDocument(value['second'])
	)
}

/** Validates one offline `RevisionGold` answer entry. */
export function isRevisionGold(value: unknown): value is RevisionGold {
	return (
		isRecord(value) &&
		isNonEmptyString(value['pair']) &&
		isRevisionRelation(value['relation']) &&
		isRevisionVerdict(value['verdict']) &&
		isRecord(value['subject']) &&
		isRevisionRecord(value['first']) &&
		(value['second'] === undefined || isRevisionRecord(value['second']))
	)
}

/** Validates one single-document `RevisionAnchor` entry with serial and domain subject contract. */
export function isRevisionAnchor(value: unknown): value is RevisionAnchor {
	if (
		!isRecord(value) ||
		!isNonEmptyString(value['id']) ||
		!isExtractionDomain(value['domain']) ||
		!isFiniteNumber(value['serial']) ||
		!isRevisionVerdict(value['verdict']) ||
		!isString(value['text']) ||
		!isRowProvenance(value['provenance'])
	) {
		return false
	}
	return EXTRACTION_SUBJECT_CONTRACTS[value['domain']].is(value['subject'])
}

/** Validates the four within-split lexical shortcut sub-reports inside `RevisionAudit.local`. */
export function isRevisionLocalAudit(value: unknown): value is RevisionLocalAudit {
	return (
		isRecord(value) &&
		isRecord(value['single']) &&
		isRecord(value['pair']) &&
		isRecord(value['contrast']) &&
		isRecord(value['polarity'])
	)
}

/** Validates the combined shortcut, overlap, provenance, and marker report (`RevisionAudit`). */
export function isRevisionAudit(value: unknown): value is RevisionAudit {
	return (
		isRecord(value) &&
		isRecord(value['single']) &&
		isRecord(value['pair']) &&
		isRecord(value['reverse']) &&
		isRecord(value['contrast']) &&
		isRecord(value['polarity']) &&
		isRevisionLocalAudit(value['local']) &&
		isExtractionOverlapSummary(value['dev']) &&
		isExtractionOverlapSummary(value['seen']) &&
		isExtractionOverlapSummary(value['unseen']) &&
		isRecord(value['provenance']) &&
		isSafeInteger(value['provenance']['passed']) &&
		isSafeInteger(value['provenance']['total']) &&
		isSafeInteger(value['markers'])
	)
}

/** Validates one sealed `RevisionBundle` (`version === 4`). */
export function isRevisionBundle(value: unknown): value is RevisionBundle {
	if (
		!isRecord(value) ||
		value['version'] !== REVISION_STUDY_VERSION ||
		!isFiniteNumber(value['seed']) ||
		!isRevisionAudit(value['audit']) ||
		!isArray(value['train']) ||
		!isArray(value['dev']) ||
		!isArray(value['seen']) ||
		!isArray(value['unseen']) ||
		!isArray(value['anchors']) ||
		!isArray(value['gold'])
	) {
		return false
	}
	return (
		value['train'].every(isRevisionPair) &&
		value['dev'].every(isRevisionPair) &&
		value['seen'].every(isRevisionPair) &&
		value['unseen'].every(isRevisionPair) &&
		value['anchors'].every(isRevisionAnchor) &&
		value['gold'].every(isRevisionGold)
	)
}
