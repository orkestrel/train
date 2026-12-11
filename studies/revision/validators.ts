import type {
	RevisionAnchor,
	RevisionArm,
	RevisionAudit,
	RevisionBundle,
	RevisionDocument,
	RevisionDocumentObservation,
	RevisionEntropy,
	RevisionFault,
	RevisionFieldCheck,
	RevisionGold,
	RevisionLocalAudit,
	RevisionMargin,
	RevisionOperation,
	RevisionPair,
	RevisionRecord,
	RevisionRelation,
	RevisionSplit,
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

/** Validates that a value is one of the five multi-document pair splits (`train`, `dev`, `seen`, `unseen`, `narrow`). */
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

/** Validates that a value is one of the offline scorer fault classes. */
export function isRevisionFault(value: unknown): value is RevisionFault {
	return isString(value) && REVISION_FAULTS.some((fault) => fault === value)
}

/** Validates that a value is one of the experimental arm identifiers. */
export function isRevisionArm(value: unknown): value is RevisionArm {
	return isString(value) && REVISION_ARMS.some((arm) => arm === value)
}

/** Validates one `RevisionMargin` summary, rejecting the legacy `abstain` / `slot` cache shape. */
export function isRevisionMargin(value: unknown): value is RevisionMargin {
	if (!isRecord(value) || 'abstain' in value || 'slot' in value) return false
	return (
		isFiniteNumber(value['mean']) &&
		isFiniteNumber(value['floor']) &&
		(value['lead'] === undefined || isFiniteNumber(value['lead'])) &&
		(value['rest'] === undefined || isFiniteNumber(value['rest'])) &&
		(value['semantic'] === undefined || isFiniteNumber(value['semantic']))
	)
}

/** Validates one `RevisionEntropy` summary, rejecting the legacy `abstain` / `slot` cache shape. */
export function isRevisionEntropy(value: unknown): value is RevisionEntropy {
	if (!isRecord(value) || 'abstain' in value || 'slot' in value) return false
	return (
		isFiniteNumber(value['mean']) &&
		isFiniteNumber(value['peak']) &&
		(value['lead'] === undefined || isFiniteNumber(value['lead'])) &&
		(value['rest'] === undefined || isFiniteNumber(value['rest'])) &&
		(value['semantic'] === undefined || isFiniteNumber(value['semantic']))
	)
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

/** Validates one repeating or conflicting pair check inside a document observation. */
export function isRevisionFieldCheck(value: unknown): value is RevisionFieldCheck {
	return (
		isRecord(value) &&
		isNonEmptyString(value['field']) &&
		isArray(value['values']) &&
		value['values'].length === 2 &&
		value['values'].every(isFiniteNumber)
	)
}

/** Validates one ground-truth per-slot numeric reading observation used for Template v3 traces. */
export function isRevisionDocumentObservation(
	value: unknown,
): value is RevisionDocumentObservation {
	if (
		!isRecord(value) ||
		!isFiniteNumber(value['serial']) ||
		(value['reference'] !== undefined && !isFiniteNumber(value['reference'])) ||
		!isRecord(value['slots']) ||
		(value['check'] !== undefined && !isRevisionFieldCheck(value['check']))
	) {
		return false
	}
	return Object.values(value['slots']).every(
		(entries) => isArray(entries) && entries.every(isFiniteNumber),
	)
}

/** Validates one offline `RevisionGold` answer entry. */
export function isRevisionGold(value: unknown): value is RevisionGold {
	if (
		!isRecord(value) ||
		!isNonEmptyString(value['pair']) ||
		!isRevisionRelation(value['relation']) ||
		!isRevisionVerdict(value['verdict']) ||
		!isRecord(value['subject']) ||
		!isRevisionRecord(value['first']) ||
		(value['second'] !== undefined && !isRevisionRecord(value['second']))
	) {
		return false
	}
	if (value['observations'] === undefined) return true
	return (
		isRecord(value['observations']) &&
		isRevisionDocumentObservation(value['observations']['first']) &&
		isRevisionDocumentObservation(value['observations']['second'])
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

/** Validates the combined shortcut, overlap, provenance, digest, and marker report (`RevisionAudit`). */
export function isRevisionAudit(value: unknown): value is RevisionAudit {
	if (
		!isRecord(value) ||
		!isRecord(value['single']) ||
		!isRecord(value['pair']) ||
		!isRecord(value['reverse']) ||
		!isRecord(value['contrast']) ||
		!isRecord(value['polarity']) ||
		!isRevisionLocalAudit(value['local']) ||
		!isExtractionOverlapSummary(value['dev']) ||
		!isExtractionOverlapSummary(value['seen']) ||
		!isExtractionOverlapSummary(value['unseen']) ||
		!isExtractionOverlapSummary(value['narrow']) ||
		!isExtractionOverlapSummary(value['partition']) ||
		!isRecord(value['digests']) ||
		!isRecord(value['provenance']) ||
		!isSafeInteger(value['provenance']['passed']) ||
		!isSafeInteger(value['provenance']['total']) ||
		!isSafeInteger(value['markers'])
	) {
		return false
	}
	const digests = value['digests']
	return REVISION_SPLITS.every((split) => {
		const entry = digests[split]
		return isString(entry) && /^[0-9a-f]{64}$/u.test(entry)
	})
}

/** Validates one sealed `RevisionBundle` (`version === 5`). */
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
		!isArray(value['narrow']) ||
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
		value['narrow'].every(isRevisionPair) &&
		value['anchors'].every(isRevisionAnchor) &&
		value['gold'].every(isRevisionGold)
	)
}
