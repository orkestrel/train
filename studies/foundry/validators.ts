import type {
	FoundryAdmission,
	FoundryChunk,
	FoundryManifest,
	FoundryObservation,
	FoundryPolicy,
	FoundryReason,
	FoundryReceipt,
	FoundryRecord,
	FoundryTombstone,
} from './types.ts'
import {
	holds,
	isArray,
	isFiniteNumber,
	isRecord,
	isSafeInteger,
	isString,
	literalOf,
} from '@orkestrel/contract'
import {
	FOUNDRY_CAUSES,
	FOUNDRY_DIGEST_PATTERN,
	FOUNDRY_FORMATS,
	FOUNDRY_HYGIENE,
	FOUNDRY_OPERATIONS,
	FOUNDRY_ORIGINS,
	FOUNDRY_REVOCATIONS,
	FOUNDRY_SCOPES,
	FOUNDRY_TIERS,
	FOUNDRY_TRACKS,
} from './constants.ts'
import { FOUNDRY_CONTRACTS } from './contracts.ts'

const isFoundryCause = literalOf(FOUNDRY_CAUSES)

function isFoundryDigestString(value: unknown): value is string {
	return isString(value) && FOUNDRY_DIGEST_PATTERN.test(value)
}

function isFoundryReasonEntry(value: unknown): value is FoundryReason {
	if (!isRecord(value) || !isFoundryCause(value['cause'])) {
		return false
	}
	const scorer = value['scorer']
	const metric = value['metric']
	const val = value['value']
	if (scorer !== undefined && (!isString(scorer) || scorer.length === 0)) return false
	if (metric !== undefined && (!isString(metric) || metric.length === 0)) return false
	return val === undefined || isFiniteNumber(val)
}

/** Checks whether a value is a declared `FoundryTrack` literal. */
export const isFoundryTrack = literalOf(FOUNDRY_TRACKS)

/** Checks whether a value is a declared `FoundryScope` literal. */
export const isFoundryScope = literalOf(FOUNDRY_SCOPES)

/** Checks whether a value is a declared `FoundryOrigin` literal. */
export const isFoundryOrigin = literalOf(FOUNDRY_ORIGINS)

/** Checks whether a value is a declared `FoundryOperation` literal. */
export const isFoundryOperation = literalOf(FOUNDRY_OPERATIONS)

/** Checks whether a value is a declared `FoundryFormat` literal. */
export const isFoundryFormat = literalOf(FOUNDRY_FORMATS)

/** Checks whether a value is a declared `FoundryTier` literal. */
export const isFoundryTier = literalOf(FOUNDRY_TIERS)

/** Checks whether a value is a declared `FoundryHygiene` literal. */
export const isFoundryHygiene = literalOf(FOUNDRY_HYGIENE)

/** Checks whether a value is a declared `FoundryRevocation` literal. */
export const isFoundryRevocation = literalOf(FOUNDRY_REVOCATIONS)

/** Checks whether a value conforms strictly to `FoundryRecord`. */
export function isFoundryRecord(value: unknown): value is FoundryRecord {
	return FOUNDRY_CONTRACTS.record.is(value)
}

/** Checks whether a value conforms strictly to `FoundryObservation`. */
export function isFoundryObservation(value: unknown): value is FoundryObservation {
	return FOUNDRY_CONTRACTS.observation.is(value)
}

/** Checks whether a value conforms strictly to `FoundryTombstone`. */
export function isFoundryTombstone(value: unknown): value is FoundryTombstone {
	return FOUNDRY_CONTRACTS.tombstone.is(value)
}

/** Checks whether a value conforms strictly to `FoundryPolicy`. */
export function isFoundryPolicy(value: unknown): value is FoundryPolicy {
	return FOUNDRY_CONTRACTS.policy.is(value)
}

/** Checks whether a value conforms strictly to `FoundryChunk`. */
export function isFoundryChunk(value: unknown): value is FoundryChunk {
	return FOUNDRY_CONTRACTS.chunk.is(value)
}

/** Checks whether a value conforms strictly to `FoundryReceipt`. */
export function isFoundryReceipt(value: unknown): value is FoundryReceipt {
	return FOUNDRY_CONTRACTS.receipt.is(value)
}

/** Checks whether a value conforms strictly to `FoundryAdmission`. */
export function isFoundryAdmission(value: unknown): value is FoundryAdmission {
	return holds(() => {
		if (!isRecord(value)) return false
		if (!isFoundryDigestString(value['record']) || !isFoundryDigestString(value['policy'])) {
			return false
		}
		const tier = value['tier']
		if (tier !== undefined && !isFoundryTier(tier)) return false
		const reasons = value['reasons']
		if (!isArray(reasons)) return false
		for (let i = 0; i < reasons.length; i += 1) {
			if (!isFoundryReasonEntry(reasons[i])) return false
		}
		return true
	})
}

/** Checks whether a value conforms strictly to `FoundryManifest`. */
export function isFoundryManifest(value: unknown): value is FoundryManifest {
	return holds(() => {
		if (!isRecord(value)) return false
		if (
			!isFoundryDigestString(value['digest']) ||
			!isFoundryDigestString(value['policy']) ||
			!isFoundryDigestString(value['tokenizer'])
		) {
			return false
		}
		if (!isSafeInteger(value['seed']) || value['seed'] < 0) return false
		const chunks = value['chunks']
		const overlaps = value['overlaps']
		if (!isArray(chunks) || !isArray(overlaps)) return false
		for (let i = 0; i < chunks.length; i += 1) {
			if (!isFoundryChunk(chunks[i])) return false
		}
		for (let i = 0; i < overlaps.length; i += 1) {
			if (!isRecord(overlaps[i])) return false
		}
		return true
	})
}
