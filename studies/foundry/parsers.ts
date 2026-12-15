import type {
	FoundryManifest,
	FoundryObservation,
	FoundryPolicy,
	FoundryReceipt,
	FoundryRecord,
	FoundryTombstone,
} from './types.ts'
import { isString, parseJSON } from '@orkestrel/contract'
import {
	isFoundryManifest,
	isFoundryObservation,
	isFoundryPolicy,
	isFoundryReceipt,
	isFoundryRecord,
	isFoundryTombstone,
} from './validators.ts'

/**
 * Decodes an optional JSON string input and narrows it through a strict Foundry guard.
 */
export function parseFoundryValue<T>(
	value: unknown,
	guard: (candidate: unknown) => candidate is T,
): T | undefined {
	const decoded = isString(value) ? parseJSON(value) : value
	return guard(decoded) ? decoded : undefined
}

/**
 * Parses an unknown record or JSON string as a strict {@link FoundryRecord}, returning `undefined`
 * when decoding or contract validation fails.
 */
export function parseFoundryRecord(value: unknown): FoundryRecord | undefined {
	return parseFoundryValue(value, isFoundryRecord)
}

/**
 * Parses an unknown value or JSON string as a strict {@link FoundryObservation}.
 */
export function parseFoundryObservation(value: unknown): FoundryObservation | undefined {
	return parseFoundryValue(value, isFoundryObservation)
}

/**
 * Parses an unknown value or JSON string as a strict {@link FoundryTombstone}.
 */
export function parseFoundryTombstone(value: unknown): FoundryTombstone | undefined {
	return parseFoundryValue(value, isFoundryTombstone)
}

/**
 * Parses an unknown value or JSON string as a strict {@link FoundryPolicy}.
 */
export function parseFoundryPolicy(value: unknown): FoundryPolicy | undefined {
	return parseFoundryValue(value, isFoundryPolicy)
}

/**
 * Parses an unknown value or JSON string as a strict {@link FoundryManifest}.
 */
export function parseFoundryManifest(value: unknown): FoundryManifest | undefined {
	return parseFoundryValue(value, isFoundryManifest)
}

/**
 * Parses an unknown value or JSON string as a strict {@link FoundryReceipt}.
 */
export function parseFoundryReceipt(value: unknown): FoundryReceipt | undefined {
	return parseFoundryValue(value, isFoundryReceipt)
}
