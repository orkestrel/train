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

function decodeParseInput(value: unknown): unknown {
	return isString(value) ? parseJSON(value) : value
}

/**
 * Parses an unknown record or JSON string as a strict {@link FoundryRecord}, returning `undefined`
 * when decoding or contract validation fails.
 */
export function parseFoundryRecord(value: unknown): FoundryRecord | undefined {
	const decoded = decodeParseInput(value)
	return isFoundryRecord(decoded) ? decoded : undefined
}

/**
 * Parses an unknown value or JSON string as a strict {@link FoundryObservation}.
 */
export function parseFoundryObservation(value: unknown): FoundryObservation | undefined {
	const decoded = decodeParseInput(value)
	return isFoundryObservation(decoded) ? decoded : undefined
}

/**
 * Parses an unknown value or JSON string as a strict {@link FoundryTombstone}.
 */
export function parseFoundryTombstone(value: unknown): FoundryTombstone | undefined {
	const decoded = decodeParseInput(value)
	return isFoundryTombstone(decoded) ? decoded : undefined
}

/**
 * Parses an unknown value or JSON string as a strict {@link FoundryPolicy}.
 */
export function parseFoundryPolicy(value: unknown): FoundryPolicy | undefined {
	const decoded = decodeParseInput(value)
	return isFoundryPolicy(decoded) ? decoded : undefined
}

/**
 * Parses an unknown value or JSON string as a strict {@link FoundryManifest}.
 */
export function parseFoundryManifest(value: unknown): FoundryManifest | undefined {
	const decoded = decodeParseInput(value)
	return isFoundryManifest(decoded) ? decoded : undefined
}

/**
 * Parses an unknown value or JSON string as a strict {@link FoundryReceipt}.
 */
export function parseFoundryReceipt(value: unknown): FoundryReceipt | undefined {
	const decoded = decodeParseInput(value)
	return isFoundryReceipt(decoded) ? decoded : undefined
}
