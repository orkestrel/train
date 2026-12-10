import type { ExtractionDomain, ExtractionNumberScanner } from '../extraction/index.ts'
import type { RevisionParseResult, RevisionWire } from './types.ts'
import { THINK_CLOSE } from '@orkestrel/agent'
import { isString, parseJSON } from '@orkestrel/contract'
import { REVISION_WIRE_CONTRACTS } from './contracts.ts'
import { buildRevisionRecordFromWire, checkRevisionWireGrounding } from './helpers.ts'

/** Parses raw completion text (with optional `</think>` prefix) into a `RevisionWire` record. */
export function parseRevisionWire(domain: ExtractionDomain, raw: string): RevisionWire | undefined {
	if (!isString(raw)) return undefined
	const closeIdx = raw.lastIndexOf(THINK_CLOSE)
	const jsonSlice = (closeIdx >= 0 ? raw.slice(closeIdx + THINK_CLOSE.length) : raw).trim()
	if (jsonSlice.length === 0) return undefined
	try {
		const parsed = parseJSON(jsonSlice)
		const contract = REVISION_WIRE_CONTRACTS[domain]
		if (contract.is(parsed)) return parsed
	} catch {
		return undefined
	}
	return undefined
}

/**
 * Parses and verifies one extracted JSON record against `REVISION_WIRE_CONTRACTS[domain]` and
 * partial-document numeric grounding through `checkRevisionWireGrounding`.
 */
export function parseRevisionRecord(
	domain: ExtractionDomain,
	raw: string,
	documentText: string,
	scan: ExtractionNumberScanner,
): RevisionParseResult {
	const wire = parseRevisionWire(domain, raw)
	if (wire === undefined) {
		return Object.freeze({
			grounding: Object.freeze({ valid: false, abstained: false, faults: Object.freeze([]) }),
			abstained: false,
			valid: false,
		})
	}
	const checked = checkRevisionWireGrounding(domain, wire, documentText, scan)
	if (!checked.valid || wire.abstain) {
		return Object.freeze({
			grounding: checked.grounding,
			abstained: wire.abstain,
			valid: checked.valid,
		})
	}
	const record = buildRevisionRecordFromWire(domain, wire)
	if (record === undefined) {
		return Object.freeze({
			grounding: Object.freeze({
				valid: false,
				abstained: false,
				faults: checked.grounding.faults,
			}),
			abstained: false,
			valid: false,
		})
	}
	return Object.freeze({
		record,
		grounding: checked.grounding,
		abstained: false,
		valid: true,
	})
}
