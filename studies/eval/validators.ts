import type { DevRead, TransparencyCard } from './types.ts'
import { holds, matchesISOInstant } from '@orkestrel/contract'
import { DEV_READ_CONTRACT, TRANSPARENCY_CARD_CONTRACT } from './contracts.ts'
import { scanTransparencyCard } from './helpers.ts'

/** Checks whether a value has the structure of a card, without checking the claims it makes. */
export function isCardStructure(value: unknown): value is TransparencyCard {
	return holds(() => TRANSPARENCY_CARD_CONTRACT.is(value))
}

/** Checks whether a value is a card with consistent claims, no small sealed cell, and its own digest. */
export function isTransparencyCard(value: unknown): value is TransparencyCard {
	return holds(() => scanTransparencyCard(value).length === 0)
}

/** Checks whether a value is one dev-read ledger line. */
export function isDevRead(value: unknown): value is DevRead {
	return holds(() => DEV_READ_CONTRACT.is(value) && matchesISOInstant(value.time))
}
