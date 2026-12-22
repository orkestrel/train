import type { TransparencyCard } from './types.ts'
import { parseJSON } from '@orkestrel/contract'
import { isTransparencyCard } from './validators.ts'

/** Parses card JSON text, or returns `undefined` when the text is not an admitted card. */
export function parseTransparencyCard(text: string): TransparencyCard | undefined {
	const value = parseJSON(text)
	return isTransparencyCard(value) ? value : undefined
}
