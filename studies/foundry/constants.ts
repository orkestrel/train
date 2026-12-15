import type { FoundryScope, FoundryTier, FoundryTrack } from './types.ts'

/** Lists supported Foundry curation tracks (`symbolic` vs `language`). */
export const FOUNDRY_TRACKS = Object.freeze(['symbolic', 'language'] as const)

/** Lists supported dataset admission scopes (`sovereign`, `adapter`, `evaluation`). */
export const FOUNDRY_SCOPES = Object.freeze(['sovereign', 'adapter', 'evaluation'] as const)

/** Lists supported provenance origins (`symbolic`, `human`, `model`). */
export const FOUNDRY_ORIGINS = Object.freeze(['symbolic', 'human', 'model'] as const)

/** Lists supported curation transform operations (`import`, `clean`, `rewrite`, `paraphrase`). */
export const FOUNDRY_OPERATIONS = Object.freeze([
	'import',
	'clean',
	'rewrite',
	'paraphrase',
] as const)

/** Lists single-word structural text formats shared with `@orkestrel/brief`. */
export const FOUNDRY_FORMATS = Object.freeze([
	'prose',
	'brief',
	'list',
	'table',
	'record',
	'dialogue',
] as const)

/** Lists quality admission tiers ordered highest-to-lowest precedence. */
export const FOUNDRY_TIERS = Object.freeze(['verified', 'audited', 'synthetic'] as const)

/** Lists deterministic hygiene defect dimensions scanned during ingest and admission. */
export const FOUNDRY_HYGIENE = Object.freeze([
	'empty',
	'mojibake',
	'control',
	'markup',
	'boilerplate',
	'repetition',
	'truncation',
	'spacing',
	'foreign',
	'marker',
	'leak',
] as const)

/** Lists append-only tombstone revocation reasons. */
export const FOUNDRY_REVOCATIONS = Object.freeze([
	'takedown',
	'licence',
	'burned',
	'defect',
] as const)

/** Lists structured admission cause codes. */
export const FOUNDRY_CAUSES = Object.freeze([
	'licence',
	'lineage',
	'tombstone',
	'origin',
	'unread',
	'bar',
] as const)

/** Lists structured `FoundryError` codes. */
export const FOUNDRY_ERROR_CODES = Object.freeze([
	'ARGUMENT',
	'DIGEST',
	'LINEAGE',
	'QUOTA',
	'LEAK',
	'LOOK',
] as const)

/** Bounds allowed tier mix share `[floor, ceiling]` per curation track. */
export const FOUNDRY_SHARES: Readonly<
	Record<FoundryTrack, Readonly<Record<FoundryTier, readonly [floor: number, ceiling: number]>>>
> = Object.freeze({
	symbolic: Object.freeze({
		verified: Object.freeze([0.8, 1] as const),
		audited: Object.freeze([0, 0.2] as const),
		synthetic: Object.freeze([0, 0.2] as const),
	}),
	language: Object.freeze({
		verified: Object.freeze([0.3, 0.4] as const),
		audited: Object.freeze([0, 0.6] as const),
		synthetic: Object.freeze([0, 0.15] as const),
	}),
})

/** Holds the maximum sealed looks permitted per Foundry evaluation suite (`Ledger B`). */
export const FOUNDRY_LOOK_LIMIT = 2

/** Holds the short hexadecimal width used when rendering stable Foundry record identifiers. */
export const FOUNDRY_ID_WIDTH = 16

/** Lists permissive SPDX identifiers eligible for `sovereign` scratch training. */
export const FOUNDRY_SOVEREIGN_LICENCES: readonly string[] = Object.freeze([
	'Apache-2.0',
	'BSD-2-Clause',
	'BSD-3-Clause',
	'CC-BY-4.0',
	'CC0-1.0',
	'ISC',
	'MIT',
	'Unlicense',
])

/** Lists copyleft SPDX identifiers restricted to `adapter` scope (excluded from `sovereign`). */
export const FOUNDRY_ADAPTER_LICENCES: readonly string[] = Object.freeze([
	'CC-BY-SA-4.0',
	'GPL-3.0-only',
	'LGPL-3.0-only',
	'MPL-2.0',
])

/** Maps each known Foundry licence scope to its precedence rank (`evaluation < adapter < sovereign`). */
export const FOUNDRY_SCOPE_RANKS: Readonly<Record<FoundryScope, number>> = Object.freeze({
	evaluation: 0,
	adapter: 1,
	sovereign: 2,
})

/** Matches lowercase 64-character hexadecimal SHA-256 Foundry digests. */
export const FOUNDRY_DIGEST_PATTERN = /^[0-9a-f]{64}$/u

/** Matches `YYYY-MM-DD` ISO calendar dates recorded in Foundry metadata. */
export const FOUNDRY_DATE_PATTERN = /^\d{4}-\d{2}-\d{2}$/u
