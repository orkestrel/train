import type { FunnelRowSet, LedgerThreshold } from '@orkestrel/agent'
import { FUNNEL_ROWS } from '@orkestrel/agent'

/** Holds the default Stage-0 16M prompt window limit in tokens. */
export const FUNNEL_STUDY_EXTRACTION_WINDOW = 864

/** Holds canonical JSON fallback responses returned when all funnel stages exhaust. */
export const FUNNEL_STUDY_FALLBACKS: Readonly<{
	readonly extraction: string
	readonly finqa: string
}> = Object.freeze({
	extraction: '{"abstain":true,"reason":"exhausted"}',
	finqa: '{"abstain":true,"reason":"exhausted"}',
})

/** Supplies deterministic `LedgerThreshold` cutoffs used by `createFunnelStudyJudge`. */
export const FUNNEL_STUDY_LEDGER_THRESHOLDS: LedgerThreshold = Object.freeze({
	category: 0.7,
	topic: 0.7,
	amends: 0.8,
	supersedes: 0.85,
	correction: 0.6,
})

/** Holds the default borderline confidence half-width passed into `createLedgerBand`. */
export const FUNNEL_STUDY_LEDGER_MARGIN = 0.1

/**
 * Inserts the opt-in `refine-refuse` transition between `FUNNEL_ROWS.after.slice(0, 5)` and `.slice(5)`
 * so `accept`, terminal `conflict`/`fault`, and existing escalation order stay intact.
 */
export const FUNNEL_STUDY_REFINE_ROWS: FunnelRowSet = Object.freeze({
	before: FUNNEL_ROWS.before,
	after: Object.freeze([
		...FUNNEL_ROWS.after.slice(0, 5),
		Object.freeze({
			id: 'refine-refuse',
			outcome: 'refuse',
			last: false,
			follows: true,
			action: 'refine',
			cause: 'unsupported',
		}),
		...FUNNEL_ROWS.after.slice(5),
	]),
})
