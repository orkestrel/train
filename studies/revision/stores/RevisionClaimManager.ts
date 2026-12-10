import type { FieldPath, JSONValue } from '@orkestrel/contract'
import type {
	RevisionClaim,
	RevisionClaimEntry,
	RevisionClaimInput,
	RevisionClaimManagerInterface,
	RevisionClaimQuery,
	RevisionEpisode,
	RevisionStatus,
	RevisionSupersedeInput,
} from '../types.ts'
import { isNonEmptyString, isRecord, isSafeInteger, isString } from '@orkestrel/contract'
import { checkSignal, InferError } from '@orkestrel/infer'
import {
	cloneRevisionClaim,
	cloneRevisionEpisode,
	cloneRevisionJSON,
	equalsRevisionJSON,
	formatRevisionFieldKey,
	normalizeRevisionFieldPath,
	resolveRevisionConfidence,
} from '../helpers.ts'
import { isRevisionStatus } from '../validators.ts'

/** Manages propositional belief claims, canonical conflict tracking, supersession, and grounding. */
export class RevisionClaimManager implements RevisionClaimManagerInterface {
	readonly #overwrite: boolean
	readonly #assertOpen: (operation: string) => void
	readonly #nextClaimId: () => string
	readonly #tickClock: () => number
	readonly #episodes: Map<string, RevisionEpisode>
	readonly #claims: Map<string, RevisionClaimEntry>
	readonly #slots: Map<string, string[]>

	/**
	 * Creates a managed claim table bound to its parent `RevisionStore` state maps.
	 *
	 * @param overwrite - Whether conflicting writes supersede rather than mark `'contested'`
	 * @param assertOpen - Throws `'DESTROYED'` once the parent store is destroyed
	 * @param nextClaimId - Allocates unique sequential claim identifiers
	 * @param tickClock - Advances the parent monotonic clock on committed writes
	 * @param episodes - Shared episode lookup table for grounding validation
	 * @param claims - Shared immutable claim entry map
	 * @param slots - Slot index keyed by `[subject, canonicalFieldKey]`
	 */
	constructor(
		overwrite: boolean,
		assertOpen: (operation: string) => void,
		nextClaimId: () => string,
		tickClock: () => number,
		episodes: Map<string, RevisionEpisode>,
		claims: Map<string, RevisionClaimEntry>,
		slots: Map<string, string[]>,
	) {
		this.#overwrite = overwrite
		this.#assertOpen = assertOpen
		this.#nextClaimId = nextClaimId
		this.#tickClock = tickClock
		this.#episodes = episodes
		this.#claims = claims
		this.#slots = slots
	}

	/** Inserts, corroborates, or contests/overwrites a belief claim on `(subject, field)`. */
	async add(input: RevisionClaimInput): Promise<RevisionClaim> {
		this.#assertOpen('claims.add')
		if (!isRecord(input) || !isNonEmptyString(input.subject)) {
			throw new InferError('Adding a claim requires a non-empty subject string.', {
				code: 'ARGUMENT',
			})
		}
		const path = normalizeRevisionFieldPath(input.field)
		const fieldKey = formatRevisionFieldKey(path)
		const confidence = resolveRevisionConfidence(input.confidence)
		const episodeId = this.#requireEpisode(input.episode, false)
		const value = cloneRevisionJSON(input.value, 'claim value')
		const slot = JSON.stringify([input.subject, fieldKey])
		const slotIds = this.#slots.get(slot) ?? []
		const activeEntries = slotIds
			.map((id) => this.#claims.get(id))
			.filter(
				(entry): entry is RevisionClaimEntry =>
					entry !== undefined && (entry.status === 'held' || entry.status === 'contested'),
			)
		const heldEntries = activeEntries.filter((entry) => entry.status === 'held')
		const contestedEntries = activeEntries.filter((entry) => entry.status === 'contested')
		if (this.#overwrite) {
			if (
				contestedEntries.length === 0 &&
				heldEntries.length === 1 &&
				heldEntries[0] !== undefined &&
				equalsRevisionJSON(heldEntries[0].claim.value, value)
			) {
				return this.#corroborateEntry(heldEntries[0], episodeId)
			}
			const latestPrior = activeEntries[activeEntries.length - 1]?.id
			this.#markEntries(activeEntries, 'superseded')
			return this.#insertClaim(
				slot,
				input.subject,
				path,
				value,
				confidence,
				'held',
				latestPrior,
				episodeId,
			)
		}
		if (contestedEntries.length > 0) {
			const matching = contestedEntries.find((entry) =>
				equalsRevisionJSON(entry.claim.value, value),
			)
			if (matching !== undefined) {
				return this.#corroborateEntry(matching, episodeId)
			}
			return this.#insertClaim(
				slot,
				input.subject,
				path,
				value,
				confidence,
				'contested',
				undefined,
				episodeId,
			)
		}
		if (heldEntries.length > 0) {
			const matching = heldEntries.find((entry) => equalsRevisionJSON(entry.claim.value, value))
			if (matching !== undefined) {
				return this.#corroborateEntry(matching, episodeId)
			}
			this.#markEntries(heldEntries, 'contested')
			return this.#insertClaim(
				slot,
				input.subject,
				path,
				value,
				confidence,
				'contested',
				undefined,
				episodeId,
			)
		}
		return this.#insertClaim(
			slot,
			input.subject,
			path,
			value,
			confidence,
			'held',
			undefined,
			episodeId,
		)
	}

	/** Explicitly supersedes all active/contested claims on `(subject, field)` with mandatory grounding episode. */
	async supersede(input: RevisionSupersedeInput): Promise<RevisionClaim> {
		this.#assertOpen('claims.supersede')
		if (!isRecord(input) || !isNonEmptyString(input.subject)) {
			throw new InferError('Superseding a claim requires a non-empty subject string.', {
				code: 'ARGUMENT',
			})
		}
		const path = normalizeRevisionFieldPath(input.field)
		const fieldKey = formatRevisionFieldKey(path)
		const confidence = resolveRevisionConfidence(input.confidence)
		const episodeId = this.#requireEpisode(input.episode, true)
		const value = cloneRevisionJSON(input.value, 'claim value')
		const slot = JSON.stringify([input.subject, fieldKey])
		const slotIds = this.#slots.get(slot) ?? []
		const activeEntries = slotIds
			.map((id) => this.#claims.get(id))
			.filter(
				(entry): entry is RevisionClaimEntry =>
					entry !== undefined && (entry.status === 'held' || entry.status === 'contested'),
			)
		if (activeEntries.length === 0) {
			throw new InferError('No active claim exists on target subject and field.', {
				code: 'ARGUMENT',
				context: { subject: input.subject, field: fieldKey },
			})
		}
		const latestPrior = activeEntries[activeEntries.length - 1]?.id
		this.#markEntries(activeEntries, 'superseded')
		return this.#insertClaim(
			slot,
			input.subject,
			path,
			value,
			confidence,
			'held',
			latestPrior,
			episodeId,
		)
	}

	/** Lists stored claims filtered by subject, canonical field path, status, and slice bounds. */
	async list(query?: RevisionClaimQuery): Promise<readonly RevisionClaim[]> {
		this.#assertOpen('claims.list')
		checkSignal(query?.signal, 'claim listing')
		if (query !== undefined && !isRecord(query)) {
			throw new InferError('The claim list query must be an object.', { code: 'ARGUMENT' })
		}
		if (query?.subject !== undefined && !isString(query.subject)) {
			throw new InferError('The claim list subject filter must be a string.', { code: 'ARGUMENT' })
		}
		if (query?.status !== undefined && !isRevisionStatus(query.status)) {
			throw new InferError('The claim list status filter is invalid.', { code: 'ARGUMENT' })
		}
		if (query?.offset !== undefined && (!isSafeInteger(query.offset) || query.offset < 0)) {
			throw new InferError('The claim list offset must be a non-negative safe integer.', {
				code: 'ARGUMENT',
			})
		}
		if (query?.limit !== undefined && (!isSafeInteger(query.limit) || query.limit < 0)) {
			throw new InferError('The claim list limit must be a non-negative safe integer.', {
				code: 'ARGUMENT',
			})
		}
		const filterFieldKey =
			query?.field === undefined ? undefined : formatRevisionFieldKey(query.field)
		const filtered: RevisionClaim[] = []
		for (const entry of this.#claims.values()) {
			if (query?.subject !== undefined && entry.claim.subject !== query.subject) continue
			if (query?.status !== undefined && entry.status !== query.status) continue
			if (
				filterFieldKey !== undefined &&
				formatRevisionFieldKey(entry.claim.field) !== filterFieldKey
			) {
				continue
			}
			filtered.push(cloneRevisionClaim(entry.claim, entry.status))
		}
		const offset = query?.offset ?? 0
		const sliced =
			query?.limit === undefined
				? filtered.slice(offset)
				: filtered.slice(offset, offset + query.limit)
		return Object.freeze(sliced)
	}

	/** Returns frozen episodes grounding the specified claim identifier. */
	async ground(id: string): Promise<readonly RevisionEpisode[]> {
		this.#assertOpen('claims.ground')
		if (!isNonEmptyString(id)) {
			throw new InferError('Claim grounding lookup requires a non-empty claim id.', {
				code: 'ARGUMENT',
			})
		}
		const entry = this.#claims.get(id)
		if (entry === undefined) return Object.freeze([])
		const resolved = entry.episodes
			.map((episodeId) => this.#episodes.get(episodeId))
			.filter((episode): episode is RevisionEpisode => episode !== undefined)
			.map((episode) => cloneRevisionEpisode(episode))
		return Object.freeze(resolved)
	}

	#requireEpisode(id: unknown, required: boolean): string | undefined {
		if (id === undefined) {
			if (!required) return undefined
			throw new InferError('A grounding episode id is required.', { code: 'ARGUMENT' })
		}
		if (!isNonEmptyString(id) || !this.#episodes.has(id)) {
			throw new InferError(`Unknown grounding episode "${String(id)}".`, { code: 'ARGUMENT' })
		}
		return id
	}

	#corroborateEntry(entry: RevisionClaimEntry, episodeId: string | undefined): RevisionClaim {
		if (episodeId !== undefined && !entry.episodes.includes(episodeId)) {
			this.#claims.set(
				entry.id,
				Object.freeze({
					...entry,
					episodes: Object.freeze([...entry.episodes, episodeId]),
				}),
			)
		}
		return cloneRevisionClaim(entry.claim, entry.status)
	}

	#markEntries(entries: readonly RevisionClaimEntry[], nextStatus: RevisionStatus): void {
		for (const active of entries) {
			this.#claims.set(active.id, Object.freeze({ ...active, status: nextStatus }))
		}
	}

	#insertClaim(
		slot: string,
		subject: string,
		field: FieldPath,
		value: JSONValue,
		confidence: number,
		status: RevisionStatus,
		predecessor: string | undefined,
		episodeId: string | undefined,
	): RevisionClaim {
		const id = this.#nextClaimId()
		const time = this.#tickClock()
		const claim: RevisionClaim = Object.freeze({
			id,
			subject,
			field,
			value,
			confidence,
			status,
			...(predecessor === undefined ? {} : { predecessor }),
			time,
		})
		this.#claims.set(
			id,
			Object.freeze({
				id,
				status,
				claim,
				episodes: Object.freeze(episodeId === undefined ? [] : [episodeId]),
			}),
		)
		const slotIds = this.#slots.get(slot) ?? []
		slotIds.push(id)
		this.#slots.set(slot, slotIds)
		return cloneRevisionClaim(claim, status)
	}
}
