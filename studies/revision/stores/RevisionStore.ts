import type {
	RevisionClaimEntry,
	RevisionClaimManagerInterface,
	RevisionEpisode,
	RevisionEpisodeManagerInterface,
	RevisionRecall,
	RevisionRecallQuery,
	RevisionStoreInterface,
	RevisionStoreOptions,
} from '../types.ts'
import {
	defaultOption,
	isArray,
	isBoolean,
	isNonEmptyString,
	isRecord,
	isSafeInteger,
	resolveOptions,
} from '@orkestrel/contract'
import { checkSignal, InferError } from '@orkestrel/infer'
import { cloneRevisionClaim } from '../helpers.ts'
import { RevisionClaimManager } from './RevisionClaimManager.ts'
import { RevisionEpisodeManager } from './RevisionEpisodeManager.ts'

/**
 * Provides the pure-TypeScript in-memory reference belief store aligned with the
 * `@orkestrel/memory@0.0.3` contract (`claims`, `episodes`, `recall`, `overwrite`).
 */
export class RevisionStore implements RevisionStoreInterface {
	readonly #overwrite: boolean
	readonly #episodes = new Map<string, RevisionEpisode>()
	readonly #claims = new Map<string, RevisionClaimEntry>()
	readonly #slots = new Map<string, string[]>()
	readonly #state = { episode: 0, claim: 0, clock: 0, destroyed: false }
	readonly #claimManager: RevisionClaimManagerInterface
	readonly #episodeManager: RevisionEpisodeManagerInterface

	/**
	 * Creates a belief revision store with explicit contradiction tracking (`overwrite: false` default)
	 * or destructive latest-wins overwrite semantics (`overwrite: true`).
	 *
	 * @param options - Optional store configuration (`{ overwrite }`)
	 */
	constructor(options?: RevisionStoreOptions) {
		const resolved = resolveOptions(
			options ?? {},
			{
				overwrite: defaultOption(isBoolean, false),
			},
			{
				door: 'RevisionStore',
				refuse: () =>
					new InferError('The RevisionStore overwrite option must be a boolean.', {
						code: 'ARGUMENT',
					}),
			},
		)
		this.#overwrite = resolved.overwrite
		this.#claimManager = new RevisionClaimManager(
			this.#overwrite,
			(op) => this.#assertOpen(op),
			() => this.#nextClaimId(),
			() => this.#tickClock(),
			this.#episodes,
			this.#claims,
			this.#slots,
		)
		this.#episodeManager = new RevisionEpisodeManager(
			(op) => this.#assertOpen(op),
			() => this.#nextEpisodeId(),
			() => this.#tickClock(),
			this.#episodes,
		)
	}

	/** Reports whether conflicting writes destructively overwrite prior held claims. */
	get overwrite(): boolean {
		return this.#overwrite
	}

	/** Exposes the propositional claim manager interface. */
	get claims(): RevisionClaimManagerInterface {
		return this.#claimManager
	}

	/** Exposes the episodic event manager interface. */
	get episodes(): RevisionEpisodeManagerInterface {
		return this.#episodeManager
	}

	/** Recalls active `'held'` and conflicting `'contested'` claims across requested subjects. */
	async recall(query: RevisionRecallQuery): Promise<RevisionRecall> {
		this.#assertOpen('recall')
		if (!isRecord(query) || !isArray(query.subjects) || !query.subjects.every(isNonEmptyString)) {
			throw new InferError('The recall query subjects must be non-empty strings.', {
				code: 'ARGUMENT',
			})
		}
		checkSignal(query.signal, 'claim recall')
		if (query.limit !== undefined && (!isSafeInteger(query.limit) || query.limit < 0)) {
			throw new InferError('The recall limit must be a non-negative safe integer.', {
				code: 'ARGUMENT',
			})
		}
		const uniqueSubjects = [...new Set(query.subjects)]
		const subjectSet = new Set(uniqueSubjects)
		const allActive = [...this.#claims.values()]
			.filter(
				(entry) =>
					subjectSet.has(entry.claim.subject) &&
					(entry.status === 'held' || entry.status === 'contested'),
			)
			.map((entry) => cloneRevisionClaim(entry.claim, entry.status))
		const limit = query.limit ?? allActive.length
		const truncated = allActive.length > limit
		const visible = truncated ? allActive.slice(0, limit) : allActive
		const heldClaims = visible.filter((claim) => claim.status === 'held')
		const contestedClaims = visible.filter((claim) => claim.status === 'contested')
		const hasHiddenContested = allActive.some((claim) => claim.status === 'contested')
		return Object.freeze({
			subjects: Object.freeze(uniqueSubjects),
			claims: Object.freeze(heldClaims),
			contested: Object.freeze(contestedClaims),
			partial: hasHiddenContested || truncated,
			truncated,
		})
	}

	/** Releases all stored claims, episodes, and indexes idempotently. */
	async destroy(): Promise<void> {
		if (this.#state.destroyed) return
		this.#episodes.clear()
		this.#claims.clear()
		this.#slots.clear()
		this.#state.destroyed = true
	}

	#assertOpen(operation: string): void {
		if (this.#state.destroyed) {
			throw new InferError(`Cannot execute "${operation}" on a destroyed RevisionStore.`, {
				code: 'DESTROYED',
				context: { operation },
			})
		}
	}

	#nextEpisodeId(): string {
		while (this.#episodes.has(`ep-${this.#state.episode + 1}`)) {
			this.#state.episode += 1
		}
		this.#state.episode += 1
		return `ep-${this.#state.episode}`
	}

	#nextClaimId(): string {
		this.#state.claim += 1
		return `cl-${this.#state.claim}`
	}

	#tickClock(): number {
		this.#state.clock += 1
		return this.#state.clock
	}
}
