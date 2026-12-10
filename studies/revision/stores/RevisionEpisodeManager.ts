import type {
	RevisionEpisode,
	RevisionEpisodeInput,
	RevisionEpisodeManagerInterface,
} from '../types.ts'
import { isNonEmptyString, isRecord } from '@orkestrel/contract'
import { InferError } from '@orkestrel/infer'
import { cloneRevisionEpisode, cloneRevisionJSON } from '../helpers.ts'

/** Manages append-only episodic event persistence with pre-mutation payload validation. */
export class RevisionEpisodeManager implements RevisionEpisodeManagerInterface {
	readonly #assertOpen: (operation: string) => void
	readonly #nextEpisodeId: () => string
	readonly #tickClock: () => number
	readonly #episodes: Map<string, RevisionEpisode>

	/**
	 * Creates a managed episode store bound to its parent `RevisionStore` lifecycle hooks.
	 *
	 * @param assertOpen - Throws `'DESTROYED'` once the parent store is destroyed
	 * @param nextEpisodeId - Allocates unique sequential episode identifiers
	 * @param tickClock - Advances the parent monotonic clock only after validation succeeds
	 * @param episodes - Shared episode table keyed by episode id
	 */
	constructor(
		assertOpen: (operation: string) => void,
		nextEpisodeId: () => string,
		tickClock: () => number,
		episodes: Map<string, RevisionEpisode>,
	) {
		this.#assertOpen = assertOpen
		this.#nextEpisodeId = nextEpisodeId
		this.#tickClock = tickClock
		this.#episodes = episodes
	}

	/** Validates and records one immutable episodic event, rejecting duplicate explicit ids. */
	async add(input: RevisionEpisodeInput): Promise<RevisionEpisode> {
		this.#assertOpen('episodes.add')
		if (!isRecord(input) || !isNonEmptyString(input.session) || !isNonEmptyString(input.category)) {
			throw new InferError('An episode requires non-empty session and category strings.', {
				code: 'ARGUMENT',
			})
		}
		if (input.id !== undefined) {
			if (!isNonEmptyString(input.id)) {
				throw new InferError('The explicit episode id must be a non-empty string.', {
					code: 'ARGUMENT',
				})
			}
			if (this.#episodes.has(input.id)) {
				throw new InferError(`Episode "${input.id}" already exists.`, {
					code: 'RECORD',
					context: { id: input.id },
				})
			}
		}
		const payload = cloneRevisionJSON(input.payload, 'episode payload')
		const id = input.id ?? this.#nextEpisodeId()
		const time = this.#tickClock()
		const episode: RevisionEpisode = Object.freeze({
			id,
			session: input.session,
			category: input.category,
			payload,
			time,
		})
		this.#episodes.set(id, episode)
		return cloneRevisionEpisode(episode)
	}
}
