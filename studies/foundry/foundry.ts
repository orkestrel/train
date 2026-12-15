import type { Digest } from '@orkestrel/infer'
import type {
	FoundryAdmission,
	FoundryChunk,
	FoundryChunkOptions,
	FoundryInterface,
	FoundryObservation,
	FoundryOptions,
	FoundryPolicy,
	FoundryRecord,
	FoundryScorerInterface,
	FoundryTombstone,
} from './types.ts'
import { isArray, isString } from '@orkestrel/contract'
import { FOUNDRY_DATE_PATTERN, FOUNDRY_DIGEST_PATTERN } from './constants.ts'
import { FoundryError } from './errors.ts'
import {
	buildChunk,
	collectLineage,
	computeAdmission,
	computePolicyDigest,
	computeRecordDigest,
} from './helpers.ts'
import { HygieneScorer } from './scorers.ts'
import {
	isFoundryObservation,
	isFoundryPolicy,
	isFoundryRecord,
	isFoundryTombstone,
} from './validators.ts'

/**
 * Implements content-addressed corpus ingestion, scorer attachment, append-only tombstone
 * revocation, admission evaluation, and deterministic chunk assembly.
 */
export class Foundry implements FoundryInterface {
	readonly policy: FoundryPolicy
	readonly #date: string
	readonly #scorers: readonly FoundryScorerInterface[]
	readonly #records = new Map<Digest, FoundryRecord>()
	readonly #observations = new Map<Digest, FoundryObservation[]>()
	readonly #tombstones = new Map<Digest, FoundryTombstone[]>()
	readonly #tokenCounts = new Map<Digest, number>()
	readonly #policyDigestState: { value: Digest | undefined } = { value: undefined }

	constructor(options: FoundryOptions) {
		if (!isFoundryPolicy(options.policy)) {
			throw new FoundryError('Foundry policy failed contract validation.', { code: 'ARGUMENT' })
		}
		if (!isString(options.date) || !FOUNDRY_DATE_PATTERN.test(options.date)) {
			throw new FoundryError('Foundry date must follow YYYY-MM-DD.', {
				code: 'ARGUMENT',
				context: { date: options.date },
			})
		}
		if (options.scorers !== undefined && !isArray(options.scorers)) {
			throw new FoundryError('Foundry scorers must be an array.', { code: 'ARGUMENT' })
		}
		this.policy = options.policy
		this.#date = options.date
		this.#scorers = Object.freeze(
			options.scorers && options.scorers.length > 0 ? [...options.scorers] : [new HygieneScorer()],
		)
	}

	/** Retrieves an immutable record by digest, if stored. */
	record(id: Digest): FoundryRecord | undefined {
		return this.#records.get(id)
	}

	/** Returns all stored records in insertion order. */
	records(): readonly FoundryRecord[] {
		return Object.freeze([...this.#records.values()])
	}

	/**
	 * Verifies content digest and lineage references, then stores `record` if not already present.
	 */
	async add(record: FoundryRecord): Promise<boolean> {
		if (!isFoundryRecord(record)) {
			throw new FoundryError('Invalid FoundryRecord supplied to Foundry.add().', {
				code: 'ARGUMENT',
			})
		}
		const { id, ...input } = record
		const computed = await computeRecordDigest(input)
		if (computed !== id) {
			throw new FoundryError(`FoundryRecord digest mismatch: expected ${computed}, got ${id}.`, {
				code: 'DIGEST',
				context: { expected: computed, actual: id },
			})
		}
		if (record.parent !== undefined && !this.#records.has(record.parent) && record.parent !== id) {
			throw new FoundryError(`Missing parent record ${record.parent} for ${id}.`, {
				code: 'LINEAGE',
				context: { id, parent: record.parent },
			})
		}
		if (this.#records.has(id)) {
			return false
		}
		this.#records.set(id, Object.freeze(record))
		const approxTokens = Math.max(
			1,
			Math.ceil(((record.prompt?.length ?? 0) + record.completion.length) / 4),
		)
		this.#tokenCounts.set(id, approxTokens)
		return true
	}

	/** Attaches a precomputed scorer observation to its target record if stored. */
	observe(observation: FoundryObservation): boolean {
		if (!isFoundryObservation(observation)) {
			throw new FoundryError('Invalid FoundryObservation supplied to observe().', {
				code: 'ARGUMENT',
			})
		}
		if (!this.#records.has(observation.record)) {
			return false
		}
		const list = this.#observations.get(observation.record) ?? []
		list.push(Object.freeze(observation))
		this.#observations.set(observation.record, list)
		const tokenMetric = observation.metrics['tokens.total']
		if (typeof tokenMetric === 'number' && Number.isSafeInteger(tokenMetric) && tokenMetric > 0) {
			this.#tokenCounts.set(observation.record, tokenMetric)
		}
		return true
	}

	/** Records an immutable tombstone revocation against `tombstone.record`. */
	revoke(tombstone: FoundryTombstone): boolean {
		if (!isFoundryTombstone(tombstone)) {
			throw new FoundryError('Invalid FoundryTombstone supplied to revoke().', {
				code: 'ARGUMENT',
			})
		}
		const list = this.#tombstones.get(tombstone.record) ?? []
		list.push(Object.freeze(tombstone))
		this.#tombstones.set(tombstone.record, list)
		return true
	}

	/** Runs every registered scorer against stored record `id` and records the resulting observations. */
	async score(id: Digest): Promise<readonly FoundryObservation[]> {
		const target = this.#records.get(id)
		if (target === undefined) {
			throw new FoundryError(`Unknown record digest ${id}.`, {
				code: 'ARGUMENT',
				context: { id },
			})
		}
		const emitted: FoundryObservation[] = []
		for (const scorer of this.#scorers) {
			const res = await scorer.score(target)
			const obs: FoundryObservation = Object.freeze({
				record: id,
				scorer: scorer.name,
				version: scorer.version,
				config: scorer.config,
				date: this.#date,
				metrics: res.metrics,
				findings: res.findings,
			})
			this.observe(obs)
			emitted.push(obs)
		}
		return Object.freeze(emitted)
	}

	/** Evaluates and returns deterministic admission for stored record `id`. */
	async admit(id: Digest): Promise<FoundryAdmission> {
		if (!FOUNDRY_DIGEST_PATTERN.test(id)) {
			throw new FoundryError('Record digest must be a lowercase 64-hex SHA-256 string.', {
				code: 'ARGUMENT',
				context: { id },
			})
		}
		const target = this.#records.get(id)
		if (target === undefined) {
			throw new FoundryError(`Unknown record digest ${id}.`, {
				code: 'ARGUMENT',
				context: { id },
			})
		}
		if (this.#policyDigestState.value === undefined) {
			this.#policyDigestState.value = await computePolicyDigest(this.policy)
		}
		const chain = collectLineage(id, (lookupId) => this.#records.get(lookupId))
		const tombstones: FoundryTombstone[] = []
		for (const item of chain) {
			const entries = this.#tombstones.get(item.id)
			if (entries !== undefined) tombstones.push(...entries)
		}
		const observations = this.#observations.get(id) ?? []
		return computeAdmission(
			target,
			this.policy,
			{ ancestors: chain, observations, tombstones },
			this.#policyDigestState.value,
		)
	}

	/** Evaluates admission across stored records and assembles one deterministic training chunk. */
	async assemble(options: FoundryChunkOptions): Promise<FoundryChunk> {
		const candidates = []
		for (const rec of this.#records.values()) {
			const decision = await this.admit(rec.id)
			if (decision.tier === undefined) continue
			candidates.push({
				record: rec.id,
				tier: decision.tier,
				tokens: this.#tokenCounts.get(rec.id) ?? 1,
				...(rec.group !== undefined ? { group: rec.group } : {}),
			})
		}
		return buildChunk(candidates, this.policy, options)
	}

	/** Clears all stored records, observations, tombstones, and cached token tallies. */
	clear(): void {
		this.#records.clear()
		this.#observations.clear()
		this.#tombstones.clear()
		this.#tokenCounts.clear()
	}
}
