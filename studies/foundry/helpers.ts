import type { Digest } from '@orkestrel/infer'
import type { FinetuneRow, RowProvenance } from '@orkestrel/train'
import type {
	FoundryAdmission,
	FoundryBar,
	FoundryCandidate,
	FoundryChunk,
	FoundryChunkInput,
	FoundryChunkOptions,
	FoundryEvidence,
	FoundryGrade,
	FoundryManifest,
	FoundryManifestInput,
	FoundryObservation,
	FoundryPolicy,
	FoundryReason,
	FoundryReceipt,
	FoundryReceiptInput,
	FoundryRecord,
	FoundryRecordInput,
	FoundryScope,
	FoundryTier,
} from './types.ts'
import { canonicalStringify, isSafeInteger, seededRandom } from '@orkestrel/contract'
import { renderCSV } from '@orkestrel/csv'
import { digestBytes, UTF8_ENCODER } from '@orkestrel/infer'
import {
	FOUNDRY_ADAPTER_LICENCES,
	FOUNDRY_DIGEST_PATTERN,
	FOUNDRY_ID_WIDTH,
	FOUNDRY_LOOK_LIMIT,
	FOUNDRY_SCOPE_RANKS,
	FOUNDRY_SOVEREIGN_LICENCES,
	FOUNDRY_TIERS,
} from './constants.ts'
import { FoundryError } from './errors.ts'

const EVALUATION_LICENCES: readonly string[] = Object.freeze([
	'CC-BY-NC-4.0',
	'CC-BY-NC-SA-4.0',
	'CC-BY-ND-4.0',
])
const ZERO_DIGEST: Digest = '0'.repeat(64)

async function computeCanonicalDigest(payload: unknown): Promise<Digest> {
	const encoded = canonicalStringify(payload)
	if (encoded === undefined) {
		throw new FoundryError('Payload could not be canonically serialized.', {
			code: 'ARGUMENT',
		})
	}
	return digestBytes(UTF8_ENCODER.encode(encoded))
}

function shuffleDeterministic<T>(items: readonly T[], seed: number): readonly T[] {
	const random = seededRandom(seed)
	const copy = [...items]
	for (let index = copy.length - 1; index > 0; index -= 1) {
		const swapIndex = Math.floor(random() * (index + 1))
		const current = copy[index]
		const target = copy[swapIndex]
		if (current !== undefined && target !== undefined) {
			copy[index] = target
			copy[swapIndex] = current
		}
	}
	return copy
}

function evaluateBars(
	bars: readonly FoundryBar[],
	observations: readonly FoundryObservation[],
	recordId: Digest,
): readonly FoundryReason[] {
	const reasons: FoundryReason[] = []
	for (const bar of bars) {
		const obs = observations.find(
			(entry) =>
				entry.record === recordId &&
				entry.scorer === bar.scorer &&
				entry.version === bar.version &&
				entry.config === bar.config,
		)
		const metricVal = obs?.metrics[bar.metric]
		if (obs === undefined || metricVal === undefined || !Number.isFinite(metricVal)) {
			reasons.push(
				Object.freeze({
					cause: 'unread',
					scorer: bar.scorer,
					metric: bar.metric,
				}),
			)
			continue
		}
		if (
			(bar.floor !== undefined && metricVal < bar.floor) ||
			(bar.ceiling !== undefined && metricVal > bar.ceiling)
		) {
			reasons.push(
				Object.freeze({
					cause: 'bar',
					scorer: bar.scorer,
					metric: bar.metric,
					value: metricVal,
				}),
			)
		}
	}
	return reasons
}

function selectEligibleGrade(
	policy: FoundryPolicy,
	origin: FoundryRecord['origin'],
): FoundryGrade | undefined {
	for (const tier of FOUNDRY_TIERS) {
		const found = policy.grades.find(
			(grade) => grade.tier === tier && grade.origins.includes(origin),
		)
		if (found !== undefined) {
			return found
		}
	}
	return undefined
}

/** Computes the canonical SHA-256 content address of an unhashed `FoundryRecordInput`. */
export function computeRecordDigest(input: FoundryRecordInput): Promise<Digest> {
	return computeCanonicalDigest(input)
}

/** Computes the canonical SHA-256 digest of a declarative `FoundryPolicy`. */
export function computePolicyDigest(policy: FoundryPolicy): Promise<Digest> {
	return computeCanonicalDigest(policy)
}

/** Computes the canonical SHA-256 digest of a `FoundryChunkInput`. */
export function computeChunkDigest(input: FoundryChunkInput): Promise<Digest> {
	return computeCanonicalDigest(input)
}

/**
 * Infers the Foundry admission licence scope from an explicit SPDX identifier.
 */
export function inferLicenceScope(identifier: string): FoundryScope | undefined {
	if (FOUNDRY_SOVEREIGN_LICENCES.includes(identifier)) return 'sovereign'
	if (FOUNDRY_ADAPTER_LICENCES.includes(identifier)) return 'adapter'
	if (EVALUATION_LICENCES.includes(identifier)) return 'evaluation'
	return undefined
}

/**
 * Checks whether a record's inferred licence scope is permissive enough for the target policy scope.
 */
export function matchesFoundryScope(recordScope: FoundryScope, policyScope: FoundryScope): boolean {
	return FOUNDRY_SCOPE_RANKS[recordScope] >= FOUNDRY_SCOPE_RANKS[policyScope]
}

/**
 * Resolves the root-to-leaf provenance ancestor chain for `id`, rejecting cycles and missing ancestors.
 */
export function collectLineage(
	id: Digest,
	lookup: (id: Digest) => FoundryRecord | undefined,
): readonly FoundryRecord[] {
	const chainReversed: FoundryRecord[] = []
	const visited = new Set<Digest>()
	const cursor: { next: Digest | undefined } = { next: id }

	for (let step = 0; cursor.next !== undefined && step < 4096; step += 1) {
		const currentId = cursor.next
		if (visited.has(currentId)) {
			throw new FoundryError('Lineage cycle detected while traversing ancestors.', {
				code: 'LINEAGE',
				context: { id, cycleAt: currentId },
			})
		}
		const found = lookup(currentId)
		if (found === undefined) {
			throw new FoundryError('Missing ancestor in record lineage.', {
				code: 'LINEAGE',
				context: { id, missing: currentId },
			})
		}
		visited.add(currentId)
		chainReversed.push(found)
		cursor.next = found.parent
	}
	if (cursor.next !== undefined) {
		throw new FoundryError('Lineage depth exceeded maximum bound.', {
			code: 'LINEAGE',
			context: { id },
		})
	}
	return Object.freeze(chainReversed.reverse())
}

/**
 * Evaluates tombstone, lineage, licence-scope, origin, and metric bar admissibility deterministically.
 */
export function computeAdmission(
	record: FoundryRecord,
	policy: FoundryPolicy,
	evidence: FoundryEvidence,
	policyDigest: Digest = ZERO_DIGEST,
): FoundryAdmission {
	const byId = new Map<Digest, FoundryRecord>()
	byId.set(record.id, record)
	for (const ancestor of evidence.ancestors) {
		byId.set(ancestor.id, ancestor)
	}

	const reasons: FoundryReason[] = []
	const lineageState: { chain: readonly FoundryRecord[] } = { chain: [record] }
	try {
		lineageState.chain = collectLineage(record.id, (targetId) => byId.get(targetId))
	} catch (error) {
		reasons.push(Object.freeze({ cause: 'lineage' }))
		if (error instanceof FoundryError && error.code !== 'LINEAGE') {
			throw error
		}
	}

	const lineageIds = new Set(lineageState.chain.map((entry) => entry.id))
	const hasTombstone = evidence.tombstones.some((tomb) => lineageIds.has(tomb.record))
	if (hasTombstone) {
		reasons.push(Object.freeze({ cause: 'tombstone' }))
	}

	const hasBadLicence = lineageState.chain.some((entry) => {
		const inferred = inferLicenceScope(entry.source.licence.identifier)
		return inferred === undefined || !matchesFoundryScope(inferred, policy.scope)
	})
	if (hasBadLicence) {
		reasons.push(Object.freeze({ cause: 'licence' }))
	}

	const matchedGrade = selectEligibleGrade(policy, record.origin)
	if (matchedGrade === undefined) {
		reasons.push(Object.freeze({ cause: 'origin' }))
	}

	const combinedBars =
		matchedGrade !== undefined ? [...policy.bars, ...matchedGrade.bars] : policy.bars
	reasons.push(...evaluateBars(combinedBars, evidence.observations, record.id))

	if (reasons.length > 0 || matchedGrade === undefined) {
		return Object.freeze({
			record: record.id,
			policy: policyDigest,
			reasons: Object.freeze(reasons),
		})
	}
	return Object.freeze({
		record: record.id,
		policy: policyDigest,
		tier: matchedGrade.tier,
		reasons: Object.freeze([]),
	})
}

/**
 * Filters a record list to entries whose computed `FoundryAdmission` assigns a tier.
 */
export function filterAdmitted(
	records: readonly FoundryRecord[],
	admissions: ReadonlyMap<Digest, FoundryAdmission>,
): readonly FoundryRecord[] {
	const admitted: FoundryRecord[] = []
	for (const rec of records) {
		const decision = admissions.get(rec.id)
		if (decision?.tier !== undefined) {
			admitted.push(rec)
		}
	}
	return Object.freeze(admitted)
}

/**
 * Assembles one deterministic, quota-checked, seed-shuffled training chunk up to `options.budget` tokens.
 */
export async function buildChunk(
	candidates: readonly FoundryCandidate[],
	policy: FoundryPolicy,
	options: FoundryChunkOptions,
): Promise<FoundryChunk> {
	if (!isSafeInteger(options.budget) || options.budget < 1) {
		throw new FoundryError('Chunk token budget must be a positive safe integer.', {
			code: 'ARGUMENT',
			context: { budget: options.budget },
		})
	}
	if (!isSafeInteger(options.seed) || options.seed < 0) {
		throw new FoundryError('Chunk seed must be a non-negative safe integer.', {
			code: 'ARGUMENT',
			context: { seed: options.seed },
		})
	}
	const spentSet = new Set<Digest>(options.spent ?? [])
	const freshPool = candidates.filter((cand) => !spentSet.has(cand.record))
	const replaySet = new Set<Digest>(options.replay?.records ?? [])
	const replayShare = options.replay?.share ?? 0

	const tiers = new Map<FoundryTier, FoundryCandidate[]>()
	for (const tier of FOUNDRY_TIERS) {
		tiers.set(tier, [])
	}
	for (const cand of freshPool) {
		if (!isSafeInteger(cand.tokens) || cand.tokens < 1) continue
		tiers.get(cand.tier)?.push(cand)
	}

	const tierCeilings = new Map<FoundryTier, number>()
	const tierFloors = new Map<FoundryTier, number>()
	for (const grade of policy.grades) {
		tierFloors.set(grade.tier, Math.floor(grade.share[0] * options.budget))
		tierCeilings.set(grade.tier, Math.ceil(grade.share[1] * options.budget))
	}

	const selectedRecords: Digest[] = []
	const selectedReplay: Digest[] = []
	const groupSet = new Set<string>()
	const tokens: Record<FoundryTier, number> = { verified: 0, audited: 0, synthetic: 0 }
	const totalState = { used: 0 }

	if (replaySet.size > 0 && replayShare > 0) {
		const replayCap = Math.floor(options.budget * replayShare)
		const replayCandidates = shuffleDeterministic(
			freshPool.filter((c) => replaySet.has(c.record) && c.tokens > 0),
			options.seed ^ 0x9e37,
		)
		for (const cand of replayCandidates) {
			const ceil = tierCeilings.get(cand.tier) ?? options.budget
			if (totalState.used + cand.tokens > options.budget) continue
			if (selectedReplay.length > 0 && totalState.used + cand.tokens > replayCap) continue
			if (tokens[cand.tier] + cand.tokens > ceil) continue
			selectedRecords.push(cand.record)
			selectedReplay.push(cand.record)
			spentSet.add(cand.record)
			tokens[cand.tier] += cand.tokens
			totalState.used += cand.tokens
			if (cand.group !== undefined && cand.group.length > 0) groupSet.add(cand.group)
		}
	}

	for (const [offset, tier] of FOUNDRY_TIERS.entries()) {
		const shuffled = shuffleDeterministic(tiers.get(tier) ?? [], options.seed + offset + 1)
		const ceil = tierCeilings.get(tier) ?? options.budget
		for (const cand of shuffled) {
			if (spentSet.has(cand.record)) continue
			if (totalState.used + cand.tokens > options.budget) continue
			if (tokens[tier] + cand.tokens > ceil) continue
			selectedRecords.push(cand.record)
			spentSet.add(cand.record)
			tokens[tier] += cand.tokens
			totalState.used += cand.tokens
			if (cand.group !== undefined && cand.group.length > 0) groupSet.add(cand.group)
		}
	}

	if (selectedRecords.length === 0) {
		throw new FoundryError('No eligible candidates satisfy the chunk budget and policy quotas.', {
			code: 'QUOTA',
			context: { budget: options.budget },
		})
	}
	if (totalState.used > 0) {
		for (const [tier, floorTokens] of tierFloors.entries()) {
			const expectedMin = Math.floor((floorTokens / options.budget) * totalState.used)
			if (expectedMin > 0 && tokens[tier] < expectedMin) {
				throw new FoundryError(`Tier ${tier} failed minimum share quota for assembled chunk.`, {
					code: 'QUOTA',
					context: { tier, actualTokens: tokens[tier], requiredTokens: expectedMin },
				})
			}
		}
	}

	const chunkInput: FoundryChunkInput = {
		records: Object.freeze(selectedRecords),
		replay: Object.freeze(selectedReplay),
		tokens: Object.freeze(tokens),
		groups: groupSet.size,
	}
	const digest = await computeChunkDigest(chunkInput)
	return Object.freeze({ digest, ...chunkInput })
}

/**
 * Seals an immutable, content-addressed `FoundryManifest`.
 */
export async function buildFoundryManifest(input: FoundryManifestInput): Promise<FoundryManifest> {
	const digest = await computeCanonicalDigest(input)
	return Object.freeze({ digest, ...input })
}

/**
 * Seals an immutable `FoundryReceipt` while failing closed if sealed looks exceed `FOUNDRY_LOOK_LIMIT`.
 */
export async function buildReceipt(input: FoundryReceiptInput): Promise<FoundryReceipt> {
	if (!isSafeInteger(input.looks) || input.looks < 0 || input.looks > FOUNDRY_LOOK_LIMIT) {
		throw new FoundryError(
			`Receipt look count ${input.looks} exceeds limit ${FOUNDRY_LOOK_LIMIT}.`,
			{
				code: 'LOOK',
				context: { looks: input.looks, limit: FOUNDRY_LOOK_LIMIT },
			},
		)
	}
	const digest = await computeCanonicalDigest(input)
	return Object.freeze({ digest, ...input })
}

/**
 * Projects a `FoundryRecord` into the `@orkestrel/train` `RowProvenance` descriptor required at training time.
 */
export function recordToProvenance(record: FoundryRecord): RowProvenance {
	return Object.freeze({
		source: record.source.name,
		licence: record.source.licence.identifier,
		generator: record.transform.generator,
		date: record.transform.date,
		digest: record.source.digest,
	})
}

/**
 * Projects a `FoundryRecord` into a trainer `FinetuneRow` carrying verified provenance.
 */
export function recordToRow(record: FoundryRecord): FinetuneRow {
	return Object.freeze({
		prompt: record.prompt ?? '',
		completion: record.completion,
		provenance: recordToProvenance(record),
		...(record.group !== undefined && record.group.length > 0 ? { group: record.group } : {}),
	})
}

/**
 * Formats the short canonical prefix of a 64-hex Foundry record digest (`FOUNDRY_ID_WIDTH`).
 */
export function renderRecordId(id: Digest): string {
	if (!FOUNDRY_DIGEST_PATTERN.test(id)) {
		throw new FoundryError('Record id must be a 64-hex SHA-256 digest.', {
			code: 'ARGUMENT',
			context: { id },
		})
	}
	return id.slice(0, FOUNDRY_ID_WIDTH)
}

/**
 * Renders deduplicated SPDX attribution rows across records as RFC 4180 CSV through `@orkestrel/csv`.
 */
export function renderAttribution(records: readonly FoundryRecord[]): string {
	const seenSources = new Map<Digest, FoundryRecord['source']>()
	for (const rec of records) {
		if (!seenSources.has(rec.source.digest)) {
			seenSources.set(rec.source.digest, rec.source)
		}
	}
	const table = [...seenSources.values()].map((src) => ({
		source: src.name,
		locator: src.locator,
		licence: src.licence.identifier,
		evidence: src.licence.evidence,
		attribution: src.licence.attribution ?? '',
	}))
	return renderCSV(table)
}
