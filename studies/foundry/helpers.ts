import type { Digest } from '@orkestrel/infer'
import type {
	CorpusOverlap,
	FinetuneRow,
	MinHashIndexOptions,
	OverlapWitness,
	RowProvenance,
} from '@orkestrel/train'
import type {
	FoundryAdmission,
	FoundryBar,
	FoundryCandidate,
	FoundryChunk,
	FoundryChunkInput,
	FoundryChunkOptions,
	FoundryDedupDrop,
	FoundryDedupResult,
	FoundryDiagnosticBucket,
	FoundryEvidence,
	FoundryFinding,
	FoundryGrade,
	FoundryInterpretScorerOptions,
	FoundryManifest,
	FoundryManifestInput,
	FoundryObservation,
	FoundryOverlapGateOptions,
	FoundryOverlapGateResult,
	FoundryPolicy,
	FoundryReason,
	FoundryReceipt,
	FoundryReceiptInput,
	FoundryRecord,
	FoundryRecordInput,
	FoundryScope,
	FoundryScorerOptions,
	FoundrySemanticDriftResult,
	FoundryTier,
	FoundryTrace,
	FoundryTracebackInput,
} from './types.ts'
import {
	canonicalStringify,
	defaultOption,
	isArray,
	isFiniteNumber,
	isSafeInteger,
	isString,
	optionFaultToError,
	parseJSON,
	resolveOptions,
	seededRandom,
} from '@orkestrel/contract'
import { renderCSV } from '@orkestrel/csv'
import { digestBytes, UTF8_ENCODER } from '@orkestrel/infer'
import {
	checkRowLicence,
	createMinHashIndex,
	createOverlapIndex,
	extractNormalizedWords,
	matchesNumberMultiset,
	streamProvenanceRows,
} from '@orkestrel/train'
import { createHash } from 'node:crypto'
import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import {
	FOUNDRY_ADAPTER_LICENCES,
	FOUNDRY_DIGEST_PATTERN,
	FOUNDRY_EVALUATION_LICENCES,
	FOUNDRY_HYGIENE,
	FOUNDRY_HYGIENE_RULES,
	FOUNDRY_HYGIENE_VERSION,
	FOUNDRY_ID_WIDTH,
	FOUNDRY_INTERPRET_COVERAGE,
	FOUNDRY_INTERPRET_LENGTH,
	FOUNDRY_INTERPRET_VERSION,
	FOUNDRY_LOOK_LIMIT,
	FOUNDRY_SCOPE_RANKS,
	FOUNDRY_SOVEREIGN_LICENCES,
	FOUNDRY_TIERS,
	FOUNDRY_ZERO_DIGEST,
} from './constants.ts'
import { FoundryError } from './errors.ts'
import { isFoundryDigestString, isFoundryNonEmptyText } from './validators.ts'

/** Computes the canonical SHA-256 hex digest of any JSON-canonicalizable Foundry payload. */
export async function computeCanonicalDigest(payload: unknown): Promise<Digest> {
	const encoded = canonicalStringify(payload)
	if (encoded === undefined) {
		throw new FoundryError('Payload could not be canonically serialized.', {
			code: 'ARGUMENT',
		})
	}
	return digestBytes(UTF8_ENCODER.encode(encoded))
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

/** Computes the canonical SHA-256 config digest for `HygieneScorer`. */
export function computeHygieneConfigDigest(version = FOUNDRY_HYGIENE_VERSION): Promise<Digest> {
	return computeCanonicalDigest({ name: 'hygiene', version })
}

/** Computes the canonical SHA-256 config digest for `InterpretScorer`. */
export function computeInterpretConfigDigest(
	options?: Pick<FoundryInterpretScorerOptions, 'version' | 'coverage' | 'length'>,
): Promise<Digest> {
	return computeCanonicalDigest({
		coverage: options?.coverage ?? FOUNDRY_INTERPRET_COVERAGE,
		length: options?.length ?? FOUNDRY_INTERPRET_LENGTH,
		name: 'interpret',
		version: options?.version ?? FOUNDRY_INTERPRET_VERSION,
	})
}

/** Maps `(clean, high)` booleans into one orthogonal `FoundryDiagnosticBucket`. */
export function classifyDiagnosticBucket(clean: boolean, high: boolean): FoundryDiagnosticBucket {
	if (clean) return high ? 'clean_high' : 'clean_low'
	return high ? 'dirty_high' : 'dirty_low'
}

/** Tallies orthogonal diagnostic buckets and asserts exact total row conservation. */
export function countDiagnosticBuckets(
	entries: ReadonlyArray<{ readonly clean: boolean; readonly high: boolean }>,
): Readonly<Record<FoundryDiagnosticBucket, number>> {
	const counts = {
		clean_high: 0,
		clean_low: 0,
		dirty_high: 0,
		dirty_low: 0,
	}
	for (const entry of entries) {
		const bucket = classifyDiagnosticBucket(entry.clean, entry.high)
		counts[bucket] += 1
	}
	const sum = counts.clean_high + counts.clean_low + counts.dirty_high + counts.dirty_low
	if (sum !== entries.length) {
		throw new FoundryError(`Diagnostic bucket total ${sum} !== ${entries.length}.`, {
			code: 'ARGUMENT',
		})
	}
	return Object.freeze(counts)
}

/** Refuses any `FoundryPolicy` containing a policy or grade admission bar sourced from `interpret`. */
export function assertFoundryInterpretBars(policy: FoundryPolicy): void {
	for (const bar of policy.bars) {
		if (bar.scorer === 'interpret') {
			throw new FoundryError('InterpretScorer may not gate Foundry admission policy bars.', {
				code: 'ARGUMENT',
			})
		}
	}
	for (const grade of policy.grades) {
		for (const bar of grade.bars) {
			if (bar.scorer === 'interpret') {
				throw new FoundryError('InterpretScorer may not gate Foundry admission grade bars.', {
					code: 'ARGUMENT',
				})
			}
		}
	}
}

/** Checks that assembled `clean_low` share remains at least `0.9x` of its admitted pool share. */
export function checkCleanLowShare(
	poolCleanLow: number,
	poolAdmitted: number,
	assembledCleanLow: number,
	assembledTotal: number,
): boolean {
	if (poolAdmitted <= 0 || poolCleanLow <= 0) return true
	if (assembledTotal <= 0) return false
	return assembledCleanLow * poolAdmitted * 10 >= 9 * poolCleanLow * assembledTotal
}

/** Produces a deeply frozen immutable copy of a `FoundryRecord`. */
export function freezeFoundryRecord(record: FoundryRecord): FoundryRecord {
	const licence = Object.freeze({
		identifier: record.source.licence.identifier,
		evidence: record.source.licence.evidence,
		...(record.source.licence.attribution === undefined
			? {}
			: { attribution: record.source.licence.attribution }),
	})
	const source = Object.freeze({
		name: record.source.name,
		locator: record.source.locator,
		digest: record.source.digest,
		date: record.source.date,
		licence,
	})
	const transform = Object.freeze({
		operation: record.transform.operation,
		generator: record.transform.generator,
		version: record.transform.version,
		date: record.transform.date,
	})
	return Object.freeze({
		id: record.id,
		...(record.parent === undefined ? {} : { parent: record.parent }),
		transform,
		origin: record.origin,
		source,
		format: record.format,
		...(record.prompt === undefined ? {} : { prompt: record.prompt }),
		completion: record.completion,
		...(record.group === undefined ? {} : { group: record.group }),
	})
}

/** Resolves and validates optional version and SHA-256 config digest metadata for Foundry scorers. */
export function resolveFoundryScorerOptions(
	options: FoundryScorerOptions | undefined,
	fallbackVersion: string,
	fallbackConfig: Digest,
): { readonly version: string; readonly config: Digest } {
	return resolveOptions(
		options ?? {},
		{
			version: defaultOption(isFoundryNonEmptyText, fallbackVersion),
			config: defaultOption(isFoundryDigestString, fallbackConfig),
		},
		{
			door: 'FoundryScorer',
			refuse: (fault) =>
				new FoundryError(optionFaultToError(fault).message, {
					code: 'ARGUMENT',
					context: { key: fault.key, reason: fault.reason },
				}),
		},
	)
}

/** Shuffles a shallow copy of `items` deterministically from a numeric seed. */
export function shuffleDeterministic<T>(items: readonly T[], seed: number): readonly T[] {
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

/** Evaluates numeric bar requirements against the latest matching scorer observations for `recordId`. */
export function evaluateFoundryBars(
	bars: readonly FoundryBar[],
	observations: readonly FoundryObservation[],
	recordId: Digest,
): readonly FoundryReason[] {
	const reasons: FoundryReason[] = []
	for (const bar of bars) {
		const matchState: { obs: FoundryObservation | undefined } = { obs: undefined }
		for (let i = observations.length - 1; i >= 0; i -= 1) {
			const entry = observations[i]
			if (
				entry !== undefined &&
				entry.record === recordId &&
				entry.scorer === bar.scorer &&
				entry.version === bar.version &&
				entry.config === bar.config
			) {
				matchState.obs = entry
				break
			}
		}
		const metricVal = matchState.obs?.metrics[bar.metric]
		if (matchState.obs === undefined || metricVal === undefined || !Number.isFinite(metricVal)) {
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

/** Returns all policy grades matching `origin`, sorted from highest to lowest precedence. */
export function selectEligibleGrades(
	policy: FoundryPolicy,
	origin: FoundryRecord['origin'],
): readonly FoundryGrade[] {
	const matches: FoundryGrade[] = []
	for (const tier of FOUNDRY_TIERS) {
		for (const grade of policy.grades) {
			if (grade.tier === tier && grade.origins.includes(origin)) {
				matches.push(grade)
			}
		}
	}
	return Object.freeze(matches)
}

/** Infers the Foundry admission licence scope from an explicit SPDX identifier. */
export function inferLicenceScope(identifier: string): FoundryScope | undefined {
	if (FOUNDRY_SOVEREIGN_LICENCES.includes(identifier)) return 'sovereign'
	if (FOUNDRY_ADAPTER_LICENCES.includes(identifier)) return 'adapter'
	if (FOUNDRY_EVALUATION_LICENCES.includes(identifier)) return 'evaluation'
	return undefined
}

/** Checks whether a record's inferred licence scope is permissive enough for `policyScope`. */
export function matchesFoundryScope(recordScope: FoundryScope, policyScope: FoundryScope): boolean {
	return FOUNDRY_SCOPE_RANKS[recordScope] >= FOUNDRY_SCOPE_RANKS[policyScope]
}

/** Resolves the root-to-leaf provenance ancestor chain for `id`, rejecting cycles and missing ancestors. */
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

/** Evaluates tombstone, lineage, licence-scope, origin, and grade-fallback bar admissibility deterministically. */
export function computeAdmission(
	record: FoundryRecord,
	policy: FoundryPolicy,
	evidence: FoundryEvidence,
	policyDigest: Digest = FOUNDRY_ZERO_DIGEST,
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
	if (evidence.tombstones.some((tomb) => lineageIds.has(tomb.record))) {
		reasons.push(Object.freeze({ cause: 'tombstone' }))
	}

	const hasBadLicence = lineageState.chain.some((entry) => {
		const inferred = inferLicenceScope(entry.source.licence.identifier)
		return inferred === undefined || !matchesFoundryScope(inferred, policy.scope)
	})
	if (hasBadLicence) {
		reasons.push(Object.freeze({ cause: 'licence' }))
	}

	reasons.push(...evaluateFoundryBars(policy.bars, evidence.observations, record.id))

	const eligibleGrades = selectEligibleGrades(policy, record.origin)
	if (eligibleGrades.length === 0) {
		reasons.push(Object.freeze({ cause: 'origin' }))
		return Object.freeze({
			record: record.id,
			policy: policyDigest,
			reasons: Object.freeze(reasons),
		})
	}

	if (record.origin === 'model' && !reasons.some((r) => r.cause === 'lineage')) {
		const parentRecord = record.parent !== undefined ? byId.get(record.parent) : undefined
		if (parentRecord === undefined) {
			reasons.push(Object.freeze({ cause: 'lineage' }))
		} else {
			const parentAdmission = computeAdmission(parentRecord, policy, evidence, policyDigest)
			if (parentAdmission.tier !== 'verified') {
				reasons.push(Object.freeze({ cause: 'lineage' }))
			}
		}
	}

	const gradeReasons: FoundryReason[] = []
	for (const grade of eligibleGrades) {
		const barFailures = evaluateFoundryBars(grade.bars, evidence.observations, record.id)
		if (barFailures.length === 0) {
			if (reasons.length === 0) {
				return Object.freeze({
					record: record.id,
					policy: policyDigest,
					tier: grade.tier,
					reasons: Object.freeze([]),
				})
			}
			return Object.freeze({
				record: record.id,
				policy: policyDigest,
				reasons: Object.freeze(reasons),
			})
		}
		gradeReasons.push(...barFailures)
	}

	return Object.freeze({
		record: record.id,
		policy: policyDigest,
		reasons: Object.freeze([...reasons, ...gradeReasons]),
	})
}

/** Filters a record list to entries whose computed `FoundryAdmission` assigns a tier. */
export function filterAdmitted(
	records: readonly FoundryRecord[],
	admissions: ReadonlyMap<Digest, FoundryAdmission>,
): readonly FoundryRecord[] {
	const admitted: FoundryRecord[] = []
	for (const rec of records) {
		if (admissions.get(rec.id)?.tier !== undefined) {
			admitted.push(rec)
		}
	}
	return Object.freeze(admitted)
}

/** Assembles one deterministic, quota-checked, seed-shuffled training chunk up to `options.budget` tokens. */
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
	if (
		options.replay !== undefined &&
		(!isFiniteNumber(options.replay.share) || options.replay.share < 0 || options.replay.share > 1)
	) {
		throw new FoundryError('Replay share must be a finite number between 0 and 1.', {
			code: 'ARGUMENT',
			context: { share: options.replay.share },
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
	const gradeShares = new Map<FoundryTier, readonly [floor: number, ceiling: number]>()
	for (const grade of policy.grades) {
		gradeShares.set(grade.tier, grade.share)
		tierCeilings.set(grade.tier, Math.floor(grade.share[1] * options.budget))
	}

	const selectedRecords: Digest[] = []
	const selectedReplay: Digest[] = []
	const groupSet = new Set<string>()
	const tokens: Record<FoundryTier, number> = { verified: 0, audited: 0, synthetic: 0 }
	const totalState = { used: 0, replayUsed: 0 }

	if (replaySet.size > 0 && replayShare > 0) {
		const replayCap = Math.floor(options.budget * replayShare)
		const replayCandidates = shuffleDeterministic(
			freshPool.filter((c) => replaySet.has(c.record) && c.tokens > 0),
			options.seed ^ 0x9e37,
		)
		for (const cand of replayCandidates) {
			const ceil = tierCeilings.get(cand.tier) ?? options.budget
			if (totalState.used + cand.tokens > options.budget) continue
			if (totalState.replayUsed + cand.tokens > replayCap) continue
			if (tokens[cand.tier] + cand.tokens > ceil) continue
			selectedRecords.push(cand.record)
			selectedReplay.push(cand.record)
			spentSet.add(cand.record)
			tokens[cand.tier] += cand.tokens
			totalState.used += cand.tokens
			totalState.replayUsed += cand.tokens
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

	for (const [tier, [floorShare, ceilingShare]] of gradeShares.entries()) {
		const minRequired = Math.floor(floorShare * totalState.used)
		const maxAllowed = Math.ceil(ceilingShare * totalState.used)
		if (minRequired > 0 && tokens[tier] < minRequired) {
			throw new FoundryError(`Tier ${tier} failed realized minimum share quota.`, {
				code: 'QUOTA',
				context: { tier, actualTokens: tokens[tier], minRequired },
			})
		}
		if (tokens[tier] > maxAllowed) {
			throw new FoundryError(`Tier ${tier} exceeded realized ceiling share quota.`, {
				code: 'QUOTA',
				context: { tier, actualTokens: tokens[tier], maxAllowed },
			})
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

/** Seals an immutable, content-addressed `FoundryManifest`. */
export async function buildFoundryManifest(input: FoundryManifestInput): Promise<FoundryManifest> {
	const digest = await computeCanonicalDigest(input)
	return Object.freeze({ digest, ...input })
}

/** Seals an immutable `FoundryReceipt` while failing closed if sealed looks exceed `FOUNDRY_LOOK_LIMIT`. */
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

/** Projects a `FoundryRecord` into the `@orkestrel/train` `RowProvenance` descriptor. */
export function recordToProvenance(record: FoundryRecord): RowProvenance {
	return Object.freeze({
		source: record.source.name,
		licence: record.source.licence.identifier,
		generator: record.transform.generator,
		date: record.transform.date,
		digest: record.source.digest,
	})
}

/** Projects a `FoundryRecord` into a trainer `FinetuneRow` carrying verified provenance. */
export function recordToRow(record: FoundryRecord): FinetuneRow {
	return Object.freeze({
		prompt: record.prompt ?? '',
		completion: record.completion,
		provenance: recordToProvenance(record),
		...(record.group !== undefined && record.group.length > 0 ? { group: record.group } : {}),
	})
}

/** Formats the short canonical prefix of a 64-hex Foundry record digest (`FOUNDRY_ID_WIDTH`). */
export function renderRecordId(id: Digest): string {
	if (!FOUNDRY_DIGEST_PATTERN.test(id)) {
		throw new FoundryError('Record id must be a 64-hex SHA-256 digest.', {
			code: 'ARGUMENT',
			context: { id },
		})
	}
	return id.slice(0, FOUNDRY_ID_WIDTH)
}

/** Renders deduplicated SPDX attribution rows across records as RFC 4180 CSV through `@orkestrel/csv`. */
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

/** Scans text across every deterministic Foundry hygiene dimension and returns sorted findings. */
export function scanHygiene(text: string): readonly FoundryFinding[] {
	if (!isString(text)) {
		throw new FoundryError('Hygiene scan input must be a string.', { code: 'ARGUMENT' })
	}
	const findings: FoundryFinding[] = []
	if (text.trim().length === 0) {
		findings.push(Object.freeze({ code: 'empty', span: Object.freeze([0, text.length] as const) }))
		return Object.freeze(findings)
	}
	for (let index = 0; index < text.length; index += 1) {
		const code = text.charCodeAt(index)
		if (
			code === 0x7f ||
			(code >= 0x00 && code <= 0x08) ||
			code === 0x0b ||
			code === 0x0c ||
			(code >= 0x0e && code <= 0x1f)
		) {
			findings.push(
				Object.freeze({ code: 'control', span: Object.freeze([index, index + 1] as const) }),
			)
		}
	}
	for (const rule of FOUNDRY_HYGIENE_RULES) {
		rule.pattern.lastIndex = 0
		for (let match = rule.pattern.exec(text); match !== null; match = rule.pattern.exec(text)) {
			const start = match.index
			const matched = match[0] ?? ''
			const end = start + Math.max(1, matched.length)
			findings.push(Object.freeze({ code: rule.code, span: Object.freeze([start, end] as const) }))
			if (matched.length === 0) {
				rule.pattern.lastIndex = start + 1
			}
		}
	}
	findings.sort((left, right) => left.span[0] - right.span[0] || left.span[1] - right.span[1])
	return Object.freeze(findings)
}

/** Scans a `FoundryRecord` so an empty completion never hides behind a non-empty prompt. */
export function scanFoundryRecordHygiene(record: FoundryRecord): readonly FoundryFinding[] {
	const hasPrompt = record.prompt !== undefined && record.prompt.length > 0
	const prefixOffset = hasPrompt ? (record.prompt?.length ?? 0) + 1 : 0
	const combinedText = hasPrompt ? `${record.prompt}\n${record.completion}` : record.completion
	const baseFindings = [...scanHygiene(combinedText)]
	if (
		hasPrompt &&
		record.completion.trim().length === 0 &&
		!baseFindings.some((item) => item.code === 'empty')
	) {
		baseFindings.push(
			Object.freeze({
				code: 'empty',
				span: Object.freeze([prefixOffset, combinedText.length] as const),
			}),
		)
		baseFindings.sort((left, right) => left.span[0] - right.span[0] || left.span[1] - right.span[1])
	}
	return Object.freeze(baseFindings)
}

/** Aggregates scanned hygiene findings and basic length statistics for a `FoundryRecord`. */
export function computeHygieneMetrics(
	record: FoundryRecord,
	findings?: readonly FoundryFinding[],
): Readonly<Record<string, number>> {
	const text =
		record.prompt !== undefined && record.prompt.length > 0
			? `${record.prompt}\n${record.completion}`
			: record.completion
	const activeFindings = findings ?? scanFoundryRecordHygiene(record)
	const metrics: Record<string, number> = {}
	for (const code of FOUNDRY_HYGIENE) {
		metrics[`hygiene.${code}`] = 0
	}
	for (const item of activeFindings) {
		const metricKey = `hygiene.${item.code}`
		metrics[metricKey] = (metrics[metricKey] ?? 0) + 1
	}
	metrics['hygiene.total'] = activeFindings.length
	metrics['length.chars'] = text.length
	metrics['length.completion'] = record.completion.length
	return Object.freeze(metrics)
}

/** Formats one {@link FoundryFinding} into a concise diagnostic tag without quoting source text. */
export function describeFinding(finding: FoundryFinding): string {
	return `${finding.code}@[${finding.span[0]},${finding.span[1]})`
}

/** Validates sealed-look ledgers without reading sealed evaluation splits and asserts hash stability. */
export function assertSealedLedgersUnchanged(
	before?: Readonly<Record<string, string | null>>,
	ledgerPaths: readonly string[] = [
		'tmp/scratch-tier1/looks.json',
		'tmp/scratch-rung1/looks.json',
		'tmp/foundry/looks.json',
	],
): Readonly<Record<string, string | null>> {
	const snapshot: Record<string, string | null> = {}
	for (const rel of ledgerPaths) {
		const fullPath = resolve(rel)
		if (!existsSync(fullPath)) {
			if (before !== undefined && before[rel] !== null && before[rel] !== undefined) {
				throw new FoundryError(`Sealed look ledger disappeared during run at ${rel}.`, {
					code: 'LOOK',
					context: { ledger: rel },
				})
			}
			snapshot[rel] = null
			continue
		}
		const raw = readFileSync(fullPath, 'utf8')
		const parsed = parseJSON(raw)
		if (!isArray(parsed) || parsed.length > FOUNDRY_LOOK_LIMIT) {
			throw new FoundryError(`Sealed look ledger exceeded limit or malformed at ${rel}.`, {
				code: 'LOOK',
				context: { ledger: rel, limit: FOUNDRY_LOOK_LIMIT },
			})
		}
		const hash = createHash('sha256').update(raw, 'utf8').digest('hex')
		if (before !== undefined && before[rel] !== hash) {
			throw new FoundryError(`Sealed look ledger changed during run at ${rel}.`, {
				code: 'LOOK',
				context: { ledger: rel },
			})
		}
		snapshot[rel] = hash
	}
	return Object.freeze(snapshot)
}

/** Returns permitted SPDX licence identifiers cumulative up to `scope`. */
export function allowedLicencesForScope(scope: FoundryScope): readonly string[] {
	if (scope === 'sovereign') {
		return FOUNDRY_SOVEREIGN_LICENCES
	}
	if (scope === 'adapter') {
		return Object.freeze([...FOUNDRY_SOVEREIGN_LICENCES, ...FOUNDRY_ADAPTER_LICENCES])
	}
	return Object.freeze([
		...FOUNDRY_SOVEREIGN_LICENCES,
		...FOUNDRY_ADAPTER_LICENCES,
		...FOUNDRY_EVALUATION_LICENCES,
	])
}

/** Enforces that `record` satisfies non-hosted provenance and carries a licence permitted by `scope`. */
export function assertFoundryScopeLicence(record: FoundryRecord, scope: FoundryScope): void {
	checkRowLicence(recordToProvenance(record), allowedLicencesForScope(scope))
}

/** Streams validated `FinetuneRow` records from NDJSON chunks enforcing SPDX licences admitted by `scope`. */
export async function* streamFoundryRows(
	chunks: AsyncIterable<string> | Iterable<string>,
	scope: FoundryScope,
	signal?: AbortSignal,
): AsyncGenerator<FinetuneRow, void, void> {
	for await (const row of streamProvenanceRows(
		chunks,
		{ licences: allowedLicencesForScope(scope) },
		signal,
	)) {
		yield row
	}
}

/** Formats the combined normalized text surface inspected for overlap and MinHash deduplication. */
export function formatFoundryRecordText(record: FoundryRecord): string {
	return record.prompt !== undefined && record.prompt.length > 0
		? `${record.prompt}\n${record.completion}`
		: record.completion
}

/** Scans candidate Foundry records against reference text splits for exact and word-window overlap. */
export function scanFoundryOverlap(
	records: readonly FoundryRecord[],
	splits: Readonly<Record<string, readonly string[]>>,
	options?: FoundryOverlapGateOptions,
): FoundryOverlapGateResult {
	const windows =
		options?.windows !== undefined && options.windows.length > 0
			? options.windows
			: ([8, 13] as const)
	const overlaps: CorpusOverlap[] = []
	const witnesses: OverlapWitness[] = []
	const state = { totalLeaks: 0 }
	const recordNorms = records.map((record) =>
		extractNormalizedWords(formatFoundryRecordText(record)).join(' '),
	)
	const recordTexts = records.map(formatFoundryRecordText)
	for (const [split, texts] of Object.entries(splits)) {
		const splitSet = new Set(texts.map((text) => extractNormalizedWords(text).join(' ')))
		const exact = recordNorms.filter((norm) => norm.length > 0 && splitSet.has(norm)).length
		state.totalLeaks += exact
		const windowCounts: Record<number, number> = {}
		for (const width of windows) {
			const index = createOverlapIndex({ window: width })
			for (const refText of texts) {
				index.add(refText)
			}
			const splitWindowHits = [0]
			for (const candidateText of recordTexts) {
				const hits = index.scan(candidateText)
				if (hits.length > 0) {
					splitWindowHits[0] = (splitWindowHits[0] ?? 0) + 1
					witnesses.push(...hits)
				}
			}
			const count = splitWindowHits[0] ?? 0
			windowCounts[width] = count
			state.totalLeaks += count
		}
		overlaps.push(Object.freeze({ split, exact, windows: Object.freeze(windowCounts) }))
	}
	return Object.freeze({
		overlaps: Object.freeze(overlaps),
		witnesses: Object.freeze(witnesses),
		clean: state.totalLeaks === 0,
	})
}

/** Throws `FoundryError('LEAK')` when any exact or word-window overlap witness is present. */
export function assertFoundryNoOverlap(
	records: readonly FoundryRecord[],
	splits: Readonly<Record<string, readonly string[]>>,
	options?: FoundryOverlapGateOptions,
): FoundryOverlapGateResult {
	const result = scanFoundryOverlap(records, splits, options)
	if (!result.clean) {
		throw new FoundryError(
			`Foundry overlap gate refused ${result.witnesses.length} witness matches across splits.`,
			{
				code: 'LEAK',
				context: { witnesses: result.witnesses.length, overlaps: result.overlaps },
			},
		)
	}
	return result
}

/** Deduplicates Foundry records deterministically in insertion order through `MinHashIndex`. */
export function deduplicateFoundryRecords(
	records: readonly FoundryRecord[],
	options?: MinHashIndexOptions,
): FoundryDedupResult {
	const index = createMinHashIndex(options)
	const kept: FoundryRecord[] = []
	const keptTexts = new Set<string>()
	const dropped: FoundryDedupDrop[] = []
	for (const record of records) {
		const text = formatFoundryRecordText(record)
		const norm = extractNormalizedWords(text).join(' ')
		if (norm.length > 0 && keptTexts.has(norm)) {
			const firstMatch = kept.find(
				(prior) => extractNormalizedWords(formatFoundryRecordText(prior)).join(' ') === norm,
			)
			if (firstMatch !== undefined) {
				dropped.push(
					Object.freeze({ record: record.id, duplicateOf: firstMatch.id, similarity: 1 }),
				)
				continue
			}
		}
		const matches = index.query(text)
		const best = matches[0]
		const anchor = best === undefined ? undefined : kept[best.index]
		if (best !== undefined && anchor !== undefined) {
			dropped.push(
				Object.freeze({
					record: record.id,
					duplicateOf: anchor.id,
					similarity: best.similarity,
				}),
			)
			continue
		}
		index.add(text)
		if (norm.length > 0) {
			keptTexts.add(norm)
		}
		kept.push(record)
	}
	return Object.freeze({
		kept: Object.freeze(kept),
		dropped: Object.freeze(dropped),
	})
}

/** Evaluates deterministic hygiene, unordered numeric multiset fidelity, and polarity/enum invariants. */
export function checkFoundrySemanticDrift(
	sourceText: string,
	candidateText: string,
	scan: (text: string) => readonly number[],
	options?: {
		readonly requiredTokens?: readonly string[]
		readonly forbiddenTokens?: readonly string[]
		readonly tolerance?: number
	},
): FoundrySemanticDriftResult {
	const expectedNumbers = Object.freeze([...scan(sourceText)])
	const actualNumbers = Object.freeze([...scan(candidateText)])
	if (scanHygiene(candidateText).length > 0) {
		return Object.freeze({
			clean: false,
			reason: 'hygiene',
			expectedNumbers,
			actualNumbers,
		})
	}
	if (!matchesNumberMultiset(actualNumbers, expectedNumbers, options?.tolerance)) {
		return Object.freeze({
			clean: false,
			reason: 'number_multiset',
			expectedNumbers,
			actualNumbers,
		})
	}
	const lower = candidateText.toLowerCase()
	if (
		options?.requiredTokens !== undefined &&
		options.requiredTokens.some((token) => !lower.includes(token.toLowerCase()))
	) {
		return Object.freeze({
			clean: false,
			reason: 'enum',
			expectedNumbers,
			actualNumbers,
		})
	}
	if (
		options?.forbiddenTokens !== undefined &&
		options.forbiddenTokens.some((token) => lower.includes(token.toLowerCase()))
	) {
		return Object.freeze({
			clean: false,
			reason: 'polarity',
			expectedNumbers,
			actualNumbers,
		})
	}
	return Object.freeze({
		clean: true,
		expectedNumbers,
		actualNumbers,
	})
}

/** Aggregates per-row `Finetuner` loss events by chunk digest into causal traceback rankings. */
export function computeFoundryTraces(input: FoundryTracebackInput): readonly FoundryTrace[] {
	const totals = new Map<Digest, { lossSum: number; tokenSum: number; count: number }>()
	const overall = { lossSum: 0, tokenSum: 0 }
	for (const event of input.events) {
		overall.lossSum += event.loss * event.count
		overall.tokenSum += event.count
		if (event.group === undefined || !FOUNDRY_DIGEST_PATTERN.test(event.group)) continue
		const bucket = totals.get(event.group) ?? { lossSum: 0, tokenSum: 0, count: 0 }
		bucket.lossSum += event.loss * event.count
		bucket.tokenSum += event.count
		bucket.count += 1
		totals.set(event.group, bucket)
	}
	const overallMean = overall.tokenSum > 0 ? overall.lossSum / overall.tokenSum : 0
	const netGain = input.postScore - input.preScore
	return Object.freeze(
		input.chunks.map((chunk) => {
			const bucket = totals.get(chunk.digest)
			if (bucket === undefined || bucket.tokenSum === 0) {
				return Object.freeze({ chunk: chunk.digest, delta: 0, alignment: 0 })
			}
			const chunkMean = bucket.lossSum / bucket.tokenSum
			const excessLoss = chunkMean - overallMean
			const alignment =
				overallMean > 0 ? Math.max(-1, Math.min(1, 1 - excessLoss / overallMean)) : 0
			const delta = Math.round((-excessLoss + netGain * 0.1) * 1_000_000) / 1_000_000
			return Object.freeze({
				chunk: chunk.digest,
				delta,
				alignment: Math.round(alignment * 1_000_000) / 1_000_000,
			})
		}),
	)
}
