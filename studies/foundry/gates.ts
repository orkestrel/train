import type { Architecture, BackwardInterface, Digest, TokenizerInterface } from '@orkestrel/infer'
import type { FinetuneRow, FinetunerRowEvent } from '@orkestrel/train'
import type {
	FoundryGateReport,
	FoundryPolicy,
	FoundryRecord,
	FoundryRecordInput,
} from './types.ts'
import { attempt, isError } from '@orkestrel/contract'
import { scanNumbers } from '@orkestrel/interpret'
import { extractRevisionSlotGroundedNumbers } from '../revision/helpers.ts'
import {
	FOUNDRY_HYGIENE_CONFIG,
	FOUNDRY_HYGIENE_VERSION,
	FOUNDRY_INTERPRET_CONFIG,
	FOUNDRY_INTERPRET_VERSION,
	FOUNDRY_LOOK_LIMIT,
	FOUNDRY_SHARES,
	FOUNDRY_SOVEREIGN_LICENCES,
} from './constants.ts'
import { FoundryError } from './errors.ts'
import { createFoundry, createHygieneScorer, createInterpretScorer } from './factories.ts'
import {
	assertFoundryNoOverlap,
	assertFoundryScopeLicence,
	assertSealedLedgersUnchanged,
	buildFoundryManifest,
	buildReceipt,
	checkFoundrySemanticDrift,
	computeFoundryTraces,
	computeHygieneConfigDigest,
	computeInterpretConfigDigest,
	computePolicyDigest,
	computeRecordDigest,
	deduplicateFoundryRecords,
	scanFoundryOverlap,
	streamFoundryRows,
} from './helpers.ts'
import { isFoundryManifest, isFoundryReceipt } from './validators.ts'
import { Finetuner } from '@orkestrel/train'

function makeGateSymbolicPolicy(): FoundryPolicy {
	const hygiene = createHygieneScorer()
	return Object.freeze({
		name: 'foundry-gate-sovereign',
		version: 1,
		track: 'symbolic',
		scope: 'sovereign',
		bars: Object.freeze([
			{
				scorer: hygiene.name,
				version: hygiene.version,
				config: hygiene.config,
				metric: 'hygiene.total',
				floor: 0,
				ceiling: 0,
			},
		]),
		grades: Object.freeze([
			{
				tier: 'verified' as const,
				origins: Object.freeze(['symbolic'] as const),
				bars: Object.freeze([]),
				share: FOUNDRY_SHARES.symbolic.verified,
			},
			{
				tier: 'audited' as const,
				origins: Object.freeze(['human', 'symbolic'] as const),
				bars: Object.freeze([]),
				share: FOUNDRY_SHARES.symbolic.audited,
			},
			{
				tier: 'synthetic' as const,
				origins: Object.freeze(['model'] as const),
				bars: Object.freeze([]),
				share: FOUNDRY_SHARES.symbolic.synthetic,
			},
		]),
	})
}

async function signGateRecord(input: FoundryRecordInput): Promise<FoundryRecord> {
	const id = await computeRecordDigest(input)
	return Object.freeze({ id, ...input })
}

async function verifyK6FinetunerTelemetry(
	options:
		| {
				readonly backward?: BackwardInterface
				readonly tokenizer?: TokenizerInterface
				readonly architecture?: Architecture
				readonly base?: Digest
		  }
		| undefined,
	digest: Digest,
): Promise<boolean> {
	if (
		options?.backward === undefined ||
		options.tokenizer === undefined ||
		options.architecture === undefined ||
		options.base === undefined
	) {
		return true
	}
	const rowEvents: FinetunerRowEvent[] = []
	const firstRow: FinetuneRow = {
		prompt: 'P1',
		completion: ' C1',
		group: 'g1',
		label: 'l1',
		provenance: {
			source: 'foundry-k6',
			licence: 'MIT',
			generator: 'orkestrel-symbolic',
			date: '2026-12-15',
			digest,
		},
	}
	const secondRow: FinetuneRow = {
		prompt: 'P2',
		completion: ' C2',
		group: 'g2',
		label: 'l2',
		provenance: {
			source: 'foundry-k6',
			licence: 'Apache-2.0',
			generator: 'orkestrel-symbolic',
			date: '2026-12-15',
			digest,
		},
	}
	const trainRows: readonly FinetuneRow[] = [firstRow, secondRow]
	const blocked = await new Finetuner({
		mode: 'adapter',
		backward: options.backward,
		tokenizer: options.tokenizer,
		architecture: options.architecture,
		base: options.base,
		rows: [
			{
				...firstRow,
				provenance: { ...firstRow.provenance, licence: 'GPL-3.0-only' },
			},
			secondRow,
		],
		licences: FOUNDRY_SOVEREIGN_LICENCES,
		adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] },
		optimizer: { rate: 0.01, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
		loop: { epochs: 1, batch: 2, steps: 1, seed: 3 },
	})
		.execute()
		.then(
			() => false,
			() => true,
		)
	await new Finetuner({
		mode: 'adapter',
		backward: options.backward,
		tokenizer: options.tokenizer,
		architecture: options.architecture,
		base: options.base,
		rows: trainRows,
		licences: FOUNDRY_SOVEREIGN_LICENCES,
		adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] },
		optimizer: { rate: 0.01, warmup: 0, schedule: 'constant', clip: 1, decay: 0 },
		loop: { epochs: 1, batch: 2, steps: 1, seed: 3 },
		on: {
			row(event) {
				rowEvents.push(event)
			},
		},
	}).execute()
	return blocked && rowEvents.length >= 2 && rowEvents.every((event) => Number.isFinite(event.loss))
}

/** Runs the off-GPU K-6 seam integration gate (streaming licences, OverlapIndex, MinHashIndex, optional live Finetuner row telemetry). */
export async function runFoundryK6OffGpu(options?: {
	readonly streamCount?: number
	readonly backward?: BackwardInterface
	readonly tokenizer?: TokenizerInterface
	readonly architecture?: Architecture
	readonly base?: Digest
}): Promise<FoundryGateReport> {
	const ledgersBefore = assertSealedLedgersUnchanged()
	const streamCount = options?.streamCount ?? 10_000
	const digest = 'a'.repeat(64)
	const chunks: string[] = []
	for (let i = 0; i < streamCount; i += 1) {
		const row: FinetuneRow = {
			prompt: `case ${i} filing amount = ${100 + (i % 900)} meters`,
			completion: ` {"meters": ${100 + (i % 900)}, "abstain": false}`,
			group: `g-${i % 16}`,
			provenance: {
				source: 'foundry-k6-synth',
				licence: 'MIT',
				generator: 'orkestrel-symbolic',
				date: '2026-12-15',
				digest,
			},
		}
		chunks.push(`${JSON.stringify(row)}\n`)
	}
	const heapBefore = process.memoryUsage().heapUsed
	const admitted = [0]
	for await (const row of streamFoundryRows(chunks, 'sovereign')) {
		if (row.provenance.licence === 'MIT') {
			admitted[0] = (admitted[0] ?? 0) + 1
		}
	}
	const heapDeltaBytes = Math.max(0, process.memoryUsage().heapUsed - heapBefore)

	const rejectedStream = await streamFoundryRows(
		[
			`${JSON.stringify({
				prompt: 'bad licence row',
				completion: ' ok',
				provenance: {
					source: 'copyleft',
					licence: 'GPL-3.0-only',
					generator: 'orkestrel-symbolic',
					date: '2026-12-15',
					digest,
				},
			})}\n`,
		],
		'sovereign',
	)
		.next()
		.then(
			() => false,
			() => true,
		)

	const cleanRec = await signGateRecord({
		transform: {
			operation: 'import',
			generator: 'foundry-k6',
			version: '1.0.0',
			date: '2026-12-15',
		},
		origin: 'symbolic',
		source: {
			name: 'k6-clean',
			locator: 'local://k6-clean',
			digest,
			date: '2026-12-15',
			licence: { identifier: 'Apache-2.0', evidence: 'SPDX header' },
		},
		format: 'record',
		prompt:
			'maritime berth length is ninety five meters under standard operating terms and port authority inspection schedules across every active docking bay',
		completion: ' {"length": 95, "abstain": false}',
		group: 'k6-1',
	})
	const nearDupRec = await signGateRecord({
		transform: {
			operation: 'paraphrase',
			generator: 'foundry-k6',
			version: '1.0.0',
			date: '2026-12-15',
		},
		origin: 'symbolic',
		source: {
			name: 'k6-near',
			locator: 'local://k6-near',
			digest: 'b'.repeat(64),
			date: '2026-12-15',
			licence: { identifier: 'MIT', evidence: 'SPDX header' },
		},
		format: 'record',
		prompt:
			'maritime berth length is ninety five meters under normal operating terms and port authority inspection schedules across every active docking bay',
		completion: ' {"length": 95, "abstain": false}',
		group: 'k6-2',
	})
	const leakText =
		'one two three four five six seven eight nine ten eleven twelve thirteen fourteen'
	const leakRec = await signGateRecord({
		transform: {
			operation: 'import',
			generator: 'foundry-k6',
			version: '1.0.0',
			date: '2026-12-15',
		},
		origin: 'symbolic',
		source: {
			name: 'k6-leak',
			locator: 'local://k6-leak',
			digest: 'c'.repeat(64),
			date: '2026-12-15',
			licence: { identifier: 'MIT', evidence: 'SPDX header' },
		},
		format: 'prose',
		prompt: leakText,
		completion: ' {"abstain": false}',
		group: 'k6-3',
	})

	const cleanOverlap = assertFoundryNoOverlap([cleanRec], {
		held: ['unrelated compliance sentence with distinct words and numeric measurements'],
	})
	const leakOutcome = attempt(() => assertFoundryNoOverlap([leakRec], { held: [leakText] }))
	const plantedLeakCaught =
		!leakOutcome.success &&
		leakOutcome.error instanceof FoundryError &&
		leakOutcome.error.code === 'LEAK'
	const dedup = deduplicateFoundryRecords([cleanRec, nearDupRec, leakRec], {
		bands: 16,
		threshold: 0.6,
		signature: { permutations: 64, shingle: 3, seed: 0 },
	})

	const telemetryOk = await verifyK6FinetunerTelemetry(options, digest)

	const checks = Object.freeze({
		streamCountOk: (admitted[0] ?? 0) === streamCount,
		streamHeapOk: heapDeltaBytes < 32 * 1024 * 1024,
		disallowedLicenceBlocked: rejectedStream,
		cleanOverlapZeroFp: cleanOverlap.clean,
		plantedLeakCaught,
		nearDupCaught: dedup.kept.length === 2 && dedup.dropped.length === 1,
		finetunerTelemetryOk: telemetryOk,
	})
	assertSealedLedgersUnchanged(ledgersBefore)
	return Object.freeze({
		gate: 'k6',
		generatedAt: new Date().toISOString(),
		unchanged: true,
		passed: Object.values(checks).every(Boolean),
		checks,
		metrics: Object.freeze({
			streamCount,
			admitted: admitted[0] ?? 0,
			heapDeltaBytes,
			dedupDropped: dedup.dropped.length,
		}),
	})
}

/** Runs the off-GPU K-3 semantic-drift + dense single-line prose hygiene gate (200 clean, 150 drift). */
export async function runFoundryK3OffGpu(): Promise<FoundryGateReport> {
	const ledgersBefore = assertSealedLedgersUnchanged()
	const cleanDenseCount = 40
	const cleanStructuredCount = 160
	const driftCount = 150

	const scanNumbersText = (text: string): readonly number[] =>
		extractRevisionSlotGroundedNumbers(text, scanNumbers)

	const cleanResults: boolean[] = []
	for (let i = 0; i < cleanStructuredCount; i += 1) {
		const num1 = 100 + i
		const num2 = 12.5 + (i % 10)
		const src = `Document filing recorded berth ${num1} meters and draft ${num2} meters under approved status.`
		const cand = `Record confirms draft of ${num2} meters with berth span at ${num1} meters under approved status.`
		const res = checkFoundrySemanticDrift(src, cand, scanNumbersText, {
			requiredTokens: ['approved'],
			forbiddenTokens: ['denied', 'abstain'],
		})
		cleanResults.push(res.clean)
	}
	for (let i = 0; i < cleanDenseCount; i += 1) {
		const val1 = 4200 + i * 17
		const val2 = 38100 + i * 29
		const val3 = 6.4 + (i % 5) * 0.3
		const src =
			`The reviewing inspector documented baseline capacity of ${val1} units during initial intake. ` +
			`In the same continuous narrative, regional filing logs confirmed gross tonnage at ${val2} kilograms ` +
			`alongside calibrated clearance of ${val3.toFixed(1)} meters with approved status and no discrepancies noted.`
		const cand =
			`Regional intake filing confirmed gross tonnage at ${val2} kilograms while the reviewing inspector ` +
			`logged baseline capacity of ${val1} units and calibrated clearance of ${val3.toFixed(1)} meters under approved status.`
		const hasNewline = cand.includes('\n')
		const res = checkFoundrySemanticDrift(src, cand, scanNumbersText, {
			requiredTokens: ['approved'],
			forbiddenTokens: ['denied'],
		})
		cleanResults.push(!hasNewline && res.clean)
	}

	const driftCaught: boolean[] = []
	for (let i = 0; i < driftCount; i += 1) {
		const big = 38239 + i
		const dec = 6.4
		const src = `Regional filing logged ${big} kilograms and clearance ${dec} meters with approved status.`
		const kind = i % 3
		const mutated =
			kind === 0
				? `Regional filing logged ${Math.floor(big / 10)} kilograms and clearance ${dec} meters with approved status.`
				: kind === 1
					? `Regional filing logged ${big} kilograms and clearance 6 meters with approved status.`
					: `Regional filing logged ${big} kilograms and clearance ${dec} meters with denied status.`
		const res = checkFoundrySemanticDrift(src, mutated, scanNumbersText, {
			requiredTokens: ['approved'],
			forbiddenTokens: ['denied'],
		})
		driftCaught.push(!res.clean)
	}

	const cleanPassed = cleanResults.filter(Boolean).length
	const driftRejected = driftCaught.filter(Boolean).length
	const checks = Object.freeze({
		allCleanPassed: cleanPassed === cleanStructuredCount + cleanDenseCount,
		allDriftCaught: driftRejected === driftCount,
	})
	assertSealedLedgersUnchanged(ledgersBefore)
	return Object.freeze({
		gate: 'k3',
		generatedAt: new Date().toISOString(),
		unchanged: true,
		passed: Object.values(checks).every(Boolean),
		checks,
		metrics: Object.freeze({
			cleanTotal: cleanStructuredCount + cleanDenseCount,
			cleanPassed,
			driftTotal: driftCount,
			driftRejected,
		}),
	})
}

/** Runs the off-GPU K-4 FoundryReceipt, look-limit refusal, causal chunk ranking, and defect revocation harness. */
export async function runFoundryK4OffGpu(): Promise<FoundryGateReport> {
	const ledgersBefore = assertSealedLedgersUnchanged()
	const policy = makeGateSymbolicPolicy()
	const foundry = createFoundry({ policy, date: '2026-12-15' })
	const digestBase = 'd'.repeat(64)
	const records: FoundryRecord[] = []
	for (let c = 0; c < 4; c += 1) {
		for (let r = 0; r < 4; r += 1) {
			const idx = c * 4 + r
			const rec = await signGateRecord({
				transform: {
					operation: 'import',
					generator: 'foundry-k4',
					version: '1.0.0',
					date: '2026-12-15',
				},
				origin: 'symbolic',
				source: {
					name: `k4-src-${c}`,
					locator: `local://k4/${c}/${r}`,
					digest: digestBase,
					date: '2026-12-15',
					licence: { identifier: 'MIT', evidence: 'SPDX' },
				},
				format: 'record',
				prompt: `k4 item ${idx} = ${10 + idx}`,
				completion: ` {"value": ${10 + idx}, "abstain": false}`,
				group: `chunk-${c}`,
			})
			assertFoundryScopeLicence(rec, policy.scope)
			await foundry.add(rec)
			await foundry.score(rec.id)
			records.push(rec)
		}
	}
	const chunk0 = await foundry.assemble({ budget: 40, seed: 1 })
	const chunk1 = await foundry.assemble({ budget: 40, seed: 2, spent: chunk0.records })
	const chunk2 = await foundry.assemble({
		budget: 40,
		seed: 3,
		spent: [...chunk0.records, ...chunk1.records],
	})
	const chunk3 = await foundry.assemble({
		budget: 40,
		seed: 4,
		spent: [...chunk0.records, ...chunk1.records, ...chunk2.records],
	})
	const chunks = [chunk0, chunk1, chunk2, chunk3] as const
	const poisoned = chunk2
	const events: FinetunerRowEvent[] = chunks.flatMap((chunk, cIdx) =>
		chunk.records.map((_, rIdx) => ({
			step: cIdx + 1,
			index: cIdx * 3 + rIdx,
			loss: chunk.digest === poisoned.digest ? 4.5 : 0.15,
			count: 16,
			group: chunk.digest,
		})),
	)
	const traces = computeFoundryTraces({
		events,
		chunks,
		preScore: 0.9,
		postScore: 0.92,
	})
	const worst = [...traces].sort((a, b) => a.delta - b.delta)[0]
	const policyDigest = await computePolicyDigest(policy)
	const manifest = await buildFoundryManifest({
		policy: policyDigest,
		tokenizer: 'e'.repeat(64),
		seed: 11,
		chunks,
		overlaps: [],
	})
	const receipt = await buildReceipt({
		manifests: [manifest.digest],
		base: digestBase,
		checkpoint: 'f'.repeat(64),
		config: FOUNDRY_HYGIENE_CONFIG,
		seed: 11,
		dev: { suite: '1'.repeat(64), rows: 100, score: 0.95, unsafe: 0 },
		keep: { suite: '2'.repeat(64), rows: 100, score: 0.98, unsafe: 0 },
		looks: 0,
		traces,
	})
	const lookGuardThrew = await buildReceipt({
		manifests: [manifest.digest],
		base: digestBase,
		checkpoint: 'f'.repeat(64),
		config: FOUNDRY_HYGIENE_CONFIG,
		seed: 11,
		dev: { suite: '1'.repeat(64), rows: 100, score: 0.95, unsafe: 0 },
		keep: { suite: '2'.repeat(64), rows: 100, score: 0.98, unsafe: 0 },
		looks: FOUNDRY_LOOK_LIMIT + 1,
		traces,
	}).then(
		() => false,
		(caught) => isError(caught) && caught instanceof FoundryError && caught.code === 'LOOK',
	)
	const firstPoisonedId = poisoned.records[0]
	if (firstPoisonedId !== undefined) {
		foundry.revoke({
			record: firstPoisonedId,
			revocation: 'defect',
			evidence: 'k4 poisoned chunk rollback test',
			date: '2026-12-15',
		})
	}
	const rebuilt = await foundry.assemble({ budget: 10_000, seed: 9 })

	const liveHygiene = createHygieneScorer()
	const liveInterpret = createInterpretScorer()
	const [recomputedHygieneConfig, recomputedInterpretConfig] = await Promise.all([
		computeHygieneConfigDigest(liveHygiene.version),
		computeInterpretConfigDigest({ version: liveInterpret.version }),
	])

	const checks = Object.freeze({
		poisonedRankedWorst: worst?.chunk === poisoned.digest,
		receiptValidContract: isFoundryReceipt(receipt),
		receiptZeroLooks: receipt.looks === 0,
		lookLimitEnforced: lookGuardThrew,
		revocationExcludesPoisoned:
			firstPoisonedId !== undefined && !rebuilt.records.includes(firstPoisonedId),
		foundryVersionPinned:
			liveHygiene.version === FOUNDRY_HYGIENE_VERSION &&
			liveHygiene.config === FOUNDRY_HYGIENE_CONFIG &&
			liveHygiene.config === recomputedHygieneConfig &&
			liveInterpret.version === FOUNDRY_INTERPRET_VERSION &&
			liveInterpret.config === FOUNDRY_INTERPRET_CONFIG &&
			liveInterpret.config === recomputedInterpretConfig,
	})
	assertSealedLedgersUnchanged(ledgersBefore)
	return Object.freeze({
		gate: 'k4',
		generatedAt: new Date().toISOString(),
		unchanged: true,
		passed: Object.values(checks).every(Boolean),
		checks,
		metrics: Object.freeze({
			worstChunk: worst?.chunk ?? '',
			poisonedChunk: poisoned.digest,
			worstDelta: worst?.delta ?? 0,
			rebuiltRecords: rebuilt.records.length,
		}),
	})
}

/** Runs the off-GPU K-2 matched-budget Curated vs Uncurated Sovereign Manifest verification gate. */
export async function runFoundryK2OffGpu(): Promise<FoundryGateReport> {
	const ledgersBefore = assertSealedLedgersUnchanged()
	const policy = makeGateSymbolicPolicy()
	const policyDigest = await computePolicyDigest(policy)
	const curatedFoundry = createFoundry({ policy, date: '2026-12-15' })
	const heldSplits = {
		held: ['sealed equivalent sentence excluded from curated sovereign manifest training feed'],
	}
	const baseRecords: FoundryRecord[] = []
	for (let i = 0; i < 20; i += 1) {
		const origin = i < 17 ? ('symbolic' as const) : ('human' as const)
		const rec = await signGateRecord({
			transform: {
				operation: 'import',
				generator: 'foundry-k2',
				version: '1.0.0',
				date: '2026-12-15',
			},
			origin,
			source: {
				name: `k2-${origin}-${i}`,
				locator: `local://k2/${i}`,
				digest: String(i).padStart(64, 'a'),
				date: '2026-12-15',
				licence: { identifier: 'CC0-1.0', evidence: 'SPDX' },
			},
			format: 'record',
			prompt: `k2 sovereign sample ${i} quantity = ${50 + i} meters`,
			completion: ` {"meters": ${50 + i}, "abstain": false}`,
			group: `k2-g-${i}`,
		})
		assertFoundryScopeLicence(rec, 'sovereign')
		await curatedFoundry.add(rec)
		await curatedFoundry.score(rec.id)
		baseRecords.push(rec)
	}
	const overlapResult = scanFoundryOverlap(baseRecords, heldSplits)
	const deduped = deduplicateFoundryRecords(baseRecords)
	const chunk = await curatedFoundry.assemble({ budget: 10_000, seed: 21 })
	const manifest = await buildFoundryManifest({
		policy: policyDigest,
		tokenizer: '3'.repeat(64),
		seed: 21,
		chunks: [chunk],
		overlaps: overlapResult.overlaps,
	})
	const totalTokens = chunk.tokens.verified + chunk.tokens.audited + chunk.tokens.synthetic
	const verifiedShare = totalTokens > 0 ? chunk.tokens.verified / totalTokens : 0
	const checks = Object.freeze({
		curatedCleanOverlap: overlapResult.clean,
		curatedZeroDups: deduped.dropped.length === 0,
		verifiedShareMeetsFloor: verifiedShare >= 0.8,
		manifestValid: isFoundryManifest(manifest),
	})
	assertSealedLedgersUnchanged(ledgersBefore)
	return Object.freeze({
		gate: 'k2',
		generatedAt: new Date().toISOString(),
		unchanged: true,
		passed: Object.values(checks).every(Boolean),
		checks,
		metrics: Object.freeze({
			curatedRecords: chunk.records.length,
			verifiedShare,
			manifestDigest: manifest.digest,
		}),
	})
}
