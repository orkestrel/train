import type {
	CardArm,
	CardCell,
	CardCheck,
	CardFailures,
	CardFinding,
	CardGovernance,
	CardInterval,
	CardPaired,
	CardSuite,
	CardTransition,
	DevRead,
	DevReadHandler,
	DevReadInput,
	DevReadReceipt,
	DevReadResult,
	TransparencyCard,
	TransparencyCardDraft,
} from './types.ts'
import {
	arrayOf,
	attempt,
	canonicalStringify,
	isNumber,
	isSafeInteger,
	isString,
	matchesISOInstant,
} from '@orkestrel/contract'
import { InferError } from '@orkestrel/infer'
import { parseNDJSON, renderNDJSON } from '@orkestrel/ndjson'
import { randomUUID } from 'node:crypto'
import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs'
import { mkdir, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'
import { computeExactMcNemarProbability } from '../revision/helpers.ts'
import { computeStudyTextSHA256, roundStudyMetric } from '../shared/helpers.ts'
import {
	CARD_BLANK_DIGEST,
	CARD_CELL_FLOOR,
	CARD_DOMAINS,
	CARD_MEMORY_TOLERANCE,
	CARD_METRIC_TOLERANCE,
	CARD_PERTURBATIONS,
	CARD_Q4_ROWS,
	CARD_QUANTIZATION_ROWS,
	CARD_SCHEMA,
	CARD_SUPPRESSED,
	CARD_SUPPRESSED_ABSTAIN,
	CARD_SUPPRESSED_BUCKETS,
	CARD_WILSON_QUANTILE,
	DEV_READ_LIMIT,
	DEV_READ_PENALTY_START,
} from './constants.ts'
import { TRANSPARENCY_CARD_CONTRACT } from './contracts.ts'
import { isCardStructure, isDevRead } from './validators.ts'

/** Computes the two-sided 95% Wilson interval of `exact` successes in `total` rows. */
export function computeWilsonInterval(exact: number, total: number): CardInterval {
	const rate = exact / total
	const square = CARD_WILSON_QUANTILE ** 2
	const scale = 1 + square / total
	const center = (rate + square / (2 * total)) / scale
	const spread = Math.sqrt((rate * (1 - rate)) / total + square / (4 * total ** 2))
	const margin = (CARD_WILSON_QUANTILE * spread) / scale
	return {
		lower: roundStudyMetric(Math.max(0, center - margin)),
		upper: roundStudyMetric(Math.min(1, center + margin)),
	}
}

/** Computes `(masked - raw) / masked`, or `null` when the masked arm has no exact row. */
export function computeMaskDependency(raw: number, masked: number): number | null {
	return masked === 0 ? null : roundStudyMetric((masked - raw) / masked)
}

/** Computes the SHA-256 of a card's canonical JSON with its `cardSha256` member left out. */
export function computeCardDigest(card: TransparencyCard): string {
	const { cardSha256: _digest, ...body } = card
	const text = canonicalStringify(body)
	if (text === undefined) {
		throw new InferError('Cannot hash a transparency card that JSON cannot encode.', {
			code: 'FORMAT',
		})
	}
	return computeStudyTextSHA256(text)
}

/** Checks whether a cell shows a non-zero count under the sealed cell floor. */
export function matchesSmallCell(cell: CardCell): boolean {
	return isNumber(cell) && cell > 0 && cell < CARD_CELL_FLOOR
}

/** Checks whether visible cells total at most `limit`; withheld cells count as zero. */
export function matchesCellLimit(cells: readonly CardCell[], limit: number): boolean {
	return cells.reduce<number>((sum, cell) => sum + (isNumber(cell) ? cell : 0), 0) <= limit
}

/** Checks whether paired counts cover `rows` and state their exact McNemar probability. */
export function matchesPairedRows(paired: CardPaired, rows: number): boolean {
	return (
		paired.fixed + paired.broken + paired.unchanged === rows &&
		Math.abs(paired.p - computeExactMcNemarProbability(paired.fixed, paired.broken)) <=
			CARD_METRIC_TOLERANCE
	)
}

/**
 * Withholds a cell that shows a small sealed count.
 *
 * @param cell - The cell to read
 * @param total - The rows the cell counts from. If given, a small `total - cell` also withholds
 */
export function suppressCardCell(cell: CardCell, total?: number): CardCell {
	const remainder = total !== undefined && isNumber(cell) ? total - cell : 0
	return matchesSmallCell(cell) || matchesSmallCell(remainder) ? CARD_SUPPRESSED : cell
}

/**
 * Withholds the cells of a sealed arm that show a small count or a small remainder, and the interval
 * that reveals a withheld `exact`.
 *
 * @remarks
 * A remainder is `total` less a cell, `valid - exact` because every exact row is valid, or
 * `total - exact - refused` because a refusal is never exact. A small remainder between two cells
 * withholds both, and a small `valid - exact - refused` between three visible cells withholds all
 * three. `committed` is never withheld, so a small `constrained - committed` withholds
 * `constrained`.
 */
export function suppressCardArm(arm: CardArm): CardArm {
	const exact = suppressCardCell(arm.exact, arm.total)
	const valid = suppressCardCell(arm.valid, arm.total)
	const refused = suppressCardCell(arm.refused, arm.total)
	const constrained = suppressCardCell(arm.unsafe.constrained, arm.total)
	const nested = isNumber(exact) && isNumber(valid) && matchesSmallCell(valid - exact)
	const disjoint =
		isNumber(exact) && isNumber(refused) && matchesSmallCell(arm.total - exact - refused)
	const joint =
		!nested &&
		!disjoint &&
		isNumber(exact) &&
		isNumber(valid) &&
		isNumber(refused) &&
		matchesSmallCell(valid - exact - refused)
	const withheld = exact === CARD_SUPPRESSED || nested || disjoint || joint
	return {
		...arm,
		exact: withheld ? CARD_SUPPRESSED : exact,
		wilson: withheld ? CARD_SUPPRESSED : arm.wilson,
		valid: nested || joint ? CARD_SUPPRESSED : valid,
		unsafe: {
			emitted: suppressCardCell(arm.unsafe.emitted, arm.total),
			constrained:
				isNumber(constrained) && matchesSmallCell(constrained - arm.unsafe.committed)
					? CARD_SUPPRESSED
					: constrained,
			committed: arm.unsafe.committed,
		},
		refused: disjoint || joint ? CARD_SUPPRESSED : refused,
	}
}

/**
 * Withholds a sealed tag count that shows a small count or a small remainder.
 *
 * @remarks
 * A tag marks failed rows, and a card does not say which arm it counts. A small remainder of the
 * total or of the visible misses of either arm therefore withholds it.
 *
 * @param cell - The tag count to read
 * @param arms - The suppressed arms of the suite
 */
export function suppressCardTag(cell: CardCell, arms: readonly CardArm[]): CardCell {
	const revealed = arms.some(
		(arm) =>
			suppressCardCell(cell, arm.total) === CARD_SUPPRESSED ||
			(isNumber(cell) && isNumber(arm.exact) && matchesSmallCell(arm.total - arm.exact - cell)),
	)
	return revealed ? CARD_SUPPRESSED : cell
}

/**
 * Withholds the small failure cells of a sealed suite.
 *
 * @remarks
 * The buckets sum to the misses of the suite, so one visible remainder reveals a withheld bucket.
 * A small bucket therefore withholds every bucket. Tags overlap, so each is withheld alone.
 *
 * @param failures - The failure counts to read
 * @param arms - The suppressed arms of the suite. A withheld `exact` withholds every bucket
 */
export function suppressCardFailures(
	failures: CardFailures,
	arms: readonly CardArm[],
): CardFailures {
	const cells = Object.values(failures.buckets)
	const withheld =
		arms.some((arm) => arm.exact === CARD_SUPPRESSED) ||
		cells.some((cell) => cell === CARD_SUPPRESSED || matchesSmallCell(cell))
	return {
		buckets: withheld ? CARD_SUPPRESSED_BUCKETS : failures.buckets,
		tags: {
			signFlip: suppressCardTag(failures.tags.signFlip, arms),
			cueAbsorption: suppressCardTag(failures.tags.cueAbsorption, arms),
			scopeViolation: suppressCardTag(failures.tags.scopeViolation, arms),
			hallucinatedApi: suppressCardTag(failures.tags.hallucinatedApi, arms),
			nodeBoundaryLeak: suppressCardTag(failures.tags.nodeBoundaryLeak, arms),
		},
	}
}

/** Withholds the small cells of a sealed suite, and every value that reveals one. */
export function suppressCardSuite(suite: CardSuite): CardSuite {
	const raw = suppressCardArm(suite.raw)
	const masked = suppressCardArm(suite.masked)
	const hidden = raw.exact === CARD_SUPPRESSED || masked.exact === CARD_SUPPRESSED
	return {
		...suite,
		raw,
		masked,
		dependency: hidden ? CARD_SUPPRESSED : suite.dependency,
		failures: suppressCardFailures(suite.failures, [raw, masked]),
	}
}

/**
 * Removes the bucket tables of a sealed comparison and withholds its counts when one is small.
 *
 * @remarks
 * The counts sum to the suite total and `p` is a function of two of them, so they are withheld
 * together.
 */
export function suppressCardTransition(transition: CardTransition): CardTransition {
	const { fixed, broken, unchanged } = transition.overall
	const withheld = [fixed, broken, unchanged].some(
		(cell) => cell === CARD_SUPPRESSED || matchesSmallCell(cell),
	)
	return {
		suite: transition.suite,
		against: transition.against,
		overall: withheld
			? {
					fixed: CARD_SUPPRESSED,
					broken: CARD_SUPPRESSED,
					unchanged: CARD_SUPPRESSED,
					p: CARD_SUPPRESSED,
				}
			: transition.overall,
	}
}

/**
 * Applies the sealed emitter rules to a card. The result is unchanged when applied again.
 *
 * @remarks
 * A card does not record which rows calibration used, so any sealed suite withholds every
 * calibration member but `rows`.
 */
export function suppressTransparencyCard(card: TransparencyCard): TransparencyCard {
	const sealed = new Set(
		card.suites.filter((suite) => suite.role === 'sealed').map((suite) => suite.name),
	)
	return {
		...card,
		suites: card.suites.map((suite) => (sealed.has(suite.name) ? suppressCardSuite(suite) : suite)),
		transitions: card.transitions.map((transition) =>
			sealed.has(transition.suite) ? suppressCardTransition(transition) : transition,
		),
		calibration:
			sealed.size === 0
				? card.calibration
				: {
						...card.calibration,
						brier: CARD_SUPPRESSED,
						ece: CARD_SUPPRESSED,
						aurc: CARD_SUPPRESSED,
						curve: CARD_SUPPRESSED,
						abstain: CARD_SUPPRESSED_ABSTAIN,
					},
	}
}

/** Collects the findings of unmet checks, in order. */
export function collectCardFindings(checks: readonly CardCheck[]): readonly CardFinding[] {
	return checks.filter((check) => !check.met).map(({ path, message }) => ({ path, message }))
}

/** Scans the identity members of a card. */
export function scanCardIdentity(card: TransparencyCard): readonly CardFinding[] {
	return collectCardFindings([
		{
			met: card.generatedAt.includes('T') && matchesISOInstant(card.generatedAt),
			path: 'generatedAt',
			message: 'must be an ISO-8601 date-time',
		},
		{
			met: card.parentRungId !== card.rungId,
			path: 'parentRungId',
			message: 'must differ from rungId',
		},
		{
			met: card.artifact.category !== 'adapter' || card.artifact.base !== undefined,
			path: 'artifact.base',
			message: 'is required for an adapter',
		},
		{
			met: new Set(card.suites.map((suite) => suite.name)).size === card.suites.length,
			path: 'suites',
			message: 'must hold unique names',
		},
	])
}

/** Scans one decoding arm for counts that disagree. */
export function scanCardArm(arm: CardArm, path: string): readonly CardFinding[] {
	const expected = isNumber(arm.exact) ? computeWilsonInterval(arm.exact, arm.total) : undefined
	const stated = arm.wilson === CARD_SUPPRESSED ? undefined : arm.wilson
	return collectCardFindings([
		{
			met:
				!isNumber(arm.valid) ||
				(arm.valid <= arm.total && matchesCellLimit([arm.exact], arm.valid)),
			path: `${path}.valid`,
			message: 'must be from exact to total',
		},
		{
			met: matchesCellLimit([arm.exact, arm.refused], arm.total),
			path: `${path}.refused`,
			message: 'must not overlap exact, because a refusal is never credited',
		},
		{
			met: [arm.unsafe.emitted, arm.unsafe.constrained, arm.unsafe.committed].every((cell) =>
				matchesCellLimit([cell], arm.total),
			),
			path: `${path}.unsafe`,
			message: 'must not exceed total',
		},
		{
			met:
				expected === undefined || stated === undefined
					? expected === stated
					: Math.abs(expected.lower - stated.lower) <= CARD_METRIC_TOLERANCE &&
						Math.abs(expected.upper - stated.upper) <= CARD_METRIC_TOLERANCE,
			path: `${path}.wilson`,
			message: 'must be the 95% Wilson interval of exact, withheld only with it',
		},
	])
}

/** Scans one suite for counts that disagree and for cells withheld outside a sealed suite. */
export function scanCardSuite(suite: CardSuite, path: string): readonly CardFinding[] {
	const { raw, masked, dependency, failures } = suite
	const buckets = Object.values(failures.buckets)
	const cells = [
		...[raw, masked].flatMap((arm) => [
			arm.exact,
			arm.valid,
			arm.refused,
			arm.unsafe.emitted,
			arm.unsafe.constrained,
		]),
		...buckets,
		...Object.values(failures.tags),
	]
	const misses = buckets.reduce<number>((sum, cell) => sum + (isNumber(cell) ? cell : 0), 0)
	const expected =
		isNumber(raw.exact) && isNumber(masked.exact)
			? computeMaskDependency(raw.exact, masked.exact)
			: CARD_SUPPRESSED
	return [
		...scanCardArm(raw, `${path}.raw`),
		...scanCardArm(masked, `${path}.masked`),
		...collectCardFindings([
			{
				met: raw.total === masked.total,
				path: `${path}.masked.total`,
				message: 'must equal raw.total',
			},
			{
				met:
					isNumber(expected) && isNumber(dependency)
						? Math.abs(expected - dependency) <= CARD_METRIC_TOLERANCE
						: expected === dependency,
				path: `${path}.dependency`,
				message: 'must be (masked.exact - raw.exact) / masked.exact, withheld only with them',
			},
			{
				met:
					!buckets.every(isNumber) ||
					[raw, masked].some((arm) => isNumber(arm.exact) && arm.total - arm.exact === misses),
				path: `${path}.failures.buckets`,
				message: 'must sum to the misses of one arm',
			},
			{
				met: suite.role === 'sealed' || !cells.includes(CARD_SUPPRESSED),
				path,
				message: 'must not withhold a cell outside a sealed suite',
			},
		]),
	]
}

/** Scans one comparison against the suite it names. */
export function scanCardTransition(
	transition: CardTransition,
	suites: readonly CardSuite[],
	path: string,
): readonly CardFinding[] {
	const suite = suites.find((entry) => entry.name === transition.suite)
	if (suite === undefined) {
		return [{ path: `${path}.suite`, message: 'must name a suite of this card' }]
	}
	const { fixed, broken, unchanged, p } = transition.overall
	const cells = [fixed, broken, unchanged, p]
	const sealed = suite.role === 'sealed'
	const visible = isNumber(fixed) && isNumber(broken) && isNumber(unchanged) && isNumber(p)
	return collectCardFindings([
		{
			met: visible
				? matchesPairedRows({ fixed, broken, unchanged, p }, suite.raw.total)
				: sealed && cells.every((cell) => cell === CARD_SUPPRESSED),
			path: `${path}.overall`,
			message: 'must cover the suite and state its exact McNemar p, or be withheld whole if sealed',
		},
		{
			met: sealed
				? transition.buckets === undefined && transition.bucketShifts === undefined
				: transition.buckets !== undefined && transition.bucketShifts !== undefined,
			path: `${path}.buckets`,
			message: 'must appear with bucketShifts on a dev suite, and never on a sealed suite',
		},
		{
			met: (transition.bucketShifts ?? []).every((shift) => shift.from !== shift.to),
			path: `${path}.bucketShifts`,
			message: 'must move between two buckets',
		},
	])
}

/** Scans the forgetting, calibration, quantization, perturbation, and runtime blocks. */
export function scanCardMeasures(card: TransparencyCard): readonly CardFinding[] {
	const { calibration, forgetting, quantization, perturbation, runtime } = card
	const floor = quantization.shippedFormat === 'Q4_K_M' ? CARD_Q4_ROWS : CARD_QUANTIZATION_ROWS
	const sealed = card.suites.some((suite) => suite.role === 'sealed')
	return collectCardFindings([
		{
			met:
				calibration.curve === CARD_SUPPRESSED ||
				calibration.curve.every((point, index, points) => {
					const prior = points[index - 1]
					return prior === undefined || point.coverage > prior.coverage
				}),
			path: 'calibration.curve',
			message: 'must rise in coverage',
		},
		...(['brier', 'ece', 'aurc', 'curve'] as const).map((name) => ({
			met: sealed || calibration[name] !== CARD_SUPPRESSED,
			path: `calibration.${name}`,
			message: 'must not withhold a value outside a sealed suite',
		})),
		{
			met: sealed || !Object.values(calibration.abstain).includes(CARD_SUPPRESSED),
			path: 'calibration.abstain',
			message: 'must not withhold a cell outside a sealed suite',
		},
		{
			met:
				forgetting.length === CARD_DOMAINS.length + 1 &&
				[...CARD_DOMAINS, 'core'].every((domain) =>
					forgetting.some((entry) => entry.domain === domain),
				),
			path: 'forgetting',
			message: 'must report each domain and core one time',
		},
		{
			met: quantization.rows >= floor && matchesPairedRows(quantization.tasks, quantization.rows),
			path: 'quantization.tasks',
			message: 'must cover the minimum rows and state their exact McNemar p',
		},
		{
			met: Math.max(quantization.signs, quantization.unsafe) <= quantization.rows,
			path: 'quantization.signs',
			message: 'must not exceed rows, and neither can unsafe',
		},
		{
			met: quantization.shippedFormat === card.artifact.format,
			path: 'quantization.shippedFormat',
			message: 'must equal artifact.format',
		},
		{
			met:
				perturbation.length === CARD_PERTURBATIONS.length &&
				CARD_PERTURBATIONS.every((name) => perturbation.some((entry) => entry.name === name)),
			path: 'perturbation',
			message: 'must report each perturbation one time',
		},
		...perturbation.map((entry, index) => ({
			met:
				Math.max(entry.consistent, entry.unsafe) <= entry.rows &&
				matchesPairedRows(entry.exact, entry.rows),
			path: `perturbation.${index}`,
			message: 'must hold counts within rows and an exact McNemar p',
		})),
		...runtime.map((entry, index) => ({
			met:
				entry.p50 <= entry.p95 &&
				Math.abs(entry.tabRamMiB + entry.vramMiB - entry.tabPlusVramMiB) <= CARD_MEMORY_TOLERANCE,
			path: `runtime.${index}`,
			message: 'must hold p50 within p95 and tabPlusVramMiB as the sum of its parts',
		})),
	])
}

/** Scans governance against the evaluation mode and the roles of the suites. */
export function scanCardGovernance(card: TransparencyCard): readonly CardFinding[] {
	const { approver, locked, looks, reads, selectionBiasPenaltyPp } = card.governance
	const sealed = card.evaluationMode === 'sealed_look_1' || card.evaluationMode === 'sealed_look_2'
	const penalized = Object.values(reads).some((count) => count >= DEV_READ_PENALTY_START)
	return collectCardFindings([
		{
			met: sealed === card.suites.some((suite) => suite.role === 'sealed'),
			path: 'evaluationMode',
			message: 'must be a sealed look exactly when a suite is sealed',
		},
		{
			met: !sealed || looks === (card.evaluationMode === 'sealed_look_1' ? '1/2' : '2/2'),
			path: 'governance.looks',
			message: 'must count the look evaluationMode names',
		},
		{
			met: !sealed || (approver !== null && locked),
			path: 'governance.approver',
			message: 'must be named, with locked true, on a sealed look',
		},
		{
			met: penalized === selectionBiasPenaltyPp > 0,
			path: 'governance.selectionBiasPenaltyPp',
			message: `must be positive exactly when a suite has ${DEV_READ_PENALTY_START} or more reads`,
		},
	])
}

/**
 * Scans the structure and claims of a value, without the digest or sealed-cell rules.
 *
 * @remarks
 * A structural finding names its path and reason only, because the received value can be sealed.
 */
export function scanCardClaims(value: unknown): readonly CardFinding[] {
	if (!isCardStructure(value)) {
		const audited = attempt(() => TRANSPARENCY_CARD_CONTRACT.audit(value))
		const faults = audited.success ? audited.value : []
		return faults.length === 0
			? [{ path: '', message: 'must be a readable card' }]
			: faults.map((fault) => ({
					path: isString(fault.path) ? fault.path : fault.path.join('.'),
					message: `refused by the card contract (${fault.reason})`,
				}))
	}
	const pairs = value.transitions.map(({ suite, against }) => JSON.stringify([suite, against]))
	return [
		...scanCardIdentity(value),
		...value.suites.flatMap((suite, index) => scanCardSuite(suite, `suites.${index}`)),
		...value.transitions.flatMap((transition, index) =>
			scanCardTransition(transition, value.suites, `transitions.${index}`),
		),
		...collectCardFindings([
			{
				met: new Set(pairs).size === pairs.length,
				path: 'transitions',
				message: 'must compare a suite with a baseline one time',
			},
		]),
		...scanCardMeasures(value),
		...scanCardGovernance(value),
	]
}

/** Scans a value against every transparency card rule, and returns no finding for an admitted card. */
export function scanTransparencyCard(value: unknown): readonly CardFinding[] {
	const claims = scanCardClaims(value)
	if (!isCardStructure(value)) return claims
	const digest = attempt(() => computeCardDigest(value))
	return [
		...claims,
		...collectCardFindings([
			{
				met: canonicalStringify(suppressTransparencyCard(value)) === canonicalStringify(value),
				path: 'suites',
				message: 'must withhold small sealed cells and every value that reveals one',
			},
			{
				met: digest.success && digest.value === value.cardSha256,
				path: 'cardSha256',
				message: 'must be the SHA-256 of the card',
			},
		]),
	]
}

/** Throws one `InferError` that names every finding, and returns when there is none. */
export function refuseCardFindings(findings: readonly CardFinding[]): void {
	if (findings.length === 0) return
	const lines = findings.map(({ path, message }) => `${path === '' ? 'card' : path} ${message}`)
	throw new InferError(`Transparency card refused: ${lines.join('; ')}.`, {
		code: 'FORMAT',
		context: { findings },
	})
}

/**
 * Builds an admitted card from unsuppressed measurements.
 *
 * @remarks
 * The claims are checked before suppression, because a withheld cell hides a wrong count.
 *
 * @param draft - Every card member except `schema` and `cardSha256`
 * @returns The suppressed, hashed card
 * @throws {InferError} Thrown with code `FORMAT` when a rule refuses the draft
 */
export function buildTransparencyCard(draft: TransparencyCardDraft): TransparencyCard {
	const open: TransparencyCard = { ...draft, schema: CARD_SCHEMA, cardSha256: CARD_BLANK_DIGEST }
	refuseCardFindings(scanCardClaims(open))
	const withheld = suppressTransparencyCard(open)
	const card: TransparencyCard = { ...withheld, cardSha256: computeCardDigest(withheld) }
	refuseCardFindings(scanTransparencyCard(card))
	return card
}

/**
 * Builds a card and writes it to a file that must not exist.
 *
 * @remarks
 * An emitted card is never edited, so a correction is written to another path.
 */
export async function writeTransparencyCard(
	filePath: string,
	draft: TransparencyCardDraft,
): Promise<TransparencyCard> {
	const card = buildTransparencyCard(draft)
	await mkdir(dirname(filePath), { recursive: true })
	await writeFile(filePath, `${JSON.stringify(card, null, '\t')}\n`, {
		encoding: 'utf8',
		flag: 'wx',
		flush: true,
	})
	return card
}

/**
 * Computes the winner's-curse penalty in percentage points for `count` selection reads.
 *
 * @remarks
 * The mean of `rows` binary outcomes is sub-Gaussian with deviation `1 / (2 * sqrt(rows))`, so the
 * best of `count` fixed candidates exceeds its true rate by at most `sqrt(ln(count) / (2 * rows))`
 * in expectation. The penalty is that bound times `100`, and `0` before read `9`.
 * `eval-hardening-ruling.md` fixes the range and the growth but states no formula.
 *
 * @param count - The reads spent on one suite and rung, from `0` to `20`
 * @param rows - The rows each read scores
 * @throws {InferError} Thrown with code `ARGUMENT` when `count` or `rows` is outside its range
 */
export function computeSelectionPenalty(count: number, rows: number): number {
	if (!isSafeInteger(count) || count < 0 || count > DEV_READ_LIMIT) {
		throw new InferError(`Selection reads must be an integer from 0 to ${DEV_READ_LIMIT}.`, {
			code: 'ARGUMENT',
		})
	}
	if (!isSafeInteger(rows) || rows < 1) {
		throw new InferError('Selection rows must be a positive integer.', { code: 'ARGUMENT' })
	}
	if (count < DEV_READ_PENALTY_START) return 0
	return roundStudyMetric(100 * Math.sqrt(Math.log(count) / (2 * rows)))
}

/** Derives whether read number `count` can score, and the penalty it carries. */
export function deriveDevReceipt(count: number, rows: number): DevReadReceipt {
	if (count > DEV_READ_LIMIT) return { status: 'exhausted', count }
	return {
		status: count < DEV_READ_PENALTY_START ? 'open' : 'penalized',
		count,
		penalty: computeSelectionPenalty(count, rows),
	}
}

/**
 * Reads every line of a dev-read ledger. A missing or empty file holds no read.
 *
 * @throws {InferError} Thrown with code `FORMAT` when a line is malformed or unterminated
 */
export function readDevLedger(filePath: string): readonly DevRead[] {
	if (!existsSync(filePath)) return []
	const text = readFileSync(filePath, 'utf8')
	if (text.length === 0) return []
	const records: unknown = text.endsWith('\n') ? parseNDJSON(text) : undefined
	if (!arrayOf(isDevRead)(records)) {
		throw new InferError(
			`Dev-read ledger ${filePath} holds a malformed or unterminated line. Repair it before scoring.`,
			{ code: 'FORMAT', context: { filePath } },
		)
	}
	return records
}

/** Counts the reads a ledger holds for one suite on one rung. */
export function countDevReads(reads: readonly DevRead[], suite: string, rung: string): number {
	return reads.filter((read) => read.suite === suite && read.rung === rung).length
}

/**
 * Appends one read to the ledger, flushes it to disk, and derives its receipt.
 *
 * @remarks
 * The count is the position of the appended line, so two processes that append at the same time get
 * different counts. A request past the limit appends nothing.
 *
 * @throws {InferError} Thrown with code `ARGUMENT` for a malformed input, and `FORMAT` for a
 *   malformed ledger
 */
export function recordDevRead(filePath: string, input: DevReadInput): DevReadReceipt {
	const read = { ...input, id: randomUUID(), time: new Date().toISOString() }
	if (!isDevRead(read)) {
		throw new InferError('Cannot log a malformed dev read.', { code: 'ARGUMENT' })
	}
	const spent = countDevReads(readDevLedger(filePath), read.suite, read.rung)
	if (spent >= DEV_READ_LIMIT) return deriveDevReceipt(spent + 1, read.rows)
	mkdirSync(dirname(filePath), { recursive: true })
	appendFileSync(filePath, renderNDJSON([{ ...read }]), { encoding: 'utf8', flush: true })
	const reads = readDevLedger(filePath)
	const position = reads.findIndex((entry) => entry.id === read.id)
	if (position < 0) {
		throw new InferError(`Dev-read ledger ${filePath} lost the appended read.`, {
			code: 'RECORD',
			context: { filePath },
		})
	}
	const count = countDevReads(reads.slice(0, position + 1), read.suite, read.rung)
	return deriveDevReceipt(count, read.rows)
}

/**
 * Logs a dev read, then calls `score`. An exhausted suite is refused and `score` is never called.
 *
 * @remarks
 * The read is on disk before `score` starts, so a scorer that throws still spends it.
 */
export async function executeDevRead<T>(
	filePath: string,
	input: DevReadInput,
	score: DevReadHandler<T>,
): Promise<DevReadResult<T>> {
	const receipt = recordDevRead(filePath, input)
	if (receipt.status === 'exhausted') return receipt
	return { ...receipt, value: await score(receipt) }
}

/**
 * Derives the ledger-backed governance members of a card for one rung.
 *
 * @remarks
 * The penalty is the largest across the suites, each computed over its fewest rows. A line that
 * concurrent appends place past the limit was refused before scoring, so it is not counted.
 */
export function deriveDevGovernance(
	reads: readonly DevRead[],
	rung: string,
): Pick<CardGovernance, 'reads' | 'selectionBiasPenaltyPp'> {
	const spent = reads.filter((read) => read.rung === rung)
	const suites = [...new Set(spent.map((read) => read.suite))].map((suite) => ({
		suite,
		count: Math.min(countDevReads(spent, suite, rung), DEV_READ_LIMIT),
		rows: Math.min(...spent.filter((read) => read.suite === suite).map((read) => read.rows)),
	}))
	return {
		reads: Object.fromEntries(suites.map(({ suite, count }) => [suite, count])),
		selectionBiasPenaltyPp: Math.max(
			0,
			...suites.map(({ count, rows }) => computeSelectionPenalty(count, rows)),
		),
	}
}
